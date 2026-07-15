#!/usr/bin/env python3
"""
Categorize & rename DTA *Gebrauchsliteratur* text files using the FAU inference
API (fau-llm-api.py) with a German-Wikipedia genre lookup for extra context.

For every author sub-folder under the target directory:
  1. Group files by their ``author_title`` key (ignoring trailing part numbers
     and the year) and call the LLM once per unique work.
  2. Extract the full author name, year and title context from the first 500
     characters (structured LLM call), look up the author's literary genre on
     German Wikipedia, then ask a "German historic expert" LLM for a single
     lowercase German category word.
  3. Keep a globally consistent category set — near-duplicate categories are
     merged to the more generic term (existing files updated retroactively).
  4. Prepend ``<category>_`` to every file name and rename each author folder to
     ``<folder_category>_<author>`` (most frequent category wins).

Usage:
    python categorize_gebrauchsliteratur.py --dir dta_corpus/Gebrauchsliteratur
    python categorize_gebrauchsliteratur.py --phase classify --dry-run --limit 5
    python categorize_gebrauchsliteratur.py --phase rename
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import os
import re
import sys
import urllib.parse
import urllib.request
from collections import Counter
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

from pydantic import BaseModel

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
#: Single knob to change the LLM used for every call in this script.
MODEL = "mistralai/Mistral-Medium-3.5-128B"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DIR = PROJECT_ROOT / "dta_corpus" / "Gebrauchsliteratur"
LOG_DIR = PROJECT_ROOT / "logs"
FAU_API_PATH = PROJECT_ROOT / "fau-llm-api.py"

# Artifact filenames (written inside --dir)
PARTIAL_MAPPING_FILE = "category_mapping_partial.json"
FINAL_MAPPING_FILE = "category_mapping.json"
SUMMARY_FILE = "category_summary.txt"
RENAME_LOG_FILE = "rename_log.json"
FOLDER_RENAME_LOG_FILE = "folder_rename_log.json"
ROLLBACK_SCRIPT = "rollback_rename.py"

ARTIFACT_BASENAMES = {
    PARTIAL_MAPPING_FILE,
    FINAL_MAPPING_FILE,
    SUMMARY_FILE,
    RENAME_LOG_FILE,
    FOLDER_RENAME_LOG_FILE,
    ROLLBACK_SCRIPT,
}

CHECKPOINT_INTERVAL = 25  # save partial mapping every N processed files

WIKI_API = "https://de.wikipedia.org/w/api.php"
USER_AGENT = "DTA-Corpus-Categorizer/1.0 (academic research; contact: local)"

logger = logging.getLogger("categorize_gebrauch")


# ---------------------------------------------------------------------------
# FAU API loader (module filename has dashes -> load explicitly)
# ---------------------------------------------------------------------------
def load_fau_api():
    """Import FauLlmApi from the dash-named fau-llm-api.py module."""
    spec = importlib.util.spec_from_file_location("fau_llm_api", FAU_API_PATH)
    if spec is None or spec.loader is None:
        sys.exit(f"ERROR: could not load FAU API module at {FAU_API_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.FauLlmApi()


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
def setup_logging(verbose: bool) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / "categorize_gebrauchsliteratur.log"

    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s  %(levelname)-7s  %(message)s",
                            datefmt="%H:%M:%S")

    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.DEBUG if verbose else logging.INFO)
    console.setFormatter(fmt)
    logger.addHandler(console)

    file_handler = RotatingFileHandler(
        log_path, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    logger.debug("Logging initialised -> %s", log_path)


# ---------------------------------------------------------------------------
# Structured response model for metadata extraction
# ---------------------------------------------------------------------------
class WorkMetadata(BaseModel):
    full_author_name: str
    year: str
    title_context: str


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------
def read_excerpt(filepath: Path, n: int = 500) -> str:
    """Read the first *n* characters of a UTF-8 text file."""
    try:
        with open(filepath, encoding="utf-8", errors="replace") as fh:
            return fh.read(n)
    except OSError as exc:
        logger.warning("Could not read %s: %s", filepath, exc)
        return ""


def extract_single_word(text: str) -> str:
    """Return the first contiguous German word from *text*, lowercased."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines:
        text = lines[-1]
    text = re.sub(r"[*`\"'\u201c\u201d\u201e.,;:!?()\[\]{}]", "", text)
    match = re.search(r"[a-zäöüß]+", text.lower())
    return match.group(0) if match else ""


# ---------------------------------------------------------------------------
# Filename grouping heuristic
# ---------------------------------------------------------------------------
def extract_author_content_key(filename: str) -> str:
    """Extract the 'author_title' group key from a DTA filename.

    'campe_theophron01_1783.txt' -> 'campe_theophron'
    'beer_nero_1685.txt'         -> 'beer_nero'
    """
    stem = filename.rsplit(".", 1)[0]
    stem = re.sub(r"_\d{4}$", "", stem)   # trailing _YYYY
    stem = re.sub(r"\d+$", "", stem)       # trailing part numbers
    return stem.rstrip("_")


def group_files_by_key(txt_files: list[Path]) -> dict[str, list[Path]]:
    groups: dict[str, list[Path]] = {}
    for filepath in txt_files:
        key = extract_author_content_key(filepath.name)
        groups.setdefault(key, []).append(filepath)
    return groups


def enumerate_author_folders(target_dir: Path) -> list[Path]:
    return sorted(p for p in target_dir.iterdir() if p.is_dir())


def enumerate_txt_files(folder: Path) -> list[Path]:
    return sorted(
        f for f in folder.glob("*.txt")
        if f.name not in ARTIFACT_BASENAMES
    )


# ---------------------------------------------------------------------------
# LLM call 1 — metadata extraction
# ---------------------------------------------------------------------------
def extract_metadata(api, excerpt: str) -> Optional[WorkMetadata]:
    system_prompt = (
        "You are an expert in historical German literature and bibliography. "
        "Extract bibliographic metadata from the given excerpt of an old German "
        "text. If a field is unknown, use an empty string."
    )
    try:
        result = api.chat_completions_api(
            model=MODEL,
            system_prompt=system_prompt,
            user_prompt=f"Excerpt (first characters of the work):\n\n{excerpt}",
            temperature=0.0,
            response_model=WorkMetadata,
        )
        logger.debug("Metadata: %s", result.model_dump())
        return result
    except Exception as exc:  # noqa: BLE001 - log and continue gracefully
        logger.warning("Metadata extraction failed: %s", exc)
        return None


# ---------------------------------------------------------------------------
# Wikipedia genre lookup (German Wikipedia HTTP API)
# ---------------------------------------------------------------------------
def _wiki_request(params: dict) -> Optional[dict]:
    url = f"{WIKI_API}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return json.loads(resp.read().decode())
    except Exception as exc:  # noqa: BLE001 - network/parse failures are non-fatal
        logger.debug("Wikipedia request failed (%s): %s", params.get("titles") or params.get("srsearch"), exc)
        return None


def lookup_genre(author_name: str, year: str) -> str:
    """Return a short German-Wikipedia genre/Gattung summary for *author_name*.

    Returns an empty string when nothing useful is found (graceful degradation).
    """
    if not author_name.strip():
        return ""

    # Step 1: find the best-matching page title via search.
    search = _wiki_request({
        "action": "query",
        "list": "search",
        "srsearch": author_name,
        "srlimit": 1,
        "format": "json",
    })
    if not search:
        return ""
    hits = search.get("query", {}).get("search", [])
    if not hits:
        logger.debug("Wikipedia: no page for '%s'", author_name)
        return ""
    title = hits[0]["title"]

    # Step 2: fetch the intro extract of that page.
    extract = _wiki_request({
        "action": "query",
        "prop": "extracts",
        "exintro": 1,
        "explaintext": 1,
        "titles": title,
        "format": "json",
    })
    if not extract:
        return ""
    pages = extract.get("query", {}).get("pages", {})
    for page in pages.values():
        text = page.get("extract", "")
        if text:
            snippet = " ".join(text.split())[:600]
            logger.info("Wikipedia hit: '%s' -> '%s'", author_name, title)
            return snippet
    logger.debug("Wikipedia: empty extract for '%s'", title)
    return ""


# ---------------------------------------------------------------------------
# LLM call 2 — category generation + similarity merge
# ---------------------------------------------------------------------------
GERMAN_EXPERT_SYSTEM = (
    "You are a leading expert in historical German literature and the genres of "
    "old German 'Gebrauchsliteratur' (utilitarian / non-fiction prose such as "
    "pedagogy, theology, law, medicine, agriculture, cookery, etiquette, travel, "
    "etc.). You classify historical German texts into precise genre categories."
)


def build_category_prompt(excerpt: str, meta: Optional[WorkMetadata],
                          genre_context: str, existing: list[str]) -> str:
    cats_str = ", ".join(sorted(existing)) if existing else "(none yet)"
    meta_str = ""
    if meta:
        meta_str = (
            f"Author: {meta.full_author_name or 'unknown'}\n"
            f"Year: {meta.year or 'unknown'}\n"
            f"Title/context: {meta.title_context or 'unknown'}\n"
        )
    genre_str = genre_context if genre_context else "(no external genre info found)"
    return (
        "Assign exactly ONE German word as the most suitable genre category "
        "(lowercase, no spaces, no punctuation) for the following historical "
        "German text. The category should describe the text's genre or type.\n\n"
        f"Known metadata:\n{meta_str}\n"
        f"Background on the author from German Wikipedia (use as a hint only):\n"
        f"{genre_str}\n\n"
        f"Categories already used for other texts: {cats_str}.\n"
        "If this text fits an existing category, you MUST reuse that exact name. "
        "If a new category is needed but is very similar to an existing one, "
        "choose the more generic term. Only create a new category if none fit.\n\n"
        "Respond with ONLY the single category word, nothing else.\n\n"
        f"--- EXCERPT (first 500 characters) ---\n{excerpt}\n--- END ---"
    )


def generate_category(api, excerpt: str, meta: Optional[WorkMetadata],
                      genre_context: str, existing: list[str]) -> str:
    prompt = build_category_prompt(excerpt, meta, genre_context, existing)
    for attempt in range(3):
        try:
            raw = api.chat_completions_api(
                model=MODEL,
                system_prompt=GERMAN_EXPERT_SYSTEM,
                user_prompt=prompt,
                temperature=0.1,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Category LLM call failed (attempt %d): %s", attempt + 1, exc)
            continue
        word = extract_single_word(raw)
        if word:
            return word
        logger.debug("Could not parse category from: %r", raw)
    return "unkategorisiert"


def resolve_against_existing(api, candidate: str, existing: list[str]) -> str:
    """Merge *candidate* with an existing category if they are near-duplicates.

    Returns the chosen (possibly more generic) category name.
    """
    if not existing or candidate in existing:
        return candidate

    prompt = (
        f'A new category name has been proposed: "{candidate}".\n'
        f"Existing category names are: {', '.join(sorted(existing))}.\n\n"
        "Decide whether the proposed name is a synonym, variant, or close "
        "relative of any existing category. If it IS similar, return the more "
        "generic name. Only if it is clearly and significantly different from "
        "ALL existing categories, return the proposed name unchanged.\n"
        "Respond with ONLY the single chosen category word (lowercase), nothing else."
    )
    try:
        raw = api.chat_completions_api(
            model=MODEL,
            system_prompt=GERMAN_EXPERT_SYSTEM,
            user_prompt=prompt,
            temperature=0.0,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Similarity check failed: %s", exc)
        return candidate
    resolved = extract_single_word(raw)
    if not resolved:
        return candidate
    if resolved != candidate:
        logger.info("  [merge] '%s' -> '%s'", candidate, resolved)
    return resolved


# ---------------------------------------------------------------------------
# Phase 1 — classify
# ---------------------------------------------------------------------------
def classify(api, target_dir: Path, chars: int, resume: bool,
             limit: Optional[int]) -> dict[str, str]:
    """Build a {relative_path -> category} mapping for all author folders."""
    partial_path = target_dir / PARTIAL_MAPPING_FILE
    mapping: dict[str, str] = {}
    if resume and partial_path.is_file():
        mapping = json.loads(partial_path.read_text(encoding="utf-8"))
        logger.info("[resume] loaded %d entries from %s", len(mapping), partial_path)

    existing: list[str] = sorted(set(mapping.values()))

    # Collect all files (for total count + per-file logging).
    folders = enumerate_author_folders(target_dir)
    all_files: list[Path] = []
    for folder in folders:
        all_files.extend(enumerate_txt_files(folder))
    total = len(all_files)
    logger.info("Found %d author folders, %d text files", len(folders), total)

    processed = 0
    groups_done = 0
    for folder in folders:
        txt_files = enumerate_txt_files(folder)
        if not txt_files:
            continue
        groups = group_files_by_key(txt_files)
        for key, group_files in groups.items():
            rep = group_files[0]
            rep_rel = str(rep.relative_to(target_dir))

            # Resume: skip groups already classified.
            if rep_rel in mapping:
                category = mapping[rep_rel]
            else:
                excerpt = read_excerpt(rep, chars)
                if not excerpt:
                    category = "unkategorisiert"
                else:
                    meta = extract_metadata(api, excerpt)
                    author = meta.full_author_name if meta else folder.name
                    year = meta.year if meta else ""
                    genre_context = lookup_genre(author, year)
                    category = generate_category(api, excerpt, meta, genre_context, existing)
                    if category not in existing:
                        category = resolve_against_existing(api, category, existing)
                if category not in existing:
                    existing.append(category)
                    existing.sort()
                groups_done += 1

            # Assign category to every file in the group.
            for filepath in group_files:
                rel = str(filepath.relative_to(target_dir))
                already = rel in mapping
                mapping[rel] = category
                processed += 1
                tag = " (inherited)" if filepath is not group_files[0] else ""
                if not already:
                    logger.info("[%d/%d] %s -> %s%s",
                                processed, total,
                                f"{folder.name}/{filepath.name}", category, tag)

            if groups_done and groups_done % 1 == 0 and processed % CHECKPOINT_INTERVAL < len(group_files):
                partial_path.write_text(
                    json.dumps(mapping, indent=2, ensure_ascii=False), encoding="utf-8")
                logger.debug("[checkpoint] saved %d entries", len(mapping))

            if limit is not None and groups_done >= limit:
                logger.info("[limit] reached %d new groups, stopping classification", limit)
                partial_path.write_text(
                    json.dumps(mapping, indent=2, ensure_ascii=False), encoding="utf-8")
                return mapping

    partial_path.write_text(
        json.dumps(mapping, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Classification complete: %d files, %d categories",
                len(mapping), len(set(mapping.values())))
    return mapping


def write_summary(mapping: dict[str, str], target_dir: Path) -> None:
    cat_index: dict[str, list[str]] = {}
    for rel, category in sorted(mapping.items()):
        cat_index.setdefault(category, []).append(rel)

    lines = [
        f"Category Summary  ({len(mapping)} files, {len(cat_index)} categories)",
        "=" * 60,
    ]
    for cat in sorted(cat_index):
        files = cat_index[cat]
        samples = ", ".join(Path(f).name for f in files[:3])
        if len(files) > 3:
            samples += f", … (+{len(files) - 3} more)"
        lines.append(f"  {cat:24s}  {len(files):>4d} files   e.g. {samples}")

    summary = "\n".join(lines)
    (target_dir / SUMMARY_FILE).write_text(summary + "\n", encoding="utf-8")
    logger.info("\n%s", summary)
    logger.info("[saved] %s", target_dir / SUMMARY_FILE)


# ---------------------------------------------------------------------------
# Phase 2 — rename files + folders
# ---------------------------------------------------------------------------
def rename_files(mapping: dict[str, str], target_dir: Path,
                 dry_run: bool) -> dict[str, str]:
    """Prepend ``<category>_`` to each file. Returns {new_rel -> old_rel}."""
    rename_log: dict[str, str] = {}
    skipped = 0
    total = len(mapping)
    for i, (rel, category) in enumerate(sorted(mapping.items()), start=1):
        old_path = target_dir / rel
        old_name = old_path.name
        if old_name.startswith(f"{category}_"):
            skipped += 1
            continue
        new_name = f"{category}_{old_name}"
        new_path = old_path.with_name(new_name)
        new_rel = str(new_path.relative_to(target_dir))

        if not old_path.is_file():
            logger.warning("missing file, skipping: %s", old_path)
            continue
        if new_path.exists():
            logger.warning("collision, skipping: %s", new_path)
            continue

        if dry_run:
            logger.info("[%d/%d] [dry-run] %s -> %s", i, total, old_name, new_name)
        else:
            old_path.rename(new_path)
            logger.info("[%d/%d] %s -> %s", i, total, old_name, new_name)
        rename_log[new_rel] = rel

    if skipped:
        logger.info("(%d files already prefixed, skipped)", skipped)
    return rename_log


def folder_category(api, folder: Path, mapping: dict[str, str],
                    target_dir: Path) -> Optional[str]:
    """Pick the folder's category: most frequent; tie -> LLM picks more generic."""
    cats = [
        mapping[str(f.relative_to(target_dir))]
        for f in enumerate_txt_files(folder)
        if str(f.relative_to(target_dir)) in mapping
    ]
    # Files may already be renamed -> fall back to matching by basename suffix.
    if not cats:
        for rel, category in mapping.items():
            if Path(rel).parent.name == folder.name:
                cats.append(category)
    if not cats:
        return None

    counts = Counter(cats)
    top = counts.most_common()
    best_count = top[0][1]
    tied = sorted(c for c, n in top if n == best_count)
    if len(tied) == 1:
        return tied[0]

    prompt = (
        f"These German genre categories are tied for an author's works: "
        f"{', '.join(tied)}.\n"
        "Return ONLY the single most generic German category word (lowercase)."
    )
    try:
        raw = api.chat_completions_api(
            model=MODEL, system_prompt=GERMAN_EXPERT_SYSTEM,
            user_prompt=prompt, temperature=0.0,
        )
        word = extract_single_word(raw)
        if word in tied:
            return word
    except Exception as exc:  # noqa: BLE001
        logger.warning("Tie-break LLM call failed: %s", exc)
    return tied[0]


def rename_folders(api, mapping: dict[str, str], target_dir: Path,
                   dry_run: bool) -> dict[str, str]:
    """Rename each author folder to ``<folder_category>_<author>``."""
    folder_log: dict[str, str] = {}
    folders = enumerate_author_folders(target_dir)
    for folder in folders:
        category = folder_category(api, folder, mapping, target_dir)
        if not category:
            continue
        author = folder.name
        if author.startswith(f"{category}_"):
            continue
        new_name = f"{category}_{author}"
        new_path = folder.with_name(new_name)
        if new_path.exists():
            logger.warning("folder collision, skipping: %s", new_path)
            continue
        if dry_run:
            logger.info("[folder] [dry-run] %s/ -> %s/", author, new_name)
        else:
            folder.rename(new_path)
            logger.info("[folder] %s/ -> %s/", author, new_name)
        folder_log[new_name] = author
    return folder_log


def save_logs(rename_log: dict[str, str], folder_log: dict[str, str],
              target_dir: Path) -> None:
    (target_dir / RENAME_LOG_FILE).write_text(
        json.dumps(rename_log, indent=2, ensure_ascii=False), encoding="utf-8")
    (target_dir / FOLDER_RENAME_LOG_FILE).write_text(
        json.dumps(folder_log, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("[saved] %s, %s",
                target_dir / RENAME_LOG_FILE, target_dir / FOLDER_RENAME_LOG_FILE)


def generate_rollback_script(target_dir: Path) -> None:
    """Write a self-contained rollback script (reverts folders then files)."""
    script = '''\
#!/usr/bin/env python3
"""Rollback renames done by categorize_gebrauchsliteratur.py (folders then files)."""
import json, os, sys
from pathlib import Path

here = Path(__file__).resolve().parent
folder_log = here / "folder_rename_log.json"
file_log = here / "rename_log.json"

# 1. Revert folder renames first so file paths become valid again.
if folder_log.is_file():
    folders = json.loads(folder_log.read_text(encoding="utf-8"))
    for new_name, old_name in folders.items():
        new_path, old_path = here / new_name, here / old_name
        if new_path.is_dir():
            new_path.rename(old_path)
            print(f"[folder] {new_name}/ -> {old_name}/")

# 2. Revert file renames.
if file_log.is_file():
    files = json.loads(file_log.read_text(encoding="utf-8"))
    reverted = 0
    for new_rel, old_rel in files.items():
        new_path, old_path = here / new_rel, here / old_rel
        if new_path.is_file():
            old_path.parent.mkdir(parents=True, exist_ok=True)
            new_path.rename(old_path)
            reverted += 1
    print(f"Reverted {reverted}/{len(files)} files.")
'''
    path = target_dir / ROLLBACK_SCRIPT
    path.write_text(script, encoding="utf-8")
    os.chmod(path, 0o755)
    logger.info("[saved] %s", path)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def run_classify(api, args) -> dict[str, str]:
    logger.info("=" * 60)
    logger.info("PHASE 1 — Classification")
    logger.info("=" * 60)
    mapping = classify(api, args.dir, args.chars, args.resume, args.limit)
    (args.dir / FINAL_MAPPING_FILE).write_text(
        json.dumps(mapping, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("[saved] %s", args.dir / FINAL_MAPPING_FILE)
    write_summary(mapping, args.dir)
    return mapping


def run_rename(api, args) -> None:
    final_path = args.dir / FINAL_MAPPING_FILE
    if not final_path.is_file():
        sys.exit(f"No mapping at {final_path}. Run --phase classify first.")
    mapping = json.loads(final_path.read_text(encoding="utf-8"))

    logger.info("=" * 60)
    logger.info("PHASE 2 — Rename%s", " (dry run)" if args.dry_run else "")
    logger.info("=" * 60)

    logger.info("--- renaming files ---")
    rename_log = rename_files(mapping, args.dir, args.dry_run)
    logger.info("--- renaming folders ---")
    folder_log = rename_folders(api, mapping, args.dir, args.dry_run)

    if not args.dry_run:
        save_logs(rename_log, folder_log, args.dir)
        generate_rollback_script(args.dir)
        logger.info("Renamed %d files and %d folders.", len(rename_log), len(folder_log))
        logger.info("To undo:  python %s", args.dir / ROLLBACK_SCRIPT)
    else:
        logger.info("[dry-run] would rename %d files and %d folders.",
                    len(rename_log), len(folder_log))


def main() -> None:
    global MODEL
    parser = argparse.ArgumentParser(
        description="Categorize & rename DTA Gebrauchsliteratur via the FAU API.")
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR,
                        help=f"Target directory (default: {DEFAULT_DIR}).")
    parser.add_argument("--model", default=MODEL,
                        help=f"LLM model id (default: {MODEL}).")
    parser.add_argument("--phase", choices=["classify", "rename", "all"],
                        default="all", help="Which phase to run (default: all).")
    parser.add_argument("--dry-run", action="store_true",
                        help="Preview renames without touching the filesystem.")
    parser.add_argument("--resume", action="store_true",
                        help="Resume classification from a partial mapping.")
    parser.add_argument("--chars", type=int, default=500,
                        help="Characters of each file to feed the LLM (default: 500).")
    parser.add_argument("--limit", type=int, default=None,
                        help="Stop after N newly classified groups (testing).")
    parser.add_argument("--verbose", action="store_true",
                        help="Enable DEBUG logging on the console.")
    args = parser.parse_args()

    MODEL = args.model

    setup_logging(args.verbose)
    args.dir = args.dir.resolve()
    if not args.dir.is_dir():
        sys.exit(f"Target directory not found: {args.dir}")
    logger.info("Target: %s | model: %s | phase: %s", args.dir, MODEL, args.phase)

    api = load_fau_api()

    if args.phase in ("classify", "all"):
        run_classify(api, args)
    if args.phase in ("rename", "all"):
        run_rename(api, args)


if __name__ == "__main__":
    main()

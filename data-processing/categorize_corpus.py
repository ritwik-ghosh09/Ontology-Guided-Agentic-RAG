#!/usr/bin/env python3
"""
Categorize DTA corpus markdown files using the FAU inference API
(fau-llm-api.py), extract topic keywords, and segregate the files into
category-named sub-directories.

The corpus (Belletristik, Gebrauchsliteratur, Wissenschaft or Zeitung) is
inferred from the ``--dir`` path, so each run automatically uses
domain-appropriate classification prompts (see ``CORPUS_PROMPTS`` /
``resolve_corpus``).

For every ``.md`` file under the chosen ``dta_corpus/<Corpus>/`` directory:
  1. Read the ``# Title:``, ``## Year:`` and ``## Description:`` fields and, in a
     single structured LLM call, assign the most suitable German genre category
     (within the corpus's domain, based on the core theme of the title and
     description) AND extract topic-based keywords that give a deeper insight
     into the sub-topics the work covers.
  2. Insert a ``## Category: <category>`` line followed by a
     ``## Topics: kw1, kw2, …`` line (comma-delimited) immediately after the
     ``## Year:`` line of the markdown file (``## Category`` directly precedes
     ``## Topics``).
  3. De-duplicate the collected category names (near-duplicates merged to the
     more generic term) and MOVE every file into
     ``dta_corpus/<Corpus>/<category>/`` (the paired source ``.txt`` travels
     with its markdown).

The per-file classification calls are issued concurrently (default 250 in
flight), so a whole corpus is classified in a single parallel wave. A
``--probe-concurrency N`` mode fires N simultaneous trivial calls against the
FAU API to verify a given concurrency level before a full run.

Usage:
    python categorize_corpus.py --probe-concurrency 250
    python categorize_corpus.py --dir dta_corpus/Belletristik --dry-run
    python categorize_corpus.py --dir dta_corpus/Wissenschaft --limit 3
    python categorize_corpus.py --dir dta_corpus/Zeitung --resume
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from logging.handlers import RotatingFileHandler
from pathlib import Path

from pydantic import BaseModel

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
#: Primary LLM used for every inference call in this script.
MODEL = "gpt-oss-120b"
#: Ordered fallback models, tried in this order whenever the primary model
#: returns no response (times out) or errors. See ``call_llm_with_fallback``.
FALLBACK_MODELS = [
    "RedHatAI/gemma-4-31B-it-FP8-block",
    "GaleneAI/Magistral-Small-2509-FP8-Dynamic",
]
#: Per-request timeout (seconds). A model that produces no response within this
#: window is treated as failed so the next model in the chain is tried.
REQUEST_TIMEOUT = 100.0
#: Number of per-file classification calls issued concurrently.
DEFAULT_CONCURRENCY = 250

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DIR = PROJECT_ROOT / "dta_corpus" / "Gebrauchsliteratur"
LOG_DIR = PROJECT_ROOT / "logs"
FAU_API_PATH = PROJECT_ROOT / "fau-llm-api.py"

# ---------------------------------------------------------------------------
# Artifact filenames (written inside --dir)
# ---------------------------------------------------------------------------
PARTIAL_MAPPING_FILE = "category_mapping_partial.json"
FINAL_MAPPING_FILE = "category_mapping.json"
SUMMARY_FILE = "category_summary.txt"
SEGREGATE_LOG_FILE = "segregate_log.json"
ROLLBACK_SCRIPT = "rollback_segregate.py"

ARTIFACT_BASENAMES = {
    PARTIAL_MAPPING_FILE,
    FINAL_MAPPING_FILE,
    SUMMARY_FILE,
    SEGREGATE_LOG_FILE,
    ROLLBACK_SCRIPT,
}

CHECKPOINT_INTERVAL = 50  # save partial mapping every N classified files

logger = logging.getLogger("categorize_corpus")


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
    log_path = LOG_DIR / "categorize_corpus.log"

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
# Structured response model for the combined classification call
# ---------------------------------------------------------------------------
class Classification(BaseModel):
    """One structured classification result for a single markdown file."""
    category: str
    topics: list[str]


# ---------------------------------------------------------------------------
# LLM call with automatic model fallback
# ---------------------------------------------------------------------------
def model_chain() -> list[str]:
    """Return the effective model chain: primary :data:`MODEL` then fallbacks.

    Duplicates are removed while preserving order, so overriding ``--model``
    with a name already present in :data:`FALLBACK_MODELS` does not try it twice.
    """
    chain: list[str] = []
    for name in (MODEL, *FALLBACK_MODELS):
        if name and name not in chain:
            chain.append(name)
    return chain


def call_llm_with_fallback(api, *, system_prompt: str, user_prompt: str,
                           temperature: float = 0.1, response_model=None):
    """Call the FAU API, trying each model in :func:`model_chain` in order.

    The first model to return a response within :data:`REQUEST_TIMEOUT` wins.
    A model that times out or raises is logged and the next model is tried.
    Re-raises the final exception only if every model in the chain fails.
    """
    last_exc: Exception | None = None
    for model in model_chain():
        try:
            return api.chat_completions_api(
                model=model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
                response_model=response_model,
                timeout=REQUEST_TIMEOUT,
            )
        except Exception as exc:  # noqa: BLE001 - fall through to next model
            last_exc = exc
            logger.warning("Model '%s' returned no usable response (%s); "
                           "falling back to next model\u2026", model, exc)
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("No models configured in the fallback chain.")


# ---------------------------------------------------------------------------
# Text / markdown helpers
# ---------------------------------------------------------------------------
def strip_think_tags(text: str) -> str:
    """Remove <think>…</think> reasoning blocks some models emit."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def extract_single_word(text: str) -> str:
    """Return the first contiguous German word from *text*, lowercased."""
    text = strip_think_tags(text)
    # Take only the last line (the actual answer after any stray reasoning)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines:
        text = lines[-1]
    # Remove markdown formatting, quotes, punctuation wrappers
    text = re.sub(r"[*`\"'\u201c\u201d\u201e.,;:!?()\[\]{}]", "", text)
    # Find the first contiguous word (may contain German umlauts)
    match = re.search(r"[a-zäöüß]+", text.lower())
    return match.group(0) if match else ""


def _field_after_prefix(lines: list[str], prefix: str) -> str:
    """Return the trimmed remainder of the first line starting with *prefix*."""
    for line in lines:
        if line.startswith(prefix):
            return line[len(prefix):].strip()
    return ""


def parse_markdown_fields(md_text: str) -> tuple[str, str, str]:
    """Extract ``(title, year, description)`` from a corpus markdown file.

    The corpus markdown header looks like::

        # Title: …
        ## Author_Name: …
        ## Year: …
        ## Description: …

    Any missing field yields an empty string.
    """
    lines = md_text.split("\n")
    title = _field_after_prefix(lines, "# Title:")
    year = _field_after_prefix(lines, "## Year:")
    description = _field_after_prefix(lines, "## Description:")
    return title, year, description


def read_text(path: Path) -> str:
    """Read a UTF-8 text file in full."""
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        logger.warning("Could not read %s: %s", path, exc)
        return ""


def _atomic_write(path: Path, content: str) -> None:
    """Write *content* to *path* atomically (write to a temp file, then rename)."""
    tmp = path.parent / (path.name + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(path)


# ---------------------------------------------------------------------------
# File enumeration / checkpoint persistence
# ---------------------------------------------------------------------------
def enumerate_md_files(target_dir: Path) -> list[Path]:
    """Return sorted ``.md`` paths under *target_dir* (searched recursively).

    The recursive walk also finds files already moved into category
    sub-directories by a previous run, which keeps ``--resume`` and repeated
    invocations idempotent.
    """
    return sorted(
        p for p in target_dir.rglob("*.md")
        if p.name not in ARTIFACT_BASENAMES
    )


def load_partial(target_dir: Path) -> dict:
    """Load the resume checkpoint (``{basename: {category, topics}}``)."""
    partial_path = target_dir / PARTIAL_MAPPING_FILE
    if partial_path.is_file():
        return json.loads(partial_path.read_text(encoding="utf-8"))
    return {}


def _save_partial(records: dict, target_dir: Path) -> None:
    (target_dir / PARTIAL_MAPPING_FILE).write_text(
        json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------------------
# Phase 1 — per-file classification (one structured FAU call per file)
# ---------------------------------------------------------------------------
# Per-corpus classification prompts. The active bundle is chosen from the --dir
# path (see resolve_corpus / apply_corpus), so a run over dta_corpus/<Corpus>/
# automatically uses domain-appropriate wording for both the system persona and
# the per-file user prompt.
CORPUS_PROMPTS: dict[str, dict[str, str]] = {
    "Belletristik": {
        "system": (
            "You are a leading expert in early-modern historic German 'Belletristik' "
            "(imaginative literature / fiction from the Frühe Neuzeit, such as prose novels, "
            "chapbooks, comic tales, poetry, dramas, tragedies, comedies, fables, epics "
            "and satire). You classify historical German literary works into precise "
            "genre categories and identify the sub-topics and themes they cover."
        ),
        "domain": "historical German 'Belletristik' (fiction / imaginative literature) work",
        "field": "Belletristik (literary fiction)",
        "genre_hint": (
            "Typical categories include e.g. prosaroman, volksbuch, schwank, erzählung, "
            "lyrik (sonett, ode, lehrgedicht), drama, trauerspiel, lustspiel, fabel, epos, satire, etc."
        ),
        "Disclaimer": (
            "Take note that the classification and genre hint provided is based on historical literary scholarship and may not cover all possible interpretations."
            "If the work does not fit into any of the provided categories, please use your expertise to assign the most appropriate category based on the description, title and core theme of the work."
        ),
    },
    "Gebrauchsliteratur": {
        "system": (
            "You are a leading expert in early-modern historical German literature "
            "and the genres of old German 'Gebrauchsliteratur' (utilitarian / "
            "non-fiction prose such as pedagogy, theology, law, medicine, "
            "agriculture, cookery, etiquette, travel, etc.). You classify "
            "historical German texts into precise genre categories and identify "
            "the sub-topics they cover."
        ),
        "domain": "historical German 'Gebrauchsliteratur' work",
        "field": "Gebrauchsliteratur (utilitarian non-fiction)",
        "genre_hint": (
            "Typical categories include e.g. pädagogik, theologie, recht, medizin, "
            "landwirtschaft, kochkunst, anstandslehre, reisebericht, handwerk."
        ),
        "Disclaimer": (
            "Take note that the classification and genre hint provided is based on historical literary scholarship and may not cover all possible interpretations."
            "If the work does not fit into any of the provided categories, please use your expertise to assign the most appropriate category based on the description, title and core theme of the work."
        )
    },
    "Wissenschaft": {
        "system": (
            "You are a leading expert in historical German scholarly, "
            "scientific, and erudite literature ('Wissenschaft') of the early modern period "
            "across the higher and lower university faculties."
            "You classify historical German academic works into precise early-modern disciplinary categories"
            "and identify the sub-topics they cover."
        ),
        "domain": "historical German scholarly / scientific ('Wissenschaft') work (1500-1800)",
        "field": "Wissenschaft (historical scholarly / scientific literature)",
        "genre_hint": (
            "Typical categories include: theologie, jurisprudenz, medizin, "
            "philosophie, physica (naturphilosophie), mathematik, "
            "philologie (humaniora), and historie."
        ),
        "Disclaimer": (
            "Take note that the classification and genre hint provided is based on historical literary scholarship and may not cover all possible interpretations."
            "If the work does not fit into any of the provided categories, please use your expertise to assign the most appropriate category based on the description, title and core theme of the work."
        )
    },
    "Zeitung": {
        "system": (
            "You are a leading expert in the historical German newspaper and "
            "periodical press ('Zeitung'). You classify historical German "
            "journalistic texts into precise rubric / genre categories and "
            "identify the sub-topics they cover."
        ),
        "domain": "historical German newspaper / periodical ('Zeitung') text",
        "field": "Zeitung (newspaper / periodical press)",
        "genre_hint": (
            "Typical categories include e.g. politik, feuilleton, lokalnachrichten, "
            "wirtschaft, anzeige, vermischtes, ausland, kultur, amtliches."
        ),
        "Disclaimer": (
            "Take note that the classification and genre hint provided is based on historical literary scholarship and may not cover all possible interpretations."
            "If the work does not fit into any of the provided categories, please use your expertise to assign the most appropriate category based on the description, title and core theme of the work."
        )
    },
}

#: Fallback corpus used when --dir does not match any known corpus name.
DEFAULT_CORPUS = "Gebrauchsliteratur"

#: Active corpus. Set by apply_corpus() from the --dir path before any
#: classification call is issued; defaults to DEFAULT_CORPUS.
ACTIVE_CORPUS = DEFAULT_CORPUS

#: Active system persona. Reassigned by apply_corpus(); referenced by name at
#: call time in classify_markdown / resolve_against_existing /
#: consolidate_categories, so updating this global switches all three.
GERMAN_EXPERT_SYSTEM = CORPUS_PROMPTS[DEFAULT_CORPUS]["system"]


def resolve_corpus(target_dir: Path) -> str:
    """Return the corpus name for *target_dir* by matching a path component.

    Matches case-insensitively against the known corpus names anywhere in the
    resolved path (so ``dta_corpus/Belletristik/roman`` still resolves to
    ``Belletristik``). Falls back to :data:`DEFAULT_CORPUS` when nothing matches.
    """
    parts_lower = {part.lower() for part in target_dir.parts}
    for name in CORPUS_PROMPTS:
        if name.lower() in parts_lower:
            return name
    return DEFAULT_CORPUS


def apply_corpus(corpus: str) -> None:
    """Activate the prompt bundle for *corpus* (updates module globals)."""
    global ACTIVE_CORPUS, GERMAN_EXPERT_SYSTEM
    ACTIVE_CORPUS = corpus
    GERMAN_EXPERT_SYSTEM = CORPUS_PROMPTS[corpus]["system"]


def build_classification_prompt(title: str, year: str, description: str,
                                existing_categories: list[str]) -> str:
    bundle = CORPUS_PROMPTS[ACTIVE_CORPUS]
    domain = bundle["domain"]
    field = bundle["field"]
    genre_hint = bundle.get("genre_hint", "")
    disclaimer = bundle.get("Disclaimer", "")
    cats_str = ", ".join(sorted(existing_categories)) if existing_categories else "(none yet)"
    return (
        f"Analyse the following {domain}, "
        "described by its title, year and a short summary.\n\n"
        f"Title: {title or 'unknown'}\n"
        f"Year: {year or 'unknown'}\n"
        f"Description: {description or 'unknown'}\n\n"
        "Do TWO things:\n"
        "1. category: assign exactly ONE German word as the most suitable genre "
        "category (lowercase, no spaces, no punctuation) within the field of "
        f"{field}, based on the core theme of the title and description.\n"
        f"   {genre_hint}\n"
        f"   Categories already assigned to other files: {cats_str}. "
        "If this text fits an existing category, you MUST reuse that exact "
        "category name. If a new category is needed but is very similar to an "
        "existing one, choose the more generic term. Only create a new category "
        "if none of the existing ones fit.\n"
        f"   {disclaimer}\n"
        "2. topics: extract 3-7 topic-based keywords or short keyphrases from the "
        "description that give a deeper insight into the specific sub-topics the "
        "work covers. Use concise German terms."
    )


def classify_markdown(api, title: str, year: str, description: str,
                      existing_categories: list[str]) -> Classification:
    """Return a :class:`Classification` for one work via a single FAU call.

    Retries up to three times on transport or parse failure before falling back
    to an ``unkategorisiert`` result with no topics.
    """
    prompt = build_classification_prompt(title, year, description, existing_categories)
    for attempt in range(3):
        try:
            result = call_llm_with_fallback(
                api,
                system_prompt=GERMAN_EXPERT_SYSTEM,
                user_prompt=prompt,
                temperature=0.1,
                response_model=Classification,
            )
        except Exception as exc:  # noqa: BLE001 - log and retry
            logger.warning("Classification call failed (attempt %d): %s",
                           attempt + 1, exc)
            continue
        category = extract_single_word(result.category)
        topics = [t.strip() for t in result.topics if t and t.strip()]
        if category:
            return Classification(category=category, topics=topics)
        logger.debug("Could not parse category from: %r", result.category)
    return Classification(category="unkategorisiert", topics=[])


def classify_all(api, md_files: list[Path], target_dir: Path,
                 existing_snapshot: list[str], concurrency: int,
                 resume_records: dict) -> dict:
    """Classify every file in *md_files* concurrently.

    Returns ``{basename: {"category": str, "topics": list[str]}}``. Files already
    present in *resume_records* are not re-classified. *existing_snapshot* is a
    static, read-only hint of categories seen on a previous run; it does not grow
    during the parallel wave (de-duplication happens afterwards).
    """
    records: dict = dict(resume_records)
    pending = [p for p in md_files if p.name not in records]
    total = len(md_files)
    lock = threading.Lock()
    done = len(records)
    logger.info("Classifying %d file(s) (%d already done) with concurrency=%d",
                len(pending), done, concurrency)

    if not pending:
        return records

    def task(path: Path):
        title, year, description = parse_markdown_fields(read_text(path))
        return path, classify_markdown(api, title, year, description, existing_snapshot)

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as executor:
        futures = {executor.submit(task, p): p for p in pending}
        for future in as_completed(futures):
            path = futures[future]
            try:
                _, result = future.result()
            except Exception as exc:  # noqa: BLE001
                logger.warning("Classification task crashed for %s: %s",
                               path.name, exc)
                result = Classification(category="unkategorisiert", topics=[])
            with lock:
                records[path.name] = {
                    "category": result.category,
                    "topics": result.topics,
                }
                done += 1
                logger.info("[%d/%d] %s -> %s  topics=%s",
                            done, total, path.name, result.category,
                            ", ".join(result.topics) or "(none)")
                if done % CHECKPOINT_INTERVAL == 0:
                    _save_partial(records, target_dir)
                    logger.debug("[checkpoint] saved %d records", len(records))

    _save_partial(records, target_dir)
    logger.info("[checkpoint] saved %d records", len(records))
    return records


# ---------------------------------------------------------------------------
# Phase 1b — post-hoc category de-duplication (runs after the parallel wave)
# ---------------------------------------------------------------------------
def resolve_against_existing(api, candidate: str, existing: list[str]) -> str:
    """Merge *candidate* with an existing category if they are near-duplicates.

    If the candidate is already in the existing set it is returned immediately.
    Otherwise, the LLM judges semantic similarity: if the candidate is too close
    to an existing category, the more generic name is returned. Only truly
    distinct candidates are accepted as new categories.
    """
    if not existing or candidate in existing:
        return candidate

    prompt = (
        f"A new category name has been proposed: \"{candidate}\".\n"
        f"Existing category names are: {', '.join(sorted(existing))}.\n\n"
        "Your task: decide whether the proposed name is semantically similar to, "
        "a synonym of, or merely a variant of any existing category. "
        "If it IS similar to an existing category, return the most generic "
        "name instead. "
        "Only if the proposed name is clearly and significantly different from "
        "ALL existing categories, return the proposed name unchanged. "
        "Respond with ONLY the single chosen category word (lowercase, no spaces, "
        "no punctuation), nothing else."
    )
    try:
        raw = call_llm_with_fallback(
            api,
            system_prompt=GERMAN_EXPERT_SYSTEM,
            user_prompt=prompt,
            temperature=0.0,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Similarity check failed: %s", exc)
        return candidate
    resolved = extract_single_word(raw)
    if not resolved:
        return candidate  # fallback if parsing fails
    if resolved != candidate:
        logger.info("  [merge] '%s' -> '%s'", candidate, resolved)
    return resolved


def dedup_categories(api, records: dict, existing_snapshot: list[str]) -> None:
    """Canonicalise near-duplicate proposed categories in place.

    Applies :func:`resolve_against_existing` once per UNIQUE proposed category
    (not per file), accumulating the accepted categories exactly as the original
    inline logic did — only now after the parallel classification wave.
    """
    existing = sorted(set(existing_snapshot))
    remap: dict[str, str] = {}
    for cat in sorted({r["category"] for r in records.values()}):
        resolved = cat if cat in existing else resolve_against_existing(api, cat, existing)
        remap[cat] = resolved
        if resolved not in existing:
            existing.append(resolved)
            existing.sort()
    for rec in records.values():
        rec["category"] = remap.get(rec["category"], rec["category"])


def consolidate_categories(api, records: dict) -> None:
    """Ask the LLM to merge synonym/near-duplicate categories (in place)."""
    unique_cats = sorted({r["category"] for r in records.values()})
    if len(unique_cats) <= 1:
        return  # nothing to consolidate

    prompt = (
        "Here is a list of German category names used to classify historical texts:\n"
        f"{', '.join(unique_cats)}\n\n"
        "Some of these may be synonyms or near-duplicates. "
        "Group them and for each group pick the single most generic German word. "
        "Return ONLY a valid JSON object mapping each original category to its "
        "canonical replacement. If a category is already canonical, map it to "
        "itself. Example format: {\"originalA\": \"canonical\", \"originalB\": \"canonical\"}\n"
        "Return ONLY the JSON object, no explanation."
    )
    try:
        raw = call_llm_with_fallback(
            api,
            system_prompt=GERMAN_EXPERT_SYSTEM,
            user_prompt=prompt,
            temperature=0.0,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("[consolidation] call failed: %s", exc)
        return
    raw = strip_think_tags(raw)

    # Try to extract JSON from the response
    merge_map: dict[str, str] = {}
    json_match = re.search(r"\{[^{}]*\}", raw, flags=re.DOTALL)
    if json_match:
        try:
            merge_map = json.loads(json_match.group(0))
        except json.JSONDecodeError:
            pass

    if not merge_map:
        logger.warning("[consolidation] could not parse merge map, skipping.")
        logger.debug("  Raw response: %r", raw)
        return

    # Apply merge
    changes = 0
    for rec in records.values():
        new_cat = merge_map.get(rec["category"], rec["category"])
        new_cat = (new_cat or "").lower().strip()
        if new_cat and new_cat != rec["category"]:
            rec["category"] = new_cat
            changes += 1

    logger.info("[consolidation] merged %d assignments across %d rules",
                changes, len(merge_map))


# ---------------------------------------------------------------------------
# Phase 2 — write ## Category and ## Topics into each markdown
# ---------------------------------------------------------------------------
def write_header_fields_for_file(path: Path, category: str, topics: list[str],
                                 dry_run: bool) -> str:
    """Insert ``## Category:`` and ``## Topics:`` after ``## Year:``.

    ``## Category:`` is placed immediately before ``## Topics:``. Idempotent: a
    field already present in the file is not inserted again. Returns one of
    ``"inserted"``, ``"skipped"``, ``"empty"``, ``"dry-run"`` or ``"error"``.
    """
    md_text = read_text(path)
    if not md_text:
        return "error"

    # ``split("\n")`` is the exact inverse of ``"\n".join(...)`` for these files,
    # so the rewrite preserves every byte except the inserted lines.
    lines = md_text.split("\n")
    has_category = any(line.startswith("## Category:") for line in lines)
    has_topics = any(line.startswith("## Topics:") for line in lines)
    if has_category and has_topics:
        return "skipped"

    year_idx = next((i for i, line in enumerate(lines)
                     if line.startswith("## Year:")), None)
    if year_idx is None:
        logger.warning("[skip] no '## Year:' header: %s", path.name)
        return "error"

    # Only add the fields that are missing, keeping ## Category directly before
    # ## Topics.
    new_lines: list[str] = []
    if not has_category and category:
        new_lines.append(f"## Category: {category}")
    if not has_topics and topics:
        new_lines.append(f"## Topics: {', '.join(topics)}")
    if not new_lines:
        return "empty"

    if dry_run:
        for line in new_lines:
            logger.info("[dry-run] %s  +%s", path.name, line)
        return "dry-run"

    # Anchor the insertion so the order is always ## Year / ## Category /
    # ## Topics: before an existing ## Topics line when present, else after an
    # existing ## Category line, else immediately after ## Year.
    topics_idx = next((i for i, line in enumerate(lines)
                       if line.startswith("## Topics:")), None)
    category_idx = next((i for i, line in enumerate(lines)
                         if line.startswith("## Category:")), None)
    if topics_idx is not None:
        insert_at = topics_idx
    elif category_idx is not None:
        insert_at = category_idx + 1
    else:
        insert_at = year_idx + 1
    lines[insert_at:insert_at] = new_lines
    _atomic_write(path, "\n".join(lines))
    return "inserted"


def write_header_fields(records: dict, current_paths: dict, dry_run: bool) -> None:
    """Write ``## Category:`` and ``## Topics:`` into every classified markdown."""
    counts: dict[str, int] = {}
    for basename in sorted(records):
        path = current_paths.get(basename)
        if path is None:
            continue
        status = write_header_fields_for_file(
            path, records[basename]["category"], records[basename]["topics"], dry_run)
        counts[status] = counts.get(status, 0) + 1
    logger.info("Header fields: %s",
                ", ".join(f"{k}={v}" for k, v in sorted(counts.items())) or "(none)")


# ---------------------------------------------------------------------------
# Phase 3 — segregate (move) files into category sub-directories
# ---------------------------------------------------------------------------
def segregate_files(records: dict, current_paths: dict, base_dir: Path,
                    dry_run: bool) -> dict[str, str]:
    """Move each markdown (and its paired ``.txt``) into ``base_dir/<category>/``.

    Returns a move log (``{new_relpath: old_relpath}``) for rollback. Files that
    are already in the right place, missing, or would collide are skipped.
    """
    move_log: dict[str, str] = {}
    moved = 0
    for basename in sorted(records):
        category = records[basename]["category"]
        cur_md = current_paths.get(basename)
        if cur_md is None or not cur_md.is_file():
            logger.warning("  missing, skip: %s", basename)
            continue

        target_dir = base_dir / category
        new_md = target_dir / basename
        if cur_md.resolve() == new_md.resolve():
            continue  # already in place

        # The markdown always moves; its paired source .txt travels with it.
        pairs = [cur_md]
        txt = cur_md.with_suffix(".txt")
        if txt.is_file():
            pairs.append(txt)

        if any((target_dir / p.name).exists() for p in pairs):
            logger.warning("  collision in %s/, skip %s", category, basename)
            continue

        if dry_run:
            extra = f" (+{len(pairs) - 1} paired .txt)" if len(pairs) > 1 else ""
            logger.info("[dry-run] %s%s -> %s/", basename, extra, category)
            continue

        target_dir.mkdir(parents=True, exist_ok=True)
        for p in pairs:
            dst = target_dir / p.name
            move_log[str(dst.relative_to(base_dir))] = str(p.relative_to(base_dir))
            p.rename(dst)
        current_paths[basename] = new_md
        moved += 1

    if dry_run:
        logger.info("[dry-run] would move files into category sub-directories")
    else:
        cat_count = len({r["category"] for r in records.values()})
        logger.info("[segregated] moved %d file group(s) into %d category "
                    "sub-directories", moved, cat_count)
    return move_log


def save_segregate_log(move_log: dict[str, str], base_dir: Path) -> None:
    (base_dir / SEGREGATE_LOG_FILE).write_text(
        json.dumps(move_log, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("[saved] %s", base_dir / SEGREGATE_LOG_FILE)


def generate_rollback_script(base_dir: Path) -> None:
    """Write a self-contained rollback script that reverses the segregation."""
    script = '''\
#!/usr/bin/env python3
"""Rollback the segregation performed by categorize_corpus.py in this directory."""
import json
import sys
from pathlib import Path

script_dir = Path(__file__).resolve().parent
log_path = script_dir / "segregate_log.json"

if not log_path.is_file():
    sys.exit(f"No segregate log found at {log_path}")

move_log = json.loads(log_path.read_text(encoding="utf-8"))

reverted = 0
for new_rel, old_rel in move_log.items():
    new_path = script_dir / new_rel
    old_path = script_dir / old_rel
    if new_path.is_file():
        old_path.parent.mkdir(parents=True, exist_ok=True)
        new_path.rename(old_path)
        print(f"  {new_rel} -> {old_rel}")
        reverted += 1
    else:
        print(f"  SKIP (not found): {new_rel}")

print(f"\\nReverted {reverted}/{len(move_log)} files.")
'''
    path = base_dir / ROLLBACK_SCRIPT
    path.write_text(script, encoding="utf-8")
    os.chmod(path, 0o755)
    logger.info("[saved] %s", path)


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------
def write_summary(records: dict, base_dir: Path) -> None:
    """Print and save a human-readable category summary."""
    cat_index: dict[str, list[str]] = {}
    for basename, rec in sorted(records.items()):
        cat_index.setdefault(rec["category"], []).append(basename)

    lines = [
        f"Category Summary  ({len(records)} files, {len(cat_index)} categories)",
        "=" * 60,
    ]
    for cat in sorted(cat_index):
        files = cat_index[cat]
        samples = ", ".join(files[:3])
        if len(files) > 3:
            samples += f", … (+{len(files) - 3} more)"
        lines.append(f"  {cat:24s}  {len(files):>4d} files   e.g. {samples}")

    summary = "\n".join(lines)
    (base_dir / SUMMARY_FILE).write_text(summary + "\n", encoding="utf-8")
    logger.info("\n%s", summary)
    logger.info("[saved] %s", base_dir / SUMMARY_FILE)


def write_final_mapping(records: dict, base_dir: Path) -> None:
    """Save the final ``{basename: category}`` mapping."""
    mapping = {basename: rec["category"] for basename, rec in sorted(records.items())}
    (base_dir / FINAL_MAPPING_FILE).write_text(
        json.dumps(mapping, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("[saved] %s", base_dir / FINAL_MAPPING_FILE)


# ---------------------------------------------------------------------------
# Concurrency probe
# ---------------------------------------------------------------------------
def run_probe(api, n: int) -> int:
    """Fire *n* concurrent trivial FAU calls; report and return an exit code."""
    logger.info("Firing %d concurrent probe call(s) at the FAU API…", n)

    def one() -> tuple[bool, str]:
        try:
            call_llm_with_fallback(
                api,
                system_prompt="You are a helpful assistant.",
                user_prompt="Reply with the single word: OK",
                temperature=0.0,
            )
            return True, ""
        except Exception as exc:  # noqa: BLE001
            return False, str(exc)

    ok = 0
    fail = 0
    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=max(1, n)) as executor:
        futures = [executor.submit(one) for _ in range(n)]
        for future in as_completed(futures):
            success, err = future.result()
            if success:
                ok += 1
            else:
                fail += 1
                if err:
                    errors.append(err)

    logger.info("Probe complete: %d ok, %d failed (of %d).", ok, fail, n)
    for err in sorted(set(errors)):
        logger.warning("  sample error: %s", err)
    return 0 if fail == 0 else 1


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------
def main():
    global MODEL

    parser = argparse.ArgumentParser(
        description="Categorize DTA corpus markdown files (Belletristik, "
                    "Gebrauchsliteratur, Wissenschaft or Zeitung) via the FAU "
                    "API, extract topic keywords, and segregate them into "
                    "category sub-directories. Corpus-specific prompts are "
                    "chosen automatically from the --dir path.",
    )
    parser.add_argument(
        "--dir", default=str(DEFAULT_DIR),
        help=f"Directory containing the markdown files (default: {DEFAULT_DIR}). "
             "The corpus (Belletristik/Gebrauchsliteratur/Wissenschaft/Zeitung) "
             "is inferred from this path to select the matching prompts.",
    )
    parser.add_argument(
        "--model", default=MODEL,
        help=f"Primary FAU model (default: {MODEL}). On failure the pipeline "
             f"falls back to: {', '.join(FALLBACK_MODELS)}.",
    )
    parser.add_argument(
        "--concurrency", type=int, default=DEFAULT_CONCURRENCY,
        help=f"Parallel classification calls in flight (default: {DEFAULT_CONCURRENCY}).",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Only process the first N markdown files (for testing).",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Preview Topics insertion and file moves without changing files.",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume classification from the last checkpoint.",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Enable debug-level console logging.",
    )
    parser.add_argument(
        "--yes", action="store_true",
        help="Skip the confirmation prompt before modifying/moving files.",
    )
    parser.add_argument(
        "--probe-concurrency", type=int, default=None, metavar="N",
        help="Fire N concurrent trivial FAU calls to test concurrency, then exit.",
    )
    args = parser.parse_args()

    setup_logging(args.verbose)
    MODEL = args.model

    api = load_fau_api()

    # Concurrency probe short-circuits the pipeline.
    if args.probe_concurrency is not None:
        sys.exit(run_probe(api, args.probe_concurrency))

    target_dir = Path(args.dir).resolve()
    if not target_dir.is_dir():
        sys.exit(f"ERROR: {target_dir} is not a directory.")

    # Pick domain-appropriate classification prompts from the corpus in --dir.
    corpus = resolve_corpus(target_dir)
    apply_corpus(corpus)
    logger.info("Corpus '%s' detected from --dir; using %s-specific "
                "classification prompts.", corpus, corpus)

    md_files = enumerate_md_files(target_dir)
    if not md_files:
        sys.exit(f"No .md files found under {target_dir}")
    if args.limit is not None:
        md_files = md_files[:args.limit]
    logger.info("Found %d markdown file(s) under %s", len(md_files), target_dir)

    current_paths = {p.name: p for p in md_files}
    resume_records = load_partial(target_dir) if args.resume else {}
    existing_snapshot = sorted({r["category"] for r in resume_records.values()})

    # Phase 1: parallel classification (one structured call per file).
    logger.info("=" * 60)
    logger.info("PHASE 1 — Classification (category + topics)")
    logger.info("=" * 60)
    records = classify_all(api, md_files, target_dir, existing_snapshot,
                           args.concurrency, resume_records)
    # Keep only the files in scope for this run (respect --limit).
    records = {name: records[name] for name in current_paths if name in records}

    # Phase 1b: post-hoc de-duplication (logic unchanged, run after the wave).
    logger.info("=" * 60)
    logger.info("PHASE 1b — Category De-duplication")
    logger.info("=" * 60)
    dedup_categories(api, records, existing_snapshot)
    consolidate_categories(api, records)
    _save_partial(records, target_dir)

    write_final_mapping(records, target_dir)
    write_summary(records, target_dir)

    # Review gate before touching any files.
    if not args.dry_run and not args.yes:
        answer = input(
            "Proceed with writing ## Category / ## Topics and MOVING files into "
            "category sub-directories? [y/N] "
        ).strip().lower()
        if answer != "y":
            logger.info("Aborted before file modifications. Partial mapping saved.")
            return

    # Phase 2: write ## Category and ## Topics into each markdown (at its
    # current location).
    logger.info("=" * 60)
    logger.info("PHASE 2 — Writing ## Category and ## Topics")
    logger.info("=" * 60)
    write_header_fields(records, current_paths, args.dry_run)

    # Phase 3: segregate (move) files into <category>/ sub-directories.
    logger.info("=" * 60)
    logger.info("PHASE 3 — Segregating files into category sub-directories")
    logger.info("=" * 60)
    move_log = segregate_files(records, current_paths, target_dir, args.dry_run)
    if move_log and not args.dry_run:
        save_segregate_log(move_log, target_dir)
        generate_rollback_script(target_dir)
        logger.info("To undo the moves:  python %s", target_dir / ROLLBACK_SCRIPT)

    logger.info("Done.")


if __name__ == "__main__":
    main()

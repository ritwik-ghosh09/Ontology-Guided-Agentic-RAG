"""
Stage 1 of the ontology pipeline (Enhanced-Ontology.md): the ``description_v2``
embedding cache. Parses the six structured headers of every Markdown file under
``dta_corpus``, derives ``series_id``, strips templated opener phrases, and
embeds the fused text ``"<stripped description> | Themen: <topics>"`` with
jina-embeddings-v3 (``jinaai/jina-embeddings-v3``, native Matryoshka
Representation Learning, ``OUTPUT_DIM`` dimensions) into
``cache/description_v2_{embeddings.npy,meta.json}``. The ontology pipeline and
the Dash app (``cluster_app.py``) read this cache, so neither re-embeds.

Scope: reads ONLY from ``dta_corpus``. Artifact/bookkeeping files are skipped.

Run:
    python visualization/description_embedder.py
    python visualization/description_embedder.py --recreate   # force re-embed
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
import uuid
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

logger = logging.getLogger("description_embedder")

# --------------------------------------------------------------------------- #
# Paths / constants
# --------------------------------------------------------------------------- #
REPO_ROOT = Path(__file__).resolve().parent.parent
CORPUS_ROOT = REPO_ROOT / "dta_corpus"
CACHE_DIR = Path(__file__).resolve().parent / "cache"

PARENTS = ["Belletristik", "Gebrauchsliteratur", "Wissenschaft", "Zeitung"]

EMBED_MODEL = "jinaai/jina-embeddings-v3"
# jina-v3 is Matryoshka-trained: any prefix of the native 1024-dim vector remains
# meaningful once re-normalized. OUTPUT_DIM selects the retained prefix length
# (valid values 32..1024).
OUTPUT_DIM = 1024
VECTOR_DIM = OUTPUT_DIM
# jina-v3 task LoRA adapter. "separation" is optimized for clustering / reranking,
# which matches the downstream UMAP + HDBSCAN visualization use case.
EMBED_TASK = "separation"

# Non-corpus bookkeeping files that must never be treated as documents.
ARTIFACT_BASENAMES = {
    "category_mapping.json",
    "category_mapping_partial.json",
    "category_summary.txt",
    "markdownify_checkpoint.json",
    "segregate_log.json",
    "rollback_segregate.py",
}

# A heading line: one-to-six ``#`` followed by a space. Body/continuation lines
# never start like this, so it reliably terminates a metadata block.
_HEADING_RE = re.compile(r"^#{1,6}\s")

# --------------------------------------------------------------------------- #
# Fused-text recipe (Enhanced-Ontology.md Stage 1)
# --------------------------------------------------------------------------- #
V2_SOURCE = "description_v2"

# Templated modern-German LLM opener families observed at description start
# (case-insensitive, anchored at text start). Only the opener phrase itself is
# stripped; the remainder of the sentence stays.
_TEMPLATE_OPENERS = (
    "Dieser Band",
    "Diese Ausgabe",
    "Das Werk",
    "Die Ausgabe",
    "Die Beilage",
    "Die Zeitung",
    "Der Band",
    "Das Heft",
    "Der Text",
    "Der Roman",
)
# Longest-first so "Dieser Band"/"Diese Ausgabe" win over "Der Band"/"Die Ausgabe".
_OPENER_RE = re.compile(
    r"^\s*(?:" + "|".join(re.escape(o) for o in sorted(_TEMPLATE_OPENERS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)

# ``## Year:`` values are 4-digit years in 3121/3337 files; anything else
# (empty, ranges like ``1893-1895``) falls back to the filename year.
_YEAR_HEADER_RE = re.compile(r"^(\d{4})$")
_YEAR_FILENAME_RE = re.compile(r"_(\d{4})\.md$")
# Trailing date/volume/issue tokens stripped for series identity:
# ``augsburgerallgemeine_094_18400403`` -> ``augsburgerallgemeine``,
# ``alexis_ruhe04_1852`` -> ``alexis_ruhe``, ``nn_nrhz171ii_1848`` -> ``nn_nrhz``.
_SERIES_TAIL_RE = re.compile(r"_?\d+[a-z]*$", re.IGNORECASE)


# --------------------------------------------------------------------------- #
# Data model
# --------------------------------------------------------------------------- #
@dataclass
class Record:
    point_id: str
    parent: str
    category: str
    filepath: str  # relative to repo root
    description: str
    topics: str
    title: str = ""
    author: str = ""
    year: int | None = None
    series_id: str = ""


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
def _unwrap(lines: list[str]) -> str:
    """Rejoin hard-wrapped lines.

    The corpus is wrapped at a fixed column, frequently mid-word (e.g.
    ``Gesellschaftsreform`` / ``en``). Wrap points that fell on a real space keep
    that space on one side, so joining with the empty string and then collapsing
    runs of whitespace reconstructs the original text without inserting spurious
    spaces inside split words.
    """
    joined = "".join(lines)
    return re.sub(r"\s+", " ", joined).strip()


def _extract_block(lines: list[str], start_idx: int) -> str:
    """Collect the text of a metadata block starting at ``lines[start_idx]``.

    ``lines[start_idx]`` is the ``## Heading: inline text`` line. The block
    continues over following lines until the next heading or end of file.
    """
    header = lines[start_idx]
    _, _, inline = header.partition(":")
    block = [inline.rstrip("\n")]
    for line in lines[start_idx + 1:]:
        if _HEADING_RE.match(line):
            break
        block.append(line.rstrip("\n"))
    return _unwrap(block)


# Header keys are matched case-insensitively against the stripped line start.
_HEADERS = {
    "# title:": "title",
    "## author_name:": "author",
    "## year:": "year_raw",
    "## category:": "category_header",
    "## topics:": "topics",
    "## description:": "description",
}


def parse_headers(path: Path) -> dict[str, str]:
    """Extract all six structured headers from a markdown file.

    Returns a dict with keys ``title, author, year_raw, category_header,
    topics, description`` (each ``""`` when absent). Each block runs until the
    next heading line.
    """
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines(keepends=False)
    fields = {key: "" for key in _HEADERS.values()}
    for idx, line in enumerate(lines):
        stripped = line.strip()
        low = stripped.lower()
        for prefix, key in _HEADERS.items():
            if low.startswith(prefix) and not fields[key]:
                fields[key] = _extract_block(lines, idx)
                break
    return fields


def parse_year(header_value: str, filepath: str) -> int | None:
    """Structured year: ``## Year:`` if a clean 4-digit Gregorian value, else
    the filename year ``_(\\d{4})\\.md$``, else ``None``.

    Header values outside the plausible Gregorian range 1400-1999 (e.g. the
    Hebrew-calendar years 5582/5583 in ``hundtradowsky_judenschule*``) are
    treated as unusable and fall back to the filename year.
    """
    m = _YEAR_HEADER_RE.match(header_value.strip())
    if m and 1400 <= int(m.group(1)) <= 1999:
        return int(m.group(1))
    m = _YEAR_FILENAME_RE.search(filepath)
    if m:
        return int(m.group(1))
    return None


def series_id_from_filename(filepath: str) -> str:
    """Filename stem with date/volume/issue digits stripped (series identity).

    ``alexis_ruhe04_1852`` -> ``alexis_ruhe``;
    ``augsburgerallgemeine_094_18400403`` -> ``augsburgerallgemeine``;
    ``nn_nrhz171ii_1848`` -> ``nn_nrhz``.
    """
    stem = Path(filepath).stem
    stem = re.sub(r"_\d{6,8}$", "", stem)  # issue dates (YYYYMMDD / YYMMDD)
    stem = re.sub(r"_\d{4}$", "", stem)    # trailing year
    while True:
        reduced = _SERIES_TAIL_RE.sub("", stem)
        if reduced == stem or not reduced:
            break
        stem = reduced
    return stem


def strip_template_opener(description: str) -> str:
    """Remove an anchored templated opener phrase (e.g. ``Das Werk``) from the
    start of a description; the remainder of the sentence is preserved."""
    return _OPENER_RE.sub("", description, count=1).strip()


def fused_text_v2(description: str, topics: str) -> str:
    """v2 embedding text: template-stripped description fused with the topics
    keyword list (pure theme signal, dilutes template style)."""
    stripped = strip_template_opener(description)
    topics = topics.strip()
    if stripped and topics:
        return f"{stripped} | Themen: {topics}"
    return stripped or f"Themen: {topics}"


def collect_records() -> list[Record]:
    """Walk dta_corpus and build one Record per markdown document."""
    if not CORPUS_ROOT.is_dir():
        sys.exit(f"ERROR: corpus root not found: {CORPUS_ROOT}")

    records: list[Record] = []
    for parent in PARENTS:
        parent_dir = CORPUS_ROOT / parent
        if not parent_dir.is_dir():
            logger.warning("Missing parent directory: %s", parent_dir)
            continue
        for md in sorted(parent_dir.rglob("*.md")):
            if md.name in ARTIFACT_BASENAMES:
                continue
            # category = immediate subfolder under the parent
            try:
                category = md.relative_to(parent_dir).parts[0]
            except (ValueError, IndexError):
                category = parent.lower()
            fields = parse_headers(md)
            description, topics = fields["description"], fields["topics"]
            if not description and not topics:
                continue
            rel = md.relative_to(REPO_ROOT).as_posix()
            records.append(
                Record(
                    point_id=str(uuid.uuid5(uuid.NAMESPACE_URL, rel)),
                    parent=parent,
                    category=category,
                    filepath=rel,
                    description=description,
                    topics=topics,
                    title=fields["title"],
                    author=fields["author"],
                    year=parse_year(fields["year_raw"], md.name),
                    series_id=series_id_from_filename(md.name),
                )
            )
    return records


# --------------------------------------------------------------------------- #
# Embedding
# --------------------------------------------------------------------------- #
def embed_texts(texts: list[str]) -> np.ndarray:
    """Embed texts with jina-embeddings-v3 via sentence-transformers.

    Uses the model's native Matryoshka support (``truncate_dim=OUTPUT_DIM``) so the
    returned vectors are already reduced and re-normalized. Returns an
    ``(N, OUTPUT_DIM)`` float32 array.
    """
    from sentence_transformers import SentenceTransformer

    logger.info("Loading jina-embeddings-v3 %s (first run downloads the model)...", EMBED_MODEL)
    # trust_remote_code is required: jina-v3 ships custom modeling code (task LoRA
    # adapters + Matryoshka head). truncate_dim applies MRL at the model level.
    model = SentenceTransformer(
        EMBED_MODEL,
        trust_remote_code=True,
        truncate_dim=OUTPUT_DIM,
    )
    arr = model.encode(
        texts,
        task=EMBED_TASK,
        batch_size=16,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    ).astype(np.float32)
    if arr.ndim != 2 or arr.shape[1] != VECTOR_DIM:
        sys.exit(f"ERROR: unexpected embedding shape {arr.shape}, expected (*, {VECTOR_DIM})")
    return arr


# --------------------------------------------------------------------------- #
# Cache
# --------------------------------------------------------------------------- #
def _corpus_hash(records: list[Record]) -> str:
    h = hashlib.sha256()
    for rec in records:
        h.update(rec.filepath.encode())
        h.update(b"\0")
    return h.hexdigest()[:16]


def cache_is_fresh(source: str, corpus_hash: str) -> bool:
    meta_path = CACHE_DIR / f"{source}_meta.json"
    emb_path = CACHE_DIR / f"{source}_embeddings.npy"
    if not (meta_path.exists() and emb_path.exists()):
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    return meta.get("corpus_hash") == corpus_hash


def write_cache_v2(subset: list[Record], vectors: np.ndarray, corpus_hash: str) -> None:
    """The description_v2 cache: fused-text embeddings + enriched meta rows.

    Rows carry the fused v2 ``text`` plus the original description/topics and
    the parsed structured headers, so downstream stages need no re-parse.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(CACHE_DIR / f"{V2_SOURCE}_embeddings.npy", vectors)
    meta = {
        "source": V2_SOURCE,
        "variant": "v2",
        "embed_model": EMBED_MODEL,
        "embed_task": EMBED_TASK,
        "dim": OUTPUT_DIM,
        "corpus_hash": corpus_hash,
        "count": len(subset),
        "rows": [
            {
                "point_id": r.point_id,
                "parent": r.parent,
                "category": r.category,
                "filepath": r.filepath,
                "text": fused_text_v2(r.description, r.topics),
                "title": r.title,
                "author": r.author,
                "year": r.year,
                "series_id": r.series_id,
                "description": r.description,
                "topics": r.topics,
            }
            for r in subset
        ],
    }
    (CACHE_DIR / f"{V2_SOURCE}_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("v2 cache written: %d rows", len(subset))


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def _report_v2(records: list[Record]) -> None:
    """Parse/transform report (verification requirement)."""
    from collections import Counter

    n = len(records)
    n_year = sum(1 for r in records if r.year is not None)
    n_title = sum(1 for r in records if r.title)
    n_author = sum(1 for r in records if r.author)
    n_stripped = sum(1 for r in records if strip_template_opener(r.description) != r.description)
    series_sizes = Counter(r.series_id for r in records)
    multi = {s: c for s, c in series_sizes.items() if c > 1}
    logger.info("v2 parse report: %d records", n)
    logger.info("  title=%d  author=%d  year=%d (%.1f%%)", n_title, n_author, n_year, 100.0 * n_year / n)
    logger.info("  template opener stripped: %d/%d (%.1f%%)", n_stripped, n, 100.0 * n_stripped / n)
    logger.info("  series: %d distinct, %d with >1 member, %d points in multi-series",
                len(series_sizes), len(multi), sum(multi.values()))
    for s, c in sorted(multi.items(), key=lambda kv: -kv[1])[:5]:
        logger.info("    %-40s %d", s, c)


def run_v2(recreate: bool = False) -> None:
    """Stage 1: the enriched fused-text embedding cache (no Qdrant)."""
    records = collect_records()
    if not records:
        sys.exit("ERROR: no records parsed from dta_corpus.")

    corpus_hash = _corpus_hash(records)
    _report_v2(records)

    subset = [r for r in records if r.description.strip() or r.topics.strip()]
    if cache_is_fresh(V2_SOURCE, corpus_hash) and not recreate:
        logger.info("v2 cache fresh (%d rows); skipping re-embed.", len(subset))
        return

    texts = [fused_text_v2(r.description, r.topics) for r in subset]
    logger.info("Embedding %d fused v2 texts (jina-v3, task=%s)...", len(texts), EMBED_TASK)
    vectors = embed_texts(texts)
    write_cache_v2(subset, vectors, corpus_hash)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    ap = argparse.ArgumentParser(
        description="Build the description_v2 cache: fused Description + Topics "
                    "text embedded with jina-embeddings-v3 (Matryoshka).")
    ap.add_argument("--recreate", action="store_true",
                    help="Re-embed even when the cache matches the corpus.")
    args = ap.parse_args()
    run_v2(recreate=args.recreate)


if __name__ == "__main__":
    main()

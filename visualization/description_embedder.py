"""Stage 1 of the ontology pipeline: the description_v2 embedding cache.

Parses the headers of every corpus markdown file, strips template openers
from the description, and embeds the description plus topics with jina-v3.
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
# jina-v3 is Matryoshka-trained, so a prefix of the vector still
# works after normalizing; OUTPUT_DIM sets its length (32..1024)
OUTPUT_DIM = 1024
VECTOR_DIM = OUTPUT_DIM
# jina-v3 task adapter; "separation" is made for clustering
EMBED_TASK = "separation"

# bookkeeping files that are not documents
ARTIFACT_BASENAMES = {
    "category_mapping.json",
    "category_mapping_partial.json",
    "category_summary.txt",
    "markdownify_checkpoint.json",
    "segregate_log.json",
    "rollback_segregate.py",
}

# a heading line: 1-6 # and a space; it ends a metadata block
_HEADING_RE = re.compile(r"^#{1,6}\s")

# --------------------------------------------------------------------------- #
# Fused text recipe (Stage 1)
# --------------------------------------------------------------------------- #
V2_SOURCE = "description_v2"

# template openers the LLM often wrote at the start
# of a description; only the opener is removed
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
# longest first, so "Dieser Band" wins over "Der Band"
_OPENER_RE = re.compile(
    r"^\s*(?:" + "|".join(re.escape(o) for o in sorted(_TEMPLATE_OPENERS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)

# ## Year: is a 4-digit year in most files,
# else the year from the file name is used
_YEAR_HEADER_RE = re.compile(r"^(\d{4})$")
_YEAR_FILENAME_RE = re.compile(r"_(\d{4})\.md$")
# strip trailing date, volume or issue parts to get
# the series, e.g. alexis_ruhe04_1852 -> alexis_ruhe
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
    """Join hard-wrapped lines again (the corpus is wrapped mid-word)."""
    joined = "".join(lines)
    return re.sub(r"\s+", " ", joined).strip()


def _extract_block(lines: list[str], start_idx: int) -> str:
    """Collect the text of a metadata block from
    its heading line until the next heading."""
    header = lines[start_idx]
    _, _, inline = header.partition(":")
    block = [inline.rstrip("\n")]
    for line in lines[start_idx + 1:]:
        if _HEADING_RE.match(line):
            break
        block.append(line.rstrip("\n"))
    return _unwrap(block)


# header keys are matched ignoring case
_HEADERS = {
    "# title:": "title",
    "## author_name:": "author",
    "## year:": "year_raw",
    "## category:": "category_header",
    "## topics:": "topics",
    "## description:": "description",
}


def parse_headers(path: Path) -> dict[str, str]:
    """Read the six header fields of a markdown file ("" if missing)."""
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
    """Year from ## Year: if it is a clean 4-digit
    year, else from the file name, else None."""
    m = _YEAR_HEADER_RE.match(header_value.strip())
    if m and 1400 <= int(m.group(1)) <= 1999:
        return int(m.group(1))
    m = _YEAR_FILENAME_RE.search(filepath)
    if m:
        return int(m.group(1))
    return None


def series_id_from_filename(filepath: str) -> str:
    """File name without date, volume or issue
    digits, e.g. alexis_ruhe04_1852 -> alexis_ruhe."""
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
    """Remove a template opener (e.g. "Das
    Werk") from the start of a description."""
    return _OPENER_RE.sub("", description, count=1).strip()


def fused_text_v2(description: str, topics: str) -> str:
    """Embedding text: the stripped description plus the topic keywords."""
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
    """Embed texts with jina-embeddings-v3
    (Matryoshka truncation to OUTPUT_DIM)."""
    from sentence_transformers import SentenceTransformer

    logger.info("Loading jina-embeddings-v3 %s (first run downloads the model)...", EMBED_MODEL)
    # trust_remote_code is needed for the custom code of jina-v3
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
    """Write the description_v2 cache: embeddings plus meta rows."""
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

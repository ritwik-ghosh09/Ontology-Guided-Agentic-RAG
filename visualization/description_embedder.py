"""
Parse ``## Description:`` and ``## Topics:`` blocks from every Markdown file under
``dta_corpus``, embed each text source with jina-embeddings-v3
(``jinaai/jina-embeddings-v3``) using native Matryoshka Representation Learning
(MRL) to produce ``OUTPUT_DIM``-dimensional vectors, upsert the vectors into local
Qdrant, and cache embeddings + metadata to disk so the Dash app can re-cluster
without re-embedding.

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
SOURCES = ["description", "topics"]

EMBED_MODEL = "jinaai/jina-embeddings-v3"
# jina-v3 is Matryoshka-trained: any prefix of the native 1024-dim vector remains
# meaningful once re-normalized. OUTPUT_DIM selects the retained prefix length
# (valid values 32..1024). The Qdrant collections are sized to this dimension.
OUTPUT_DIM = 1024
VECTOR_DIM = OUTPUT_DIM
# jina-v3 task LoRA adapter. "separation" is optimized for clustering / reranking,
# which matches the downstream UMAP + HDBSCAN visualization use case.
EMBED_TASK = "separation"
QDRANT_URL = "http://localhost:6333"
COLLECTION = {"description": "dta_descriptions", "topics": "dta_topics"}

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


def parse_file(path: Path) -> tuple[str, str]:
    """Return ``(description, topics)`` extracted from a markdown file."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines(keepends=False)
    description = ""
    topics = ""
    for idx, line in enumerate(lines):
        stripped = line.strip()
        low = stripped.lower()
        if low.startswith("## description:") and not description:
            description = _extract_block(lines, idx)
        elif low.startswith("## topics:") and not topics:
            topics = _extract_block(lines, idx)
    return description, topics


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
            description, topics = parse_file(md)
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
# Qdrant
# --------------------------------------------------------------------------- #
def upsert_qdrant(source: str, subset: list[Record], vectors: np.ndarray, recreate: bool) -> None:
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, PointStruct, VectorParams

    client = QdrantClient(url=QDRANT_URL, timeout=120)
    name = COLLECTION[source]
    existing = [c.name for c in client.get_collections().collections]
    if name in existing and recreate:
        client.delete_collection(name)
        existing.remove(name)
    if name not in existing:
        client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=VECTOR_DIM, distance=Distance.COSINE),
        )

    points = []
    for rec, vec in zip(subset, vectors):
        text = getattr(rec, source)
        points.append(
            PointStruct(
                id=rec.point_id,
                vector=vec.tolist(),
                payload={
                    "parent": rec.parent,
                    "category": rec.category,
                    "filepath": rec.filepath,
                    "text": text,
                },
            )
        )
    for i in range(0, len(points), 256):
        client.upsert(collection_name=name, points=points[i:i + 256])
    count = client.count(collection_name=name).count
    logger.info("Qdrant '%s': upserted %d points (collection count=%d)", name, len(points), count)


# --------------------------------------------------------------------------- #
# Cache
# --------------------------------------------------------------------------- #
def _corpus_hash(records: list[Record]) -> str:
    h = hashlib.sha256()
    for rec in records:
        h.update(rec.filepath.encode())
        h.update(b"\0")
    return h.hexdigest()[:16]


def write_cache(source: str, subset: list[Record], vectors: np.ndarray, corpus_hash: str) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(CACHE_DIR / f"{source}_embeddings.npy", vectors)
    meta = {
        "source": source,
        "corpus_hash": corpus_hash,
        "count": len(subset),
        "rows": [
            {
                "point_id": r.point_id,
                "parent": r.parent,
                "category": r.category,
                "filepath": r.filepath,
                "text": getattr(r, source),
            }
            for r in subset
        ],
    }
    (CACHE_DIR / f"{source}_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("Cache written for '%s': %d rows", source, len(subset))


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


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def run(recreate: bool = False, skip_qdrant: bool = False) -> None:
    records = collect_records()
    if not records:
        sys.exit("ERROR: no records parsed from dta_corpus.")

    corpus_hash = _corpus_hash(records)

    # Per-parent parse report (verification requirement).
    from collections import Counter
    desc_by_parent: Counter = Counter()
    top_by_parent: Counter = Counter()
    for r in records:
        if r.description:
            desc_by_parent[r.parent] += 1
        if r.topics:
            top_by_parent[r.parent] += 1
    logger.info("Parsed %d documents total.", len(records))
    for p in PARENTS:
        logger.info("  %-18s descriptions=%-5d topics=%-5d", p, desc_by_parent[p], top_by_parent[p])

    for source in SOURCES:
        subset = [r for r in records if getattr(r, source).strip()]
        if not subset:
            logger.warning("No non-empty '%s' texts; skipping.", source)
            continue

        if cache_is_fresh(source, corpus_hash) and not recreate:
            logger.info("Cache fresh for '%s' (%d rows); skipping re-embed.", source, len(subset))
            vectors = np.load(CACHE_DIR / f"{source}_embeddings.npy")
        else:
            texts = [getattr(r, source) for r in subset]
            logger.info("Embedding %d '%s' texts...", len(texts), source)
            vectors = embed_texts(texts)
            write_cache(source, subset, vectors, corpus_hash)

        if not skip_qdrant:
            try:
                upsert_qdrant(source, subset, vectors, recreate)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Qdrant upsert failed for '%s': %s", source, exc)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    ap = argparse.ArgumentParser(description="Embed dta_corpus Description/Topics with jina-embeddings-v3 (Matryoshka).")
    ap.add_argument("--recreate", action="store_true", help="Force re-embed and recreate collections.")
    ap.add_argument("--skip-qdrant", action="store_true", help="Only build the disk cache.")
    args = ap.parse_args()
    run(recreate=args.recreate, skip_qdrant=args.skip_qdrant)


if __name__ == "__main__":
    main()

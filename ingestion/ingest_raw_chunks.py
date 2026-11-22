"""
Raw-chunk Layer-2 index (2026-10-18): the hybrid search matches the raw
``Text_Chunk`` instead of its ``### `` summary.

Builds the ``chunks_raw`` collection on the LOCAL Qdrant (``L2_QDRANT_URL``,
default http://127.0.0.1:6343 — the ``qdrant-l2`` service of
docker-compose.yml). The Qdrant Cloud free tier that holds ``chunks``,
``descriptions`` and ``metatheme_concepts`` (1 core, ~1.1 GB RAM, ~3.9 GB
disk, ~2.9 GB used) has no room for a raw-text index; those collections and
the jina-v3 lanes stay where they are.

Per point (same uuid5 id and payload as the ``chunks`` point of the chunk):
- ``dense`` — a MULTIVECTOR (MaxSim): one Qwen3-Embedding-4B vector (FAU
  gateway, Matryoshka-cut to ``--dim``) per ``retrieval.text_windows``
  window of the raw text — most chunks are one window; a long chunk
  matches by its best window, so a mention deep inside it stays reachable;
- ``bm25`` — FastEmbed BM25 (German stemmer + stop list) over the whole
  raw text; the collection's IDF modifier supplies the IDF at query time.

The index parameters (model, dim, windows, BM25 avg_len, point count) are
written to ``config/l2_raw_index.json``; ``retrieval.embeddings`` reads
them back so ingest and query always agree. Resumable: finished files are
checkpointed in ``ingestion/checkpoints/chunks_raw_done.json``.

Usage:
    .venv/bin/python ingestion/ingest_raw_chunks.py [--workers 8] [--dim 1024]
        [--limit N] [--recreate]
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import logging
import os
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qdrant_client import QdrantClient  # noqa: E402
from qdrant_client.models import (  # noqa: E402
    Distance,
    Modifier,
    MultiVectorComparator,
    MultiVectorConfig,
    OptimizersConfigDiff,
    PayloadSchemaType,
    PointStruct,
    SparseIndexParams,
    SparseVectorParams,
    VectorParams,
)

from ingestion.qdrant_uploader import point_id_for  # noqa: E402
from ingestion.run_ingestion import CHECKPOINT_DIR, CORPUS_DIR, parse_markdown  # noqa: E402
from retrieval.embeddings import (  # noqa: E402
    DEFAULT_RAW_DENSE_MODEL,
    DEFAULT_RAW_SPARSE_LANGUAGE,
    DEFAULT_RAW_SPARSE_MODEL,
    RAW_INDEX_CONFIG,
    RawDenseEmbedder,
    RawSparseEmbedder,
    raw_index_config,
)
from retrieval.text_windows import MAX_WINDOWS, WINDOW_CHARS, WINDOW_OVERLAP, windows  # noqa: E402

logger = logging.getLogger("ingest_raw_chunks")

DENSE = "dense"
SPARSE = "bm25"
BM25_MAX_CHARS = 400_000     # tokenization cap for the few book-sized chunks
REQUEST_WINDOWS = 32         # windows per embeddings request
CKPT = CHECKPOINT_DIR / "chunks_raw_done.json"


def l2_client() -> QdrantClient:
    from dotenv import load_dotenv

    load_dotenv(REPO_ROOT / ".env")
    return QdrantClient(
        url=os.getenv("L2_QDRANT_URL", "http://127.0.0.1:6343"),
        api_key=os.getenv("L2_QDRANT_API_KEY") or None,
        timeout=300,
    )


def collection_name() -> str:
    return os.getenv("L2_CHUNKS_COLLECTION", "chunks_raw")


def create_collection(client: QdrantClient, name: str, dim: int,
                      recreate: bool) -> None:
    if client.collection_exists(name):
        if not recreate:
            return
        client.delete_collection(name)
    client.create_collection(
        name,
        vectors_config={DENSE: VectorParams(
            size=dim, distance=Distance.COSINE,
            multivector_config=MultiVectorConfig(
                comparator=MultiVectorComparator.MAX_SIM),
        )},
        sparse_vectors_config={SPARSE: SparseVectorParams(
            modifier=Modifier.IDF, index=SparseIndexParams(on_disk=False),
        )},
        # bulk load first, HNSW afterwards (re-enabled in finalize())
        optimizers_config=OptimizersConfigDiff(indexing_threshold=0),
    )
    for key, schema in (("ID", PayloadSchemaType.KEYWORD),
                        ("chunk_index", PayloadSchemaType.INTEGER),
                        ("Year", PayloadSchemaType.INTEGER),
                        ("Author_Name", PayloadSchemaType.KEYWORD),
                        ("Category", PayloadSchemaType.KEYWORD),
                        ("Topics", PayloadSchemaType.KEYWORD)):
        client.create_payload_index(name, key, field_schema=schema)


def corpus_files(limit: int | None) -> list[str]:
    files = sorted(str(p.relative_to(REPO_ROOT)) for p in CORPUS_DIR.rglob("*.md"))
    return files[:limit] if limit else files


def bm25_avg_len(files: list[str], every: int = 7) -> float:
    """Corpus mean of the processed BM25 token count (every 7th chunk)."""
    sp = RawSparseEmbedder(avg_len=256.0)
    total = n = 0
    k = 0
    for rel in files:
        doc = parse_markdown(rel)
        for ch in (doc.chunks if doc else []):
            k += 1
            if k % every:
                continue
            total += sp.token_length(ch.text[:BM25_MAX_CHARS])
            n += 1
    return total / max(n, 1)


def write_config(**kw) -> None:
    cfg = raw_index_config()
    cfg.update(kw)
    RAW_INDEX_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    RAW_INDEX_CONFIG.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")


def build_points(docs, dense: RawDenseEmbedder,
                 sparse: RawSparseEmbedder) -> list[PointStruct]:
    """Points for a group of parsed docs: windows → dense multivector,
    whole text → BM25, payload as in the ``chunks`` collection."""
    chunks = [(doc, ch) for doc in docs for ch in doc.chunks]
    wins = [windows(ch.text) for _, ch in chunks]
    flat = [w for ws in wins for w in ws]
    vecs: list[list[float]] = []
    for i in range(0, len(flat), REQUEST_WINDOWS):
        vecs.extend(dense.embed_passages(flat[i:i + REQUEST_WINDOWS]))
    svecs = sparse.embed_documents([ch.text[:BM25_MAX_CHARS] for _, ch in chunks])
    points, j = [], 0
    for (doc, ch), ws, sv in zip(chunks, wins, svecs):
        mv = vecs[j:j + len(ws)]
        j += len(ws)
        payload = {
            "ID": doc.rel_path, "Title": doc.title, "Category": doc.category,
            "Topics": doc.topics, "Text_Chunk": ch.text,
            "chunk_index": ch.index, "n_windows": len(ws),
        }
        if doc.author:
            payload["Author_Name"] = doc.author
        if doc.year is not None:
            payload["Year"] = doc.year
        points.append(PointStruct(
            id=point_id_for(f"{doc.rel_path}#{ch.index}"),
            vector={DENSE: mv, SPARSE: sv},
            payload=payload,
        ))
    return points


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8,
                    help="concurrent embedding requests (FAU gateway)")
    ap.add_argument("--dim", type=int, default=1024)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--recreate", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    files = corpus_files(args.limit)
    name = collection_name()
    client = l2_client()
    if args.recreate and CKPT.exists():
        CKPT.unlink()
    cfg = raw_index_config()
    if args.recreate or not cfg.get("bm25_avg_len"):
        t0 = time.time()
        avg = bm25_avg_len(files)
        logger.info("BM25 avg_len = %.1f processed tokens (%.0f s)", avg, time.time() - t0)
        write_config(
            collection=name, dense_model=DEFAULT_RAW_DENSE_MODEL,
            dense_dim=args.dim, dense_vector=DENSE, dense_multivector="max_sim",
            window_chars=WINDOW_CHARS, window_overlap=WINDOW_OVERLAP,
            max_windows=MAX_WINDOWS, sparse_model=DEFAULT_RAW_SPARSE_MODEL,
            sparse_language=DEFAULT_RAW_SPARSE_LANGUAGE, sparse_vector=SPARSE,
            bm25_avg_len=round(avg, 2), bm25_k=1.2, bm25_b=0.75,
            bm25_max_chars=BM25_MAX_CHARS,
        )
    create_collection(client, name, args.dim, args.recreate)

    done: set[str] = set(json.loads(CKPT.read_text())) if CKPT.exists() else set()
    todo = [f for f in files if f not in done]
    logger.info("%d files to index (%d done)", len(todo), len(done))
    dense = RawDenseEmbedder(dim=args.dim)
    sparse = RawSparseEmbedder()
    lock = threading.Lock()

    groups = [[rel] for rel in todo]   # one file per task (~141 chunks)

    stats = {"points": 0, "files": 0}
    t0 = time.time()

    def run(group: list[str]) -> None:
        docs = [d for d in (parse_markdown(r) for r in group) if d and d.chunks]
        pts = build_points(docs, dense, sparse) if docs else []
        for i in range(0, len(pts), 128):
            client.upsert(name, points=pts[i:i + 128], wait=True)
        with lock:
            done.update(group)
            stats["points"] += len(pts)
            stats["files"] += len(group)
            if stats["files"] % 50 < len(group):
                tmp = CKPT.with_suffix(".tmp")
                tmp.write_text(json.dumps(sorted(done)))
                tmp.replace(CKPT)
                dt = time.time() - t0
                logger.info("%d/%d files | %d points | %.0f pts/s",
                            stats["files"], len(todo), stats["points"],
                            stats["points"] / max(dt, 1e-9))

    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for f in cf.as_completed([ex.submit(run, g) for g in groups]):
            f.result()
    CKPT.write_text(json.dumps(sorted(done)))

    client.update_collection(
        name, optimizer_config=OptimizersConfigDiff(indexing_threshold=20000))
    count = client.count(name, exact=True).count
    write_config(n_points=count,
                 built_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    logger.info("done: %d points in %s (%.0f s)", count, name, time.time() - t0)


if __name__ == "__main__":
    main()

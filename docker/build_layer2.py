"""Build the Layer-2 index on first start (the l2-index service).

docker-compose.yml runs this once before the chat. It checks the local Qdrant
(L2_QDRANT_URL) for the parts of the index the chat reads, and builds only the
missing ones with the ingestion scripts of the thesis, in this order:

  1. chunks_raw         ingestion/ingest_raw_chunks.py
                        (Qwen3-Embedding-4B MaxSim windows + German BM25)
  2. chunks_ctx light   ingestion/ingest_context_chunks.py --phase light
                        (context-header summary vector + contextual BM25)
  3. chunks_ctx dense   ingestion/ingest_context_chunks.py --phase dense
                        (contextual MaxSim windows)

The embeddings come from the FAU gateway (OPENAI_API_KEY); BM25 and the
index parameters (BM25 avg_len, windows, dimension) are those of
config/l2_raw_index.json and config/l2_ctx_index.json, so the rebuilt index
matches the one of the evaluation runs. A first build takes hours. The scripts
checkpoint finished files (INGEST_CHECKPOINT_DIR, on the state volume), so a
stopped build resumes where it ended. A complete index is detected in about a
second, and the service exits at once.

Environment: L2_QDRANT_URL, OPENAI_API_KEY, INGEST_CHECKPOINT_DIR,
L2_INDEX_WORKERS (concurrent embedding requests, default 8), L2_INDEX_LIMIT
(index only the first N corpus files; for tests).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

LIMIT = int(os.getenv("L2_INDEX_LIMIT") or 0) or None
WORKERS = os.getenv("L2_INDEX_WORKERS") or "8"
RAW = os.getenv("L2_CHUNKS_COLLECTION", "chunks_raw")
CTX = os.getenv("L2_CTX_COLLECTION", "chunks_ctx")
ATTEMPTS = 3

# (label, script + args, collection, vector every point must carry,
#  checkpoint file of the script)
PHASES = [
    ("chunks_raw", ["ingestion/ingest_raw_chunks.py"], RAW, "dense",
     "chunks_raw_done.json"),
    ("chunks_ctx light", ["ingestion/ingest_context_chunks.py", "--phase",
                          "light"], CTX, "summary", "chunks_ctx_light_done.json"),
    ("chunks_ctx dense", ["ingestion/ingest_context_chunks.py", "--phase",
                          "dense"], CTX, "dense", "chunks_ctx_dense_done.json"),
]


def log(msg: str) -> None:
    print(f"[l2-index] {msg}", flush=True)


def connect():
    from qdrant_client import QdrantClient

    url = os.getenv("L2_QDRANT_URL", "http://127.0.0.1:6343")
    client = QdrantClient(url=url, api_key=os.getenv("L2_QDRANT_API_KEY") or None,
                          timeout=300)
    last = None
    for _ in range(60):
        try:
            client.get_collections()
            log(f"Qdrant at {url}")
            return client
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(2)
    raise SystemExit(f"[l2-index] Qdrant at {url} not reachable: {last}")


def with_vector(client, collection: str, vector: str) -> int:
    """Points of ``collection`` that carry ``vector`` (0 without it)."""
    from qdrant_client.models import Filter, HasVectorCondition

    if not client.collection_exists(collection):
        return 0
    return client.count(collection, exact=True, count_filter=Filter(
        must=[HasVectorCondition(has_vector=vector)])).count


def corpus_points() -> int:
    """Chunks of the corpus files the scripts index (all, or the first N)."""
    from ingestion.ingest_raw_chunks import corpus_files
    from ingestion.run_ingestion import parse_markdown

    files = corpus_files(LIMIT)
    return sum(len(d.chunks) for d in map(parse_markdown, files) if d)


def complete(client, expected: int) -> bool:
    return all(with_vector(client, coll, vec) >= expected
               for _, _, coll, vec, _ in PHASES)


def seed_checkpoints(ckpt_dir: Path) -> None:
    """The NER cache of the context headers ships with the repository;
    without it the light phase would need spaCy and de_core_news_md."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cache = REPO / "ingestion/checkpoints/summary_names.json"
    if cache.exists() and not (ckpt_dir / cache.name).exists():
        shutil.copyfile(cache, ckpt_dir / cache.name)


def run_phase(client, label, cmd, coll, vec, ckpt, expected, ckpt_dir) -> None:
    for attempt in range(1, ATTEMPTS + 1):
        have = with_vector(client, coll, vec)
        if have >= expected:
            log(f"{label}: complete ({have} points)")
            return
        # a checkpoint that lists files whose points are missing (wiped
        # storage, or a run the scripts consider finished) is reset
        if have == 0 or attempt > 1:
            (ckpt_dir / ckpt).unlink(missing_ok=True)
        log(f"{label}: {have}/{expected} points, building "
            f"(attempt {attempt}/{ATTEMPTS})")
        args = [sys.executable, *cmd, "--workers", WORKERS]
        if LIMIT:
            args += ["--limit", str(LIMIT)]
        code = subprocess.call(args, cwd=REPO)
        if code:
            log(f"{label}: script exited with {code}")
            time.sleep(30 * attempt)
    have = with_vector(client, coll, vec)
    if have < expected:
        raise SystemExit(f"[l2-index] {label}: {have}/{expected} points after "
                         f"{ATTEMPTS} attempts")
    log(f"{label}: complete ({have} points)")


def main() -> None:
    t0 = time.time()
    client = connect()
    ckpt_dir = Path(os.getenv("INGEST_CHECKPOINT_DIR")
                    or REPO / "ingestion/checkpoints")
    # fast path: the point count of the index config (the full corpus)
    if not LIMIT:
        cfg = json.loads((REPO / "config/l2_raw_index.json").read_text())
        if cfg.get("n_points") and complete(client, int(cfg["n_points"])):
            log(f"index complete ({cfg['n_points']} points), nothing to build")
            return
    expected = corpus_points()
    log(f"corpus: {expected} chunks"
        + (f" in the first {LIMIT} files" if LIMIT else ""))
    if complete(client, expected):
        log("index complete, nothing to build")
        return
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("[l2-index] OPENAI_API_KEY (FAU gateway) is needed to "
                         "embed the corpus")
    seed_checkpoints(ckpt_dir)
    log("building the Layer-2 index; a first build takes hours (FAU "
        "embeddings), progress below, resumable after a stop")
    for phase in PHASES:
        run_phase(client, *phase, expected, ckpt_dir)
    log(f"index built in {(time.time() - t0) / 3600:.1f} h")


if __name__ == "__main__":
    main()

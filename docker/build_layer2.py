"""Fill the local Qdrant on first start (the l2-index service).

docker-compose.yml runs this once before the chat. It checks the Qdrant at
L2_QDRANT_URL for every collection the chat reads and adds only what is
missing:

  Layer 1   descriptions, metatheme_concepts
            loaded from data/layer1/ (seconds; docker/layer1.py)
  Layer 2   chunks_raw, chunks_ctx
            restored from the release snapshots listed in
            config/l2_snapshots.json: a ~7.4 GB download, then about a minute
            (docker/l2_snapshots.py). Only if that fails, or with
            L2_SNAPSHOT=off, the ingestion scripts of the thesis build them
            from the corpus, in this order:

  1. chunks_raw         ingestion/ingest_raw_chunks.py
                        (Qwen3-Embedding-4B MaxSim windows + German BM25)
  2. chunks_ctx light   ingestion/ingest_context_chunks.py --phase light
                        (context-header summary vector + contextual BM25)
  3. chunks_ctx dense   ingestion/ingest_context_chunks.py --phase dense
                        (contextual MaxSim windows)

The build takes about four hours and needs the FAU gateway (OPENAI_API_KEY)
for the embeddings; BM25 and the index parameters (BM25 avg_len, windows,
dimension) are those of config/l2_raw_index.json and config/l2_ctx_index.json,
so a rebuilt index matches the one of the evaluation runs (dense cosine
>= 0.9999; a restored snapshot is identical). Downloads and builds resume
after a stop. A complete index is detected in about a second, and the service
exits at once.

Environment: L2_QDRANT_URL, L2_QDRANT_API_KEY, L2_SNAPSHOT (auto = restore,
build if that fails; off = always build), L2_SNAPSHOT_BASE_URL (a mirror of
the release files), L2_SNAPSHOT_DIR (download directory, default
<CHAT_STATE_DIR>/l2_snapshots), LAYER1_LOAD (auto | off), OPENAI_API_KEY,
INGEST_CHECKPOINT_DIR, L2_INDEX_WORKERS (concurrent embedding requests of a
build, default 8), L2_INDEX_LIMIT (build only the first N corpus files; for
tests, never restores).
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

LIMIT = int(os.getenv("L2_INDEX_LIMIT") or 0) or None
WORKERS = os.getenv("L2_INDEX_WORKERS") or "8"
RAW = os.getenv("L2_CHUNKS_COLLECTION", "chunks_raw")
CTX = os.getenv("L2_CTX_COLLECTION", "chunks_ctx")
SNAPSHOT = (os.getenv("L2_SNAPSHOT") or "auto").lower()
LAYER1 = (os.getenv("LAYER1_LOAD") or "auto").lower()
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


def collection_complete(client, coll: str, expected: int) -> bool:
    return all(with_vector(client, c, vec) >= expected
               for _, _, c, vec, _ in PHASES if c == coll)


def complete(client, expected: int) -> bool:
    return all(collection_complete(client, coll, expected)
               for coll in (RAW, CTX))


def ensure_layer1(client) -> None:
    """Layer 1 (descriptions, metatheme_concepts) from data/layer1/."""
    import layer1

    if LAYER1 == "off":
        log("Layer 1: not loaded (LAYER1_LOAD=off)")
        return
    if not (layer1.DATA_DIR / "descriptions.config.json").exists():
        log("Layer 1: data/layer1/ missing, not loaded")
        return
    layer1.load(client, log=log)


def restore_from_release(client, expected: int) -> None:
    """Restore every incomplete Layer-2 collection from the release
    snapshots; a failure is logged and leaves the collection to the build."""
    import l2_snapshots

    manifest = l2_snapshots.load_manifest()
    if not manifest:
        log("no release snapshots listed (config/l2_snapshots.json)")
        return
    url = os.getenv("L2_QDRANT_URL", "http://127.0.0.1:6343").rstrip("/")
    for coll in (RAW, CTX):
        if collection_complete(client, coll, expected):
            log(f"{coll}: complete")
            continue
        if coll not in manifest.get("collections", {}):
            log(f"{coll}: not in the release, will be built")
            continue
        try:
            l2_snapshots.restore(url, coll, manifest,
                                 api_key=os.getenv("L2_QDRANT_API_KEY") or None,
                                 log=log)
        except Exception as exc:  # noqa: BLE001 — the build is the fallback
            log(f"{coll}: restore from the release failed ({exc}); "
                "falling back to the build from the corpus")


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
    ensure_layer1(client)
    ckpt_dir = Path(os.getenv("INGEST_CHECKPOINT_DIR")
                    or REPO / "ingestion/checkpoints")
    if not LIMIT:
        # fast path: the point count of the index config (the full corpus)
        cfg = json.loads((REPO / "config/l2_raw_index.json").read_text())
        n_points = int(cfg.get("n_points") or 0)
        if n_points and complete(client, n_points):
            log(f"index complete ({n_points} points), nothing to do")
            return
        if n_points and SNAPSHOT != "off":
            restore_from_release(client, n_points)
            if complete(client, n_points):
                log(f"index restored from the release in "
                    f"{(time.time() - t0) / 60:.1f} min")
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
    log("building the Layer-2 index from the corpus; this takes hours (FAU "
        "embeddings), progress below, resumable after a stop")
    for phase in PHASES:
        run_phase(client, *phase, expected, ckpt_dir)
    log(f"index built in {(time.time() - t0) / 3600:.1f} h")


if __name__ == "__main__":
    main()

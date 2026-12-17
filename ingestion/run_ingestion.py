"""Ingestion pipeline: parse the markdown files, embed them with
jina-v3 (dense) and BM42 (sparse), and upload them to Qdrant.

Collections: descriptions (one point per file), chunks (one point
per chunk summary) and metatheme_concepts (ontology concepts).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dotenv import load_dotenv

load_dotenv(REPO_ROOT / ".env")

logger = logging.getLogger("ingestion")

CORPUS_DIR = REPO_ROOT / "dta_corpus"
# resume state and caches; INGEST_CHECKPOINT_DIR
# moves them out of the source tree
CHECKPOINT_DIR = Path(os.getenv("INGEST_CHECKPOINT_DIR")
                      or REPO_ROOT / "ingestion" / "checkpoints")
V3_NODES_JSON = REPO_ROOT / "visualization" / "concept_pipeline" / "out" / "v3_nodes.json"

WORKER_TORCH_THREADS = 2   # CPU threads per worker (8 workers x 2 = 16 cores)
CHUNK_TARGET_PER_BATCH = 1200   # pack docs until ~this many chunks per batch

_HDR_RE = re.compile(r"^##\s+([A-Za-z_]+):\s*(.*)$")
_TITLE_RE = re.compile(r"^#\s+Title:\s*(.*)$")
# chunk number prefix "#12 " added by
# number_chunk_headings.py, not part of the summary
CHUNK_NO_RE = re.compile(r"^#\d+\s+")


# --------------------------------------------------------------------------- #
# Markdown parsing: header, description and chunks
# --------------------------------------------------------------------------- #
@dataclass
class Chunk:
    index: int
    summary: str
    text: str


@dataclass
class Doc:
    rel_path: str            # repo-root-relative, == payload.ID == cache filepath
    title: str
    author: str | None
    year: int | None
    category: str
    topics: list[str]
    description: str
    chunks: list[Chunk] = field(default_factory=list)


def _split_topics(raw: str) -> list[str]:
    return [t.strip() for t in raw.split(",") if t.strip()]


def parse_markdown(rel_path: str, root: Path = REPO_ROOT) -> Doc | None:
    """Parse one corpus markdown file into header + description + chunks."""
    path = root / rel_path
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        logger.warning("Cannot read %s", rel_path)
        return None

    title, author, year_raw, category = "", None, "", ""
    topics: list[str] = []
    description_lines: list[str] = []
    chunks: list[Chunk] = []
    in_description = False

    lines = text.splitlines()
    i = 0
    cur_summary: str | None = None
    cur_body: list[str] = []

    def _flush(summary: str | None, body: list[str]) -> None:
        if summary is not None and body:
            chunks.append(
                Chunk(index=len(chunks), summary=summary,
                      text="\n".join(body).strip())
            )

    while i < len(lines):
        line = lines[i]
        m = _TITLE_RE.match(line)
        if m:
            title = m.group(1).strip()
            i += 1
            continue
        m = _HDR_RE.match(line)
        if m and not in_description:
            key, val = m.group(1), m.group(2).strip()
            if key == "Author_Name":
                author = val or None
            elif key == "Year":
                year_raw = val
            elif key == "Category":
                category = val
            elif key == "Topics":
                topics = _split_topics(val)
            elif key == "Description":
                description_lines.append(val)
                in_description = True
            i += 1
            continue
        if line.startswith("### "):
            _flush(cur_summary, cur_body)
            cur_summary = CHUNK_NO_RE.sub("", line[4:].strip(), count=1)
            cur_body = []
            in_description = False
            i += 1
            continue
        if in_description:
            if line.startswith("## "):
                in_description = False
                continue
            description_lines.append(line)
        else:
            cur_body.append(line)
        i += 1
    _flush(cur_summary, cur_body)

    year = int(year_raw[:4]) if re.match(r"\d{4}", year_raw or "") else None
    description = re.sub(r"\s+", " ", " ".join(description_lines)).strip()
    if not description:
        logger.warning("No ## Description in %s", rel_path)
    return Doc(
        rel_path=rel_path, title=title or Path(rel_path).stem, author=author,
        year=year, category=category or "unknown", topics=topics,
        description=description, chunks=chunks,
    )


# --------------------------------------------------------------------------- #
# Workers (each process builds its own models + Qdrant client)
# --------------------------------------------------------------------------- #
def _load_v3_concepts() -> list[dict]:
    with open(V3_NODES_JSON, encoding="utf-8") as f:
        data = json.load(f)
    nodes = data["nodes"]
    assert len(nodes) == 243, f"v3_nodes.json: expected 243 nodes, got {len(nodes)}"
    return nodes


def _concept_text(node: dict) -> str:
    parts = [node.get("concept") or "", node.get("definition") or ""]
    parts.extend(node.get("alternatives") or [])
    parts.append(node.get("concept_de") or "")
    parts.extend(node.get("alternatives_de") or [])
    return "\n".join(p for p in parts if p)


def _concept_text_de(node: dict) -> str:
    """Homogeneous German concept text for the ``dense_de`` named vector."""
    parts = [node.get("concept_de") or "", node.get("definition_de") or ""]
    parts.extend(node.get("alternatives_de") or [])
    return "\n".join(p for p in parts if p)


def _get_uploader():
    from ingestion.qdrant_uploader import QdrantUploader

    return QdrantUploader()


def ingest_descriptions(batch_size: int = 256, limit: int | None = None) -> int:
    """Stage 1: embed each description and upload it to descriptions."""
    from ingestion.qdrant_uploader import QdrantUploader
    from retrieval.embeddings import DenseEmbedder

    uploader = QdrantUploader()
    dense = DenseEmbedder()
    files = sorted(
        str(p.relative_to(REPO_ROOT)) for p in CORPUS_DIR.rglob("*.md")
    )
    if limit:
        files = files[:limit]
    logger.info("Stage descriptions: %d files", len(files))

    points = []
    for idx, rel in enumerate(files):
        doc = parse_markdown(rel)
        if doc is None or not doc.description:
            continue
        points.append((doc, doc.description))
        if len(points) >= batch_size or idx == len(files) - 1:
            texts = [d for _, d in points]
            vecs = dense.embed_passages(texts)
            up = []
            for (doc, _), vec in zip(points, vecs):
                up.append(
                    QdrantUploader.build_description_point(
                        doc.rel_path, vec, doc.title, doc.author, doc.year,
                        doc.category, doc.topics,
                    )
                )
            uploader.upsert_descriptions(up)
            logger.info("descriptions: %d/%d upserted", idx + 1, len(files))
            points = []
    return len(files)


def ingest_concepts() -> int:
    """Stage 3: embed the concept texts
    and upload them to metatheme_concepts."""
    from ingestion.qdrant_uploader import QdrantUploader, point_id_for
    from qdrant_client.models import PointStruct
    from retrieval.embeddings import DenseEmbedder

    uploader = QdrantUploader()
    dense = DenseEmbedder()
    nodes = _load_v3_concepts()

    points = []
    vecs = dense.embed_passages([_concept_text(n) for n in nodes])
    de_texts = [_concept_text_de(n) for n in nodes]
    de_idx = [i for i, t in enumerate(de_texts) if t]
    de_vecs = dict(zip(
        de_idx, dense.embed_passages([de_texts[i] for i in de_idx])
    ))
    for i, (node, vec) in enumerate(zip(nodes, vecs)):
        payload = {
            "concept_id": node["concept_id"],
            "granularity": node.get("granularity", "parent"),
            "parent_concept": node.get("parent_concept"),
            "theme_color": node.get("theme_color"),
            "theme_color_group": node.get("theme_color_group"),
            "concept": node.get("concept"),
            "definition": node.get("definition"),
            "concept_de": node.get("concept_de"),
            "definition_de": node.get("definition_de"),
            "definition_de_source": node.get("definition_de_source"),
            "member_count": node.get("member_count", 0),
            "member_filepaths": node.get("member_filepaths", []),
            "nli_entailment_rate": node.get("nli_entailment_rate"),
            "status": node.get("status"),
        }
        points.append(
            PointStruct(
                id=point_id_for(f"concept::{node['concept_id']}"),
                vector=(
                    {"dense": vec, "dense_de": de_vecs[i]}
                    if i in de_vecs else {"dense": vec}
                ),
                payload=payload,
            )
        )
    uploader.upsert_metathemes(points)
    logger.info("Stage concepts: %d points upserted", len(points))
    return len(points)


def _chunk_worker_main(queue, result_queue, worker_id: int):
    """Worker process for the chunk stage: embed summaries and upload batches.

    Each worker limits torch to WORKER_TORCH_THREADS threads.
    """
    os.environ.setdefault("OMP_NUM_THREADS", str(WORKER_TORCH_THREADS))
    os.environ.setdefault("MKL_NUM_THREADS", str(WORKER_TORCH_THREADS))

    import multiprocessing as mp

    import torch

    torch.set_num_threads(WORKER_TORCH_THREADS)

    from ingestion.qdrant_uploader import QdrantUploader
    from qdrant_client.models import PointStruct
    from retrieval.embeddings import DenseEmbedder, SparseEmbedder

    dense = DenseEmbedder()
    sparse = SparseEmbedder()
    uploader = QdrantUploader()
    n_done = 0
    while True:
        item = queue.get()
        if item is None:
            result_queue.put(("done", worker_id, n_done))
            return
        batch_id, docs = item
        try:
            points = []
            summaries = []
            for doc in docs:
                for chunk in doc.chunks:
                    summaries.append(chunk.summary or chunk.text[:512])
            svecs = sparse.embed_documents(summaries)
            dvecs = dense.embed_passages(summaries)
            i = 0
            for doc in docs:
                for chunk in doc.chunks:
                    sv = svecs[i]
                    points.append(
                        QdrantUploader.build_chunk_point(
                            doc.rel_path, chunk.index, dvecs[i],
                            sv.indices, sv.values, chunk.text, doc.title,
                            doc.author, doc.year, doc.category, doc.topics,
                        )
                    )
                    i += 1
            uploader.upsert_chunks(points, batch_size=128)
            n_done += len(points)
            result_queue.put(("ok", batch_id, len(points)))
        except Exception as exc:  # noqa: BLE001
            logger.exception("batch %s failed: %s", batch_id, exc)
            result_queue.put(("error", batch_id, str(exc)))


def ingest_chunks(
    workers: int = 8,
    batch_docs: int = 24,
    limit: int | None = None,
) -> None:
    """Stage 2: embed the chunk summaries and upload them to chunks.

    Runs several worker processes and saves a checkpoint every 100 batches.
    """
    import multiprocessing as mp

    ckpt_file = CHECKPOINT_DIR / "chunks_checkpoint.json"
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    done_files: set[str] = set()
    if ckpt_file.exists():
        done_files = set(json.loads(ckpt_file.read_text()))
        logger.info("Resuming: %d files already ingested", len(done_files))

    all_files = sorted(
        str(p.relative_to(REPO_ROOT)) for p in CORPUS_DIR.rglob("*.md")
    )
    if limit:
        all_files = all_files[:limit]
    todo = [f for f in all_files if f not in done_files]
    logger.info(
        "Stage chunks: %d files to ingest (%d skipped)",
        len(todo), len(all_files) - len(todo),
    )
    if not todo:
        logger.info("Nothing to do.")
        return

    def _save_ckpt(done: set[str]) -> None:
        tmp = ckpt_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(sorted(done)))
        tmp.replace(ckpt_file)

    # count the chunks per file first to pack the batches (cached on disk)
    import re as _re

    counts_file = CHECKPOINT_DIR / "chunk_counts.json"
    if counts_file.exists():
        n_chunks_of = json.loads(counts_file.read_text())
    else:
        n_chunks_of = {}
        for rel in all_files:
            try:
                t = (REPO_ROOT / rel).read_text(encoding="utf-8", errors="replace")
                n_chunks_of[rel] = len(_re.findall(r"^### ", t, flags=_re.M))
            except OSError:
                n_chunks_of[rel] = 0
        counts_file.write_text(json.dumps(n_chunks_of))

    # Spawn workers
    ctx = mp.get_context("spawn")
    task_q: mp.Queue = ctx.Queue(maxsize=workers * 2)
    res_q: mp.Queue = ctx.Queue()
    procs = []
    for w in range(workers):
        p = ctx.Process(
            target=_chunk_worker_main, args=(task_q, res_q, w), daemon=True
        )
        p.start()
        procs.append(p)

    t0 = time.time()
    total_upserted = 0
    sent = 0
    completed = 0
    failed = 0
    batch_files: dict[int, list[str]] = {}
    ci = 0
    finished_sending = False
    while not (finished_sending and completed + failed == sent):
        # feed batches (packed by chunk count) until queue is full
        while not finished_sending and ci < len(todo):
            docs = []
            batch_paths: list[str] = []
            n_chunks = 0
            while ci < len(todo) and (
                not docs or n_chunks < CHUNK_TARGET_PER_BATCH
            ):
                rel = todo[ci]
                doc = parse_markdown(rel)
                batch_paths.append(rel)
                if doc and doc.chunks:
                    docs.append(doc)
                    n_chunks += len(doc.chunks)
                ci += 1
            if not batch_paths:
                break
            batch_files[sent] = batch_paths
            task_q.put((sent, docs))   # may block when queue is full
            sent += 1
            if sent % 25 == 0:
                logger.info(
                    "queued %d batches (~%d/%d files)",
                    sent, ci, len(todo),
                )
        if ci >= len(todo):
            finished_sending = True

        # drain completed batches
        while completed + failed < sent:
            kind, bid, val = res_q.get()
            if kind == "ok":
                total_upserted += val
                completed += 1
                for rel in batch_files.pop(bid, []):
                    done_files.add(rel)
                if completed % 20 == 0:
                    _save_ckpt(done_files)
                    dt = time.time() - t0
                    logger.info(
                        "%d batches done | %d pts | %.0f pts/s | %d files",
                        completed, total_upserted,
                        total_upserted / max(dt, 1e-9), len(done_files),
                    )
            elif kind == "error":
                failed += 1
                logger.error("batch %d failed: %s", bid, val)
            elif kind == "done":
                pass  # worker exit notice

    _save_ckpt(done_files)
    for _ in procs:
        task_q.put(None)
    for p in procs:
        p.join(timeout=120)
        if p.is_alive():
            p.terminate()

    dt = time.time() - t0
    logger.info(
        "Stage chunks done: %d points upserted in %.0fs (%.0f pts/s)",
        total_upserted, dt, total_upserted / max(dt, 1e-9),
    )
    if failed:
        logger.warning("%d batches FAILED — rerun to resume them", failed)


def verify() -> None:
    from ingestion.qdrant_uploader import QdrantUploader

    uploader = QdrantUploader()
    summary = uploader.verify()
    print(json.dumps(summary, indent=2))
    import re as _re

    n_files = sum(1 for _ in CORPUS_DIR.rglob("*.md"))
    n_chunks = 0
    for p in CORPUS_DIR.rglob("*.md"):
        try:
            t = p.read_text(encoding="utf-8", errors="replace")
            n_chunks += len(_re.findall(r"^### ", t, flags=_re.M))
        except OSError:
            pass
    print(f"corpus: {n_files} files / {n_chunks} chunks (expected in Qdrant)")
    d = summary.get(uploader.descriptions, {})
    c = summary.get(uploader.chunks, {})
    m = summary.get(uploader.metatheme, {})
    ok = (
        d.get("points") == n_files
        and c.get("points") == n_chunks
        and m.get("points") == 243
    )
    print("VERIFICATION:", "PASS" if ok else "FAIL")


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    parser = argparse.ArgumentParser(description="DTA corpus → Qdrant ingestion")
    parser.add_argument(
        "--stage",
        choices=["descriptions", "concepts", "chunks", "all", "verify"],
        required=True,
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    t0 = time.time()
    if args.stage in ("descriptions", "all"):
        ingest_descriptions(limit=args.limit)
    if args.stage in ("concepts", "all"):
        ingest_concepts()
    if args.stage in ("chunks", "all"):
        ingest_chunks(workers=args.workers, limit=args.limit)
    if args.stage == "verify":
        verify()
    logger.info("total elapsed: %.0fs", time.time() - t0)


if __name__ == "__main__":
    main()

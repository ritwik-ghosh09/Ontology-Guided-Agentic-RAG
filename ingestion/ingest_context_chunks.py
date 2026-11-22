"""
Contextual Layer-2 index (2026-11-09): every chunk is indexed together with
its context, and a modern-German summary lane is added.

The v7_ext rank diagnostic (2026-11-09) traced the gold chunks the raw
lanes rank low to three causes this index addresses:

- pre-1800 orthography, dialect and OCR forms ("Zvvinglius", "Raspelhus"):
  gold coverage of the raw dense top 100 is 0.64 before 1750 against 1.00
  for 1800-1849 — the ``### `` summaries are modern German, so a lane
  over them is blind to none of these forms;
- coreference: Ranke 1840 #207 calls Zwingli only "er", its summary names
  him ("... gegen Zwinglis Symbolismus");
- implicit passages: Wagner 1776 #105 states the event only implicitly,
  its summary states it.

Builds the ``chunks_ctx`` collection on the LOCAL Qdrant (``L2_QDRANT_URL``)
with the point ids of ``chunks_raw`` (uuid5 of "<ID>#<chunk_index>"), so the
lanes of both collections fuse by id. Per point:

- ``summary`` — ONE Qwen3-Embedding-4B vector (same model and dim as the
  raw lane) of the chunk's context header (below): the summary lane;
- ``dense`` — a MULTIVECTOR (MaxSim): the header + each
  ``retrieval.text_windows`` window of the raw text, so every window is
  embedded situated in its work and section (contextual retrieval);
- ``bm25`` — BM25 (German stemmer) over the header + the raw text. The
  work line is a measured trade-off (2026-11-09, 136 v7 / v7_ext gold
  chunks, RRF ranks): it floods a prior when the query names a work's
  title — "chymische Werke" lifted all ~700 Glauber chunks over the Woyt
  lexicon's gold entry (in-prior rank 4 → beyond 20) — but without it the
  contextual lane lost its gain (probe MRR 0.407 with the work line, 0.383
  without, 0.379 raw; in-prior MRR 0.446 / 0.431 / 0.436).

The context header (``context_header``)::

    Werk: <Title> (<Author>, <Year>)
    Abschnitt: <### summary of this chunk>
    Zuvor genannt: <names in the previous chunk's summary>

"Zuvor genannt" carries the persons, places and organisations (spaCy
``de_core_news_md`` NER over the modern-German summary of chunk i-1, at most
``PREV_NAMES``, minus names already in this chunk's summary) — the referents
of a passage that continues the previous one with "er" or "dieser".

The payload holds the filter fields of ``chunks_raw`` plus ``n_windows``
(the MaxSim length normalization reads it); text and title stay in
``chunks_raw``. Index parameters go to ``config/l2_ctx_index.json``.

Two phases, because the windows cost ~260 M embedding tokens (~2.5 h on
the FAU gateway, measured 2026-11-09) and the rest ~30 M:

- ``--phase light`` creates the points with ``summary`` + ``bm25`` and the
  payload (config: ``light_built_at``, ``n_points``);
- ``--phase dense`` adds the contextual ``dense`` multivector to every
  point (``update_vectors``; config: ``dense_built_at``);
- ``--phase bm25`` rebuilds only the BM25 vectors in place (local CPU;
  config: ``bm25_built_at``).

Layer 2 uses each part only once its phase is complete. Resumable:
finished files are checkpointed per phase in
``ingestion/checkpoints/chunks_ctx_<phase>_done.json``; the NER pass is
cached in ``ingestion/checkpoints/summary_names.json``.

Usage:
    .venv/bin/python ingestion/ingest_context_chunks.py --phase light
        [--workers 8] [--limit N] [--recreate]
    .venv/bin/python ingestion/ingest_context_chunks.py --phase dense
        [--workers 8] [--limit N]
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

from qdrant_client.models import (  # noqa: E402
    Distance,
    PointVectors,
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

from ingestion.ingest_raw_chunks import (  # noqa: E402
    BM25_MAX_CHARS,
    REQUEST_WINDOWS,
    corpus_files,
    l2_client,
)
from ingestion.qdrant_uploader import point_id_for  # noqa: E402
from ingestion.run_ingestion import CHECKPOINT_DIR, parse_markdown  # noqa: E402
from retrieval.embeddings import (  # noqa: E402
    CTX_INDEX_CONFIG,
    DEFAULT_RAW_DENSE_MODEL,
    DEFAULT_RAW_SPARSE_LANGUAGE,
    DEFAULT_RAW_SPARSE_MODEL,
    RawDenseEmbedder,
    RawSparseEmbedder,
    ctx_index_config,
    raw_index_config,
)
from retrieval.text_windows import MAX_WINDOWS, WINDOW_CHARS, WINDOW_OVERLAP, windows  # noqa: E402

logger = logging.getLogger("ingest_context_chunks")

DENSE = "dense"
SUMMARY = "summary"
SPARSE = "bm25"
PREV_NAMES = 6               # names carried over from the previous chunk
NER_MODEL = "de_core_news_md"
NER_LABELS = ("PER", "LOC", "ORG")   # MISC tags common nouns ("Fiskal")
REQUEST_SUMMARIES = 128      # summary headers per embeddings request
NAMES_CACHE = CHECKPOINT_DIR / "summary_names.json"


def collection_name() -> str:
    return os.getenv("L2_CTX_COLLECTION", "chunks_ctx")


def context_header(title: str, author: str | None, year: int | None,
                   summary: str, prev_names: list[str]) -> str:
    """The chunk's context: its work, its own summary, and the names the
    previous chunk's summary mentions (not already in its own)."""
    meta = ", ".join(str(x) for x in (author, year) if x)
    lines = [f"Werk: {title}" + (f" ({meta})" if meta else "")]
    if summary:
        lines.append(f"Abschnitt: {summary}")
    low = (summary or "").lower()
    names = [n for n in prev_names if n.lower() not in low][:PREV_NAMES]
    if names:
        lines.append("Zuvor genannt: " + ", ".join(names))
    return "\n".join(lines)


def doc_bm25_texts(doc, names: dict[str, list[str]]) -> list[str]:
    """Each chunk's BM25 text: its context header + its raw text."""
    return [h + "\n\n" + ch.text[:BM25_MAX_CHARS]
            for h, ch in zip(doc_headers(doc, names), doc.chunks)]


def summary_names(files: list[str], n_process: int = 6) -> dict[str, list[str]]:
    """{"<ID>#<chunk_index>": [names]} — NER over every chunk summary
    (cached; computed for the files not in the cache)."""
    cache: dict[str, list[str]] = (
        json.loads(NAMES_CACHE.read_text()) if NAMES_CACHE.exists() else {})
    keys, texts = [], []
    for rel in files:
        doc = parse_markdown(rel)
        for ch in (doc.chunks if doc else []):
            k = f"{rel}#{ch.index}"
            if k not in cache:
                keys.append(k)
                texts.append(ch.summary or "")
    if not keys:
        return cache
    import spacy

    nlp = spacy.load(NER_MODEL, disable=["tagger", "morphologizer", "parser",
                                         "lemmatizer", "attribute_ruler"])
    t0 = time.time()
    for k, doc in zip(keys, nlp.pipe(texts, batch_size=512, n_process=n_process)):
        cache[k] = list(dict.fromkeys(
            e.text.strip() for e in doc.ents
            if e.label_ in NER_LABELS and len(e.text.strip()) > 1))
    logger.info("NER over %d summaries (%.0f s)", len(keys), time.time() - t0)
    NAMES_CACHE.parent.mkdir(parents=True, exist_ok=True)
    tmp = NAMES_CACHE.with_suffix(".tmp")
    tmp.write_text(json.dumps(cache, ensure_ascii=False))
    tmp.replace(NAMES_CACHE)
    return cache


def doc_headers(doc, names: dict[str, list[str]]) -> list[str]:
    out = []
    for ch in doc.chunks:
        prev = names.get(f"{doc.rel_path}#{ch.index - 1}", []) if ch.index else []
        out.append(context_header(doc.title, doc.author, doc.year,
                                  ch.summary, prev))
    return out


def create_collection(client, name: str, dim: int, recreate: bool) -> None:
    if client.collection_exists(name):
        if not recreate:
            return
        client.delete_collection(name)
    client.create_collection(
        name,
        vectors_config={
            DENSE: VectorParams(
                size=dim, distance=Distance.COSINE,
                multivector_config=MultiVectorConfig(
                    comparator=MultiVectorComparator.MAX_SIM)),
            SUMMARY: VectorParams(size=dim, distance=Distance.COSINE),
        },
        sparse_vectors_config={SPARSE: SparseVectorParams(
            modifier=Modifier.IDF, index=SparseIndexParams(on_disk=False),
        )},
        on_disk_payload=True,
        optimizers_config=OptimizersConfigDiff(indexing_threshold=0),
    )
    for key, schema in (("ID", PayloadSchemaType.KEYWORD),
                        ("chunk_index", PayloadSchemaType.INTEGER),
                        ("Year", PayloadSchemaType.INTEGER),
                        ("Author_Name", PayloadSchemaType.KEYWORD),
                        ("Category", PayloadSchemaType.KEYWORD),
                        ("Topics", PayloadSchemaType.KEYWORD)):
        client.create_payload_index(name, key, field_schema=schema)


def bm25_avg_len(files: list[str], names: dict[str, list[str]],
                 every: int = 7) -> float:
    """Corpus mean of the processed BM25 token count of the BM25 texts."""
    sp = RawSparseEmbedder(avg_len=256.0)
    total = n = k = 0
    for rel in files:
        doc = parse_markdown(rel)
        if not doc:
            continue
        for text in doc_bm25_texts(doc, names):
            k += 1
            if k % every:
                continue
            total += sp.token_length(text)
            n += 1
    return total / max(n, 1)


def write_config(**kw) -> None:
    cfg = ctx_index_config()
    cfg.update(kw)
    CTX_INDEX_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    CTX_INDEX_CONFIG.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")


def light_points(doc, names, dense: RawDenseEmbedder,
                 sparse: RawSparseEmbedder) -> list[PointStruct]:
    """Phase light: the points with the summary vector, the contextual
    BM25 vector and the payload."""
    heads = doc_headers(doc, names)
    svecs: list[list[float]] = []
    for i in range(0, len(heads), REQUEST_SUMMARIES):
        svecs.extend(dense.embed_passages(heads[i:i + REQUEST_SUMMARIES]))
    bm = sparse.embed_documents(doc_bm25_texts(doc, names))
    points = []
    for ch, sv, bv in zip(doc.chunks, svecs, bm):
        payload = {"ID": doc.rel_path, "Category": doc.category,
                   "Topics": doc.topics, "chunk_index": ch.index,
                   "n_windows": len(windows(ch.text))}
        if doc.author:
            payload["Author_Name"] = doc.author
        if doc.year is not None:
            payload["Year"] = doc.year
        points.append(PointStruct(
            id=point_id_for(f"{doc.rel_path}#{ch.index}"),
            vector={SUMMARY: sv, SPARSE: bv}, payload=payload,
        ))
    return points


def bm25_vectors(doc, names, sparse: RawSparseEmbedder) -> list[PointVectors]:
    """Phase bm25: the BM25 vectors alone (rebuilt in place)."""
    return [PointVectors(id=point_id_for(f"{doc.rel_path}#{ch.index}"),
                         vector={SPARSE: v})
            for ch, v in zip(doc.chunks, sparse.embed_documents(
                doc_bm25_texts(doc, names)))]


def dense_vectors(doc, names, dense: RawDenseEmbedder) -> list[PointVectors]:
    """Phase dense: each chunk's contextual windows (header + window)."""
    heads = doc_headers(doc, names)
    wins = [windows(ch.text) for ch in doc.chunks]
    flat = [h + "\n\n" + w for h, ws in zip(heads, wins) for w in ws]
    vecs: list[list[float]] = []
    for i in range(0, len(flat), REQUEST_WINDOWS):
        vecs.extend(dense.embed_passages(flat[i:i + REQUEST_WINDOWS]))
    out, j = [], 0
    for ch, ws in zip(doc.chunks, wins):
        out.append(PointVectors(id=point_id_for(f"{doc.rel_path}#{ch.index}"),
                                vector={DENSE: vecs[j:j + len(ws)]}))
        j += len(ws)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("light", "dense", "bm25"), required=True)
    ap.add_argument("--workers", type=int, default=8,
                    help="concurrent files (FAU embedding requests)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--recreate", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    files = corpus_files(args.limit)
    name = collection_name()
    client = l2_client()
    dim = int(raw_index_config().get("dense_dim", 1024))
    ckpt = CHECKPOINT_DIR / f"chunks_ctx_{args.phase}_done.json"
    if args.recreate:
        if args.phase != "light":
            ap.error("--recreate builds the points: use it with --phase light")
        for ph in ("light", "dense"):
            (CHECKPOINT_DIR / f"chunks_ctx_{ph}_done.json").unlink(missing_ok=True)
        if CTX_INDEX_CONFIG.exists():
            CTX_INDEX_CONFIG.unlink()
    names = summary_names(files)
    cfg = ctx_index_config()
    if args.phase != "light" and not cfg.get("light_built_at"):
        ap.error("run --phase light first")
    if args.phase == "bm25":
        (CHECKPOINT_DIR / "chunks_ctx_bm25_done.json").unlink(missing_ok=True)
        write_config(bm25_built_at=None)
    if args.recreate or args.phase == "bm25" or not cfg.get("bm25_avg_len"):
        t0 = time.time()
        avg = bm25_avg_len(files, names)
        logger.info("BM25 avg_len = %.1f processed tokens (%.0f s)", avg, time.time() - t0)
        write_config(
            collection=name, dense_model=DEFAULT_RAW_DENSE_MODEL, dense_dim=dim,
            dense_vector=DENSE, dense_multivector="max_sim",
            summary_vector=SUMMARY, window_chars=WINDOW_CHARS,
            window_overlap=WINDOW_OVERLAP, max_windows=MAX_WINDOWS,
            sparse_model=DEFAULT_RAW_SPARSE_MODEL,
            sparse_language=DEFAULT_RAW_SPARSE_LANGUAGE, sparse_vector=SPARSE,
            bm25_avg_len=round(avg, 2), bm25_k=1.2, bm25_b=0.75,
            bm25_max_chars=BM25_MAX_CHARS, bm25_header="context header (work, summary, previous names)",
            ner_model=NER_MODEL,
            ner_labels=list(NER_LABELS), prev_names=PREV_NAMES,
        )
    create_collection(client, name, dim, args.recreate)

    done: set[str] = set(json.loads(ckpt.read_text())) if ckpt.exists() else set()
    todo = [f for f in files if f not in done]
    logger.info("%d files to index (%d done)", len(todo), len(done))
    dense = RawDenseEmbedder(dim=dim)
    sparse = (RawSparseEmbedder(avg_len=ctx_index_config()["bm25_avg_len"])
              if args.phase in ("light", "bm25") else None)
    lock = threading.Lock()
    stats = {"points": 0, "files": 0}
    t0 = time.time()

    def run(rel: str) -> None:
        doc = parse_markdown(rel)
        if not (doc and doc.chunks):
            pts = []
        elif args.phase == "light":
            pts = light_points(doc, names, dense, sparse)
            for i in range(0, len(pts), 128):
                client.upsert(name, points=pts[i:i + 128], wait=True)
        else:
            pts = (dense_vectors(doc, names, dense) if args.phase == "dense"
                   else bm25_vectors(doc, names, sparse))
            for i in range(0, len(pts), 128):
                client.update_vectors(name, points=pts[i:i + 128], wait=True)
        with lock:
            done.add(rel)
            stats["points"] += len(pts)
            stats["files"] += 1
            if stats["files"] % 50 == 0:
                tmp = ckpt.with_suffix(".tmp")
                tmp.write_text(json.dumps(sorted(done)))
                tmp.replace(ckpt)
                dt = time.time() - t0
                logger.info("%d/%d files | %d points | %.0f pts/s",
                            stats["files"], len(todo), stats["points"],
                            stats["points"] / max(dt, 1e-9))

    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for f in cf.as_completed([ex.submit(run, r) for r in todo]):
            f.result()
    ckpt.write_text(json.dumps(sorted(done)))
    if args.limit:
        logger.info("--limit run: %d points, phase not marked complete",
                    stats["points"])
        return

    client.update_collection(
        name, optimizer_config=OptimizersConfigDiff(indexing_threshold=20000))
    count = client.count(name, exact=True).count
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if args.phase == "light":
        write_config(n_points=count, light_built_at=stamp, bm25_built_at=stamp)
    else:
        write_config(**{f"{args.phase}_built_at": stamp})
    logger.info("phase %s done: %d points in %s (%.0f s)", args.phase, count,
                name, time.time() - t0)


if __name__ == "__main__":
    main()

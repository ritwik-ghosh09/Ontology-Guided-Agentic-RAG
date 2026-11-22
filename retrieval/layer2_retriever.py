"""
Layer 2 hybrid retrieval over the RAW chunk text (2026-10-18).

Implements Part D step 3 of Ingestion-and-Retrieval.md on the
``chunks_raw`` collection of the local Qdrant (``L2_QDRANT_URL``; built by
``ingestion/ingest_raw_chunks.py``). Both lanes match the raw
``Text_Chunk`` — no longer its ``### `` summary, which omits incidental
mentions (traced 2026-10-18: "Wielands 'Oberon'" lives in the raw text of
Bölsche 1903 #106 / Hirschfeld 1782 #98, in neither summary):

- ``dense`` — Qwen3-Embedding-4B (FAU gateway), one vector per text window
  (multivector, MaxSim: a chunk matches by its best window);
- ``bm25``  — BM25 with the German stemmer over the whole raw text (IDF
  from the collection).

The two lanes run as separate queries under the same filter and are fused
client-side with Qdrant's own RRF formula (1 / (2 + rank), rank 0-based —
the server default, measured on 1.19.0), so every hit keeps its per-lane
ranks: ``lexical_rank`` (BM25) feeds the Tier-2 triage's lexical rescue.
When the dense query embedding is unavailable the BM25 lane runs alone.
Then the cross-encoder scores the fused candidates over the raw text
(query-anchored MaxP windows for long chunks), and the final order fuses
its rank with the first-stage rank (``RERANK_FUSION_WEIGHT``).

The Layer-2 vectors share no space with Layer 1 / the ontology (jina-v3):
chunk vectors are only ever compared with a Layer-2 query vector, and the
lanes reach the pipeline by rank only.

Root fixes of the v7_ext rank diagnostic (2026-11-09, user directive; env
switches, default on, each falling back to the raw lanes while its part of
the contextual index ``chunks_ctx`` — ``ingestion/ingest_context_chunks.py``,
same point ids; the summary + BM25 vectors are its "light" phase, the
contextual windows its "dense" phase — is missing or incomplete):

- ``L2_CONTEXT_DENSE`` (default on) — the MaxSim lane matches each chunk
  window with its context header (work, the modern-German ``### ``
  summary, the names of the previous chunk's summary): contextual
  retrieval;
- ``L2_CONTEXT_BM25`` (default off) — the BM25 lane matches header + raw
  text;
- ``L2_SUMMARY_LANE`` (default off) — a third lane: Qwen3 over the header
  alone, fused at ``L2_SUMMARY_WEIGHT`` (0.25);
- ``L2_MAXSIM_NORM`` (default off) — the MaxSim length correction: a chunk
  of n windows scores its best window minus ``sigma * E[max of n standard
  normals]``, the gain a max over n windows gets by chance (``sigma``: the
  median within-chunk spread of window similarities, calibrated per index
  into its config as ``maxsim_sigma``).

Measured 2026-11-09 on 136 gold chunks (v7_ext session + v7 gpt-oss
TODOs, recorded priors and decade filters, RRF ranks; the chunk probe =
whole collection, top 20 seen; in-prior = top 20 to Tier 2):

| lanes | probe@3 | probe@20 | probe MRR | in-prior@20 | in-prior MRR |
|---|---|---|---|---|---|
| raw dense + raw BM25 (2026-10-18) | 64 | 102 | 0.379 | 100 | 0.436 |
| + length correction (sigma 0.067) | 58 | 101 | 0.361 | 98 | 0.422 |
| contextual BM25 | 69 | 104 | 0.407 | 98 | 0.446 |
| contextual BM25 + summary lane, weight 1 | 66 | 104 | 0.401 | 94 | 0.442 |
| contextual BM25 + summary lane, weight 0.25 | 70 | 104 | 0.413 | 99 | 0.452 |
| **contextual dense** (default) | 67 | 110 | 0.393 | 100 | 0.462 |
| contextual dense + summary lane 0.25 | 68 | 109 | 0.395 | 99 | 0.470 |
| contextual dense + contextual BM25 | 68 | 109 | 0.398 | 99 | 0.440 |
| all three contextual lanes | 68 | 109 | 0.397 | 98 | 0.432 |

Contextual dense is the default: the only lane that lifts pre-1800 gold
into the probe's top 20 (pre-1750 21 → 23 of 30; 102 → 110 in all), better
on both sets with no tuned weight. Stacking the other contextual lanes on
it shares the header's errors (a query naming a work's title lifts all of
its chunks in every lane): the summary lane adds 0.008 in-prior MRR overall
but costs v7_ext 0.026, contextual BM25 costs 0.022. On its own the summary
lane is the weakest (gold MRR 0.212 against 0.314 raw dense, 0.367
contextual BM25; pre-1800 gold too): a one-line summary is too coarse for
the event a sub-question asks about. The length correction costs gold
ranks because 42% of the v7 gold chunks span several windows (MaxSim finds
them by their best window); it lowers the non-gold share of chunks > 10k
chars in the in-prior top 20 from 0.12 to 0.05.

Every returned hit also carries its ``chunk_summary`` (the ``### `` heading,
read from the local corpus by (``ID``, ``chunk_index``) with the ingestion
parser — the same chunk numbering) for the Generator's reasoning context.

Config from ``.env``: L2_QDRANT_URL, L2_QDRANT_API_KEY, L2_CHUNKS_COLLECTION,
L2_CTX_COLLECTION, L2_SUMMARY_LANE, L2_SUMMARY_WEIGHT, L2_CONTEXT_BM25,
L2_CONTEXT_DENSE, L2_MAXSIM_NORM, L2_MAXSIM_SIGMA.
"""

from __future__ import annotations

import concurrent.futures as cf
import functools
import logging
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import (
    FieldCondition,
    Filter,
    MatchAny,
    Range,
)

from retrieval.embeddings import (
    RawDenseEmbedder,
    RawSparseEmbedder,
    ctx_index_config,
    raw_index_config,
)
from retrieval.reranker import JinaReranker

logger = logging.getLogger(__name__)

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "bm25"
SUMMARY_VECTOR_NAME = "summary"   # chunks_ctx only
RRF_K = 2   # Qdrant's server-side RRF constant: 1 / (RRF_K + rank0)
# RRF-fused candidates sent to the cross-encoder. 2026-10-09 benchmark
# (eval/test/bench_rerank_k.py, local CPU reranker, 20 sub-questions): only
# k = 100 found more gold files than the RRF order (9 vs 7; k = 30..75 found
# 6-7) at ~14 s per call (k = 50: ~7.5 s); no k met the 3 s latency budget,
# so the quality bar decides. Env RERANK_K overrides (e.g. 50 to halve it).
RERANK_K_DEFAULT = 100
RERANK_K = int(os.getenv("RERANK_K", str(RERANK_K_DEFAULT)))
# 2026-10-18: the final order fuses the first-stage RRF rank with the
# cross-encoder rank (same RRF formula, cross-encoder weight below). On v6
# raw-hybrid pools the truncated cross-encoder ranked below the first stage
# (MRR 0.489 vs 0.531); with anchored windows and fused: MRR 0.537, R@10
# 0.786 (reranker.py) — a chunk both lanes rank high cannot be dropped by
# one cross-encoder blind spot. 0 = the cross-encoder order alone.
RERANK_FUSION_WEIGHT = float(os.getenv("L2_RERANK_FUSION_WEIGHT", "1.0"))


def _switch(name: str, default: str = "1") -> bool:
    return os.getenv(name, default).strip().lower() in ("1", "true", "on", "yes")


# 2026-11-09 root fixes (module docstring); 0 = the raw lanes of 2026-10-18
SUMMARY_LANE = _switch("L2_SUMMARY_LANE", "0")
CONTEXT_BM25 = _switch("L2_CONTEXT_BM25", "0")
CONTEXT_DENSE = _switch("L2_CONTEXT_DENSE")
MAXSIM_NORM = _switch("L2_MAXSIM_NORM", "0")
# the summary lane's weight in the RRF fusion (the raw lanes weigh 1);
# 0.25 of {1, 0.5, 0.25} measured (docstring table)
SUMMARY_WEIGHT = float(os.getenv("L2_SUMMARY_WEIGHT", "0.25"))
# dense candidates fetched per prefetch slot before the length correction
# re-sorts them (it only demotes multi-window chunks, so the short chunks it
# lifts into the top prefetch_k come from just below it)
MAXSIM_NORM_FETCH = 1.5


@functools.lru_cache(maxsize=64)
def expected_max(n: int) -> float:
    """E[max of n iid standard normals] (Blom's approximation; 0 for n <= 1,
    1.95 for the 24-window cap)."""
    if n <= 1:
        return 0.0
    from statistics import NormalDist

    return NormalDist().inv_cdf((n - 0.375) / (n + 0.25))


def maxsim_sigma(contextual: bool) -> float:
    """The index's calibrated within-chunk spread of window similarities
    (``L2_MAXSIM_SIGMA`` overrides; 0 = no correction)."""
    env = os.getenv("L2_MAXSIM_SIGMA")
    if env:
        return float(env)
    cfg = ctx_index_config() if contextual else raw_index_config()
    return float(cfg.get("maxsim_sigma") or 0.0)


_CTX_READY: dict[str, tuple[bool, bool]] = {}


def ctx_ready(client: QdrantClient, collection: str) -> tuple[bool, bool]:
    """(light, dense): whether the contextual index's summary + BM25 phase
    and its contextual-window phase are complete — the light phase over as
    many points as ``chunks_raw`` (checked once per process)."""
    if collection not in _CTX_READY:
        cfg = ctx_index_config()
        light = dense = False
        try:
            light = (bool(cfg.get("light_built_at"))
                     and bool(cfg.get("bm25_built_at"))
                     and cfg.get("collection", collection) == collection
                     and client.collection_exists(collection)
                     and cfg.get("n_points") == raw_index_config().get("n_points"))
            dense = light and bool(cfg.get("dense_built_at"))
        except Exception as exc:  # noqa: BLE001
            logger.warning("contextual index check failed (%s)", exc)
        if not (light and dense):
            logger.warning("contextual index %s: summary + BM25 %s, windows "
                           "%s — raw lanes for the rest", collection,
                           "ready" if light else "not ready",
                           "ready" if dense else "not ready")
        _CTX_READY[collection] = (light, dense)
    return _CTX_READY[collection]


@dataclass
class ChunkHit:
    id: str                 # payload.ID (repo-root-relative filepath)
    chunk_index: int
    text_chunk: str
    title: str
    author: str | None
    year: int | None
    category: str
    topics: list[str]
    score: float            # RRF fusion score (cross-encoder after rerank)
    chunk_summary: str = ""  # the chunk's '### ' summary (local corpus)
    dense_rank: int | None = None    # 1-based rank in the dense lane
    lexical_rank: int | None = None  # 1-based rank in the BM25 lane
    summary_rank: int | None = None  # 1-based rank in the summary lane
    rerank_score: float | None = None  # cross-encoder relevance


@functools.lru_cache(maxsize=2048)
def _file_summaries(file_id: str) -> tuple[str, ...]:
    """All chunk summaries of one corpus file, by chunk_index."""
    from ingestion.run_ingestion import parse_markdown

    doc = parse_markdown(file_id)
    return tuple(c.summary for c in doc.chunks) if doc else ()


def chunk_summary(file_id: str, chunk_index: int) -> str:
    """The ``### `` summary of chunk ``chunk_index`` of ``file_id`` ("" when
    the file or the chunk is not in the local corpus)."""
    try:
        summaries = _file_summaries(file_id)
    except Exception as exc:  # noqa: BLE001
        logger.warning("chunk summaries of %s unavailable (%s)", file_id, exc)
        return ""
    return summaries[chunk_index] if 0 <= chunk_index < len(summaries) else ""


def _load_env() -> None:
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")


def build_filter(
    categories: list[str] | None = None,
    authors: list[str] | None = None,
    year_min: int | None = None,
    year_max: int | None = None,
    file_ids: list[str] | None = None,
) -> Filter | None:
    """Self-query metadata filter over the shared payload indexes."""
    must: list[FieldCondition] = []
    if categories:
        must.append(FieldCondition(key="Category", match=MatchAny(any=categories)))
    if authors:
        must.append(FieldCondition(key="Author_Name", match=MatchAny(any=authors)))
    if file_ids:
        must.append(FieldCondition(key="ID", match=MatchAny(any=file_ids)))
    if year_min is not None or year_max is not None:
        must.append(
            FieldCondition(key="Year", range=Range(gte=year_min, lte=year_max))
        )
    return Filter(must=must) if must else None


def decade_filter(decades: list[int] | None) -> Filter | None:
    """Chunks whose work's ``Year`` falls in any of the S0 decade buckets
    (``d <= Year <= d + 9``); None without buckets."""
    if not decades:
        return None
    return Filter(should=[
        FieldCondition(key="Year", range=Range(gte=int(d), lte=int(d) + 9))
        for d in sorted({int(d) for d in decades})
    ])


def l2_client() -> QdrantClient:
    _load_env()
    return QdrantClient(
        url=os.getenv("L2_QDRANT_URL", "http://127.0.0.1:6343"),
        api_key=os.getenv("L2_QDRANT_API_KEY") or None,
        timeout=120,
    )


class Layer2Retriever:
    """Hybrid raw-text dense (MaxSim) + BM25 retrieval, client-side RRF."""

    def __init__(
        self,
        collection: str | None = None,
        dense: RawDenseEmbedder | None = None,
        sparse: RawSparseEmbedder | None = None,
        reranker: JinaReranker | None = None,
    ):
        self.client = l2_client()
        self.collection = collection or os.getenv("L2_CHUNKS_COLLECTION", "chunks_raw")
        self.dense = dense or RawDenseEmbedder()
        self.sparse = sparse or RawSparseEmbedder()
        self.reranker = reranker or JinaReranker()
        self.ctx_collection = os.getenv("L2_CTX_COLLECTION", "chunks_ctx")
        light, dense = (ctx_ready(self.client, self.ctx_collection)
                        if SUMMARY_LANE or CONTEXT_BM25 or CONTEXT_DENSE
                        else (False, False))
        self.summary_lane = bool(SUMMARY_LANE and light)
        # each lane's collection; payloads always come from self.collection
        # (same point ids)
        self.bm25_collection = (self.ctx_collection if CONTEXT_BM25 and light
                                else self.collection)
        self.dense_collection = (self.ctx_collection if CONTEXT_DENSE and dense
                                 else self.collection)
        self.contextual = self.dense_collection == self.ctx_collection
        self.sigma = (maxsim_sigma(self.contextual) if MAXSIM_NORM else 0.0)
        self.summary_weight = SUMMARY_WEIGHT

    def _lane(self, query, using: str, query_filter: Filter | None,
              limit: int, collection: str) -> list[str]:
        """Point ids of one lane, best first."""
        res = self.client.query_points(
            collection_name=collection, query=query,
            using=using, query_filter=query_filter, limit=limit,
            with_payload=False,
        )
        return [str(p.id) for p in res.points]

    def _dense_lane(self, vec: list[float], query_filter: Filter | None,
                    limit: int) -> list[str]:
        """Point ids of the MaxSim lane, best first — length-corrected
        (``L2_MAXSIM_NORM``): best window minus ``sigma * E[max of n]``."""
        if self.sigma <= 0:
            return self._lane([vec], DENSE_VECTOR_NAME, query_filter, limit,
                              self.dense_collection)
        res = self.client.query_points(
            collection_name=self.dense_collection, query=[vec],
            using=DENSE_VECTOR_NAME, query_filter=query_filter,
            limit=int(limit * MAXSIM_NORM_FETCH), with_payload=["n_windows"],
        )
        scored = [(p.score - self.sigma * expected_max(
                       int((p.payload or {}).get("n_windows") or 1)), r, str(p.id))
                  for r, p in enumerate(res.points)]
        return [pid for _, _, pid in sorted(scored, key=lambda t: (-t[0], t[1]))][:limit]

    def retrieve(
        self,
        query: str,
        top_k: int = 20,
        prefetch_k: int = 100,
        rerank_k: int | None = None,
        rerank: bool = True,
        query_filter: Filter | None = None,
    ) -> list[ChunkHit]:
        """
        Run both lanes, fuse them by RRF, then optionally rerank.

        Args:
            query: user (sub-)query text.
            top_k: number of results to return (after reranking if enabled).
            prefetch_k: candidates pulled from EACH lane before fusion.
            rerank_k: number of RRF-fused candidates to send to the reranker
                (default ``RERANK_K``).
            rerank: if True, rerank the fused candidates by cross-encoder
                relevance over the raw Text_Chunk; else return the RRF order.
            query_filter: optional metadata filter (applied to both lanes).
        """
        rerank_k = rerank_k or RERANK_K
        fusion_limit = max(top_k, rerank_k) if rerank else top_k
        sparse_vec = self.sparse.embed_query(query)

        with cf.ThreadPoolExecutor(max_workers=3) as ex:
            f_dense = ex.submit(self.dense.embed_query, query)
            f_sparse = (
                ex.submit(self._lane, sparse_vec, SPARSE_VECTOR_NAME,
                          query_filter, prefetch_k, self.bm25_collection)
                if sparse_vec.indices else None
            )
            dense_vec = f_dense.result()
            f_summary = (
                ex.submit(self._lane, dense_vec, SUMMARY_VECTOR_NAME,
                          query_filter, prefetch_k, self.ctx_collection)
                if dense_vec is not None and self.summary_lane else None
            )
            dense_ids = (
                self._dense_lane(dense_vec, query_filter, prefetch_k)
                if dense_vec is not None else []
            )
            sparse_ids = f_sparse.result() if f_sparse else []
            summary_ids = f_summary.result() if f_summary else []

        dense_rank = {pid: r for r, pid in enumerate(dense_ids, 1)}
        lexical_rank = {pid: r for r, pid in enumerate(sparse_ids, 1)}
        summary_rank = {pid: r for r, pid in enumerate(summary_ids, 1)}
        rrf: dict[str, float] = {}
        for ranks, w in ((dense_rank, 1.0), (lexical_rank, 1.0),
                         (summary_rank, getattr(self, "summary_weight", 1.0))):
            for pid, r in ranks.items():
                rrf[pid] = rrf.get(pid, 0.0) + w / (RRF_K + r - 1)
        fused = sorted(rrf, key=lambda pid: -rrf[pid])[:fusion_limit]
        if not fused:
            return []

        points = {
            str(p.id): p for p in self.client.retrieve(
                self.collection, ids=fused, with_payload=True,
                with_vectors=False,
            )
        }
        hits: list[ChunkHit] = []
        for pid in fused:
            p = points.get(pid)
            if p is None:
                continue
            payload = p.payload or {}
            hits.append(
                ChunkHit(
                    id=payload.get("ID", ""),
                    chunk_index=payload.get("chunk_index", -1),
                    text_chunk=payload.get("Text_Chunk", ""),
                    title=payload.get("Title", ""),
                    author=payload.get("Author_Name"),
                    year=payload.get("Year"),
                    category=payload.get("Category", ""),
                    topics=payload.get("Topics", []),
                    score=rrf[pid],
                    dense_rank=dense_rank.get(pid),
                    lexical_rank=lexical_rank.get(pid),
                    summary_rank=summary_rank.get(pid),
                )
            )

        if rerank and hits:
            hits = self._rerank(query, hits, top_k)
        else:
            hits = hits[:top_k]
        for h in hits:
            h.chunk_summary = chunk_summary(h.id, h.chunk_index)

        logger.info(
            "Layer2 hybrid RRF%s (dense %s, bm25 %s): %d hits (dense %d, "
            "bm25 %d, summary %d, prefetch_k=%d) for query %r",
            " + rerank" if rerank else "", self.dense_collection,
            self.bm25_collection, len(hits), len(dense_ids),
            len(sparse_ids), len(summary_ids), prefetch_k, query[:60],
        )
        return hits

    def _rerank(
        self, query: str, hits: list[ChunkHit], top_k: int
    ) -> list[ChunkHit]:
        """Reorder the RRF-ordered hits by cross-encoder relevance over the
        raw Text_Chunk, fused with their first-stage rank
        (``RERANK_FUSION_WEIGHT``; 0 = cross-encoder order alone). The
        hit's ``score`` becomes the fused score, ``rerank_score`` keeps the
        cross-encoder's."""
        docs = [h.text_chunk for h in hits]
        ranked = self.reranker.rerank(query, docs, top_n=len(docs))
        if not ranked or all(s == 0.0 for _, s in ranked):
            return hits[:top_k]          # reranker unavailable: RRF order
        w = RERANK_FUSION_WEIGHT
        fused: dict[int, float] = {i: 1.0 / (RRF_K + i) for i in range(len(hits))}
        for r, (orig_idx, score) in enumerate(ranked):
            hits[orig_idx].rerank_score = float(score)
            if w > 0:
                fused[orig_idx] += w / (RRF_K + r)
            else:
                fused[orig_idx] = 1.0 / (RRF_K + r)
        order = sorted(fused, key=lambda i: -fused[i])[:top_k]
        out: list[ChunkHit] = []
        for i in order:
            hits[i].score = fused[i]
            out.append(hits[i])
        return out

"""
Vector_Retriever agent — Ingestion-and-Retrieval.md Parts A/C/D + Agentic_Pipeline.md.

Flow (2026-10-18, user directive): the Graph_Retriever's final file picks
are each TODO's Layer-2 prior; Layer 1 is only their ALTERNATE (the
Orchestrator calls it when the graph lane is off or picked no file for a
TODO), and the Part-C fusion is no longer a pipeline stage — ``fuse`` stays
as a library function for the recorded A/Bs (eval/test/ab_llm_redundancy.py).

1. **Layer 1** (alternate to the graph phase): jina-v3 dense ranking of the
   document Descriptions → ranked files. 2026-10-18: scored EXACTLY over all
   3,337 Description vectors (the per-process matrix the graph walk already
   holds) and, when the TODO states a period, restricted to the files whose
   ``Year`` falls in its S0 decade buckets — the same gate the graph lane
   applies to its nodes (no file in the window → ungated, recall-safe).
2. **Fusion** (Part C, app-side; not in the pipeline since 2026-10-18):
   fuse Layer-1 ranking with the Graph_Retriever's file ranking over the
   candidate UNION with the magnitude-aware prior:
       score(d) = z(cos(d)) + λ · z( log( PPR(d) + ε ) )
   ε distribution-aware (α·min positive PPR), recomputed per query; λ/α read
   from ``fusion_defaults.json`` when present (fallback λ=0.3, α=0.1);
   manual override always wins. 2026-10-18: cos(d) is the TRUE cosine of
   every union file (a graph file outside the Layer-1 top-50 used to get an
   imputed 0 and rank last — 37/37 such files dropped on the v6 run), and
   z(cos) standardizes against the cosines of all files for the query, so a
   file's cosine term no longer depends on which other files share the union.
3. **Layer 2**: hybrid raw-text dense (Qwen3, MaxSim over windows) + BM25 →
   RRF → (optional) cross-encoder, restricted to the prior set (payload
   filter over payload.ID ∈ prior files — the spec's Level-2 filter),
   with the doc-prior injected as a soft FormulaQuery-style boost
   (prior weight blended into the final chunk score, never a hard gate).
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

from qdrant_client.models import FieldCondition, Filter, MatchAny

from retrieval.embeddings import DenseEmbedder, SparseEmbedder
from retrieval.layer2_retriever import ChunkHit, Layer2Retriever

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
FUSION_DEFAULTS = REPO_ROOT / "fusion_defaults.json"

DEFAULT_LAMBDA = 0.3
DEFAULT_ALPHA = 0.1
WINSOR_PCT = 1.0
# 2026-10-18: rank fusion by default. The z-scored log-PPR term depends on
# how many graph files share the union (most union files sit at the ε
# floor, so a graph file's z is ~sqrt((N - g) / g): ~7 for one graph pick,
# ~4.9 for two, ~2 for ten) — on the traced v6 row a Stage-5 pick fell to
# rank 51/51 as soon as a second pick joined it. RRF over the two lanes'
# ranks keeps every lane's top files whatever the score distributions:
# replayed on the 108 captured TODOs it matched the exact-cosine z-fusion
# on gold files (R@40 0.744, R@10 0.558, 36/60 items complete) and kept
# 82/82 graph picks (z-fusion: 80/82). FUSION_METHOD=z restores the
# magnitude-aware equation (with exact cosines).
FUSION_METHOD = os.getenv("FUSION_METHOD", "rrf").strip().lower()
FUSION_RRF_K = 60


@dataclass
class FusionInfo:
    lambda_: float
    alpha: float
    epsilon: float
    n_union: int
    source: str          # "file" | "fallback"
    cos_norm: str = "union"   # "corpus": exact cosines, z vs all files
    method: str = "z"         # "rrf" (rank fusion) | "z" (magnitude-aware)


def _in_decades(year, decades) -> bool:
    return year is not None and any(d <= year <= d + 9 for d in decades)


_DESC_PAYLOADS: dict[str, dict] | None = None
_DESC_PAYLOAD_LOCK = __import__("threading").Lock()


def description_payloads(client, collection: str) -> dict[str, dict]:
    """ID -> {Title, Author_Name, Year, Category} of every Description
    point (scrolled once per process)."""
    global _DESC_PAYLOADS
    with _DESC_PAYLOAD_LOCK:
        if _DESC_PAYLOADS is None:
            out, offset = {}, None
            while True:
                pts, offset = client.scroll(
                    collection, limit=1000, offset=offset,
                    with_payload=["ID", "Title", "Author_Name", "Year",
                                  "Category"],
                )
                for p in pts:
                    if (p.payload or {}).get("ID"):
                        out[p.payload["ID"]] = p.payload
                if offset is None:
                    break
            _DESC_PAYLOADS = out
        return _DESC_PAYLOADS


def load_fusion_defaults(lambda_override: float | None = None,
                         alpha_override: float | None = None):
    """Manual override > fusion_defaults.json > hardcoded fallback."""
    lam, alpha, src = DEFAULT_LAMBDA, DEFAULT_ALPHA, "fallback"
    if FUSION_DEFAULTS.exists():
        try:
            data = json.loads(FUSION_DEFAULTS.read_text())
            lam = float(data.get("lambda", DEFAULT_LAMBDA))
            alpha = float(data.get("alpha", DEFAULT_ALPHA))
            src = "file"
        except Exception:  # noqa: BLE001
            logger.warning("fusion_defaults.json unreadable — using fallback")
    if lambda_override is not None:
        lam, src = float(lambda_override), "override"
    if alpha_override is not None:
        alpha = float(alpha_override)
    return lam, alpha, src


def _z_scores(values: dict[str, float]) -> dict[str, float]:
    if not values:
        return {}
    vals = list(values.values())
    mu = sum(vals) / len(vals)
    var = sum((v - mu) ** 2 for v in vals) / len(vals)
    sd = math.sqrt(var) or 1e-9
    return {k: (v - mu) / sd for k, v in values.items()}


def _winsorize(values: dict[str, float], pct: float = WINSOR_PCT) -> dict[str, float]:
    if not values:
        return {}
    vals = sorted(values.values())
    k = max(0, int(len(vals) * pct / 100.0))
    lo, hi = vals[k], vals[len(vals) - 1 - k]
    return {key: min(max(v, lo), hi) for key, v in values.items()}


class VectorRetrieverAgent:
    """Layer-1 dense retrieval + Part-C fusion + Layer-2 hybrid chunks."""

    def __init__(
        self,
        dense: DenseEmbedder | None = None,
        sparse=None,
        layer1_k: int = 50,
        prior_top_k: int = 40,
        lambda_: float | None = None,
        alpha: float | None = None,
    ):
        import qdrant_client

        # shared process-wide embedders (never private copies — OOM guard)
        from agents.llm import (
            get_dense_embedder,
            get_raw_dense_embedder,
            get_raw_sparse_embedder,
        )

        self.dense = dense or get_dense_embedder()
        self.client = qdrant_client.QdrantClient(
            url=os.getenv("QDRANT_URL"),
            api_key=os.getenv("QDRANT_API_KEY") or None,
            timeout=120,
        )
        self.layer1_collection = os.getenv(
            "QDRANT_DESCRIPTIONS_COLLECTION", "descriptions"
        )
        self.layer2 = Layer2Retriever(dense=get_raw_dense_embedder(),
                                      sparse=get_raw_sparse_embedder())
        self.layer1_k = layer1_k
        self.prior_top_k = prior_top_k
        self.lambda_, self.alpha, self.fusion_source = load_fusion_defaults(
            lambda_, alpha
        )

    # ------------------------------------------------------------------ #
    # Layer 1 — dense file ranking (parallel with the graph retriever)
    # ------------------------------------------------------------------ #
    def layer1(self, sub_query: str, query_vec=None, top_k: int | None = None,
               decades: list[int] | None = None):
        """Top-k files by exact cos(query, Description) over every file,
        restricted to the S0 decade buckets when given (no file in the
        window → ungated). Falls back to the Qdrant query when the
        Description matrix is unavailable."""
        if query_vec is None:
            query_vec = self.dense.embed_query(sub_query)
        k = top_k or self.layer1_k
        try:
            import numpy as np

            from agents.graph_walk import description_matrix

            ids, mat = description_matrix()
            meta = description_payloads(self.client, self.layer1_collection)
        except Exception as exc:  # noqa: BLE001
            logger.warning("exact Layer 1 unavailable (%s) — Qdrant query", exc)
            return self._layer1_qdrant(query_vec, k), query_vec
        q = np.asarray(query_vec, dtype=np.float32)
        cos = mat @ (q / (np.linalg.norm(q) or 1.0))
        order = np.argsort(-cos)
        if decades:
            gated = [j for j in order
                     if _in_decades((meta.get(ids[j]) or {}).get("Year"), decades)]
            if gated:
                order = gated
            else:
                logger.info("Layer-1 decade gate %s matches no file — "
                            "ungated (recall-safe)", decades)
        hits = []
        for j in list(order)[:k]:
            p = meta.get(ids[j]) or {}
            hits.append(
                {
                    "filepath": ids[j],
                    "title": p.get("Title"),
                    "author": p.get("Author_Name"),
                    "year": p.get("Year"),
                    "category": p.get("Category"),
                    "cos": float(cos[j]),
                }
            )
        return hits, query_vec

    def _layer1_qdrant(self, query_vec, k: int) -> list[dict]:
        res = self.client.query_points(
            collection_name=self.layer1_collection,
            query=query_vec,
            using="dense",
            limit=k,
            with_payload=True,
        )
        return [
            {
                "filepath": p.payload.get("ID"),
                "title": p.payload.get("Title"),
                "author": p.payload.get("Author_Name"),
                "year": p.payload.get("Year"),
                "category": p.payload.get("Category"),
                "cos": float(p.score),
            }
            for p in res.points
        ]

    # ------------------------------------------------------------------ #
    # Part C — magnitude-aware prior fusion over the candidate union
    # ------------------------------------------------------------------ #
    def fuse(
        self,
        graph_file_scores: dict[str, float],
        layer1_hits: list[dict],
        lambda_: float | None = None,
        alpha: float | None = None,
        query_vec=None,
    ) -> tuple[dict[str, float], FusionInfo]:
        """Part-C fusion over the union of the Layer-1 hits and the graph
        files. With ``query_vec`` (the Layer-1 query vector) every union
        file gets its true cosine and z(cos) is taken against the cosines
        of ALL files for this query; without it, the legacy union z-score
        with a 0 cosine for files outside the Layer-1 hits."""
        lam = self.lambda_ if lambda_ is None else lambda_
        a = self.alpha if alpha is None else alpha
        if FUSION_METHOD == "rrf":
            return self._fuse_rrf(graph_file_scores, layer1_hits, lam, a)

        cos = {h["filepath"]: h["cos"] for h in layer1_hits if h["filepath"]}
        ppr = {fp: s for fp, s in graph_file_scores.items() if s > 0}
        union = set(cos) | set(ppr)

        # distribution-aware ε: one decade below smallest positive PPR
        if ppr:
            eps = a * min(ppr.values())
        else:
            eps = a * 1e-6
        log_ppr = {fp: math.log(ppr.get(fp, eps) + eps) for fp in union}
        log_ppr = _winsorize(log_ppr)

        zc, cos_norm = self._corpus_cos_z(union, query_vec), "corpus"
        if zc is None:
            zc = _z_scores({fp: cos.get(fp, 0.0) for fp in union})
            cos_norm = "union"
        zp = _z_scores({fp: log_ppr.get(fp, log_ppr.get(fp, math.log(2 * eps)))
                        for fp in union})
        fused = {
            fp: zc.get(fp, 0.0) + lam * zp.get(fp, 0.0) for fp in union
        }
        info = FusionInfo(lam, a, eps, len(union), self.fusion_source,
                          cos_norm)
        return fused, info

    def _fuse_rrf(
        self, graph_file_scores: dict[str, float], layer1_hits: list[dict],
        lam: float, a: float,
    ) -> tuple[dict[str, float], FusionInfo]:
        """Reciprocal-rank fusion of the Layer-1 ranking (exact, S0-gated)
        and the graph lane's ranking (its Stage-5 picks by walk score —
        every pick counts, whatever its walk mass): score(d) =
        Σ_lane 1 / (k + rank_lane(d)), k = 60, equal lane weights."""
        l1 = [h["filepath"] for h in layer1_hits if h.get("filepath")]
        graph = [fp for fp, _ in sorted(graph_file_scores.items(),
                                        key=lambda kv: (-kv[1], kv[0]))]
        fused: dict[str, float] = {}
        for ranking in (l1, graph):
            for r, fp in enumerate(dict.fromkeys(ranking), 1):
                fused[fp] = fused.get(fp, 0.0) + 1.0 / (FUSION_RRF_K + r)
        info = FusionInfo(lam, a, 0.0, len(fused), self.fusion_source,
                          "rank", "rrf")
        return fused, info

    @staticmethod
    def _corpus_cos_z(union: set[str], query_vec) -> dict[str, float] | None:
        """z(cos) of the union files against the cosine distribution of all
        files (None when the query vector or the matrix is unavailable; a
        file missing from the matrix gets the corpus mean, z = 0)."""
        if query_vec is None:
            return None
        try:
            import numpy as np

            from agents.graph_walk import description_matrix

            ids, mat = description_matrix()
        except Exception as exc:  # noqa: BLE001
            logger.warning("fusion: Description matrix unavailable (%s)", exc)
            return None
        q = np.asarray(query_vec, dtype=np.float32)
        cos = mat @ (q / (np.linalg.norm(q) or 1.0))
        mu, sd = float(cos.mean()), float(cos.std()) or 1e-9
        pos = {fp: j for j, fp in enumerate(ids)}
        return {fp: ((float(cos[pos[fp]]) - mu) / sd if fp in pos else 0.0)
                for fp in union}

    # ------------------------------------------------------------------ #
    # Layer 2 — hybrid chunks restricted to the fused prior set
    # ------------------------------------------------------------------ #
    def layer2_chunks(
        self,
        sub_query: str,
        prior_files: list[str],
        prior_weights: dict[str, float] | None = None,
        top_k: int = 20,
        rerank: bool = True,
        metadata_filter: Filter | None = None,
        soft_boost: float = 0.35,
    ) -> list[ChunkHit]:
        """Hybrid RRF (+ rerank) restricted to the doc-prior, plus a soft boost.

        The prior set is applied as a hard payload-ID filter (Level-2 spec:
        only the prior files' chunks are searched — selecting those files is
        the whole point of Layer 1), and the fused score re-enters as a soft
        additive boost within that set. 2026-10-10: no recall fallback — a
        filtered search that returns fewer than top_k hits returns just
        those hits; the filter is never relaxed to the whole collection.
        An empty prior (both lanes returned nothing) searches unfiltered.
        """
        if not prior_files:
            hits = self.layer2.retrieve(
                sub_query, top_k=top_k, rerank=rerank,
                query_filter=metadata_filter,
            )
            return self._apply_boost(sub_query, hits, None, 0.0)
        filt = Filter(
            must=[FieldCondition(key="ID", match=MatchAny(any=prior_files))]
        )
        if metadata_filter is not None:
            filt = Filter(
                must=[*filt.must, *metadata_filter.must]
            )
        hits = self.layer2.retrieve(
            sub_query, top_k=top_k, prefetch_k=max(100, top_k * 5),
            rerank=rerank, query_filter=filt,
        )
        if len(hits) < top_k:
            logger.info("Layer2 prior filter: %d < %d hits (kept, no "
                        "relaxation)", len(hits), top_k)
        return self._apply_boost(sub_query, hits, prior_weights, soft_boost)

    def _apply_boost(
        self,
        sub_query: str,
        hits: list[ChunkHit],
        prior_weights: dict[str, float] | None,
        strength: float,
    ) -> list[ChunkHit]:
        """Blend the fused doc-prior into the chunk ranking (soft, additive)."""
        if not prior_weights or strength <= 0:
            return hits
        w_max = max(prior_weights.values()) or 1.0
        w_norm = {k: v / w_max for k, v in prior_weights.items()}
        # normalize chunk scores for a comparable additive term
        s_lo = min(h.score for h in hits) if hits else 0.0
        s_hi = max(h.score for h in hits) if hits else 1.0
        rng = (s_hi - s_lo) or 1.0
        for h in hits:
            w = w_norm.get(h.id, 0.0)
            if w > 0:
                h.score = (h.score - s_lo) / rng + strength * w
        hits.sort(key=lambda h: -h.score)
        return hits

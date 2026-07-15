"""
Layer 2 hybrid retrieval — dense (jina-v3) + sparse (BM42) with server-side RRF.

Implements Part D step 3 of Ingestion-and-Retrieval.md for the ``chunks`` collection:
two prefetch branches (dense over the ``dense`` named vector, sparse over the
``bm42`` named sparse vector) fused by Qdrant's native ``FusionQuery(RRF)`` in a
single Query API call. Both branches embed / match against the ``chunk_summary``
(the raw ``Text_Chunk`` is returned from the payload, never embedded).

Reranking (jina-reranker-v2) and the Layer-1/graph doc-prior boost are later stages
layered on top of this function; this module is deliberately just the hybrid RRF
candidate generation.

Config from ``.env``: QDRANT_URL, QDRANT_API_KEY, QDRANT_CHUNKS_COLLECTION.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import (
    FieldCondition,
    Filter,
    FusionQuery,
    MatchAny,
    MatchValue,
    Fusion,
    Prefetch,
    Range,
)

from retrieval.embeddings import DenseEmbedder, SparseEmbedder
from retrieval.reranker import JinaReranker

logger = logging.getLogger(__name__)

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "bm42"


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
    score: float            # RRF fusion score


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


class Layer2Retriever:
    """Hybrid dense+BM42 retrieval with Qdrant-native RRF."""

    def __init__(
        self,
        collection: str | None = None,
        dense: DenseEmbedder | None = None,
        sparse: SparseEmbedder | None = None,
        reranker: JinaReranker | None = None,
    ):
        _load_env()
        url = os.getenv("QDRANT_URL")
        api_key = os.getenv("QDRANT_API_KEY")
        if not url or not api_key:
            raise RuntimeError("QDRANT_URL / QDRANT_API_KEY must be set in .env.")
        self.client = QdrantClient(url=url, api_key=api_key, timeout=120)
        self.collection = collection or os.getenv("QDRANT_CHUNKS_COLLECTION", "chunks")
        self.dense = dense or DenseEmbedder()
        self.sparse = sparse or SparseEmbedder()
        self.reranker = reranker or JinaReranker()

    def retrieve(
        self,
        query: str,
        top_k: int = 20,
        prefetch_k: int = 100,
        rerank_k: int = 100,
        rerank: bool = True,
        query_filter: Filter | None = None,
    ) -> list[ChunkHit]:
        """
        Run the hybrid Query API call, then optionally jina-reranker-v2 rerank.

        Args:
            query: user (sub-)query text.
            top_k: number of results to return (after reranking if enabled).
            prefetch_k: candidates pulled from EACH branch before fusion.
            rerank_k: number of RRF-fused candidates to send to the reranker.
            rerank: if True (and JINA_API_KEY set), rerank the fused candidates by
                cross-encoder relevance over the raw Text_Chunk; else return the RRF
                order.
            query_filter: optional metadata filter (applied to both branches).
        """
        dense_vec = self.dense.embed_query(query)
        sparse_vec = self.sparse.embed_query(query)

        # Fetch enough fused candidates to feed the reranker when enabled.
        fusion_limit = max(top_k, rerank_k) if rerank else top_k

        prefetch = [
            Prefetch(
                query=dense_vec,
                using=DENSE_VECTOR_NAME,
                filter=query_filter,
                limit=prefetch_k,
            ),
            Prefetch(
                query=sparse_vec,
                using=SPARSE_VECTOR_NAME,
                filter=query_filter,
                limit=prefetch_k,
            ),
        ]

        result = self.client.query_points(
            collection_name=self.collection,
            prefetch=prefetch,
            query=FusionQuery(fusion=Fusion.RRF),
            limit=fusion_limit,
            with_payload=True,
        )

        hits: list[ChunkHit] = []
        for p in result.points:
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
                    score=p.score,
                )
            )

        if rerank and hits:
            hits = self._rerank(query, hits, top_k)
        else:
            hits = hits[:top_k]

        logger.info(
            "Layer2 hybrid RRF%s: %d hits (prefetch_k=%d) for query %r",
            " + rerank" if rerank else "",
            len(hits),
            prefetch_k,
            query[:60],
        )
        return hits

    def _rerank(
        self, query: str, hits: list[ChunkHit], top_k: int
    ) -> list[ChunkHit]:
        """Reorder fused hits by jina-reranker-v2 relevance over raw Text_Chunk."""
        docs = [h.text_chunk for h in hits]
        ranked = self.reranker.rerank(query, docs, top_n=top_k)
        out: list[ChunkHit] = []
        for orig_idx, score in ranked:
            hit = hits[orig_idx]
            hit.score = score  # replace RRF score with cross-encoder relevance
            out.append(hit)
        return out

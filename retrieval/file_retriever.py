"""
Level 1 retrieval: Multi-query RRF search on file_summaries collections.

Flow:
1. Expand query into 3+ variants (LLM)
2. Embed each variant
3. Search {category}_files collection with each variant
4. Fuse results via RRF
5. Return top-10 file summaries with metadata
"""

import logging

import ollama
from qdrant_client import QdrantClient

from retrieval.query_expander import expand_query
from retrieval.rrf import reciprocal_rank_fusion, RRFResult

logger = logging.getLogger(__name__)

EMBEDDING_MODEL = "jina/jina-embeddings-v2-base-de:latest"
QDRANT_URL = "http://localhost:6333"


def _embed(texts: list[str]) -> list[list[float]]:
    resp = ollama.embed(model=EMBEDDING_MODEL, input=texts)
    return resp.embeddings


class FileRetriever:
    """Level 1: retrieve top-K file summaries using multi-query RRF."""

    def __init__(self, qdrant_url: str = QDRANT_URL):
        self.client = QdrantClient(url=qdrant_url, timeout=60)

    def retrieve(
        self,
        query: str,
        category: str,
        top_k: int = 10,
        per_query_k: int = 10,
    ) -> list[RRFResult]:
        """
        Retrieve top-K file summaries from a category using multi-query RRF.

        Args:
            query: User's search query
            category: Category to search in (lowercase)
            top_k: Final number of results after RRF fusion
            per_query_k: Number of results per query variant

        Returns:
            List of RRFResult with doc_id, score, and payload
            (payload includes file_summary, subcategory, etc.)
        """
        collection = f"{category.lower()}_files"

        # 1. Expand query
        variants = expand_query(query)
        logger.info(f"Query expanded to {len(variants)} variants")

        # 2. Embed all variants
        embeddings = _embed(variants)

        # 3. Search with each variant
        ranked_lists = []
        for i, emb in enumerate(embeddings):
            results = self.client.query_points(
                collection_name=collection,
                query=emb,
                limit=per_query_k,
                with_payload=True,
            )
            ranked_list = []
            for point in results.points:
                ranked_list.append({
                    "document_id": point.payload.get("document_id", ""),
                    "file_summary": point.payload.get("file_summary", ""),
                    "subcategory": point.payload.get("subcategory", ""),
                    "author": point.payload.get("author"),
                    "year": point.payload.get("year"),
                    "num_chunks": point.payload.get("num_chunks", 0),
                    "score": point.score,
                })
            ranked_lists.append(ranked_list)

        # 4. RRF fusion
        fused = reciprocal_rank_fusion(ranked_lists, top_n=top_k)
        logger.info(f"RRF returned {len(fused)} results for category={category}")

        return fused

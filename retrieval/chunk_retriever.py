"""
Level 2 retrieval: Filtered chunk search within a selected file.

After the agent selects the best file from file_summaries,
this module retrieves the actual chunks filtered by document_id.
"""

import logging

import ollama
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

logger = logging.getLogger(__name__)

EMBEDDING_MODEL = "jina/jina-embeddings-v2-base-de:latest"
QDRANT_URL = "http://localhost:6333"


def _embed(text: str) -> list[float]:
    resp = ollama.embed(model=EMBEDDING_MODEL, input=[text])
    return resp.embeddings[0]


class ChunkRetriever:
    """Level 2: retrieve chunks from a specific file within a category."""

    def __init__(self, qdrant_url: str = QDRANT_URL):
        self.client = QdrantClient(url=qdrant_url, timeout=60)

    def retrieve(
        self,
        query: str,
        category: str,
        document_id: str,
        top_k: int = 5,
        keyword_filter: list[str] | None = None,
    ) -> list[dict]:
        """
        Retrieve top-K chunks from a specific document.

        Args:
            query: Search query
            category: Category (lowercase)
            document_id: The document_id to filter on
            top_k: Number of chunks to return
            keyword_filter: Optional keywords to further filter results

        Returns:
            List of dicts with chunk_text, chunk_summary, keywords, score, etc.
        """
        collection = f"{category.lower()}_chunks"

        # Build filter
        must_conditions = [
            FieldCondition(key="document_id", match=MatchValue(value=document_id))
        ]
        if keyword_filter:
            for kw in keyword_filter:
                must_conditions.append(
                    FieldCondition(key="keywords", match=MatchValue(value=kw))
                )

        query_filter = Filter(must=must_conditions)

        # Embed query and search
        query_vector = _embed(query)
        results = self.client.query_points(
            collection_name=collection,
            query=query_vector,
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
        )

        chunks = []
        for point in results.points:
            chunks.append({
                "chunk_text": point.payload.get("chunk_text", ""),
                "chunk_summary": point.payload.get("chunk_summary", ""),
                "keywords": point.payload.get("keywords", []),
                "chunk_index": point.payload.get("chunk_index", -1),
                "document_id": point.payload.get("document_id", ""),
                "score": point.score,
            })

        logger.info(f"Retrieved {len(chunks)} chunks from {document_id}")
        return chunks

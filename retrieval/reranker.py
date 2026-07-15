"""
jina-reranker-v2 cross-encoder reranking (server-side, Jina Search Foundation API).

POST https://api.jina.ai/v1/rerank
  body: {model, query, documents:[str...], top_n, return_documents:false}
  resp: {results:[{index, relevance_score}, ...]}  (sorted by relevance desc)

Reranks the Layer-2 hybrid-RRF candidates against the raw ``Text_Chunk`` and
reorders them by cross-encoder relevance. Fails safe: on any error / missing key it
returns the input order unchanged so retrieval never blocks.

Config from ``.env``:
    JINA_API_KEY        (required to rerank; absent => no-op passthrough)
    JINA_RERANKER_MODEL (default "jina-reranker-v2-base-multilingual")
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

JINA_RERANK_URL = "https://api.jina.ai/v1/rerank"
DEFAULT_RERANKER_MODEL = "jina-reranker-v2-base-multilingual"


def _load_env() -> None:
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")


class JinaReranker:
    """Server-side cross-encoder reranker. No local model, no local infra."""

    def __init__(self, model: str | None = None, timeout: int = 120):
        _load_env()
        self.api_key = os.getenv("JINA_API_KEY")
        self.model = model or os.getenv("JINA_RERANKER_MODEL", DEFAULT_RERANKER_MODEL)
        self.timeout = timeout
        if not self.api_key:
            logger.warning(
                "JINA_API_KEY unset — JinaReranker will pass results through unranked."
            )

    def rerank(
        self,
        query: str,
        documents: list[str],
        top_n: int | None = None,
    ) -> list[tuple[int, float]]:
        """
        Rerank ``documents`` against ``query``.

        Returns a list of ``(original_index, relevance_score)`` sorted by relevance
        descending, truncated to ``top_n``. On any failure, returns the input order
        with score 0.0 (safe passthrough).
        """
        n = top_n or len(documents)
        if not documents:
            return []
        if not self.api_key:
            return [(i, 0.0) for i in range(min(n, len(documents)))]

        import requests

        try:
            resp = requests.post(
                JINA_RERANK_URL,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.model,
                    "query": query,
                    "documents": documents,
                    "top_n": n,
                    "return_documents": False,
                },
                timeout=self.timeout,
            )
            resp.raise_for_status()
            results = resp.json()["results"]
            return [(r["index"], r["relevance_score"]) for r in results]
        except Exception as exc:
            logger.warning("Reranker failed (%s); passing through unranked.", exc)
            return [(i, 0.0) for i in range(min(n, len(documents)))]

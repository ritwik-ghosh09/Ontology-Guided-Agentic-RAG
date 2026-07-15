"""
Query/ingest embedding helpers for the two-layer RAG design.

Centralizes the two vector modalities so ingestion and retrieval stay consistent
(same models, same task adapters, same sparse vocabulary):

- Dense: jina-embeddings-v3, 1024-d, cosine. Documents use task
  ``retrieval.passage``; queries use ``retrieval.query``. Runs LOCALLY (client-side)
  by default via SentenceTransformer ``jinaai/jina-embeddings-v3`` (free, no API
  charge, same model/dim as the ontology cache). Opt into the hosted Jina API only
  by setting ``JINA_EMBED_USE_API=1`` (this is decoupled from ``JINA_API_KEY``, which
  is used solely by the reranker).
- Sparse: BM42 (default) or BM25 via FastEmbed, computed LOCALLY (client-side). The
  SAME sparse model must be used at ingest and query time or the vocabularies won't
  line up. FastEmbed exposes ``embed`` for documents and ``query_embed`` for queries
  (BM42 weights query terms differently from passages).

All configuration is read from ``.env``:
    JINA_EMBED_USE_API      (default "0"; set "1" to use the hosted Jina API)
    JINA_API_KEY            (only needed if JINA_EMBED_USE_API=1; also used by reranker)
    JINA_DENSE_MODEL        (default "jina-embeddings-v3")
    SPARSE_MODEL            (default "Qdrant/bm42-all-minilm-l6-v2-attentions")
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from qdrant_client.models import SparseVector

logger = logging.getLogger(__name__)

DENSE_DIM = 1024
DEFAULT_JINA_MODEL = "jina-embeddings-v3"
DEFAULT_SPARSE_MODEL = "Qdrant/bm42-all-minilm-l6-v2-attentions"
JINA_API_URL = "https://api.jina.ai/v1/embeddings"

# jina-v3 task adapters (LoRA) — must differ for asymmetric retrieval.
TASK_PASSAGE = "retrieval.passage"
TASK_QUERY = "retrieval.query"


def _load_env() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    load_dotenv(repo_root / ".env")


# --------------------------------------------------------------------------- #
# Dense (jina-v3)
# --------------------------------------------------------------------------- #
class DenseEmbedder:
    """jina-v3 dense embeddings, LOCAL (client-side) by default.

    Runs ``jinaai/jina-embeddings-v3`` locally via SentenceTransformer (free, no
    API charge, same model/dim as the ontology cache). This is intentionally
    decoupled from ``JINA_API_KEY`` (which is used only for the reranker) so that
    enabling reranking never silently pushes embeddings onto the paid Jina API.

    To opt into the hosted Jina embeddings API instead, set ``JINA_EMBED_USE_API=1``
    (requires ``JINA_API_KEY``).
    """

    def __init__(self, model: str | None = None):
        _load_env()
        self.model = model or os.getenv("JINA_DENSE_MODEL", DEFAULT_JINA_MODEL)
        self.api_key = os.getenv("JINA_API_KEY")
        self.use_api = os.getenv("JINA_EMBED_USE_API", "0").lower() in ("1", "true", "yes")
        self._st_model = None  # lazy local model

    # -- public API -- #
    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, TASK_PASSAGE)

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], TASK_QUERY)[0]

    # -- providers -- #
    def _embed(self, texts: list[str], task: str) -> list[list[float]]:
        if not texts:
            return []
        if self.use_api and self.api_key:
            return self._embed_api(texts, task)
        return self._embed_local(texts, task)

    def _embed_api(self, texts: list[str], task: str) -> list[list[float]]:
        import requests

        payload = {
            "model": self.model,
            "task": task,
            "dimensions": DENSE_DIM,
            "normalized": True,
            "input": [{"text": t} for t in texts],
        }
        resp = requests.post(
            JINA_API_URL,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=120,
        )
        resp.raise_for_status()
        data = resp.json()["data"]
        # API may return out of order; sort by index defensively.
        data.sort(key=lambda d: d["index"])
        return [d["embedding"] for d in data]

    def _embed_local(self, texts: list[str], task: str) -> list[list[float]]:
        if self._st_model is None:
            from sentence_transformers import SentenceTransformer

            logger.info(
                "JINA_API_KEY unset — loading local jinaai/jina-embeddings-v3 "
                "(task adapter=%s at call time).",
                task,
            )
            self._st_model = SentenceTransformer(
                "jinaai/jina-embeddings-v3",
                trust_remote_code=True,
                truncate_dim=DENSE_DIM,
            )
        vecs = self._st_model.encode(
            texts,
            task=task,
            prompt_name=task,
            normalize_embeddings=True,
        )
        return [v.tolist() for v in vecs]


# --------------------------------------------------------------------------- #
# Sparse (BM42 / BM25)
# --------------------------------------------------------------------------- #
class SparseEmbedder:
    """FastEmbed sparse embeddings (BM42 by default). Shared by ingest + query."""

    def __init__(self, model: str | None = None):
        _load_env()
        self.model_name = model or os.getenv("SPARSE_MODEL", DEFAULT_SPARSE_MODEL)
        from fastembed import SparseTextEmbedding

        self._model = SparseTextEmbedding(model_name=self.model_name)

    def embed_documents(self, texts: list[str]) -> list[SparseVector]:
        return [
            SparseVector(indices=e.indices.tolist(), values=e.values.tolist())
            for e in self._model.embed(texts)
        ]

    def embed_query(self, text: str) -> SparseVector:
        emb = next(iter(self._model.query_embed(text)))
        return SparseVector(indices=emb.indices.tolist(), values=emb.values.tolist())

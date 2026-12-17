"""Embedding helpers for ingestion and retrieval.

Layer 1 and the ontology use jina-embeddings-v3 (dense, run locally) and
BM42 (sparse). Layer 2 uses Qwen3-Embedding-4B over the FAU API and BM25.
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

# jina-v3 task adapters, different for passages and queries
TASK_PASSAGE = "retrieval.passage"
TASK_QUERY = "retrieval.query"


def _load_env() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    load_dotenv(repo_root / ".env")


# --------------------------------------------------------------------------- #
# Dense (jina-v3)
# --------------------------------------------------------------------------- #
class DenseEmbedder:
    """jina-v3 dense embeddings, run locally by default.

    Set JINA_EMBED_USE_API=1 to use the hosted Jina API instead
    (needs JINA_API_KEY). Encode calls are serialized with a lock.
    """

    _encode_lock = None  # class-level, created lazily (avoid fork issues)

    def __init__(self, model: str | None = None):
        _load_env()
        self.model = model or os.getenv("JINA_DENSE_MODEL", DEFAULT_JINA_MODEL)
        self.api_key = os.getenv("JINA_API_KEY")
        self.use_api = os.getenv("JINA_EMBED_USE_API", "0").lower() in ("1", "true", "yes")
        self._st_model = None  # lazy local model
        self._lock = None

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
        import threading

        if self._lock is None:
            # create lazily per instance (fork-safe)
            self._lock = threading.Lock()
        with self._lock:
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


# --------------------------------------------------------------------------- #
# Layer-2 raw-chunk index: dense and BM25 lanes over the raw chunk text. Its
# vectors are only compared with Layer-2 query vectors of the same model.
# --------------------------------------------------------------------------- #
RAW_INDEX_CONFIG = Path(__file__).resolve().parent.parent / "config" / "l2_raw_index.json"
DEFAULT_RAW_DENSE_MODEL = "Qwen/Qwen3-Embedding-4B"
DEFAULT_RAW_DENSE_URL = "https://hub.nhr.fau.de/api/llmgw/v1"
DEFAULT_RAW_DENSE_DIM = 1024
RAW_QUERY_INSTRUCTION = (
    "Instruct: Given a question about historical German texts, retrieve "
    "passages that answer it\nQuery: "
)
DEFAULT_RAW_SPARSE_MODEL = "Qdrant/bm25"
DEFAULT_RAW_SPARSE_LANGUAGE = "german"


def raw_index_config() -> dict:
    """The raw-chunk index parameters ({} before the first ingest)."""
    import json

    try:
        return json.loads(RAW_INDEX_CONFIG.read_text())
    except (OSError, ValueError):
        return {}


# contextual Layer-2 index: same model and
# size as the raw index, own BM25 avg_len
CTX_INDEX_CONFIG = Path(__file__).resolve().parent.parent / "config" / "l2_ctx_index.json"


def ctx_index_config() -> dict:
    """The contextual index parameters ({} before its first ingest)."""
    import json

    try:
        return json.loads(CTX_INDEX_CONFIG.read_text())
    except (OSError, ValueError):
        return {}


class RawDenseEmbedder:
    """Dense embeddings of the raw chunks from
    an OpenAI style /embeddings endpoint.

    Qwen3-Embedding-4B on the FAU gateway by default.
    The vectors are cut to dim and normalized again.
    """

    def __init__(self, model: str | None = None, dim: int | None = None):
        import threading

        _load_env()
        cfg = raw_index_config()
        self.model = model or os.getenv("L2_DENSE_MODEL") or cfg.get(
            "dense_model", DEFAULT_RAW_DENSE_MODEL)
        self.dim = int(dim or os.getenv("L2_DENSE_DIM") or cfg.get(
            "dense_dim", DEFAULT_RAW_DENSE_DIM))
        self.base_url = (os.getenv("L2_DENSE_BASE_URL") or DEFAULT_RAW_DENSE_URL).rstrip("/")
        self.api_key = os.getenv(os.getenv("L2_DENSE_API_KEY_ENV", "OPENAI_API_KEY"), "")
        self._cache: dict[str, list[float]] = {}
        self._cache_lock = threading.Lock()

    def _post(self, texts: list[str], timeout: float, retries: int) -> list[list[float]]:
        import time

        import numpy as np
        import requests

        last = None
        for attempt in range(retries + 1):
            try:
                resp = requests.post(
                    f"{self.base_url}/embeddings",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json={"model": self.model, "input": texts},
                    timeout=timeout,
                )
                resp.raise_for_status()
                data = sorted(resp.json()["data"], key=lambda d: d["index"])
                mat = np.asarray([d["embedding"] for d in data], dtype=np.float32)
                mat = mat[:, : self.dim]
                mat /= np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-12)
                return mat.tolist()
            except Exception as exc:  # noqa: BLE001
                last = exc
                time.sleep(min(30.0, 2.0 * (attempt + 1)))
        raise RuntimeError(f"raw dense embedding failed: {last}")

    def embed_passages(self, texts: list[str], timeout: float = 300.0,
                       retries: int = 5) -> list[list[float]]:
        return self._post(list(texts), timeout, retries) if texts else []

    def embed_query(self, text: str) -> list[float] | None:
        with self._cache_lock:
            if text in self._cache:
                return self._cache[text]
        try:
            # short timeout so a slow gateway does
            # not stall the TODO (BM25 still answers)
            vec = self._post([RAW_QUERY_INSTRUCTION + text], 15.0, 2)[0]
        except Exception as exc:  # noqa: BLE001
            logger.warning("Layer-2 query embedding unavailable (%s) — "
                           "BM25 lane only", exc)
            return None
        with self._cache_lock:
            if len(self._cache) > 4096:
                self._cache.clear()
            self._cache[text] = vec
        return vec


class RawSparseEmbedder:
    """BM25 over the raw chunk text (German stemmer and stop words)."""

    def __init__(self, avg_len: float | None = None):
        from fastembed.sparse.bm25 import Bm25

        _load_env()
        cfg = raw_index_config()
        self.model_name = cfg.get("sparse_model", DEFAULT_RAW_SPARSE_MODEL)
        self.language = cfg.get("sparse_language", DEFAULT_RAW_SPARSE_LANGUAGE)
        self.avg_len = float(avg_len or cfg.get("bm25_avg_len") or 256.0)
        self._model = Bm25(self.model_name, language=self.language,
                           avg_len=self.avg_len)

    def token_length(self, text: str) -> int:
        """Token count after stop words and stemming (the unit of avg_len)."""
        from fastembed.common.utils import remove_non_alphanumeric

        m = self._model
        return len(m._stem(m.tokenizer.tokenize(remove_non_alphanumeric(text))))

    def embed_documents(self, texts: list[str]) -> list[SparseVector]:
        return [
            SparseVector(indices=e.indices.tolist(), values=e.values.tolist())
            for e in self._model.embed(texts)
        ]

    def embed_query(self, text: str) -> SparseVector:
        emb = next(iter(self._model.query_embed(text)))
        return SparseVector(indices=emb.indices.tolist(), values=emb.values.tolist())

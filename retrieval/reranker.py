"""Cross-encoder reranking with jina-reranker-v2.

Uses the Jina API when JINA_API_KEY is set, else runs the same
model locally. Long chunks are scored by their best windows.
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

JINA_RERANK_URL = "https://api.jina.ai/v1/rerank"
DEFAULT_RERANKER_MODEL = "jina-reranker-v2-base-multilingual"
DEFAULT_LOCAL_RERANKER_MODEL = "jinaai/jina-reranker-v2-base-multilingual"

_LOCAL_MODEL = None
_LOCAL_LOAD_LOCK = threading.Lock()
_LOCAL_RUN_LOCK = threading.Lock()   # ONNX session shared across TODO threads
_LOCAL_FAILED = False
LOCAL_BATCH = int(os.getenv("JINA_RERANK_BATCH", "8"))
WINDOW_CHARS = int(os.getenv("JINA_RERANK_WINDOW_CHARS", "3000"))
# windows scored per long document: the ones that share the most query words
MAX_DOC_WINDOWS = int(os.getenv("JINA_RERANK_MAX_WINDOWS", "2"))


def _load_env() -> None:
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")


def _local_enabled() -> bool:
    return os.getenv("JINA_RERANK_LOCAL", "1").lower() not in ("0", "false", "no")


def _local_model():
    """The process-wide local cross-encoder (lazy; None when unavailable)."""
    global _LOCAL_MODEL, _LOCAL_FAILED
    if _LOCAL_MODEL is not None or _LOCAL_FAILED:
        return _LOCAL_MODEL
    with _LOCAL_LOAD_LOCK:
        if _LOCAL_MODEL is None and not _LOCAL_FAILED:
            name = os.getenv("JINA_RERANK_LOCAL_MODEL",
                             DEFAULT_LOCAL_RERANKER_MODEL)
            try:
                from fastembed.rerank.cross_encoder import TextCrossEncoder

                _LOCAL_MODEL = TextCrossEncoder(model_name=name)
                max_tok = os.getenv("JINA_RERANK_MAX_TOKENS")
                if max_tok:
                    _LOCAL_MODEL.model.tokenizer.enable_truncation(
                        max_length=int(max_tok))
                logger.info("local reranker loaded: %s (batch %d, max tokens "
                            "%s)", name, LOCAL_BATCH, max_tok or "model")
            except Exception as exc:  # noqa: BLE001
                _LOCAL_FAILED = True
                logger.warning("local reranker unavailable (%s)", exc)
    return _LOCAL_MODEL


class JinaReranker:
    """jina-reranker-v2 cross-encoder: the Jina API with a key, else local."""

    def __init__(self, model: str | None = None, timeout: int = 120):
        _load_env()
        self.api_key = os.getenv("JINA_API_KEY")
        self.model = model or os.getenv("JINA_RERANKER_MODEL", DEFAULT_RERANKER_MODEL)
        self.timeout = timeout
        self.local = _local_enabled()
        if not self.api_key and not self.local:
            logger.warning(
                "JINA_API_KEY unset and JINA_RERANK_LOCAL=0 — JinaReranker "
                "will pass results through unranked."
            )

    @property
    def backend(self) -> str:
        if self.api_key:
            return "api"
        return "local" if self.local else "passthrough"

    def rerank(
        self,
        query: str,
        documents: list[str],
        top_n: int | None = None,
    ) -> list[tuple[int, float]]:
        """Rerank documents against the query.

        Returns [(original_index, score)] best first, at most top_n.
        On any error it returns the input order with score 0.0.
        """
        n = top_n or len(documents)
        if not documents:
            return []
        if self.api_key:
            ranked = self._rerank_api(query, documents, n)
            if ranked is not None:
                return ranked
        if self.local:
            ranked = self._rerank_local(query, documents, n)
            if ranked is not None:
                return ranked
        return [(i, 0.0) for i in range(min(n, len(documents)))]

    def _rerank_api(self, query: str, documents: list[str], n: int):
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
            logger.warning("Jina rerank API failed (%s); trying local.", exc)
            return None

    @staticmethod
    def _rerank_local(query: str, documents: list[str], n: int):
        model = _local_model()
        if model is None:
            return None
        try:
            # MaxP: a long document is scored per
            # window and keeps its best window
            from retrieval.text_windows import query_terms, windows

            terms = query_terms(query)
            pieces, owner = [], []
            for i, doc in enumerate(documents):
                if WINDOW_CHARS and len(doc) > WINDOW_CHARS:
                    wins = windows(doc, size=WINDOW_CHARS,
                                   overlap=WINDOW_CHARS // 10,
                                   max_windows=10_000)
                    if len(wins) > MAX_DOC_WINDOWS:
                        keep = sorted(range(len(wins)), key=lambda j: (
                            -len(terms & query_terms(wins[j])), j))
                        wins = [wins[j] for j in sorted(keep[:MAX_DOC_WINDOWS])]
                else:
                    wins = [doc]
                pieces.extend(wins)
                owner.extend([i] * len(wins))
            # batch pieces of similar length together, so
            # there is less padding (scores do not change)
            by_len = sorted(range(len(pieces)), key=lambda i: len(pieces[i]))
            with _LOCAL_RUN_LOCK:
                sorted_scores = list(model.rerank(
                    query, [pieces[i] for i in by_len],
                    batch_size=LOCAL_BATCH))
            scores = [float("-inf")] * len(documents)
            for k, sc in zip(by_len, sorted_scores):
                scores[owner[k]] = max(scores[owner[k]], float(sc))
            order = sorted(range(len(documents)), key=lambda i: -scores[i])
            return [(i, float(scores[i])) for i in order[:n]]
        except Exception as exc:  # noqa: BLE001
            logger.warning("local rerank failed (%s); passing through.", exc)
            return None

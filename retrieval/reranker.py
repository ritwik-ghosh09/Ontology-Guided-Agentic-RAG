"""
jina-reranker-v2 cross-encoder reranking — Jina API or local.

Reranks the Layer-2 hybrid-RRF candidates against the raw ``Text_Chunk`` and
reorders them by cross-encoder relevance. Two backends, same model:

- **Jina Search Foundation API** (when ``JINA_API_KEY`` is set):
  POST https://api.jina.ai/v1/rerank
    body: {model, query, documents:[str...], top_n, return_documents:false}
    resp: {results:[{index, relevance_score}, ...]}  (sorted by relevance desc)
  An API error falls back to the local backend.
- **Local** (2026-10-09, default when no key is set):
  ``jinaai/jina-reranker-v2-base-multilingual`` through FastEmbed's ONNX
  ``TextCrossEncoder`` on CPU (no flash-attn needed; downloaded once). One
  copy per process: ``Layer2Retriever`` — and so a ``JinaReranker`` — is
  created per chunk-probe call, so the model lives at module level behind a
  lock (the same out-of-memory guard as the shared embedders).

Fails safe: when neither backend is available it returns the input order
unchanged so retrieval never blocks.

Config from ``.env``:
    JINA_API_KEY            (optional; selects the API backend)
    JINA_RERANKER_MODEL     (API model name, default
                             "jina-reranker-v2-base-multilingual")
    JINA_RERANK_LOCAL       (default "1"; "0" disables the local backend)
    JINA_RERANK_LOCAL_MODEL (default "jinaai/jina-reranker-v2-base-multilingual")
    JINA_RERANK_BATCH       (local documents per ONNX batch, default 8 — the
                             FastEmbed default 64 at the model's 1024-token
                             limit pushed the process to 28 GB RSS and the
                             OOM killer on 2026-10-09)
    JINA_RERANK_MAX_TOKENS  (optional local truncation below the model's
                             1024 tokens; unset = the model's own limit)
    JINA_RERANK_WINDOW_CHARS (local MaxP window, default 3000; 0 = off)
    JINA_RERANK_MAX_WINDOWS  (windows scored per long document, default 2:
                             the ones sharing the most query terms)

MaxP windows (2026-10-18): Layer 2 now reranks RAW chunks (median 1,134
chars, p95 3,778, p99 10,909), and at the model's 1,024-token limit
(~3,900 chars of German) a long chunk lost its tail — a traced gold
mention sat at char 4,262 of 4,713. A document longer than the window is
cut into ``retrieval.text_windows`` windows (10 % overlap); the
JINA_RERANK_MAX_WINDOWS windows sharing the most query terms are scored
and the document keeps its best window's score. Benchmark (v6 raw-hybrid
pools, 36 sub-questions × 50 chunks of their gold files, CPU), with the
final order fused with the first-stage rank (Layer2Retriever):

| cross-encoder                                   | MRR   | R@10  | R@20  | s/100 docs |
|-------------------------------------------------|-------|-------|-------|------------|
| none (first-stage RRF order)                    | 0.531 | 0.762 | 0.905 | —          |
| jina-v2, 1,024-token truncation (before)        | 0.489 | 0.690 | 0.810 | 19.1       |
| jina-v2, all windows (≤ 12), fused              | 0.543 | 0.786 | 0.881 | 46.3       |
| **jina-v2, 2 anchored 3,000-char windows, fused** | 0.537 | 0.786 | 0.881 | 18.5       |
| gte-multilingual-reranker-base (8k), alone      | 0.454 | 0.738 | 0.857 | 98.8       |
| jina-reranker-v1-turbo-en (8k, predecessor)     | 0.322 | 0.524 | 0.690 | 5.8        |

The long-context alternatives score lower on this historic German corpus
(jina-v1 is English-only); bge-reranker-v2-m3 (568M, 8k) was not kept —
about twice gte's compute on this CPU.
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
# windows scored per long document: the ones sharing the most query terms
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
    """jina-reranker-v2 cross-encoder: Jina API when keyed, else local."""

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
        """
        Rerank ``documents`` against ``query``.

        Returns a list of ``(original_index, relevance_score)`` sorted by relevance
        descending, truncated to ``top_n``. On any failure, returns the input order
        with score 0.0 (safe passthrough).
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
            # MaxP: a document over WINDOW_CHARS is scored per window and
            # keeps its best window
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
            # batch pieces of similar length together: each ONNX batch is
            # padded to its longest pair, so length-sorting removes most of
            # the padding work without changing any score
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

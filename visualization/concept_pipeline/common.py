"""Shared helpers for the concept ontology pipeline.

Centralizes: repo paths, the description_v2 cache loading, the jina-v3
re-embedding recipe (for scoring concept-phrase subsumption), the FAU LLM API
loader (the module file name contains a hyphen so it is loaded via importlib),
the §9 concurrent LLM worker pool (retry + adaptive throttling), and Neo4j
connection config sourced from ``.env``.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import hashlib
import os
import sys
import threading
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger("common")

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / "visualization" / "cache"
OUT_DIR = Path(__file__).resolve().parent / "out"

# jina-v3 embedding recipe (must match description_embedder.py so concept-phrase
# vectors live in the same space as the cached description vectors).
EMBED_MODEL = "jinaai/jina-embeddings-v3"
EMBED_TASK = "separation"
OUTPUT_DIM = 1024


# --------------------------------------------------------------------------- #
# Cache loading
# --------------------------------------------------------------------------- #
@dataclass
class Cache:
    """The ``description_v2`` embedding cache (Stage 1).

    ``emb`` rows align 1:1 with ``rows`` (and with ``point_ids``).
    """

    source: str
    emb: np.ndarray                # (N, 1024) float32, L2-normalized
    rows: list[dict[str, Any]]     # {point_id, parent, category, filepath, text}
    corpus_hash: str

    @property
    def point_ids(self) -> list[str]:
        return [r["point_id"] for r in self.rows]


def load_cache(source: str) -> Cache:
    """Load the ``{source}_embeddings.npy`` / ``{source}_meta.json`` pair."""
    emb_path = CACHE_DIR / f"{source}_embeddings.npy"
    meta_path = CACHE_DIR / f"{source}_meta.json"
    if not emb_path.exists() or not meta_path.exists():
        sys.exit(
            f"ERROR: cache for '{source}' not found under {CACHE_DIR}. "
            "Run: python visualization/description_embedder.py"
        )
    emb = np.load(emb_path).astype(np.float32)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    rows = meta["rows"]
    if emb.shape[0] != len(rows):
        sys.exit(
            f"ERROR: '{source}' cache mismatch: {emb.shape[0]} vectors vs {len(rows)} rows"
        )
    return Cache(source=source, emb=emb, rows=rows, corpus_hash=meta.get("corpus_hash", ""))


def index_by_point_id(cache: Cache) -> dict[str, int]:
    """Map ``point_id`` -> row index for fast joins across caches."""
    return {pid: i for i, pid in enumerate(cache.point_ids)}


# --------------------------------------------------------------------------- #
# Whitening (Stage 2 isotropy correction)
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def load_whitening() -> tuple[np.ndarray, np.ndarray] | None:
    """Return fitted ``(mu, W)`` from ``out/whitening_params.npy`` if present.

    Layout: ``vstack([mu (1, D), W (D, D)])`` — see ``embedding_space.py``.
    ``None`` before Stage 2 has run (raw-space behavior is preserved).
    """
    path = OUT_DIR / "whitening_params.npy"
    if not path.exists():
        return None
    arr = np.load(path).astype(np.float32)
    return arr[0], arr[1:]


def apply_whitening(vectors: np.ndarray) -> np.ndarray:
    """Apply the corpus-fitted whitening transform (fit on corpus, transform
    here) and re-normalize rows — the identical transform used on corpus rows."""
    params = load_whitening()
    if params is None:
        return vectors
    mu, w = params
    x = (vectors - mu) @ w
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(norms, 1e-12)).astype(np.float32)


# --------------------------------------------------------------------------- #
# jina-v3 re-embedding (for subsumption scoring of concept phrases)
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def _embedder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBED_MODEL, trust_remote_code=True, truncate_dim=OUTPUT_DIM)


def embed_phrases(texts: list[str]) -> np.ndarray:
    """Embed short concept phrases into the cached description vector space.

    Returns an ``(N, 1024)`` float32 array, L2-normalized (cosine-ready).
    When Stage 2 whitening params exist, the *identical* transform is applied
    so phrase vectors stay comparable to whitened corpus vectors.
    """
    if not texts:
        return np.zeros((0, OUTPUT_DIM), dtype=np.float32)
    arr = _embedder().encode(
        texts,
        task=EMBED_TASK,
        batch_size=16,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)
    return apply_whitening(arr)


# --------------------------------------------------------------------------- #
# FAU LLM API (module file name has a hyphen -> importlib)
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def _fau_module():
    path = REPO_ROOT / "fau-llm-api.py"
    spec = importlib.util.spec_from_file_location("fau_llm_api", path)
    if spec is None or spec.loader is None:
        sys.exit(f"ERROR: cannot load LLM API module at {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_tls_api = threading.local()
_use_thread_local_api = False  # flipped by the worker pool on pool exhaustion


@lru_cache(maxsize=1)
def _shared_llm_api():
    return _fau_module().FauLlmApi()


def llm_api():
    """Return a ``FauLlmApi`` instance usable from the calling thread.

    Normally one shared instance; after the worker pool observes connection-pool
    exhaustion it switches to per-thread instances via ``threading.local()``
    (§9.1 fallback), transparently behind this accessor.
    """
    if _use_thread_local_api:
        inst = getattr(_tls_api, "instance", None)
        if inst is None:
            inst = _fau_module().FauLlmApi()
            _tls_api.instance = inst
        return inst
    return _shared_llm_api()


def structured_response_base():
    """Return the ``StructuredResponse`` base class for defining schemas."""
    return _fau_module().StructuredResponse


# --------------------------------------------------------------------------- #
# NVIDIA NIM lanes (v3.1, 2026-10-04): NVIDIA's free frontier models on every
# NVIDIA_API_KEY{,2,3,4} concurrently. One lane per key; dispatch picks the
# healthy lane with the least usage, then the least busy one (never round
# robin); each key carries its own 40 requests/min gate. Models are addressed
# as "nim:<model id>" through ``LlmPool.llm_call``.
#
# v3.3 (2026-10-09): the FAU/NHR gateway (hub.nhr.fau.de, key OPENAI_API_KEY)
# is one more lane of the same router class, addressed as "fau:<model id>"
# (gpt-oss-120b judges Stage 11 there) — bulk judging stays off FauLlmApi's
# Cerebras-first gpt-oss failover chain.
# --------------------------------------------------------------------------- #
NIM_PREFIX = "nim:"
EXP_PREFIX = "exp:"           # EXPERIENTIAL_BASE_URL gateway (stand-in judge)
EXP_LANE_CAPACITY = 8
FAU_PREFIX = "fau:"           # FAU/NHR LLM gateway (v3.3 consensus judge)
FAU_BASE_URL = "https://hub.nhr.fau.de/api/llmgw/v1"
FAU_LANE_CAPACITY = 32        # the FAU gateway sustains ~32 concurrent calls
NIM_BASE_URL = "https://integrate.api.nvidia.com/v1"
NIM_KEY_VARS = ("NVIDIA_API_KEY", "NVIDIA_API_KEY2", "NVIDIA_API_KEY3",
                "NVIDIA_API_KEY4")
NIM_RPM = 40                 # free-tier requests per minute, per key
NIM_LANE_CAPACITY = 16       # in-flight requests per key
NIM_MAX_TOKENS = 16384       # reasoning + batched multi-pair replies
NIM_TIMEOUT = 600.0          # seconds; frontier reasoning calls take minutes
_NIM_HARD_COOLDOWN = 6 * 3600.0


class _NimLane:
    def __init__(self, name: str, api_key: str, rate_gate,
                 base_url: str = NIM_BASE_URL,
                 capacity: int = NIM_LANE_CAPACITY,
                 stream: bool = True,
                 max_tokens: int | None = NIM_MAX_TOKENS):
        from openai import OpenAI

        self.name = name
        self.client = OpenAI(api_key=api_key, base_url=base_url,
                             timeout=NIM_TIMEOUT, max_retries=0)
        self.rate_gate = rate_gate          # None = no per-lane rate limit
        self.capacity = capacity
        self.stream = stream                # NIM hangs on long unstreamed calls
        self.max_tokens = max_tokens        # None = the endpoint's default
        self.in_flight = 0
        self.sent = 0
        self.ok = 0
        self.failed = 0
        self.cooldown_until = 0.0


class NimRouter:
    """Least usage first, then least busy, across the NVIDIA key lanes."""

    def __init__(self, lanes: list[_NimLane] | None = None):
        if lanes is None:
            from dotenv import load_dotenv

            load_dotenv(REPO_ROOT / ".env")
            gate_cls = _fau_module()._SlidingWindowRateGate
            lanes = [
                _NimLane(f"nv{i}", os.environ[var], gate_cls(NIM_RPM, 60.0))
                for i, var in enumerate(NIM_KEY_VARS, 1) if os.getenv(var)
            ]
        if not lanes:
            raise RuntimeError("no API key configured for this router")
        self.lanes = lanes
        self._cv = threading.Condition()
        logger.info("LLM lanes: %s", [l.name for l in self.lanes])

    def _acquire(self) -> _NimLane:
        with self._cv:
            while True:
                now = time.monotonic()
                healthy = [l for l in self.lanes if l.cooldown_until <= now]
                if not healthy:
                    wake = min(l.cooldown_until for l in self.lanes)
                    self._cv.wait(max(wake - now, 0.05))
                    continue
                free = sorted(
                    (l for l in healthy if l.in_flight < l.capacity),
                    key=lambda l: (l.sent / l.capacity,
                                   l.in_flight / l.capacity),
                )
                for lane in free:
                    if lane.rate_gate is None or lane.rate_gate.try_acquire():
                        lane.in_flight += 1
                        lane.sent += 1
                        return lane
                self._cv.wait(0.25)   # all full or rate-gated: re-check

    def _release(self, lane: _NimLane, ok: bool,
                 cooldown: float | None = None) -> None:
        with self._cv:
            lane.in_flight = max(0, lane.in_flight - 1)
            if ok:
                lane.ok += 1
            else:
                lane.failed += 1
            if cooldown:
                lane.cooldown_until = max(lane.cooldown_until,
                                          time.monotonic() + cooldown)
            self._cv.notify_all()

    def chat(self, model: str, system_prompt: str, user_prompt: str,
             temperature: float, response_model=None,
             timeout: float | None = None):
        """One completion on the best lane (streamed where the lane streams);
        a validated ``response_model`` instance when given, else the text.
        ``timeout`` overrides the lane's request timeout. Errors are
        re-raised for the pool's transient-retry logic."""
        import openai

        if response_model is not None:
            system_prompt = (
                f"{system_prompt}\n\n"
                "Respond ONLY with a single valid JSON object that strictly "
                "matches the following JSON Schema. Output raw JSON — no "
                "markdown fences, no explanations.\n\n"
                f"{json.dumps(response_model.model_json_schema(), indent=2)}"
            )
        lane = self._acquire()
        ok, cooldown = False, None
        try:
            kwargs = {"model": model, "temperature": temperature,
                      "messages": [{"role": "system", "content": system_prompt},
                                   {"role": "user", "content": user_prompt}]}
            if lane.max_tokens:
                kwargs["max_tokens"] = lane.max_tokens
            if timeout:
                kwargs["timeout"] = timeout
            if lane.stream:
                parts = []
                for ch in lane.client.chat.completions.create(stream=True,
                                                              **kwargs):
                    if ch.choices and ch.choices[0].delta.content:
                        parts.append(ch.choices[0].delta.content)
                text = "".join(parts)
            else:
                r = lane.client.chat.completions.create(**kwargs)
                text = r.choices[0].message.content or ""
            ok = True
        except openai.RateLimitError as exc:
            hdrs = getattr(getattr(exc, "response", None), "headers", {}) or {}
            try:
                cooldown = float(hdrs.get("retry-after") or 60.0)
            except ValueError:
                cooldown = 60.0
            raise
        except (openai.AuthenticationError, openai.PermissionDeniedError):
            cooldown = _NIM_HARD_COOLDOWN      # this key is unusable
            raise
        finally:
            self._release(lane, ok, cooldown)
        if response_model is None:
            return text
        return response_model.model_validate_json(
            _fau_module()._strip_json_fences(text))

    def stats(self) -> dict:
        with self._cv:
            return {l.name: {"sent": l.sent, "ok": l.ok, "failed": l.failed}
                    for l in self.lanes}


_routers: dict[str, NimRouter] = {}
_routers_lock = threading.Lock()


def nim_router() -> NimRouter:
    """Process-wide NVIDIA router (lock: concurrent first calls must share
    one router, or each would get its own rate gates)."""
    with _routers_lock:
        if "nim" not in _routers:
            _routers["nim"] = NimRouter()
        return _routers["nim"]


def fau_router() -> NimRouter:
    """The FAU/NHR gateway as one lane (models "fau:<id>", key
    OPENAI_API_KEY; unstreamed, endpoint-default max tokens — as in
    scripts/translate_definitions_de.py)."""
    with _routers_lock:
        if "fau" not in _routers:
            from dotenv import load_dotenv

            load_dotenv(REPO_ROOT / ".env")
            _routers["fau"] = NimRouter([_NimLane(
                "fau", os.environ["OPENAI_API_KEY"], None,
                base_url=FAU_BASE_URL, capacity=FAU_LANE_CAPACITY,
                stream=False, max_tokens=None)])
        return _routers["fau"]


def route_chat(model: str, system_prompt: str, user_prompt: str,
               temperature: float, response_model=None,
               timeout: float | None = None):
    """One call straight to the router of a prefixed model ("nim:", "exp:",
    "fau:") — no pool retries (used for bounded health probes)."""
    for prefix, router in ((NIM_PREFIX, nim_router), (EXP_PREFIX, exp_router),
                           (FAU_PREFIX, fau_router)):
        if model.startswith(prefix):
            return router().chat(model[len(prefix):], system_prompt,
                                 user_prompt, temperature, response_model,
                                 timeout=timeout)
    raise ValueError(f"route_chat needs a nim:/exp:/fau: model, got {model!r}")


def exp_router() -> NimRouter:
    """The EXPERIENTIAL_BASE_URL gateway as one lane (models "exp:<id>")."""
    with _routers_lock:
        if "exp" not in _routers:
            from dotenv import load_dotenv

            load_dotenv(REPO_ROOT / ".env")
            _routers["exp"] = NimRouter([_NimLane(
                "exp", os.environ["EXPERIENTIAL_API_KEY"], None,
                base_url=os.environ["EXPERIENTIAL_BASE_URL"],
                capacity=EXP_LANE_CAPACITY)])
        return _routers["exp"]


# --------------------------------------------------------------------------- #
# LLM worker pool (§9: 200–500 concurrent calls, retry, adaptive throttling)
# --------------------------------------------------------------------------- #
LLM_WORKERS_DEFAULT = 200
LLM_WORKERS_CAP = 500
LLM_CALL_BUDGET = 5000          # §9.3 total-call budget guard
LLM_REQUEST_TIMEOUT = 120.0     # per-request timeout (seconds)
_BACKOFF_DELAYS = (2.0, 4.0, 8.0, 16.0)  # §9.1 exponential backoff base delays
_THROTTLE_WINDOW = 50           # rolling outcome window
_THROTTLE_RATE = 0.10           # transient-error rate that triggers halving
_THROTTLE_FLOOR = 24            # concurrency floor (2026-08-31: 4 collapsed
                                # throughput far below the SUM of provider
                                # capacities — the multi-provider failover in
                                # fau-llm-api.py resolves 429s on other
                                # providers, so 429-driven "transient" rates
                                # here no longer mean the pool is unhealthy;
                                # the pool must keep using every provider's
                                # max allowed concurrency per the user
                                # directive)
_RECOVER_EVERY = 20             # clean calls per +50% recovery step (was
                                # +25% per 100 — recovery was slower than
                                # throttle-down, trapping the pool at the
                                # floor for the rest of a stage)


@dataclass
class LlmCallResult:
    """Outcome of one (transport-retried) LLM call."""

    ok: bool
    value: Any = None
    error: str = ""
    attempts: int = 0
    transient: bool = False     # final failure was transient (retries exhausted)


class LlmTaskFailure:
    """Marker result for a task callable that raised inside the pool."""

    def __init__(self, error: str):
        self.error = error

    def __repr__(self) -> str:
        return f"LlmTaskFailure({self.error!r})"


def _is_transient(exc: BaseException) -> bool:
    """Classify an exception as transient per §9.1 (HTTP 429/5xx, timeouts,
    connection errors, schema-validation failures)."""
    if isinstance(exc, (TimeoutError, ConnectionError, json.JSONDecodeError)):
        return True
    if isinstance(exc, ValueError) and "empty completion" in str(exc):
        return True
    try:
        import pydantic

        if isinstance(exc, pydantic.ValidationError):
            return True
    except ImportError:
        pass
    try:
        import openai

        if isinstance(exc, (openai.RateLimitError, openai.APITimeoutError,
                            openai.APIConnectionError)):
            return True
        if isinstance(exc, openai.APIStatusError):
            return exc.status_code == 429 or exc.status_code >= 500
    except ImportError:
        pass
    return type(exc).__name__ in {
        "PoolTimeout", "ReadTimeout", "ConnectTimeout", "RemoteProtocolError",
    }


class _ConcurrencyGate:
    """Adjustable bound on in-flight requests (the §9.1 global semaphore)."""

    def __init__(self, limit: int):
        self._cond = threading.Condition()
        self._limit = max(1, limit)
        self._in_flight = 0

    def acquire(self) -> None:
        with self._cond:
            while self._in_flight >= self._limit:
                self._cond.wait()
            self._in_flight += 1

    def release(self) -> None:
        with self._cond:
            self._in_flight -= 1
            self._cond.notify_all()

    def set_limit(self, limit: int) -> None:
        with self._cond:
            self._limit = max(1, limit)
            self._cond.notify_all()

    @property
    def limit(self) -> int:
        with self._cond:
            return self._limit

    @property
    def in_flight(self) -> int:
        with self._cond:
            return self._in_flight


class _TokenBucket:
    """Lightweight rate limiter in front of the gate; smooths burst submission.

    Capacity tracks the effective concurrency; the refill rate is auto-tuned
    proportionally (1 token per worker per second, floor 10/s) so the bucket
    only damps the cold-start burst — the gate remains the steady-state bound.
    """

    def __init__(self, capacity: int):
        self._lock = threading.Lock()
        self._capacity = float(max(1, capacity))
        self._rate = max(self._capacity, 10.0)
        self._tokens = 0.0  # start empty -> ramp up instead of a cold burst
        self._last = time.monotonic()

    def acquire(self) -> None:
        while True:
            with self._lock:
                now = time.monotonic()
                self._tokens = min(self._capacity,
                                   self._tokens + (now - self._last) * self._rate)
                self._last = now
                if self._tokens >= 1.0:
                    self._tokens -= 1.0
                    return
                wait = (1.0 - self._tokens) / self._rate
            time.sleep(min(wait, 0.25))

    def set_capacity(self, capacity: int) -> None:
        with self._lock:
            self._capacity = float(max(1, capacity))
            self._rate = max(self._capacity, 10.0)


class LlmPool:
    """Thread-pool executor + shared call wrapper implementing §9.

    - task unit = one LLM call with full retry semantics (backoff + jitter on
      transient failures, max 4 attempts; failed tasks never abort the stage);
    - adaptive throttling: rolling 50-call transient-error rate > 10% halves
      the effective concurrency (floor 4); +25% recovery per 100 clean calls;
    - result collection is order-independent (``as_completed``); stages map
      results by their own keys.
    """

    def __init__(self, workers: int):
        global _use_thread_local_api
        self._workers = max(1, min(int(workers), LLM_WORKERS_CAP))
        self._executor = ThreadPoolExecutor(max_workers=self._workers,
                                            thread_name_prefix="llm-pool")
        self._gate = _ConcurrencyGate(self._workers)
        self._bucket = _TokenBucket(self._workers)
        self._window: deque[bool] = deque(maxlen=_THROTTLE_WINDOW)
        self._clean_streak = 0
        self._state_lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self.stats = {
            "calls": 0, "failed_calls": 0, "transient_errors": 0,
            "throttle_downs": 0, "recoveries": 0,
        }
        self._jitter = np.random.default_rng(42)  # seeded: jitter is timing-only

    # -- call wrapper ------------------------------------------------------- #
    def llm_call(self, model: str, system_prompt: str, user_prompt: str,
                 temperature: float = 0.1, response_model=None,
                 timeout: float = LLM_REQUEST_TIMEOUT,
                 max_attempts: int = 4) -> LlmCallResult:
        """Blocking call with gate + token bucket + transport-level retries."""
        last_error, transient = "", False
        attempt = 0
        for attempt in range(1, max_attempts + 1):
            with self._stats_lock:
                self.stats["calls"] += 1
            self._bucket.acquire()
            self._gate.acquire()
            try:
                if model.startswith(NIM_PREFIX):
                    value = nim_router().chat(
                        model[len(NIM_PREFIX):], system_prompt, user_prompt,
                        temperature, response_model,
                    )
                elif model.startswith(EXP_PREFIX):
                    value = exp_router().chat(
                        model[len(EXP_PREFIX):], system_prompt, user_prompt,
                        temperature, response_model,
                    )
                elif model.startswith(FAU_PREFIX):
                    value = fau_router().chat(
                        model[len(FAU_PREFIX):], system_prompt, user_prompt,
                        temperature, response_model,
                    )
                else:
                    value = llm_api().chat_completions_api(
                        model=model,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        temperature=temperature,
                        response_model=response_model,
                        timeout=timeout,
                    )
                self._record_outcome(False)
                return LlmCallResult(ok=True, value=value, attempts=attempt)
            except Exception as exc:  # noqa: BLE001 — classified below
                transient = _is_transient(exc)
                last_error = f"{type(exc).__name__}: {exc}"
                self._record_outcome(transient)
                self._maybe_thread_local_fallback(exc)
                if transient:
                    with self._stats_lock:
                        self.stats["transient_errors"] += 1
                if not transient or attempt == max_attempts:
                    break
                delay = _BACKOFF_DELAYS[min(attempt - 1, len(_BACKOFF_DELAYS) - 1)]
                time.sleep(delay * float(self._jitter.uniform(0.5, 1.0)))
            finally:
                self._gate.release()
        with self._stats_lock:
            self.stats["failed_calls"] += 1
        return LlmCallResult(ok=False, error=last_error, attempts=attempt,
                             transient=transient)

    # -- adaptive throttling ------------------------------------------------ #
    def _record_outcome(self, transient: bool) -> None:
        with self._state_lock:
            self._window.append(transient)
            self._clean_streak = 0 if transient else self._clean_streak + 1
            if len(self._window) >= 20 and sum(self._window) / len(self._window) > _THROTTLE_RATE:
                new = max(_THROTTLE_FLOOR, self._gate.limit // 2)
                if new < self._gate.limit:
                    self._gate.set_limit(new)
                    self._bucket.set_capacity(new)
                    with self._stats_lock:
                        self.stats["throttle_downs"] += 1
                    logger.warning("llm pool: transient-error rate >%.0f%% — "
                                   "concurrency halved to %d",
                                   _THROTTLE_RATE * 100, new)
                self._window.clear()
                self._clean_streak = 0
            elif self._clean_streak >= _RECOVER_EVERY:
                new = min(self._workers, int(self._gate.limit * 1.5))
                if new > self._gate.limit:
                    self._gate.set_limit(new)
                    self._bucket.set_capacity(new)
                    with self._stats_lock:
                        self.stats["recoveries"] += 1
                    logger.info("llm pool: %d clean calls — concurrency "
                                "recovered to %d", _RECOVER_EVERY, new)
                self._clean_streak = 0

    def _maybe_thread_local_fallback(self, exc: BaseException) -> None:
        global _use_thread_local_api
        if _use_thread_local_api:
            return
        cur: BaseException | None = exc
        for _ in range(10):  # bounded cause-chain walk
            if cur is None:
                return
            msg = str(cur).lower()
            if (type(cur).__name__ == "PoolTimeout" or "too many connections" in msg
                    or "pool is full" in msg or "connection pool" in msg):
                _use_thread_local_api = True
                logger.warning("llm pool: connection-pool exhaustion observed — "
                               "falling back to per-thread FauLlmApi instances (§9.1)")
                return
            cur = cur.__cause__ or cur.__context__

    # -- task orchestration -------------------------------------------------- #
    def check_budget(self, planned_calls: int, budget: int = LLM_CALL_BUDGET) -> None:
        """§9.3 budget guard: abort before a stage starts if it plans too many calls."""
        if planned_calls > budget:
            sys.exit(f"ERROR: planned LLM calls ({planned_calls}) exceed the "
                     f"budget cap ({budget}); aborting before the stage starts")

    def run_tasks(self, task_fns: list, desc: str = "llm tasks") -> list:
        """Submit all task callables; collect order-independently.

        Returns results in submission order; a task that raised is returned as
        an ``LlmTaskFailure`` marker instead of aborting the stage. Progress is
        logged every 50 completions.
        """
        total = len(task_fns)
        results: list = [None] * total
        futures = {self._executor.submit(self._run_one, fn): i
                   for i, fn in enumerate(task_fns)}
        done = failed = 0
        for fut in as_completed(futures):
            i = futures[fut]
            results[i] = fut.result()
            done += 1
            if isinstance(results[i], LlmTaskFailure):
                failed += 1
            if done % 50 == 0 or done == total:
                logger.info("%s: %d/%d done (in-flight %d, error rate %.3f, "
                            "effective concurrency %d)", desc, done, total,
                            self._gate.in_flight, failed / max(done, 1),
                            self._gate.limit)
        return results

    @staticmethod
    def _run_one(fn):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 — never abort the stage
            return LlmTaskFailure(f"{type(exc).__name__}: {exc}")

    def stats_snapshot(self) -> dict:
        with self._stats_lock:
            return {**self.stats,
                    "effective_concurrency": self._gate.limit,
                    "configured_workers": self._workers,
                    "thread_local_fallback": _use_thread_local_api}


_pool_config = {"workers": LLM_WORKERS_DEFAULT}
_pool: LlmPool | None = None
_pool_lock = threading.Lock()


def configure_llm_pool(workers: int) -> None:
    """Set the worker count (§9 ``--llm-workers N``) before first pool use.

    When called again at a stage boundary with a different worker count (the
    Stage 16 orchestrator runs several LLM stages in one process), the existing
    pool is shut down and recreated — safe because no tasks are in flight
    between stages.
    """
    global _pool
    w = max(1, min(int(workers), LLM_WORKERS_CAP))
    with _pool_lock:
        if _pool is not None:
            if _pool._workers == w:
                return
            _pool._executor.shutdown(wait=True)
            _pool = None
        _pool_config["workers"] = w


def llm_pool() -> LlmPool:
    """Return the process-wide ``LlmPool`` singleton (created on first use)."""
    global _pool
    with _pool_lock:
        if _pool is None:
            _pool = LlmPool(_pool_config["workers"])
        return _pool


# --------------------------------------------------------------------------- #
# Persistent LLM response cache (user directive 2026-08-30: never re-burn a
# call — every received response is saved and reused on any repeat request)
# --------------------------------------------------------------------------- #
RESPONSE_CACHE_FILE = "llm_response_cache.json"


def _response_cache_path() -> Path:
    return OUT_DIR / RESPONSE_CACHE_FILE


def load_response_cache() -> dict:
    """Load the content-addressed response cache (missing -> empty)."""
    p = _response_cache_path()
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


_resp_cache_lock = threading.Lock()


def _cache_key(model: str, system_prompt: str, user_prompt: str,
               temperature: float, response_model, salt: str) -> str:
    schema = ""
    if response_model is not None:
        schema = json.dumps(response_model.model_json_schema(), sort_keys=True)
    return hashlib.sha256(
        "\x1f".join([model, system_prompt, user_prompt,
                     repr(float(temperature)), schema, salt])
        .encode("utf-8")).hexdigest()


def persist_response(model: str, system_prompt: str, user_prompt: str,
                     temperature: float, response_model, salt: str,
                     value: Any) -> None:
    """Persist one received response under its content-addressed key.

    Split out of ``cached_llm_call`` so wrapper call paths (e.g. the §9
    pool fallback in refine_children) can save responses too — the user
    directive is that EVERY received response is saved.
    """
    key = _cache_key(model, system_prompt, user_prompt, temperature,
                     response_model, salt)
    with _resp_cache_lock:
        cache = load_response_cache()
        cache[key] = {
            "value": (value.model_dump() if response_model is not None
                      else value),
            "model": model, "salt": salt,
            "saved_at": datetime.now(timezone.utc).isoformat(
                timespec="seconds"),
        }
        tmp = _response_cache_path().with_suffix(".tmp")
        tmp.write_text(json.dumps(cache, ensure_ascii=False),
                       encoding="utf-8")
        tmp.replace(_response_cache_path())


def cached_llm_call(model: str, system_prompt: str, user_prompt: str,
                    temperature: float, response_model=None,
                    salt: str = "", timeout: float = LLM_REQUEST_TIMEOUT,
                    max_attempts: int = 4, persist: bool = True) -> Any:
    """Content-addressed LLM call: identical request -> cached response.

    A response received once is NEVER requested again for the same input
    (user directive 2026-08-30: repeated identical calls are time-expensive
    and must be served from disk). Cache key = sha256(model, system, user,
    temperature, response-schema, salt). The salt lets a stage namespace its
    calls (e.g. "C2-child-label") without colliding with same-prompt calls
    from other stages.

    Only successful, parsed results are cached; failures/exceptions go
    through the live path on the next attempt.
    """
    key = _cache_key(model, system_prompt, user_prompt, temperature,
                     response_model, salt)
    cache = load_response_cache() if persist else {}
    if persist and key in cache:
        entry = cache[key]
        if response_model is not None:
            return response_model.model_validate(entry["value"])
        return entry["value"]
    value = llm_api().chat_completions_api(
        model=model, system_prompt=system_prompt, user_prompt=user_prompt,
        temperature=temperature, response_model=response_model,
        timeout=timeout,
    )
    if persist:
        persist_response(model, system_prompt, user_prompt, temperature,
                         response_model, salt, value)
    return value


def response_cache_stats() -> dict:
    cache = load_response_cache()
    return {"entries": len(cache),
            "salts": dict(Counter(v.get("salt", "")
                                  for v in cache.values()))}


# --------------------------------------------------------------------------- #
# Neo4j config
# --------------------------------------------------------------------------- #
@dataclass
class Neo4jConfig:
    uri: str
    user: str
    password: str
    database: str


NEO4J_TARGETS = ("v3", "v4")


def load_neo4j_config(target: str = "v3") -> Neo4jConfig:
    """Read Neo4j AuraDB connection details from the project ``.env``.

    Accepts either ``NEO4J_USER`` or ``NEO4J_USERNAME``. If ``NEO4J_DATABASE`` is
    unset, defaults to the instance id parsed from the ``neo4j+s://<id>...`` host
    (Aura names the database after the instance id, not ``neo4j``).

    ``target="v4"`` (Ontology_v4.md §10, user decision 2026-10-18) reads the
    separate Aura instance "Ontology_v4" from ``NEO4J_URI2`` /
    ``NEO4J_USER2`` / ``NEO4J_PASSWORD2`` (database ``NEO4J_DATABASE2`` or the
    instance id of URI2 — never ``NEO4J_DATABASE``, which names the
    "DTA-Corpus" database) and refuses to resolve when URI2 is empty or
    equals ``NEO4J_URI``: v4 must never write to DTA-Corpus.
    """
    from dotenv import load_dotenv

    if target not in NEO4J_TARGETS:
        sys.exit(f"ERROR: unknown Neo4j target {target!r} (use {NEO4J_TARGETS})")
    load_dotenv(REPO_ROOT / ".env")
    suffix = "2" if target == "v4" else ""

    def env(name: str) -> str:
        return (os.getenv(name) or "").strip().strip('"')

    uri = env(f"NEO4J_URI{suffix}")
    user = env(f"NEO4J_USER{suffix}") or env(f"NEO4J_USERNAME{suffix}")
    password = env(f"NEO4J_PASSWORD{suffix}")
    database = env(f"NEO4J_DATABASE{suffix}")
    if target == "v4" and (not uri or uri == env("NEO4J_URI")):
        sys.exit("ERROR: the v4 target needs NEO4J_URI2 set to the Ontology_v4 "
                 "instance, distinct from NEO4J_URI (DTA-Corpus is never "
                 "written by v4)")
    if not database and "://" in uri:
        host = uri.split("://", 1)[1]
        database = host.split(".", 1)[0]
    if not (uri and user and password):
        sys.exit(f"ERROR: NEO4J_URI{suffix} / NEO4J_USER{suffix} / "
                 f"NEO4J_PASSWORD{suffix} missing from .env")
    return Neo4jConfig(uri=uri, user=user, password=password, database=database or "neo4j")


# --------------------------------------------------------------------------- #
# JSON IO
# --------------------------------------------------------------------------- #
def write_json(name: str, payload: Any) -> Path:
    path = OUT_DIR / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def read_json(name: str) -> Any:
    path = OUT_DIR / name
    if not path.exists():
        sys.exit(f"ERROR: expected pipeline artifact not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))

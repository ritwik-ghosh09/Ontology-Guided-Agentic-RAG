from __future__ import annotations

import json
import logging
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Type, TypeVar, Union

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel

# Load environment variables from the project .env file
load_dotenv(dotenv_path=Path(__file__).parent / ".env")

logger = logging.getLogger("fau_llm_api")

# Generic TypeVar so chat_completions_api can return a typed Pydantic instance
T = TypeVar("T", bound=BaseModel)


class StructuredResponse(BaseModel):
    """Base Pydantic model for structured LLM responses.

    Subclass this and define your fields to extract typed data from the API.
    Example::

        class MyResult(StructuredResponse):
            name: str
            score: float
            tags: list[str]

        result = api.chat_completions_api(..., response_model=MyResult)
    """


# --------------------------------------------------------------------------- #
# Multi-provider fallback layer (2026-08-28)
# --------------------------------------------------------------------------- #
# The FAU gateway sustains ~32 concurrent calls and intermittently enters
# `Retry-After: 60` 429 regimes (Enhanced-Ontology.md §9, Stage 6/8 findings).
# When the 32 in-flight calls of the §9 pool error at FAU, the load is
# dissipated across every other provider with (free) endpoint access:
# OpenRouter, Zenmux, TokenRouter, NVIDIA NIM, Cerebras.
#
# Dispatch: least-utilization-first across healthy providers (load spreading),
# with immediate failover to the next provider on error. Per-provider circuit
# breakers classify failures (user directive 2026-09-05):
#   * 429 "per-day"/"daily" quota  -> cooldown until next 00:00 UTC
#   * 429 Retry-After <= 2 min     -> honor the wait: cooldown for Retry-After
#   * 429 Retry-After > 2 min      -> cooldown for the FULL Retry-After; the
#     call switches to the next provider automatically
#   * 429 without Retry-After     -> NO re-attempt: provider quarantined
#     until 00:00 UTC; the call switches to the next provider
#   * 401/403 credit/permission    -> provider disabled for hours (no credits)
#   * 404 unknown model            -> that model disabled on that provider
#   * 500                          -> server-side outage: provider PERMANENTLY
#     disabled, never re-attempted
#   * other 5xx/timeout/connection/empty -> transient; streak cooldowns
#
# Cerebras-first models (user directive 2026-09-13): while the $5 free
# credit on CEREBRAS_API_KEY lasts, ``gpt-oss-120b`` and ``qwen-3.8-27b``
# are served by Cerebras FIRST (see _CEREBRAS_FIRST_MODELS / _pick_order)
# — the free credit is burned before any other provider is touched. The
# per-model RPM gates are NON-BLOCKING (try_acquire): a call that cannot
# get a gate slot fails over IMMEDIATELY with no health penalty (bursts
# spill to the next provider instead of queueing at the 4 req/min wall),
# so Cerebras always runs at its maximum allowed rate. When the credit
# runs out (401/402/403), the breaker disables cerebras for 6 h and the
# chain falls back to FAU -> NIM -> ... automatically.
#
# FAU-first models (user directive 2026-09-09):
# ``deepseek-ai/DeepSeek-V4-Flash-0731`` always tries the FAU gateway
# first (see _FAU_FIRST_MODELS / _pick_order). When FAU returns 500 or
# any other server-side outage, the breaker disables it and each call
# falls over to the remaining providers ASSOCIATED with the
# model in the rosters below — association-based fallback; a provider not
# associated with the called model is never tried or probed.
#
# A call surfaces to the caller's retry logic only when *every* candidate
# provider failed, so common.LlmPool backoff fires on true outages only.
#
# NVIDIA NIM specifics (2026-08-29):
#   * Contractual 40 requests/minute enforced client-side by a hard-coded
#     sliding-window gate (NVIDIA_RPM_LIMIT): no more than 40 sends in any
#     rolling 60 s; the next batch of up to 40 fires automatically once the
#     oldest send ages out — no more than 40 concurrent requests per minute.
#   * deepseek-ai/deepseek-v4-flash-0731 responds ONLY to SSE streaming
#     requests (non-stream buffers indefinitely: the §13.4 "unresponsive"
#     root cause); it is served with stream=True.
#
# Toggles (.env or environment):
#   LLM_PROVIDERS=fau,nvidia,openrouter,tokenrouter,zenmux,cerebras
#                                              (default: all keyed)
#   LLM_FAILOVER=0   -> FAU gateway only (debug; disables dissipation)

_RETRY_AFTER_PROVIDER_SWITCH = 120.0  # Retry-After > 2 min: full-window
                                       # cooldown; switch to next provider
_COOLDOWN_429_CAP = 480.0              # fallback quarantine when the midnight
                                       # flag is off (see
                                       # _429_no_retry_after_seconds)
_COOLDOWN_STREAK = 60.0               # cooldown after consecutive 5xx/timeouts
_STREAK_THRESHOLD = 6
_DISABLE_HOURS = 6.0                  # 401/403 credit/permission blocks
_CLIENT_TIMEOUT = 300.0               # client-level safety net (per-call wins)
_NVIDIA_DEFAULT_MAX_TOKENS = 3000     # NIM endpoints hang without max_tokens
_MAX_FAILOVER_WAIT = 150.0            # in-call budget for cooldown waits (s);
                                        # covers two FAU Retry-After-60 cycles,
                                        # then the §9 pool backoff takes over

# FAU-first dispatch (user directive 2026-09-09): these logical models always
# try the FAU gateway before any other provider — the spread rotation in
# _pick_order is skipped for them. ("openai/gpt-oss-120b" is the NIM alias
# of the FAU id "gpt-oss-120b" — both kept for safety.) NOTE: the plain
# "gpt-oss-120b" id is NOT here — it is cerebras-first (see above; user
# directive 2026-09-13: burn the $5 Cerebras free credit first).
_FAU_FIRST_MODELS = {
    "openai/gpt-oss-120b",
    "deepseek-ai/DeepSeek-V4-Flash-0731",
}

# Cerebras-first dispatch (user directive 2026-09-13): these logical models
# always try Cerebras before any other provider while the $5 free credit
# lasts — the _pick_order spread rotation is skipped for them. On credit
# exhaustion (401/402/403 -> 6 h breaker disable) the chain automatically
# degrades to the remaining associated providers.
_CEREBRAS_FIRST_MODELS = {
    "gpt-oss-120b",
    "qwen-3.8-27b",
}

# Strict second tier after cerebras (user directive 2026-09-13): the qwen
# lane falls to unorouter's qwen3.8-27b:free (1 req/min per account) before
# any other provider — openrouter's paid qwen/qwen3.8-27b stays LAST resort
# (credit-capped at 1500 max_tokens, live-measured 2026-09-13).
_STRICT_ORDER_AFTER_CEREBRAS: dict[str, list[str]] = {
    "qwen-3.8-27b": ["unorouter"],
}

# 429 without Retry-After: never re-attempt that provider (user directive
# 2026-09-05). Quarantine until the next UTC midnight (evaluated lazily in
# record_failure — see _429_no_retry_after_seconds); long enough that no
# in-call failover loop or caller retry ever hits it again this run; the call
# itself fails over to the next provider immediately.
_429_NO_RETRY_AFTER_QUARANTINE_UNTIL_MIDNIGHT = True

# NVIDIA NIM hard rate limit: 40 requests per minute. Enforced client-side
# with a sliding 60 s window so no more than 40 requests hit NVIDIA in any
# 1-minute period; the 41st caller blocks until the oldest send in the
# window ages out (~60 s after the burst), then the next batch of up to 40
# fires automatically. No env override — the limit is contractual.
NVIDIA_RPM_LIMIT = 40
NVIDIA_RATE_WINDOW = 60.0             # seconds
_RATE_WINDOW_EPSILON = 0.05           # over-hold so the bound holds under any
                                        # 60 s boundary convention (open/closed
                                        # window) and float-clock jitter

# Cerebras free-tier rate limits (live-verified 2026-09-12, smoke test
# against https://api.cerebras.ai/v1 with x-ratelimit headers + wall trips):
#   gpt-oss-120b : 5 RPM / 30K TPM (uncached; prompt caching ON — repeat
#                  prompts charge ~0.5%) / 150 RPH / 2,400 RPD / 1M TPH+TPD;
#                  429 carries Retry-After: 59 (rolling window, observed
#                  recovery ~10 s).
#   qwen-3.8-27b : 450 RPM / 150K TPM / 27K RPH / 648K RPD / 9M TPH
#                  (90x the gpt-oss lane — the free-trial table does NOT
#                  apply to it); same Retry-After: 59 on 429.
# The two models share ONE key but have DIFFERENT RPM walls, so the gates
# are PER-MODEL (model_gates), not provider-wide. Both are kept below the
# contractual walls so no request is ever wasted on a 429.
CEREBRAS_RATE_GATES = {               # model id -> (limit, window_s)
    "gpt-oss-120b": (4, 60.0),        # wall 5 RPM — stay under by one
    "qwen-3.8-27b": (300, 60.0),      # wall 450 RPM — headroom for fan-out
}
# Cerebras 429s Retry-After 59 s: the standard breaker cooldown path
# (Retry-After <= 2 min honored) already covers them — no special-casing.


class _GateBusy(Exception):
    """Per-model rate gate full and non-blocking mode requested.

    Raised by _Provider.rate_gate_acquire(non_blocking=True) when the
    model's RPM window is spent. NOT a provider-health signal: the caller
    fails over to the next provider instantly (record_gate_skip keeps the
    stats clean — no streak, no cooldown, no breaker state touched).
    """


class _SlidingWindowRateGate:
    """Thread-safe sliding-window limiter (max `limit` sends per `window` s).

    `acquire()` blocks until a send slot is free: when the window is full,
    it sleeps until the oldest recorded send has aged out (window + a small
    epsilon, so no 60 s interval — however its boundaries are defined — can
    ever contain more than `limit` sends), then the next batch releases
    automatically right after the period cools down.
    """

    def __init__(self, limit: int, window: float):
        self.limit = max(1, limit)
        self.window = window
        self.horizon = window + _RATE_WINDOW_EPSILON
        self._send_times: list[float] = []   # monotonic timestamps
        self._lock = threading.Lock()
        self._wake = threading.Condition(self._lock)

    def acquire(self) -> None:
        """Block until a request may be sent; records the send time."""
        with self._wake:
            while True:
                now = time.monotonic()
                # purge sends that have aged out of the window
                while self._send_times and now - self._send_times[0] >= self.horizon:
                    self._send_times.pop(0)
                if len(self._send_times) < self.limit:
                    self._send_times.append(now)
                    return
                # window full: sleep until the oldest send ages out
                wait = self._send_times[0] + self.horizon - now
                self._wake.wait(max(wait, 0.01))

    def try_acquire(self) -> bool:
        """Non-blocking acquire: takes a slot if one is free, else False.

        Cerebras-first lane (user directive 2026-09-13): with cerebras
        strictly first, a BLOCKING gate would queue every excess call for
        up to 60 s at the 4 req/min gpt-oss wall — the lane must fail over
        to the next provider instantly instead, so cerebras runs at its
        max allowed rate and bursts spill.
        """
        with self._wake:
            now = time.monotonic()
            while self._send_times and now - self._send_times[0] >= self.horizon:
                self._send_times.pop(0)
            if len(self._send_times) < self.limit:
                self._send_times.append(now)
                self._wake.notify_all()
                return True
            return False

    def snapshot(self) -> dict:
        with self._lock:
            now = time.monotonic()
            live = [t for t in self._send_times if now - t < self.horizon]
            return {"limit_per_window": self.limit, "window_s": self.window,
                    "sends_in_window": len(live)}


def _seconds_until_utc_midnight() -> float:
    now = datetime.now(timezone.utc)
    tomorrow = now.replace(hour=0, minute=0, second=0, microsecond=0)
    tomorrow = tomorrow.replace(day=now.day) + _one_day()
    return max((tomorrow - now).total_seconds(), 60.0)


def _one_day():
    from datetime import timedelta

    return timedelta(days=1)


class CallAborted(BaseException):
    """The caller cancelled this call (UI Stop) — no further request is
    sent. A BaseException so no broad ``except Exception`` failover or
    agent fallback swallows it."""


# per-thread abort predicate, set by the caller (LlmClient) around one call
_ABORT = threading.local()


def _check_abort() -> None:
    chk = getattr(_ABORT, "check", None)
    if chk is not None and chk():
        raise CallAborted("cancelled by user")


class _Provider:
    """One OpenAI-compatible endpoint with capacity + circuit-breaker state."""

    def __init__(self, name: str, base_url: str, api_key: str, priority: int,
                 max_concurrent: int, models: dict[str, list[str]],
                 extra_headers: Optional[dict] = None,
                 force_max_tokens: bool = False,
                 rate_limit: Optional[tuple[int, float]] = None,
                 stream_models: Optional[set[str]] = None,
                 model_rate_gates: Optional[dict[str, tuple[int, float]]] = None,
                 model_max_tokens: Optional[dict[str, int]] = None):
        self.name = name
        self.base_url = base_url
        self.api_key = api_key
        self.priority = priority
        self.max_concurrent = max(1, max_concurrent)
        # logical model (FAU gateway id) -> candidate provider model ids,
        # in preference order (free variants first where available).
        self.models = models
        self.extra_headers = extra_headers or {}
        self.force_max_tokens = force_max_tokens
        # Optional client-side rate cap (NVIDIA: 40 requests / 60 s). When
        # set, every send first passes through the sliding-window gate, so
        # no more than `limit` requests hit the endpoint in any 1-minute
        # period; excess callers block until the window cools down.
        self.rate_gate = (_SlidingWindowRateGate(*rate_limit)
                          if rate_limit else None)
        # Model ids that only respond over SSE streaming (NIM
        # deepseek-v4-flash-0731 buffers indefinitely without stream=True).
        self.stream_models = stream_models or set()
        # Per-model RPM gates (Cerebras: one key, two models, 5 vs 450 RPM
        # walls — a provider-wide gate would throttle qwen to gpt-oss's
        # budget). Keyed by provider model id; acquire() blocks until that
        # model's own window has a slot.
        self.model_rate_gates = {
            m: _SlidingWindowRateGate(*lim)
            for m, lim in (model_rate_gates or {}).items()
        }
        # Per-model max_tokens cap (provider model id -> cap). OpenRouter
        # PRE-AUTHORIZES the requested max_tokens against remaining credit
        # (402 when the cap exceeds the balance: live-measured 2026-09-13 —
        # cap 2000 rejected, 1500 passed on a ~$0.18-spent account); the
        # default _NVIDIA_DEFAULT_MAX_TOKENS (3000) does not always fit.
        # When set, it overrides the provider-wide force_max_tokens value.
        self.model_max_tokens = dict(model_max_tokens or {})

        self._client: Optional[OpenAI] = None
        self._client_lock = threading.Lock()
        self._sem = threading.Semaphore(self.max_concurrent)
        self._lock = threading.Lock()
        self.in_flight = 0
        self.cooldown_until = 0.0          # monotonic
        self.cooldown_reason = ""
        self.consecutive_failures = 0
        # Permanent disable (HTTP 500 server-side outage: never re-attempted).
        self.disabled = False
        self.disabled_models: set[str] = set()        # permanent (404)
        self.model_cooldown: dict[str, float] = {}    # model -> monotonic expiry
        self.stats = {"calls": 0, "ok": 0, "transient": 0, "hard": 0,
                      "cooldowns": 0, "skipped_cooldown": 0}

    # -- client ------------------------------------------------------------- #
    def client(self) -> OpenAI:
        with self._client_lock:
            if self._client is None:
                self._client = OpenAI(
                    api_key=self.api_key,
                    base_url=self.base_url,
                    timeout=_CLIENT_TIMEOUT,
                    max_retries=0,  # 429 Retry-After 60s SDK sleeps hold the
                                   # provider semaphore slot hostage while
                                   # healthy fallback providers (NIM) starve;
                                   # failover owns retries (breakers + §9 pool)
                    default_headers=self.extra_headers or None,
                )
            return self._client

    # -- capacity ----------------------------------------------------------- #
    def utilization(self) -> float:
        with self._lock:
            return self.in_flight / self.max_concurrent

    def try_enter(self) -> bool:
        """Non-blocking slot acquisition; False when the provider is full."""
        if self._sem.acquire(blocking=False):
            with self._lock:
                self.in_flight += 1
            return True
        return False

    def enter(self) -> None:
        """Blocking slot acquisition (last resort when all providers are full)."""
        self._sem.acquire()
        with self._lock:
            self.in_flight += 1

    def rate_gate_acquire(self, model: Optional[str] = None,
                          non_blocking: bool = False) -> None:
        """Pass the rate gates before a send (no-op when none apply).

        Provider-wide gate first (NVIDIA 40/60s — always BLOCKING: the NIM
        contract is hard, queueing is the intended backpressure), then the
        per-model gate (Cerebras: gpt-oss-120b 4/60s vs qwen-3.8-27b
        300/60s — one key, two different contractual walls). Per-model
        gates honor ``non_blocking``: with cerebras strictly first
        (user directive 2026-09-13) a full window must not queue the call
        for 60 s — it raises _GateBusy and the caller fails over instantly
        so bursts spill while cerebras serves at its max allowed rate.

        Raises:
            _GateBusy: window full and non_blocking=True.
        """
        if self.rate_gate is not None:
            self.rate_gate.acquire()
        if model is not None:
            gate = self.model_rate_gates.get(model)
            if gate is not None:
                if non_blocking:
                    if not gate.try_acquire():
                        raise _GateBusy(
                            f"model {model} rate window full on {self.name}"
                        )
                else:
                    gate.acquire()

    def record_gate_skip(self, model: str) -> None:
        """Stats-only record of a _GateBusy skip (no breaker penalty)."""
        with self._lock:
            self.stats["gate_skips"] = self.stats.get("gate_skips", 0) + 1

    def exit(self) -> None:
        with self._lock:
            self.in_flight = max(0, self.in_flight - 1)
        self._sem.release()

    # -- circuit breaker ------------------------------------------------------ #
    def cooldown_remaining(self) -> float:
        with self._lock:
            if self.disabled:
                return float("inf")   # HTTP 500 outage: never re-attempt
            if self.cooldown_until:
                rem = self.cooldown_until - time.monotonic()
                if rem > 0:
                    return rem
                self.cooldown_until = 0.0
                self.cooldown_reason = ""
            return 0.0

    def in_cooldown(self) -> bool:
        return self.cooldown_remaining() > 0.0

    def cooldown(self, seconds: float, reason: str) -> None:
        with self._lock:
            until = time.monotonic() + seconds
            if until > self.cooldown_until:
                self.cooldown_until = until
                self.cooldown_reason = reason
            self.stats["cooldowns"] += 1
        logger.warning("provider %s: cooldown %.0fs (%s)", self.name, seconds, reason)

    def record_success(self) -> None:
        with self._lock:
            self.consecutive_failures = 0
            self.stats["calls"] += 1
            self.stats["ok"] += 1

    def record_failure(self, exc: BaseException, model: str) -> None:
        """Classify the failure and apply the breaker policy.

        Returns nothing; the caller fails over regardless. Classification:
        quota-daily (free models only) / retry-after (<=2 min honored, >2 min
        full-window + provider switch) / 429-no-retry-after (quarantined
        until 00:00 UTC, never re-attempted) / credit-disabled /
        auth-disabled / model-disabled / 500-outage (provider permanently
        disabled, never re-attempted) / transient-streak.
        """
        import openai

        with self._lock:
            self.stats["calls"] += 1
        msg = str(exc).lower()
        status = getattr(exc, "status_code", None)

        # Schema-validation garbage (model echoed the schema instead of
        # answering): fail over, but this is not a provider-health signal —
        # no streak, no cooldown.
        try:
            import pydantic

            if isinstance(exc, pydantic.ValidationError):
                with self._lock:
                    self.stats["transient"] += 1
                return
        except ImportError:
            pass

        if isinstance(exc, openai.RateLimitError) or status == 429:
            with self._lock:
                self.consecutive_failures += 1
                self.stats["transient"] += 1
            if "per-day" in msg or "per day" in msg or "daily" in msg:
                # Shared free-tier daily quota: only the free variants are
                # blocked until the next UTC midnight reset; paid models on
                # this provider remain available.
                until = time.monotonic() + _seconds_until_utc_midnight()
                free_models = {m for ms in self.models.values() for m in ms
                               if ":free" in m or m.endswith("-free")}
                if model not in free_models:
                    free_models = {model}
                with self._lock:
                    for m in free_models:
                        self.model_cooldown[m] = until
                    self.stats["cooldowns"] += 1
                logger.warning("provider %s: free-tier daily quota exhausted — "
                               "%s cooled until 00:00 UTC", self.name,
                               sorted(free_models))
            else:
                retry_after = _retry_after_seconds(exc)
                if retry_after is not None:
                    if retry_after <= _RETRY_AFTER_PROVIDER_SWITCH:
                        # Retry-After within 2 min: honor the wait
                        self.cooldown(retry_after,
                                      f"429 Retry-After={retry_after}")
                    else:
                        # Retry-After beyond 2 min (user directive 2026-09-05):
                        # cool down for the FULL server-requested window and
                        # switch this call (and every concurrent/queued one)
                        # to the next provider automatically.
                        self.cooldown(retry_after,
                                      f"429 Retry-After={retry_after} > "
                                      f"{_RETRY_AFTER_PROVIDER_SWITCH:.0f}s — "
                                      "full-window cooldown, next provider")
                else:
                    # 429 WITHOUT Retry-After (user directive 2026-09-05):
                    # never re-attempt this provider — quarantine until the
                    # next UTC midnight; the call fails over immediately.
                    self.cooldown(
                        _429_no_retry_after_seconds(),
                        "429 without Retry-After — provider quarantined "
                        "until 00:00 UTC (no re-attempt)",
                    )
            return

        if status == 402:
            if "in_flight" in msg or "in-flight" in msg:
                # OpenRouter in-flight budget: settles within seconds — a short
                # cooldown, not a credit block.
                self.cooldown(45.0, "402 in-flight budget exhausted (settling)")
                with self._lock:
                    self.stats["transient"] += 1
            else:
                self.cooldown(_DISABLE_HOURS * 3600.0,
                              "402 credits exhausted (provider unusable)")
                with self._lock:
                    self.stats["hard"] += 1
            return

        if (isinstance(exc, (openai.AuthenticationError,
                             openai.PermissionDeniedError))
                or status in (401, 403)):
            # Unorouter "model busy" 403s (free providers hit their rate
            # limit) are saturation, NOT permission denials — short
            # cooldown so the failover chain revisits it (user directive
            # 2026-09-09: deepseek lane falls back to unorouter).
            if status == 403 and ("busy" in msg or "rate limit" in msg):
                self.cooldown(60.0, "403 model busy (provider saturated)")
                with self._lock:
                    self.stats["transient"] += 1
                return
            self.cooldown(_DISABLE_HOURS * 3600.0,
                          "auth/credit/permission denied (provider unusable)")
            with self._lock:
                self.stats["hard"] += 1
            return

        # 404 unknown model, 410 model retired (e.g. NVIDIA NIM's
        # deepseek-v4-flash-0731 since 2026-09-21): permanent for this
        # provider, so the model is disabled there instead of re-tried after
        # streak cooldowns
        if isinstance(exc, openai.NotFoundError) or status in (404, 410):
            self.disabled_models.add(model)
            logger.warning("provider %s: model %s not found or retired (%s) — "
                           "disabled there", self.name, model, status or 404)
            with self._lock:
                self.stats["hard"] += 1
            return

        # 5xx / timeouts / connection errors / empty choices -> transient,
        # BUT a 500 is a server-side outage (user directive 2026-09-05):
        # the provider is PERMANENTLY disabled and never re-attempted —
        # the call switches to the next provider. The empty-stream/empty-
        # choices pseudo-errors this module raises itself (APIConnectionError
        # with request=None) are NOT outages — stream-only NIM models
        # occasionally yield empty completions under load — and TIMEOUTS are
        # slow-load, not dead endpoints; both stay on the streak path.
        own_empty_signal = (
            "empty stream" in msg or "empty choices" in msg
            or "empty content" in msg
            or (isinstance(exc, openai.APIConnectionError)
                and getattr(exc, "request", None) is None)
        )
        if status == 500 and not own_empty_signal:
            # Server-side outage: permanent disable, never re-attempt.
            with self._lock:
                self.disabled = True
                self.stats["hard"] += 1
            self.cooldown(365.0 * 24.0 * 3600.0,
                          "HTTP 500 — server-side outage: provider "
                          "permanently disabled (never re-attempted)")
            return
        with self._lock:
            self.consecutive_failures += 1
            streak = self.consecutive_failures
            self.stats["transient"] += 1
        if streak >= _STREAK_THRESHOLD:
            self.cooldown(_COOLDOWN_STREAK, f"error streak {streak}")

    # -- model resolution ----------------------------------------------------- #
    def resolve(self, logical_model: str) -> Optional[str]:
        """Provider model id for a logical (FAU) model, or None if not served."""
        with self._lock:
            if self.disabled:
                return None   # 500 outage: provider never re-attempted
        candidates = self.models.get(logical_model)
        if not candidates:
            return None
        now = time.monotonic()
        for cand in candidates:
            if cand in self.disabled_models:
                continue
            expiry = self.model_cooldown.get(cand)
            if expiry is not None:
                if now < expiry:
                    continue
                with self._lock:
                    self.model_cooldown.pop(cand, None)
            return cand
        return None

    def serves(self, logical_model: str) -> bool:
        return self.resolve(logical_model) is not None

    def snapshot(self) -> dict:
        with self._lock:
            cooling = bool(self.cooldown_until and time.monotonic() < self.cooldown_until)
            now = time.monotonic()
            cooled_models = sorted(m for m, exp in self.model_cooldown.items()
                                   if exp > now)
            return {
                "name": self.name,
                "base_url": self.base_url,
                "max_concurrent": self.max_concurrent,
                "in_flight": self.in_flight,
                "rate_gate": (self.rate_gate.snapshot()
                              if self.rate_gate else None),
                "model_rate_gates": {m: g.snapshot()
                                     for m, g in self.model_rate_gates.items()},
                "cooldown": cooling,
                "cooldown_reason": self.cooldown_reason if cooling else "",
                "disabled": self.disabled,
                "cooled_models": cooled_models,
                "consecutive_failures": self.consecutive_failures,
                "disabled_models": sorted(self.disabled_models),
                **{k: v for k, v in self.stats.items()},
            }


def _retry_after_seconds(exc: BaseException) -> Optional[float]:
    resp = getattr(exc, "response", None)
    headers = getattr(resp, "headers", None) or {}
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if raw is not None:
        try:
            return max(float(str(raw).strip()), 1.0)
        except ValueError:
            pass
    # UNOROUTER free-tier 429s carry NO Retry-After header — the wait is
    # only in the BODY ("...retry in 60s." — qwen3.8-27b:free 1 req/min,
    # live-verified 2026-09-13). Without this parse the breaker would hit
    # the 429-without-Retry-After rule and quarantine ALL of unorouter
    # (incl. the glm lanes) until midnight; with it the cooldown is the
    # stated 60 s and the provider stays healthy.
    msg = str(exc)
    import re as _re

    m = _re.search(r"retry in (\d+)\s*s", msg, _re.I)
    if m:
        return max(float(m.group(1)), 1.0)
    return None


def _429_no_retry_after_seconds() -> float:
    """Quarantine window for a 429 without Retry-After (until 00:00 UTC)."""
    if _429_NO_RETRY_AFTER_QUARANTINE_UNTIL_MIDNIGHT:
        return _seconds_until_utc_midnight()
    return _COOLDOWN_429_CAP


def _default_providers() -> list[_Provider]:
    """Registry of every provider with a configured key, FAU first.

    Model maps are keyed by the FAU gateway model id (the logical model the
    pipeline passes). Candidate order prefers free endpoint access, then the
    closest equivalent model family (verified against live catalogs
    2026-08-28).
    """
    providers: list[_Provider] = []
    enabled = os.getenv("LLM_PROVIDERS", "").strip().lower()
    failover = os.getenv("LLM_FAILOVER", "1").strip().lower() not in ("0", "false", "no")

    def want(name: str) -> bool:
        if enabled:
            return name in [p.strip() for p in enabled.split(",") if p.strip()]
        return True

    fau_key = os.getenv("OPENAI_API_KEY", "")
    if fau_key and want("fau"):
        # FAU gateway: every FAU model id serves itself (primary endpoint).
        fau_models = {
            "RedHatAI/gemma-4-31B-it-FP8-block": ["RedHatAI/gemma-4-31B-it-FP8-block"],
            "mistralai/Mistral-Medium-3.5-128B": ["mistralai/Mistral-Medium-3.5-128B"],
            "MiniMaxAI/MiniMax-M3-MXFP8": ["MiniMaxAI/MiniMax-M3-MXFP8"],
            "gpt-oss-120b": ["gpt-oss-120b"],
            # renamed 2026-09-09 (user directive): FAU gateway id is now the
            # -0731 revision; the old id is no longer served
            "deepseek-ai/DeepSeek-V4-Flash-0731": [
                "deepseek-ai/DeepSeek-V4-Flash-0731",
            ],
            # fast lane (2026-09-01 live benchmark: 2 s vs 120 s+ under load)
            "RedHatAI/Mistral-Small-3.2-24B-Instruct-2506-FP8": [
                "RedHatAI/Mistral-Small-3.2-24B-Instruct-2506-FP8",
            ],
        }
        providers.append(_Provider(
            name="fau", base_url="https://hub.nhr.fau.de/api/llmgw/v1",
            api_key=fau_key, priority=0, max_concurrent=32, models=fau_models,
        ))

    if not failover:
        return providers

    nvidia_key = os.getenv("NVIDIA_API_KEY", "")
    if nvidia_key and want("nvidia"):
        providers.append(_Provider(
            name="nvidia", base_url="https://integrate.api.nvidia.com/v1",
            api_key=nvidia_key, priority=1,
            # NIM contract: 40 requests/minute. The sliding-window gate
            # (hard-coded NVIDIA_RPM_LIMIT) is the primary cap — it admits
            # at most 40 sends per rolling 60 s and automatically releases
            # the next batch once the window cools down (~60 s after the
            # burst). The 20-slot semaphore is the second layer: measured
            # 2026-08-29 (burst ladder), the server additionally rejects
            # ~30+ concurrent in-flight streams per key with bare 429s —
            # 20-wide bursts ran clean twice, 30-40-wide were borderline.
            # Together: never more than 40 requests in any 1-minute period
            # (the contract), never more than 20 in flight (the server's
            # real burst tolerance) — the Stage 6 "never burst NIM" lesson
            # enforced structurally.
            max_concurrent=20,
            models={
                "deepseek-ai/DeepSeek-V4-Flash-0731": [
                    # Target model for this integration. Serves ONLY via SSE
                    # streaming — non-stream requests buffer indefinitely
                    # (§13.4 "unresponsive" finding, root-caused 2026-08-29).
                    "deepseek-ai/deepseek-v4-flash-0731",
                    # Verified fallback if flash-0731 is pulled from catalog.
                    "deepseek-ai/deepseek-v4-pro-0813",
                ],
                # NIM gpt-oss-120b requires temperature=1.0 + max_tokens (§13.4);
                # the NIM-only temperature override lives in _provider_kwargs.
                "gpt-oss-120b": ["openai/gpt-oss-120b"],
                "MiniMaxAI/MiniMax-M3-MXFP8": ["minimaxai/minimax-m3"],
                # fast lane: NIM fallback = gpt-oss-120b (7 s live
                # benchmark 2026-09-01; nemotron/llama NIM ids hang)
                "RedHatAI/Mistral-Small-3.2-24B-Instruct-2506-FP8": [
                    "openai/gpt-oss-120b",
                ],
            },
            force_max_tokens=True,
            rate_limit=(NVIDIA_RPM_LIMIT, NVIDIA_RATE_WINDOW),
            stream_models={"deepseek-ai/deepseek-v4-flash-0731"},
        ))

    or_key = os.getenv("OPENROUTER_API_KEY", "")
    if or_key and want("openrouter"):
        providers.append(_Provider(
            name="openrouter", base_url="https://openrouter.ai/api/v1",
            api_key=or_key, priority=2, max_concurrent=8,
            models={
                # free frontier model first (50 req/day free tier), then the
                # paid same-family equivalents once the daily cap trips.
                "deepseek-ai/DeepSeek-V4-Flash-0731": [
                    "nvidia/nemotron-3-ultra-550b-a55b:free",
                    "deepseek/deepseek-v4-flash",
                    "minimax/minimax-m3:free",
                ],
                "gpt-oss-120b": [
                    "openai/gpt-oss-120b",
                    "minimax/minimax-m3:free",
                ],
                # qwen-3.8-27b fallback lane (live-verified 2026-09-13):
                # cerebras is primary (_CEREBRAS_FIRST_MODELS — $5 free
                # credit); when it 402s (credit exhausted), this lane keeps
                # the qwen model alive. Same model id, paid tier.
                "qwen-3.8-27b": ["qwen/qwen3.8-27b"],
                "RedHatAI/Mistral-Small-3.2-24B-Instruct-2506-FP8": [
                    "mistralai/mistral-small-3.2-24b-instruct",
                ],
            },
            # OpenRouter pre-authorizes max_tokens against remaining credit
            # (402 above the balance): cap the qwen fallback lane so it
            # fits — live-measured 2026-09-13 (2000 rejected, 1500 OK).
            model_max_tokens={"qwen/qwen3.8-27b": 1500},
        ))

    # ORCAROUTER — OpenAI-compatible router (ORCAROUTER_API_KEY in .env).
    # Free lane = ids suffixed "-free" / named "free" (live-verified
    # 2026-09-03: base https://api.orcarouter.ai/v1, 194 models, 4 free).
    orca_key = os.getenv("ORCAROUTER_API_KEY", "")
    if orca_key and want("orcarouter"):
        providers.append(_Provider(
            name="orcarouter", base_url="https://api.orcarouter.ai/v1",
            api_key=orca_key, priority=2, max_concurrent=8,
            models={
                "deepseek-ai/DeepSeek-V4-Flash-0731": [
                    "deepseek/deepseek-v4-flash-free",
                    "deepseek/deepseek-v4-flash",
                ],
                "gpt-oss-120b": [
                    "deepseek/deepseek-v4-flash-free",
                ],
            },
        ))

    tr_key = os.getenv("TOKENROUTER_API_KEY", "")
    if tr_key and want("tokenrouter"):
        providers.append(_Provider(
            name="tokenrouter", base_url="https://api.tokenrouter.com/v1",
            api_key=tr_key, priority=3, max_concurrent=8,
            models={
                "deepseek-ai/DeepSeek-V4-Flash-0731": [
                    "deepseek/deepseek-v4-flash",
                    "deepseek/deepseek-v4-pro-0813",
                    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
                ],
                "gpt-oss-120b": ["openai/gpt-oss-120b"],
            },
        ))

    zm_key = os.getenv("ZENMUX_API_KEY", "")
    if zm_key and want("zenmux"):
        providers.append(_Provider(
            name="zenmux", base_url="https://zenmux.ai/api/v1",
            api_key=zm_key, priority=4, max_concurrent=8,
            models={
                "deepseek-ai/DeepSeek-V4-Flash-0731": [
                    "deepseek/deepseek-v4-flash",
                    "z-ai/glm-4.7-flash-free",
                    "deepseek/deepseek-v4-pro",
                ],
                "gpt-oss-120b": [
                    "z-ai/glm-4.7-flash-free",
                    "deepseek/deepseek-v4-flash",
                ],
            },
        ))

    # CEREBRAS — OpenAI-compatible endpoint (CEREBRAS_API_KEY in .env).
    # Free tier, live-verified 2026-09-12 (smoke test: model discovery,
    # RPM/TPM wall trips, Retry-After semantics, prompt caching):
    #   * gpt-oss-120b: 5 RPM / 30K uncached TPM / 1M TPH — matches the
    #     free-trial table exactly. Prompt caching is ON (repeat prompts
    #     charge ~0.5% of TPM), so the schema-injected structured calls
    #     (large, mostly-identical system prompts) fit the 30K uncached
    #     budget far better than raw token counts suggest.
    #   * qwen-3.8-27b: 450 RPM / 150K TPM / 9M TPH — 90x the gpt-oss
    #     lane; the free-trial table does NOT apply to this model.
    #   * Every 429 carries Retry-After: 59 (rolling window; observed
    #     recovery ~10 s) — the standard breaker cooldown path honors it.
#   * Cloudflare blocks the raw Python-urllib UA (HTTP 403, error
#     1010) but the OpenAI SDK default UA passes — no extra headers
#     needed on the OpenAI client path.
    #   * CRITICAL (smoke-test root cause 2026-09-12): WITHOUT
    # max_completion_tokens every gpt-oss-120b call charges the model's
    # default completion budget (~16,384 tokens) against the 30K TPM —
    # TWO uncapped calls exhaust the minute. With the cap, actual usage
    # is charged (~500 tokens/call). force_max_tokens sets the cap for
    # every cerebras model (see _provider_kwargs).
    #   * Rate gates are PER-MODEL (model_rate_gates): one key, two
    # models, 5 vs 450 RPM walls — a provider-wide gate would throttle
    # qwen-3.8 to the gpt-oss budget or let gpt-oss 429-storm under
    # fan-out.
    cb_key = os.getenv("CEREBRAS_API_KEY", "")
    if cb_key and want("cerebras"):
        providers.append(_Provider(
            name="cerebras", base_url="https://api.cerebras.ai/v1",
            # priority -1: above FAU (0) in every utilization/priority sort
            # — user directive 2026-09-13: burn the $5 free credit first for
            # the _CEREBRAS_FIRST_MODELS lanes. The strict-first override in
            # _pick_order enforces it regardless of priority, but the sort
            # keeps cerebras first for NON-cerebras-first models too.
            api_key=cb_key, priority=-1, max_concurrent=8,
            models={
                # logical FAU id -> Cerebras id (serves itself)
                "gpt-oss-120b": ["gpt-oss-120b"],
                # qwen-3.8-27b is a Cerebras-native model: registered as a
                # first-class logical id (id serves itself)
                "qwen-3.8-27b": ["qwen-3.8-27b"],
            },
            force_max_tokens=True,   # TPM budget: cap completions (see above)
            model_rate_gates=CEREBRAS_RATE_GATES,
        ))

    # UNOROUTER — OpenAI-compatible router (UNOROUTER_API_KEY in .env).
    # Free lane = ids suffixed ":free" (live-verified 2026-09-06: base
    # https://api.unorouter.com/v1, 247 models, 151 free). Healthy free
    # candidates verified by probe: glm-5.3-thinking:free (slow, streams
    # reasoning tokens); kimi-k3:free 503-storms and qwen3.8-max-preview:free
    # 429-storms (gpt-5.6-sol:free removed 2026-09-09 — no longer served).
    # qwen3.8-27b:free added 2026-09-13 (user directive): STRICT second
    # tier after cerebras for the qwen lane (see
    # _STRICT_ORDER_AFTER_CEREBRAS). Free tier = 1 req/min per account
    # (429 body says "retry in 60s", NO Retry-After header — parsed in
    # _retry_after_seconds so the provider is never quarantined); the
    # client-side 1/min gate keeps the lane clean; non-blocking spill so
    # a busy window never queues a call.
    uno_key = os.getenv("UNOROUTER_API_KEY", "")
    if uno_key and want("unorouter"):
        providers.append(_Provider(
            name="unorouter", base_url="https://api.unorouter.com/v1",
            api_key=uno_key, priority=3, max_concurrent=8,
            models={
                "glm-5.3:free": ["glm-5.3:free"],
                # SSE-streaming reasoning model: buffers indefinitely on
                # non-streaming calls (524s) — force stream=True for it.
                "glm-5.3-thinking:free": ["glm-5.3-thinking:free"],
                # qwen lane (user directive 2026-09-13, updated 2026-09-13
                # evening after cerebras credit exhaustion): FREE variant
                # ONLY — the paid variant was dropped from the roster so a
                # busy free window can never silently spend credit.
                "qwen-3.8-27b": [
                    "qwen3.8-27b:free",
                ],
                # deepseek lane fallback (user directive 2026-09-09): FAU
                # serves -0731 first (_FAU_FIRST_MODELS); on FAU 500 /
                # outage these take over. Paid pooled id first, then the
                # 1-req/min free tier.
                "deepseek-ai/DeepSeek-V4-Flash-0731": [
                    "deepseek-v4-flash-0731",
                    "deepseek-v4-flash:free",
                ],
            },
            stream_models={"glm-5.3-thinking:free"},
            # client-side free-tier gate: 1 req/65 s window (1/min wall,
            # epsilon headroom), NON-BLOCKING per model — a busy window
            # spills to the next provider instantly (same doctrine as the
            # cerebras per-model gates, user directive 2026-09-13).
            model_rate_gates={
                "qwen3.8-27b:free": (1, 65.0),
                "glm-5.3:free": (1, 65.0),
                "deepseek-v4-flash:free": (1, 65.0),
            },
        ))

    return providers


def _provider_kwargs(provider: _Provider, model: str, temperature: float,
                     timeout: Optional[float]) -> dict:
    """Per-provider request adjustments (NIM/Cerebras quirks, timeouts)."""
    kwargs: dict = {"temperature": temperature}
    if timeout is not None:
        kwargs["timeout"] = timeout
    if provider.force_max_tokens:
        # NIM hangs without max_tokens; Cerebras charges the model's full
        # default completion budget (~16K tokens for gpt-oss-120b) against
        # the 30K TPM wall without a cap (live-verified 2026-09-12).
        kwargs["max_tokens"] = _NVIDIA_DEFAULT_MAX_TOKENS
    if model in provider.model_max_tokens:
        # per-model cap wins (OpenRouter PRE-AUTHORIZES the requested
        # max_tokens against remaining credit and 402s when it exceeds the
        # balance — live-measured 2026-09-13: cap 2000 rejected, 1500
        # passed; the provider-wide 3000 default does not always fit)
        kwargs["max_tokens"] = provider.model_max_tokens[model]
    if "gpt-oss" in model.lower() and provider.name == "nvidia":
        # NIM gpt-oss-120b hangs at any other temperature (§13.4) —
        # NIM-specific quirk; other providers keep the caller's value.
        kwargs["temperature"] = 1.0
    if provider.name == "cerebras" and "qwen" in model.lower():
        # Cerebras qwen-3.8-27b is a REASONING model: with reasoning on,
        # it burns the ENTIRE max_tokens budget on hidden reasoning tokens
        # and returns 200 with EMPTY content (finish_reason=length) —
        # live-verified 2026-09-13: catalog-sized prompts empty at
        # max_tokens 3000 AND 16000, while reasoning_effort=none answers
        # the same prompt in 0.4 s with valid JSON. The pipeline's calls
        # are all extraction/grading tasks that don't need CoT.
        kwargs["extra_body"] = {"reasoning_effort": "none"}
    return kwargs


def _strip_json_fences(content: str) -> str:
    """Tolerant structured-output extraction (2026-09-01).

    Smaller instruct models (e.g. Mistral-Small-3.2) frequently wrap the
    JSON in markdown fences or prepend prose despite the raw-JSON
    instruction; a ```json fence must not burn a full failover cycle +
    wall-clock budget. Extract the outermost JSON object instead.
    """
    if not content:
        # Empty completion (e.g. Cerebras qwen under TPM pressure returns
        # 200 with empty content): treat as a TRANSIENT, retryable error
        # — raising here (instead of returning None into pydantic's
        # model_validate_json, which crashes with an opaque json_type
        # error) lets the failover layer retry the same provider and fall
        # over to the next one cleanly.
        raise ValueError(
            "empty completion from provider (content=None) — transient"
        )
    text = content.strip()
    if text.startswith("```"):
        first_nl = text.find("\n")
        text = text[first_nl + 1:] if first_nl != -1 else text
        if text.rstrip().endswith("```"):
            text = text.rstrip()[:-3]
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start:end + 1]
    return text


# --------------------------------------------------------------------------- #
# Tolerant structured-output parsing (2026-10-20)
#
# Some models (NIM meta/muse-glimmer-30b, GLM, small instruct models) return
# replies that are almost — but not exactly — the requested JSON: cut off
# mid-string at the output cap, wrapped in prose / <think> blocks, with
# trailing commas, smart quotes, Python literals, single quotes, a wrapper
# object, a bare list, or values of the wrong JSON type ("4" for 4, one id
# instead of a list, {"3": 4} instead of [{"chunk": 3, "score": 4}]).
# ``_parse_structured`` turns every such reply into the response model when
# its content allows it; only a reply with no recoverable content still
# raises the pydantic ValidationError (the caller's fallback then applies).
# --------------------------------------------------------------------------- #
import ast as _ast
import re as _re
import types as _types
import typing as _typing

_THINK_BLOCK_RE = _re.compile(r"<think>.*?(</think>|$)", _re.S | _re.I)
_SMART_QUOTES = {"“": '"', "”": '"', "„": '"', "″": '"',
                 "‘": "'", "’": "'", "‚": "'"}
_JSON_DECODER = json.JSONDecoder()


def _clean_reply(content: str) -> str:
    text = _THINK_BLOCK_RE.sub("", content).strip()
    fence = _re.search(r"```(?:json|JSON)?\s*\n?(.*?)(```|$)", text, _re.S)
    if fence and ("{" in fence.group(1) or "[" in fence.group(1)):
        text = fence.group(1).strip()
    for k, v in _SMART_QUOTES.items():
        text = text.replace(k, v)
    return text


def _outside_strings(s: str, fn):
    """Apply ``fn`` to the parts of ``s`` that lie outside JSON strings."""
    out, buf, in_str, esc = [], [], False, False
    for ch in s:
        if in_str:
            out.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            out.append(fn("".join(buf)))
            buf = []
            out.append(ch)
            in_str = True
        else:
            buf.append(ch)
    out.append(fn("".join(buf)))
    return "".join(out)


def _fix_syntax(s: str) -> str:
    def fix(part: str) -> str:
        part = _re.sub(r"//[^\n]*", "", part)                 # // comments
        part = _re.sub(r",\s*(?=[}\]])", "", part)             # trailing commas
        part = _re.sub(r"\bTrue\b", "true", part)
        part = _re.sub(r"\bFalse\b", "false", part)
        part = _re.sub(r"\bNone\b", "null", part)
        # unquoted keys: {chunk: 3} -> {"chunk": 3}
        part = _re.sub(r"([{,]\s*)([A-Za-z_][A-Za-z0-9_]*)(\s*:)", r'\1"\2"\3', part)
        return part
    return _outside_strings(s, fix)


def _close_truncated(s: str):
    """Parse a reply cut off mid-way (output cap): close the open string and
    brackets; if that does not parse, cut back to the last complete element."""
    stack, in_str, esc, cuts = [], False, False, []
    for i, ch in enumerate(s):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append(ch)
        elif ch in "}]":
            if stack:
                stack.pop()
        elif ch == ",":
            cuts.append((i, list(stack)))

    def close(prefix: str, st: list, open_str: bool) -> str:
        p = prefix + ('"' if open_str else "")
        p = p.rstrip()
        if p.endswith(":"):
            p += " null"
        p = _re.sub(r",\s*$", "", p)
        return p + "".join("}" if c == "{" else "]" for c in reversed(st))

    attempts = [close(s, stack, in_str)]
    attempts += [close(s[:i], st, False) for i, st in reversed(cuts[-12:])]
    if in_str and stack and stack[-1] == "[":
        # cut inside a list item (e.g. half an id): drop it, keep the rest
        attempts = attempts[1:] + attempts[:1]
    for a in attempts:
        try:
            return json.loads(_fix_syntax(a))
        except ValueError:
            continue
    return None


def _loads_lenient(s: str):
    """JSON value from ``s`` or None: strict, fixed syntax, Python literal,
    truncated."""
    for attempt in (lambda: json.loads(s),
                    lambda: json.loads(_fix_syntax(s)),
                    lambda: _ast.literal_eval(s.strip())):
        try:
            v = attempt()
            if isinstance(v, (dict, list)):
                return v
        except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
            continue
    return _close_truncated(s)


def _json_candidates(text: str) -> list[str]:
    """Substrings that may hold the answer object, most likely first."""
    cands: list[str] = []
    # every complete object / array, longest first (a reply may carry an
    # example object in its prose before the real one)
    found = []
    for m in _re.finditer(r"[{\[]", text):
        try:
            _, stop = _JSON_DECODER.raw_decode(text, m.start())
        except ValueError:
            continue
        found.append(text[m.start():stop])
    found.sort(key=len, reverse=True)
    cands += found[:6]
    # truncated reply: everything from the first opening bracket
    first = min((i for i in (text.find("{"), text.find("[")) if i != -1), default=-1)
    if first != -1:
        cands.append(text[first:])
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        cands.append(text[start:end + 1])
    seen, out = set(), []
    for c in cands:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


def _norm_key(k) -> str:
    return _re.sub(r"[^a-z0-9]", "", str(k).lower())


def _unwrap_optional(tp):
    if _typing.get_origin(tp) in (Union, _types.UnionType):
        args = [a for a in _typing.get_args(tp) if a is not type(None)]
        return args[0] if len(args) == 1 else tp
    return tp


def _is_model(tp) -> bool:
    return isinstance(tp, type) and issubclass(tp, BaseModel)


def _first_number(v, cast):
    m = _re.search(r"-?\d+(?:[.,]\d+)?", str(v))
    if not m:
        return v
    num = float(m.group(0).replace(",", "."))
    return int(round(num)) if cast is int else num


def _coerce_value(v, tp):
    tp = _unwrap_optional(tp)
    origin = _typing.get_origin(tp)
    if origin is _typing.Literal:
        opts = _typing.get_args(tp)
        for o in opts:
            if isinstance(o, str) and isinstance(v, str) and o.lower() == v.strip().lower():
                return o
        return v
    if origin in (list, tuple, set, frozenset):
        args = _typing.get_args(tp)
        item = args[0] if args else _typing.Any
        if v is None:
            return []
        if isinstance(v, dict):
            if _is_model(item):
                if set(map(_norm_key, v)) & set(map(_norm_key, item.model_fields)):
                    v = [v]                          # one object, not a list
                else:
                    v = _dict_to_items(v, item)      # {"3": 4} / {"3": {...}}
            else:
                v = list(v.values()) if item is not str else list(v.keys())
        elif isinstance(v, str) and _unwrap_optional(item) is not str:
            parsed = _loads_lenient(v)
            v = parsed if isinstance(parsed, list) else [v]
        elif isinstance(v, str):
            # "P1, P2" / "P1\nP2" for a list of ids
            v = [p.strip(" -*•\t\"'") for p in _re.split(r"[,;\n]", v)]
            v = [p for p in v if p]
        elif not isinstance(v, (list, tuple, set)):
            v = [v]
        return [_coerce_value(x, item) for x in v]
    if _is_model(tp):
        return _coerce_obj(v, tp)
    if tp is str:
        if v is None:
            return v
        if isinstance(v, (list, tuple)):
            return "; ".join(str(x) for x in v)
        if isinstance(v, dict):
            return json.dumps(v, ensure_ascii=False)
        return str(v)
    if tp is bool:
        if isinstance(v, str):
            s = v.strip().lower()
            if s in ("true", "yes", "ja", "y", "1", "wahr"):
                return True
            if s in ("false", "no", "nein", "n", "0", "falsch"):
                return False
        return v
    if tp in (int, float):
        if isinstance(v, bool):
            return int(v)
        if isinstance(v, (list, tuple)) and len(v) == 1:
            v = v[0]
        if isinstance(v, float) and tp is int:
            return int(round(v))
        if isinstance(v, str):
            return _first_number(v, tp)
        return v
    return v


def _dict_to_items(d: dict, item) -> list:
    """{"3": {"score": 4}} or {"3": 4} as a list of ``item`` objects: the key
    fills the first required field the value does not carry, a scalar value
    the next required field."""
    required = [n for n, f in item.model_fields.items() if f.is_required()]
    out = []
    for k, val in d.items():
        if isinstance(val, dict):
            obj = dict(val)
            missing = [n for n in required if _norm_key(n) not in set(map(_norm_key, obj))]
            if missing:
                obj[missing[0]] = k
        elif len(required) >= 2:
            obj = {required[0]: k, required[1]: val}
        elif len(required) == 1:
            obj = {required[0]: k}
        else:
            continue
        out.append(obj)
    return out


def _coerce_obj(obj, model):
    """Map a parsed JSON value onto ``model``'s fields (key spelling, wrapper
    objects, bare lists / scalars, field types)."""
    fields = model.model_fields
    if not isinstance(obj, dict):
        lists = [n for n, f in fields.items()
                 if _typing.get_origin(_unwrap_optional(f.annotation)) in (list, tuple, set)]
        required = [n for n, f in fields.items() if f.is_required()]
        if isinstance(obj, list) and len(lists) == 1:
            obj = {lists[0]: obj}                       # bare list → the list field
        elif not isinstance(obj, list) and len(required) == 1:
            obj = {required[0]: obj}                    # bare scalar → the one field
        else:
            return obj
    by_norm = {_norm_key(n): n for n in fields}
    for n, f in fields.items():
        if f.alias:
            by_norm.setdefault(_norm_key(f.alias), n)
    if not (set(map(_norm_key, obj)) & set(by_norm)):
        # wrapper object: {"result": {...}} / {"ChildReflection": {...}}
        inner = [v for v in obj.values() if isinstance(v, dict)]
        if len(inner) == 1 and set(map(_norm_key, inner[0])) & set(by_norm):
            obj = inner[0]
        else:
            lists = [v for v in obj.values() if isinstance(v, list)]
            lf = [n for n, f in fields.items()
                  if _typing.get_origin(_unwrap_optional(f.annotation)) in (list, tuple, set)]
            if len(lists) == 1 and len(lf) == 1:
                obj = {lf[0]: lists[0]}
    out = {}
    for k, v in obj.items():
        name = by_norm.get(_norm_key(k))
        if name is None:
            out[k] = v                                 # extra key: model decides
            continue
        f = fields[name]
        v = _coerce_value(v, f.annotation)
        if v is None and not f.is_required():
            continue                                   # null → the field default
        out[name] = v
    return out


def _parse_structured(response_model, content: str):
    """Reply text → ``response_model`` instance, as tolerant as the content
    allows. Raises the strict ValidationError when nothing is recoverable."""
    if not content:
        raise ValueError("empty completion from provider (content=None) — transient")
    from pydantic import ValidationError

    text = _clean_reply(content)
    names = set(response_model.model_fields)
    names |= {f.alias for f in response_model.model_fields.values() if f.alias}
    cands = _json_candidates(text)
    # 1) strict, but only for an object that names a field of the model
    #    exactly — {"result": {...}} or {"childConceptIds": [...]} would
    #    validate as an all-default (empty) model and lose the answer
    for cand in cands:
        try:
            obj = json.loads(cand)
        except ValueError:
            continue
        if isinstance(obj, dict) and (set(obj) & names or not names):
            try:
                return response_model.model_validate(obj)
            except ValidationError:
                pass
    # 2) lenient: repaired syntax / truncation + field coercion; of all
    #    candidates the one filling the most model fields wins (an inner
    #    list or sub-object also validates, but carries less of the answer)
    best, best_key = None, None
    for cand in cands:
        obj = _loads_lenient(cand)
        if obj is None:
            continue
        coerced = _coerce_obj(obj, response_model)
        try:
            parsed = response_model.model_validate(coerced)
        except ValidationError:
            continue
        filled = sum(1 for n in response_model.model_fields
                     if isinstance(coerced, dict) and coerced.get(n) not in (None, "", [], {}))
        key = (filled, len(cand))
        if best_key is None or key > best_key:
            best, best_key = parsed, key
    if best is not None:
        logger.info("structured reply repaired into %s", response_model.__name__)
        return best
    # strict path (also the models' own prose handling, e.g. an empty
    # selection written as a sentence); raises when nothing fits
    return response_model.model_validate_json(_strip_json_fences(content))


def _openrouter_afford_tokens(exc: BaseException) -> Optional[int]:
    """OpenRouter 402 afford-retry: parse "can only afford N" from the body.

    OpenRouter PRE-AUTHORIZES max_tokens against remaining credit; a 402
    self-reports the affordable cap ("...you requested up to 1500 tokens,
    but can only afford 874" — live-measured 2026-09-13). The balance
    shrinks as the account spends, so a static cap grows stale; parsing N
    and resending once at cap N keeps the qwen fallback lane alive down
    to the last cent. None for any other error shape.
    """
    import re as _re

    m = _re.search(r"can only afford (\d+)", str(exc))
    if m:
        n = int(m.group(1))
        if n >= 16:   # below ~16 tokens the account is effectively empty
            return n
    return None


class FauLlmApi:
    def __init__(self):
        # Provider registry: FAU gateway primary + free-tier fallbacks
        # (OpenRouter, Zenmux, TokenRouter, NVIDIA NIM). Load is dissipated
        # across all healthy providers when FAU errors under concurrency.
        self.providers = _default_providers()
        if not self.providers:
            raise RuntimeError("No LLM provider configured (missing API keys?)")

        # Primary client kept for backwards compatibility (= FAU provider).
        self.client = self.providers[0].client()

        # Available models — identifiers are FAU gateway ids and double as the
        # logical model names resolved per provider (see self.providers).
        self._rr_call = 0   # per-call rotation for _pick_order (spread)
        # Pinned models (UI selection, 2026-10-20): logical id -> provider
        # name. A pinned id is served ONLY by that provider under its exact
        # id — no cross-provider failover, no fallback model ids.
        self.pins: dict[str, str] = {}
        #revoked self.kimi       = "moonshot/Kimi-K2.6"                        # 1T  8x RTX Pro 6000 BSE (MoE)
        #revoked self.nemotron   = "NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4"   # 550B 8x RTX Pro 6000 BSE
        #revoked self.qwen36     = "Qwen/Qwen3.6-35B-A3B-FP8"                  # 35B  1x H100 (MoE)
        self.gemma4     = "RedHatAI/gemma-4-31B-it-FP8-block"         # 31B  1x H100 (MoE)
        self.mistral    = "mistralai/Mistral-Medium-3.5-128B"          # 128B 4x H100
        self.minimax    = "MiniMaxAI/MiniMax-M3-MXFP8"                # 440B 8x RTX Pro 6000 BSE (MoE)
        self.gptoss     = "gpt-oss-120b"                       # 120B 2x H100  (MoE)
        self.deepseekv4 = "deepseek-ai/DeepSeek-V4-Flash-0731"      # 284B 4x H100  (MoE)
        self.nemotron = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free"
        self.nemotron_ultra = "nvidia/nemotron-3-ultra-550b-a55b:free"  # 550B-A55B frontier reasoning (OpenRouter free)
        # Cerebras free-tier lane (live-verified 2026-09-12): 450 RPM /
        # 150K TPM — 90x the gpt-oss-120b lane on the same key; ultra-fast
        # inference (~0.2-0.4 s trivial probes). Logical id = Cerebras id.
        self.qwen38 = "qwen-3.8-27b"

    # -- provider introspection --------------------------------------------- #
    def provider_stats(self) -> dict:
        """Per-provider health/usage snapshot (persisted by LLM stages)."""
        return {p.name: p.snapshot() for p in self.providers}

    # -- dynamic model registration (user model selection, 2026-09-02) ---- #
    def _provider_by_name(self, name: str) -> Optional[_Provider]:
        for p in self.providers:
            if p.name == name:
                return p
        return None

    def list_provider_models(self, provider: str) -> list[str]:
        """Live /v1/models of ONE named provider (faux-generic; sorted)."""
        p = self._provider_by_name(provider)
        if p is None:
            return []
        try:
            # a short limit: the client's 300 s default stalled the chat
            # server's start while the FAU gateway hung (2026-11-12)
            r = p.client().models.list(timeout=20.0)
            return sorted(m.id for m in r.data)
        except Exception as exc:  # noqa: BLE001
            logger.warning("%s model list failed: %s", provider, exc)
            return []

    def register_model(self, logical_model: str, provider: str,
                       provider_model: Optional[str] = None,
                       validate: bool = True) -> bool:
        """Register/refresh a model mapping at runtime (user UI selection).

        ``logical_model`` is the id the pipeline calls with; it is added to
        the named provider's ``models`` map (id serves itself by default).
        With ``validate=True`` the id must appear in the provider's LIVE
        /v1/models catalog (or already be served) — a typo/garbage id must
        never poison the roster (the pipeline would call it and fail).
        Thread-safe; idempotent.
        """
        p = self._provider_by_name(provider)
        if p is None:
            logger.warning("register_model: no provider %r", provider)
            return False
        if validate and not p.serves(logical_model) \
                and logical_model not in self.list_provider_models(provider):
            logger.warning(
                "register_model: %r not in %s's live catalog — rejected",
                logical_model, provider,
            )
            return False
        with p._lock:
            p.models.setdefault(logical_model, [])
            pm = provider_model or logical_model
            if pm not in p.models[logical_model]:
                p.models[logical_model].insert(0, pm)
            # clear any permanent disable recorded earlier
            p.disabled_models.discard(pm)
        return True

    def pin_model(self, logical_model: str, provider: str) -> None:
        """Route ``logical_model`` through ``provider`` only, exact id."""
        self.pins[logical_model] = provider

    def unpin_all(self) -> None:
        self.pins.clear()

    def resolve_for(self, provider: "_Provider",
                    model: str) -> Optional[str]:
        """``provider.resolve`` honoring pins: a pinned model resolves
        only on its pinned provider and only to its own id (a cooled or
        disabled exact id is NOT replaced by a roster fallback id)."""
        pin = self.pins.get(model)
        if pin is None:
            return provider.resolve(model)
        if provider.name != pin:
            return None
        return model if provider.resolve(model) == model else None

    def close_clients(self) -> None:
        """Close every provider's HTTP client (UI Stop): requests in flight
        on them fail immediately; the next call opens a fresh client."""
        for p in self.providers:
            with p._client_lock:
                c, p._client = p._client, None
            if c is not None:
                try:
                    c.close()
                except Exception:  # noqa: BLE001
                    pass

    def unregister_model(self, logical_model: str, provider: str) -> None:
        for p in self.providers:
            if p.name == provider:
                with p._lock:
                    p.models.pop(logical_model, None)

    # -- live model catalogs (user model selection) ------------------------- #
    def list_fau_models(self) -> list[str]:
        """Live FAU gateway /v1/models (sorted) — the FAU provider only."""
        p = self._provider_by_name("fau")
        return self.list_provider_models("fau") if p else []

    @staticmethod
    def list_nvidia_free_models(api_key: Optional[str] = None) -> list[dict]:
        """NVIDIA NIM **free inference** models — the live catalog behind
        https://build.nvidia.com/models?filters=nimType%3Anim_type_preview.

        Two sources are merged (both live, no hard-coding):
        1. The build.nvidia.com page payload (RSC chunks) — carries the
           nim_type_preview ("Free Endpoint") records with display names +
           descriptions; every record is cross-checked against the
           **inference API /v1/models** so only models the key can actually
           call are offered.
        2. The API catalog alone (fallback when the HTML shape changes) —
           chat-capable inference ids.

        Returns [{"id": "deepseek-ai/deepseek-v4-flash-0731",
                  "display": "DeepSeek V4 Flash", "description": "..."}]
        sorted by id. The UI's Refresh button calls this live — the list
        always reflects NVIDIA's current free-model roster.
        """
        import re as _re
        import urllib.request

        key = api_key or os.getenv("NVIDIA_API_KEY", "")
        # ---- 1) live inference API catalog (authoritative for the key) -- #
        api_ids: set[str] = set()
        try:
            req = urllib.request.Request(
                "https://integrate.api.nvidia.com/v1/models",
                headers={"Authorization": f"Bearer {key}"},
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode())
            api_ids = {m.get("id", "") for m in data.get("data", [])}
        except Exception as exc:  # noqa: BLE001
            logger.warning("NVIDIA /v1/models failed: %s", exc)

        # ---- 2) build.nvidia.com catalog page (names + free-status) ------ #
        # The ?filters= query trips a persistent bot-challenge (202, empty)
        # from datacenter IPs, but the UNFILTERED /models page serves the
        # full catalog — each ENDPOINT record carries its nimType labels
        # ("Free Endpoint" == the nim_type_preview free-inference tier),
        # so the free roster is derived client-side from the same data.
        meta: dict[str, tuple[str, str]] = {}
        try:
            import requests as _requests

            _UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")
            sess = _requests.Session()
            sess.headers.update({
                "User-Agent": _UA,
                "Accept": "text/html,*/*",
            })
            html = ""
            for attempt in range(3):
                r = sess.get("https://build.nvidia.com/models", timeout=30)
                if r.status_code == 200 and "ENDPOINT" in r.text:
                    html = r.text
                    break
                time.sleep(4.0 * (attempt + 1))
            chunks = _re.findall(
                r'self\.__next_f\.push\(\[1,"(.*?)"\]\)', html, _re.S
            )
            blob = "".join(chunks).encode().decode(
                "unicode_escape", errors="replace"
            )
            for part in blob.split('"resourceType":"ENDPOINT"')[1:]:
                nm = _re.search(r'"name":"([a-z0-9][a-z0-9\-\.]*)"', part)
                disp = _re.search(r'"displayName":"([^"]*)"', part)
                desc = _re.search(r'"description":"((?:[^"\\]|\\.)*)"', part)
                nim = _re.search(
                    r'"key":"nimType","values":\[([^\]]*)\]', part
                )
                if not nm or not nim:
                    continue
                if "Free Endpoint" not in nim.group(1):   # preview tier only
                    continue
                meta[nm.group(1)] = (
                    (disp.group(1) if disp else nm.group(1)),
                    (desc.group(1)[:200] if desc else ""),
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning("build.nvidia.com catalog parse failed: %s", exc)

        # publisher prefixes known from the org/model naming (API ids are
        # <org>/<model>; the page records carry the bare <model> name)
        api_by_bare = {}
        for aid in api_ids:
            if "/" in aid:
                api_by_bare[aid.split("/", 1)[1]] = aid

        out: dict[str, dict] = {}
        # specialty non-chat services never belong in a pipeline-model menu
        _EXCL = ("embed", "nemoretriever", "nvclip", "safety", "guard",
                 "translate", "detector", "vila", "neva", "deplot", "kosmos",
                 "fuyu", "ocr", "parse", "clip", "riva", "cosmos",
                 "diffusion", "voicechat", "vlm", "calibration",
                 "synthetic", "speaker")
        if meta and api_ids:
            # both live: page metadata ∩ API-catalog ids (callable set)
            for bare, (disp, desc) in meta.items():
                aid = api_by_bare.get(bare)
                if aid and not any(x in aid.lower() for x in _EXCL):
                    out[aid] = {
                        "id": aid, "display": disp, "description": desc,
                    }
        if not out and api_ids:
            # API-only fallback: chat-capable inference ids
            for aid in sorted(api_ids):
                if any(x in aid.lower() for x in _EXCL):
                    continue
                base = aid.split("/", 1)[1] if "/" in aid else aid
                disp, desc = meta.get(base, (base, ""))
                out[aid] = {"id": aid, "display": disp, "description": desc}
        return [out[k] for k in sorted(out)]

    def _candidates(self, model: str) -> list[_Provider]:
        pin = self.pins.get(model)
        if pin is not None:
            cands = [p for p in self.providers
                     if p.name == pin and model in p.models.get(model, [])]
            if not cands:
                raise RuntimeError(
                    f"selected model {model!r} is not available on "
                    f"provider {pin!r} (pinned — no failover)")
            return cands
        cands = [p for p in self.providers if p.serves(model)]
        if not cands:
            raise RuntimeError(f"no provider serves model {model!r} "
                               f"(configured: {[p.name for p in self.providers]})")
        return cands

    def _pick_order(self, cands: list[_Provider],
                    model: Optional[str] = None) -> list[_Provider]:
        """Capacity-weighted rotating dispatch = sustained multi-provider use.

        User directive (2026-08-31): concurrent requests must ALWAYS be sent
        via multiple providers at each provider's max allowed concurrency —
        never pile onto one provider until it trips. Two mechanisms:

        1. **Utilization-ascending sort** (unchanged): under load, a call
           lands on the least-utilized healthy provider, so each provider
           fills toward its own ``max_concurrent`` in parallel.
        2. **Per-call rotation of the start position**, weighted by each
           provider's capacity share: even under LIGHT load, consecutive
           calls start walking the order at different providers, so traffic
           is spread across every healthy provider from the first call
           (previously all calls shared one order and stampeded the
           priority-0 provider until it saturated/429'd).

        FAU-first override (user directive 2026-09-09): for the FAU-first
        models (``deepseek-ai/DeepSeek-V4-Flash-0731``) the spread rotation
        is SKIPPED — FAU is always tried first, and the remaining
        ASSOCIATED providers follow by utilization/priority. On a FAU 500 /
        server-side outage the breaker permanently disables it, so the
        very next candidate (an associated provider) serves the call.
        Cerebras-first override (user directive 2026-09-13) takes
        precedence over both for ``gpt-oss-120b`` / ``qwen-3.8-27b``:
        cerebras strictly first while the $5 free credit lasts.
        """
        order = sorted(cands, key=lambda p: (p.utilization(), p.priority))
        if model in _CEREBRAS_FIRST_MODELS:
            # Cerebras-first (user directive 2026-09-13): no spread
            # rotation — cerebras strictly first while the $5 free credit
            # lasts; the other associated providers follow in
            # utilization/priority order as the failover chain. Credit
            # exhaustion (401/402/403) breaker-disables cerebras for 6 h,
            # so the chain degrades automatically; a full per-model RPM
            # window fails over instantly (_GateBusy, no queueing).
            cb = [p for p in order if p.name == "cerebras"]
            rest = [p for p in order if p.name != "cerebras"]
            if model in _STRICT_ORDER_AFTER_CEREBRAS:
                # Strict second tier (user directive 2026-09-13): unorouter
                # qwen3.8-27b:free (1 req/min) right after cerebras — before
                # any other provider; then the rest by priority.
                second = [p for p in rest
                          if p.name in _STRICT_ORDER_AFTER_CEREBRAS[model]]
                others = [p for p in rest
                          if p.name not in _STRICT_ORDER_AFTER_CEREBRAS[model]]
                return cb + second + others
            return cb + rest
        if model in _FAU_FIRST_MODELS:
            # FAU-first (user directive 2026-09-09): no spread rotation —
            # FAU strictly first; the other associated providers follow in
            # utilization/priority order as the failover chain.
            fau = [p for p in order if p.name == "fau"]
            rest = [p for p in order if p.name != "fau"]
            return fau + rest
        if len(order) > 1:
            # strict per-call round-robin of the start position: every
            # consecutive group of len(order) calls hits every healthy
            # provider exactly once as first choice (capacity differences
            # are absorbed by the utilization sort + per-provider caps)
            start = self._rr_call % len(order)
            self._rr_call += 1
            order = order[start:] + order[:start]
        return order

    def chat_completions_api(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        response_model: Optional[Type[T]] = None,
        timeout: Optional[float] = None,
    ) -> Union[str, T]:
        """Create a chat completion request with multi-provider failover.

        Args:
            model:          Model identifier (use one of the ``self.*`` constants;
                            FAU gateway ids act as logical names resolved per
                            provider).
            system_prompt:  System-role message.
            user_prompt:    User-role message.
            temperature:    Sampling temperature (default 0.1).
            response_model: Optional subclass of ``StructuredResponse``.  When
                            provided, the JSON schema is injected into the system
                            prompt and the response is parsed into a validated
                            instance of that model.
            timeout:        Optional per-request timeout in seconds. ``None``
                            (default) uses the client default; a float bounds
                            the wait so a stalled model can be failed over.

        Returns:
            ``str`` when *response_model* is ``None``, otherwise a validated
            instance of *response_model*.

        Raises:
            The last provider's exception when **every** candidate provider
            failed (callers' transient-retry logic then fires).
        """
        if response_model is not None:
            schema = response_model.model_json_schema()
            system_prompt = (
                f"{system_prompt}\n\n"
                "Respond ONLY with a single valid JSON object that strictly matches "
                "the following JSON Schema. Output raw JSON — no markdown fences, "
                f"no explanations.\n\n{json.dumps(schema, indent=2)}"
            )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ]

        cands = self._candidates(model)
        last_exc: Optional[BaseException] = None
        deadline = time.monotonic() + _MAX_FAILOVER_WAIT
        # providers whose reply failed to parse into response_model: out for
        # the rest of this call — resending the identical prompt returns the
        # same unparseable reply (2026-10-19: one Stage-5 call re-sent ~30
        # times in 150 s windows on the v7 qwen run)
        unparsed: set[str] = set()

        def _parse_failure(exc: BaseException) -> bool:
            try:
                import pydantic
            except ImportError:
                return False
            return isinstance(exc, pydantic.ValidationError)

        def _others_unavailable(provider: "_Provider") -> bool:
            """True when every OTHER candidate is cooling down or disabled.

            Live breaker state (not the static roster): a provider hit by a
            402/429-regime is disabled for hours, so the roster may list
            three candidates while only one lane actually serves traffic.
            In that state a full per-model rate gate MUST queue (blocking)
            — a _GateBusy skip would have nowhere to spill and the loop
            would burn the caller's wall budget in "all providers
            unavailable" spins (measured 2026-09-13 evening, qwen
            unorouter free tier after cerebras credit exhaustion).
            """
            for other in cands:
                if other is provider:
                    continue
                if other.cooldown_remaining() <= 0:
                    return False
            return True

        def _attempt(provider: "_Provider", provider_model: str,
                     max_tokens_override: Optional[int] = None):
            """One request on one provider; raises on failure.

            Sends on rate-gated providers (NVIDIA: 40 req/min hard cap) only
            after the sliding window admits them; stream-only models (NIM
            deepseek-v4-flash-0731 buffers indefinitely without SSE) are
            read via stream=True. Per-model gates (Cerebras) are
            NON-BLOCKING in the failover loop — a full window raises
            _GateBusy so the call instantly spills to the next provider
            instead of queueing at the 4 req/min wall (user directive
            2026-09-13: cerebras first at max rate, never a queue).
            ``max_tokens_override`` serves the OpenRouter afford-retry
            (402 "can only afford N" -> one immediate resend at cap N).
            """
            provider.rate_gate_acquire(
                provider_model,
                # NON-BLOCKING per-model gates (cerebras RPM walls; unorouter
                # 1/min free tiers): a full window raises _GateBusy so the
                # call instantly spills to the next provider instead of
                # queueing (user directive 2026-09-13: first-priority lanes
                # run at max allowed rate, never a queue). The NVIDIA
                # provider-WIDE gate (when present) stays blocking — NIM
                # queueing is the intended backpressure. LAST-LANE gates
                # (unorouter free tiers, 2026-09-13 evening) BLOCK: when
                # every other candidate is cooling down or disabled, a
                # _GateBusy skip cannot spill anywhere — the loop would
                # spin through "all providers unavailable" and the caller
                # wall budget dies before the 1/min window cools. Queueing
                # the send (up to ~65 s) is the only forward-progress path.
                non_blocking=(
                    provider_model in provider.model_rate_gates
                    and not _others_unavailable(provider)
                ),
            )
            _check_abort()
            kwargs = _provider_kwargs(provider, provider_model,
                                      temperature, timeout)
            if max_tokens_override is not None:
                kwargs["max_tokens"] = max_tokens_override
            if provider_model in provider.stream_models:
                stream = provider.client().chat.completions.create(
                    model=provider_model,
                    messages=messages,
                    stream=True,
                    **kwargs,
                )
                chunks: list[str] = []
                for event in stream:
                    if event.choices and event.choices[0].delta \
                            and event.choices[0].delta.content:
                        chunks.append(event.choices[0].delta.content)
                content = "".join(chunks)
                if not content:
                    # Empty completion under load; treated as transient so
                    # failover/retry logic fires.
                    import openai
                    raise openai.APIConnectionError(
                        message=(f"empty stream from model {provider_model} "
                                 f"(provider {provider.name} returned no content)"),
                        request=None)
                return content
            response = provider.client().chat.completions.create(
                model=provider_model,
                messages=messages,
                **kwargs,
            )
            if not getattr(response, "choices", None):
                # Empty completion under load; treated as transient so
                # failover/retry logic fires.
                import openai
                raise openai.APIConnectionError(
                    message=(f"empty choices from model {provider_model} "
                             f"(provider {provider.name} returned no completion)"),
                    request=None)
            content = response.choices[0].message.content
            if not content:
                # 200-with-empty-content (observed on Cerebras qwen-3.8
                # under TPM pressure): transient, retryable — must NOT
                # flow into _strip_json_fences/pydantic (opaque json_type
                # crash) or the caller's text path as None.
                import openai
                raise openai.APIConnectionError(
                    message=(f"empty content from model {provider_model} "
                             f"(provider {provider.name} returned 200 with "
                             f"no content)"),
                    request=None)
            return content

        # Deadline-bounded failover loop. Non-blocking slot acquisition first
        # (a saturated provider is skipped so the call lands elsewhere); when
        # every candidate is in cooldown the loop WAITS for the earliest
        # recovery instead of failing fast (the FAU Retry-After-60 regime),
        # and when all providers are merely saturated it blocks on the least
        # utilized one. The call surfaces to the caller's retry logic only
        # after the wait budget is exhausted.
        while True:
            _check_abort()
            cooldowns: list[float] = []
            saturated = False
            attempted = False
            for provider in self._pick_order(cands, model):
                if provider.name in unparsed:
                    continue
                rem = provider.cooldown_remaining()
                if rem > 0:
                    cooldowns.append(rem)
                    with provider._lock:
                        provider.stats["skipped_cooldown"] += 1
                    continue
                provider_model = self.resolve_for(provider, model)
                if provider_model is None:
                    continue
                if not provider.try_enter():
                    saturated = True
                    continue  # saturated; another provider serves this call
                attempted = True
                try:
                    content = _attempt(provider, provider_model)
                    if response_model is not None:
                        parsed = _parse_structured(response_model, content)
                        provider.record_success()
                        return parsed
                    provider.record_success()
                    return content
                except _GateBusy:
                    # Cerebras per-model RPM window full: NOT a failure —
                    # fail over instantly, no breaker penalty, no streak
                    # (the provider stays healthy; the next batch fires
                    # when the window cools). If every OTHER provider also
                    # fails, the loop's not-attempted/all-cooled logic
                    # handles the wait.
                    provider.record_gate_skip(provider_model)
                except Exception as exc:  # noqa: BLE001 — fail over
                    _check_abort()   # closed by a cancel: not a failure
                    afford = (_openrouter_afford_tokens(exc)
                             if provider.name == "openrouter" else None)
                    if afford is not None:
                        # OpenRouter 402 afford-retry (qwen fallback lane):
                        # the 402 body self-reports the affordable cap; ONE
                        # immediate resend at that cap (provider+model are
                        # still held — semaphore not released) keeps the
                        # lane alive as the credit balance shrinks. Failure
                        # of the resend falls through to record_failure.
                        try:
                            content = _attempt(
                                provider, provider_model,
                                max_tokens_override=afford,
                            )
                            if response_model is not None:
                                parsed = _parse_structured(response_model, content)
                                provider.record_success()
                                return parsed
                            provider.record_success()
                            return content
                        except Exception:  # noqa: BLE001 — fall through
                            pass
                    provider.record_failure(exc, provider_model)
                    last_exc = exc
                    if _parse_failure(exc):
                        unparsed.add(provider.name)
                finally:
                    provider.exit()

            if unparsed and all(p.name in unparsed for p in cands):
                break        # every serving provider answered unparseably
            now = time.monotonic()
            if now >= deadline:
                break
            if cooldowns:
                # All serving candidates are cooling down (or the failed ones
                # are): wait for the earliest recovery — but when another
                # provider is merely saturated, poll briefly instead so a
                # freed slot is picked up immediately. Permanently disabled
                # (500-outage) providers report inf and are never waited on.
                finite = [c for c in cooldowns if c != float("inf")]
                if finite:
                    wait = min(finite) + 0.05 if not saturated else 1.0
                    time.sleep(min(wait, deadline - now))
                    continue
                if not saturated:
                    # Only permanently-disabled candidates remain: no provider
                    # to switch to — surface to the caller now.
                    break
                time.sleep(min(1.0, deadline - now))
                continue
            if not attempted:
                # No cooldown but every provider is saturated: block on the
                # least-utilized one for guaranteed forward progress. (A
                # provider disabled mid-call by a concurrent 500 is skipped —
                # it no longer resolves the model.)
                provider = next((p for p in self._pick_order(cands, model)
                                  if p.name not in unparsed
                                  and self.resolve_for(p, model) is not None),
                                None)
                provider_model = None if provider is None \
                    else self.resolve_for(provider, model)
                if provider_model is None:
                    break
                provider.enter()
                try:
                    content = _attempt(provider, provider_model)
                    if response_model is not None:
                        parsed = _parse_structured(response_model, content)
                        provider.record_success()
                        return parsed
                    provider.record_success()
                    return content
                except _GateBusy:
                    # per-model RPM window full (see above): skip, no
                    # breaker penalty; the loop retries after a settle.
                    provider.record_gate_skip(provider_model)
                except Exception as exc:  # noqa: BLE001 — fail over
                    _check_abort()   # closed by a cancel: not a failure
                    provider.record_failure(exc, provider_model)
                    last_exc = exc
                    if _parse_failure(exc):
                        unparsed.add(provider.name)
                finally:
                    provider.exit()
                continue
            # Attempted everywhere, all failed, no cooldowns active: brief
            # settle before the next round (streak breaker will cool offenders).
            time.sleep(min(1.0, max(deadline - now, 0.05)))

        if last_exc is not None:
            raise last_exc
        import openai
        raise openai.APIConnectionError(
            message=f"all providers unavailable for {model!r} (cooldowns active)",
            request=None)


def main():
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    api = FauLlmApi()
    response = api.chat_completions_api(
        model=api.gptoss,
        system_prompt="You are a helpful assistant.",
        user_prompt="",
    )
    print(response)
    print(json.dumps(api.provider_stats(), indent=2))


if __name__ == "__main__":
    main()

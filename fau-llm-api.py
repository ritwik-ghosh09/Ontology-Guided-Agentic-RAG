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

# TypeVar so chat_completions_api can return a typed pydantic object
T = TypeVar("T", bound=BaseModel)


class StructuredResponse(BaseModel):
    """Base class for structured LLM replies.

    Subclass it, add your fields and pass it
    as response_model to chat_completions_api.
    """


# --------------------------------------------------------------------------- #
# Multi-provider fallback
# --------------------------------------------------------------------------- #
# If the FAU gateway fails or is overloaded, the call goes to the next
# provider that serves the model. Each provider has a circuit breaker: rate
# limits and errors put it on cooldown, and permanent errors disable it.
# Settings: LLM_PROVIDERS=fau,nvidia,... (default: all
# with a key), LLM_FAILOVER=0 for the FAU gateway only

_RETRY_AFTER_PROVIDER_SWITCH = 120.0  # Retry-After > 2 min: switch provider
_COOLDOWN_429_CAP = 480.0              # quarantine if the midnight flag is off
_COOLDOWN_STREAK = 60.0               # cooldown after consecutive 5xx/timeouts
_STREAK_THRESHOLD = 6
_DISABLE_HOURS = 6.0                  # 401/403 credit/permission blocks
_CLIENT_TIMEOUT = 300.0               # client-level safety net (per-call wins)
_NVIDIA_DEFAULT_MAX_TOKENS = 3000     # NIM endpoints hang without max_tokens
_MAX_FAILOVER_WAIT = 150.0            # max cooldown wait in one call (s)

# these models always try the FAU gateway first
_FAU_FIRST_MODELS = {
    "openai/gpt-oss-120b",
    "deepseek-ai/DeepSeek-V4-Flash-0731",
}

# these models always try Cerebras first; if its
# credit is used up, the other providers take over
_CEREBRAS_FIRST_MODELS = {
    "gpt-oss-120b",
    "qwen-3.8-27b",
}

# after Cerebras, the qwen model tries the free
# unorouter tier before any other provider
_STRICT_ORDER_AFTER_CEREBRAS: dict[str, list[str]] = {
    "qwen-3.8-27b": ["unorouter"],
}

# 429 without Retry-After: skip that provider until the next UTC midnight
_429_NO_RETRY_AFTER_QUARANTINE_UNTIL_MIDNIGHT = True

# NVIDIA NIM allows 40 requests per minute; a
# sliding window makes callers wait when it is full
NVIDIA_RPM_LIMIT = 40
NVIDIA_RATE_WINDOW = 60.0             # seconds
_RATE_WINDOW_EPSILON = 0.05           # small extra wait for clock jitter

# Cerebras free-tier limits per model (one key, different
# limits per model), kept a bit below the real limits
CEREBRAS_RATE_GATES = {               # model id -> (limit, window_s)
    "gpt-oss-120b": (4, 60.0),        # limit is 5 RPM, stay one below
    "qwen-3.8-27b": (300, 60.0),      # limit is 450 RPM, leave room for bursts
}
# Cerebras 429s come with Retry-After 59 s, the normal cooldown handles them


class _GateBusy(Exception):
    """A per-model rate gate is full (non-blocking mode).

    Not a provider error: the caller just moves on to the next provider.
    """


class _SlidingWindowRateGate:
    """Thread-safe sliding-window limiter:
    at most limit sends per window seconds.

    acquire() blocks until a slot is free.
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
        """Take a slot if one is free, else return False (does not block)."""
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
    """The caller cancelled this call (UI Stop), so no more requests are sent.

    It is a BaseException so the failover code does not catch it.
    """


# abort check per thread, set by the caller around one call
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
        # logical model (FAU id) -> provider model ids, in order of preference
        self.models = models
        self.extra_headers = extra_headers or {}
        self.force_max_tokens = force_max_tokens
        # optional rate limit for the whole
        # provider (NVIDIA: 40 requests / 60 s)
        self.rate_gate = (_SlidingWindowRateGate(*rate_limit)
                          if rate_limit else None)
        # models that only answer with SSE streaming
        self.stream_models = stream_models or set()
        # rate gates per model (Cerebras has different limits per model)
        self.model_rate_gates = {
            m: _SlidingWindowRateGate(*lim)
            for m, lim in (model_rate_gates or {}).items()
        }
        # max_tokens cap per model; OpenRouter rejects a
        # request when max_tokens is more than the credit left
        self.model_max_tokens = dict(model_max_tokens or {})

        self._client: Optional[OpenAI] = None
        self._client_lock = threading.Lock()
        self._sem = threading.Semaphore(self.max_concurrent)
        self._lock = threading.Lock()
        self.in_flight = 0
        self.cooldown_until = 0.0          # monotonic
        self.cooldown_reason = ""
        self.consecutive_failures = 0
        # disabled for good (after an HTTP 500 outage)
        self.disabled = False
        self.disabled_models: set[str] = set()        # permanent (404)
        self.model_cooldown: dict[str, float] = {}    # model -> monotonic expiry
        self.stats = {"calls": 0, "ok": 0, "transient": 0, "hard": 0,
                      "cooldowns": 0, "skipped_cooldown": 0}

    # -- client --
    def client(self) -> OpenAI:
        with self._client_lock:
            if self._client is None:
                self._client = OpenAI(
                    api_key=self.api_key,
                    base_url=self.base_url,
                    timeout=_CLIENT_TIMEOUT,
                    max_retries=0,  # no SDK retries, failover retries
                    default_headers=self.extra_headers or None,
                )
            return self._client

    # -- capacity --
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
        """Pass the rate gates before sending (does nothing if there are none).

        The provider gate (NVIDIA) always blocks. Per-model gates (Cerebras)
        raise _GateBusy when non_blocking is set and the window is full.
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

    # -- circuit breaker --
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
        """Sort the failure into a type and update the breaker.

        Rate limits and transient errors set a cooldown. Credit, auth,
        unknown model and 500 errors disable the provider or the model.
        """
        import openai

        with self._lock:
            self.stats["calls"] += 1
        msg = str(exc).lower()
        status = getattr(exc, "status_code", None)

        # the model echoed the schema instead of an answer:
        # fail over, but it is not a provider error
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
                # free daily quota used up: only the free
                # models are blocked until midnight UTC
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
                        # Retry-After over 2 min: cool down for the full
                        # time, the call moves to the next provider
                        self.cooldown(retry_after,
                                      f"429 Retry-After={retry_after} > "
                                      f"{_RETRY_AFTER_PROVIDER_SWITCH:.0f}s — "
                                      "full-window cooldown, next provider")
                else:
                    # 429 without Retry-After: block this
                    # provider until the next UTC midnight
                    self.cooldown(
                        _429_no_retry_after_seconds(),
                        "429 without Retry-After — provider quarantined "
                        "until 00:00 UTC (no re-attempt)",
                    )
            return

        if status == 402:
            if "in_flight" in msg or "in-flight" in msg:
                # OpenRouter in-flight budget: settles
                # in seconds, so only a short cooldown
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
            # unorouter 403 "model busy" means
            # overloaded, not forbidden: short cooldown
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

        # 404 unknown model, 410 model retired:
        # disable the model on this provider
        if isinstance(exc, openai.NotFoundError) or status in (404, 410):
            self.disabled_models.add(model)
            logger.warning("provider %s: model %s not found or retired (%s) — "
                           "disabled there", self.name, model, status or 404)
            with self._lock:
                self.stats["hard"] += 1
            return

        # 5xx, timeouts, connection errors and empty replies are transient,
        # but a 500 disables the provider for good. The empty-reply errors
        # raised by this module and timeouts stay transient.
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

    # -- model resolution --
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
    # unorouter free-tier 429s have no Retry-After header, the wait is in the
    # body ("retry in 60s"). Parse it so the provider gets a normal cooldown.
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
    """Build every provider that has a key, FAU first.

    Model maps are keyed by the FAU model id and
    list the candidates in order of preference.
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
        # FAU gateway: every FAU model id serves itself
        fau_models = {
            "RedHatAI/gemma-4-31B-it-FP8-block": ["RedHatAI/gemma-4-31B-it-FP8-block"],
            "mistralai/Mistral-Medium-3.5-128B": ["mistralai/Mistral-Medium-3.5-128B"],
            "MiniMaxAI/MiniMax-M3-MXFP8": ["MiniMaxAI/MiniMax-M3-MXFP8"],
            "gpt-oss-120b": ["gpt-oss-120b"],
            # the FAU id is now the -0731 version
            "deepseek-ai/DeepSeek-V4-Flash-0731": [
                "deepseek-ai/DeepSeek-V4-Flash-0731",
            ],
            # fast model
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
            # NIM allows 40 requests per minute (sliding window gate). At
            # most 20 requests are in flight at once, more cause 429s.
            max_concurrent=20,
            models={
                "deepseek-ai/DeepSeek-V4-Flash-0731": [
                    # serves only with SSE streaming (non-stream requests hang)
                    "deepseek-ai/deepseek-v4-flash-0731",
                    # Verified fallback if flash-0731 is pulled from catalog.
                    "deepseek-ai/deepseek-v4-pro-0813",
                ],
                # NIM gpt-oss-120b needs temperature=1.0
                # and max_tokens (see _provider_kwargs)
                "gpt-oss-120b": ["openai/gpt-oss-120b"],
                "MiniMaxAI/MiniMax-M3-MXFP8": ["minimaxai/minimax-m3"],
                # fast lane: the NIM fallback is gpt-oss-120b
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
                # free model first (50 requests a day), then the paid versions
                "deepseek-ai/DeepSeek-V4-Flash-0731": [
                    "nvidia/nemotron-3-ultra-550b-a55b:free",
                    "deepseek/deepseek-v4-flash",
                    "minimax/minimax-m3:free",
                ],
                "gpt-oss-120b": [
                    "openai/gpt-oss-120b",
                    "minimax/minimax-m3:free",
                ],
                # qwen fallback lane: Cerebras goes first; when its
                # credit is gone, this paid lane keeps qwen working
                "qwen-3.8-27b": ["qwen/qwen3.8-27b"],
                "RedHatAI/Mistral-Small-3.2-24B-Instruct-2506-FP8": [
                    "mistralai/mistral-small-3.2-24b-instruct",
                ],
            },
            # OpenRouter checks max_tokens against the
            # credit left, so cap the qwen lane at 1500
            model_max_tokens={"qwen/qwen3.8-27b": 1500},
        ))

    # ORCAROUTER: OpenAI-compatible router
    # (ORCAROUTER_API_KEY); free models have "free" in their id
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

    # CEREBRAS: OpenAI-compatible endpoint (CEREBRAS_API_KEY), free tier.
    # Every 429 has Retry-After 59, the normal cooldown handles it.
    # max_completion_tokens must be set, otherwise every call
    # is charged the full default budget. Rate gates are per
    # model (one key, two models with different limits).
    cb_key = os.getenv("CEREBRAS_API_KEY", "")
    if cb_key and want("cerebras"):
        providers.append(_Provider(
            name="cerebras", base_url="https://api.cerebras.ai/v1",
            # priority -1: Cerebras is sorted before FAU
            api_key=cb_key, priority=-1, max_concurrent=8,
            models={
                # logical FAU id -> Cerebras id (serves itself)
                "gpt-oss-120b": ["gpt-oss-120b"],
                # qwen-3.8-27b is a Cerebras model (its id serves itself)
                "qwen-3.8-27b": ["qwen-3.8-27b"],
            },
            force_max_tokens=True,   # TPM budget: cap completions (see above)
            model_rate_gates=CEREBRAS_RATE_GATES,
        ))

    # UNOROUTER: OpenAI-compatible router
    # (UNOROUTER_API_KEY); free models end with ":free"
    uno_key = os.getenv("UNOROUTER_API_KEY", "")
    if uno_key and want("unorouter"):
        providers.append(_Provider(
            name="unorouter", base_url="https://api.unorouter.com/v1",
            api_key=uno_key, priority=3, max_concurrent=8,
            models={
                "glm-5.3:free": ["glm-5.3:free"],
                # streams reasoning tokens and hangs without stream=True
                "glm-5.3-thinking:free": ["glm-5.3-thinking:free"],
                # qwen lane: free model only, so a
                # busy window never spends credit
                "qwen-3.8-27b": [
                    "qwen3.8-27b:free",
                ],
                # deepseek fallback: FAU goes first; if FAU fails
                # these take over (paid id first, then the free tier)
                "deepseek-ai/DeepSeek-V4-Flash-0731": [
                    "deepseek-v4-flash-0731",
                    "deepseek-v4-flash:free",
                ],
            },
            stream_models={"glm-5.3-thinking:free"},
            # free-tier gate: 1 request per 65 s, non-blocking
            # (a full window moves on to the next provider)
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
        # NIM hangs without max_tokens, and Cerebras
        # charges the full default budget without a cap
        kwargs["max_tokens"] = _NVIDIA_DEFAULT_MAX_TOKENS
    if model in provider.model_max_tokens:
        # a per-model cap wins (OpenRouter rejects
        # a max_tokens above the credit left)
        kwargs["max_tokens"] = provider.model_max_tokens[model]
    if "gpt-oss" in model.lower() and provider.name == "nvidia":
        # NIM gpt-oss-120b hangs with any other temperature
        kwargs["temperature"] = 1.0
    if provider.name == "cerebras" and "qwen" in model.lower():
        # Cerebras qwen-3.8-27b is a reasoning model: with
        # reasoning on, it can spend all of max_tokens on hidden
        # reasoning and return empty content, so turn reasoning off
        kwargs["extra_body"] = {"reasoning_effort": "none"}
    return kwargs


def _strip_json_fences(content: str) -> str:
    """Get the JSON object out of a reply
    with markdown fences or extra text."""
    if not content:
        # empty reply: raise a transient error so the failover can retry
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
# Tolerant parsing of structured replies
# Some models return almost valid JSON (cut off, wrapped in text, trailing
# commas, wrong quotes). The helpers below try to repair it before giving up.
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
    """Parse a reply that was cut off: close the open string
    and brackets, or cut back to the last complete element."""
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
        # cut inside a list item: drop it and keep the rest
        attempts = attempts[1:] + attempts[:1]
    for a in attempts:
        try:
            return json.loads(_fix_syntax(a))
        except ValueError:
            continue
    return None


def _loads_lenient(s: str):
    """Parse a JSON value from s (strict, fixed
    syntax, Python literal or truncated), or None."""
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
    # every complete object or array, longest first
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
    """Turn {"3": {"score": 4}} or {"3": 4} into a list of item objects."""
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
    """Map a parsed JSON value onto the model's fields
    (names, wrappers, bare lists or scalars, types)."""
    fields = model.model_fields
    if not isinstance(obj, dict):
        lists = [n for n, f in fields.items()
                 if _typing.get_origin(_unwrap_optional(f.annotation)) in (list, tuple, set)]
        required = [n for n, f in fields.items() if f.is_required()]
        if isinstance(obj, list) and len(lists) == 1:
            obj = {lists[0]: obj}                       # bare list -> list field
        elif not isinstance(obj, list) and len(required) == 1:
            obj = {required[0]: obj}                    # bare scalar -> the field
        else:
            return obj
    by_norm = {_norm_key(n): n for n in fields}
    for n, f in fields.items():
        if f.alias:
            by_norm.setdefault(_norm_key(f.alias), n)
    if not (set(map(_norm_key, obj)) & set(by_norm)):
        # wrapper object like {"result": {...}}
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
            continue                                   # null -> field default
        out[name] = v
    return out


def _parse_structured(response_model, content: str):
    """Parse the reply into response_model as tolerantly as possible.

    Raises the strict ValidationError if nothing works.
    """
    if not content:
        raise ValueError("empty completion from provider (content=None) — transient")
    from pydantic import ValidationError

    text = _clean_reply(content)
    names = set(response_model.model_fields)
    names |= {f.alias for f in response_model.model_fields.values() if f.alias}
    cands = _json_candidates(text)
    # 1) strict, but only for an object that names a field of the model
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
    # 2) lenient: repair the syntax and map the fields;
    # the candidate that fills the most fields wins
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
    # strict path, raises if nothing fits
    return response_model.model_validate_json(_strip_json_fences(content))


def _openrouter_afford_tokens(exc: BaseException) -> Optional[int]:
    """Parse "can only afford N" from an
    OpenRouter 402 error, or return None."""
    import re as _re

    m = _re.search(r"can only afford (\d+)", str(exc))
    if m:
        n = int(m.group(1))
        if n >= 16:   # below ~16 tokens the account is effectively empty
            return n
    return None


class FauLlmApi:
    def __init__(self):
        # providers: the FAU gateway first, then the fallbacks
        self.providers = _default_providers()
        if not self.providers:
            raise RuntimeError("No LLM provider configured (missing API keys?)")

        # primary client kept for old code (the FAU provider)
        self.client = self.providers[0].client()

        # model ids are FAU gateway ids, also used
        # as logical names for the other providers
        self._rr_call = 0   # per-call rotation for _pick_order (spread)
        # pinned models (UI choice): logical
        # id -> provider, no failover for them
        self.pins: dict[str, str] = {}
        # revoked: Kimi-K2.6, Nemotron-3-Ultra-550B-A55B-NVFP4,
        # Qwen3.6-35B-A3B-FP8
        self.gemma4     = "RedHatAI/gemma-4-31B-it-FP8-block"         # 31B  1x H100 (MoE)
        self.mistral    = "mistralai/Mistral-Medium-3.5-128B"          # 128B 4x H100
        self.minimax    = "MiniMaxAI/MiniMax-M3-MXFP8"                # 440B 8x RTX Pro 6000 BSE (MoE)
        self.gptoss     = "gpt-oss-120b"                       # 120B 2x H100  (MoE)
        self.deepseekv4 = "deepseek-ai/DeepSeek-V4-Flash-0731"      # 284B 4x H100  (MoE)
        self.nemotron = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free"
        self.nemotron_ultra = "nvidia/nemotron-3-ultra-550b-a55b:free"  # 550B-A55B frontier reasoning (OpenRouter free)
        # Cerebras free-tier model (fast, 450 RPM)
        self.qwen38 = "qwen-3.8-27b"

    # -- provider introspection --
    def provider_stats(self) -> dict:
        """Per-provider health/usage snapshot (persisted by LLM stages)."""
        return {p.name: p.snapshot() for p in self.providers}

    # -- dynamic model registration (UI model choice) --
    def _provider_by_name(self, name: str) -> Optional[_Provider]:
        for p in self.providers:
            if p.name == name:
                return p
        return None

    def list_provider_models(self, provider: str) -> list[str]:
        """Return the live /v1/models of one provider (sorted)."""
        p = self._provider_by_name(provider)
        if p is None:
            return []
        try:
            # short timeout so a hanging gateway
            # does not block the server start
            r = p.client().models.list(timeout=20.0)
            return sorted(m.id for m in r.data)
        except Exception as exc:  # noqa: BLE001
            logger.warning("%s model list failed: %s", provider, exc)
            return []

    def register_model(self, logical_model: str, provider: str,
                       provider_model: Optional[str] = None,
                       validate: bool = True) -> bool:
        """Add or refresh a model mapping at runtime (UI choice).

        With validate=True the id must be in the provider's live model list.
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
        """Like provider.resolve, but a pinned
        model only resolves on its own provider."""
        pin = self.pins.get(model)
        if pin is None:
            return provider.resolve(model)
        if provider.name != pin:
            return None
        return model if provider.resolve(model) == model else None

    def close_clients(self) -> None:
        """Close all HTTP clients (UI Stop); the next call opens new ones."""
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

    # -- live model catalogs (UI model choice) --
    def list_fau_models(self) -> list[str]:
        """Return the live FAU gateway /v1/models (sorted)."""
        p = self._provider_by_name("fau")
        return self.list_provider_models("fau") if p else []

    @staticmethod
    def list_nvidia_free_models(api_key: Optional[str] = None) -> list[dict]:
        """Return the free NVIDIA NIM models.

        Merges the live API model list with the
        build.nvidia.com catalog page (names and free status).
        """
        import re as _re
        import urllib.request

        key = api_key or os.getenv("NVIDIA_API_KEY", "")
        # ---- 1) live API model list ----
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

        # ---- 2) build.nvidia.com catalog page (names and free status) ----
        # The filtered URL gets a bot check, but the
        # unfiltered /models page has the full catalog.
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

        # publisher prefixes from the org/model ids
        # (the page only has the bare model name)
        api_by_bare = {}
        for aid in api_ids:
            if "/" in aid:
                api_by_bare[aid.split("/", 1)[1]] = aid

        out: dict[str, dict] = {}
        # skip non-chat services (embeddings, safety, ...)
        _EXCL = ("embed", "nemoretriever", "nvclip", "safety", "guard",
                 "translate", "detector", "vila", "neva", "deplot", "kosmos",
                 "fuyu", "ocr", "parse", "clip", "riva", "cosmos",
                 "diffusion", "voicechat", "vlm", "calibration",
                 "synthetic", "speaker")
        if meta and api_ids:
            # keep the models that are on both lists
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
        """Order the providers for one call.

        Usually the least busy provider comes first and the start rotates
        per call. Cerebras-first and FAU-first models skip the rotation.
        """
        order = sorted(cands, key=lambda p: (p.utilization(), p.priority))
        if model in _CEREBRAS_FIRST_MODELS:
            # Cerebras-first: Cerebras strictly first,
            # then the others by load and priority
            cb = [p for p in order if p.name == "cerebras"]
            rest = [p for p in order if p.name != "cerebras"]
            if model in _STRICT_ORDER_AFTER_CEREBRAS:
                # then the free unorouter qwen, then the rest by priority
                second = [p for p in rest
                          if p.name in _STRICT_ORDER_AFTER_CEREBRAS[model]]
                others = [p for p in rest
                          if p.name not in _STRICT_ORDER_AFTER_CEREBRAS[model]]
                return cb + second + others
            return cb + rest
        if model in _FAU_FIRST_MODELS:
            # FAU-first: FAU strictly first, then
            # the others by load and priority
            fau = [p for p in order if p.name == "fau"]
            rest = [p for p in order if p.name != "fau"]
            return fau + rest
        if len(order) > 1:
            # round robin of the first provider per call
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
        """Send a chat completion with multi-provider failover.

        Returns the text, or a response_model instance if response_model
        is given. Raises the last error only if every provider failed.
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
        # providers whose reply could not be parsed
        # are skipped for the rest of this call
        unparsed: set[str] = set()

        def _parse_failure(exc: BaseException) -> bool:
            try:
                import pydantic
            except ImportError:
                return False
            return isinstance(exc, pydantic.ValidationError)

        def _others_unavailable(provider: "_Provider") -> bool:
            """True when every other provider is cooling down or disabled.

            Then a full rate gate has to wait instead of skipping.
            """
            for other in cands:
                if other is provider:
                    continue
                if other.cooldown_remaining() <= 0:
                    return False
            return True

        def _attempt(provider: "_Provider", provider_model: str,
                     max_tokens_override: Optional[int] = None):
            """Send one request to one provider; raises on failure."""
            provider.rate_gate_acquire(
                provider_model,
                # per-model gates do not block, a full window
                # moves on to the next provider. They do
                # block when no other provider is available.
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
                    # empty reply under load, treated as transient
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
                # empty reply under load, treated as transient
                import openai
                raise openai.APIConnectionError(
                    message=(f"empty choices from model {provider_model} "
                             f"(provider {provider.name} returned no completion)"),
                    request=None)
            content = response.choices[0].message.content
            if not content:
                # 200 with empty content: transient,
                # retry instead of passing None on
                import openai
                raise openai.APIConnectionError(
                    message=(f"empty content from model {provider_model} "
                             f"(provider {provider.name} returned 200 with "
                             f"no content)"),
                    request=None)
            return content

        # failover loop with a deadline: skip busy providers, and wait
        # for the earliest cooldown if all of them are cooling down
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
                    # per-model window full: not a
                    # failure, move on without a penalty
                    provider.record_gate_skip(provider_model)
                except Exception as exc:  # noqa: BLE001 — fail over
                    _check_abort()   # closed by a cancel: not a failure
                    afford = (_openrouter_afford_tokens(exc)
                             if provider.name == "openrouter" else None)
                    if afford is not None:
                        # OpenRouter 402: resend once
                        # with the affordable max_tokens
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
                # all candidates are cooling down: wait for the
                # earliest one (poll if another one is only busy)
                finite = [c for c in cooldowns if c != float("inf")]
                if finite:
                    wait = min(finite) + 0.05 if not saturated else 1.0
                    time.sleep(min(wait, deadline - now))
                    continue
                if not saturated:
                    # only disabled providers are left: give up
                    break
                time.sleep(min(1.0, deadline - now))
                continue
            if not attempted:
                # no cooldown but all providers are
                # busy: wait on the least busy one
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
                    # per-model window full: skip without a penalty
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
            # every provider failed and none is cooling
            # down: short pause before the next round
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

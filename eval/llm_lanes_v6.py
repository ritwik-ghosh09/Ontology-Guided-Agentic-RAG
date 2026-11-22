"""LLM lanes for building the v6 evaluation sets (Evaluation.md §V6.7).

The lanes only WRITE (draft and redraft questions); solving and grading are
done by the reviewing model outside these lanes (Evaluation.md §V6.6).

Groq ``qwen/qwen3.8-27b`` on every configured key ``GROQ_API_KEY1..N``
(four since 2026-10-15). Each key is one lane with the account limits enforced
client-side: 30 requests / min, 8,000 tokens / min, 1,000 requests / day,
200,000 tokens / day (plus Groq's undocumented ~1,000 output tokens / min,
learned from 429 bodies). Among the Groq lanes calls go to the least usage
(tokens sent today / daily budget), then the least busy one (in flight /
capacity) — never round robin.

QwenCloud ``qwen3.8-flash`` (``QWENCLOUD_API_KEY``): a free one-time quota of
1M tokens, metered in ``eval/_llm_usage_v6.json``; the lane stops at
``QWENCLOUD_TOKEN_CAP``. With ``QWENCLOUD_FIRST`` (2026-10-15: use up the
remaining one-time quota) it is tried before the Groq lanes and Groq takes
the overflow; otherwise it is the fallback when every Groq lane stays busy
for ``GROQ_BUSY_PATIENCE_S`` or all are exhausted for the day.

AcademicCloud ``glm-5.3-flash`` (was ``qwen3.8-27b``; user, 2026-10-15) (``ACADEMICCLOUD_BASE_URL`` /
``ACADEMICCLOUD_API_KEY``, 2026-10-15). Since 2026-10-16 (user) GLM is tried
first (``ACADEMIC_GLM_FIRST``); while GLM is paused as too slow, Groq serves,
and only when every Groq key is exhausted for the day AND QwenCloud has
reached its token cap does the lane serve ``qwen3.8-27b``. Its limits are enforced client-side — 10 requests / min,
200 / hour, 400 / day, 3,000 / month — and the key may serve at most
``ACADEMIC_TOTAL_CAP`` = 750 requests in total (user: 500, raised to 750
on 2026-10-16); every
request sent (including failures and the 2026-10-15 model listing) counts
and is persisted in the usage file.

Daily usage per Groq key is persisted in the same file, so restarts do not
forget what was spent today (UTC day).
"""

from __future__ import annotations

import datetime as _dt
import json
import logging
import os
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import httpx

logger = logging.getLogger("llm_lanes_v6")

REPO_ROOT = Path(__file__).resolve().parent.parent
# CHAT_STATE_DIR (agents/state_dir.py) moves the ledger next to the chat's
# other runtime state, e.g. onto the Docker volume
USAGE_FILE = (Path(os.environ["CHAT_STATE_DIR"]) if os.getenv("CHAT_STATE_DIR", "").strip()
              else Path(__file__).resolve().parent) / "_llm_usage_v6.json"

GROQ_MODEL = "qwen/qwen3.8-27b"
QWENCLOUD_MODEL = "qwen3.8-flash"
# AcademicCloud model (user, 2026-10-15): glm-5.3-flash (1M context) for the
# remaining work; when a GLM request is too slow (timeout, or a reply after
# ACADEMIC_GLM_SLOW_S) the lane serves qwen3.8-27b for ACADEMIC_GLM_PAUSE_S
# (Groq is still tried first — the lane is the last resort either way)
ACADEMIC_MODEL = "glm-5.3-flash"
ACADEMIC_FALLBACK_MODEL = "qwen3.8-27b"
ACADEMIC_TIMEOUT = 300.0
ACADEMIC_GLM_SLOW_S = 240.0
ACADEMIC_GLM_PAUSE_S = 1800.0
ACADEMIC_GLM_EXTRA_OUT = 12000         # GLM reasons at length before answering

GROQ_RPM, GROQ_TPM = 30, 8_000
GROQ_RPD, GROQ_TPD = 1_000, 200_000
GROQ_CAPACITY = 2                  # in-flight calls per key (8k TPM is tight)
# Groq rejects a request outright when its EXPECTED output exceeds the
# 1,000 output-tokens/min cap ("Request too large … (OTPM): Limit 1000,
# Requested 1386" for max_tokens 2200, 2026-10-15): Groq requests ask for at
# most this many output tokens (expected ≈ 0.63 × max_tokens ≈ 980)
GROQ_MAX_OUT = 1560
# Groq's expected-output estimate varies with the key's recent window
# (1,367 and 1,098 for the same 1,560 cap, 2026-10-15): such a rejection
# cools the key and retries; the cap never drops below what an elaborate
# draft needs (~1,050–1,350 output tokens)
GROQ_MIN_OUT = 1400
GROQ_BUSY_PATIENCE_S = 120.0       # all Groq lanes busy this long -> QwenCloud
QWENCLOUD_TOKEN_CAP = 990_000      # of the 1M one-time free tokens (1 % margin)
QWENCLOUD_FIRST = True             # spend the one-time quota before Groq
GROQ_MAX_KEYS = 9                  # GROQ_API_KEY1..9, whichever are set
QWENCLOUD_CAPACITY = 4
TPM_SAFETY = 0.9                   # use 90 % of the minute budget
# Groq rejects (413) a prompt whose input alone exceeds a key's TPM; such a
# prompt skips the Groq keys up front. ~3.8 chars per token for German (the
# measured ratio — the 3-per-token reservation estimate would divert
# prompts that fit)
GROQ_CHARS_PER_TOKEN = 3.8
STREAK_THRESHOLD, STREAK_COOLDOWN = 3, 60.0
ACADEMIC_RPM, ACADEMIC_RPH, ACADEMIC_RPD = 10, 200, 400
ACADEMIC_RP_MONTH = 3000
ACADEMIC_TOTAL_CAP = 2850          # requests ever with ACADEMICCLOUD_API_KEY (500 -> 750, 2026-10-16; -> 1500 for the v7 live runs, 2026-10-19; -> 2000 for the concise v7 re-runs, 2026-10-20)
ACADEMIC_GLM_FIRST = True          # user 2026-10-16: GLM first, Groq while GLM is slow
ACADEMIC_CAPACITY = 2


def _load_env() -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv(REPO_ROOT / ".env")
    except Exception:  # noqa: BLE001
        pass


def _today() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d")


def estimate_tokens(messages: list[dict], max_tokens: int) -> int:
    """German prompt text runs ~3 chars per token; reserve max_tokens."""
    chars = sum(len(m.get("content") or "") for m in messages)
    return chars // 3 + 16 * len(messages) + max_tokens


class LaneError(Exception):
    def __init__(self, msg: str, transient: bool = True,
                 retry_after: float | None = None):
        super().__init__(msg)
        self.transient = transient
        self.retry_after = retry_after


def _parse_duration(s: str | None) -> float | None:
    """Groq reset strings: '1m26.4s', '9.96s', '2h3m'; plain seconds too."""
    if not s:
        return None
    s = s.strip()
    try:
        return float(s)
    except ValueError:
        pass
    total, found = 0.0, False
    for num, unit in re.findall(r"([\d.]+)\s*(ms|h|m|s)", s):
        found = True
        v = float(num)
        total += {"h": 3600, "m": 60, "s": 1, "ms": 0.001}[unit] * v
    return total if found else None


@dataclass
class Lane:
    name: str
    provider: str            # "groq" | "qwencloud" | "academiccloud"
    tier: int
    base_url: str
    key: str
    model: str
    capacity: int
    rpm: int | None = None
    tpm: int | None = None
    rpd: int | None = None
    tpd: int | None = None
    rph: int | None = None
    max_out: int | None = None         # per-request output cap (Groq OTPM)
    alt_model: str | None = None       # served while ``model`` is too slow
    extra_body: dict | None = None     # extra request fields (reasoning_effort)
    slow_until: float = 0.0
    in_flight: int = 0
    reserved_tokens: int = 0
    sent: int = 0
    ok: int = 0
    failed: int = 0
    streak: int = 0
    cooldown_until: float = 0.0
    tpd_out_until: float = 0.0      # provider said: daily token budget spent
    req_window: deque = field(default_factory=deque)    # request times
    tok_window: deque = field(default_factory=deque)    # (time, tokens)
    hour_window: deque = field(default_factory=deque)   # request times, 1 h

    def prune(self, now: float) -> None:
        while self.hour_window and now - self.hour_window[0] > 3600.0:
            self.hour_window.popleft()
        while self.req_window and now - self.req_window[0] > 60.0:
            self.req_window.popleft()
        while self.tok_window and now - self.tok_window[0][0] > 60.0:
            self.tok_window.popleft()

    def minute_tokens(self) -> int:
        return sum(t for _, t in self.tok_window) + self.reserved_tokens

    def next_window_free(self, now: float) -> float:
        """Seconds until the oldest minute-window entry expires."""
        cands = []
        if self.req_window:
            cands.append(60.0 - (now - self.req_window[0]))
        if self.tok_window:
            cands.append(60.0 - (now - self.tok_window[0][0]))
        return max(0.05, min(cands)) if cands else 0.25


class LaneRouter:
    """Tier 1 first (QwenCloud with ``QWENCLOUD_FIRST``, else Groq); within
    the Groq tier least usage first, then least busy."""

    def __init__(self, lanes: list[Lane]):
        self.lanes = lanes
        self._cv = threading.Condition()
        self._usage = self._read_usage()
        # a GLM pause outlives the process: every new run otherwise burns
        # its first AcademicCloud requests on GLM timing out again
        left = float(self._usage.get("academiccloud_glm_slow_until", 0)) - time.time()
        if left > 0:
            for l in lanes:
                if l.alt_model:
                    l.slow_until = time.monotonic() + left

    # ------------------------------------------------------------ usage
    def _read_usage(self) -> dict:
        try:
            return json.loads(USAGE_FILE.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return {}

    def _write_usage(self) -> None:
        tmp = USAGE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._usage, indent=1), encoding="utf-8")
        tmp.replace(USAGE_FILE)

    def _day(self, lane: Lane) -> dict:
        rec = self._usage.setdefault(lane.name, {}).setdefault(
            _today(), {"requests": 0, "tokens": 0})
        return rec

    def _qc_total(self) -> int:
        return int(self._usage.get("qwencloud_total_tokens", 0))

    def _ac_total(self) -> int:
        return int(self._usage.get("academiccloud_total_requests", 0))

    def _ac_month(self) -> int:
        return int(self._usage.get("academiccloud_month", {})
                   .get(_today()[:7], 0))

    def _qc_exhausted(self, est: int, exclude=frozenset()) -> bool:
        qc = [l for l in self.lanes if l.provider == "qwencloud"]
        return not qc or all(l.name in exclude
                             or self._qc_total() + l.reserved_tokens + est
                             > QWENCLOUD_TOKEN_CAP for l in qc)

    def usage_summary(self) -> dict:
        with self._cv:
            out = {l.name: dict(self._day(l)) for l in self.lanes}
            out["qwencloud_total_tokens"] = self._qc_total()
            out["academiccloud_total_requests"] = self._ac_total()
            return out

    # ------------------------------------------------------------ routing
    def _fits(self, lane: Lane, est: int, now: float) -> bool:
        if lane.cooldown_until > now or lane.in_flight >= lane.capacity:
            return False
        lane.prune(now)
        day = self._day(lane)
        if lane.rpm and len(lane.req_window) >= lane.rpm:
            return False
        if lane.tpm and lane.minute_tokens() + est > lane.tpm * TPM_SAFETY \
                and (lane.tok_window or lane.reserved_tokens):
            return False
        if lane.rpd and day["requests"] >= lane.rpd:
            return False
        if lane.tpd and day["tokens"] + est > lane.tpd:
            return False
        # the cap must hold with every in-flight request's reservation counted
        # (2026-10-15: four concurrent calls each passed the bare total check
        # at ~970k and the ledger ended at 1,002,158)
        if lane.provider == "qwencloud" and \
                self._qc_total() + lane.reserved_tokens + est > QWENCLOUD_TOKEN_CAP:
            return False
        if lane.provider == "academiccloud":
            if self._ac_total() >= ACADEMIC_TOTAL_CAP or \
                    self._ac_month() >= ACADEMIC_RP_MONTH:
                return False
            if lane.rph and len(lane.hour_window) >= lane.rph:
                return False
        return True

    def _exhausted_today(self, lane: Lane, est: int) -> bool:
        day = self._day(lane)
        if lane.rpd and day["requests"] >= lane.rpd:
            return True
        if lane.tpd and day["tokens"] + est > lane.tpd:
            return True
        # Groq meters TPD over a rolling 24 h window: a TPD 429 means the key
        # is spent even when our per-date ledger shows a little headroom
        if lane.tpd_out_until > time.monotonic():
            return True
        return lane.cooldown_until - time.monotonic() > 3600.0

    def acquire(self, est: int, max_wait: float = 1800.0,
                exclude: frozenset[str] = frozenset(),
                stop=None) -> Lane | None:
        """``exclude``: lanes that rejected this very request as too large.
        ``stop``: predicate; True gives up the wait (caller cancelled)."""
        deadline = time.monotonic() + max_wait
        groq_wait_start = time.monotonic()
        with self._cv:
            while True:
                if stop is not None and stop():
                    return None
                now = time.monotonic()
                if QWENCLOUD_FIRST:
                    qc = [l for l in self.lanes if l.provider == "qwencloud"
                          and l.name not in exclude and self._fits(l, est, now)]
                    if qc:
                        return self._take(qc[0], est, now)
                if ACADEMIC_GLM_FIRST:
                    glm = [l for l in self.lanes if l.provider == "academiccloud"
                           and l.alt_model and l.slow_until <= now
                           and l.name not in exclude and self._fits(l, est, now)]
                    if glm:
                        return self._take(glm[0], est, now)
                groq = [l for l in self.lanes if l.provider == "groq"
                        and l.name not in exclude]
                fits = sorted(
                    (l for l in groq if self._fits(l, est, now)),
                    key=lambda l: (self._day(l)["tokens"] / (l.tpd or 1),
                                   l.in_flight / l.capacity, l.name),
                )
                if fits:
                    return self._take(fits[0], est, now)
                all_exhausted = all(self._exhausted_today(l, est) for l in groq)
                all_exhausted = all_exhausted or not groq
                patience_over = now - groq_wait_start >= GROQ_BUSY_PATIENCE_S
                if all_exhausted or patience_over:
                    qc = [l for l in self.lanes if l.provider == "qwencloud"
                          and self._fits(l, est, now)]
                    if qc:
                        logger.info("Groq lanes %s -> QwenCloud fallback",
                                    "exhausted" if all_exhausted else
                                    f"busy {now - groq_wait_start:.0f}s")
                        return self._take(qc[0], est, now)
                # a key that rejected this request as too large is out for it
                groq_day_out = all(l.name in exclude or self._exhausted_today(l, est)
                                   for l in self.lanes if l.provider == "groq")
                if groq_day_out and self._qc_exhausted(est, exclude):
                    ac = [l for l in self.lanes if l.provider == "academiccloud"
                          and l.name not in exclude]
                    fit = [l for l in ac if self._fits(l, est, now)]
                    if fit:
                        logger.info("Groq and QwenCloud exhausted -> AcademicCloud "
                                    "(%d of %d requests used)", self._ac_total(),
                                    ACADEMIC_TOTAL_CAP)
                        return self._take(fit[0], est, now)
                    if not ac or self._ac_total() >= ACADEMIC_TOTAL_CAP or \
                            self._ac_month() >= ACADEMIC_RP_MONTH:
                        return None          # nothing left that could serve
                if now > deadline:
                    return None
                waits = [l.cooldown_until - now for l in self.lanes
                         if l.cooldown_until > now]
                waits += [l.next_window_free(now) for l in groq]
                waits.append(1.0)   # a QwenCloud slot may free up
                self._cv.wait(max(0.1, min(min(waits), 5.0)))

    def _take(self, lane: Lane, est: int, now: float) -> Lane:
        lane.in_flight += 1
        lane.reserved_tokens += est
        lane.sent += 1
        lane.req_window.append(now)
        lane.hour_window.append(now)
        day = self._day(lane)
        day["requests"] += 1
        if lane.provider == "academiccloud":       # every request counts
            # another process may have counted requests since we read the
            # ledger: count on top of the larger total so the cap holds
            disk = int(self._read_usage().get("academiccloud_total_requests", 0))
            self._usage["academiccloud_total_requests"] = \
                max(self._ac_total(), disk) + 1
            mon = self._usage.setdefault("academiccloud_month", {})
            mon[_today()[:7]] = mon.get(_today()[:7], 0) + 1
        self._write_usage()
        return lane

    def release(self, lane: Lane, est: int, used_tokens: int | None,
                error: LaneError | None, headers: dict | None = None) -> None:
        with self._cv:
            now = time.monotonic()
            lane.in_flight = max(0, lane.in_flight - 1)
            # GLM too slow -> the lane serves its fallback model for a while
            if lane.alt_model:
                used_model = (headers or {}).get("x-model-used") or \
                    getattr(error, "model", None)
                took = float((headers or {}).get("x-elapsed") or
                             getattr(error, "elapsed", 0.0) or 0.0)
                timed_out = error is not None and "Timeout" in str(error)
                # reasoning that eats the whole output budget is the same
                # failure: GLM spends too long per request to be usable
                ran_out = error is not None and "finish_reason length" in str(error)
                timed_out = timed_out or ran_out
                if used_model == lane.model and (timed_out or took > ACADEMIC_GLM_SLOW_S):
                    lane.slow_until = now + ACADEMIC_GLM_PAUSE_S
                    self._usage["academiccloud_glm_slow_until"] = \
                        time.time() + ACADEMIC_GLM_PAUSE_S
                    self._write_usage()
                    logger.warning("lane %s: %s too slow (%.0fs%s) -> %s for %.0f min",
                                   lane.name, lane.model, took,
                                   ", timeout" if timed_out else "",
                                   lane.alt_model, ACADEMIC_GLM_PAUSE_S / 60)
            lane.reserved_tokens = max(0, lane.reserved_tokens - est)
            spent = used_tokens if used_tokens is not None else (
                0 if error is not None else est)
            # Groq charges the requested tokens (prompt + max_tokens) against
            # the minute budget, so the window keeps the larger of the two
            charged = max(spent, est) if lane.provider == "groq" and \
                error is None else spent
            if charged:
                lane.tok_window.append((now, charged))
            if spent:
                self._day(lane)["tokens"] += spent
                if lane.provider == "qwencloud":
                    self._usage["qwencloud_total_tokens"] = \
                        self._qc_total() + spent
            if headers:
                rem = headers.get("x-ratelimit-remaining-tokens")
                reset = _parse_duration(headers.get("x-ratelimit-reset-tokens"))
                if rem is not None and reset is not None:
                    try:
                        if int(rem) < 1500:
                            lane.cooldown_until = max(lane.cooldown_until,
                                                      now + reset)
                    except ValueError:
                        pass
            if error is None:
                lane.ok += 1
                lane.streak = 0
            elif getattr(error, "no_penalty", False):
                # the request, not the key, was at fault (413 too large):
                # no failure count, no streak toward a cooldown
                pass
            else:
                lane.failed += 1
                if not error.transient:
                    lane.cooldown_until = now + 6 * 3600.0
                    logger.warning("lane %s disabled 6 h: %s", lane.name, error)
                elif error.retry_after is not None:
                    lane.cooldown_until = max(lane.cooldown_until,
                                              now + error.retry_after)
                    m = re.search(r"\(([A-Z]+)\): (Limit \d+, Used \d+, "
                                  r"Requested \d+)", str(error))
                    if m and m.group(1) == "TPD":
                        lane.tpd_out_until = now + error.retry_after
                    logger.warning("lane %s cooled %.0fs: %s", lane.name,
                                   error.retry_after,
                                   " ".join(m.groups()) if m else str(error)[:120])
                else:
                    lane.streak += 1
                    logger.warning("lane %s error: %s", lane.name, str(error)[:160])
                    if lane.streak >= STREAK_THRESHOLD:
                        lane.cooldown_until = now + STREAK_COOLDOWN
                        lane.streak = 0
                        logger.warning("lane %s cooled %.0fs (error streak)",
                                       lane.name, STREAK_COOLDOWN)
            self._write_usage()
            self._cv.notify_all()

    def stats(self) -> dict:
        with self._cv:
            return {l.name: {"model": l.model, "sent": l.sent, "ok": l.ok,
                             "failed": l.failed, **self._day(l)}
                    for l in self.lanes}


# --------------------------------------------------------------------------- #
# HTTP call
# --------------------------------------------------------------------------- #
_THINK_RE = re.compile(r"<think>.*?</think>", re.S)


def _post(lane: Lane, messages: list[dict], max_tokens: int,
          temperature: float, timeout: float) -> tuple[str, int | None, dict]:
    if lane.max_out:
        max_tokens = min(max_tokens, lane.max_out)
    model = lane.model
    if lane.alt_model and lane.slow_until > time.monotonic():
        model = lane.alt_model
    if lane.provider == "academiccloud":
        timeout = max(timeout, ACADEMIC_TIMEOUT)
        if model.startswith("glm"):
            max_tokens += ACADEMIC_GLM_EXTRA_OUT
    body = {"model": model, "messages": messages,
            "temperature": temperature, "max_tokens": max_tokens,
            **(lane.extra_body or {})}
    if lane.provider == "qwencloud":
        body["enable_thinking"] = False
    if lane.provider == "academiccloud":
        # qwen3.8-27b thinks by default; on long prompts the reasoning used
        # the whole max_tokens and left 'content' empty (2026-10-15: ~45 of
        # 52 requests lost that way) — the vLLM chat template switch turns
        # thinking off. glm-5.3-flash likewise (user 2026-10-19, after the
        # v7 run's GLM requests timed out at 300 s or ran out of output
        # budget while reasoning): thinking off by default for both.
        # Mistral-tokenizer models reject any chat-template parameter (400
        # "chat_template is not supported for Mistral tokenizers",
        # mistral-large-4-1t-a52b, 2026-11-12), so they get none
        if "mistral" not in model.lower():
            body["chat_template_kwargs"] = {"enable_thinking": False}
    t0 = time.monotonic()
    try:
        r = httpx.post(f"{lane.base_url}/chat/completions",
                       headers={"Authorization": f"Bearer {lane.key}"},
                       json=body, timeout=timeout)
    except httpx.HTTPError as exc:
        err = LaneError(f"{type(exc).__name__}: {exc}")
        err.model, err.elapsed = model, time.monotonic() - t0
        raise err from exc
    elapsed = time.monotonic() - t0
    try:
        headers = {k.lower(): v for k, v in r.headers.items()}
        headers["x-model-used"], headers["x-elapsed"] = model, f"{elapsed:.1f}"
        if r.status_code == 429:
            text = r.text[:400]
            wait = _parse_duration(headers.get("retry-after"))
            m = re.search(r"try again in ([\dhms.]+)", text)
            if m:
                wait = max(wait or 0.0, _parse_duration(m.group(1)) or 0.0)
            raise LaneError(f"429 {text}", retry_after=(wait or 30.0) + 1.0)
        if r.status_code in (401, 402, 403):
            raise LaneError(f"{r.status_code} {r.text[:200]}", transient=False)
        if r.status_code >= 400:
            raise LaneError(f"{r.status_code} {r.text[:200]}")
        try:
            j = r.json()
            msg = j["choices"][0]["message"]
            text = _THINK_RE.sub("", msg.get("content") or "").strip()
            usage = j.get("usage") or {}
            used = usage.get("total_tokens") or (
                (usage.get("prompt_tokens") or 0)
                + (usage.get("completion_tokens") or 0)) or None
        except Exception as exc:  # noqa: BLE001
            raise LaneError(f"bad response: {r.text[:200]}") from exc
        if not text:
            raise LaneError("empty completion (finish_reason "
                            f"{j['choices'][0].get('finish_reason')})")
    except LaneError as err:
        # the slow-model switch needs to know which model failed
        err.model, err.elapsed = model, elapsed
        raise
    return text, used, headers


class DatasetLLM:
    """Thread-safe chat facade: ``chat(system, user) -> (text, lane_name)``."""

    def __init__(self) -> None:
        _load_env()
        lanes: list[Lane] = []
        gb = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
        gb = gb.strip().strip('"').rstrip("/")
        if gb.endswith("/models"):
            gb = gb[: -len("/models")]
        groq_tier, qc_tier = (2, 1) if QWENCLOUD_FIRST else (1, 2)
        for i in range(1, GROQ_MAX_KEYS + 1):
            key = os.getenv(f"GROQ_API_KEY{i}", "")
            if key:
                lanes.append(Lane(f"groq{i}", "groq", groq_tier, gb, key,
                                  GROQ_MODEL, capacity=GROQ_CAPACITY,
                                  rpm=GROQ_RPM, tpm=GROQ_TPM, rpd=GROQ_RPD,
                                  tpd=GROQ_TPD, max_out=GROQ_MAX_OUT))
        qkey = os.getenv("QWENCLOUD_API_KEY", "")
        qb = os.getenv("QWENCLOUD_BASE_URL", "").strip().strip('"').rstrip("/")
        if qkey and qb:
            lanes.append(Lane("qwencloud", "qwencloud", qc_tier, qb, qkey,
                              QWENCLOUD_MODEL, capacity=QWENCLOUD_CAPACITY))
        akey = os.getenv("ACADEMICCLOUD_API_KEY", "")
        ab = os.getenv("ACADEMICCLOUD_BASE_URL", "").strip().strip('"').rstrip("/")
        if ab.endswith("/models"):
            ab = ab[: -len("/models")]
        # V6_NO_ACADEMIC=1 keeps the last AcademicCloud requests in reserve
        if akey and ab and os.getenv("V6_NO_ACADEMIC") != "1":
            lanes.append(Lane("academiccloud", "academiccloud", 3, ab, akey,
                              ACADEMIC_MODEL, capacity=ACADEMIC_CAPACITY,
                              rpm=ACADEMIC_RPM, rpd=ACADEMIC_RPD,
                              rph=ACADEMIC_RPH, alt_model=ACADEMIC_FALLBACK_MODEL))
        if not any(l.provider == "groq" for l in lanes):
            raise RuntimeError("no GROQ_API_KEY<n> configured")
        self.router = LaneRouter(lanes)

    def chat(self, system: str, user: str, max_tokens: int = 1200,
             temperature: float = 0.3, timeout: float = 180.0,
             attempts: int = 6, deadline_s: float = 3600.0,
             stop=None) -> tuple[str, str]:
        """Rate-limit answers (429) only cool the lane and do not count as
        failed attempts; other errors are retried up to ``attempts`` times.
        ``stop``: predicate checked before every send (caller cancelled)."""
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user}]
        est = estimate_tokens(messages, max_tokens)
        last: Exception | None = None
        failures = 0
        too_large: set[str] = set()     # lanes whose per-request cap this exceeds
        prompt_tok = sum(len(m["content"] or "") for m in messages) \
            / GROQ_CHARS_PER_TOKEN
        if prompt_tok > GROQ_TPM:
            # no Groq key can take this prompt: straight to the fallback
            too_large.update(l.name for l in self.router.lanes
                             if l.provider == "groq")
        otpm_hits: dict[str, int] = {}
        deadline = time.monotonic() + deadline_s
        while failures < attempts and time.monotonic() < deadline:
            if stop is not None and stop():
                raise RuntimeError("cancelled by user")
            lane = self.router.acquire(est, exclude=frozenset(too_large),
                                       stop=stop)
            if lane is None:
                if stop is not None and stop():
                    raise RuntimeError("cancelled by user")
                break
            err: LaneError | None = None
            used, headers = None, None
            try:
                text, used, headers = _post(lane, messages, max_tokens,
                                            temperature, timeout)
                return text, lane.name
            except LaneError as exc:
                err = last = exc
                m = re.search(r"\(OTPM\): Limit (\d+), Requested (\d+)", str(exc))
                if "Request too large" in str(exc) and m:
                    # expected output above the per-minute output cap: cool
                    # the key (release() applies the retry-after), nudge its
                    # cap down to no less than GROQ_MIN_OUT, retry; after 3
                    # hits this request leaves the key alone
                    lim, req = int(m.group(1)), int(m.group(2))
                    cur = min(max_tokens, lane.max_out or max_tokens)
                    lane.max_out = max(GROQ_MIN_OUT, int(cur * lim / req * 0.95))
                    otpm_hits[lane.name] = otpm_hits.get(lane.name, 0) + 1
                    exc.retry_after = max(exc.retry_after or 0.0, 61.0)
                    if otpm_hits[lane.name] >= 3:
                        too_large.add(lane.name)
                    logger.warning("lane %s: OTPM estimate %d/%d — cap %d, cooled",
                                   lane.name, req, lim, lane.max_out)
                elif "Request too large" in str(exc):
                    too_large.add(lane.name)     # input too large for this key
                    exc.no_penalty = True
                elif not str(exc).startswith("429"):
                    failures += 1
            finally:
                self.router.release(lane, est, used, err, headers)
        raise RuntimeError(f"all LLM lanes failed: {last}")


if __name__ == "__main__":   # health probe
    logging.basicConfig(level=logging.INFO)
    llm = DatasetLLM()
    for _ in range(3):
        print(llm.chat("Antworte knapp.", 'Gib nur JSON {"ok": true} aus.',
                       max_tokens=30, temperature=0.0))
    print(json.dumps(llm.router.stats(), indent=1))

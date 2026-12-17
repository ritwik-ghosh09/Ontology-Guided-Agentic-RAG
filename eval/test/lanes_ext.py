"""Multi-key lanes for the v7_ext DeepSeek and GLM runs.

The lanes plug into the pipeline's failover
client as one pseudo-provider (like lanes_v7.py).
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import httpx

logger = logging.getLogger("lanes_ext")

REPO_ROOT = Path(__file__).resolve().parents[2]
USAGE_FILE = REPO_ROOT / "eval" / "_llm_usage_ext.json"

# QwenCloud: 1M free tokens in total; the lane stops
# before the quota so it never reaches paid usage
QWENCLOUD_TOKEN_TOTAL = 1_000_000
QWENCLOUD_TOKEN_CAP = 960_000
NVIDIA_RPM = 40
CALL_DEADLINE_S = 900.0     # wait at most this long for a lane per call
REQUEST_TIMEOUT_S = 240.0   # one HTTP request (free tiers queue under load)
# output budget including reasoning (DeepSeek sometimes reasons without end)
MAX_TOKENS = {"deepseek": 8192, "glm": 16384}
MIN_CALL_TOKENS = min(MAX_TOKENS.values())  # smallest call a capped lane must fit
SHORT_COOL_S = 60.0         # wait this long for a faster tier before a slower one
CONTEXT = {"deepseek-v4.1-flash": 131072, "z-ai/glm-4.7-flash-free": 200000}
LANE_SETS = {"deepseek-v4.1-flash": "deepseek",
             "z-ai/glm-4.7-flash-free": "glm"}
UA = "eval-client/1.0"      # neutral User-Agent (no contact data)

# cooldowns (s)
COOL_429 = 60.0             # 429 without Retry-After
COOL_SPENT = 6 * 3600.0     # free allowance used up: look again in 6 h
COOL_TRANSIENT = 20.0       # 5xx / timeout / empty reply, times the streak
COOL_TRANSIENT_MAX = 600.0


class LanesUnavailable(RuntimeError):
    """No lane could serve the call before its deadline."""


def _today() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")


@dataclass
class Lane:
    name: str
    provider: str
    tier: int
    base_url: str
    key: str = field(repr=False)
    model: str
    capacity: int = 4
    rpm: int = 0
    token_cap: int = 0            # 0 = no total token cap
    stream: bool = False
    timeout: float = 0.0          # request timeout floor (0 = REQUEST_TIMEOUT_S)
    extra: dict = field(default_factory=dict)
    in_flight: int = 0
    reserved: int = 0             # tokens reserved by calls in flight
    cooldown_until: float = 0.0   # monotonic
    cooldown_reason: str = ""
    streak: int = 0
    disabled: str = ""            # reason; set = never used again
    sent: deque = field(default_factory=deque)   # send times (rpm window)

    def rpm_free(self, now: float) -> bool:
        while self.sent and now - self.sent[0] > 60.0:
            self.sent.popleft()
        return not self.rpm or len(self.sent) < self.rpm

    def rpm_wait(self, now: float) -> float:
        if not self.rpm or len(self.sent) < self.rpm:
            return 0.0
        return max(0.05, 60.0 - (now - self.sent[0]))


class Ledger:
    """Usage per lane (requests, tokens, per UTC day),
    saved in USAGE_FILE and shared between processes."""

    def __init__(self, path: Path = USAGE_FILE):
        self.path = path
        self._lock = threading.Lock()
        try:
            self.data = json.loads(path.read_text())
        except (OSError, ValueError):
            self.data = {"lanes": {}}

    def lane(self, name: str) -> dict:
        return self.data["lanes"].setdefault(
            name, {"requests": 0, "ok": 0, "failed": 0, "prompt_tokens": 0,
                   "completion_tokens": 0, "total_tokens": 0, "days": {}})

    def tokens(self, name: str) -> int:
        with self._lock:
            return self.lane(name)["total_tokens"]

    def day_tokens(self, name: str) -> int:
        with self._lock:
            return self.lane(name)["days"].get(_today(), {}).get("tokens", 0)

    def count(self, name: str, key: str) -> None:
        with self._lock:
            ln = self.lane(name)
            ln[key] = ln.get(key, 0) + 1

    def record(self, name: str, ok: bool, usage: dict | None) -> None:
        with self._lock:
            ln = self.lane(name)
            ln["requests"] += 1
            ln["ok" if ok else "failed"] += 1
            day = ln["days"].setdefault(_today(), {"requests": 0, "tokens": 0})
            day["requests"] += 1
            if usage:
                for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
                    ln[k] += int(usage.get(k) or 0)
                day["tokens"] += int(usage.get("total_tokens") or 0)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data, indent=1))
            tmp.replace(self.path)


class ExtRouter:
    def __init__(self, lanes: list[Lane], ledger: Ledger | None = None):
        self.lanes = lanes
        self.ledger = ledger or Ledger()
        self._cv = threading.Condition()
        self._clients: dict[str, httpx.Client] = {}

    # -- selection --
    def _spent(self, lane: Lane, est: int = MIN_CALL_TOKENS) -> bool:
        """True if the lane's token cap has no room for a
        call of est tokens (only finished calls count)."""
        return bool(lane.token_cap) and (self.ledger.tokens(lane.name) + est
                                         > lane.token_cap)

    def _usable(self, lane: Lane, now: float,
                est: int = MIN_CALL_TOKENS) -> bool:
        """Not disabled, not cooling, budget left (ignores busy/rpm)."""
        if lane.disabled or lane.cooldown_until > now:
            return False
        return not self._spent(lane, est)

    def _share(self, lane: Lane) -> float:
        return self.ledger.day_tokens(lane.name) + lane.reserved

    def _pick(self, est: int, exclude: set[str]) -> tuple[Lane | None, float]:
        """Return (lane, 0) to send now, or (None, seconds to wait).

        A capped lane that cannot fit the call counts as
        spent, so the call moves on to the next tier.
        """
        now = time.monotonic()
        cand = [l for l in self.lanes
                if not l.disabled and not self._spent(l, est)]
        usable = [l for l in cand
                  if l.name not in exclude and l.cooldown_until <= now]
        if not usable:
            waits = [l.cooldown_until - now for l in cand
                     if l.cooldown_until > now]
            return None, (min(waits) if waits else float("inf"))
        tier = min(l.tier for l in usable)
        soon = [l for l in cand if l.tier < tier
                and l.cooldown_until - now <= SHORT_COOL_S]
        if soon:
            exclude.difference_update(l.name for l in soon)
            return None, max(0.05, min(l.cooldown_until - now for l in soon))
        peers = [l for l in usable if l.tier == tier]
        ready = [l for l in peers if l.in_flight < l.capacity
                 and l.rpm_free(now)
                 and (not l.token_cap or self.ledger.tokens(l.name)
                      + l.reserved + est <= l.token_cap)]
        if ready:
            ready.sort(key=lambda l: (self._share(l),
                                      l.in_flight / l.capacity, l.name))
            return ready[0], 0.0
        waits = [l.rpm_wait(now) for l in peers if l.rpm_wait(now) > 0]
        return None, (min(waits) if waits else 0.5)

    def usable_now(self) -> bool:
        now = time.monotonic()
        with self._cv:
            return any(self._usable(l, now) for l in self.lanes)

    def next_usable_in(self) -> float:
        now = time.monotonic()
        with self._cv:
            if any(self._usable(l, now) for l in self.lanes):
                return 0.0
            waits = [l.cooldown_until - now for l in self.lanes
                     if not l.disabled and not self._spent(l)
                     and l.cooldown_until > now]
            return min(waits) if waits else float("inf")

    # -- failure policy --
    def _cool(self, lane: Lane, seconds: float, reason: str) -> None:
        lane.cooldown_until = max(lane.cooldown_until,
                                  time.monotonic() + seconds)
        lane.cooldown_reason = reason
        logger.warning("lane %s: cooldown %.0fs (%s)", lane.name, seconds,
                       reason)

    def _free_tier_reset(self, lane: Lane) -> float | None:
        """TokenHarbor: seconds until the 7-day free
        allowance resets when it is used up, else None."""
        if lane.provider != "tokenharbor":
            return None
        try:
            r = httpx.get(lane.base_url.rsplit("/v1", 1)[0]
                          + "/api/cli/free-tier", timeout=20.0,
                          headers={"Authorization": f"Bearer {lane.key}",
                                   "User-Agent": UA})
            d = r.json()
            if r.status_code == 200 and (d.get("exhausted")
                                         or not d.get("models_enabled", True)):
                reset = dt.datetime.fromisoformat(d["reset_at"])
                return max(60.0, (reset - dt.datetime.now(
                    dt.timezone.utc)).total_seconds())
        except Exception:  # noqa: BLE001
            pass
        return None

    def _fail(self, lane: Lane, status: int | None, body: str,
              retry_after: float | None) -> None:
        msg = body.lower()
        if "email_verification_required" in msg:
            # the account of the key is not verified
            # yet: check again every 30 min
            self._cool(lane, 1800.0, "account email not verified")
            return
        if status in (429, 403) and lane.provider == "tokenharbor":
            reset = self._free_tier_reset(lane)
            if reset is not None:
                self._cool(lane, reset, "7-day free allowance used up")
                return
        if status in (401, 402) or (status == 403 and "rate" not in msg
                                    and "busy" not in msg):
            lane.disabled = f"HTTP {status}: {body[:160]}"
            logger.error("lane %s disabled: %s", lane.name, lane.disabled)
            return
        if status == 404:
            lane.disabled = f"HTTP 404 (model not served): {body[:160]}"
            logger.error("lane %s disabled: %s", lane.name, lane.disabled)
            return
        if status == 429 or status == 403:
            if any(s in msg for s in ("allowance", "quota", "7-day", "weekly",
                                      "per day", "daily", "insufficient",
                                      "exceeded your")) and not retry_after:
                self._cool(lane, COOL_SPENT, f"HTTP {status} allowance/quota: "
                           + body[:120])
            else:
                lane.streak += 1
                self._cool(lane, retry_after or COOL_429 * min(lane.streak, 5),
                           f"HTTP {status} rate limit")
            return
        lane.streak += 1
        self._cool(lane, min(COOL_TRANSIENT * lane.streak, COOL_TRANSIENT_MAX),
                   f"{'HTTP %s' % status if status else 'no reply'} "
                   f"(streak {lane.streak}): {body[:120]}")

    # -- transport --
    def _client(self, lane: Lane) -> httpx.Client:
        c = self._clients.get(lane.name)
        if c is None:
            c = httpx.Client(base_url=lane.base_url, headers={
                "Authorization": f"Bearer {lane.key}", "User-Agent": UA},
                timeout=httpx.Timeout(max(REQUEST_TIMEOUT_S, lane.timeout),
                                      connect=20.0))
            self._clients[lane.name] = c
        return c

    def _send(self, lane: Lane, messages: list, max_tokens: int,
              temperature: float, timeout: float) -> tuple[str, dict | None]:
        body = {"model": lane.model, "messages": messages,
                "temperature": temperature, "max_tokens": max_tokens,
                **lane.extra}
        cl = self._client(lane)
        if lane.stream:
            body["stream"] = True
            body["stream_options"] = {"include_usage": True}
            parts, usage = [], None
            with cl.stream("POST", "/chat/completions", json=body,
                           timeout=timeout) as r:
                if r.status_code != 200:
                    r.read()
                    raise _HttpError(r.status_code, r.text, r.headers)
                for line in r.iter_lines():
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    ev = json.loads(line[6:])
                    if ev.get("usage"):
                        usage = ev["usage"]
                    ch = ev.get("choices") or []
                    if ch and (ch[0].get("delta") or {}).get("content"):
                        parts.append(ch[0]["delta"]["content"])
            return "".join(parts), usage
        r = cl.post("/chat/completions", json=body, timeout=timeout)
        if r.status_code != 200:
            raise _HttpError(r.status_code, r.text, r.headers)
        d = r.json()
        ch = d.get("choices") or []
        text = ((ch[0].get("message") or {}).get("content") or "") if ch else ""
        if ch and ch[0].get("finish_reason") == "length":
            logger.warning("lane %s: reply cut at max_tokens=%d (%s)",
                           lane.name, max_tokens, text[:120].replace("\n", " "))
            self.ledger.count(lane.name, "truncated")
        return text, d.get("usage")

    def chat(self, system: str, user: str, max_tokens: int,
             temperature: float = 0.1, timeout: float = REQUEST_TIMEOUT_S,
             deadline_s: float = CALL_DEADLINE_S) -> tuple[str, str]:
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user}]
        est = (len(system) + len(user)) // 3 + max_tokens
        deadline = time.monotonic() + deadline_s
        last = "no lane usable"
        exclude: set[str] = set()
        while True:
            with self._cv:
                while True:
                    lane, wait = self._pick(est, exclude)
                    if lane is not None:
                        break
                    if wait == float("inf") and exclude:
                        exclude = set()      # every lane tried once: retry
                        continue
                    left = deadline - time.monotonic()
                    if wait == float("inf") or left <= 0:
                        raise LanesUnavailable(
                            f"no lane served the call ({last})")
                    self._cv.wait(max(0.05, min(wait, left, 5.0)))
                lane.in_flight += 1
                if lane.token_cap:
                    lane.reserved += est
                lane.sent.append(time.monotonic())
            usage, ok = None, False
            try:
                text, usage = self._send(lane, messages, max_tokens,
                                         temperature,
                                         max(timeout, lane.timeout))
                if not text.strip():
                    raise _HttpError(None, "empty content", {})
                ok = True
            except _HttpError as e:
                last = f"{lane.name}: HTTP {e.status} {e.body[:160]}"
                self._fail(lane, e.status, e.body, e.retry_after)
            except (httpx.HTTPError, ValueError) as e:
                last = f"{lane.name}: {type(e).__name__} {str(e)[:160]}"
                self._fail(lane, None, f"{type(e).__name__}: {e}", None)
            finally:
                if usage is None and lane.token_cap:
                    # no usage reported: charge the estimate (never undercount)
                    usage = {"total_tokens": est} if ok else None
                self.ledger.record(lane.name, ok, usage)
                with self._cv:
                    lane.in_flight -= 1
                    if lane.token_cap:
                        lane.reserved -= est
                    if ok:
                        lane.streak = 0
                    self._cv.notify_all()
            if ok:
                return text, lane.name
            exclude.add(lane.name)

    def stats(self) -> dict:
        out = {}
        for l in self.lanes:
            ln = self.ledger.lane(l.name)
            out[l.name] = {"sent": ln["requests"], "ok": ln["ok"],
                           "failed": ln["failed"],
                           "tokens": ln["total_tokens"],
                           "cooling": max(0.0, round(l.cooldown_until
                                                     - time.monotonic())),
                           "disabled": bool(l.disabled)}
        return out


class _HttpError(Exception):
    def __init__(self, status, body, headers):
        super().__init__(f"HTTP {status}: {body[:200]}")
        self.status = status
        self.body = body or ""
        ra = (headers or {}).get("retry-after")
        try:
            self.retry_after = max(1.0, float(ra)) if ra else None
        except ValueError:
            self.retry_after = None
        if self.retry_after is None:
            m = re.search(r"(?:retry|try again) in (\d+)\s*s", self.body, re.I)
            self.retry_after = float(m.group(1)) if m else None


def _env(name: str) -> str:
    return (os.getenv(name) or "").strip().strip('"')


def _base(name: str, default: str = "") -> str:
    b = (_env(name) or default).rstrip("/")
    return b[: -len("/models")] if b.endswith("/models") else b


def build_router(kind: str) -> ExtRouter:
    from dotenv import load_dotenv
    load_dotenv(REPO_ROOT / ".env")
    lanes: list[Lane] = []
    if kind == "deepseek":
        th = _base("TOKENHARBOR_BASE_URL", "https://tokenharbor.ai/v1")
        # keys 3 and 4 were added after keys 1
        # and 2 used up their free allowance
        for i, var in enumerate(("TOKENHARBOR_API_KEY", "TOKENHARBOR_API_KEY2",
                                 "TOKENHARBOR_API_KEY3", "TOKENHARBOR_API_KEY4"),
                                1):
            if _env(var):
                lanes.append(Lane(f"tokenharbor{i}", "tokenharbor", 1, th,
                                  _env(var), "deepseek-v4.1-flash:free",
                                  capacity=8))
        if _env("QWENCLOUD_API_KEY"):
            lanes.append(Lane("qwencloud", "qwencloud", 2,
                              _base("QWENCLOUD_BASE_URL"),
                              _env("QWENCLOUD_API_KEY"), "deepseek-v4.1-flash",
                              capacity=6, token_cap=QWENCLOUD_TOKEN_CAP))
        for i, var in enumerate(("NVIDIA_API_KEY", "NVIDIA_API_KEY2",
                                 "NVIDIA_API_KEY3", "NVIDIA_API_KEY4"), 1):
            if _env(var):
                lanes.append(Lane(f"nvidia{i}", "nvidia", 3,
                                  "https://integrate.api.nvidia.com/v1",
                                  _env(var), "deepseek-ai/deepseek-v4.1-flash",
                                  capacity=6, rpm=NVIDIA_RPM, stream=True,
                                  # queues about 300 s before the first byte
                                  timeout=360.0))
    elif kind == "glm":
        # two keys limited to the free model, as peers
        for i, var in enumerate(("ZENMUX_API_KEY", "ZENMUX_API_KEY2"), 1):
            if _env(var):
                lanes.append(Lane(f"zenmux{i}", "zenmux", 1,
                                  "https://zenmux.ai/api/v1", _env(var),
                                  "z-ai/glm-4.7-flash-free",
                                  # ZenMux plan keys: 10-15 requests / min
                                  capacity=6, rpm=10))
    else:
        raise ValueError(f"unknown lane set {kind!r}")
    if not lanes:
        raise RuntimeError(f"no API key configured for lane set {kind!r}")
    return ExtRouter(lanes)


_DECODER = json.JSONDecoder()


def last_json_object(text: str) -> str:
    """Return the longest JSON object in the text
    (reasoning models may write prose first)."""
    best = None
    for m in re.finditer(r"\{", text):
        try:
            obj, end = _DECODER.raw_decode(text, m.start())
        except ValueError:
            continue
        if isinstance(obj, dict) and (best is None
                                      or end - m.start() >= len(best)):
            best = text[m.start():end]
    return best if best is not None else text


def _strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


class _Completions:
    def __init__(self, owner):
        self.owner = owner

    def create(self, model, messages, temperature=0.1, timeout=None,
               stream=False, **_kw):
        o = self.owner
        system = next((m["content"] for m in messages
                       if m["role"] == "system"), "")
        user = next((m["content"] for m in messages if m["role"] == "user"), "")
        text, lane = o.router.chat(system, user, max_tokens=MAX_TOKENS[o.kind],
                                   temperature=temperature,
                                   timeout=max(timeout or 0.0,
                                               REQUEST_TIMEOUT_S))
        with o._lane_lock:
            o.lane_calls[lane] = o.lane_calls.get(lane, 0) + 1
        text = _strip_think(text)
        if "Respond ONLY with a single valid JSON object" in system:
            text = last_json_object(text)
        msg = SimpleNamespace(content=text)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)],
                               usage=None)


def make_provider(mod, logical_model: str, kind: str | None = None):
    """A _Provider of the loaded fau-llm-api module
    that serves logical_model through the lane router."""
    kind = kind or LANE_SETS[logical_model]
    catalog = SimpleNamespace(data=[SimpleNamespace(
        id=logical_model, context_length=CONTEXT[logical_model])])

    class ExtLaneProvider(mod._Provider):
        def client(self):
            return SimpleNamespace(
                chat=SimpleNamespace(completions=_Completions(self)),
                models=SimpleNamespace(list=lambda: catalog))

    router = build_router(kind)
    p = ExtLaneProvider(name=f"lanes-{kind}", base_url="lanes://lanes_ext",
                        api_key="-", priority=0,
                        max_concurrent=sum(l.capacity for l in router.lanes) + 2,
                        models={logical_model: [logical_model]})
    p.kind = kind
    p.router = router
    p.lane_calls = {}
    p._lane_lock = threading.Lock()
    return p


def wait_for_item(router: ExtRouter) -> None:
    """Wait while every lane is cooling or spent;
    stop the run when every lane is disabled."""
    while True:
        wait = router.next_usable_in()
        if wait <= 0:
            return
        if wait == float("inf"):
            raise SystemExit("lanes_ext: every lane is disabled or spent — "
                             + "; ".join(f"{l.name}: {l.disabled or 'spent'}"
                                         for l in router.lanes))
        print(f"lanes: no lane usable — sleeping {wait/60:.0f} min "
              f"({'; '.join(f'{l.name}: {l.cooldown_reason}' for l in router.lanes if l.cooldown_reason)})",
              flush=True)
        time.sleep(min(wait + 1, 3600))

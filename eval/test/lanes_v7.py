"""Groq / AcademicCloud lanes for the v7 live runs, plugged into the
pipeline's failover client as one pseudo-provider.

The pipeline's ``FauLlmApi`` has no Groq or AcademicCloud provider; the
dataset builder's ``eval/llm_lanes_v6.py`` router already implements both
under the user's rules (Groq keys least usage → least busy, per-key RPM /
TPM / OTPM / TPD windows, AcademicCloud only once every Groq key is spent
for the day or the request is too large for Groq, every AcademicCloud
request counted in ``eval/_llm_usage_v6.json`` against
``ACADEMIC_TOTAL_CAP``). ``LaneProvider`` wraps that router in a
``_Provider`` whose ``client()`` speaks the OpenAI ``chat.completions``
shape, so the pipeline's own failover loop, JSON-schema injection and
parsing stay untouched.

Lane sets:
    qwen      — groq1..N (``qwen/qwen3.8-27b``), then AcademicCloud
                ``qwen3.8-27b`` (no GLM)
    qwen-peer — the same lanes as peers (``PeerRouter``, v7_ext runs from
                2026-11-10): every call goes to the fitting lane with the
                least usage, then the least busy one
    glm       — AcademicCloud ``glm-5.3-flash`` only (no qwen fallback)
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "eval"))

import llm_lanes_v6 as L  # noqa: E402

LANE_SETS = {
    "qwen3.8-27b": "qwen",
    "glm-5.3-flash": "glm",
}
# output budget per request: the Groq OTPM cap for the qwen lanes (the
# AcademicCloud qwen fallback gets the same budget, so both lanes answer
# alike); GLM gets ACADEMIC_GLM_EXTRA_OUT on top inside llm_lanes_v6._post
MAX_TOKENS = {"qwen": L.GROQ_MAX_OUT, "qwen-peer": L.GROQ_MAX_OUT, "glm": 3000}
TIMEOUT = {"qwen": 180.0, "qwen-peer": 180.0, "glm": L.ACADEMIC_TIMEOUT}
# qwen-peer: AcademicCloud requests kept below ACADEMIC_TOTAL_CAP for the
# prompts no Groq key takes (input + output over the 8k TPM); above it the
# lane is an ordinary peer
AC_RESERVE = 100
# per-item gate (wait_for_item): calls one v7_ext item may need (session
# max 32) and Groq tokens one call spends (prompt + reply, conservative)
ITEM_CALLS = 35
GROQ_CALL_TOKENS = 6000


class PeerRouter(L.LaneRouter):
    """Groq keys and AcademicCloud as peers: the fitting lane with the
    least usage — the share of its daily budget spent (Groq: tokens incl.
    in-flight reservations / TPD, or requests / RPD; AcademicCloud:
    requests / the day's requests, at most what is left above
    ``AC_RESERVE`` under ``ACADEMIC_TOTAL_CAP``) — then the least busy one
    (in flight / capacity); no tiers, no round robin. The cap check of
    ``_fits`` stays; at or below the reserve AcademicCloud takes only the
    requests every Groq key rejected as too large."""

    def _ac_left(self) -> int:
        """AcademicCloud requests left under the total and monthly caps."""
        return max(0, min(L.ACADEMIC_TOTAL_CAP - self._ac_total(),
                          L.ACADEMIC_RP_MONTH - self._ac_month()))

    def share(self, lane: L.Lane) -> float:
        day = self._day(lane)
        if lane.provider == "academiccloud":
            budget = min(lane.rpd or L.ACADEMIC_RPD,
                         day["requests"] + self._ac_left() - AC_RESERVE)
            return day["requests"] / budget if budget > 0 else 1.0
        return max((day["tokens"] + lane.reserved_tokens) / (lane.tpd or 1),
                   day["requests"] / (lane.rpd or 1))

    def acquire(self, est, max_wait=1800.0, exclude=frozenset(), stop=None):
        deadline = time.monotonic() + max_wait
        with self._cv:
            while True:
                if stop is not None and stop():
                    return None
                now = time.monotonic()
                groq_out = all(l.name in exclude for l in self.lanes
                               if l.provider == "groq")
                cands = [l for l in self.lanes if l.name not in exclude and (
                    l.provider != "academiccloud" or groq_out
                    or self._ac_left() > AC_RESERVE)]
                if not cands or (groq_out and self._ac_left() <= 0):
                    return None          # nothing left that could serve
                fits = sorted((l for l in cands if self._fits(l, est, now)),
                              key=lambda l: (self.share(l),
                                             l.in_flight / l.capacity, l.name))
                if fits:
                    return self._take(fits[0], est, now)
                if now > deadline:
                    return None
                waits = [l.cooldown_until - now for l in cands
                         if l.cooldown_until > now]
                waits += [l.next_window_free(now) for l in cands]
                self._cv.wait(max(0.1, min(min(waits), 5.0)))

    def calls_left(self) -> tuple[int, int]:
        """(Groq calls, AcademicCloud requests above the reserve) the
        day's ledger still admits."""
        now = time.monotonic()
        with self._cv:
            groq = sum(max(0, l.tpd - self._day(l)["tokens"]
                           - l.reserved_tokens) // GROQ_CALL_TOKENS
                       for l in self.lanes if l.provider == "groq"
                       and l.tpd_out_until <= now)
            ac = sum(max(0, min((l.rpd or L.ACADEMIC_RPD)
                                - self._day(l)["requests"],
                                self._ac_left() - AC_RESERVE))
                     for l in self.lanes if l.provider == "academiccloud")
        return groq, ac


def wait_for_item(router: PeerRouter) -> None:
    """Start no item the day's budgets could cut short: below ITEM_CALLS
    calls, sleep to the UTC day change (the ledger's per-date counts reset
    there) and check again."""
    while True:
        groq, ac = router.calls_left()
        if groq + ac >= ITEM_CALLS:
            return
        now = dt.datetime.now(dt.timezone.utc)
        nxt = (now + dt.timedelta(days=1)).replace(hour=0, minute=2,
                                                    second=0, microsecond=0)
        print(f"lanes: {groq} Groq + {ac} AcademicCloud calls left today "
              f"(< {ITEM_CALLS}) — sleeping to {nxt:%Y-%m-%d %H:%M} UTC",
              flush=True)
        time.sleep((nxt - now).total_seconds())
# input limits the pipeline sizes its Tier-2 batches by (LlmClient.
# context_window): Groq's catalog states 131,072 for qwen/qwen3.8-27b
# (2026-10-19); glm-5.3-flash serves a 1M context — listing AcademicCloud's
# catalog would spend ledger requests, so both are fixed here
CONTEXT = {"qwen3.8-27b": 131072, "glm-5.3-flash": 1_000_000}


def build_router(kind: str) -> L.LaneRouter:
    L._load_env()
    lanes: list[L.Lane] = []
    if kind in ("qwen", "qwen-peer"):
        gb = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
        gb = gb.strip().strip('"').rstrip("/")
        if gb.endswith("/models"):
            gb = gb[: -len("/models")]
        for i in range(1, L.GROQ_MAX_KEYS + 1):
            key = os.getenv(f"GROQ_API_KEY{i}", "")
            if key:
                lanes.append(L.Lane(f"groq{i}", "groq", 1, gb, key,
                                    L.GROQ_MODEL, capacity=L.GROQ_CAPACITY,
                                    rpm=L.GROQ_RPM, tpm=L.GROQ_TPM,
                                    rpd=L.GROQ_RPD, tpd=L.GROQ_TPD,
                                    max_out=L.GROQ_MAX_OUT))
        if not lanes:
            raise RuntimeError("no GROQ_API_KEY<n> configured")
        if os.getenv("V7_GROQ_ONLY") == "1":   # run_v7.py --groq-only
            return L.LaneRouter(lanes)
    akey = os.getenv("ACADEMICCLOUD_API_KEY", "")
    ab = os.getenv("ACADEMICCLOUD_BASE_URL", "").strip().strip('"').rstrip("/")
    if ab.endswith("/models"):
        ab = ab[: -len("/models")]
    if not (akey and ab):
        raise RuntimeError("ACADEMICCLOUD_BASE_URL / _API_KEY not configured")
    model = L.ACADEMIC_MODEL if kind == "glm" else L.ACADEMIC_FALLBACK_MODEL
    # no alt_model: the GLM run never switches to qwen, the qwen run never
    # tries GLM (llm_lanes_v6 takes the GLM-first branch only with one)
    lanes.append(L.Lane("academiccloud", "academiccloud", 3, ab, akey, model,
                        capacity=L.ACADEMIC_CAPACITY, rpm=L.ACADEMIC_RPM,
                        rpd=L.ACADEMIC_RPD, rph=L.ACADEMIC_RPH))
    return PeerRouter(lanes) if kind == "qwen-peer" else L.LaneRouter(lanes)


def _lanes_llm(router: L.LaneRouter) -> L.DatasetLLM:
    llm = object.__new__(L.DatasetLLM)
    llm.router = router
    return llm


_DECODER = json.JSONDecoder()


def last_json_object(text: str) -> str:
    """GLM writes English reasoning before its JSON; the pipeline's
    ``_strip_json_fences`` slices first ``{`` .. last ``}``, which breaks
    when the reasoning itself contains braces. Return the longest object
    that parses, preferring the later one on ties; the text unchanged when
    none parses."""
    best = None
    for m in re.finditer(r"\{", text):
        try:
            obj, end = _DECODER.raw_decode(text, m.start())
        except ValueError:
            continue
        if isinstance(obj, dict) and (best is None or
                                      end - m.start() >= len(best)):
            best = text[m.start():end]
    return best if best is not None else text


class _Completions:
    def __init__(self, owner: "LaneProviderMixin"):
        self.owner = owner

    def create(self, model, messages, temperature=0.1, timeout=None,
               stream=False, **_kw):
        o = self.owner
        system = next((m["content"] for m in messages
                       if m["role"] == "system"), "")
        user = next((m["content"] for m in messages
                     if m["role"] == "user"), "")
        text, lane = o.lanes.chat(system, user,
                                  max_tokens=MAX_TOKENS[o.kind],
                                  temperature=temperature,
                                  timeout=max(timeout or 0.0, TIMEOUT[o.kind]),
                                  attempts=4, deadline_s=o.deadline_s)
        with o._lane_lock:
            o.lane_calls[lane] = o.lane_calls.get(lane, 0) + 1
        if "Respond ONLY with a single valid JSON object" in system:
            text = last_json_object(text)
        msg = SimpleNamespace(content=text)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)],
                               usage=None)


def make_provider(mod, logical_model: str, deadline_s: float = 1800.0,
                  kind: str | None = None):
    """A ``_Provider`` (class from the loaded fau-llm-api module ``mod``)
    serving ``logical_model`` through the lane router (``kind``: the lane
    set, default ``LANE_SETS[logical_model]``)."""
    import threading

    kind = kind or LANE_SETS[logical_model]

    catalog = SimpleNamespace(data=[SimpleNamespace(
        id=logical_model, context_length=CONTEXT[logical_model])])

    class LaneProvider(mod._Provider):
        def client(self):
            return SimpleNamespace(
                chat=SimpleNamespace(completions=_Completions(self)),
                models=SimpleNamespace(list=lambda: catalog))

    p = LaneProvider(
        name=f"lanes-{kind}", base_url="lanes://llm_lanes_v6", api_key="-",
        priority=0,
        # the router queues per lane; let the pipeline's fan-out reach it
        max_concurrent=12 if kind.startswith("qwen") else L.ACADEMIC_CAPACITY + 2,
        models={logical_model: [logical_model]},
    )
    p.kind = kind
    p.router = build_router(kind)
    p.lanes = _lanes_llm(p.router)
    p.deadline_s = deadline_s
    p.lane_calls = {}
    p._lane_lock = threading.Lock()
    return p

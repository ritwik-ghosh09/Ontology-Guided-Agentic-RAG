"""Groq / AcademicCloud providers for the chat UI's model selector.

The pipeline's ``FauLlmApi`` has no Groq or AcademicCloud provider; the
dataset router ``eval/llm_lanes_v6.py`` implements both under the user's
rules (Groq keys least usage → least busy with per-key RPM / TPM / OTPM /
TPD windows; every AcademicCloud request counted in
``eval/_llm_usage_v6.json`` against ``ACADEMIC_TOTAL_CAP``). Each provider
here wraps one lane router PER MODEL (the selected model only — no qwen /
GLM fallback between models, no Groq → AcademicCloud spill) in a
``_Provider`` whose ``client()`` speaks the OpenAI ``chat.completions``
shape, so the pipeline's failover loop, JSON-schema injection and parsing
stay untouched.

Both providers serve a model ONLY while the UI pins it to them: an unpinned
call (eval scripts, another role) never reaches them, so no AcademicCloud
request is spent unless the user picked an AcademicCloud model.

AcademicCloud's models come from its live catalog (2026-11-12, user: offer
every model AcademicCloud serves): ``academic_catalog`` fetches /models at
most once a day (cached in ``.academiccloud_models.json``) and counts the
fetch in the request ledger like a chat request.
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "eval") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "eval"))

import llm_lanes_v6 as L  # noqa: E402

from agents.state_dir import state_path  # noqa: E402

# Groq: logical id = Groq id (live catalog 2026-10-20). Input limit = what
# one key's 8k TPM window admits next to the output cap (a larger prompt is
# "too large" for every key) — the Tier-2 Reflector sizes its batches by it.
GROQ_MODELS = {
    "qwen/qwen3.8-27b": {},
    "openai/gpt-oss-120b": {"reasoning_effort": "low"},
    "openai/gpt-oss-20b": {"reasoning_effort": "low"},
}
GROQ_CONTEXT = int(L.GROQ_TPM * L.TPM_SAFETY) - L.GROQ_MAX_OUT
# AcademicCloud: the live catalog (``academic_catalog``); its /models states
# no context windows, so only known ones are given (others: the client's
# 32k fallback)
ACADEMIC_CONTEXT = {"glm-5.3-flash": 1_000_000}
AC_CATALOG_FILE = state_path(REPO_ROOT / ".academiccloud_models.json")
AC_CATALOG_TTL = 24 * 3600.0
MAX_TOKENS = {"groq": L.GROQ_MAX_OUT, "academiccloud": 3000}
TIMEOUT = {"groq": 180.0, "academiccloud": L.ACADEMIC_TIMEOUT}
DEADLINE_S = 240.0     # per call: the caller's wall budget is ≈ 220 s

_DECODER = json.JSONDecoder()


def _last_json_object(text: str) -> str:
    """Models that reason in prose before their JSON: return the longest
    object that parses (later one on ties); the text unchanged otherwise."""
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


def _base(env: str, default: str = "") -> str:
    b = os.getenv(env, default).strip().strip('"').rstrip("/")
    return b[: -len("/models")] if b.endswith("/models") else b


class _Ledger:
    """The process's ONE view of ``eval/_llm_usage_v6.json``: every router
    shares its dict and condition (separate copies would overwrite each
    other's counts)."""
    usage = None
    cv = None

    @classmethod
    def adopt(cls, router: L.LaneRouter) -> L.LaneRouter:
        if cls.usage is None:
            cls.usage, cls.cv = router._usage, router._cv
        else:
            router._usage, router._cv = cls.usage, cls.cv
        return router


class _LazyRouters(dict):
    """model -> LaneRouter, built on first use (AcademicCloud's catalog is
    live, so its models are not known when the provider is made)."""

    def __init__(self, factory):
        super().__init__()
        self._factory = factory
        self._lock = threading.Lock()

    def __missing__(self, model):
        with self._lock:
            if model not in self:
                dict.__setitem__(self, model, _Ledger.adopt(self._factory(model)))
            return dict.__getitem__(self, model)


def _academic_router(ab: str, akey: str):
    def make(model: str) -> L.LaneRouter:
        # one lane name for every model: the RPD / cap ledger is per key
        return L.LaneRouter([
            L.Lane("academiccloud", "academiccloud", 3, ab, akey, model,
                   capacity=L.ACADEMIC_CAPACITY, rpm=L.ACADEMIC_RPM,
                   rpd=L.ACADEMIC_RPD, rph=L.ACADEMIC_RPH)])
    return make


def count_academic_request() -> None:
    """Count one non-chat AcademicCloud request (catalog fetch) in the
    ledger, under the same caps as a chat request; raises when spent."""
    if _Ledger.usage is None:
        _Ledger.adopt(L.LaneRouter([]))
    usage, cv = _Ledger.usage, _Ledger.cv
    with cv:
        try:
            disk = int(json.loads(L.USAGE_FILE.read_text(encoding="utf-8"))
                       .get("academiccloud_total_requests", 0))
        except (OSError, ValueError):
            disk = 0
        total = max(int(usage.get("academiccloud_total_requests", 0)), disk)
        month = L._today()[:7]
        used_month = int(usage.get("academiccloud_month", {}).get(month, 0))
        if total >= L.ACADEMIC_TOTAL_CAP or used_month >= L.ACADEMIC_RP_MONTH:
            raise RuntimeError(f"AcademicCloud request cap reached "
                               f"({total}/{L.ACADEMIC_TOTAL_CAP})")
        usage["academiccloud_total_requests"] = total + 1
        usage.setdefault("academiccloud_month", {})[month] = used_month + 1
        tmp = L.USAGE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(usage, indent=1), encoding="utf-8")
        tmp.replace(L.USAGE_FILE)


def academic_usage() -> dict:
    """{"used", "cap"}: AcademicCloud requests counted so far."""
    try:
        used = int(json.loads(L.USAGE_FILE.read_text(encoding="utf-8"))
                   .get("academiccloud_total_requests", 0))
    except (OSError, ValueError):
        used = 0
    if _Ledger.usage is not None:
        used = max(used, int(_Ledger.usage.get("academiccloud_total_requests", 0)))
    return {"used": used, "cap": L.ACADEMIC_TOTAL_CAP}


_AC_LOCK = threading.Lock()


def academic_catalog(force: bool = False) -> list[dict]:
    """AcademicCloud's chat models ({"id", "name", "input", "output"}): the
    cached catalog while younger than a day (``force`` refetches), else one
    counted GET /models. Models not "ready" or without text output are left
    out. An unreachable catalog keeps the cached list."""
    import httpx

    with _AC_LOCK:
        cached = {}
        try:
            cached = json.loads(AC_CATALOG_FILE.read_text())
        except (OSError, ValueError):
            pass
        fresh = time.time() - float(cached.get("ts", 0)) < AC_CATALOG_TTL
        if cached.get("models") and fresh and not force:
            return cached["models"]
        L._load_env()
        akey = os.getenv("ACADEMICCLOUD_API_KEY", "")
        ab = _base("ACADEMICCLOUD_BASE_URL")
        if not (akey and ab):
            return cached.get("models") or []
        try:
            count_academic_request()
            r = httpx.get(f"{ab}/models", timeout=30,
                          headers={"Authorization": f"Bearer {akey}"})
            r.raise_for_status()
            data = r.json()
            items = data.get("data", data) if isinstance(data, dict) else data
            models = [
                {"id": m["id"], "name": m.get("name") or m["id"],
                 "input": m.get("input") or [], "output": m.get("output") or []}
                for m in items
                if m.get("id") and (m.get("status") in (None, "ready"))
                and "text" in (m.get("output") or ["text"])
            ]
        except Exception as exc:  # noqa: BLE001
            import logging
            logging.getLogger(__name__).warning(
                "AcademicCloud catalog unavailable (%s); cached list kept", exc)
            return cached.get("models") or []
        AC_CATALOG_FILE.write_text(json.dumps(
            {"ts": time.time(), "models": models}, indent=1))
        return models


def _routers(kind: str) -> dict[str, L.LaneRouter] | None:
    """One lane router per model of the provider ``kind`` (None without
    keys)."""
    L._load_env()
    out: dict[str, L.LaneRouter] = {}
    if kind == "groq":
        gb = _base("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
        keys = [k for k in (os.getenv(f"GROQ_API_KEY{i}", "")
                            for i in range(1, L.GROQ_MAX_KEYS + 1)) if k]
        if not keys:
            return None
        for model, extra in GROQ_MODELS.items():
            # qwen keeps the dataset runs' lane names (same per-key ledger
            # for the same model); Groq meters each model separately
            suffix = "" if model == L.GROQ_MODEL else "-" + model.split("/")[-1]
            out[model] = L.LaneRouter([
                L.Lane(f"groq{i}{suffix}", "groq", 1, gb, key, model,
                       capacity=L.GROQ_CAPACITY, rpm=L.GROQ_RPM,
                       tpm=L.GROQ_TPM, rpd=L.GROQ_RPD, tpd=L.GROQ_TPD,
                       max_out=L.GROQ_MAX_OUT, extra_body=extra or None)
                for i, key in enumerate(keys, 1)])
    else:
        akey = os.getenv("ACADEMICCLOUD_API_KEY", "")
        ab = _base("ACADEMICCLOUD_BASE_URL")
        if not (akey and ab):
            return None
        out = _LazyRouters(_academic_router(ab, akey))
    return out


def _share_ledger(routers: list[L.LaneRouter]) -> None:
    """All routers of this process write ONE usage ledger."""
    for r in routers:
        _Ledger.adopt(r)


class _Completions:
    def __init__(self, owner):
        self.owner = owner

    def create(self, model, messages, temperature=0.1, timeout=None,
               stream=False, **_kw):
        o = self.owner
        router = o.routers[model]
        system = next((m["content"] for m in messages
                       if m["role"] == "system"), "")
        user = next((m["content"] for m in messages
                     if m["role"] == "user"), "")
        llm = object.__new__(L.DatasetLLM)
        llm.router = router
        text, _lane = llm.chat(
            system, user, max_tokens=MAX_TOKENS[o.kind],
            temperature=temperature,
            timeout=max(timeout or 0.0, TIMEOUT[o.kind]),
            attempts=3, deadline_s=DEADLINE_S, stop=o.mod_abort_check)
        if "Respond ONLY with a single valid JSON object" in system:
            text = _last_json_object(text)
        if stream:
            # one-event stream: the answer arrives whole (the lanes are
            # buffered), the stream lane's iteration stays the same
            delta = SimpleNamespace(content=text)
            return iter([SimpleNamespace(choices=[SimpleNamespace(delta=delta)])])
        msg = SimpleNamespace(content=text)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)],
                               usage=None)


def make_providers(mod, api) -> list:
    """The ``groq`` and ``academiccloud`` providers (those with keys), as
    ``_Provider`` subclasses of the loaded fau-llm-api module ``mod``."""

    class LaneProvider(mod._Provider):
        def client(self):
            return SimpleNamespace(
                chat=SimpleNamespace(completions=_Completions(self)),
                models=SimpleNamespace(list=self.catalog_fn),
                close=lambda: None)

        def resolve(self, logical_model):
            # served only while the UI pins the model to this provider
            if api.pins.get(logical_model) != self.name:
                return None
            return super().resolve(logical_model)

    def mod_abort_check() -> bool:
        chk = getattr(mod._ABORT, "check", None)
        return bool(chk and chk())

    out, all_routers = [], []
    for kind in ("groq", "academiccloud"):
        routers = _routers(kind)
        if routers is None:
            continue
        if kind == "groq":
            ids, ctx = list(routers), {m: GROQ_CONTEXT for m in routers}
        else:
            ids = [m["id"] for m in academic_catalog()]
            ctx = ACADEMIC_CONTEXT
        p = LaneProvider(
            name=kind, base_url=f"lanes://{kind}", api_key="-", priority=9,
            # the routers queue per lane; let the pipeline's fan-out reach them
            max_concurrent=12 if kind == "groq" else L.ACADEMIC_CAPACITY + 2,
            models={m: [m] for m in ids},
        )
        p.kind = kind
        p.routers = routers
        p.mod_abort_check = mod_abort_check
        p.context = ctx

        def _catalog(p=p):
            return SimpleNamespace(data=[
                SimpleNamespace(id=m, **({"context_length": p.context[m]}
                                         if m in p.context else {}))
                for m in p.models])
        p.catalog_fn = _catalog
        all_routers += list(routers.values())
        out.append(p)
    _share_ledger(all_routers)
    return out


_lock = threading.Lock()


def install(llm_client) -> list[str]:
    """Add the providers to the client's FauLlmApi once; returns their names."""
    api = llm_client._api
    with _lock:
        have = {p.name for p in api.providers}
        for p in make_providers(llm_client._mod, api):
            if p.name not in have:
                api.providers.append(p)
        return [p.name for p in api.providers
                if p.name in ("groq", "academiccloud")]

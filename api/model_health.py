"""Model health for the chat UI's model menu (2026-11-12, user: test every
offered model of every provider and remove the erroneous or unresponsive
ones).

Each (provider, model) gets two probes, sent to the provider directly (no
pins, no failover — what the pinned chat would send):

1. ``structured``: the Orchestrator's real decomposition call (the first
   call of every chat run, recorded for the same question, sent with the
   schema instruction the pipeline adds); it passes when the reply parses
   into ``SourceBridgeDecomposition`` with at least one TODO. (A tiny
   "answer in JSON" prompt was tried first and failed Phi-4-mini, which
   parses in 98 % of its recorded pipeline calls.)
2. ``generation``: the chat's real Generator prompt (reasoning context +
   the chat's citation reminder) over a recorded evidence set
   (``probe_evidence.json``: v7x-K-bf587940, 6 chunks of 4 works), with
   the excerpts sized to the model's context window exactly as the
   pipeline sizes them, streamed as the chat streams; it passes with an
   answer of at least ``MIN_ANSWER_CHARS`` within the chat's wall budget.
   The citation behaviour is recorded (markers, out-of-range numbers,
   paragraphs left uncited) — the UI backfills uncited paragraphs, so it
   does not decide the verdict.

Results persist in ``.model_health.json`` (repo root, git-ignored). The menu
lists a model only while its last probe passed; unprobed or week-old models
are probed in the background, and a chat run that hits a permanent model
error (404 / 410 / unknown model) marks the model failed at once.

CLI (probes every model the menu could offer, then prints a table):

    .venv/bin/python -m api.model_health [--providers fau,nvidia,...] [--model ID]
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import copy
import json
import logging
import os
import re
import threading
import time
from pathlib import Path

from pydantic import BaseModel

from agents.state_dir import state_path

REPO_ROOT = Path(__file__).resolve().parent.parent
HEALTH_FILE = state_path(REPO_ROOT / ".model_health.json")
FIXTURE = Path(__file__).resolve().parent / "probe_evidence.json"
STALE_S = 7 * 24 * 3600.0          # a passing probe is trusted for a week
QUICK_WALL_S = 90.0                # the pipeline's structured-call timeout
GEN_WALL_S = 240.0                 # the chat's text_stream wall budget
MIN_ANSWER_CHARS = 150
CONTEXT_FALLBACK = 32768
# concurrent probes per provider (AcademicCloud: its lane capacity)
PROVIDER_SLOTS = {"fau": 4, "nvidia": 2, "academiccloud": 2, "groq": 3}
PERMANENT_ERROR = re.compile(
    r"\b(404|410)\b|not[ _]found|does not exist|no longer (available|supported)|"
    r"decommission|end[- ]of[- ]life|deprecated|unknown model|model_not_found|"
    r"invalid model|unsupported model", re.I)

logger = logging.getLogger("api.model_health")


def structured_probe() -> tuple[type[BaseModel], str, str]:
    """(schema class, system, user) of the recorded decomposition call, the
    system prompt extended exactly as ``chat_completions_api`` extends it."""
    import agents.orchestrator as orch

    rec = json.loads(FIXTURE.read_text())["decomposition"]
    cls = getattr(orch, rec["schema"])
    system = (f"{rec['system']}\n\nRespond ONLY with a single valid JSON "
              "object that strictly matches the following JSON Schema. Output "
              "raw JSON — no markdown fences, no explanations.\n\n"
              f"{json.dumps(cls.model_json_schema(), indent=2)}")
    return cls, system, rec["user"]


def key(provider: str, model: str) -> str:
    return f"{provider}::{model}"


# --------------------------------------------------------------------------- #
# persisted results
# --------------------------------------------------------------------------- #
class HealthStore:
    """The probe results, re-read whenever another process (the CLI) has
    rewritten the file."""

    def __init__(self, path: Path = HEALTH_FILE):
        self.path = path
        self._lock = threading.Lock()
        self._mtime = None
        self.data = {"models": {}}
        self._reload()

    def _reload(self) -> None:
        try:
            mtime = self.path.stat().st_mtime
        except OSError:
            return
        if mtime == self._mtime:
            return
        try:
            self.data = json.loads(self.path.read_text())
            self.data.setdefault("models", {})
            self._mtime = mtime
        except (OSError, ValueError):
            pass

    def get(self, provider: str, model: str) -> dict | None:
        with self._lock:
            self._reload()
            return self.data["models"].get(key(provider, model))

    def status(self, provider: str, model: str) -> str:
        """ok | fail | unknown | stale (a pass older than ``STALE_S``)."""
        e = self.get(provider, model)
        if not e:
            return "unknown"
        if not e.get("ok"):
            return "fail"
        return "stale" if time.time() - float(e.get("ts", 0)) > STALE_S else "ok"

    def put(self, entry: dict) -> None:
        with self._lock:
            self._reload()
            self.data["models"][key(entry["provider"], entry["model"])] = entry
            self.data["updated"] = time.time()
            tmp = self.path.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=1))
            tmp.replace(self.path)
            self._mtime = self.path.stat().st_mtime

    def mark_failed(self, provider: str, model: str, error: str,
                    stage: str = "run") -> None:
        e = dict(self.get(provider, model) or {"provider": provider, "model": model})
        e.update(ok=False, ts=time.time(), error=error[:400], failed_stage=stage)
        self.put(e)

    def failures(self) -> list[dict]:
        with self._lock:
            self._reload()
            return [{"provider": e["provider"], "model": e["model"],
                     "error": e.get("error") or "", "stage": e.get("failed_stage")}
                    for e in self.data["models"].values() if not e.get("ok")]


# --------------------------------------------------------------------------- #
# the chat's Generator prompt for one context window
# --------------------------------------------------------------------------- #
class PromptBuilder:
    """The chat's Generator prompt over the probe fixture, per context
    window (built once per distinct window)."""

    def __init__(self, store):
        self.store = store
        self.fixture = json.loads(FIXTURE.read_text())
        self._cache: dict[int, tuple] = {}
        self._lock = threading.Lock()

    @staticmethod
    def budget(ctx_tokens: int, n: int) -> int:
        """``AgenticPipeline._excerpt_budget`` for a window of ``ctx_tokens``."""
        from agents.orchestrator import AgenticPipeline as AP

        rules = len(AP._GEN_ROLE + AP._GEN_EVIDENCE + AP._GEN_RULES)
        tokens = (ctx_tokens * AP.GENERATOR_CTX_FRACTION
                  - AP.GENERATOR_REPLY_TOKENS
                  - rules / AP.GENERATOR_CHARS_PER_TOKEN)
        total = min(AP.GENERATOR_CONTEXT_CHARS,
                    int(tokens * AP.GENERATOR_CHARS_PER_TOKEN))
        return max(total, n * AP.GENERATOR_CHUNK_CHARS)

    def prompt(self, ctx_tokens: int) -> tuple[str, str, list[dict]]:
        with self._lock:
            if ctx_tokens in self._cache:
                return self._cache[ctx_tokens]
            from agents.orchestrator import AgenticPipeline as AP
            from api.chat_citations import with_citation_reminder

            pipe = AP.__new__(AP)
            pipe.l2_fair_select, pipe.l2_file_cap, pipe.graph_context = True, 2, True
            pipe.llm, pipe.store = None, self.store
            pipe._excerpt_budget = lambda n: self.budget(ctx_tokens, n)
            f = self.fixture
            best, reasoning = pipe.prepare_evidence(
                f["query"], copy.deepcopy(f["todo_results"]))
            system, user = with_citation_reminder(pipe._generation_prompts)(
                f["query"], best, [], None, reasoning)
            self._cache[ctx_tokens] = (system, user, best)
            return self._cache[ctx_tokens]


# --------------------------------------------------------------------------- #
# sending
# --------------------------------------------------------------------------- #
def context_window(llm, provider, model: str) -> int:
    if getattr(provider, "routers", None) is not None:
        return int(getattr(provider, "context", {}).get(model) or CONTEXT_FALLBACK)
    try:
        return int(llm._provider_contexts(provider).get(model) or CONTEXT_FALLBACK)
    except Exception:  # noqa: BLE001
        return CONTEXT_FALLBACK


def _send(llm, provider, model: str, system: str, user: str, *, stream: bool,
          timeout: float, deadline: float) -> tuple[str, float | None]:
    """One request as the pinned chat would send it: (content, seconds to
    the first streamed token)."""
    mod = llm._mod
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": user}]
    t0 = time.monotonic()
    if getattr(provider, "routers", None) is not None:      # Groq / AcademicCloud
        resp = provider.client().chat.completions.create(
            model=model, messages=messages, temperature=0.2, timeout=timeout)
        return resp.choices[0].message.content or "", None
    provider.rate_gate_acquire(model)
    kwargs = mod._provider_kwargs(provider, model, 0.2, timeout)
    client = provider.client()
    if stream or model in provider.stream_models:
        parts, first = [], None
        events = client.chat.completions.create(
            model=model, messages=messages, stream=True, **kwargs)
        for ev in events:
            if time.monotonic() > deadline:
                close = getattr(events, "close", None)
                if close:
                    close()
                raise TimeoutError(f"no complete answer within {GEN_WALL_S:.0f} s")
            if ev.choices and ev.choices[0].delta and ev.choices[0].delta.content:
                if first is None:
                    first = time.monotonic() - t0
                parts.append(ev.choices[0].delta.content)
        return "".join(parts), first
    resp = client.chat.completions.create(model=model, messages=messages, **kwargs)
    if not getattr(resp, "choices", None):
        raise RuntimeError("empty choices")
    return resp.choices[0].message.content or "", None


def _with_wall(llm, fn, wall: float):
    """Run ``fn(deadline)`` in a worker thread; give up after ``wall``
    seconds (the worker's abort predicate stops lane retries)."""
    box, done = {}, threading.Event()
    deadline = time.monotonic() + wall
    abort = llm._mod._ABORT

    def work():
        abort.check = lambda: time.monotonic() > deadline
        try:
            box["v"] = fn(deadline)
        except BaseException as exc:  # noqa: BLE001
            box["e"] = exc
        finally:
            abort.check = None
            done.set()

    threading.Thread(target=work, daemon=True, name="model-probe").start()
    if not done.wait(wall + 5.0):
        raise TimeoutError(f"no reply within {wall:.0f} s")
    if "e" in box:
        # the lanes report the wall's own abort as a cancellation
        if time.monotonic() > deadline and "cancelled by user" in str(box["e"]):
            raise TimeoutError(f"no reply within {wall:.0f} s")
        raise box["e"]
    return box["v"]


def _err(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}".replace("\n", " ")[:400]


# --------------------------------------------------------------------------- #
# probes
# --------------------------------------------------------------------------- #
def probe(llm, prompts: PromptBuilder, provider_name: str, model: str) -> dict:
    """Both probes for one model; returns the health entry."""
    from api import chat_citations as cc

    api = llm._api
    provider = next((p for p in api.providers if p.name == provider_name), None)
    entry = {"provider": provider_name, "model": model, "ts": time.time(),
             "ok": False, "error": "", "failed_stage": None}
    if provider is None:
        entry.update(error=f"provider {provider_name} not configured",
                     failed_stage="structured")
        return entry

    cls, s_system, s_user = structured_probe()
    t0 = time.monotonic()
    content = ""
    try:
        content, _ = _with_wall(llm, lambda dl: _send(
            llm, provider, model, s_system, s_user, stream=False,
            timeout=QUICK_WALL_S, deadline=dl), QUICK_WALL_S)
        parsed = llm._mod._parse_structured(cls, cc.strip_reasoning(content))
        todos = [t for t in (parsed.todos or []) if str(t).strip()]
        entry["structured"] = {"ok": bool(todos),
                               "latency_s": round(time.monotonic() - t0, 1),
                               "sample": " | ".join(todos)[:160],
                               "error": "" if todos else "no TODO in the reply"}
    except Exception as exc:  # noqa: BLE001
        entry["structured"] = {"ok": False,
                               "latency_s": round(time.monotonic() - t0, 1),
                               "error": _err(exc),
                               "reply": (content or "")[:200]}
    if not entry["structured"]["ok"]:
        entry.update(error=entry["structured"]["error"], failed_stage="structured")
        return entry

    ctx = context_window(llm, provider, model)
    system, user, best = prompts.prompt(ctx)
    t0 = time.monotonic()
    try:
        content, first = _with_wall(llm, lambda dl: _send(
            llm, provider, model, system, user, stream=True,
            timeout=120.0, deadline=dl), GEN_WALL_S)
        answer = cc.strip_reasoning(content or "").strip()
        gen = {"latency_s": round(time.monotonic() - t0, 1),
               "first_token_s": round(first, 1) if first is not None else None,
               "context_window": ctx, "prompt_chars": len(system) + len(user),
               "chars": len(answer)}
        nums = [int(n) for m in cc.CITE_RE.finditer(answer)
                for n in re.findall(r"\d+", m.group(1))]
        nums = [n for n in nums if n <= 300]
        blocks = [answer[a:b] for a, b in cc._blocks(answer)]
        blocks = [b for b in blocks if len(cc.content_words(b)) >= 5]
        gen["citations"] = {
            "markers": len(nums),
            "valid": sum(1 for n in nums if 1 <= n <= len(best)),
            "out_of_range": sorted({n for n in nums if not 1 <= n <= len(best)}),
            "blocks": len(blocks),
            "blocks_cited": sum(1 for b in blocks if cc.has_citation(b)),
            "auto_added": len(cc.auto_citations(answer, best)),
        }
        gen["ok"] = len(answer) >= MIN_ANSWER_CHARS
        gen["error"] = "" if gen["ok"] else f"answer too short ({len(answer)} chars)"
        gen["sample"] = answer[:300]
    except Exception as exc:  # noqa: BLE001
        gen = {"ok": False, "latency_s": round(time.monotonic() - t0, 1),
               "context_window": ctx, "error": _err(exc)}
    entry["generation"] = gen
    entry["ok"] = gen["ok"]
    if not gen["ok"]:
        entry.update(error=gen["error"], failed_stage="generation")
    return entry


# --------------------------------------------------------------------------- #
# background prober (server)
# --------------------------------------------------------------------------- #
class Prober:
    """Probes models in the background, a few at a time per provider."""

    def __init__(self, llm_getter, store_getter, health: HealthStore):
        self._llm_getter = llm_getter
        self._store_getter = store_getter
        self.health = health
        self._pool = cf.ThreadPoolExecutor(max_workers=8, thread_name_prefix="probe")
        self._sems = {p: threading.Semaphore(n) for p, n in PROVIDER_SLOTS.items()}
        self._pending: set[str] = set()
        self._lock = threading.Lock()
        self._prompts = None

    def _builder(self) -> PromptBuilder:
        with self._lock:
            if self._prompts is None:
                self._prompts = PromptBuilder(self._store_getter())
            return self._prompts

    def schedule(self, provider: str, model: str) -> bool:
        k = key(provider, model)
        with self._lock:
            if k in self._pending:
                return False
            self._pending.add(k)
        self._pool.submit(self._run, provider, model)
        return True

    def _run(self, provider: str, model: str) -> None:
        sem = self._sems.setdefault(provider, threading.Semaphore(2))
        try:
            with sem:
                entry = probe(self._llm_getter(), self._builder(), provider, model)
            self.health.put(entry)
            logger.info("model probe %s::%s -> %s %s", provider, model,
                        "ok" if entry["ok"] else "FAILED", entry.get("error") or "")
        except Exception:  # noqa: BLE001
            logger.exception("model probe %s::%s crashed", provider, model)
        finally:
            with self._lock:
                self._pending.discard(key(provider, model))

    def checking(self) -> int:
        with self._lock:
            return len(self._pending)

    def is_pending(self, provider: str, model: str) -> bool:
        with self._lock:
            return key(provider, model) in self._pending


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def catalog(llm, providers: list[str], force_ac: bool = False) -> list[tuple[str, str]]:
    """(provider, model) pairs the chat's model menu can offer."""
    from agents import ui_lanes

    api = llm._api
    out = []
    names = {p.name for p in api.providers}
    if "fau" in providers and "fau" in names:
        out += [("fau", m) for m in api.list_fau_models()
                if not re.search(r"embed|rerank", m, re.I)]
    if "nvidia" in providers and "nvidia" in names:
        out += [("nvidia", m["id"]) for m in api.list_nvidia_free_models()]
    if "academiccloud" in providers and "academiccloud" in names:
        out += [("academiccloud", m["id"]) for m in ui_lanes.academic_catalog(force_ac)]
    if "groq" in providers and "groq" in names:
        out += [("groq", m) for m in ui_lanes.GROQ_MODELS]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--providers", default="fau,nvidia,academiccloud,groq")
    ap.add_argument("--model", action="append", help="probe only these ids")
    args = ap.parse_args()
    os.environ.setdefault("LLM_PROVIDERS", "fau,nvidia")
    os.environ["ONTOLOGY_GRAPH"] = "v4"
    logging.basicConfig(level=logging.WARNING)
    import sys
    sys.path.insert(0, str(REPO_ROOT))
    from agents.graph_walk import GraphStore
    from agents.llm import get_llm

    llm = get_llm()
    llm.enable_ui_lanes()
    pairs = catalog(llm, args.providers.split(","))
    if args.model:
        pairs = [(p, m) for p, m in pairs if m in args.model]
    store = GraphStore()
    prompts = PromptBuilder(store)
    health = HealthStore()
    sems = {p: threading.Semaphore(n) for p, n in PROVIDER_SLOTS.items()}

    def run(pair):
        p, m = pair
        with sems[p]:
            e = probe(llm, prompts, p, m)
        health.put(e)
        g = e.get("generation") or {}
        c = g.get("citations") or {}
        print(f"{'OK  ' if e['ok'] else 'FAIL'} {p:13s} {m:46s} "
              f"json {e.get('structured', {}).get('latency_s', '-'):>5}s  "
              f"gen {g.get('latency_s', '-'):>5}s  ctx {g.get('context_window', '-')}  "
              f"cites {c.get('valid', '-')}/{c.get('markers', '-')} "
              f"blocks {c.get('blocks_cited', '-')}/{c.get('blocks', '-')} "
              f"auto {c.get('auto_added', '-')}  {e.get('error', '')[:120]}",
              flush=True)
        return e

    print(f"probing {len(pairs)} models", flush=True)
    with cf.ThreadPoolExecutor(max_workers=10) as ex:
        results = list(ex.map(run, pairs))
    store.close()
    ok = sum(e["ok"] for e in results)
    print(f"\n{ok}/{len(results)} models passed -> {HEALTH_FILE}")


if __name__ == "__main__":
    main()

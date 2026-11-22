"""
FastAPI backend for the Agentic RAG chat UI — Agentic_Pipeline.md "Chat UI".

Endpoints:
- POST /api/query   {query, use_llm_orchestration, session_id?} → runs the
  agentic pipeline; the frontend receives progress events via the SSE
  stream /api/events/{run_id}. A stable session_id carries agent memory:
  prior Q/A turns of the same chat session are fed to the Orchestrator's
  decomposition and the Generator so recurrent follow-up questions
  resolve against the previous context.
- GET  /api/events/{run_id}  → SSE stream of pipeline events (TODO statuses,
  live graph trajectories via graph_done, Vector-Retriever L1 rankings via
  vector_l1_done, ontology path, final result)
- GET  /api/run/{run_id}     → final result JSON (answer + citations)
- GET  /api/ontology/parents → the 66-parent catalog (for UI hints)
- GET  /api/health           → liveness + the pipeline's effective switches
- GET  /api/models           → the model menu: per provider the models whose
  last probe passed (api/model_health.py), the ones being probed, the removed
  ones with their error
- POST /api/models/refresh   → refetch the catalogs and re-probe
- POST /api/session/reset    → forget a session's memory (fresh context)
- POST /api/shutdown         → graceful self-shutdown (used by --shutdown)

The pipeline runs in a background thread (the pipeline itself is parallel
inside); events are queued per run_id so the SSE stream never blocks the run.

Run (inside the venv):

    uvicorn api.main:app --port 8070                     # start server
    uvicorn api.main:app --port 8070 --shutdown         # stop the running server
    uvicorn api.main:app --port 8070 --status           # check whether it runs

The shutdown flag works by POSTing to /api/shutdown on the already-running
instance (pid + port resolved from the pidfile); it does NOT start a server.
A pidfile (`api/api.pid`) is written at startup and removed on exit.
"""

from __future__ import annotations

import atexit
import logging
import os
import queue
import re
import signal
import sys
import threading
import time
import uuid
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from api.chat_citations import (AnswerFilter, AutoCiter, auto_citations,
                                strip_citations, strip_reasoning,
                                with_citation_reminder)

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# The chat UI always serves Ontology v4.3 (Aura "Ontology_v4"); the other
# ONTOLOGY_GRAPH arms (v2 flat ablation, v3) are eval-only
# (Enhanced-Ontology.md §14). Pinned before any agents module reads it, so an
# inherited shell value cannot switch the server's graph.
CHAT_ONTOLOGY_GRAPH = "v4"
_INHERITED_GRAPH = os.environ.get("ONTOLOGY_GRAPH")
os.environ["ONTOLOGY_GRAPH"] = CHAT_ONTOLOGY_GRAPH
# The chat's providers are the menu's: FAU + NVIDIA (Groq and AcademicCloud
# come as lanes, agents/ui_lanes.py); no Cerebras / OpenRouter / ORCAROUTER.
CHAT_LLM_PROVIDERS = "fau,nvidia"
_INHERITED_PROVIDERS = os.environ.get("LLM_PROVIDERS")
os.environ["LLM_PROVIDERS"] = CHAT_LLM_PROVIDERS
# The chat serves the retrieval pipeline's CODE defaults — the fixes flipped
# on 2026-11-09/11 (gated Tier-2 triage, 2 chunks per file, probe pins,
# positive author filter, source TODOs, TODO dependencies, contextual dense
# Layer-2 lane) with the measured-and-rejected ones off (summary lane,
# contextual BM25, MaxSim length correction). A switch exported in the
# launching shell (an A/B leftover) is dropped before the agents read it;
# CHAT_KEEP_SWITCH_ENV=1 keeps such overrides on purpose.
PIPELINE_SWITCHES = (
    "TIER2_TRIAGE", "TIER2_GATE_RANK", "TIER2_CALLS", "TIER2_MAX_CONCURRENT",
    "TIER2_CHUNK_MAX_CHARS", "L2_FILE_CHUNK_CAP", "AUTHOR_FILTER_POSITIVE",
    "PROBE_PIN_TOP", "ORCH_SOURCE_TODOS", "ORCH_TODO_DEPENDENCIES",
    "L2_CONTEXT_DENSE", "L2_CONTEXT_BM25", "L2_SUMMARY_LANE",
    "L2_SUMMARY_WEIGHT", "L2_MAXSIM_NORM", "L2_MAXSIM_SIGMA",
    "L2_RERANK_FUSION_WEIGHT", "RERANK_K", "FILE_SELECT_MAX", "GRAPH_CONTEXT",
    "GRAPH_LANE", "CAUSAL_HINTS", "GENERATOR_CONTEXT_CHARS", "FUSION_METHOD",
    "LINK_LOSS_MODE", "CAUSAL_WEIGHT_MODE", "RELATED_WEIGHT_MODE",
    "HIERARCHY_WEIGHT_MODE", "FILE_WEIGHT_MODE", "CHILD_WEIGHT_SOURCE",
    "CONCEPT_VECTOR_MODE", "STRONG_MODEL", "REFLECTOR_MODEL",
)
_IGNORED_SWITCHES: dict[str, str] = {}
if os.environ.get("CHAT_KEEP_SWITCH_ENV", "").strip().lower() not in (
        "1", "true", "yes", "on"):
    for _k in PIPELINE_SWITCHES:
        if _k in os.environ:
            _IGNORED_SWITCHES[_k] = os.environ.pop(_k)

logging.basicConfig(level=logging.INFO)
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger("api")
if (_INHERITED_GRAPH or CHAT_ONTOLOGY_GRAPH).lower() != CHAT_ONTOLOGY_GRAPH:
    logger.warning("ONTOLOGY_GRAPH=%s ignored: the chat server always "
                   "serves Ontology v4.3", _INHERITED_GRAPH)
if _INHERITED_PROVIDERS and _INHERITED_PROVIDERS != CHAT_LLM_PROVIDERS:
    logger.warning("LLM_PROVIDERS=%s ignored: the chat uses %s (+ Groq / "
                   "AcademicCloud lanes)", _INHERITED_PROVIDERS, CHAT_LLM_PROVIDERS)
for _k, _v in _IGNORED_SWITCHES.items():
    logger.warning("%s=%s ignored: the chat serves the pipeline's defaults "
                   "(CHAT_KEEP_SWITCH_ENV=1 keeps it)", _k, _v)

from agents.state_dir import state_path  # noqa: E402

# runtime state: CHAT_STATE_DIR relocates the pidfile (agents/state_dir.py);
# CHAT_HOST / CHAT_PORT set the address of `python -m api.main` (the Docker
# image serves on 0.0.0.0)
PIDFILE = state_path(REPO_ROOT / "api" / "api.pid")
DEFAULT_HOST = os.getenv("CHAT_HOST", "127.0.0.1")
DEFAULT_PORT = int(os.getenv("CHAT_PORT", "8070"))

app = FastAPI(title="Ontology-Guided Agentic RAG")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

_RUNS: dict[str, dict] = {}          # run_id -> run record
_QUEUE: dict[str, queue.Queue] = {}  # run_id -> event queue
_SESSIONS: dict[str, list[dict]] = {}  # session_id -> [{query, answer}, …]
_SESSION_MAX_TURNS = 20
_LOCK = threading.Lock()
_PIPE = None
_PIPE_LOCK = threading.Lock()
_SHUTDOWN_REQUESTED = threading.Event()
# one run at a time on the shared pipeline: a prompt sent right after Stop
# waits until the stopped run has unwound (its cancel flag must not be
# cleared under it, nor its callbacks crossed with the new run's)
_RUN_LOCK = threading.Lock()
_LANES_LOCK = threading.Lock()
_LANES_READY = False

from api.model_health import PERMANENT_ERROR, HealthStore, Prober  # noqa: E402

_HEALTH = HealthStore()
_PROBER: Prober | None = None
_PROBER_LOCK = threading.Lock()
_SELECTION_NOTE = ""                 # why the saved model was replaced
# the menu's preferred default when the saved model failed its probe
_DEFAULT_CHOICES = (("fau", "gpt-oss-120b"),
                    ("fau", "deepseek-ai/DeepSeek-V4-Flash-0731"))


class _RunLogHandler(logging.Handler):
    """Forwards the pipeline's own log records (INFO+ of the agents and
    retrieval modules, WARNING+ of the LLM transport) to the running
    query's SSE stream — the chat's live pipeline log. No LLM involved."""

    _PREFIXES = ("agents.", "retrieval.", "fau_llm_api", "llm_lanes_v6")

    def __init__(self, run_id: str):
        super().__init__(level=logging.INFO)
        self.run_id = run_id

    def filter(self, record: logging.LogRecord) -> bool:
        if not record.name.startswith(self._PREFIXES):
            return False
        if record.name.startswith(("fau_llm_api", "llm_lanes_v6")):
            return record.levelno >= logging.WARNING
        return True

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = record.getMessage()
        except Exception:  # noqa: BLE001
            return
        _push(self.run_id, {
            "type": "log", "run_id": self.run_id,
            "level": record.levelname.lower(),
            "source": record.name.rsplit(".", 1)[-1],
            "msg": msg[:400], "ts": record.created,
        })


def _llm():
    """The process LLM client with the UI-only Groq / AcademicCloud
    providers installed (once)."""
    global _LANES_READY
    from agents.llm import get_llm

    llm = get_llm()
    with _LANES_LOCK:
        if not _LANES_READY:
            try:
                llm.enable_ui_lanes()
            except Exception:  # noqa: BLE001
                logger.exception("Groq / AcademicCloud providers unavailable")
            _LANES_READY = True
            _restore_selection(llm)
            _check_selection(llm)
    return llm


def _register(llm, model: str, provider: str) -> bool:
    """Make ``model`` servable on ``provider``: a model whose probe passed
    needs no live-catalog check (a hung catalog must not block a choice
    the probe already verified)."""
    healthy = _HEALTH.status(provider, model) in ("ok", "stale")
    return llm._api.register_model(model, provider, validate=not healthy)


def _restore_selection(llm) -> None:
    """The saved model (``.pipeline_model.json``), pinned — also when its
    provider's catalog was unreachable while the client started."""
    from agents.llm import _load_model_selection

    saved = _load_model_selection()
    if not saved:
        return
    model, provider = saved
    if llm.current_model() == model and llm.selected_provider == provider \
            and llm._api.pins.get(model) == provider:
        return
    if _HEALTH.status(provider, model) == "fail":
        llm.selected_provider = provider          # _check_selection replaces it
        llm.strong = model
        return
    if _register(llm, model, provider) and llm.apply_model(
            model, provider=provider, persist=False, pin=True):
        logger.info("saved model restored: %s (%s)", model, provider)


def _check_selection(llm) -> None:
    """A saved model whose last probe failed would fail every chat call:
    switch to the first healthy default instead (the menu says why)."""
    global _SELECTION_NOTE
    model, provider = llm.current_model(), llm.selected_provider
    if not provider or _HEALTH.status(provider, model) != "fail":
        return
    err = (_HEALTH.get(provider, model) or {}).get("error", "")
    for prov, mid in _DEFAULT_CHOICES:
        if _HEALTH.status(prov, mid) in ("ok", "stale") and \
                _register(llm, mid, prov) and \
                llm.apply_model(mid, provider=prov, persist=True, pin=True):
            _SELECTION_NOTE = (f"{model} ({provider}) hat die Modellprüfung nicht "
                               f"bestanden ({err[:160]}); stattdessen {mid} ({prov}).")
            logger.warning("saved model %s (%s) failed its probe — using %s (%s)",
                           model, provider, mid, prov)
            return


def _prober() -> Prober:
    global _PROBER
    with _PROBER_LOCK:
        if _PROBER is None:
            _PROBER = Prober(_llm, lambda: get_pipeline().store, _HEALTH)
        return _PROBER


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _write_pidfile(host: str, port: int) -> None:
    """Write our pid — but NEVER clobber a live foreign server's pidfile
    (a second start that fails on the port bind must not orphan the first
    server's registration)."""
    rec = _read_pidfile()
    if rec and rec[0] != os.getpid():
        try:
            os.kill(rec[0], 0)
            logger.warning(
                "pidfile belongs to live pid %s — not overwriting", rec[0]
            )
            return
        except OSError:
            pass  # stale — safe to replace
    PIDFILE.parent.mkdir(parents=True, exist_ok=True)
    PIDFILE.write_text(f"{os.getpid()}\t{host}\t{port}\n")


def _read_pidfile() -> tuple[int, str, int] | None:
    try:
        pid, host, port = PIDFILE.read_text().split()
        return int(pid), host, int(port)
    except (OSError, ValueError):
        return None


def _remove_pidfile() -> None:
    try:
        PIDFILE.unlink(missing_ok=True)
    except OSError:
        pass


def _is_running() -> tuple[int, str, int] | None:
    """Return (pid, host, port) if a live server owns the pidfile, else None."""
    rec = _read_pidfile()
    if rec is None:
        return None
    pid = rec[0]
    try:
        os.kill(pid, 0)  # signal 0 = liveness probe, no actual signal sent
    except OSError:
        return None       # stale pidfile
    return rec


def get_pipeline():
    global _PIPE
    with _PIPE_LOCK:
        if _PIPE is None:
            from agents import graph_walk, reasoning_context
            from agents.orchestrator import AgenticPipeline

            # guard: an agents module imported before the pin would carry
            # another graph
            if (graph_walk.ONTOLOGY_GRAPH != CHAT_ONTOLOGY_GRAPH
                    or reasoning_context.NODES_ARTIFACT.name != "v4_nodes.json"):
                raise RuntimeError(
                    "chat server must serve Ontology v4.3, got "
                    f"ONTOLOGY_GRAPH={graph_walk.ONTOLOGY_GRAPH} "
                    f"({reasoning_context.NODES_ARTIFACT.name})")
            pipe = AgenticPipeline(progress_callback=None)
            # the chat's Generator gets the citation-format reminder; the
            # eval runners build their prompts from the class, unchanged
            pipe._generation_prompts = with_citation_reminder(
                pipe._generation_prompts)
            _PIPE = pipe
        return _PIPE


def effective_switches(pipe) -> dict:
    """The retrieval switches the running pipeline applies (as the v7_ext
    runner records them) and any switched-on Layer-2 part not ready."""
    import agents.graph_retriever_agent as g
    import agents.reflector_agent as r
    import retrieval.layer2_retriever as l2m

    l2 = pipe.vector_agent.layer2
    sw = {
        "ONTOLOGY_GRAPH": f"{CHAT_ONTOLOGY_GRAPH} (Ontology v4.3)",
        "GRAPH_LANE": pipe.graph_lane, "GRAPH_CONTEXT": pipe.graph_context,
        "CAUSAL_HINTS": pipe.causal_hints,
        "TIER2_TRIAGE": pipe.tier2_triage,
        "TIER2_GATE_RANK": pipe.TIER2_GATE_RANK if pipe.tier2_triage == "gated" else None,
        "L2_FILE_CHUNK_CAP": pipe.l2_file_cap,
        "PROBE_PIN_TOP": g.PROBE_PIN_TOP,
        "AUTHOR_FILTER_POSITIVE": g.AUTHOR_FILTER_POSITIVE,
        "ORCH_SOURCE_TODOS": pipe.source_todos,
        "ORCH_TODO_DEPENDENCIES": pipe.todo_dependencies,
        "L2_CONTEXT_DENSE": l2.dense_collection == l2.ctx_collection,
        "L2_CONTEXT_BM25": l2.bm25_collection == l2.ctx_collection,
        "L2_SUMMARY_LANE": l2.summary_lane,
        "L2_MAXSIM_NORM": bool(l2.sigma),
        "FILE_SELECT_MAX": r.FILE_SELECT_MAX,
        "TIER2_CALLS": r.TIER2_CALLS or f"per model {r.TIER2_CALLS_BY_MODEL}",
    }
    missing = [name for name, wanted, got in (
        ("L2_CONTEXT_DENSE", l2m.CONTEXT_DENSE, sw["L2_CONTEXT_DENSE"]),
        ("L2_CONTEXT_BM25", l2m.CONTEXT_BM25, sw["L2_CONTEXT_BM25"]),
        ("L2_SUMMARY_LANE", l2m.SUMMARY_LANE, sw["L2_SUMMARY_LANE"]),
        ("L2_MAXSIM_NORM", l2m.MAXSIM_NORM, sw["L2_MAXSIM_NORM"])) if wanted and not got]
    return {"switches": sw, "not_ready": missing}


_WARMUP = {"state": "pending", "error": ""}


def _warm_up() -> None:
    """Build the pipeline (graph snapshot, embedders, Layer 2) at startup,
    so the first question does not pay for it and /api/health can report
    the effective switches."""
    _WARMUP["state"] = "loading"
    try:
        info = effective_switches(get_pipeline())
        _WARMUP.update(state="ready", **info)
        if info["not_ready"]:
            logger.warning("Layer-2 parts switched on but not ready: %s",
                           info["not_ready"])
        _llm()
    except Exception as exc:  # noqa: BLE001
        logger.exception("pipeline warm-up failed")
        _WARMUP.update(state="error", error=f"{type(exc).__name__}: {exc}")


# --------------------------------------------------------------------------- #
# server lifecycle
# --------------------------------------------------------------------------- #
@app.on_event("startup")
def _on_startup() -> None:
    """Write the pidfile when uvicorn imports+serves this app directly
    (`uvicorn api.main:app ...`). Safe under --reload workers too: the pid
    recorded is the serving process's."""
    _write_pidfile(DEFAULT_HOST, _port_from(list(sys.argv[1:])))
    logger.info("api ready (pid %s)", os.getpid())
    threading.Thread(target=_warm_up, daemon=True, name="warm-up").start()


@app.on_event("shutdown")
def _on_shutdown() -> None:
    """Guaranteed cleanup on graceful shutdown (SIGTERM via --shutdown,
    CTRL+C, uvicorn's own stop): close the Neo4j driver, remove the pidfile.
    (atexit alone is unreliable here — uvicorn's exit path may bypass it.)"""
    logger.info("shutting down (pid %s) — cleaning up", os.getpid())
    _cleanup()


def _cleanup() -> None:
    """Best-effort resource cleanup on shutdown (never raises). Removes the
    pidfile ONLY if it still belongs to this process (a failed second start
    must not delete the running server's registration)."""
    try:
        if _PIPE is not None and _PIPE.store is not None:
            _PIPE.store.close()
    except Exception:  # noqa: BLE001
        pass
    rec = _read_pidfile()
    if rec is None or rec[0] == os.getpid():
        _remove_pidfile()


atexit.register(_cleanup)


class QueryBody(BaseModel):
    query: str
    use_llm_orchestration: bool = True
    session_id: str | None = None


def _push(run_id: str, event: dict):
    with _LOCK:
        q = _QUEUE.get(run_id)
    if q:
        q.put(event)


def _session_history(session_id: str | None) -> list[dict]:
    """Prior turns of this chat session (agent memory for follow-ups)."""
    if not session_id:
        return []
    with _LOCK:
        return list(_SESSIONS.get(session_id) or [])


def _session_remember(session_id: str | None, query: str, answer: str) -> None:
    if not session_id:
        return
    with _LOCK:
        turns = _SESSIONS.setdefault(session_id, [])
        turns.append({"query": query, "answer": answer})
        if len(turns) > _SESSION_MAX_TURNS:
            del turns[: len(turns) - _SESSION_MAX_TURNS]


def _run_pipeline(run_id: str, query: str, use_llm: bool, session_id: str | None):
    with _RUN_LOCK:
        with _LOCK:
            stopped = _RUNS.get(run_id, {}).get("status") == "cancelled"
        if stopped:   # stopped while queued behind the previous run
            _push(run_id, {"type": "cancelled", "run_id": run_id,
                           "stage": "queued"})
            _push(run_id, {"type": "final", "run_id": run_id,
                           "cancelled": True})
            _push(run_id, None)
            return
        _run_pipeline_locked(run_id, query, use_llm, session_id)


def _run_pipeline_locked(run_id: str, query: str, use_llm: bool,
                         session_id: str | None):
    from agents.llm import LlmCancelled
    from agents.orchestrator import AgenticPipeline, PipelineCancelled

    # the answer stream as the chat shows it: reasoning (<think>) hidden,
    # and paragraphs the model left uncited backfilled from the evidence
    # (api/chat_citations.py) as soon as they are complete
    ans = {"filter": AnswerFilter(), "citer": None}

    def push(event: dict):
        event["run_id"] = run_id
        _push(run_id, event)

    def stream_cites(final: bool = False):
        citer = ans["citer"]
        if citer is not None:
            for c in citer.update(ans["filter"].sent, final=final):
                push({"type": "auto_cite", **c})

    def answer_events(events: list[dict]):
        for ev in events:
            if ev["type"] == "answer_replace" and ans["citer"] is not None:
                ans["citer"] = AutoCiter(ans["citer"].chunks)
                push({"type": "auto_cite_reset"})
            push(ev)

    def cb(event: dict):
        kind = event.get("type")
        if kind == "citations":
            ans["citer"] = AutoCiter(event.get("citations") or [])
        elif kind == "answer_token":
            answer_events(ans["filter"].feed(event.get("token") or ""))
            stream_cites()
            return
        elif kind == "generated":
            answer_events(ans["filter"].flush())
            stream_cites(final=True)
        push(event)

    pipeline = get_pipeline()
    pipeline.progress_callback = cb
    pipeline.use_llm_orchestration = use_llm
    llm = _llm()
    pipeline._cancel_event.clear()
    # every LLM call of this run goes through the selected model on its
    # selected provider only; failed calls stream into the chat
    llm.pin_selection()
    def on_llm_error(err: dict):
        _push(run_id, {"type": "llm_error", "run_id": run_id, **err})
        # a model that is gone (404 / 410 / unknown id) leaves the menu now
        if err.get("provider") and PERMANENT_ERROR.search(err.get("error") or ""):
            _HEALTH.mark_failed(err["provider"], err.get("model") or "",
                                err.get("error") or "", stage="run")

    llm.error_callback = on_llm_error
    log_handler = _RunLogHandler(run_id)
    logging.getLogger().addHandler(log_handler)
    try:
        history = _session_history(session_id)
        result = pipeline.run(query, history=history)
        # the final answer as shown: reasoning removed, backfilled citations
        # for its uncited paragraphs (positions index the cleaned answer)
        result["answer"] = strip_reasoning(result.get("answer") or "")
        result["auto_citations"] = auto_citations(
            result["answer"], result.get("citations") or [])
        result["model"] = {"id": llm.current_model(),
                           "provider": llm.selected_provider}
        with _LOCK:
            stopped = _RUNS.get(run_id, {}).get("status") == "cancelled"
        if not stopped:   # a stopped / reset run never enters the memory
            # without its [n]: those numbers point into THIS run's evidence
            # and would mislead the next run's Generator
            _session_remember(session_id, query,
                              strip_citations(result["answer"]))
        with _LOCK:
            _RUNS[run_id] = {
                "run_id": run_id, "status": "done", "result": result,
                "session_id": session_id,
            }
        _push(run_id, {"type": "final", "run_id": run_id})
    except (PipelineCancelled, LlmCancelled) as exc:
        logger.info("run %s cancelled by user: %s", run_id, exc)
        with _LOCK:
            _RUNS[run_id] = {
                "run_id": run_id, "status": "cancelled",
                "error": "abgebrochen", "session_id": session_id,
            }
        _push(run_id, {"type": "cancelled", "run_id": run_id,
                       "stage": str(exc)})
        _push(run_id, {"type": "final", "run_id": run_id,
                       "cancelled": True})
    except Exception as exc:  # noqa: BLE001
        logger.exception("run failed")
        with _LOCK:
            _RUNS[run_id] = {
                "run_id": run_id, "status": "error", "error": str(exc),
            }
        _push(run_id, {"type": "run_error", "run_id": run_id,
                       "model": llm.current_model(),
                       "provider": llm.selected_provider,
                       "error": f"{type(exc).__name__}: {exc}"[:600]})
        _push(run_id, {"type": "final", "run_id": run_id, "error": str(exc)})
    finally:
        logging.getLogger().removeHandler(log_handler)
        llm.error_callback = None
        pipeline.progress_callback = None
        pipeline._cancel_event.clear()   # ready for the next run
        with _LOCK:
            q = _QUEUE.get(run_id)
        if q:
            q.put(None)  # terminate SSE


# --------------------------------------------------------------------------- #
# endpoints
# --------------------------------------------------------------------------- #
@app.post("/api/query")
def start_query(body: QueryBody):
    if not body.query.strip():
        raise HTTPException(400, "empty query")
    run_id = uuid.uuid4().hex[:12]
    session_id = body.session_id or run_id   # new session per first question
    with _LOCK:
        _QUEUE[run_id] = queue.Queue()
        _RUNS[run_id] = {"run_id": run_id, "status": "running",
                         "session_id": session_id}
    threading.Thread(
        target=_run_pipeline,
        args=(run_id, body.query, body.use_llm_orchestration, session_id),
        daemon=True,
    ).start()
    return {"run_id": run_id, "session_id": session_id}


@app.get("/api/events/{run_id}")
def events(run_id: str):
    with _LOCK:
        q = _QUEUE.get(run_id)
        rec = _RUNS.get(run_id)
    if rec is None:
        raise HTTPException(404, "unknown run")
    if q is None:
        # finished run (restart case): stream final only
        import json

        def fin():
            yield (
                "data: "
                + json.dumps({"type": "final", "run_id": run_id})
                + "\n\n"
            )
        return StreamingResponse(fin(), media_type="text/event-stream")

    def gen():
        import json

        while True:
            if _SHUTDOWN_REQUESTED.is_set():
                break
            try:
                item = q.get(timeout=30)
            except queue.Empty:
                yield ": keepalive\n\n"
                continue
            if item is None:
                break
            yield f"data: {json.dumps(item, ensure_ascii=False, default=str)}\n\n"
        # stream the final result payload as the last event
        with _LOCK:
            rec = _RUNS.get(run_id, {})
        if rec.get("result"):
            yield f"data: {json.dumps({'type': 'result', 'run_id': run_id, 'result': rec['result']}, ensure_ascii=False, default=str)}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.get("/api/run/{run_id}")
def get_run(run_id: str):
    with _LOCK:
        rec = _RUNS.get(run_id)
    if rec is None:
        raise HTTPException(404, "unknown run")
    return rec


@app.get("/api/ontology/parents")
def parents():
    pipeline = get_pipeline()
    return {"parents": pipeline.graph_agent.catalog()}


@app.get("/api/health")
def health():
    """Liveness + the pipeline the chat serves: its effective retrieval
    switches (after warm-up) and any shell override that was dropped."""
    return {"ok": True, "ts": time.time(), "pid": os.getpid(),
            "ontology_graph": CHAT_ONTOLOGY_GRAPH,
            "llm_providers": CHAT_LLM_PROVIDERS,
            "pipeline": _WARMUP.get("state"),
            "pipeline_error": _WARMUP.get("error") or None,
            "switches": _WARMUP.get("switches"),
            "not_ready": _WARMUP.get("not_ready") or [],
            "ignored_env": sorted(_IGNORED_SWITCHES)}


# --------------------------------------------------------------------------- #
# Model selection (UI) — live catalogs, filtered by the model probes.
# The menu offers (user directives 2026-10-20 / 2026-11-12): FAU chat models
# (no embedding / reranker ids), NVIDIA NIM free models, every model in
# AcademicCloud's live catalog, Groq (qwen3.8-27b, gpt-oss-120b / -20b) —
# each only while its last probe passed (api/model_health.py); untested or
# week-old models are probed in the background and appear once they pass.
# --------------------------------------------------------------------------- #
_MODEL_CACHE: dict = {"fau": [], "nvidia": [], "academiccloud": [],
                      "groq": [], "ts": 0.0}
_MODEL_CACHE_TTL = 300.0          # seconds; Refresh bypasses it
_MENU_PROVIDERS = ("fau", "nvidia", "academiccloud", "groq")
_REPROBE_AFTER_S = 6 * 3600.0     # Refresh re-probes passes older than this


def _model_catalog(force: bool = False) -> dict:
    """The providers' raw catalogs (cached 5 min; ``force`` refetches,
    AcademicCloud's included — one counted request)."""
    now = time.time()
    cached_any = any(_MODEL_CACHE[k] for k in _MENU_PROVIDERS)
    if not force and now - _MODEL_CACHE["ts"] < _MODEL_CACHE_TTL and cached_any:
        return _MODEL_CACHE
    from agents import ui_lanes

    api = _llm()._api
    names = {p.name for p in api.providers}
    try:
        # chat models only: embedding / reranker endpoints cannot drive
        # the pipeline
        fau = [{"id": m, "display": m.split("/")[-1], "provider": "fau"}
               for m in api.list_fau_models()
               if not re.search(r"embed|rerank", m, re.I)]
    except Exception:  # noqa: BLE001
        fau = _MODEL_CACHE["fau"]
    try:
        nim = [{**m, "display": m["id"].split("/")[-1], "provider": "nvidia"}
               for m in api.list_nvidia_free_models()]
    except Exception:  # noqa: BLE001
        nim = _MODEL_CACHE["nvidia"]
    ac = [{"id": m["id"], "display": m.get("name") or m["id"],
           "provider": "academiccloud"}
          for m in ui_lanes.academic_catalog(force)] \
        if "academiccloud" in names else []
    ac_ids = {m["id"] for m in ac}
    ac_provider = next((p for p in api.providers if p.name == "academiccloud"), None)
    if ac_provider is not None:          # new catalog ids become servable
        for mid in ac_ids:
            ac_provider.models.setdefault(mid, [mid])
    groq = [{"id": m, "display": m.split("/")[-1], "provider": "groq"}
            for m in ui_lanes.GROQ_MODELS] if "groq" in names else []
    _MODEL_CACHE.update({"fau": fau, "nvidia": nim, "academiccloud": ac,
                         "groq": groq, "ts": now})
    return _MODEL_CACHE


def _health_view(entry: dict | None) -> dict:
    g = (entry or {}).get("generation") or {}
    c = g.get("citations") or {}
    return {"checked": (entry or {}).get("ts"),
            "answer_s": g.get("latency_s"), "first_token_s": g.get("first_token_s"),
            "cites": c.get("valid"), "blocks": c.get("blocks"),
            "blocks_cited": c.get("blocks_cited")}


def _menu(cat: dict, reprobe_older_than: float | None = None) -> dict:
    """The menu: per provider the models whose last probe passed; untested,
    week-old (or, on Refresh, older than ``reprobe_older_than``) and failed
    ones are (re-)probed in the background."""
    from agents import ui_lanes

    prober = _prober()
    now = time.time()
    out: dict = {}
    offered = set()
    for prov in _MENU_PROVIDERS:
        items = []
        for m in cat.get(prov, []):
            offered.add((prov, m["id"]))
            status = _HEALTH.status(prov, m["id"])
            entry = _HEALTH.get(prov, m["id"])
            age = now - float((entry or {}).get("ts", 0))
            if status in ("unknown", "stale") or (
                    reprobe_older_than is not None and age > reprobe_older_than):
                prober.schedule(prov, m["id"])
            if status in ("ok", "stale"):
                items.append({**m, "health": _health_view(entry)})
        out[prov] = items
    out["checking"] = prober.checking()
    out["removed"] = [f for f in _HEALTH.failures()
                      if (f["provider"], f["model"]) in offered]
    out["limits"] = {"academiccloud": ui_lanes.academic_usage()}
    return out


def _menu_response(cat: dict, **kw) -> dict:
    llm = _llm()
    return {**_menu(cat, **kw),
            "selected": llm.current_model(),
            "selected_provider": llm.selected_provider,
            "selection_note": _SELECTION_NOTE}


@app.get("/api/models")
def list_models():
    """The model menu (catalogs cached ≤ 5 min, probe-filtered)."""
    return _menu_response(_model_catalog())


@app.post("/api/models/refresh")
def refresh_models():
    """UI 'Refresh': refetch every catalog and re-probe in the background
    the failed models and the passes older than six hours."""
    return _menu_response(_model_catalog(force=True),
                          reprobe_older_than=_REPROBE_AFTER_S)


class ModelSelection(BaseModel):
    model: str
    provider: str = "fau"   # "fau" | "nvidia" | "academiccloud" | "groq"


@app.post("/api/model")
def select_model(body: ModelSelection):
    """Set the pipeline-wide model for this session AND persist it as the
    new default (later page loads / server restarts reuse it)."""
    llm = _llm()
    if _HEALTH.status(body.provider, body.model) == "fail":
        err = (_HEALTH.get(body.provider, body.model) or {}).get("error", "")
        raise HTTPException(400, f"model {body.model!r} failed its probe on "
                                 f"{body.provider!r}: {err[:200]}")
    ok = _register(llm, body.model, body.provider) \
        and llm.apply_model(body.model, provider=body.provider, persist=True,
                            pin=True)
    if not ok:
        raise HTTPException(400, f"model {body.model!r} not usable on "
                                 f"provider {body.provider!r}")
    # the Reflector's cached pipeline instance follows via live role lookup
    pipeline = get_pipeline()
    try:
        pipeline.reflector._model_override = None
        pipeline.reflector.model = body.model
    except Exception:  # noqa: BLE001
        pass
    return {"ok": True, "model": body.model, "provider": body.provider}


@app.get("/api/model")
def get_selected_model():
    llm = _llm()
    return {"model": llm.current_model(), "provider": llm.selected_provider}


@app.post("/api/cancel/{run_id}")
def cancel_run(run_id: str):
    """Stop a running pipeline (UI Stop button / Esc): the retrieval chain
    unwinds at its next stage boundary, every LLM call in flight is
    abandoned at once (HTTP clients closed, nothing more sent), and the
    next prompt can be sent right away (it starts once this run has
    unwound)."""
    with _LOCK:
        rec = _RUNS.get(run_id)
        if rec and rec.get("status") == "running":
            rec["status"] = "cancelled"   # a queued run never starts
    if rec and rec.get("status") not in ("running", "cancelled"):
        return {"ok": False, "detail": f"run {run_id} is not running"}
    get_pipeline().cancel()
    _llm().cancel_all()
    return {"ok": True, "detail": "stopped — LLM calls aborted, "
                                  "the run unwinds now"}


@app.post("/api/session/reset")
def reset_session(body: dict | None = None):
    """New session (UI "Neue Sitzung"): stop the session's running or
    queued runs (pipeline + every in-flight LLM call) and forget its
    memory — the next question starts from a blank context."""
    body = body or {}
    sid = body.get("session_id")
    stopped = []
    if sid:
        with _LOCK:
            _SESSIONS.pop(sid, None)
            for rid, rec in _RUNS.items():
                if rec.get("session_id") == sid and rec.get("status") == "running":
                    rec["status"] = "cancelled"
                    stopped.append(rid)
    if stopped:
        get_pipeline().cancel()
        _llm().cancel_all()
    return {"ok": True, "session_id": sid, "stopped_runs": stopped}


@app.post("/api/shutdown")
def shutdown():
    """Graceful self-shutdown (invoked by ``uvicorn api.main:app --shutdown``)."""
    logger.info("shutdown requested via /api/shutdown")
    _SHUTDOWN_REQUESTED.set()

    def _stop():
        time.sleep(0.5)  # let the response flush
        os.kill(os.getpid(), signal.SIGTERM)

    threading.Thread(target=_stop, daemon=True).start()
    return {"ok": True, "detail": "shutting down", "pid": os.getpid()}


# --------------------------------------------------------------------------- #
# frontend (static, no-build chat UI)
# --------------------------------------------------------------------------- #
app.mount(
    "/static",
    StaticFiles(directory=str(REPO_ROOT / "frontend")),
    name="static",
)


@app.get("/")
def index():
    # no-store: the UI is edited in place — a cached copy would hide changes
    return FileResponse(REPO_ROOT / "frontend" / "index.html",
                        headers={"Cache-Control": "no-store"})


# --------------------------------------------------------------------------- #
# CLI lifecycle: uvicorn api.main:app --port 8070 [--shutdown | --status]
#
# uvicorn's click parser rejects unknown options BEFORE importing this module,
# so the flag forms are intercepted at interpreter startup by
# `.venv/lib/python3.12/site-packages/sitecustomize.py` (auto-imported), which
# calls `run_lifecycle_flags()` below and exits before uvicorn's parser runs.
# The same function serves `python -m api.main [--shutdown|--status]`.
# --------------------------------------------------------------------------- #
LIFECYCLE_FLAGS = ("--shutdown", "--stop", "-s", "--status")


def _signal_server(host: str, port: int, path: str = "/api/shutdown") -> bool:
    """POST the shutdown endpoint on a running instance. True on success."""
    import httpx

    url = f"http://{host}:{port}{path}"
    try:
        r = httpx.post(url, timeout=5.0)
        return r.status_code == 200
    except Exception as exc:  # noqa: BLE001
        logger.debug("shutdown signal failed: %s", exc)
        return False


def _flag_value(flag: str, argv: list[str]) -> str | None:
    """Return the flag's presence/value from an argv list."""
    for a in argv:
        if a == flag or a.startswith(flag + "="):
            return a.split("=", 1)[1] if "=" in a else "1"
    return None


def _port_from(argv: list[str]) -> int:
    for i, a in enumerate(argv):
        if a == "--port" and i + 1 < len(argv):
            try:
                return int(argv[i + 1])
            except ValueError:
                pass
        if a.startswith("--port="):
            try:
                return int(a.split("=", 1)[1])
            except ValueError:
                pass
    return DEFAULT_PORT


def run_lifecycle_flags(argv: list[str] | None = None) -> int:
    """Handle --shutdown / --status. Returns a process exit code; does NOT
    start a server. Returns -1 when no lifecycle flag is present."""
    argv = list(sys.argv[1:] if argv is None else argv)
    shutdown = any(
        _flag_value(f, argv) for f in ("--shutdown", "--stop", "-s")
    )
    status = _flag_value("--status", argv)
    if not shutdown and not status:
        return -1

    port = _port_from(argv)
    rec = _is_running()

    if status and not shutdown:
        if rec:
            pid, host, rport = rec
            print(f"RUNNING  pid={pid}  http://{host}:{rport}")
            return 0
        print("NOT RUNNING (no live pidfile)")
        return 3

    if shutdown:
        if rec is None:
            # stale/absent pidfile: still try the endpoint (server may predate
            # the pidfile feature)
            if _signal_server(DEFAULT_HOST, port):
                print(f"shutdown signal sent (http://{DEFAULT_HOST}:{port})")
                return 0
            print(
                "no running server found (pidfile absent/stale and "
                f"http://{DEFAULT_HOST}:{port} did not answer /api/shutdown)"
            )
            return 3
        pid, host, rport = rec
        if pid == os.getpid():
            return 0  # never signal ourselves
        if _signal_server(host, rport):
            print(f"shutdown signal sent to pid {pid} (http://{host}:{rport})")
            return 0
        # endpoint unresponsive (hung server): force-kill via pidfile
        print(f"endpoint unresponsive — killing pid {pid}")
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        _remove_pidfile()
        print("pidfile cleaned")
        return 0


def main() -> None:
    """Module entry (`python -m api.main [flags]`): flags first, then serve."""
    code = run_lifecycle_flags()
    if code >= 0:
        raise SystemExit(code)

    host, port = DEFAULT_HOST, _port_from(list(sys.argv[1:]))
    rec = _is_running()
    if rec and rec[0] != os.getpid():
        print(
            f"ERROR: server already running (pid {rec[0]}, "
            f"http://{rec[1]}:{rec[2]}). Run with --shutdown first."
        )
        raise SystemExit(2)

    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()

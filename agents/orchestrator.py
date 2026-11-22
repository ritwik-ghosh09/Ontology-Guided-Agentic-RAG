"""
Orchestrator + Generator + LangGraph agentic pipeline — Agentic_Pipeline.md.

Flow (2026-10-18, user directive — no fusion stage):

   decompose ──► Graph_Retriever (batched over all TODOs: nominators incl.
                 the raw-chunk probe → seeds → PPR walk → reflection →
                 Stage-5 file picks)
                        │  per TODO (LangGraph fan-out, concurrent)
                        ▼
                 prior = the graph phase's final file picks
                   (alternate: Layer-1 cosine vs the 3,337 Descriptions,
                    S0 decade gate, top 40 — when the graph lane is off or
                    picked no file for the TODO)
                        ▼
                 layer2 (raw-chunk hybrid RRF inside the prior → cross-encoder)
                        ▼
                 tier2 (C-RAG scores + triage) ──► generate

- **Orchestrator** decomposes the user query into TODOs (sub-queries). The
  Graph_Retriever's final file picks are each TODO's Layer-2 prior; the
  Vector_Retriever's Layer 1 is only the alternate to the whole graph phase
  (GRAPH_LANE=0, or a TODO without graph picks). TODO status: pending →
  graph_done → retrieved → tier2_triaged → done.
- **Reflector** arbitrates seeds (in the graph branch), reflects children,
  selects each kept child's files, and runs Corrective-RAG Tier 2 (chunk
  scores). No retrieval is re-triggered (2026-10-11): chunks scored >= 3
  are kept, and of the lower ones at most 3 that the chunk probe also found
  are kept. The Tier-1 file scoring was removed (2026-10-12): nothing read
  its scores, so it never changed the chunks the Generator receives.
- **Generator** answers strictly from the final raw chunks with citations.

Latency notes (minimum-latency design):
- Both retrievers run concurrently per sub-query (ThreadPool within one
  graph node pair — LangGraph parallel branches via a single "fan-out" node).
- LLM calls use the multi-provider failover client (timeout-bounded).
- The PPR walk is a serialized AGA session (1 concurrent on free tier);
  all other stages are CPU/API-parallel.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from typing import Annotated, Any, Literal, Optional

from pydantic import BaseModel, Field

from agents.graph_retriever_agent import GraphRetrieverAgent
from agents.graph_walk import CAUSAL_DIRECTIONS, GraphStore, GraphWalker
from agents.llm import get_llm
from agents.reasoning_context import (
    DIRECTION_DE, REL_DE, ReasoningContext, build_reasoning_context,
    decade_note,
)
from agents.reflector_agent import TIER2_FALLBACK_SCORE, ReflectorAgent
from agents.vector_retriever_agent import VectorRetrieverAgent

logger = logging.getLogger(__name__)


class PipelineCancelled(Exception):
    """Raised at the next stage boundary after a user cancel (Esc).

    The pipeline checks the flag at every stage boundary (decompose →
    graph phase → per-TODO → generation) and inside the long-running
    agent loops — the whole retrieval/generation run unwinds promptly
    instead of waiting for in-flight LLM calls to finish.
    """


# --------------------------------------------------------------------------- #
# State + structured models
# --------------------------------------------------------------------------- #
class QueryDecomposition(BaseModel):
    """Orchestrator query-analysis output."""
    todos: list[str] = Field(
        default_factory=list,
        description=(
            "One retrieval TODO per DISTINCT EVENT the query asks about "
            "(1 for a question about a single event, at most 4). German, "
            "self-contained; each TODO keeps its event's time period and "
            "person names verbatim."
        ),
    )
    language: str = "de"
    intent: str = ""
    causal_directions: list[str] = Field(
        default_factory=list,
        description=(
            "One label per TODO, same order as `todos`: 'causes' (asks what "
            "caused / led to / explains the event), 'preconditions' (asks "
            "what had to exist first or made it possible), 'effects' (asks "
            "for its consequences or its influence on something), 'none' "
            "(not a causal question)."
        ),
    )
    person_names: list[str] = Field(
        default_factory=list,
        description=(
            "REAL PERSON NAMES (authors, poets, writers, artists — first "
            "and/or last name) explicitly mentioned in the query; empty "
            "when none. Verbatim from the query — no titles, no places, "
            "no works, no institutions."
        ),
    )


class SourceDecomposition(QueryDecomposition):
    """``QueryDecomposition`` with per-source TODOs (ORCH_SOURCE_TODOS,
    2026-11-09): the schema's TODO rule names works and accounts too."""
    todos: list[str] = Field(
        default_factory=list,
        description=(
            "One retrieval TODO per DISTINCT EVENT the query asks about, and "
            "one per WORK or ACCOUNT when the query asks how two or more "
            "works or accounts present something (1 for a single event in "
            "a single source, at most 4). German, self-contained; each TODO "
            "keeps its event's time period, person names and the words "
            "that identify its source verbatim."
        ),
    )


class TodoDependency(BaseModel):
    """One TODO that needs another TODO's answer first."""
    todo: int = Field(description="Number (1-based) of the TODO that needs "
                                  "another TODO's answer first.")
    needs: int = Field(description="Number (1-based) of the TODO whose "
                                   "answer it needs.")
    bridge: str = Field(default="", description=(
        "What the dependent TODO takes from that answer, in German, short "
        "(e.g. 'das Epos, das Voltaire in der Vorrede nennt')."))


_DEPENDENCY_FIELD = Field(
    default_factory=list,
    description=(
        "Only when answering one TODO requires another TODO's answer first "
        "(the question names a work, person, place or event only through "
        "the other one): one entry per such TODO. Empty when every TODO "
        "can be answered on its own."
    ),
)


class BridgeDecomposition(QueryDecomposition):
    """``QueryDecomposition`` with TODO dependencies
    (ORCH_TODO_DEPENDENCIES, 2026-11-09)."""
    dependencies: list[TodoDependency] = _DEPENDENCY_FIELD


class SourceBridgeDecomposition(SourceDecomposition):
    """Per-source TODOs with TODO dependencies."""
    dependencies: list[TodoDependency] = _DEPENDENCY_FIELD


# Deterministic causal-intent cues (German + English) — the fallback when
# the LLM decomposition is off or returns no valid label. Checked in this
# order; a TODO with both cause and consequence cues walks forwards
# ("effects"), the long-standing default.
_PRECONDITION_CUES = re.compile(
    r"voraussetzung|vorbedingung|bedingungen\s+(?:für|der|des)|"
    r"grundlagen?\s+(?:für|der|des)|(?:was|wodurch)\s+(?:machte|wurde|wurden|hat|haben|ließ)\s+(?:[\w.]+\s+){0,5}"
    r"möglich|möglich\s+gemacht|precondition|prerequisite|"
    r"made\s+.{1,60}\s+possible|conditions\s+for",
    re.IGNORECASE,
)
_CAUSE_CUES = re.compile(
    r"ursache|warum|weshalb|wieso|weswegen|wodurch|gründe?\s+(?:für|des|der)|"
    r"\banlass|auslöser|was\s+führte|was\s+hat\s+.{1,60}\s+geführt|"
    r"wie\s+kam\s+es|wie\s+konnte\s+es|was\s+bewog|was\s+veranlasste|"
    r"(?:was|wer)\s+beeinflusste|\bwhy\b|what\s+caused|what\s+led\s+to|"
    r"causes?\s+of|reasons?\s+for|what\s+influenced",
    re.IGNORECASE,
)
_EFFECT_CUES = re.compile(
    r"\bfolgen?\b|auswirkung|wirkung|konsequenz|wozu\s+führte|"
    r"was\s+bewirkte|was\s+löste|wie\s+wirkte|wie\s+beeinflusste|"
    r"einfluss\s+(?:der|des|von|auf)|welche\s+rolle\s+spielten?\s+.{1,80}\s+für\b|"
    r"consequences?|effects?\s+of|impact|"
    r"how\s+did\s+.{1,60}\s+(?:affect|influence|shape)",
    re.IGNORECASE,
)


def causal_direction(text: str) -> str:
    """Deterministic causal intent of a TODO: causes | preconditions |
    effects | none."""
    t = text or ""
    if _PRECONDITION_CUES.search(t):
        return "preconditions"
    cause, effect = bool(_CAUSE_CUES.search(t)), bool(_EFFECT_CUES.search(t))
    if effect:
        return "effects"
    return "causes" if cause else "none"


# Generator: German verbs for the causal relation types and labels for the
# TODO's causal intent (shared with the reasoning context)
_REL_DE = REL_DE
_DIRECTION_DE = DIRECTION_DE
MAX_HINT_LINKS = 8


class GeneratedAnswer(BaseModel):
    answer: str = Field(default="", description="Final German answer")
    citations: list[str] = Field(
        default_factory=list,
        description="Citation ids used, e.g. 'filepath#chunk_index'")


class PipelineState(dict):
    """Mutable shared state for the whole graph run (dict-based)."""


def _now_ms() -> float:
    return round(time.perf_counter() * 1000, 1)


def _merge_todo_results(a, b):
    """LangGraph list-reducer: concurrent run_todo nodes append results."""
    return (a or []) + (b or [])


class TodoFanoutState(dict):
    """State schema for the per-TODO fan-out super-step (reducer-merged)."""
    todo_results: Annotated[list, _merge_todo_results]


# --------------------------------------------------------------------------- #
# Orchestrator
# --------------------------------------------------------------------------- #
class AgenticPipeline:
    """Builds and runs the full multi-agent workflow."""

    def __init__(
        self,
        reflector: ReflectorAgent | None = None,
        graph_agent: GraphRetrieverAgent | None = None,
        vector_agent: VectorRetrieverAgent | None = None,
        use_llm_orchestration: bool = True,
        progress_callback=None,
        chunk_probe: bool = True,
        l2_fair_select: bool = True,
        probe_children: bool = True,
        seed_trim: bool = True,
        intent_walk: bool = True,
        causal_hints: bool | None = None,
        graph_context: bool | None = None,
        graph_lane: bool | None = None,
    ):
        import os

        self.llm = get_llm()
        self.reflector = reflector or ReflectorAgent()
        self.store = GraphStore()
        self.graph_agent = graph_agent or GraphRetrieverAgent(
            store=self.store, reflector=self.reflector
        )
        self.vector_agent = vector_agent or VectorRetrieverAgent()
        self.use_llm_orchestration = use_llm_orchestration
        self.progress_callback = progress_callback
        # chunk-probe third nominator (2026-09-11): pass through to the
        # graph agent's per-TODO chains (eval A/B can disable it)
        self.chunk_probe = chunk_probe
        # Fix 1 (2026-09-12): round-robin L2 chunk selection across TODOs —
        # one TODO's chunk flood can no longer crowd out another's (a
        # single-TODO query degenerates to the previous behavior)
        self.l2_fair_select = l2_fair_select
        # Fix 2 (2026-09-12): chunk-probe's hit children enter the child
        # reflection pool (evidence-based recall repair at S2)
        self.probe_children = probe_children
        # Fix 3 (2026-09-12): low-confidence seed arbitration trims to the
        # cross-nominator consensus (precision-targeted, recall-neutral)
        self.seed_trim = seed_trim
        # 2026-10-04: the walk crosses causal links in the direction the
        # TODO's causal intent asks (False = always forwards, the former
        # behaviour — kept for A/B)
        self.intent_walk = intent_walk
        # 2026-10-04: the traversed causal links go to the Generator as an
        # UNCITABLE structuring hint. Off by default until tested; env
        # CAUSAL_HINTS=1 switches it on for the server.
        if causal_hints is None:
            causal_hints = os.getenv("CAUSAL_HINTS", "").strip().lower() in (
                "1", "true", "on", "yes")
        self.causal_hints = causal_hints
        # 2026-10-11: the Generator reasons over the ontology structure of
        # its chunks (theme → sub-theme → work → chunk, with the ontology's
        # links among those themes). On by default; GRAPH_CONTEXT=0 restores
        # the plain prompt (where the uncitable causal_hints block applies).
        if graph_context is None:
            graph_context = os.getenv("GRAPH_CONTEXT", "1").strip().lower() \
                not in ("0", "false", "off", "no")
        self.graph_context = graph_context
        # GRAPH_LANE=0 / graph_lane=False skips the whole Graph_Retriever
        # (nominations, chunk probe, walk, reflection, Stage 5) and takes
        # the alternate prior: the Layer-1 cosine top-k over the Descriptions
        # (S0-decade-gated: a file-Year filter, no ontology). Layer 2, Tier 2
        # and the Generator are unchanged. Since 2026-10-18 (user directive)
        # the graph lane's picks are the prior on their own — no fusion.
        if graph_lane is None:
            graph_lane = os.getenv("GRAPH_LANE", "1").strip().lower() \
                not in ("0", "false", "off", "no")
        self.graph_lane = graph_lane
        # 2026-11-09 (user directive; defaults on since that day):
        # TIER2_TRIAGE=strict keeps the chunks Tier 2 scored >= 4 (floor 2
        # at score 3) and rescues none; "rescue" is the 2026-10-11/-18
        # triage (>= 3 + up to 3 probe / BM25 rescues). L2_FILE_CHUNK_CAP
        # caps the Generator's chunks per file (0 = no cap).
        # 2026-11-11 (user directive; default since that day):
        # TIER2_TRIAGE=gated keeps the chunks scored 5, and a chunk scored 4
        # or left unscored only when the retriever ranks it in its top
        # TIER2_GATE_RANK (``_triage_gated``); "strict" is the 2026-11-09
        # rule with the old fallback 4 for unscored chunks.
        self.tier2_triage = os.getenv("TIER2_TRIAGE", "gated").strip() \
            .lower()
        if self.tier2_triage not in self.TIER2_TRIAGE_MODES:
            raise ValueError(f"TIER2_TRIAGE={self.tier2_triage!r}: one of "
                             f"{', '.join(self.TIER2_TRIAGE_MODES)}")
        self.tier2_strict = self.tier2_triage == "strict"
        self.l2_file_cap = int(os.getenv("L2_FILE_CHUNK_CAP", "2") or 0)
        # ORCH_SOURCE_TODOS=1 gives each work or account a question compares
        # its own TODO (decompose)
        self.source_todos = os.getenv("ORCH_SOURCE_TODOS", "1").strip() \
            .lower() in ("1", "true", "on", "yes")
        # ORCH_TODO_DEPENDENCIES=1 (2026-11-09, user directive): the
        # decomposition records which TODO needs another TODO's answer
        # first (a bridge entity the question names only through the
        # other), and the Generator's reasoning context says so
        self.todo_dependencies = os.getenv("ORCH_TODO_DEPENDENCIES", "1") \
            .strip().lower() in ("1", "true", "on", "yes")
        # user cancellation (UI Esc → /api/cancel): checked at every stage
        # boundary; the threads only poll it — no mid-call interruption.
        self._cancel_event = threading.Event()

    # ---------------------------- cancellation ------------------------------ #
    def cancel(self) -> None:
        """Request cancellation of the current run (idempotent)."""
        self._cancel_event.set()

    @property
    def cancelled(self) -> bool:
        return self._cancel_event.is_set()

    def _check_cancelled(self, stage: str = ""):
        if self._cancel_event.is_set():
            self._emit({"type": "cancelled", "stage": stage})
            raise PipelineCancelled(f"cancelled at {stage or 'stage'}")

    # ---------------------------- events ------------------------------ #
    def _emit(self, event: dict):
        event["ts"] = time.time()
        logger.debug("event: %s", event.get("type"))
        if self.progress_callback:
            try:
                self.progress_callback(event)
            except Exception:  # noqa: BLE001
                pass

    def _stage(self, stage: str, todo: str | None = None, **info):
        """Live stage marker for the chat's pipeline log (UI only)."""
        self._emit({"type": "stage", "stage": stage, "todo": todo, **info})

    @staticmethod
    def _graph_payload(graph_res) -> dict:
        """Plain-JSON copy of a GraphRetrievalResult (dataclasses → dicts).

        The raw dataclass would be stringified by the SSE layer's
        ``json.dumps(default=str)`` and arrive in the UI as a Python repr
        string — ``tr.graph.seeds`` etc. would silently never render.
        """
        from dataclasses import asdict, is_dataclass

        if is_dataclass(graph_res) and not isinstance(graph_res, type):
            return asdict(graph_res)
        return graph_res

    @staticmethod
    def _history_context(
        history: list[dict] | None, max_turns: int = 4, max_chars: int = 600,
        labels: tuple[str, str] = ("Frage", "Antwort"),
    ) -> str:
        """Render prior session turns for follow-up decomposition/generation."""
        lines = []
        q_label, a_label = labels
        for i, h in enumerate((history or [])[-max_turns:], 1):
            q = (h.get("query") or h.get("content") or "").strip()
            a = (h.get("answer") or h.get("content") or "").strip()
            lines.append(f"{q_label} {i}: {q}\n{a_label} {i}: {a[:max_chars]}")
        return "\n".join(lines)

    # ------------------------------------------------------------------ #
    # Node 1 — Orchestrator: query decomposition
    # ------------------------------------------------------------------ #
    @staticmethod
    def _dedupe_todos(todos: list[str], cap: int = 4) -> list[str]:
        """Order-preserving dedup — the TODO list is the deterministic
        assignment key for BOTH retriever agents and the UI (todo_items /
        renderedKeys key on the raw string), so duplicates would collide
        cards and mis-map status events. Duplicates are merged (first
        occurrence wins) instead of spawning extra TODOs."""
        seen: set[str] = set()
        out: list[str] = []
        for t in todos:
            if t and t not in seen:
                seen.add(t)
                out.append(t)
        return out[:cap]

    def decompose(
        self, query: str, history: list[dict] | None = None
    ) -> QueryDecomposition:
        """Event-based decomposition (per project directive 2026-10-04).

        TODOs are spawned by the **distinct events** the query asks about —
        NOT by its dates, periods or person names: time periods and authors
        are already deterministic filters (decade / ``top_authors`` gates)
        applied before any parent nominator sees the ontology, so splitting
        on them would only duplicate retrieval. Each event's own time
        period and names stay verbatim inside its TODO so those filters
        still apply. One TODO per event, hard cap 4. A single-event
        question stays single-TODO by construction. The returned list is
        deduped (order-preserving) — it is the ONE source of TODOs for both
        retriever agents and the Chat UI.

        Per-source TODOs (``ORCH_SOURCE_TODOS``, 2026-11-09, user
        directive): a question that asks how two or more works or accounts
        present something — one event or not — gets one TODO per source.
        On the v7_ext session run 20 of 26 such questions were one TODO, and
        the Reflector then kept only the dominant source's sub-theme.
        """
        source = getattr(self, "source_todos", False)
        split_by = ("persons or places" if source
                    else "persons, places or works")
        one_event = ("ONE event in ONE work" if source else "ONE event")
        source_rule = (
            "- WORKS / ACCOUNTS: when the question asks how TWO OR MORE "
            "different works, texts or reports present something — even "
            "one event (e.g. 'nach dem Kosmos … und spätere Messungen …', "
            "'im Vergleich mit …', 'wie eine Abhandlung, die …', 'trifft "
            "beides zu, dass …') — give EACH work or account its own TODO "
            "asking what that one source says. Keep the title, author, "
            "descriptors and named entities that identify the source and "
            "its passage VERBATIM (e.g. 'die Catechismus-Milch', 'ein "
            "Bericht eines leichtverwundeten Fähnrichs'); never name a "
            "work the question only describes. The comparison itself needs "
            "no TODO of its own.\n"
        ) if source else ""
        bridges = getattr(self, "todo_dependencies", False)
        dependency_rule = (
            "- DEPENDENCIES: when answering one TODO needs another TODO's "
            "answer first — the question names a work, person, place or "
            "event only through the other one (e.g. 'das Epos, das … in der "
            "Vorrede nennt', 'der Ort, an dem …') — record it in "
            "`dependencies`: `todo` = the number of the dependent TODO, "
            "`needs` = the number of the TODO whose answer it needs, "
            "`bridge` = what it takes from that answer. List the needed "
            "TODO first. Each TODO stays a self-contained search query "
            "with everything the question says about it. Leave "
            "`dependencies` empty when every TODO can be answered on its "
            "own.\n"
        ) if bridges else ""
        schema = ((SourceBridgeDecomposition if bridges else SourceDecomposition)
                  if source else
                  (BridgeDecomposition if bridges else QueryDecomposition))
        if self.use_llm_orchestration:
            system = (
                "You are the Orchestrator agent for a retrieval pipeline "
                "over a historic German (DTA) corpus. Decompose the user's "
                "query into retrieval TODOs by its DISTINCT EVENTS:\n"
                "- An EVENT is a happening, development, process or "
                "situation the question asks about (e.g. a revolution, an "
                "epidemic, a censorship campaign, a war, the rise of a "
                "movement) — something the answer must explain on its "
                "own.\n"
                "- Spawn EXACTLY ONE TODO per distinct event the answer "
                "must cover, each a self-contained German search query "
                "about that event (the retrievers see only the TODO, never "
                "the original question).\n"
                f"- Do NOT split by dates, years, periods, {split_by}: "
                "time periods and person names are applied "
                "downstream as deterministic filters. Keep each event's "
                "own time period and the names attached to it VERBATIM "
                "inside that event's TODO (e.g. 'um 1848', 'Heinrich "
                "Heine') so the filters still apply.\n"
                "- Causes, consequences and several aspects of ONE event "
                f"belong in that event's single TODO. A question about "
                f"{one_event} (even a long, causal, or yes/no question) "
                "needs exactly ONE TODO — do not inflate. When the question "
                "relates two distinct events (a comparison, or one event's "
                "influence on another), give each event its own TODO and "
                "mention the relation in it.\n"
                f"{source_rule}"
                f"{dependency_rule}"
                "- Hard cap: at most 4 TODOs total.\n"
                "Label each TODO's CAUSAL INTENT in `causal_directions` "
                "(same order as `todos`, one label each): 'causes' — it "
                "asks what caused, led to or explains the event (warum, "
                "Ursachen, wie kam es zu, was führte zu); 'preconditions' — "
                "it asks what had to exist first or made the event "
                "possible (Voraussetzungen, Bedingungen, was machte … "
                "möglich); 'effects' — it asks for the event's "
                "consequences or its influence on something (Folgen, "
                "Auswirkungen, wie beeinflusste …, welche Rolle spielte … "
                "für); 'none' — not a causal question. A TODO asking for "
                "both causes and consequences gets the one it stresses "
                "('effects' when equal).\n"
                "Additionally, extract `person_names`: every REAL PERSON "
                "explicitly named in the query (authors, poets, writers, "
                "renowned artists — e.g. 'Heinrich Heine', 'Seume', "
                "'Lessing'), verbatim, first and/or last name as written. "
                "Include ONLY persons — never work titles, places, "
                "institutions, dynasties or peoples. Extract names you "
                "are confident are persons even when unknown to you. "
                "Empty list when the query names no person.\n"
                "Reply in German."
            )
            user = query
            # follow-up awareness: recurrent questions in the same chat
            # session are resolved against the prior turns (agent memory)
            hist = self._history_context(history)
            if hist:
                system += (
                    " The user's query may be a FOLLOW-UP to the earlier "
                    "conversation below — resolve pronouns and ellipses "
                    "against it and keep the prior topic in scope, but "
                    "decompose the CURRENT question."
                )
                user = f"Conversation so far:\n{hist}\n\nCurrent query: {query}"
            res = self.llm.structured(
                self.llm.strong, system, user, schema, temperature=0.1,
            )
            if res and res.todos:
                labelled = self._direction_map(res.todos, res.causal_directions)
                raw_todos = list(res.todos)
                res.todos = [t.strip() for t in res.todos if t and t.strip()]
                res.todos = self._dedupe_todos(res.todos)
                if hasattr(res, "dependencies"):
                    res.dependencies = self._normalize_dependencies(
                        raw_todos, res.todos, res.dependencies)
                res.causal_directions = [
                    labelled.get(t) or causal_direction(t) for t in res.todos
                ]
                # the SOLE name-extraction authority: the LLM's verbatim
                # picks (never a regex); deduped, order-preserving
                res.person_names = self._dedupe_names(res.person_names)
                if res.todos:
                    return res
        # deterministic fallback: without an LLM, events are only
        # detectable as separately asked questions — one TODO per question
        # (cap 4), otherwise the whole query is ONE TODO. Dates, names and
        # conjunctions never split it (they are filters / one event).
        # NO name extraction here (user directive: the orchestrator LLM
        # alone extracts names) → no author filter in fallback mode.
        todos = self._event_todos(query)
        todos = (self._dedupe_todos(todos) if len(todos) > 1
                 else [query.strip()])
        return QueryDecomposition(
            todos=todos, language="de", person_names=[],
            causal_directions=[causal_direction(t) for t in todos],
        )

    @staticmethod
    def _normalize_dependencies(raw_todos: list[str], todos: list[str],
                                deps: list) -> list[TodoDependency]:
        """The LLM's dependencies renumbered from its raw TODO list to the
        deduped one; out-of-range, self and cyclic entries dropped, one
        entry per (todo, needs) pair."""
        pos = {t: i + 1 for i, t in enumerate(todos)}

        def num(k: int) -> int | None:
            if not isinstance(k, int) or not 1 <= k <= len(raw_todos):
                return None
            return pos.get((raw_todos[k - 1] or "").strip())

        out: list[TodoDependency] = []
        pairs: set[tuple[int, int]] = set()
        for d in deps or []:
            a, b = num(getattr(d, "todo", None)), num(getattr(d, "needs", None))
            if a is None or b is None or a == b or (a, b) in pairs:
                continue
            # no cycles: b must not (transitively) need a
            reach, stack = set(), [b]
            while stack:
                x = stack.pop()
                for p, q in pairs:
                    if p == x and q not in reach:
                        reach.add(q)
                        stack.append(q)
            if a in reach:
                continue
            pairs.add((a, b))
            out.append(TodoDependency(todo=a, needs=b,
                                      bridge=(d.bridge or "").strip()))
        return out

    @staticmethod
    def _direction_map(todos: list[str], labels: list[str]) -> dict[str, str]:
        """TODO -> valid LLM causal label (first occurrence); empty when the
        label list does not align with the TODO list."""
        out: dict[str, str] = {}
        if len(labels or []) != len(todos or []):
            return out
        for t, d in zip(todos, labels):
            t, d = (t or "").strip(), (d or "").strip().lower()
            if t and t not in out and d in CAUSAL_DIRECTIONS:
                out[t] = d
        return out

    @staticmethod
    def _dedupe_names(names: list[str], cap: int = 4) -> list[str]:
        """Order-preserving dedupe of LLM-extracted person names.

        Blank/case-insensitive duplicates collapse to the first
        occurrence; clamped to ``cap`` (a question naming more than four
        persons is over the artifact budget anyway).
        """
        seen: set[str] = set()
        out: list[str] = []
        for n in names or []:
            n = (n or "").strip()
            if not n:
                continue
            k = n.lower()
            if k in seen:
                continue
            seen.add(k)
            out.append(n)
            if len(out) >= cap:
                break
        return out

    @staticmethod
    def _event_todos(query: str) -> list[str]:
        """Deterministic event split for the LLM-off fallback.

        Without an LLM the only reliable event boundary is a separately
        asked question: one TODO per question (order-preserving dedup),
        clamped to [1, 4]. A single question stays ONE TODO — splitting on
        years, names or "und" would cut artifacts of one event apart.
        """
        q = (query or "").strip()
        if not q:
            return [q]
        parts = [p.strip() for p in re.split(r"\s*[?]\s+", q) if p.strip()]
        qs = [p if p.endswith(("?", ".")) else p + "?" for p in parts]
        return list(dict.fromkeys(qs))[:4] or [q]

    @staticmethod
    def _query_complexity(query: str) -> int:
        """Rough facet count for the LLM-off / fallback decomposition.

        Heuristics over connectors and clause separators: each coordinating
        conjunction / causal-contrast marker / question cluster hints at an
        additional facet. Clamped to [1, 4] — mirrors the LLM prompt's
        complexity rule without any LLM call.
        """
        import re

        q = (query or "").strip()
        if not q:
            return 1
        markers = [
            r"\bund\b", r"\boder\b", r"\bsowie\b", r"\bauch\b",
            r"\baußerdem\b", r"\bzusätzlich\b", r"\bferner\b",
            r"\beinerseits\b", r"\bandrerseits\b",
            r"\bsowieso\b",
            # causal / contrast facet markers
            r"\bweil\b", r"\bdenn\b", r"\bfolglich\b", r"\bdeswegen\b",
            r"\bdaher\b", r"\bwarum\b", r"\bwodurch\b", r"\bwelche Folgen\b",
            r"\bim Vergleich\b", r"\bim Gegensatz\b", r"\bwohingegen\b",
            r"\baber\b", r"\bjedoch\b", r"\bdoch\b",
            # compounds / multi-question phrasings
            r"\bzwischen\b.*\bund\b", r"\bWas\b.*\?\s*\b(Wie|Welche|Warum)\b",
        ]
        hints = 0
        for pat in markers:
            hints += len(re.findall(pat, q, flags=re.IGNORECASE))
        # multiple explicit questions also count
        hints += max(0, q.count("?") - 1)
        return max(1, min(4, 1 + hints // 2))

    # ------------------------------------------------------------------ #
    # Per-TODO retrieval: prior (graph picks / Layer-1 alternate) + C-RAG
    # ------------------------------------------------------------------ #
    # The prior's soft-boost weight per file: the rank term 1 / (k + rank)
    # that the dropped fusion gave a single lane (k = 60), so Layer 2's
    # prior boost keeps its scale
    PRIOR_RRF_K = 60

    def _prior(self, todo: str, graph_res) -> tuple[list[str], dict, dict,
                                                    list[dict]]:
        """The TODO's Layer-2 prior (2026-10-18, user directive; no fusion).

        The graph phase's final file picks (Stage 5, ordered by walk score)
        are the prior. The Vector_Retriever's Layer 1 — exact cosine of the
        TODO against all 3,337 Descriptions, S0-decade-gated, top
        ``prior_top_k`` — is the ALTERNATE to the whole graph phase: used
        when the graph lane is off (GRAPH_LANE=0) or picked no file for this
        TODO, and computed only then. Returns (prior files, soft-boost
        weights, prior info, Layer-1 hits — empty unless the alternate ran).
        """
        k = self.vector_agent.prior_top_k
        picks = [r["filepath"] for r in (graph_res.ranked_files or [])
                 if r.get("filepath")]
        if getattr(self, "graph_lane", True) and picks:
            files = list(dict.fromkeys(picks))[:k]
            info = {"source": "graph_picks", "n_picks": len(picks),
                    "n_prior": len(files)}
            l1_hits: list[dict] = []
        else:
            l1_hits, _vec = self.vector_agent.layer1(
                todo, decades=self._todo_decades(graph_res))
            files = list(dict.fromkeys(
                h["filepath"] for h in l1_hits if h.get("filepath")))[:k]
            info = {"source": "layer1",
                    "reason": ("graph_lane_off"
                               if not getattr(self, "graph_lane", True)
                               else "no_graph_picks"),
                    "decades": self._todo_decades(graph_res) or [],
                    "n_prior": len(files)}
        weights = {fp: 1.0 / (self.PRIOR_RRF_K + r)
                   for r, fp in enumerate(files, 1)}
        return files, weights, info, l1_hits

    def run_todo(self, todo: str, graph_res) -> dict:
        """One elementary TODO: prior → Layer-2 → Tier-2 C-RAG + triage.

        The prior is the graph phase's final file picks; Layer 1 runs only
        as their alternate (``_prior``)."""
        t0 = time.perf_counter()

        # ---- prior: graph picks, or the Layer-1 alternate ---- #
        t_prior = time.perf_counter()
        prior_files, prior_weights, prior_info, l1_hits = self._prior(
            todo, graph_res)
        prior_ms = round((time.perf_counter() - t_prior) * 1000, 1)
        self._emit(
            {"type": "todo_status", "todo": todo,
             "status": "retrieved",
             "graph_ms": graph_res.elapsed_ms,
             "prior_source": prior_info["source"],
             "n_prior": len(prior_files),
             "l1_hits": len(l1_hits)}
        )
        if l1_hits:
            # live: the alternate Layer-1 ranking that became the prior
            self._emit(
                {
                    "type": "vector_l1_done",
                    "todo": todo,
                    "hits": [
                        {
                            "filepath": h["filepath"],
                            "title": h.get("title"),
                            "cos": h.get("cos"),
                        }
                        for h in l1_hits[:15]
                    ],
                }
            )

        # ---- Layer-2 hybrid over the prior set ---- #
        self._check_cancelled("layer2")
        t_l2 = time.perf_counter()
        self._stage("layer2", todo, n_prior=len(prior_files))
        chunks = self.vector_agent.layer2_chunks(
            todo,
            prior_files=prior_files,
            prior_weights=prior_weights,
            top_k=20,
            rerank=True,
        )
        chunks = [c.__dict__ for c in chunks]
        l2_ms = round((time.perf_counter() - t_l2) * 1000, 1)

        # ---- Tier-2 reflection: chunk quality scores ---- #
        self._check_cancelled("tier2")
        self._stage("tier2", todo, n_chunks=len(chunks), l2_ms=l2_ms)
        t_t2 = time.perf_counter()
        chunks = self.reflector.score_tier2_chunks(todo, chunks)
        tier2_ms = round((time.perf_counter() - t_t2) * 1000, 1)
        # no re-trigger (2026-10-11): keep what passed, rescue at most
        # TIER2_PROBE_RESCUE low chunks the chunk probe also found or the
        # BM25 lane ranked high (2026-10-18); TIER2_TRIAGE=strict keeps
        # the chunks scored >= 4 instead (2026-11-09); TIER2_TRIAGE=gated
        # (default since 2026-11-11) keeps the 5s and the retriever's
        # top-ranked 4s and unscored chunks
        chunks, triage = self._triage_chunks(
            chunks, getattr(graph_res, "probe_chunks", None) or {},
            strict=getattr(self, "tier2_triage", "rescue"),
        )
        self._emit({"type": "todo_status", "todo": todo,
                    "status": "tier2_triaged", **triage})

        return {
            "todo": todo,
            "graph": self._graph_payload(graph_res),
            "l1_hits": l1_hits,
            "prior_info": prior_info,
            "prior_files": prior_files[:15],
            "chunks": chunks,
            "tier2": triage,
            "stage_ms": {
                "prior_ms": prior_ms, "l2_ms": l2_ms, "tier2_ms": tier2_ms,
            },
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    # ------------------------------------------------------------------ #
    # Tier-2 triage (2026-10-11) — replaces the C-RAG re-trigger
    # ------------------------------------------------------------------ #
    TIER2_PROBE_RESCUE = 3
    # 2026-10-18: a low chunk the Layer-2 BM25 lane ranked this high inside
    # the prior is rescue-eligible too (raw-text lexical evidence — e.g. an
    # incidental name the Reflector may still under-score)
    TIER2_LEXICAL_RESCUE_RANK = 10
    # strict triage (TIER2_TRIAGE=strict, 2026-11-09, user directive)
    TIER2_STRICT_MIN = 4
    TIER2_STRICT_FLOOR = 2
    # gated triage (TIER2_TRIAGE=gated, 2026-11-11, user directive; the
    # default): a chunk scored 4, or left unscored, is kept only when the
    # retriever ranks it within this rank in one of its Layer-2 lanes (dense,
    # BM25, summary) for the sub-question; 0 = only the 5s (+ the floor).
    # Rank 2 was chosen on the five recorded v7_ext runs (replay, no LLM
    # call): the four capable models' mean chunk recall held (0.888 →
    # 0.889) while chunk P rose 0.07–0.16; ranks 1 / 3 / 5 and "5 only"
    # traded recall for precision or the reverse. Tuned on the same 50
    # questions.
    TIER2_TRIAGE_MODES = ("gated", "strict", "rescue")
    TIER2_GATE_RANK = int(os.getenv("TIER2_GATE_RANK", "2") or 0)

    @staticmethod
    def _as_fallback(chunks: list[dict]) -> list[dict]:
        """The pre-2026-11-11 reading of an unscored chunk (``strict`` and
        ``rescue`` modes): the optimistic fallback grade, passing."""
        return [{**c, "quality": TIER2_FALLBACK_SCORE, "pass": True}
                if c.get("unscored") else c for c in chunks]

    @staticmethod
    def _lane_rank(c: dict) -> int | None:
        """The chunk's best (lowest) rank over the Layer-2 lanes."""
        ranks = [c.get(k) for k in ("dense_rank", "lexical_rank",
                                    "summary_rank")]
        ranks = [r for r in ranks if r]
        return min(ranks) if ranks else None

    @classmethod
    def _triage_chunks(
        cls, chunks: list[dict], probe_chunks: dict[str, int],
        strict: bool | str = False,
    ) -> tuple[list[dict], dict]:
        """Keep every chunk scored >= 3 (``pass``); of the chunks scored
        < 3, keep at most ``TIER2_PROBE_RESCUE`` that the Graph_Retriever's
        chunk probe also found for this sub-question or that the Layer-2
        BM25 lane ranked within its top ``TIER2_LEXICAL_RESCUE_RANK``
        (2026-10-18) — best rank first, the probe winning ties — and drop
        the rest, whether a minority or a majority scored low, and never by
        re-running retrieval. ``probe_chunks`` maps "<ID>#<chunk_index>" to
        the probe rank (1 = best).

        ``strict`` (2026-11-09, user directive; ``_triage_strict``) keeps
        the chunks scored >= 4 instead and rescues none. ``strict`` may name
        the mode: "gated" (2026-11-11, ``_triage_gated``), "strict" (= True)
        or "rescue" (= False, this rule).
        """
        mode = strict if isinstance(strict, str) else (
            "strict" if strict else "rescue")
        if mode == "gated":
            return cls._triage_gated(chunks)
        if mode == "strict":
            return cls._triage_strict(chunks)
        chunks = cls._as_fallback(chunks)

        def key(c: dict) -> str:
            return f"{c['id']}#{c.get('chunk_index')}"

        def lexical(c: dict) -> int | None:
            r = c.get("lexical_rank")
            return r if r and r <= cls.TIER2_LEXICAL_RESCUE_RANK else None

        passing = [c for c in chunks if c.get("pass", True)]
        low = [c for c in chunks if not c.get("pass", True)]
        eligible = [c for c in low
                    if key(c) in probe_chunks or lexical(c) is not None]

        def order(c: dict) -> tuple:
            p, lx = probe_chunks.get(key(c)), lexical(c)
            best = min(r for r in (p, lx) if r is not None)
            return (best, p is None)

        rescued = sorted(eligible, key=order)[: cls.TIER2_PROBE_RESCUE]
        for c in rescued:
            if key(c) in probe_chunks:
                c["rescued_by_probe"] = True
                c["probe_rank"] = probe_chunks[key(c)]
            if lexical(c) is not None:
                c["rescued_by_lexical"] = True
        return passing + rescued, {
            "n_scored": len(chunks), "n_pass": len(passing),
            "n_low": len(low), "n_rescued": len(rescued),
            "n_rescued_lexical": sum(1 for c in rescued
                                     if c.get("rescued_by_lexical")),
            "n_dropped": len(low) - len(rescued),
        }

    @classmethod
    def _triage_strict(cls, chunks: list[dict]) -> tuple[list[dict], dict]:
        """Strict triage (``TIER2_TRIAGE=strict``, 2026-11-09): keep every
        chunk scored >= ``TIER2_STRICT_MIN`` (4); when fewer are, top up to
        ``TIER2_STRICT_FLOOR`` (2) with the best Layer-2-ranked chunks
        scored 3; drop the rest and rescue none. A chunk without a score is
        kept (the optimistic Tier-2 fallback; an ``unscored`` chunk gets the
        fallback grade back, as before 2026-11-11). Replayed on the v7_ext
        session run's scores: chunk P 0.145 → 0.410, chunk R 0.788 → 0.776,
        file P 0.511 → 0.785 (on v7 with gpt-oss's scores only +0.05–0.09
        P — the gain follows the scoring model's separation).
        """
        chunks = cls._as_fallback(chunks)

        def score(c: dict) -> int:
            q = c.get("quality")
            return cls.TIER2_STRICT_MIN if q is None else int(q)

        strong = [c for c in chunks if score(c) >= cls.TIER2_STRICT_MIN]
        floor = [c for c in chunks if score(c) == 3][
            : max(0, cls.TIER2_STRICT_FLOOR - len(strong))]
        kept_ids = {id(c) for c in strong + floor}
        kept = [c for c in chunks if id(c) in kept_ids]   # Layer-2 order
        n_pass = sum(1 for c in chunks if score(c) >= 3)
        return kept, {
            "n_scored": len(chunks), "n_pass": n_pass,
            "n_low": len(chunks) - n_pass, "n_rescued": 0,
            "n_rescued_lexical": 0, "n_dropped": len(chunks) - len(kept),
            "triage": "strict", "n_floor": len(floor),
        }

    @classmethod
    def _triage_gated(cls, chunks: list[dict]) -> tuple[list[dict], dict]:
        """Gated triage (``TIER2_TRIAGE=gated``, 2026-11-11, user directive;
        the default). Keep every chunk scored 5; keep a chunk scored 4, or
        one the grader returned no verdict for (``unscored``), only when the
        retriever ranks it within ``TIER2_GATE_RANK`` in one of its Layer-2
        lanes; when fewer than ``TIER2_STRICT_FLOOR`` (2) are kept, top up
        with the rest — 4s first, then unscored chunks, then 3s, each in
        Layer-2 order; drop everything else and rescue none. No LLM call.

        Why: non-gold chunks enter at grade 4 (P(gold | 5) 0.64–0.77, P(gold
        | 4) 0.10–0.18 for the four capable models on v7_ext), and the
        retriever ranks the gold chunks it hands Tier 2 at the top (median
        BM25 rank 1, dense rank 2–3; kept non-gold 4–5s 5–7). Replayed on
        the five recorded v7_ext runs (2 per document, 20 in all): chunk P
        +0.07 to +0.16 for Qwen3.8-27B, gpt-oss-120b, GPT-6.1-Sol and
        DeepSeek-V4.1-Flash at a mean chunk recall of 0.889 (0.888 before);
        Phi-4-mini-instruct P 0.116 → 0.159, R 0.310 → 0.290.
        """
        def q(c: dict) -> int | None:
            v = c.get("quality")
            return None if v is None else int(v)

        def ranked_high(c: dict) -> bool:
            r = cls._lane_rank(c)
            return r is not None and r <= cls.TIER2_GATE_RANK

        main = [c for c in chunks
                if q(c) == 5 or (q(c) in (4, None) and ranked_high(c))]
        kept_ids = {id(c) for c in main}
        floor: list[dict] = []
        if len(main) < cls.TIER2_STRICT_FLOOR:
            tier = {4: 0, None: 1, 3: 2}
            rest = sorted((c for c in chunks
                           if id(c) not in kept_ids and q(c) in tier),
                          key=lambda c: tier[q(c)])   # stable: Layer-2 order
            floor = rest[: cls.TIER2_STRICT_FLOOR - len(main)]
            kept_ids |= {id(c) for c in floor}
        kept = [c for c in chunks if id(c) in kept_ids]   # Layer-2 order
        unscored = [c for c in chunks if q(c) is None]
        n_pass = sum(1 for c in chunks if q(c) is not None and q(c) >= 3)
        return kept, {
            "n_scored": len(chunks), "n_pass": n_pass,
            "n_low": len(chunks) - n_pass, "n_rescued": 0,
            "n_rescued_lexical": 0, "n_dropped": len(chunks) - len(kept),
            "triage": "gated", "n_floor": len(floor),
            "gate_rank": cls.TIER2_GATE_RANK,
            "n_gated_out": sum(1 for c in chunks if q(c) in (4, None)
                               and id(c) not in kept_ids),
            "n_unscored": len(unscored),
            "n_unscored_kept": sum(1 for c in unscored
                                   if id(c) in kept_ids),
        }

    # ------------------------------------------------------------------ #
    # Generator — final answer strictly from the raw chunks
    # ------------------------------------------------------------------ #
    _BEST_CHUNKS_K = 20
    NO_EVIDENCE_ANSWER = (
        "Zu dieser Frage hat die Retrieval-Stufe keine Textauszüge gefunden, "
        "die als relevant bewertet wurden. Ohne belegende Auszüge gebe ich "
        "keine Antwort."
    )

    @classmethod
    def _best_chunks(
        cls, todo_results: list[dict], fair_select: bool = False,
        file_cap: int = 0,
    ) -> list[dict]:
        """Dedup the best chunks across TODOs (quality, then score).

        fair_select=False (legacy): one global sort by (quality, score) —
        a chunk-rich TODO can flood the 20-slot generator context and
        crowd out other TODOs' gold chunks (measured 2026-09-12 on the
        v5 eval: 38/220 gold files reachable at L1 but dropped here).

        fair_select=True (Fix 1, 2026-09-12): ROUND-ROBIN interleave —
        chunks are drawn one TODO at a time in decomposition order (1st
        of each TODO, then 2nd, ...), each TODO's internal order stays
        (quality, score)-sorted, and leftover slots fill globally by
        (quality, score). Every TODO of the question stays answerable by
        construction; a single-TODO query degenerates exactly to the
        legacy behavior.

        file_cap > 0 (``L2_FILE_CHUNK_CAP``, 2026-11-09): at most that many
        chunks per file — a file's later chunks give way to other files'
        (on the v7_ext session run with the strict triage and a cap of 2:
        chunk P 0.410 → 0.529 at unchanged recall).
        """
        k = cls._BEST_CHUNKS_K
        per_file: dict[str, int] = {}

        def capped(c: dict) -> bool:
            if file_cap <= 0:
                return False
            if per_file.get(c["id"], 0) >= file_cap:
                return True
            per_file[c["id"]] = per_file.get(c["id"], 0) + 1
            return False

        per_todo: list[list[dict]] = []
        seen: set[str] = set()
        for ti, tr in enumerate(todo_results):
            chunks = sorted(
                tr.get("chunks", []),
                key=lambda c: (-(c.get("quality") or 0), -(c.get("score") or 0)),
            )
            q = []
            for c in chunks:
                key = f"{c['id']}#{c.get('chunk_index')}"
                if key in seen:
                    continue
                seen.add(key)
                # the TODO the chunk was kept for (its sub-graph anchors it)
                q.append({**c, "todo_index": ti})
            if q:
                per_todo.append(q)

        if not fair_select:
            flat = [c for q in per_todo for c in q]
            flat.sort(
                key=lambda c: (-(c.get("quality") or 0), -(c.get("score") or 0))
            )
            return [c for c in flat if not capped(c)][:k]

        # round-robin across TODOs (decomposition order preserved)
        best: list[dict] = []
        idx = 0
        while len(best) < k:
            drew = False
            for q in per_todo:
                if idx < len(q):
                    drew = True
                    if capped(q[idx]):
                        continue
                    best.append(q[idx])
                    if len(best) >= k:
                        break
            if not drew:
                break
            idx += 1
        return best

    @staticmethod
    def traversed_causal_links(graph_results) -> list[dict]:
        """Causal links each TODO's walk crossed (deduped, in TODO order).

        Source/target keep the link's cause -> effect direction; ``walked``
        says which way the walk crossed it; the decade fields describe the
        two themes' shared timeline.
        """
        out: list[dict] = []
        seen: set[tuple] = set()
        for gr in graph_results or []:
            walk = getattr(gr, "walk", None)
            for e in (getattr(walk, "trajectory", None) or []):
                # v4 RELATES_TO is an association, not a causal link
                if e.get("rel") in ("HAS_SUBTHEME", "RELATES_TO"):
                    continue
                key = (e["source"], e["rel"], e["target"])
                if key in seen:
                    continue
                seen.add(key)
                out.append({
                    "todo": gr.sub_query,
                    "causal_direction": getattr(gr, "causal_direction", "none"),
                    "source": e["source"], "target": e["target"],
                    "source_de": e.get("source_label_de") or e.get("source_label"),
                    "target_de": e.get("target_label_de") or e.get("target_label"),
                    "rel": e["rel"], "walked": e.get("walked", "forward"),
                    "agreement_score": e.get("agreement_score"),
                    "shared_decades": e.get("shared_decades") or [],
                    "decade_overlap": e.get("decade_overlap"),
                    "co_peak_decades": e.get("co_peak_decades") or [],
                    "source_peak_decade": e.get("source_peak_decade"),
                    "target_peak_decade": e.get("target_peak_decade"),
                })
        return out

    @staticmethod
    def _decade_note(link: dict) -> str:
        return decade_note(link)

    @classmethod
    def causal_hint_block(cls, causal_links: list[dict] | None) -> str:
        """German, explicitly uncitable hint listing the traversed links per
        TODO with the asked direction and the shared decade timeline."""
        links = list(causal_links or [])[:MAX_HINT_LINKS]
        if not links:
            return ""
        lines = ["Ontologie-Hinweise (Beziehungen zwischen Themen des "
                 "Korpus, von der Graphsuche durchlaufen — KEINE Belege, "
                 "NICHT zitierfähig):"]
        last_todo = None
        for l in links:
            if l["todo"] != last_todo:
                last_todo = l["todo"]
                lines.append(
                    f"Teilfrage «{l['todo']}» — gefragt: "
                    f"{_DIRECTION_DE.get(l['causal_direction'], '—')}")
            lines.append(
                f"- «{l['source_de']}» {_REL_DE.get(l['rel'], l['rel'])} "
                f"«{l['target_de']}» ({cls._decade_note(l)})")
        return "\n".join(lines)

    # the Generator with the reasoning context (2026-11-04): the question,
    # the conversation, the relations among the chunks' meta-themes
    # (built per question) and the rules go to the system prompt; the
    # sub-questions with their grouped, labelled chunks to the user prompt
    _GEN_ROLE = (
        "You are a professional German historian. Your answers are grounded "
        "entirely in the chunks given below, which were retrieved from a "
        "large historical German corpus."
    )
    _GEN_EVIDENCE = (
        "The question has been split into sub-questions. Each sub-question "
        "carries its ranked evidence chunks. Every chunk is labelled with its "
        "meta-theme and, where it has one, its concept; the concept's "
        "definition says what the chunk is about. Together the chunks should "
        "answer the sub-question completely."
    )
    _GEN_RULES = (
        "How to answer: Answer the sub-questions in turn, then bring them "
        "together into one answer to the question. When a sub-question asks "
        "for causes or preconditions, present them before the event they "
        "explain; when it asks for effects, present the event first, then "
        "its effects; otherwise organise the answer by aspects. Use the "
        "concept definitions to understand what each chunk is about and to "
        "connect it to its sub-question and to the other chunks. Chunks of "
        "the same work, the same concept and the same meta-theme belong "
        "together. Connect chunks of different meta-themes only through the "
        "relations above and in their direction; invent no other "
        "connections. The \"Why\" of a relation explains the connection to "
        "you: use it to link the chunks, but state as fact only what the "
        "chunks show. Use the time period, authors, genres and topics to "
        "date the evidence and to tell the chunks apart (who, when, in which "
        "genre, about which event). Use every chunk that contributes to a "
        "sub-question.\n\n"
        "Evidence: Every statement of content needs a citation [n] to a "
        "chunk; invent nothing. Meta-themes, concepts, definitions, work "
        "details and relations frame the chunks but are not evidence: never "
        "cite them with [n]. If the chunks do not show a relation themselves, "
        "state it only as a connection between the two subjects, without a "
        "reason or a mechanism. Meta-theme and concept names are not titles "
        "of works or newspapers; name a work only by its title. If the "
        "chunks do not cover a facet of the question, say so explicitly. "
        "Answer in German, with scholarly precision and historical context."
    )

    GENERATOR_CHUNK_CHARS = 1800   # floor per excerpt (the fixed cap until 2026-11-08)
    # chunk text of the whole prompt (2026-11-08): the median Generator
    # input of the v7 runs (47-64k chars over 20 chunks) fits; 0 = the
    # fixed 1,800-char cap per chunk
    GENERATOR_CONTEXT_CHARS = int(os.getenv("GENERATOR_CONTEXT_CHARS",
                                            "60000"))
    GENERATOR_CTX_FRACTION = 0.5
    GENERATOR_REPLY_TOKENS = 4096
    GENERATOR_CHARS_PER_TOKEN = 3.0   # conservative for German (~3.8)

    def _excerpt_budget(self, n: int) -> int:
        """Chunk-text budget (chars) of the prompt: GENERATOR_CONTEXT_CHARS,
        at most half the strong model's context window minus the rules and
        the reply, never below the 1,800-char floor per chunk."""
        total = self.GENERATOR_CONTEXT_CHARS
        llm = getattr(self, "llm", None)
        if llm is not None:
            try:
                rules = len(self._GEN_ROLE + self._GEN_EVIDENCE
                            + self._GEN_RULES)
                tokens = (llm.context_window(llm.strong)
                          * self.GENERATOR_CTX_FRACTION
                          - self.GENERATOR_REPLY_TOKENS
                          - rules / self.GENERATOR_CHARS_PER_TOKEN)
                total = min(total, int(tokens * self.GENERATOR_CHARS_PER_TOKEN))
            except Exception as exc:  # noqa: BLE001
                logger.info("generator budget: no context window (%s)", exc)
        return max(total, n * self.GENERATOR_CHUNK_CHARS)

    def _excerpts(self, best: list[dict], query: str) -> list[str]:
        """The chunks' texts for the prompt (2026-11-08; was: each chunk's
        best windows within a fixed 1,800 chars, so a long chunk lost its
        evidence however short the others were). The chunks share one
        budget (``_excerpt_budget``) by water-filling: a chunk within its
        fair share is shown whole and leaves the rest to the longer ones;
        an over-budget chunk is shown by its windows that share the most
        terms with the question. On the stored v7 runs this shows 0.88-0.94
        of the gold quotes in the delivered chunks (fixed cap: 0.72-0.74);
        ranking windows by the sub-question too, or by term rarity, moved
        that by at most 0.04 either way. Each chunk keeps its budget as
        ``excerpt_chars`` (the citations carry it into the captures)."""
        from retrieval.text_windows import best_windows, share_budget

        texts = [c.get("text_chunk") or "" for c in best]
        if self.GENERATOR_CONTEXT_CHARS > 0:
            budgets = share_budget([len(t) for t in texts],
                                   self._excerpt_budget(len(best)),
                                   self.GENERATOR_CHUNK_CHARS)
        else:
            budgets = [self.GENERATOR_CHUNK_CHARS] * len(best)
        for c, b in zip(best, budgets):
            c["excerpt_chars"] = b
        return [best_windows(t, query, b, size=900, overlap=100)
                for t, b in zip(texts, budgets)]

    def _generation_prompts(
        self, query: str, best: list[dict], history: list[dict] | None,
        causal_links: list[dict] | None = None,
        reasoning: ReasoningContext | None = None,
    ) -> tuple[str, str]:
        """System + user prompt. With ``reasoning`` (default) the system
        prompt holds the question, the conversation, the relations among the
        chunks' meta-themes and the rules, and the user prompt the
        sub-questions with their grouped, labelled chunks (``best`` is then
        unused: the context already holds the chunks, in citation order);
        without it the plain prompt (plus the uncitable ``causal_links``
        hint when given)."""
        if reasoning:
            system = f"{self._GEN_ROLE}\n\nThe question to answer:\n«{query}»"
            hist = self._history_context(history,
                                         labels=("Question", "Answer"))
            if hist:
                system += ("\n\nThe conversation so far (the question is a "
                           "follow-up; use the conversation only to "
                           f"understand the question):\n{hist}")
            system += f"\n\n{self._GEN_EVIDENCE}\n\n{reasoning.relations}"
            if getattr(reasoning, "dependencies", ""):
                system += f"\n\n{reasoning.dependencies}"
            system += f"\n\n{self._GEN_RULES}"
            return system, f"Question: {query}\n\n{reasoning.text}"

        context = "\n\n".join(
            f"[{i}] {c.get('title','')} — {c.get('author') or ''} "
            f"({c.get('year') or '?'}) [{c.get('id')}#chunk{c.get('chunk_index')}]\n"
            f"{ex}"
            for i, (c, ex) in enumerate(zip(best, self._excerpts(best, query)), 1)
        )
        system = (
            "Du bist der Generator-Agent einer Retrieval-Pipeline über ein "
            "historisches deutsches Korpus (DTA). Beantworte die "
            "Nutzerfrage STRENG auf Basis der bereitgestellten Textauszüge "
            "(Roh-Chunks). Zitiere jede Aussage mit der Nummer in eckigen "
            "Klammern, z.B. [3]. Erfinde nichts; wenn die Auszüge eine "
            "Facette nicht abdecken, sage es explizit. Antworte auf "
            "Deutsch, wissenschaftlich präzise, mit historischem Kontext."
        )
        hint = self.causal_hint_block(causal_links)
        if hint:
            system += (
                " Zusätzlich erhältst du Ontologie-Hinweise: Beziehungen "
                "zwischen Themen des Korpus, die die Graphsuche durchlaufen "
                "hat. Sie sind KEINE Belege. Nutze sie nur, um die Antwort "
                "zu gliedern (z.B. Ursachen und Voraussetzungen vor den "
                "Folgen, zeitliche Abfolge). Zitiere sie nie und triff keine "
                "Aussage allein auf ihrer Grundlage: jede Aussage muss durch "
                "die Textauszüge belegt und mit [n] zitiert sein. Stützen "
                "die Auszüge einen Hinweis nicht, übergehe ihn."
            )
        hint_txt = f"{hint}\n\n" if hint else ""
        user = (
            f"Nutzerfrage: {query}\n\n"
            f"{hint_txt}"
            f"Textauszüge:\n{context}"
        )
        # agent memory: the same chat session's earlier turns resolve
        # follow-up phrasing (pronouns, ellipses) — the chunks stay the
        # sole evidence base; the history only disambiguates the question
        hist = self._history_context(history)
        if hist:
            system += (
                " Die Nutzerfrage ist eine Rückfrage im selben Gespräch — "
                "nutze den Gesprächsverlauf nur zum Verständnis der Frage; "
                "alle inhaltlichen Aussagen bleiben an die Textauszüge "
                "gebunden."
            )
            user = (
                f"Gesprächsverlauf:\n{hist}\n\n"
                f"Aktuelle Nutzerfrage: {query}\n\n"
                f"{hint_txt}"
                f"Textauszüge:\n{context}"
            )
        return system, user

    def prepare_evidence(self, query: str, todo_results: list[dict]):
        """Final chunks and reasoning context, without a Generator call."""
        best = self._best_chunks(todo_results, fair_select=self.l2_fair_select,
                                 file_cap=getattr(self, "l2_file_cap", 0))
        reasoning = None
        if getattr(self, "graph_context", False) and getattr(self, "store", None):
            try:
                shown = dict(zip(map(id, best), self._excerpts(best, query)))
                reasoning = build_reasoning_context(
                    todo_results, best, self.store.snapshot(),
                    excerpt=lambda c: shown[id(c)])
                # [n] follows the context's display order (sub-question,
                # meta-theme, concept, work, rank)
                best = [best[i] for i in reasoning.order]
                for c, a in zip(best, reasoning.anchors):
                    c["graph_anchor"] = a
            except Exception as exc:  # noqa: BLE001
                logger.warning("reasoning context failed (%s); plain "
                               "prompt", exc)
                reasoning = None
        return best, reasoning

    def generate(
        self, query: str, todo_results: list[dict],
        history: list[dict] | None = None,
        stream: bool = False,
        causal_links: list[dict] | None = None,
    ) -> dict:
        """Generator — answers strictly from the raw chunks with [n] cites.

        With ``graph_context`` on (2026-10-11, default; layout 2026-11-04)
        the prompt frames the chosen chunks by their themes — per
        sub-question each chunk under its meta-theme, concept (the
        sub-theme, with its definition, time period, authors, genres and
        topics/events) and work, labelled «meta-theme» › «concept» — and
        gives the parent links between the chunk-holding meta-themes with
        their meaning, direction and rationale, so the answer connects the
        evidence the way the themes are connected. The chunks are then
        numbered (and cited) in that display order. Otherwise
        ``causal_links`` (the traversed causal links, see
        ``traversed_causal_links``) are added as an uncitable structuring
        hint; None/empty = the plain prompt.

        With ``stream=True`` a live ``answer_token`` event is emitted per
        token chunk (the chat UI streams the answer instead of dumping it
        all-at-once); the full text is still assembled for the final result.
        """
        llm = self.llm
        best = self._best_chunks(
            todo_results, fair_select=self.l2_fair_select,
            file_cap=getattr(self, "l2_file_cap", 0),
        )
        if not best:
            # every chunk was dropped at Tier 2 (2026-10-11): no evidence,
            # so no generation — the Generator answers only from chunks
            answer = self.NO_EVIDENCE_ANSWER
            if stream:
                self._emit({"type": "answer_start"})
                self._emit({"type": "answer_token", "token": answer})
            return {"answer": answer, "citations": []}
        best, reasoning = self.prepare_evidence(query, todo_results)
        if stream:
            # the [n] numbering is fixed now: send it ahead of the answer so
            # every citation in the live stream can show its source
            self._emit({"type": "citations", "citations": [
                {k: c.get(k) for k in ("id", "title", "year", "author",
                                       "chunk_index", "text_chunk")}
                for c in best]})
        system, user = self._generation_prompts(query, best, history,
                                                causal_links, reasoning)

        answer = None
        if stream:
            parts: list[str] = []
            self._emit({"type": "answer_start"})

            def _on_token(piece: str):
                parts.append(piece)
                self._emit({"type": "answer_token", "token": piece})

            try:
                for _piece in llm.text_stream(
                    llm.strong, system, user,
                    temperature=0.2, on_token=_on_token,
                ):
                    pass  # emission happens in _on_token
                answer = "".join(parts) or None
            except Exception as exc:  # noqa: BLE001
                logger.warning("answer streaming failed: %s", exc)
        if answer is None:
            answer = llm.text(llm.strong, system, user, temperature=0.2)
        if answer is None:
            answer = (
                "Die Antwortgenerierung ist fehlgeschlagen. Die relevanten "
                "Textstellen wurden dennoch gefunden und werden unten "
                "aufgelistet."
            )
        return {"answer": answer, "citations": best}

    # ------------------------------------------------------------------ #
    # Full run — Orchestrates the complete multi-agent workflow.
    #
    # Latency-critical structure (minimum-latency requirement):
    #   1. decompose (1 LLM call)
    #   2. BATCHED graph phase: all TODOs' nominations+arbitration in
    #      parallel threads → ONE batched AGA PPR projection for every
    #      TODO's walk → child reflections in parallel (the ~30 s GDS
    #      session cost is paid once per query, not once per TODO)
    #   3. LangGraph fan-out: per-TODO nodes run concurrently — each takes
    #      the graph picks as its prior (Layer 1 only as the alternate),
    #      runs Layer-2 hybrid + cross-encoder and Tier-2 C-RAG (no
    #      re-trigger; probe rescue of low chunks)
    #   4. Generator over the best chunks across TODOs
    # ------------------------------------------------------------------ #
    def run(
        self, query: str, use_langgraph: bool = True,
        history: list[dict] | None = None,
        stop_after: Literal["evidence", "generation"] = "generation",
    ) -> dict:
        if stop_after not in ("evidence", "generation"):
            raise ValueError("stop_after must be evidence or generation")
        import concurrent.futures as cf

        t_start = time.perf_counter()
        self._cancel_event.clear()   # fresh run — a stale cancel must not leak
        self._emit({"type": "query", "query": query})

        # 1) decomposition (follow-up-aware through the session history)
        self._check_cancelled("decompose")
        t0 = time.perf_counter()
        self._stage("decompose")
        decomp = self.decompose(query, history=history)
        todos = self._dedupe_todos(decomp.todos) or [query.strip()]
        decomp.todos = todos   # the run's ONE canonical TODO list
        dmap = self._direction_map(decomp.todos, decomp.causal_directions)
        directions = [dmap.get(t) or causal_direction(t) for t in todos]
        decomp.causal_directions = directions
        # Invariant: every downstream consumer (Graph_Retriever via
        # prepare_batch / retrieve_todo, Vector_Retriever via the LangGraph
        # fan-out, and
        # the todos_created SSE event) receives EXACTLY this list — no
        # agent generates or drops TODOs on its own.
        self._emit(
            {"type": "todos_created",
             "todos": todos,
             "causal_directions": directions,
             "decompose_ms": round((time.perf_counter() - t0) * 1000, 1)}
        )

        # 2) one chain per TODO, the chains overlapping (2026-10-19, user
        #    directive): the TODO's graph phase → prior → Layer 2 → Tier 2
        #    + triage. A TODO's hybrid search starts as soon as its own
        #    graph picks are ready, never waiting on another TODO's graph
        #    phase. The orchestrator's LLM-extracted person names gate the
        #    graph traversal as an additional Tier-1 filter (top_authors
        #    node property), exactly like the decade filter: only parents
        #    whose `top_authors` mention a query name reach the
        #    nomination/reflection stages, and non-matching walk masses are
        #    zeroed after the walk. (Name extraction is the orchestrator's
        #    SOLE authority — deterministic fallback mode applies no author
        #    filter.)
        self._check_cancelled("todo_fanout")
        batch = None
        if self.graph_lane:
            self._stage("graph_prepare", n_todos=len(todos))
            batch = self.graph_agent.prepare_batch(
                todos, person_names=decomp.person_names,
                chunk_probe=self.chunk_probe,
                probe_children=self.probe_children,
                seed_trim=self.seed_trim,
                causal_directions=directions if self.intent_walk else None,
            )
        graph_results: list = [None] * len(todos)
        graph_left = [len(todos)]
        graph_lock = threading.Lock()
        t_fanout = time.perf_counter()

        def chain(i: int) -> dict:
            todo = todos[i]
            self._check_cancelled("graph_phase")
            t_g = time.perf_counter()
            self._stage("graph_phase", todo)
            gr = (self.graph_agent.retrieve_todo(batch, i) if batch
                  else self._no_graph_result(todo, directions[i]))
            graph_results[i] = gr
            graph_ms = round((time.perf_counter() - t_g) * 1000, 1)
            # live: the TODO's traversed ontology path (seeds, masses,
            # reflected children, ranked files) as soon as ITS graph phase
            # completes — the other TODOs' chains keep running
            self._emit({"type": "todo_status", "todo": todo,
                        "status": "graph_done", "graph_ms": graph_ms})
            self._emit({"type": "graph_done", "todo": todo,
                        "graph": self._graph_payload(gr)})
            with graph_lock:
                graph_left[0] -= 1
                last = graph_left[0] == 0
            if last:
                self._emit(
                    {"type": "graph_phase_done",
                     "elapsed_ms": round(
                         (time.perf_counter() - t_fanout) * 1000, 1),
                     "phase_ms": getattr(gr, "phase_ms", {}) or {}})
            self._check_cancelled("todo_chain")
            return self.run_todo(todo, gr)

        # 3) the fan-out (LangGraph super-step, or a thread pool); the join
        #    is the evidence-set construction below — the only step that
        #    needs every TODO's chunks
        if use_langgraph and len(todos) > 0:
            todo_results = self._run_langgraph(todos, chain)
        else:
            todo_results = []
            with cf.ThreadPoolExecutor(max_workers=len(todos) or 1) as ex:
                futs = {ex.submit(chain, i): todo
                        for i, todo in enumerate(todos)}
                for f in cf.as_completed(futs):
                    res = f.result()
                    todo_results.append(res)
                    self._emit(
                        {"type": "todo_status", "todo": res["todo"],
                         "status": "done", "elapsed_ms": res["elapsed_ms"],
                         "stage_ms": res.get("stage_ms", {})}
                    )
            todo_results.sort(key=lambda r: todos.index(r["todo"]))
        # TODO dependencies (ORCH_TODO_DEPENDENCIES): a dependent TODO's
        # result names the sub-question whose answer it needs, for the
        # Generator's reasoning context
        by_todo = {r.get("todo"): r for r in todo_results}
        for d in getattr(decomp, "dependencies", None) or []:
            if max(d.todo, d.needs) <= len(todos) and todos[d.todo - 1] in by_todo:
                by_todo[todos[d.todo - 1]].setdefault("depends_on", []).append(
                    {"needs": d.needs, "bridge": d.bridge})
        causal_links = self.traversed_causal_links(graph_results)

        evidence = {}
        if stop_after == "evidence":
            from dataclasses import asdict
            best, reasoning = self.prepare_evidence(query, todo_results)
            evidence = {
                "evidence_chunks": best,
                "reasoning_context": asdict(reasoning) if reasoning else None,
                "decomposition": decomp.model_dump(),
                "stop_after": "evidence",
            }
            gen = {"answer": "", "citations": []}
        else:
            # 4) generation over the union of the best chunks — streamed live
            #    (answer_token events) whenever a progress callback is wired
            self._check_cancelled("generation")
            t0 = time.perf_counter()
            self._stage("generation",
                        n_chunks=sum(len(r.get("chunks") or [])
                                     for r in todo_results))
            gen = self.generate(
                query, todo_results, history=history,
                stream=self.progress_callback is not None,
                causal_links=causal_links if self.causal_hints else None,
            )
            self._emit(
                {"type": "generated",
                 "generate_ms": round((time.perf_counter() - t0) * 1000, 1)}
            )

        return {
            **evidence,
            "query": query,
            "todos": decomp.todos,
            "todo_results": todo_results,
            "answer": gen["answer"],
            "citations": gen["citations"],
            # author-filter audit (2026-09-11): the names that gated the
            # graph traversal (empty list = no filter applied)
            "person_names": list(decomp.person_names or []),
            # causal steering audit (2026-10-04): per-TODO intent, the
            # causal links the walk crossed, whether they reached the
            # Generator as a hint
            "causal_directions": directions,
            "causal_links": causal_links,
            "causal_hints": bool(self.causal_hints),
            "graph_context": bool(self.graph_context),
            "graph_lane": bool(self.graph_lane),
            "total_ms": round((time.perf_counter() - t_start) * 1000, 1),
        }

    @staticmethod
    def _no_graph_result(todo: str, direction: str = "none"):
        """Empty Graph_Retriever result for GRAPH_LANE=0 (the Layer-1
        alternate): no seeds, walk, children, files or probe chunks — only
        the TODO's S0 decade buckets (deterministic regex), which gate
        Layer 1."""
        from agents.graph_retriever_agent import (
            GraphRetrievalResult, extract_decades,
        )
        from agents.graph_walk import WalkResult

        return GraphRetrievalResult(
            sub_query=todo, seeds=[], seed_nominations=[],
            walk=WalkResult({}, [], [], {}, "graph_lane_off", 0.0, []),
            reflected_children=[], ranked_files=[], elapsed_ms=0.0,
            decade_filter=extract_decades(todo), causal_direction=direction,
        )

    @staticmethod
    def _todo_decades(graph_res) -> list[int] | None:
        """The TODO's S0 decade buckets (the graph lane's own filter)."""
        dec = getattr(graph_res, "decade_filter", None) or {}
        return list(dec.get("decades") or []) or None

    # ------------------------------------------------------------------ #
    # LangGraph wiring
    # ------------------------------------------------------------------ #
    def _run_langgraph(self, todos: list[str], chain) -> list[dict]:
        """Fan out the per-TODO chains through a StateGraph.

        Latency-critical design: each TODO gets its OWN graph node
        (``run_todo_0..n``) — LangGraph executes all pending nodes of one
        super-step **concurrently**. Each node runs the TODO's whole chain
        (``chain(i)``: its graph phase, then the graph picks as the prior —
        Layer 1 only as the alternate — Layer 2 and the Tier-2 C-RAG
        triage; no retrieval is re-triggered), so no TODO waits on another
        before the join. The ``todo_results`` channel uses a list-reducer so
        the parallel nodes merge their outputs without races.
        """
        from langgraph.graph import END, START, StateGraph

        def make_node(i: int):
            def run_todo_node(state: dict):
                self._check_cancelled("todo_node")
                res = chain(i)
                self._emit(
                    {"type": "todo_status", "todo": todos[i],
                     "status": "done", "elapsed_ms": res["elapsed_ms"],
                     "stage_ms": res.get("stage_ms", {})}
                )
                return {"todo_results": [res]}
            return run_todo_node

        builder = StateGraph(TodoFanoutState)
        for i in range(len(todos)):
            name = f"run_todo_{i}"
            builder.add_node(name, make_node(i))
            builder.add_edge(START, name)
            builder.add_edge(name, END)
        app = builder.compile()
        out = app.invoke(
            TodoFanoutState(todo_results=[]), config={"recursion_limit": 20}
        )
        results = list(out.get("todo_results", []))
        # preserve original TODO order
        results.sort(key=lambda r: todos.index(r["todo"]))
        return results

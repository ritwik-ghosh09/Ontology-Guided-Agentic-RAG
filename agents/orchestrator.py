"""Orchestrator, Generator and the LangGraph pipeline.

The Orchestrator splits a question into TODOs. For each TODO the graph
phase picks files, Layer 2 searches chunks inside them and Tier 2 grades
the chunks. The Generator answers from the kept chunks with citations.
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
    """Raised when the user cancels a run (checked between stages)."""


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


# keyword cues (German and English) for the causal
# intent, used when the LLM gives no valid label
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
    """Guess the causal intent of a TODO from
    keywords: causes, preconditions, effects or none."""
    t = text or ""
    if _PRECONDITION_CUES.search(t):
        return "preconditions"
    cause, effect = bool(_CAUSE_CUES.search(t)), bool(_EFFECT_CUES.search(t))
    if effect:
        return "effects"
    return "causes" if cause else "none"


# German words for the relation types and causal
# intents (shared with the reasoning context)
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
        # chunk probe nominator (eval scripts can turn it off)
        self.chunk_probe = chunk_probe
        # pick L2 chunks round robin across TODOs,
        # so one TODO cannot crowd out the others
        self.l2_fair_select = l2_fair_select
        # add the probe's children to the child reflection pool
        self.probe_children = probe_children
        # on low confidence, trim the seeds to the ones the nominators agree on
        self.seed_trim = seed_trim
        # walk causal links in the direction of the
        # TODO's causal intent (False = always forward)
        self.intent_walk = intent_walk
        # send the walked causal links to the Generator as a
        # hint (off by default, CAUSAL_HINTS=1 turns it on)
        if causal_hints is None:
            causal_hints = os.getenv("CAUSAL_HINTS", "").strip().lower() in (
                "1", "true", "on", "yes")
        self.causal_hints = causal_hints
        # give the Generator the ontology context of its
        # chunks (on by default, GRAPH_CONTEXT=0 turns it off)
        if graph_context is None:
            graph_context = os.getenv("GRAPH_CONTEXT", "1").strip().lower() \
                not in ("0", "false", "off", "no")
        self.graph_context = graph_context
        # GRAPH_LANE=0 skips the Graph Retriever and
        # uses the Layer-1 search as the prior instead
        if graph_lane is None:
            graph_lane = os.getenv("GRAPH_LANE", "1").strip().lower() \
                not in ("0", "false", "off", "no")
        self.graph_lane = graph_lane
        # Tier-2 triage mode: gated (default), strict or rescue.
        # L2_FILE_CHUNK_CAP limits the chunks per file (0 = no cap).
        self.tier2_triage = os.getenv("TIER2_TRIAGE", "gated").strip() \
            .lower()
        if self.tier2_triage not in self.TIER2_TRIAGE_MODES:
            raise ValueError(f"TIER2_TRIAGE={self.tier2_triage!r}: one of "
                             f"{', '.join(self.TIER2_TRIAGE_MODES)}")
        self.tier2_strict = self.tier2_triage == "strict"
        self.l2_file_cap = int(os.getenv("L2_FILE_CHUNK_CAP", "2") or 0)
        # ORCH_SOURCE_TODOS=1: one TODO for each work the question compares
        self.source_todos = os.getenv("ORCH_SOURCE_TODOS", "1").strip() \
            .lower() in ("1", "true", "on", "yes")
        # ORCH_TODO_DEPENDENCIES=1: record which TODO
        # needs the answer of another TODO first
        self.todo_dependencies = os.getenv("ORCH_TODO_DEPENDENCIES", "1") \
            .strip().lower() in ("1", "true", "on", "yes")
        # set when the user cancels (Esc in the UI), checked between stages
        self._cancel_event = threading.Event()

    # ------ cancellation ------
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

    # ------ events ------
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
        """Convert a GraphRetrievalResult to plain JSON for the UI events."""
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
    # Node 1: Orchestrator, query decomposition
    # ------------------------------------------------------------------ #
    @staticmethod
    def _dedupe_todos(todos: list[str], cap: int = 4) -> list[str]:
        """Remove duplicate TODOs and keep the order (at most cap)."""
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
        """Split the question into TODOs, one per event it asks about.

        Dates and names do not split a TODO, they are used as filters instead.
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
            # use the earlier turns of the chat to resolve follow-up questions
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
                # person names come only from the LLM, just dedupe them
                res.person_names = self._dedupe_names(res.person_names)
                if res.todos:
                    return res
        # fallback without LLM: one TODO per question
        # in the query (max 4), no name extraction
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
        """Map the LLM's TODO dependencies to the
        deduped TODO list and drop bad entries."""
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
        """Map each TODO to its LLM causal
        label ({} if the lists do not match)."""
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
        """Remove duplicate person names (ignoring
        case), keep the order, at most cap."""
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
        """Fallback split without LLM: one TODO per
        question in the query (split at "?"), at most 4."""
        q = (query or "").strip()
        if not q:
            return [q]
        parts = [p.strip() for p in re.split(r"\s*[?]\s+", q) if p.strip()]
        qs = [p if p.endswith(("?", ".")) else p + "?" for p in parts]
        return list(dict.fromkeys(qs))[:4] or [q]

    @staticmethod
    def _query_complexity(query: str) -> int:
        """Rough count of the facets of a query
        (1 to 4), based on connector words."""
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
    # Per-TODO retrieval: prior, Layer 2 and Tier 2
    # ------------------------------------------------------------------ #
    # prior boost per file: 1 / (k + rank) with k = 60
    PRIOR_RRF_K = 60

    def _prior(self, todo: str, graph_res) -> tuple[list[str], dict, dict,
                                                    list[dict]]:
        """Return the Layer-2 prior of a TODO.

        The prior is the file picks of the graph phase. If
        the graph lane is off or picked nothing, the Layer-1
        search over the descriptions is used instead.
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
        """Run one TODO: prior, Layer 2, then Tier 2 grading and triage."""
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
        # triage: keep the chunks that passed, based
        # on the TIER2_TRIAGE mode (no new retrieval)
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
    # Tier-2 triage
    # ------------------------------------------------------------------ #
    TIER2_PROBE_RESCUE = 3
    # a low chunk that BM25 ranked this high can also be rescued
    TIER2_LEXICAL_RESCUE_RANK = 10
    # strict mode: minimum score to keep a chunk
    TIER2_STRICT_MIN = 4
    TIER2_STRICT_FLOOR = 2
    # gated mode (default): a chunk scored 4 or unscored is kept
    # only if a Layer-2 lane ranks it this high (0 = only the 5s)
    TIER2_TRIAGE_MODES = ("gated", "strict", "rescue")
    TIER2_GATE_RANK = int(os.getenv("TIER2_GATE_RANK", "2") or 0)

    @staticmethod
    def _as_fallback(chunks: list[dict]) -> list[dict]:
        """Give unscored chunks the passing
        fallback grade (strict and rescue modes)."""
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
        """Triage the graded chunks by mode: gated, strict or rescue.

        Rescue keeps the chunks scored >= 3 and rescues at most
        TIER2_PROBE_RESCUE low chunks that the probe found or BM25 ranked high.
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
        """Strict mode: keep chunks scored >= 4,
        top up to 2 with the best 3s, no rescue."""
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
        """Gated mode (default): keep the 5s, and keep 4s or
        unscored chunks only if a Layer-2 lane ranks them high.

        If fewer than TIER2_STRICT_FLOOR are kept, top
        up with the rest (4s, then unscored, then 3s).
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
    # Generator: answers only from the raw chunks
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
        """Pick the best chunks across all TODOs, without duplicates.

        With fair_select the chunks are taken round robin,
        one TODO at a time, so every TODO gets a share.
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
        """Return the causal links the walk
        crossed, per TODO, without duplicates."""
        out: list[dict] = []
        seen: set[tuple] = set()
        for gr in graph_results or []:
            walk = getattr(gr, "walk", None)
            for e in (getattr(walk, "trajectory", None) or []):
                # RELATES_TO is not a causal link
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
        """Build the German hint block that
        lists the walked links (not citable)."""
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

    # Generator prompt: the question, history, theme links and rules go to the
    # system prompt, the sub-questions with their chunks go to the user prompt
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

    GENERATOR_CHUNK_CHARS = 1800   # minimum chars per chunk
    # total chunk text in the prompt (chars), 0 = fixed 1800 chars per chunk
    GENERATOR_CONTEXT_CHARS = int(os.getenv("GENERATOR_CONTEXT_CHARS",
                                            "60000"))
    GENERATOR_CTX_FRACTION = 0.5
    GENERATOR_REPLY_TOKENS = 4096
    GENERATOR_CHARS_PER_TOKEN = 3.0   # conservative for German (~3.8)

    def _excerpt_budget(self, n: int) -> int:
        """Total chars for the chunk texts,
        limited by the model's context window."""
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
        """Return the chunk texts for the prompt within the shared budget.

        Short chunks are shown whole. A long chunk is cut to the
        windows that share the most words with the question.
        """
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
        """Build the system and user prompt for the Generator."""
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
        # use the chat history only to understand follow-up
        # questions, the chunks stay the only evidence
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
                # [n] follows the order of the chunks in the context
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
        """Generator: answer only from the raw chunks, with [n] citations.

        With graph_context the chunks are grouped by sub-question
        and theme, and the links between the themes are added.
        """
        llm = self.llm
        best = self._best_chunks(
            todo_results, fair_select=self.l2_fair_select,
            file_cap=getattr(self, "l2_file_cap", 0),
        )
        if not best:
            # every chunk was dropped at Tier 2: no evidence, so no answer
            answer = self.NO_EVIDENCE_ANSWER
            if stream:
                self._emit({"type": "answer_start"})
                self._emit({"type": "answer_token", "token": answer})
            return {"answer": answer, "citations": []}
        best, reasoning = self.prepare_evidence(query, todo_results)
        if stream:
            # send the citation list before the answer
            # so the live stream can show sources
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
    # Full run of the pipeline:
    # 1. split the question into TODOs
    # 2. run the chain of each TODO in parallel (graph, prior, Layer 2, Tier 2)
    # 3. generate the answer from the best chunks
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
        self._cancel_event.clear()   # new run, clear an old cancel
        self._emit({"type": "query", "query": query})

        # 1) split the question (uses the chat history)
        self._check_cancelled("decompose")
        t0 = time.perf_counter()
        self._stage("decompose")
        decomp = self.decompose(query, history=history)
        todos = self._dedupe_todos(decomp.todos) or [query.strip()]
        decomp.todos = todos   # the run's ONE canonical TODO list
        dmap = self._direction_map(decomp.todos, decomp.causal_directions)
        directions = [dmap.get(t) or causal_direction(t) for t in todos]
        decomp.causal_directions = directions
        # every agent and the UI get exactly this TODO list
        self._emit(
            {"type": "todos_created",
             "todos": todos,
             "causal_directions": directions,
             "decompose_ms": round((time.perf_counter() - t0) * 1000, 1)}
        )

        # 2) one chain per TODO (graph phase, prior,
        # Layer 2, Tier 2), the chains run in parallel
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
            # live update: send the TODO's ontology
            # path as soon as its graph phase is done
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

        # 3) fan out (LangGraph or a thread pool), then join all chunks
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
        # TODO dependencies: tell the Generator which sub-question a TODO needs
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
            # 4) generate the answer from the best
            # chunks, streamed live if possible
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
            # names used by the author filter ([] = no filter)
            "person_names": list(decomp.person_names or []),
            # causal intent per TODO and the causal links the walk crossed
            "causal_directions": directions,
            "causal_links": causal_links,
            "causal_hints": bool(self.causal_hints),
            "graph_context": bool(self.graph_context),
            "graph_lane": bool(self.graph_lane),
            "total_ms": round((time.perf_counter() - t_start) * 1000, 1),
        }

    @staticmethod
    def _no_graph_result(todo: str, direction: str = "none"):
        """Empty graph result for GRAPH_LANE=0,
        with only the decade buckets of the TODO."""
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
        """Run the TODO chains as parallel nodes of a LangGraph StateGraph."""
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

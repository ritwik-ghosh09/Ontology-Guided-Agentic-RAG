"""
Reflector agent — Agentic_Pipeline.md "Reflector agent" + Ingestion-and-Retrieval.md §B.4/B.5.

Three duties (all structured, all with deterministic fallbacks):

1. **Parent-seed arbitration** (upstream): from the top-10 nominations of the
   Graph_Retriever's LLM catalog read, the (optional) jina-v3 vector ranking
   and the chunk probe, chooses the most relevant and faithful parent seeds —
   strictly fewer than 4 (schema-enforced). Every candidate is shown with its
   definition. Fallback: the nominators' union, consensus-first, capped
   at 4.
2. **Child reflection** (granular oversight): after the single PPR walk, picks
   the faithful and most relevant child sub-themes — fewer than 10 — which
   receive the analytic γ boost on their walk mass. Children are shown with
   their definitions and parent labels, listed by concept_id, and since
   2026-10-18 (user directive) with their walk mass and chunk-probe hits.
   Then, per kept child, **file selection** (Stage 5, 2026-10-10): ONE call
   over the child's shortlisted member files (Descriptions, and since
   2026-10-18 each file's walk score and probe hits) picks at most 6 (2
   until 2026-10-18) by relevance and facet coverage — never one call per
   file. Seed arbitration shows each candidate's concept-vector score and
   probe hits as well (2026-10-18).
3. **Corrective-RAG scoring** (downstream, Tier 2): integer 1-5 relevance
   score per top-k chunk from the Vector_Retriever (2026-10-09: each chunk
   scored on its own against the sub-question; 2026-10-11: by relevance and
   facet coverage, top 20 chunks). 2026-10-18 (user directive): judged by
   its RAW text — no longer its ``chunk_summary``, which omits incidental
   mentions (traced on v6: both gold chunks of a row scored 1/5 on their
   summaries). The chunks go out in batches sized for no more than 6
   concurrent calls (process-wide), each batch kept within half of the
   serving model's context window. The Orchestrator keeps chunks scored
   >= 3 and rescues at most 3 lower ones by the chunk probe or the BM25
   lane — no retrieval is ever re-triggered. The Tier-1 file scoring was
   removed (2026-10-12): its scores were never read, so it could not
   change the chunks.
"""

from __future__ import annotations

import concurrent.futures as cf
import logging
import math
import os
import re
import threading
from dataclasses import dataclass
from typing import Optional

from pydantic import BaseModel, Field, ValidationError, field_validator

from agents.llm import get_llm

logger = logging.getLogger(__name__)

MAX_SEEDS = 3       # "< 4" — hard cap, schema-enforced
LOW_CONF_MAX_SEEDS = 4  # low-confidence trim: up to 4 cross-nominator themes
FALLBACK_MAX_SEEDS = 4  # failed arbitration call: up to 4 consensus-first themes
MAX_CHILDREN = 9    # "< 10" — hard cap, schema-enforced
# Stage 5 (2026-10-10): at most this many member files picked per kept child
# (2 until 2026-10-18; raised to 6 by user directive)
FILE_SELECT_MAX = int(os.getenv("FILE_SELECT_MAX", "6"))
FILE_SELECT_DESC_CHARS = 1000  # corpus Descriptions: median 513, max 960 chars
TIER2_MAX_CHUNKS = 20   # the top 20 Layer-2 chunks are scored (2026-10-11)
# Tier-2 batching over RAW chunks (2026-10-18): batch size = ceil(n / 6) so
# at most 6 calls run at once — process-wide, across concurrent TODOs — and
# a batch that would exceed TIER2_CTX_FRACTION of the serving model's
# context window (minus the reply reserve) is split further. Since
# 2026-11-10 the number of calls depends on the model (TIER2_CALLS_BY_MODEL).
TIER2_MAX_CONCURRENT = int(os.getenv("TIER2_MAX_CONCURRENT", "6"))
# Calls per sub-question by serving model (2026-11-10, user: batch size by
# model; eval/test/ab_tier2_calls.py). gpt-oss-120b scores the top 20 in 2
# calls of 10: chunk P 0.358 → 0.375, R 0.531 → 0.548 (CIs span 0), gold AUC
# 0.847 → 0.869, no null reply, ~22 s a call. Every other model keeps
# ceil(n / ceil(n / 6)) = 5 calls of 4: DeepSeek-V4-Flash's 10-chunk calls
# overran the 90 s call timeout on FAU (median 131 s, 13 % null replies vs
# 8.5 %), Phi-4-mini's 16k window splits the batches further either way.
# TIER2_CALLS overrides the table for every model (0 = per model).
TIER2_CALLS_BY_MODEL = {"gpt-oss-120b": 2}
TIER2_CALLS = int(os.getenv("TIER2_CALLS", "0") or 0)
TIER2_CTX_FRACTION = 0.5
TIER2_REPLY_TOKENS = 4096        # reasoning + one verdict per chunk
TIER2_CHARS_PER_TOKEN = 3.0      # conservative for German (measured ~3.8)
# a book-sized chunk (p99 10.9k chars, max 3.4 M) is shown by its windows
# that share the most terms with the sub-question
TIER2_CHUNK_MAX_CHARS = int(os.getenv("TIER2_CHUNK_MAX_CHARS", "12000"))
# The grade runs recorded before 2026-11-11 gave a chunk the model returned
# no verdict for (or a chunk without text): the optimistic 4, which passed
# the triage. Record replays (eval/test/ab_*.py) still use it. Since
# 2026-11-11 (user directive) live grading leaves such a chunk UNSCORED
# (quality None, ``unscored``): it is kept only when the retriever ranks it
# high (``AgenticPipeline._triage_gated``) — no re-ask, no extra LLM call.
# Phi-4-mini-instruct returned fewer verdicts than chunks in 241 of 896
# calls; ~40 % of its kept non-gold chunks had never been graded.
TIER2_FALLBACK_SCORE = 4
_TIER2_SLOTS = threading.BoundedSemaphore(TIER2_MAX_CONCURRENT)


def _concept_line(cid: str, concepts: Optional[dict], suffix: str = "") -> str:
    """One candidate concept rendered for the Reflector: label, German
    label and definition — never the bare concept_id alone."""
    node = (concepts or {}).get(cid) or {}
    head = (
        f"- {cid} | {node.get('concept') or '?'} | "
        f"DE: {node.get('concept_de') or '?'}{suffix}"
    )
    definition = node.get("definition") or "(no definition available)"
    return f"{head}\n  Definition: {definition}"


class SeedArbitration(BaseModel):
    """Reflector seed-arbitration response (parents, < 4)."""
    seed_concept_ids: list[str] = Field(
        default_factory=list,
        description="Most relevant & faithful parent concept_ids, best first",
    )
    confidence: str = Field(
        "medium",
        description=(
            "high: multiple nominators clearly agree on the picked seeds; "
            "medium: plausible but partially conflicting nominations; "
            "low: nominations disagree strongly or none seems grounded"
        ),
    )
    reasoning: str = ""

    @field_validator("seed_concept_ids")
    @classmethod
    def _cap(cls, v: list[str]) -> list[str]:
        return v[:MAX_SEEDS]

    @field_validator("confidence")
    @classmethod
    def _conf(cls, v: str) -> str:
        v = str(v or "").strip().lower()
        return v if v in ("high", "medium", "low") else "medium"


class ChildReflection(BaseModel):
    """Reflector child-reflection response (children, < 10)."""
    child_concept_ids: list[str] = Field(
        default_factory=list,
        description="Faithful & most relevant child concept_ids, best first",
    )
    reasoning: str = ""

    @field_validator("child_concept_ids")
    @classmethod
    def _cap(cls, v: list[str]) -> list[str]:
        return v[:MAX_CHILDREN]


class FilePick(BaseModel):
    """One Stage-5 pick, tied to the file's number in the child's list."""
    file: int = Field(description="The document's number as given, e.g. 4")
    reason: str = Field(
        default="",
        description="One short sentence: what of the sub-question the "
                    "Description covers",
    )


# a short prose reply that declines every document ("No documents were
# selected.", "Keine relevanten Dokumente.") — the empty selection
_NO_PICK_RE = re.compile(
    r"^\W*(none|nothing|no\b[^{]*\b(documents?|selected|relevant)"
    r"|keine?[nrs]?\b[^{]*\b(dokument\w*|ausgewählt|relevant\w*))", re.I)


class ChildFileSelection(BaseModel):
    """Stage-5 Reflector response for ONE child: its most relevant files."""
    selected: list[FilePick] = Field(
        default_factory=list,
        description="Most relevant documents, best first; empty when no "
                    "Description bears on the sub-question",
    )

    @classmethod
    def model_validate_json(cls, json_data, **kw):
        """A prose "nothing selected" reply instead of JSON is the empty
        selection (2026-10-19: qwen3.8-27b answered "No documents were
        selected." and the child fell back to walk-score picks)."""
        try:
            return super().model_validate_json(json_data, **kw)
        except ValidationError:
            text = (json_data.decode() if isinstance(json_data, bytes)
                    else str(json_data)).strip()
            if len(text) < 300 and "{" not in text and _NO_PICK_RE.match(text):
                return cls()
            raise


class ChunkScore(BaseModel):
    """One Tier-2 verdict, tied to its chunk number — not to a list
    position."""
    chunk: int = Field(description="The chunk's number as given, e.g. 3")
    score: int = Field(description="1-5, this chunk alone vs the sub-question")
    reason: str = Field(default="", description="One short sentence")

    @field_validator("score")
    @classmethod
    def _range(cls, v: int) -> int:
        return max(1, min(5, v))


class ChunkScores(BaseModel):
    """Corrective-RAG Tier-2 batch: one independent verdict per chunk."""
    verdicts: list[ChunkScore] = Field(default_factory=list)


@dataclass
class ReflectionOutcome:
    ok: bool
    value: object
    fallback_used: bool
    reasoning: str = ""


class ReflectorAgent:
    """High-reasoning arbiter — one shared instance across the pipeline."""

    def __init__(self, model: str | None = None, temperature: float = 0.1):
        self.llm = get_llm()
        self._model_override = model    # explicit override (tests) or None
        self.model = model or self.llm.reasoning
        self.temperature = temperature

    def _current_model(self) -> str:
        """Live role lookup — a UI model change mid-session applies to the
        next Reflector call without re-instantiating the pipeline."""
        return self._model_override or self.llm.reasoning

    # ------------------------------------------------------------------ #
    # 1. Parent-seed arbitration
    # ------------------------------------------------------------------ #
    def arbitrate_seeds(
        self,
        sub_query: str,
        llm_nominations: list[dict],
        vector_nominations: Optional[list[dict]],
        probe_nominations: Optional[list[dict]] = None,
        trim_low_confidence: bool = True,
        concepts: Optional[dict] = None,
        candidate_scores: Optional[dict] = None,
    ) -> Optional[list[str]]:
        """Return < 4 faithful parent concept_ids, or None on failure.

        ``candidate_scores`` (2026-10-18, user directive): per parent its
        ``vector_score`` (concept-vector similarity to the TODO) and
        ``probe_hits`` (chunk-probe chunks in its member works), shown next
        to every candidate. There is no walk mass yet — the seeds start
        the walk.

        ``concepts`` (concept_id -> node properties) supplies each
        candidate's label, German label and definition: the Reflector
        judges facet coverage and causal faithfulness on the definitions,
        never on bare concept_id strings.

        Third nominator (2026-09-11): `probe_nominations` — parents
        frequency-ranked from a deterministic chunks-collection probe.
        Entity-heavy TODOs (fact questions naming persons/places/honors)
        carry signal that lives only in raw chunk text, invisible to both
        the catalog-LLM and the concept-vector ranking; the probe list is
        the one grounded in the actual entity-bearing documents. The
        arbiter weighs it accordingly.

        Fix 3 (2026-09-12, revised 2026-10-04): the LLM returns a
        `confidence` verdict. On LOW confidence the deterministic post-trim
        keeps ONLY themes common to the nominators' lists (appearing in
        >= 2 of the three), up to 4 — the probe's top suggestion gets no
        special entry. Measured on the v5 eval: low-confidence rows seeded
        from scattered single-nominator picks had ZERO gold hits; consensus
        themes are the grounded ones. HIGH/MEDIUM confidence keeps the
        full <= 3 picks (multi-facet questions unaffected).
        """
        # deterministic degenerate cases first
        llm_ids = [n["concept_id"] for n in (llm_nominations or [])]
        vec_ids = [n["concept_id"] for n in (vector_nominations or [])]
        probe_ids = [n["concept_id"] for n in (probe_nominations or [])]
        if not llm_ids and not vec_ids and not probe_ids:
            return None
        if not concepts:
            logger.warning("seed arbitration without concept definitions")

        llm = self.llm
        # one entry per candidate with its definition and which nominators
        # ranked it where (consensus candidates listed first)
        ranks: dict[str, list[str]] = {}
        for name, ids in (("LLM", llm_ids), ("probe", probe_ids),
                          ("vector", vec_ids)):
            for r, cid in enumerate(ids[:10], 1):
                ranks.setdefault(cid, []).append(f"{name} #{r}")
        scores = candidate_scores or {}

        def _score_txt(cid: str) -> str:
            sc = scores.get(cid) or {}
            parts = []
            if sc.get("vector_score") is not None:
                parts.append(f"vector score {sc['vector_score']:.3f}")
            if "probe_hits" in sc:
                parts.append(f"probe hits {sc['probe_hits']}")
            return "".join(f" | {p}" for p in parts)

        candidates_txt = "\n".join(
            _concept_line(
                cid, concepts,
                f" | nominated by: {', '.join(ranks[cid])}{_score_txt(cid)}"
            )
            for cid in self._consensus_order(
                llm_ids[:10], vec_ids[:10], probe_ids[:10]
            )
        )
        system = (
            "You are the Reflector agent for a historic-German-text retrieval "
            "pipeline. Three nominators proposed parent concepts of a causal "
            "ontology for the given TODO: (a) an LLM reading the 66-concept "
            "catalog, (b) a vector similarity ranking, (c) a CHUNK PROBE — "
            "parents whose member documents' raw text chunks actually match "
            "the TODO (entity-heavy fact questions: the named entity often "
            "appears ONLY in chunk text, so the probe list is the one "
            "grounded in entity-bearing documents). Each candidate is listed "
            "with its label, German label, DEFINITION, the rank each "
            "nominator gave it, its VECTOR SCORE (similarity of the TODO to "
            "the concept's text; higher = closer) and its PROBE HITS (how "
            "many of the raw-text chunks the probe retrieved for the TODO "
            "lie in the concept's member works). Use the scores as evidence "
            "next to the definitions. Judge every candidate by its DEFINITION "
            "against the TODO: coverage of the question's facets, CAUSAL "
            "faithfulness (for causal questions keep the concept of the "
            "event the TODO asks about — the graph walk follows its causal "
            "links towards the causes, preconditions or effects the TODO "
            "asks for — plus clearly fitting cause-concepts), "
            "German/English label-paraphrase traps (historic orthography, "
            "e.g. 'Zensur' vs 'censorship' — a matching label with a "
            "non-matching definition is a trap). Then select the MOST "
            "relevant and FAITHFUL parent concepts — STRICTLY FEWER THAN 4 "
            "— to seed the graph walk. CARDINALITY: a single-event TODO "
            "needs 1-2 seeds; return 3 ONLY when the TODO genuinely spans "
            "three distinct themes. Fewer, well-chosen seeds beat many "
            "diluted ones. Also report your CONFIDENCE in the picks (high / "
            "medium / low) — low when the nominators disagree strongly or "
            "no candidate's definition seems grounded in the TODO."
        )
        user = (
            f"TODO: {sub_query}\n\n"
            f"Candidate parent concepts:\n{candidates_txt}\n\n"
            f"Return the parent seed concept_ids and your confidence."
        )
        res = llm.structured(
            self._current_model(), system, user, SeedArbitration,
            temperature=self.temperature,
        )
        valid = set(llm_ids) | set(vec_ids) | set(probe_ids)
        if res and res.seed_concept_ids:
            picks = [c for c in res.seed_concept_ids if c in valid][:MAX_SEEDS]
            if picks:
                if trim_low_confidence and (
                    getattr(res, "confidence", "medium") == "low"
                ):
                    trimmed = self._consensus_trim(
                        picks, llm_ids, vec_ids, probe_ids
                    )
                    if trimmed:
                        picks = trimmed
                return picks
        # fallback (call failed / unparseable / no valid pick): the union of
        # the three lists, consensus-first, capped — never the whole union
        order = self._consensus_order(llm_ids, vec_ids, probe_ids)
        return order[:FALLBACK_MAX_SEEDS] or None

    # ------------------------------------------------------------------ #
    # Fix 3 helpers — cross-nominator consensus
    # ------------------------------------------------------------------ #
    @staticmethod
    def _consensus_order(
        llm_ids: list[str], vec_ids: list[str], probe_ids: list[str]
    ) -> list[str]:
        """Union-dedup, consensus-first (seeds in >= 2 lists before
        single-list seeds), preserving first-seen order within tiers."""
        lists = [llm_ids, vec_ids, probe_ids]
        counts: dict[str, int] = {}
        for lst in lists:
            for cid in lst:
                counts[cid] = counts.get(cid, 0) + 1
        cons = [cid for cid in counts if counts[cid] >= 2]
        rest = [cid for cid in counts if counts[cid] == 1]
        # preserve nomination order inside each tier
        cons_sorted = [c for c in (llm_ids + probe_ids + vec_ids) if c in cons]
        rest_sorted = [c for c in (llm_ids + probe_ids + vec_ids) if c in rest]
        seen: set[str] = set()
        out: list[str] = []
        for cid in cons_sorted + rest_sorted:
            if cid not in seen:
                seen.add(cid)
                out.append(cid)
        return out

    @classmethod
    def _consensus_trim(
        cls,
        picks: list[str],
        llm_ids: list[str],
        vec_ids: list[str],
        probe_ids: list[str],
    ) -> list[str]:
        """Low-confidence trim: ONLY themes common to >= 2 nominator lists,
        up to LOW_CONF_MAX_SEEDS. The Reflector's own consensus picks come
        first, then the remaining consensus themes in nomination order; the
        probe's top suggestion gets no special entry. No consensus at all
        → the Reflector's top-2 picks (a walk needs seeds)."""
        lists = [llm_ids, vec_ids, probe_ids]
        consensus = [
            cid for cid in cls._consensus_order(llm_ids, vec_ids, probe_ids)
            if sum(1 for lst in lists if cid in lst) >= 2
        ]
        out = [c for c in picks if c in consensus]
        out += [c for c in consensus if c not in out]
        out = out[:LOW_CONF_MAX_SEEDS]
        if not out:
            out = picks[:2]
        return out

    # ------------------------------------------------------------------ #
    # 2. Child reflection (granular oversight)
    # ------------------------------------------------------------------ #
    def reflect_children(
        self, sub_query: str, pool: list[dict],
        concepts: Optional[dict] = None,
    ) -> Optional[list[str]]:
        """Pick < 10 faithful child concept_ids from the reflection pool.

        Each child is shown with its definition and its parent's label
        (resolved through ``concepts``), never as a bare concept_id, listed
        by concept_id; ``pool`` stays in mass order for the fallback.
        2026-10-18 (user directive; hidden since 2026-10-10): every child
        also shows its walk mass and its chunk-probe hits.
        """
        if not pool:
            return None
        llm = self.llm
        concepts = concepts or {}

        def _entry(c: dict) -> str:
            parent = concepts.get(c.get("parent_concept")) or {}
            parent_label = (
                parent.get("concept") or c.get("parent_concept") or "?"
            )
            line = (
                f"- {c['concept_id']} | {c.get('concept') or '?'} | "
                f"DE: {c.get('concept_de') or '?'} | parent: {parent_label}"
                f" | walk mass {float(c.get('walk_mass', c.get('mass', 0.0))):.4g}"
                f" | probe hits {int(c.get('probe_hits') or 0)}"
            )
            definition = (
                c.get("definition")
                or (concepts.get(c["concept_id"]) or {}).get("definition")
                or "(no definition available)"
            )
            titles = "; ".join(c.get("titles") or [])[:200]
            return (
                f"{line}\n  Definition: {definition}"
                + (f"\n  Example titles: {titles}" if titles else "")
            )

        pool_txt = "\n".join(
            _entry(c) for c in sorted(pool, key=lambda c: c["concept_id"])
        )
        system = (
            "You are the Reflector agent. The candidate sub-themes below "
            "come from a two-level theme ontology (66 parent themes → their "
            "children), each with its DEFINITION, its parent theme, "
            "example member titles, its WALK MASS (how much of the graph "
            "walk from the TODO's seed themes reached it; higher = closer "
            "to the seeds) and its PROBE HITS (how many of the raw-text "
            "chunks retrieved for the TODO lie in its member works); the "
            "list order carries no meaning. Use the scores as evidence next "
            "to the definitions. "
            "Select the children that are FAITHFUL and MOST RELEVANT to the "
            "TODO — STRICTLY FEWER THAN 10 — and drop the rest. Judge each "
            "child on its own by its DEFINITION: does it actually cover the "
            "TODO's facet, and is it causally faithful to what the TODO "
            "asks? Is the German label a paraphrase trap?"
        )
        user = f"TODO: {sub_query}\n\nCandidate children:\n{pool_txt}"
        res = llm.structured(
            self._current_model(), system, user, ChildReflection,
            temperature=self.temperature,
        )
        valid = {c["concept_id"] for c in pool}
        if res and res.child_concept_ids:
            picks = [c for c in res.child_concept_ids if c in valid][
                :MAX_CHILDREN
            ]
            if picks:
                return picks
        # deterministic fallback: top-k by walk mass
        return [c["concept_id"] for c in pool[:5]]

    _FILE_SELECT_SYSTEM = (
        "You are the Reflector agent selecting documents for a sub-question "
        "over a historic German corpus. The sub-theme below was already "
        "judged relevant to the sub-question; you now see some of its "
        "member documents, each with title, author, year, the corpus "
        "Description of the work, its WALK SCORE (its theme's mass in the "
        "graph walk times the similarity of its Description to the "
        "sub-question; higher = more central) and its PROBE HITS (how many "
        "of the raw-text chunks retrieved for the sub-question come from "
        "this document). Choose AT MOST {k} documents, best first: "
        "those whose Description is the most relevant to the sub-question "
        "and covers the most of its facets, judged on two criteria:\n"
        "- relevance: the Description itself states content that bears on "
        "what the sub-question asks — shared keywords, genre or period "
        "alone are not enough, and do not assume content the Description "
        "does not state;\n"
        "- facet coverage: how many of the sub-question's facets (its "
        "event, actors, period and aspect) the Description covers.\n"
        "Judge every Description on its own merits against the "
        "sub-question, using the scores as evidence next to it; the list "
        "order carries no meaning. Choose fewer than {k} when fewer fit, and "
        "none when no Description bears on the sub-question. Return each "
        "choice as the document's number as given, with one short reason."
    )

    def select_child_files(
        self, sub_query: str, child: dict, files: list[dict],
        max_pick: int = FILE_SELECT_MAX,
    ) -> Optional[list[dict]]:
        """Stage 5: ONE call for one kept child over its shortlisted files.

        ``child`` is the concept node (label, German label, definition);
        ``files`` are file cards (``filepath``/``title``/``author``/``year``/
        ``description``, and ``walk_score``/``probe_hits`` shown since
        2026-10-18). Returns ``[{filepath, reason, rank}]`` best first
        (``[]`` = the Reflector found no Description that fits), or None
        when the call failed (the caller falls back).
        """
        if not files:
            return []
        def _scores(f: dict) -> str:
            parts = []
            if f.get("walk_score") is not None:
                parts.append(f"Walk score: {float(f['walk_score']):.4g}")
            if f.get("probe_hits") is not None:
                parts.append(f"Probe hits: {int(f['probe_hits'])}")
            return "".join(f" | {p}" for p in parts)

        listing = "\n".join(
            f"[{i+1}] Title: {f.get('title') or '?'} | Author: "
            f"{f.get('author') or '?'} | Year: {f.get('year') or '?'}"
            f"{_scores(f)}\n"
            f"    Description: "
            f"{(f.get('description') or '(no description available)')[:FILE_SELECT_DESC_CHARS]}"
            for i, f in enumerate(files)
        )
        user = (
            f"Sub-question: {sub_query}\n\n"
            f"Sub-theme: {child.get('concept') or '?'} "
            f"(DE: {child.get('concept_de') or '?'})\n"
            f"  Definition: {child.get('definition') or '(none)'}\n\n"
            f"Documents ({len(files)}):\n{listing}"
        )
        res = self.llm.structured(
            self._current_model(),
            self._FILE_SELECT_SYSTEM.format(k=max_pick), user,
            ChildFileSelection, temperature=self.temperature,
        )
        if res is None:
            return None
        picks, seen = [], set()
        for p in res.selected:
            if 1 <= p.file <= len(files) and p.file not in seen:
                seen.add(p.file)
                picks.append({"filepath": files[p.file - 1]["filepath"],
                              "reason": p.reason, "rank": len(picks) + 1})
            if len(picks) >= max_pick:
                break
        return picks

    # ------------------------------------------------------------------ #
    # 3. Corrective-RAG scoring (Tier 2)
    # ------------------------------------------------------------------ #
    _TIER2_SYSTEM = (
        "You are the Reflector agent evaluating chunk-level retrieval "
        "(Tier 2) for ONE sub-question over a historic German corpus; the "
        "sub-question is given at the top of the message, and every chunk "
        "is compared with it. Each retrieved text passage (chunk) is shown "
        "by its raw text alone, in historic German (a very long passage by "
        "its excerpts, joined by '[…]'). Read the text itself: the "
        "evidence may be a single sentence anywhere in it. You receive "
        "several numbered chunks in one message, but you must judge EACH "
        "chunk INDEPENDENTLY: grade it on three things only — the "
        "sub-question, that chunk's own raw text, and the criteria below. "
        "The other chunks in the message are not context for it: never "
        "let what they contain raise or lower its score, and do not "
        "compare, rank or calibrate the chunks against each other. A chunk "
        "must get exactly the score it would get if it were the only chunk "
        "shown (several chunks may share a score; none has to be the best "
        "or the worst). Score each chunk on two criteria — "
        "relevance (does the passage bear on what the sub-question asks, "
        "not merely share its topic or keywords?) and facet coverage (how "
        "many of the sub-question's facets — its event, actors, period and "
        "aspect — the passage covers) — with an "
        "absolute integer 1-5:\n"
        "1 = unrelated to the sub-question;\n"
        "2 = same broad topic, but none of the sub-question's facets;\n"
        "3 = relevant to one facet of the sub-question, without concrete "
        "evidence;\n"
        "4 = relevant, containing concrete evidence for some of the "
        "sub-question's facets;\n"
        "5 = relevant, containing concrete evidence that covers the "
        "sub-question's main facets — it directly answers it.\n"
        "Return one verdict per chunk: its number as given, its score and "
        "one short reason."
    )

    @staticmethod
    def tier2_user_message(todo: str, texts: list[str]) -> str:
        """The Tier-2 user message: the sub-question and the numbered raw
        chunk texts — nothing else (no title, rank or score; 2026-10-27)."""
        items = "\n\n".join(f"[{n+1}]\n{t.strip()}"
                             for n, t in enumerate(texts))
        return (f"Sub-question: {todo}\n\n"
                f"Chunks (score each against the sub-question):\n\n{items}")

    def _score_tier2_batch(
        self, todo: str, batch: list[dict], texts: list[str]
    ) -> list[int | None]:
        """One call for one batch, each chunk judged on its own by its raw
        text (``texts``: the chunk text, windowed when over
        TIER2_CHUNK_MAX_CHARS). A chunk without text, or without a verdict
        in the reply (a failed call included), stays unscored (None) —
        since 2026-11-11; it was the optimistic fallback 4 before. No
        re-ask: the triage decides by the retriever's ranks."""
        judged = [i for i, t in enumerate(texts) if t.strip()]
        scores: list[int | None] = [None] * len(batch)
        if len(judged) < len(batch):
            logger.info("Tier-2 batch: %d/%d chunks without text → "
                        "unscored", len(batch) - len(judged), len(batch))
        if not judged:
            return scores
        user = self.tier2_user_message(todo, [texts[i] for i in judged])
        with _TIER2_SLOTS:
            res = self.llm.structured(self._current_model(),
                                      self._TIER2_SYSTEM, user, ChunkScores,
                                      temperature=self.temperature)
        by_num = {v.chunk: v.score for v in (res.verdicts if res else [])}
        missed = 0
        for n, i in enumerate(judged):
            if n + 1 in by_num:
                scores[i] = by_num[n + 1]
            else:
                missed += 1
        if missed:
            logger.info("Tier-2 batch: %d/%d chunks without a verdict → "
                        "unscored", missed, len(judged))
        return scores

    def _tier2_budget_chars(self) -> int:
        """Per-call chunk-text budget (chars) for the current model: half
        its context window minus the system prompt and the reply reserve."""
        ctx = self.llm.context_window(self._current_model())
        tokens = (ctx * TIER2_CTX_FRACTION - TIER2_REPLY_TOKENS
                  - len(self._TIER2_SYSTEM) / TIER2_CHARS_PER_TOKEN)
        return max(2000, int(tokens * TIER2_CHARS_PER_TOKEN))

    def _tier2_calls(self, n: int) -> int:
        """Calls for ``n`` chunks before the context-window split:
        TIER2_CALLS, else the serving model's TIER2_CALLS_BY_MODEL entry,
        else ceil(n / ceil(n / TIER2_MAX_CONCURRENT)) (5 for the top 20)."""
        calls = TIER2_CALLS or TIER2_CALLS_BY_MODEL.get(self._current_model())
        return calls or math.ceil(n / math.ceil(n / TIER2_MAX_CONCURRENT))

    @staticmethod
    def _tier2_batches(lengths: list[int], budget: int,
                       n_calls: int) -> list[list[int]]:
        """Partition chunk indices into ``n_calls`` (or more) batches of
        near-equal text length (longest-first greedy), each within
        ``budget`` chars; indices stay in rank order inside a batch."""
        n = len(lengths)
        k = max(1, min(n_calls, n))
        while True:
            bins: list[list[int]] = [[] for _ in range(k)]
            load = [0] * k
            for i in sorted(range(n), key=lambda i: -lengths[i]):
                b = min(range(k), key=lambda j: load[j])
                bins[b].append(i)
                load[b] += lengths[i]
            if max(load) <= budget or k >= n:
                return [sorted(b) for b in bins if b]
            k += 1

    def score_tier2_chunks(
        self, todo: str, chunks: list[dict]
    ) -> list[dict]:
        """Score each retrieved chunk 1-5 (faithfulness + context relevance).

        The top TIER2_MAX_CHUNKS chunks are judged by their RAW text alone
        (2026-10-18; since 2026-10-27 without the work's title — only the
        sub-question, the chunk text and the rubric). The chunks go out in
        ``_tier2_calls`` calls — 2 of 10 for gpt-oss-120b, else 5 of 4
        (2026-11-10) — at most TIER2_MAX_CONCURRENT at once (a process-wide
        semaphore also caps concurrent TODOs), and a batch over half of the
        model's context window is split further. Within a batch every chunk is
        judged on its own against the sub-question (absolute rubric, no
        comparison) by relevance and facet coverage.

        chunks: [{id, title, text_chunk, ...}] — returns the same dicts
        (input order) with 'quality' and 'pass' (= quality >= 3). A chunk
        without a verdict (2026-11-11) gets quality None, pass None and
        ``unscored`` True.
        """
        from retrieval.text_windows import best_windows

        if not chunks:
            return []
        listed = chunks[:TIER2_MAX_CHUNKS]
        if len(chunks) > len(listed):
            logger.warning("Tier-2: %d chunks beyond the top %d are not "
                           "scored", len(chunks) - len(listed), len(listed))
        budget = self._tier2_budget_chars()
        cap = min(TIER2_CHUNK_MAX_CHARS, budget)
        texts = [best_windows(c.get("text_chunk") or "", todo, cap)
                 for c in listed]
        plan = self._tier2_batches([len(t) + 200 for t in texts], budget,
                                   self._tier2_calls(len(listed)))
        with cf.ThreadPoolExecutor(
                max_workers=min(len(plan), TIER2_MAX_CONCURRENT)) as ex:
            results = list(ex.map(
                lambda b: self._score_tier2_batch(
                    todo, [listed[i] for i in b], [texts[i] for i in b]),
                plan))
        logger.info("Tier-2: %d chunks in %d calls (budget %d chars/call)",
                    len(listed), len(plan), budget)
        scored: dict[int, int | None] = {}
        for b, sc in zip(plan, results):
            for i, v in zip(b, sc):
                scored[i] = v
        out = []
        for i, c in enumerate(listed):
            d = dict(c)
            if scored[i] is None:
                d["quality"], d["pass"], d["unscored"] = None, None, True
            else:
                d["quality"] = int(scored[i])
                d["pass"] = scored[i] >= 3
            out.append(d)
        n_un = sum(1 for d in out if d.get("unscored"))
        if n_un:
            logger.info("Tier-2: %d/%d chunks unscored", n_un, len(out))
        return out

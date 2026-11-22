"""Stages 10 / 11 / 11b / 14: stratified candidates, two-pass cascade
arbitration, direction-dispute re-arbitration, DAG enforcement
(``causal_edges.py`` rewrite).

Stage 10 — stratified candidate generation
    Per node, unordered pairs from three strata (deduplicated, global cap 400):
      (a) within-parent: top-4 nearest centroids sharing the dominant parent;
      (b) cross-domain:  top-4 nearest centroids with a *different* dominant
          parent (forced diversity: no newspaper echo chamber);
      (c) category co-occurrence: pairs sharing >= 2 member categories.
    Output: ``out/candidate_pairs.json`` with the stratum tag per pair.

Stage 11 — v3.1 order-balanced single-judge protocol (2026-10-04,
    supersedes the v2 scoring described below). The v2 run let presentation
    order decide the direction: with orders AB/BA/AB and "theme A ... theme
    B" relation definitions, 56 of 57 gated decisions (and all 23 loaded
    edges) pointed from the first-listed theme, and agreement = majority/3
    could only be 2/3 or 1 above the gate. Now: neutral prompt wording
    (unlabeled theme blocks, relations defined as source -> target, listing
    order declared arbitrary); ONE judge model per run (a ``--judge-models``
    list only adds stand-ins when that judge fails);
    6 decision samples per pair, 3 per order; a direction passes only when
    it is the strict majority within EACH order (agreement in steps of
    1/6). Pairs are judged individually but several per call (triage 20,
    decision 8; orders mixed within a call, batches reshuffled per sample,
    a pair never twice in one call). No cross-model vote, no triage audit;
    Stage 11b is retired (its single AB-order re-ask is exactly the evidence
    this protocol rejects). Calls go to NVIDIA's free models on all keys
    (``nim:`` lanes, least usage then least busy). Per-sample verdicts are
    persisted in ``judges/<tag>/arbitration_raw.json`` for order-effect
    audits.

Stage 11c — two-judge consensus (v3.2, 2026-10-04)
    Every judge in ``CONSENSUS_JUDGES`` (Nemotron-3-super-120B, Muse-Glimmer-
    30B) runs Stage 11 on its own. A link is kept only when each judge's run
    gates the pair (agreement >= 0.60, order-robust) in the SAME direction;
    its scores are pooled over all 12 samples (agreement in steps of 1/12),
    the relation is the majority type among the agreeing samples (an even
    split goes to the less committal type). Pairs gated in opposite
    directions or by one judge only are recorded for audit.
    Output: ``out/arbitration_raw.json`` (input of Stages 11b-14).

Stage 11 / 11c — v3.3 gate and judges (2026-10-09, supersedes the v3.1
    gate and the v3.2 judge pair)
    A judge gates a pair when its majority direction is asserted by at least
    ``AGREEMENT_GATE`` = 0.55 of its 6 samples (in practice >= 4 of 6) and by
    strictly more samples than the reverse direction. There is NO
    presentation-order rule any more: the score is decided by the judges'
    samples alone (sampling stays order-balanced, 3 AB + 3 BA, and
    ``order_robust`` is still recorded for audit). Judges come from
    ``JUDGE_SLOTS``: FAU/NHR ``gpt-oss-120b`` and NVIDIA ``muse-glimmer-30b``;
    when Muse-Glimmer cannot be used, the healthy NIM stand-in with the best
    measured throughput replaces it (``select_judge``; a complete checkpoint
    is reused without calls). The choice is recorded in
    ``judges/selection.json`` and Stage 11c intersects those judges.

Stage 11 (v2) — evidence-grounded bidirectional self-consistent arbitration
    Two-pass cascade (2026-08-28 amendment):
      Pass 1 triage (s=1, light prompt, recall-biased) screens out pairs that
      CLEARLY have no relation; Pass 2 decision (s=3, full evidence + few-shot
      rubric, alternated A/B order) runs only on triage positives. Scoring:
      ``agreement_score = assert_rate x direction_stability`` gates at 0.60;
      shortlisted edges get one cross-model confirmation from ``gptoss``
      (different model family; kept only on link-presence AND direction
      agreement). An optional triage audit re-runs Pass 2 on N randomly chosen
      triage-dropped pairs to bound the false-drop rate.
    Long-run safety: triage verdicts / decision samples / cross-model verdicts
    are checkpointed to ``out/.arbitration_ckpt.json`` every 25 completions so
    a restarted run resumes instead of re-spending calls (Stage 11 must finish
    within 4 hours).
    Output: ``out/arbitration_raw.json`` (full audit trail).

Stage 11b — direction-dispute re-arbitration (Phase A, 2026-08-30)
    Inspection of the Stage 11 run found that 10 of the 16 cross-model drops
    were not existence disagreements: gptoss asserted the same link in the
    OPPOSITE direction. A link both models believe in is recoverable evidence,
    so the flips whose gptoss direction also passes the strict Stage 12
    temporal check are re-arbitrated: ONE ``deepseekv4`` call per pair (the
    primary model that owns relation types per spec; NOT gptoss, which was the
    confirming model in the original run). The pair is recovered iff the
    re-call asserts a non-NONE relation in the gptoss direction; flips that are
    temporally dead in the gptoss direction too are logged with ZERO LLM spend
    (the strict veto stays authoritative — user decision 2026-08-30). Result
    flags ``arbitration = "direction-dispute-rearbitrated"``; the Stage 4
    ``edge_strength`` tier forces all recovered edges to ``weak`` (single
    sample; the direction was genuinely disputed).
    Output: ``out/rearbitration.json`` (merged into Stage 12 downstream;
    ``arbitration_raw.json`` is never mutated — per-stage provenance).

Stage 14 — DAG enforcement + edge-strength tiers
    Greedy cycle removal (``reaches()`` DFS), edges processed in descending
    ``agreement_score`` order (never by the uncalibrated verbalized
    confidence).
    Edges carry a tiered ``edge_strength`` derived only from already-persisted
    mechanical signals (agreement / direction stability / Granger
    corroboration / sample count) — tier labels instead of a composite float
    (user decision 2026-08-30): ``strong`` (unanimous s>=3, or Granger
    corroborated), ``standard`` (direction-stable s>=3 without dispute flag),
    ``weak`` (everything else — single-sample recovered edges, unstable
    directions).
    Output: ``out/causal_edges.json`` (v2).

Inputs:  ``out/meta_theme_nodes.json``, ``cache/description_v2``,
          ``out/candidate_pairs.json``, ``out/judges/<tag>/arbitration_raw.json``,
          ``out/arbitration_raw.json``,
          ``out/granger_report.json`` (Stage 13)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import random
import time
from collections import Counter
from datetime import datetime, timezone

import numpy as np

from .common import (
    apply_whitening,
    configure_llm_pool,
    index_by_point_id,
    llm_api,
    llm_pool,
    exp_router,
    fau_router,
    load_cache,
    nim_router,
    read_json,
    route_chat,
    structured_response_base,
    write_json,
)

logger = logging.getLogger("causal_edges")


def _configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    # The §9 pool issues hundreds of HTTP calls; keep transport logs quiet.
    for noisy in ("httpx", "httpx2", "httpcore", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

# --- Stage 10 parameters ---------------------------------------------------- #
WITHIN_PARENT_K = 4
CROSS_DOMAIN_K = 4
SHARED_CATEGORIES_MIN = 2
GLOBAL_PAIR_CAP = 400

# --- Stage 11 parameters ---------------------------------------------------- #
# v3.1 (2026-10-04): order-balanced, single-judge, batched protocol. The v2
# run (3 samples, orders AB/BA/AB) let presentation order decide direction:
# 56/57 gated decisions pointed from the first-shown theme, and the score
# (= majority/3) could only be 2/3 or 1 above the gate. Now: ONE judge model
# per run (stand-ins only when it is unavailable), 6 samples per
# pair with 3 per presentation order, a direction counts only when it is the
# majority in EACH order; several pairs are judged individually per call;
# no cross-model vote, no triage audit; NVIDIA free models on all keys.
N_SAMPLES = 6
TRIAGE_TEMPERATURE = 0.1
DECISION_TEMPERATURE = 0.4
# v3.3 (2026-10-09): 0.55 and no presentation-order rule — with 6 samples
# per judge a direction needs >= 4 asserting samples (pooled over two
# judges: >= 8/12). The v3.1 order rule (>= 2 of 3 per order) alone forced
# >= 4/6, so a lower threshold without dropping it changed nothing.
AGREEMENT_GATE = 0.55
TRIAGE_BATCH_SIZE = 20            # pairs per triage call
DECISION_BATCH_SIZE = 8           # pairs per decision call
BATCH_ROUNDS = 3                  # re-batch pairs a reply missed, then give up
CHECKPOINT_EVERY = 25
CHECKPOINT_NAME = ".arbitration_v31_ckpt.json"
RELATION_TYPES = {"CAUSES", "ENABLES", "PRECONDITION_OF", "INFLUENCES"}
PIPELINE_VERSION = "3.3"
PROTOCOL = "order_balanced_single_judge_batched"
# 2026-10-04 batched pilot (12 pairs x 6 samples): Nemotron-3-super 72/72
# valid replies in 97 s, first-listed share 56 %, the most order-balanced
# supports; Muse-Glimmer-30B 72/72 in 245 s; GLM-5.3-flash on NIM exceeded
# 26 min for 12 calls (too slow).
# v3.2 (2026-10-04): each judge runs the full Stage-11 protocol on its own
# (one model per run — a --judge-models list only adds stand-ins for THAT
# run); Stage 11c keeps a link only when EVERY judge gates it in the same
# direction.
# v3.3 (2026-10-09, user decision): the consensus judges are FAU/NHR
# gpt-oss-120b and NVIDIA Muse-Glimmer-30B (Nemotron leaves the consensus).
# One slot per judge; the slot's first model is the judge, the later ones
# are stand-ins chosen by measured health and throughput only when it cannot
# be used (select_judge). Stand-ins: free NVIDIA chat models under ~300B
# from the live /v1/models list — no GLM (too slow), no gpt-oss-20b (same
# family as the other judge).
JUDGE_SLOTS: tuple[tuple[str, ...], ...] = (
    ("fau:gpt-oss-120b",),
    ("nim:meta/muse-glimmer-30b",
     "nim:deepseek-ai/deepseek-v4.1-flash",
     "nim:nvidia/nemotron-3.5-lightning-30b-a3b",
     "nim:nvidia/nemotron-3-super-120b-a12b",
     "nim:mistralai/mistral-large-2-instruct"),
)
CONSENSUS_JUDGES = tuple(slot[0] for slot in JUDGE_SLOTS)
JUDGE_MAX_PROBE_S = float(os.getenv("JUDGE_MAX_PROBE_S", "150"))
JUDGE_PROBE_PAIRS = DECISION_BATCH_SIZE   # one representative decision batch
JUDGE_SELECTION = "selection.json"        # under out/judges/
CONSENSUS_PROTOCOL = "two_judge_consensus"
JUDGES_DIR = "judges"
# Relation tie-break when the pooled samples split evenly: the least
# committal claim wins (INFLUENCES < ENABLES < PRECONDITION_OF < CAUSES).
_RELATION_COMMITMENT = ("INFLUENCES", "ENABLES", "PRECONDITION_OF", "CAUSES")

# --- Stage 11b parameters (direction-dispute re-arbitration, 2026-08-30) ----- #
REARBITRATION_CKPT_NAME = ".rearbitration_ckpt.json"
REARBITRATION_TEMPERATURE = 0.1
REARBITRATION_FLAG = "direction-dispute-rearbitrated"

# --- Stage 14 parameters (edge-strength tiers, 2026-08-30) ------------------ #
# Tier labels derived only from already-persisted mechanical signals; the
# verbalized `confidence` stays analysis-only (uncalibrated per §2.3).
EDGE_TIERS = ("strong", "standard", "weak")

# Balanced presentation order: half of the samples show each theme first.
_SAMPLE_ORDERS = ("AB", "BA")
_ORDERS = ("AB", "BA")

# Morphological variants the models occasionally emit instead of the schema's
# canonical relation names.
_REL_NORMALIZE = {
    "CAUSE": "CAUSES", "CAUSED": "CAUSES", "CAUSING": "CAUSES",
    "CAUSAL": "CAUSES", "CAUSALITY": "CAUSES",
    "ENABLE": "ENABLES", "ENABLED": "ENABLES", "ENABLING": "ENABLES",
    "PRECONDITION": "PRECONDITION_OF", "PRECONDITIONS": "PRECONDITION_OF",
    "INFLUENCE": "INFLUENCES", "INFLUENCED": "INFLUENCES",
    "INFLUENCING": "INFLUENCES",
}


def _normalize_relation(rel: str) -> str:
    rel = (rel or "").strip().upper()
    return _REL_NORMALIZE.get(rel, rel)


# --------------------------------------------------------------------------- #
# Structured response models
# --------------------------------------------------------------------------- #
def _batch_triage_model():
    Base = structured_response_base()

    class PairScreen(Base):
        pair: str            # the batch label, e.g. "P3"
        plausible: bool
        reason: str

    class BatchScreen(Base):
        verdicts: list[PairScreen]

    return BatchScreen


def _batch_decision_model():
    Base = structured_response_base()

    class PairJudgment(Base):
        pair: str            # the batch label, e.g. "P3"
        source: str          # concept_id of the cause/enabler ("" for NONE)
        target: str          # concept_id of the effect ("" for NONE)
        relation: str        # CAUSES|ENABLES|PRECONDITION_OF|INFLUENCES|NONE
        confidence: float
        rationale: str

    class BatchJudgments(Base):
        judgments: list[PairJudgment]

    return BatchJudgments


def _causal_edge_model():
    Base = structured_response_base()

    class CausalEdge(Base):
        source: str          # concept_id of the cause/enabler
        target: str          # concept_id of the effect
        relation: str        # CAUSES|ENABLES|PRECONDITION_OF|INFLUENCES|NONE
        confidence: float
        rationale: str

    return CausalEdge


# --------------------------------------------------------------------------- #
# Prompts
# --------------------------------------------------------------------------- #
_TRIAGE_SYSTEM = (
    "You are a historian of ideas screening candidate pairs for a CAUSAL "
    "knowledge graph over themes of a historical German corpus (16th to early "
    "20th century). Decide whether the two themes could plausibly stand in ANY "
    "concrete causal, enabling, precondition, or influence relation in EITHER "
    "direction. Be RECALL-biased: answer plausible=false ONLY when the pair "
    "CLEARLY has no such relation in either direction (entirely unrelated "
    "domains, or near-identical paraphrases of one and the same theme). When "
    "in doubt, answer plausible=true."
)

_DECISION_SYSTEM = (
    "You are a historian of ideas building a CAUSAL knowledge graph over "
    "themes of a historical German corpus (16th to early 20th century). Given "
    "two themes with member evidence, decide whether a concrete causal or "
    "influential relationship exists between them, and if so its DIRECTION.\n"
    "The two themes are listed in an ARBITRARY order: being listed first or "
    "second says nothing about which one is the cause. Either theme may be "
    "the source.\n"
    "Allowed relations (choose exactly one, or NONE):\n"
    "- CAUSES: the source theme historically brings about / produces the "
    "target theme.\n"
    "- ENABLES: the source theme makes the target theme possible "
    "(infrastructure, capability, institution).\n"
    "- PRECONDITION_OF: the source theme must hold before the target theme "
    "can emerge.\n"
    "- INFLUENCES: the source theme shapes the target theme without strict "
    "causation.\n"
    "- NONE: mere similarity, co-occurrence, is-a/part-of, or no defensible "
    "link.\n"
    "Rules:\n"
    "- Ground the decision in the member evidence (titles, passages), not "
    "just the labels.\n"
    "- Never assert an edge between near-identical or paraphrastic themes "
    "(that is NONE).\n"
    "- Direction must follow historical plausibility (cause/enabler -> "
    "effect/enabled).\n"
    "- Set 'source' to the concept_id acting as cause/influence and 'target' "
    "to the affected concept_id.\n"
    "- confidence in [0,1]; rationale = one sentence grounded in the evidence."
)

# Few-shot rubric: one exemplar per relation type + one NONE exemplar
# (counters a collapse of the answers onto one or two relation types).
_RUBRIC = """
Output format exemplars (one per relation type):
{"source": "press-censorship-debates", "target": "revolutionary-periodical-reporting", "relation": "CAUSES", "confidence": 0.8, "rationale": "Censorship pressure provoked and shaped the surge of revolutionary reporting in 1848/49."}
{"source": "printing-technology-advances", "target": "mass-newspaper-circulation", "relation": "ENABLES", "confidence": 0.75, "rationale": "Faster presses and cheaper paper made high-circulation daily papers technically and economically possible."}
{"source": "compulsory-schooling-reforms", "target": "popular-educational-periodicals", "relation": "PRECONDITION_OF", "confidence": 0.7, "rationale": "Universal literacy created by schooling reforms had to exist before a mass market for educational periodicals could emerge."}
{"source": "classical-economic-theory", "target": "social-question-debates", "relation": "INFLUENCES", "confidence": 0.65, "rationale": "Liberal economic ideas framed how poverty and labor conditions were debated, without strictly causing them."}
{"source": "botanical-illustration", "target": "parliamentary-proceedings", "relation": "NONE", "confidence": 0.9, "rationale": "Topically unrelated; any co-occurrence is corpus accident, not a historical link."}
""".strip()


def _theme_block(node: dict, full: bool) -> str:
    kps = ", ".join(node.get("top_keyphrases", [])[:5])
    lines = [
        f"  concept_id: {node['concept_id']}",
        f"  concept: {node['concept']}",
        f"  Konzept (DE): {node.get('concept_de') or 'n/a'}",
        f"  definition: {node['definition']}",
        f"  keyphrases: {kps}",
    ]
    if full:
        titles = [t for t in node.get("representative_titles", [])[:3] if t]
        snippets = [s for s in node.get("representative_snippets", [])[:3] if s]
        if titles:
            lines.append("  representative member titles:")
            lines.extend(f"    - {t}" for t in titles)
        if snippets:
            lines.append("  representative member passages:")
            lines.extend(f"    - {s[:300]}" for s in snippets)
    return "\n".join(lines)


def _decision_user(a: dict, b: dict, order: str) -> str:
    """Neutral presentation: unlabeled theme blocks (no "A"/"B" that the
    relation definitions could bind to); ``order`` only decides which one is
    printed first."""
    first, second = (a, b) if order == "AB" else (b, a)
    return (
        f"Theme:\n{_theme_block(first, full=True)}\n\n"
        f"Theme:\n{_theme_block(second, full=True)}\n\n"
        f"{_RUBRIC}\n\n"
        "Decide the relation (or NONE) and its direction for this pair "
        "(the listing order is arbitrary)."
    )


_BATCH_RULES = (
    "\nYou receive SEVERAL independent pairs, labeled P1, P2, ... Judge EACH "
    "pair on its own evidence only, independently of the other pairs in this "
    "message, and return exactly one entry per pair label."
)
_BATCH_RULES_DECISION = _BATCH_RULES + (
    " For source and target use only that pair's own two concept_ids."
)


def _triage_batch_user(items: list[tuple[str, dict, dict]]) -> str:
    blocks = [
        f"Pair {label}:\nTheme:\n{_theme_block(a, full=False)}\n"
        f"Theme:\n{_theme_block(b, full=False)}"
        for label, a, b in items
    ]
    return ("\n\n".join(blocks) + "\n\nScreen EACH pair: could ANY causal/"
            "enabling/precondition/influence relation hold in either direction?")


def _decision_batch_user(items: list[tuple[str, dict, dict, str]]) -> str:
    """Neutral presentation per pair (unlabeled theme blocks; ``order`` only
    decides which theme is printed first); the rubric once at the end."""
    blocks = []
    for label, a, b, order in items:
        first, second = (a, b) if order == "AB" else (b, a)
        blocks.append(
            f"Pair {label}:\nTheme:\n{_theme_block(first, full=True)}\n\n"
            f"Theme:\n{_theme_block(second, full=True)}"
        )
    return (
        "\n\n---\n\n".join(blocks) + f"\n\n{_RUBRIC}\n\n"
        "For EACH pair label, decide the relation (or NONE, with empty "
        "source and target) and its direction. Within every pair the listing "
        "order is arbitrary."
    )


# --------------------------------------------------------------------------- #
# Node + centroid loading (whitened space, §13.5.1)
# --------------------------------------------------------------------------- #
def _norm(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def _load_nodes() -> tuple[list[dict], np.ndarray]:
    """Nodes from Stage 9 + recomputed whitened centroids (merged clusters get
    fresh centroids from their member vectors, identical to Stage 8 method)."""
    nodes = read_json("meta_theme_nodes.json")["nodes"]
    cache = load_cache("description_v2")
    p2i = index_by_point_id(cache)
    W = apply_whitening(cache.emb)
    cents = []
    for n in nodes:
        idx = [p2i[p] for p in n["member_point_ids"] if p in p2i]
        cents.append(_norm(W[idx].mean(axis=0)) if idx else np.zeros(W.shape[1], np.float32))
    return nodes, np.array(cents, dtype=np.float32)


def _dominant_parent(node: dict) -> str:
    parents = node.get("source_parents") or []
    return parents[0] if parents else ""


# --------------------------------------------------------------------------- #
# Stage 10 — stratified candidate generation
# --------------------------------------------------------------------------- #
def run_candidates() -> dict:
    _configure_logging()
    nodes, cents = _load_nodes()
    n = len(nodes)
    sims = cents @ cents.T
    np.fill_diagonal(sims, -1.0)
    dom_parent = [_dominant_parent(nd) for nd in nodes]
    cat_sets = [set(nd.get("source_categories", [])) for nd in nodes]

    pairs: dict[tuple[int, int], dict] = {}

    def add(i: int, j: int, stratum: str) -> None:
        a, b = sorted((i, j))
        rec = pairs.setdefault((a, b), {"strata": set(), "cosine": float(sims[a, b])})
        rec["strata"].add(stratum)

    # (a) within-parent + (b) cross-domain, per node
    for i in range(n):
        order = np.argsort(-sims[i])
        taken_a = taken_b = 0
        for j in (int(x) for x in order):
            if sims[i, j] <= 0.0 and taken_a + taken_b >= WITHIN_PARENT_K + CROSS_DOMAIN_K:
                break
            if dom_parent[j] == dom_parent[i] and taken_a < WITHIN_PARENT_K:
                add(i, j, "within_parent")
                taken_a += 1
            elif dom_parent[j] != dom_parent[i] and taken_b < CROSS_DOMAIN_K:
                add(i, j, "cross_domain")
                taken_b += 1
            if taken_a >= WITHIN_PARENT_K and taken_b >= CROSS_DOMAIN_K:
                break

    # (c) category co-occurrence (>= 2 shared member categories)
    for i in range(n):
        for j in range(i + 1, n):
            shared = len(cat_sets[i] & cat_sets[j])
            if shared >= SHARED_CATEGORIES_MIN:
                add(i, j, "category_cooccurrence")

    for rec in pairs.values():
        rec["shared_categories"] = 0  # filled below after indexing

    # shared-category counts for all kept pairs
    for (i, j), rec in pairs.items():
        rec["shared_categories"] = len(cat_sets[i] & cat_sets[j])

    # Global cap: keep all (a)/(b) pairs; fill remaining budget with (c) pairs
    # ordered by shared categories desc, then cosine desc (deterministic).
    ab = [(k, r) for k, r in pairs.items() if r["strata"] != {"category_cooccurrence"}]
    c_only = [(k, r) for k, r in pairs.items() if r["strata"] == {"category_cooccurrence"}]
    c_only.sort(key=lambda kr: (-kr[1]["shared_categories"], -kr[1]["cosine"], kr[0]))
    if len(ab) > GLOBAL_PAIR_CAP:
        ab.sort(key=lambda kr: (-kr[1]["cosine"], kr[0]))
        ab = ab[:GLOBAL_PAIR_CAP]
        c_only = []
    else:
        c_only = c_only[: GLOBAL_PAIR_CAP - len(ab)]
    kept = sorted(ab + c_only, key=lambda kr: kr[0])

    out_pairs = []
    for (i, j), rec in kept:
        a_cid, b_cid = nodes[i]["cluster_id"], nodes[j]["cluster_id"]
        lo, hi = sorted((a_cid, b_cid))
        out_pairs.append({
            "pair_id": f"{lo}x{hi}",
            "a": a_cid,
            "b": b_cid,
            "concept_a": nodes[i]["concept_id"],
            "concept_b": nodes[j]["concept_id"],
            "strata": sorted(rec["strata"]),
            "cosine": round(rec["cosine"], 4),
            "shared_categories": rec["shared_categories"],
        })

    strata_counts = Counter(s for _, r in kept for s in r["strata"])
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "pipeline_version": PIPELINE_VERSION,
        "params": {
            "within_parent_k": WITHIN_PARENT_K,
            "cross_domain_k": CROSS_DOMAIN_K,
            "shared_categories_min": SHARED_CATEGORIES_MIN,
            "global_cap": GLOBAL_PAIR_CAP,
        },
        "n_nodes": n,
        "n_pairs": len(out_pairs),
        "strata_counts": dict(strata_counts),
        "pairs": out_pairs,
    }
    path = write_json("candidate_pairs.json", payload)
    logger.info("Wrote %s (%d pairs over %d nodes; strata %s)",
                path, len(out_pairs), n, dict(strata_counts))
    return payload


# --------------------------------------------------------------------------- #
# Stage 11 — checkpointing
# --------------------------------------------------------------------------- #
def _ckpt_path(name: str = CHECKPOINT_NAME):
    from .common import OUT_DIR

    return OUT_DIR / name


def judge_tag(model: str) -> str:
    """Short per-judge name: ``nim:meta/muse-glimmer-30b`` -> ``muse-glimmer-30b``."""
    return model.split(":", 1)[-1].rsplit("/", 1)[-1]


def judge_artifact(tag: str) -> str:
    """Per-judge Stage 11 output, relative to ``out/``."""
    return f"{JUDGES_DIR}/{tag}/arbitration_raw.json"


def judge_ckpt_name(tag: str) -> str:
    return f".arbitration_v31_{tag}_ckpt.json"


def _load_checkpoint(fresher_than: float, name: str = CHECKPOINT_NAME) -> dict:
    """Load a checkpoint that is newer than the candidate-pair artifact (a
    stale checkpoint refers to different pairs and must be discarded)."""
    p = _ckpt_path(name)
    if not p.exists():
        return {}
    try:
        if p.stat().st_mtime < fresher_than:
            logger.info("checkpoint older than candidate_pairs.json — discarded")
            return {}
        ckpt = json.loads(p.read_text(encoding="utf-8"))
        logger.info("resumed from checkpoint: %d triage, %d decision, %d crossmodel",
                    len(ckpt.get("triage", {})), len(ckpt.get("decisions", {})),
                    len(ckpt.get("crossmodel", {})))
        return ckpt
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("checkpoint unreadable (%s) — starting fresh", exc)
        return {}


class _Checkpointer:
    """Atomic periodic persistence of the arbitration state.

    Every task records its result here the moment it completes (not at pass
    boundaries), so a crash or restart never loses more than ``CHECKPOINT_EVERY``
    completed calls — the Stage 11 budget safeguard.
    """

    def __init__(self, name: str = CHECKPOINT_NAME):
        self._lock = __import__("threading").Lock()
        self._name = name
        self.state = {"triage": {}, "decisions": {}, "crossmodel": {}}
        self._dirty = 0

    def load(self, ckpt: dict) -> None:
        self.state = {
            "triage": dict(ckpt.get("triage", {})),
            "decisions": dict(ckpt.get("decisions", {})),
            "crossmodel": dict(ckpt.get("crossmodel", {})),
        }

    def record(self, section: str, key: str, value: dict) -> None:
        with self._lock:
            self.state[section][key] = value
            self._dirty += 1
            if self._dirty >= CHECKPOINT_EVERY:
                self._dirty = 0
                self._flush_locked()

    def record_sample(self, key: str, si: int, sample: dict) -> None:
        """Assemble one decision sample into the per-pair sample list."""
        with self._lock:
            entry = self.state["decisions"].setdefault(
                key, {"samples": [None] * N_SAMPLES})
            samples = entry["samples"]
            while len(samples) <= si:
                samples.append(None)
            samples[si] = sample
            self._dirty += 1
            if self._dirty >= CHECKPOINT_EVERY:
                self._dirty = 0
                self._flush_locked()

    def _flush_locked(self) -> None:
        p = _ckpt_path(self._name)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, ensure_ascii=False), encoding="utf-8")
        tmp.replace(p)

    def flush(self) -> None:
        with self._lock:
            self._flush_locked()


# --------------------------------------------------------------------------- #
# Stage 11 — tasks
# --------------------------------------------------------------------------- #
def _decision_task(pool, model: str, a: dict, b: dict, order: str,
                   temperature: float = DECISION_TEMPERATURE) -> dict:
    CausalEdge = _causal_edge_model()
    call = pool.llm_call(model=model, system_prompt=_DECISION_SYSTEM,
                         user_prompt=_decision_user(a, b, order),
                         temperature=temperature,
                         response_model=CausalEdge)
    if not call.ok:
        return {"order": order, "ok": False, "error": call.error}
    v = call.value
    return {
        "order": order, "ok": True, "error": None,
        "source": (v.source or "").strip(),
        "target": (v.target or "").strip(),
        "relation": (v.relation or "").strip().upper(),
        "confidence": float(v.confidence),
        "rationale": (v.rationale or "").strip(),
    }


def _order_for(pid: str, si: int) -> str:
    """Balanced and mixed: each pair gets 3 AB + 3 BA samples, and within one
    sample round half the pairs are shown each way (stable per pair id)."""
    parity = int(hashlib.md5(pid.encode()).hexdigest(), 16) % 2
    return _ORDERS[(si + parity) % 2]


def _call_judge(pool, judge_models, system: str, user: str,
                temperature: float, schema):
    """The first available judge answers; the next model only on failure."""
    errors = []
    for model in judge_models:
        call = pool.llm_call(model=model, system_prompt=system,
                             user_prompt=user, temperature=temperature,
                             response_model=schema)
        if call.ok:
            return model, call.value, errors
        errors.append(f"{model}: {call.error}")
        logger.warning("judge %s failed (%s) — next model", model,
                       call.error[:120])
    return None, None, errors


def _run_triage_batches(pool, judge_models, pairs: list[dict], nodes: dict,
                        ckptr: "_Checkpointer") -> None:
    """Pass 1 in batches of TRIAGE_BATCH_SIZE pairs per call. Pairs a reply
    missed are re-batched (BATCH_ROUNDS); never-judged pairs stay plausible
    (recall-biased, as before)."""
    triage = ckptr.state["triage"]
    for rnd in range(BATCH_ROUNDS):
        todo = [p for p in pairs if p["pair_id"] not in triage]
        if not todo:
            break
        random.Random(100 + rnd).shuffle(todo)
        batches = [todo[i:i + TRIAGE_BATCH_SIZE]
                   for i in range(0, len(todo), TRIAGE_BATCH_SIZE)]
        pool.check_budget(len(batches))

        def run_batch(batch: list[dict]) -> None:
            labels = {f"P{i}": p for i, p in enumerate(batch, 1)}
            model, value, _ = _call_judge(
                pool, judge_models, _TRIAGE_SYSTEM + _BATCH_RULES,
                _triage_batch_user([(lab, nodes[p["a"]], nodes[p["b"]])
                                    for lab, p in labels.items()]),
                TRIAGE_TEMPERATURE, _batch_triage_model())
            if value is None:
                return
            for v in value.verdicts:
                p = labels.pop((v.pair or "").strip(), None)
                if p is not None:
                    ckptr.record("triage", p["pair_id"], {
                        "plausible": bool(v.plausible),
                        "reason": (v.reason or "").strip(),
                        "error": None, "model": model})

        pool.run_tasks([(lambda b=b: run_batch(b)) for b in batches],
                       desc=f"triage round {rnd + 1}")
        ckptr.flush()
    for p in pairs:
        if p["pair_id"] not in triage:
            ckptr.record("triage", p["pair_id"], {
                "plausible": True, "reason": "", "model": None,
                "error": f"no verdict after {BATCH_ROUNDS} rounds"})
    ckptr.flush()


def _has_sample(ckptr: "_Checkpointer", pid: str, si: int) -> bool:
    smp = ckptr.state["decisions"].get(pid, {}).get("samples", [])
    return si < len(smp) and smp[si] is not None


def _decision_batch(pool, judge_models, batch: list[tuple[str, int]],
                    by_id: dict, nodes: dict, ckptr: "_Checkpointer") -> None:
    """One call judging several pairs individually; each judgment becomes
    one sample of its pair. A judgment naming concept_ids outside its own
    pair is discarded (the pair is re-batched next round)."""
    labels, items = {}, []
    for i, (pid, si) in enumerate(batch, 1):
        p, order = by_id[pid], _order_for(pid, si)
        labels[f"P{i}"] = (pid, si, order, p)
        items.append((f"P{i}", nodes[p["a"]], nodes[p["b"]], order))
    model, value, _ = _call_judge(
        pool, judge_models, _DECISION_SYSTEM + _BATCH_RULES_DECISION,
        _decision_batch_user(items), DECISION_TEMPERATURE,
        _batch_decision_model())
    if value is None:
        return
    for j in value.judgments:
        hit = labels.pop((j.pair or "").strip(), None)
        if hit is None:
            continue
        pid, si, order, p = hit
        rel = (j.relation or "").strip().upper()
        src, tgt = (j.source or "").strip(), (j.target or "").strip()
        if (_normalize_relation(rel) in RELATION_TYPES
                and {src, tgt} != {p["concept_a"], p["concept_b"]}):
            continue
        ckptr.record_sample(pid, si, {
            "order": order, "ok": True, "error": None, "model": model,
            "source": src, "target": tgt, "relation": rel,
            "confidence": float(j.confidence),
            "rationale": (j.rationale or "").strip(),
        })


def _run_decision_batches(pool, judge_models, pids: list[str], by_id: dict,
                          nodes: dict, ckptr: "_Checkpointer") -> None:
    """Pass 2: N_SAMPLES samples per pair in batches of DECISION_BATCH_SIZE.
    A batch holds one sample round, so a pair never appears twice in one
    call; the batch makeup is reshuffled for every round. Samples still
    missing after BATCH_ROUNDS count as failed (non-asserting)."""
    for rnd in range(BATCH_ROUNDS):
        batches = []
        for si in range(N_SAMPLES):
            todo = [pid for pid in pids if not _has_sample(ckptr, pid, si)]
            random.Random(1000 * (rnd + 1) + si).shuffle(todo)
            batches += [[(pid, si) for pid in todo[i:i + DECISION_BATCH_SIZE]]
                        for i in range(0, len(todo), DECISION_BATCH_SIZE)]
        if not batches:
            break
        pool.check_budget(len(batches))
        pool.run_tasks(
            [(lambda b=b: _decision_batch(pool, judge_models, b, by_id, nodes,
                                          ckptr)) for b in batches],
            desc=f"decision round {rnd + 1}")
        ckptr.flush()
    for pid in pids:
        for si in range(N_SAMPLES):
            if not _has_sample(ckptr, pid, si):
                ckptr.record_sample(pid, si, {
                    "order": _order_for(pid, si), "ok": False, "model": None,
                    "error": f"no judgment after {BATCH_ROUNDS} rounds"})
    ckptr.flush()


def _asserting(samples: list[dict], valid_ids: set[str]) -> list[dict]:
    """Samples that assert a valid relation between two distinct known
    concepts (relation names normalized)."""
    out = []
    for s in samples:
        if not s.get("ok"):
            continue
        rel = _normalize_relation(s.get("relation", ""))
        if rel not in RELATION_TYPES:
            continue
        if s["source"] not in valid_ids or s["target"] not in valid_ids:
            continue
        if s["source"] == s["target"]:
            continue
        out.append({**s, "relation": rel})
    return out


def _majority_relation(asserting: list[dict]) -> str:
    """Most frequent relation type; an even split goes to the less
    committal type (sample order must not decide)."""
    counts = Counter(s["relation"] for s in asserting)
    top = max(counts.values())
    return next(r for r in _RELATION_COMMITMENT if counts.get(r) == top)


def _score_samples(samples: list[dict], valid_ids: set[str]) -> dict:
    """Agreement scoring over order-balanced samples.

    ``agreement_score`` = share of ALL samples asserting the majority
    direction (steps of 1/6 with 6 samples); ``reverse_count`` = samples
    asserting the opposite direction. ``order_robust`` (the direction is the
    strict majority within EACH presentation order) is recorded for audit
    only since v3.3 — it no longer gates. Failed samples count as
    non-asserting.
    """
    n_by_order = Counter(s.get("order") for s in samples)
    asserting = _asserting(samples, valid_ids)

    out = {
        "n_samples": len(samples),
        "n_failed_samples": sum(1 for s in samples if not s.get("ok")),
        "assert_rate": round(len(asserting) / max(len(samples), 1), 4),
        "direction_stability": 0.0,
        "agreement_score": 0.0,
        "support_by_order": {o: 0 for o in _ORDERS},
        "n_by_order": {o: n_by_order.get(o, 0) for o in _ORDERS},
        "order_robust": False,
        "majority_n": 0, "reverse_count": 0,
        "source": "", "target": "", "relation": "",
        "confidence": 0.0, "rationale": "",
    }
    if not asserting:
        return out

    dir_counts = Counter((s["source"], s["target"]) for s in asserting)
    # most votes; ties broken by the more order-balanced direction, then id
    def _balance(d):
        return min(sum(1 for s in asserting
                       if (s["source"], s["target"]) == d and s["order"] == o)
                   for o in _ORDERS)
    (maj_src, maj_tgt) = max(
        dir_counts, key=lambda d: (dir_counts[d], _balance(d), d))
    maj_n = dir_counts[(maj_src, maj_tgt)]
    majority = [s for s in asserting if (s["source"], s["target"]) == (maj_src, maj_tgt)]
    support = {o: sum(1 for s in majority if s["order"] == o) for o in _ORDERS}
    order_robust = all(
        n_by_order.get(o, 0) > 0 and 2 * support[o] > n_by_order[o]
        for o in _ORDERS
    )
    relation = _majority_relation(majority)
    rationale = next((s["rationale"] for s in majority
                      if s["relation"] == relation and s["rationale"]), "")

    out.update({
        "direction_stability": round(maj_n / len(asserting), 4),
        "agreement_score": round(maj_n / len(samples), 4),
        "support_by_order": support,
        "order_robust": order_robust,
        "majority_n": maj_n,
        "reverse_count": dir_counts.get((maj_tgt, maj_src), 0),
        "source": maj_src, "target": maj_tgt, "relation": relation,
        "confidence": round(sum(s["confidence"] for s in majority) / len(majority), 3),
        "rationale": rationale,
    })
    return out


def _sample_audit(samples: list[dict]) -> list[dict]:
    """Compact per-sample verdicts persisted for auditing order effects."""
    return [
        {k: s.get(k) for k in ("order", "ok", "model", "source", "target",
                               "relation")}
        for s in samples
    ]


def _gated(scored: dict) -> bool:
    """v3.3: the judge's samples alone decide — agreement >= gate and a real
    majority (strictly more samples than the reverse direction: a 3 : 3
    split names no direction, and no tie-break invents one)."""
    return (bool(scored["source"])
            and scored["agreement_score"] >= AGREEMENT_GATE
            and scored.get("majority_n", 0) > scored.get("reverse_count", 0))


# --------------------------------------------------------------------------- #
# Stage 11 — orchestration
# --------------------------------------------------------------------------- #
def run_arbitration(workers: int = 64,
                    judge_models: tuple[str, ...] = CONSENSUS_JUDGES[:1]) -> dict:
    """Stage 11 (v3.1 protocol) for ONE judge: batched triage +
    order-balanced decision.

    Pass 1 screens every candidate pair (TRIAGE_BATCH_SIZE pairs per call).
    Pass 2 collects N_SAMPLES judgments per plausible pair, 3 per
    presentation order, DECISION_BATCH_SIZE pairs per call. A pair becomes
    an edge when its majority direction reaches AGREEMENT_GATE with strictly
    more samples than the reverse (v3.3; no order rule). ``judge_models[0]``
    is the judge
    (later entries only stand in when it fails). Output and checkpoint are
    per judge (``out/judges/<tag>/``); Stage 11c combines the judges.
    """
    _configure_logging()
    t_start = time.time()
    configure_llm_pool(workers)
    judge_models = tuple(judge_models)
    tag = judge_tag(judge_models[0])

    cand = read_json("candidate_pairs.json")
    pairs = cand["pairs"]
    by_id = {p["pair_id"]: p for p in pairs}
    nodes = {n["cluster_id"]: n for n in read_json("meta_theme_nodes.json")["nodes"]}
    valid_ids = {n["concept_id"] for n in nodes.values()}   # slugs, not cluster ids
    pool = llm_pool()

    from .common import OUT_DIR
    ckpt = _load_checkpoint((OUT_DIR / "candidate_pairs.json").stat().st_mtime,
                            judge_ckpt_name(tag))
    ckptr = _Checkpointer(judge_ckpt_name(tag))
    ckptr.load(ckpt)

    # -- Pass 1: triage (batched, recall-biased) ----------------------------- #
    logger.info("Pass 1 triage: %d pairs (%d resumed), %d per call",
                len(pairs), len(ckptr.state["triage"]), TRIAGE_BATCH_SIZE)
    _run_triage_batches(pool, judge_models, pairs, nodes, ckptr)
    triage = ckptr.state["triage"]
    plausible_ids = [p["pair_id"] for p in pairs
                     if triage.get(p["pair_id"], {}).get("plausible", True)]
    dropped_ids = [p["pair_id"] for p in pairs if p["pair_id"] not in plausible_ids]
    logger.info("triage: %d plausible / %d dropped", len(plausible_ids), len(dropped_ids))

    # -- Pass 2: decision (6 samples, balanced orders, batched) -------------- #
    logger.info("Pass 2 decision: %d pairs x %d samples, %d pairs per call",
                len(plausible_ids), N_SAMPLES, DECISION_BATCH_SIZE)
    _run_decision_batches(pool, judge_models, plausible_ids, by_id, nodes, ckptr)

    # -- scoring -------------------------------------------------------------- #
    decisions: dict[str, dict] = {}
    for pid in plausible_ids:
        samples = [s for s in ckptr.state["decisions"].get(pid, {})
                   .get("samples", []) if s is not None]
        scored = _score_samples(samples, valid_ids)
        scored["gated"] = _gated(scored)
        scored["samples"] = _sample_audit(samples)
        decisions[pid] = scored
    shortlist = [pid for pid, d in decisions.items() if d["gated"]]
    logger.info("scoring: %d pairs pass the agreement gate (%.2f) with a "
                "majority direction (%d of them also order-robust — audit "
                "only)", len(shortlist), AGREEMENT_GATE,
                sum(1 for pid in shortlist if decisions[pid]["order_robust"]))

    edges = []
    for pid in shortlist:
        d, p = decisions[pid], by_id[pid]
        models = sorted({s["model"] for s in d["samples"] if s.get("model")})
        edges.append({
            "pair_id": pid,
            "source": d["source"],
            "target": d["target"],
            "relation": d["relation"],
            "agreement_score": d["agreement_score"],
            "direction_stability": d["direction_stability"],
            "n_samples": d["n_samples"],
            "support_ab": d["support_by_order"]["AB"],
            "support_ba": d["support_by_order"]["BA"],
            "confidence": d["confidence"],
            "rationale": d["rationale"],
            "asserted_by": ",".join(models),
            "confirmed_by": "",
            "strata": p["strata"],
            "cosine": p["cosine"],
        })

    used = Counter(s.get("model") for d in decisions.values()
                   for s in d["samples"])
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "pipeline_version": PIPELINE_VERSION,
        "params": {
            "protocol": PROTOCOL,
            "judge": tag,
            "judge_models": list(judge_models),
            "n_samples": N_SAMPLES,
            "triage_temperature": TRIAGE_TEMPERATURE,
            "decision_temperature": DECISION_TEMPERATURE,
            "agreement_gate": AGREEMENT_GATE,
            "sample_orders": "3 AB + 3 BA per pair, mixed within each call",
            "triage_batch_size": TRIAGE_BATCH_SIZE,
            "decision_batch_size": DECISION_BATCH_SIZE,
            "batch_rounds": BATCH_ROUNDS,
            "gate_rule": ("agreement >= gate AND strictly more samples for "
                          "the direction than for its reverse; no "
                          "presentation-order rule (order_robust recorded "
                          "for audit only)"),
            "cross_model_confirmation": False,
            "triage_audit": False,
        },
        "triage": {
            "n_pairs": len(pairs),
            "n_plausible": len(plausible_ids),
            "n_dropped": len(dropped_ids),
            "verdicts": triage,
        },
        "decisions": decisions,
        "shortlist": [
            {k: decisions[pid][k] for k in
             ("source", "target", "relation", "agreement_score",
              "direction_stability", "n_samples", "support_by_order",
              "order_robust", "reverse_count")}
            | {"pair_id": pid}
            for pid in shortlist
        ],
        "edges": edges,
        "llm": {
            "judge_models": list(judge_models),
            "samples_by_model": {str(k): v for k, v in used.items()},
            "workers": workers,
            "stats": pool.stats_snapshot(),
            "providers": {"nim": nim_router().stats(),
                          "exp": exp_router().stats(),
                          "fau": fau_router().stats()},
        },
        "wall_clock_seconds": round(time.time() - t_start, 1),
    }
    path = write_json(judge_artifact(tag), payload)
    ckptr.flush()
    logger.info("Wrote %s (%d edges from %d plausible pairs) in %.1fs",
                path, len(edges), len(plausible_ids), time.time() - t_start)
    return payload


# --------------------------------------------------------------------------- #
# Stage 11 — judge selection per slot (v3.3, 2026-10-09)
# --------------------------------------------------------------------------- #
def _selection_path():
    from .common import OUT_DIR

    return OUT_DIR / JUDGES_DIR / JUDGE_SELECTION


def _read_selection() -> dict:
    p = _selection_path()
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def consensus_judges() -> tuple[str, ...]:
    """The judge chosen for every slot (``judges/selection.json``); a slot
    without a recorded choice falls back to its first model."""
    chosen = {int(k): v["model"] for k, v in
              _read_selection().get("slots", {}).items()}
    return tuple(chosen.get(i, slot[0]) for i, slot in enumerate(JUDGE_SLOTS))


def _checkpoint_complete(model: str) -> bool:
    """True when the model's Stage-11 checkpoint already holds every triage
    verdict and N_SAMPLES samples for every plausible pair — re-running it
    then only re-scores (zero calls)."""
    from .common import OUT_DIR

    cand_mtime = (OUT_DIR / "candidate_pairs.json").stat().st_mtime
    ckpt = _load_checkpoint(cand_mtime, judge_ckpt_name(judge_tag(model)))
    triage, decisions = ckpt.get("triage", {}), ckpt.get("decisions", {})
    pairs = read_json("candidate_pairs.json")["pairs"]
    if not pairs or any(p["pair_id"] not in triage for p in pairs):
        return False
    for p in pairs:
        if not triage[p["pair_id"]].get("plausible", True):
            continue
        smp = decisions.get(p["pair_id"], {}).get("samples", [])
        if len(smp) < N_SAMPLES or any(x is None for x in smp[:N_SAMPLES]):
            return False
    return True


def _live_nim_models() -> set[str] | None:
    """Model ids NVIDIA currently serves (None when the list is
    unavailable — then no candidate is filtered out up front)."""
    try:
        from dotenv import load_dotenv
        import requests

        from .common import NIM_BASE_URL, REPO_ROOT

        load_dotenv(REPO_ROOT / ".env")
        r = requests.get(f"{NIM_BASE_URL}/models", timeout=60, headers={
            "Authorization": f"Bearer {os.environ['NVIDIA_API_KEY']}"})
        r.raise_for_status()
        return {m["id"] for m in r.json().get("data", [])}
    except Exception as exc:  # noqa: BLE001
        logger.warning("NIM model list unavailable (%s)", exc)
        return None


def _probe_judge(model: str, items: list[tuple[str, dict, dict, str]]) -> dict:
    """One representative decision batch (JUDGE_PROBE_PAIRS pairs) straight
    to the model's router: healthy = valid JSON judging every pair within
    JUDGE_MAX_PROBE_S; throughput = pairs per second."""
    t0 = time.time()
    try:
        value = route_chat(model, _DECISION_SYSTEM + _BATCH_RULES_DECISION,
                           _decision_batch_user(items), DECISION_TEMPERATURE,
                           _batch_decision_model(), timeout=JUDGE_MAX_PROBE_S)
        secs = time.time() - t0
        judged = {(j.pair or "").strip() for j in value.judgments}
        missing = sorted({lab for lab, *_ in items} - judged)
        healthy = not missing and secs <= JUDGE_MAX_PROBE_S
        return {"healthy": healthy, "seconds": round(secs, 1),
                "pairs_per_s": round(len(items) / max(secs, 1e-6), 4),
                "error": f"missing {missing}" if missing else None}
    except Exception as exc:  # noqa: BLE001 — any failure = unhealthy
        return {"healthy": False, "seconds": round(time.time() - t0, 1),
                "pairs_per_s": 0.0, "error": f"{type(exc).__name__}: {exc}"[:300]}


def select_judge(slot_index: int) -> str:
    """Choose the judge of one slot and record it in judges/selection.json.

    The slot's first model is used as-is when its checkpoint is complete
    (no calls). Otherwise every candidate NVIDIA still serves gets the same
    probe batch, in parallel: the first model is kept when healthy;
    otherwise the healthy stand-in with the best throughput is taken.
    """
    import concurrent.futures as cf

    slot = JUDGE_SLOTS[slot_index]
    first = slot[0]
    record = {"candidates": list(slot), "probes": {}}
    if _checkpoint_complete(first):
        record.update(model=first, reason="complete checkpoint reused "
                                          "(no calls)")
    else:
        live = (_live_nim_models()
                if any(m.startswith("nim:") for m in slot) else None)
        cands = [m for m in slot if live is None or not m.startswith("nim:")
                 or m.split(":", 1)[1] in live]
        record["not_served"] = [m for m in slot if m not in cands]
        pairs = sorted(read_json("candidate_pairs.json")["pairs"],
                       key=lambda p: p["pair_id"])
        nodes = {n["cluster_id"]: n
                 for n in read_json("meta_theme_nodes.json")["nodes"]}
        rng = random.Random(7)
        items = [(f"P{i}", nodes[p["a"]], nodes[p["b"]], _ORDERS[i % 2])
                 for i, p in enumerate(rng.sample(pairs, JUDGE_PROBE_PAIRS), 1)]
        with cf.ThreadPoolExecutor(max_workers=max(len(cands), 1)) as ex:
            futs = {m: ex.submit(_probe_judge, m, items) for m in cands}
            record["probes"] = {m: f.result() for m, f in futs.items()}
        for m, pr in record["probes"].items():
            logger.info("judge probe %s: healthy=%s %.1fs %.3f pairs/s %s",
                        m, pr["healthy"], pr["seconds"], pr["pairs_per_s"],
                        pr["error"] or "")
        healthy = [m for m in cands if record["probes"][m]["healthy"]]
        if first in healthy:
            record.update(model=first, reason="first model healthy")
        elif healthy:
            best = max(healthy, key=lambda m: record["probes"][m]["pairs_per_s"])
            record.update(model=best, reason=f"{first} unhealthy — stand-in "
                                             "with the best throughput")
        else:
            raise RuntimeError(f"no healthy judge for slot {slot_index}: "
                               f"{record['probes']}")
    record["tag"] = judge_tag(record["model"])
    record["selected_at"] = datetime.now(timezone.utc).isoformat(
        timespec="seconds")
    sel = _read_selection()
    sel.setdefault("slots", {})[str(slot_index)] = record
    sel["max_probe_seconds"] = JUDGE_MAX_PROBE_S
    path = _selection_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sel, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    logger.info("slot %d judge: %s (%s)", slot_index, record["model"],
                record["reason"])
    return record["model"]


# --------------------------------------------------------------------------- #
# Stage 11c — cross-judge consensus (v3.2, 2026-10-04)
# --------------------------------------------------------------------------- #
def _judge_final(edges: list[dict], nodes: dict) -> list[dict]:
    """Edges that survive the deterministic downstream checks: the Stage 12
    temporal veto and Stage 14 cycle removal (Stage 13 Granger only
    annotates, it never drops an edge)."""
    from .temporal_veto import temporal_check

    alive = [e for e in edges
             if temporal_check(nodes.get(e["source"], {}).get("year_min"),
                               nodes.get(e["target"], {}).get("year_min"))
             != "vetoed"]
    return _acyclic(alive)[0]


def _first_listed_share(run: dict, pairs: dict, valid_ids: set[str]) -> float:
    """Share of asserting samples whose cause is the theme shown first —
    0.5 means presentation order does not steer the direction."""
    first = total = 0
    for pid, d in run["decisions"].items():
        p = pairs[pid]
        for s in _asserting(d["samples"], valid_ids):
            shown_first = p["concept_a"] if s["order"] == "AB" else p["concept_b"]
            first += s["source"] == shown_first
            total += 1
    return round(first / total, 4) if total else 0.0


def _pooled_edge(pid: str, runs: dict[str, dict], pair: dict,
                 valid_ids: set[str]) -> dict:
    """One edge from the samples of all judges that agree on its direction.

    Scores are pooled over every judge's samples (12 with two judges):
    agreement = samples asserting the agreed direction / all samples, so the
    weight moves in steps of 1/12 from 8/12 (both judges at the 4/6 gate) to
    1. The relation is the majority type among the agreeing samples; an
    even split goes to the less committal type.
    """
    tags = list(runs)
    src = runs[tags[0]]["decisions"][pid]["source"]
    tgt = runs[tags[0]]["decisions"][pid]["target"]
    n = n_assert = 0
    hits_all: list[dict] = []
    per_judge: dict[str, dict] = {}
    models: list[str] = []
    for t in tags:
        d = runs[t]["decisions"][pid]
        ass = _asserting(d["samples"], valid_ids)
        hits = [s for s in ass if (s["source"], s["target"]) == (src, tgt)]
        n += len(d["samples"])
        n_assert += len(ass)
        hits_all += hits
        per_judge[t] = {
            # recomputed with the commitment tie-break (runs scored before
            # 2026-10-04 19:30 broke relation ties by sample order)
            "relation": _majority_relation(hits),
            "agreement_score": d["agreement_score"],
            "direction_stability": d["direction_stability"],
            "support_ab": d["support_by_order"]["AB"],
            "support_ba": d["support_by_order"]["BA"],
            "confidence": d["confidence"],
            "n_hits": len(hits),
            "rationale": d["rationale"],
        }
        models += [m for m in sorted({s.get("model") for s in hits
                                      if s.get("model")}) if m not in models]
    relation = _majority_relation(hits_all)
    rationale = next((per_judge[t]["rationale"] for t in tags
                      if per_judge[t]["relation"] == relation),
                     per_judge[tags[0]]["rationale"])
    judge_relations = [per_judge[t]["relation"] for t in tags]
    return {
        "pair_id": pid,
        "source": src,
        "target": tgt,
        "relation": relation,
        "agreement_score": round(len(hits_all) / n, 4),
        "direction_stability": round(len(hits_all) / n_assert, 4),
        "n_samples": n,
        "support_ab": sum(1 for s in hits_all if s["order"] == "AB"),
        "support_ba": sum(1 for s in hits_all if s["order"] == "BA"),
        "confidence": round(sum(per_judge[t]["confidence"] * per_judge[t]["n_hits"]
                                for t in tags) / len(hits_all), 3),
        "rationale": rationale,
        "asserted_by": ",".join(models),
        "confirmed_by": "",
        "judges": tags,
        "judge_agreements": [per_judge[t]["agreement_score"] for t in tags],
        "judge_relations": judge_relations,
        "relation_agreed": len(set(judge_relations)) == 1,
        "judge_detail": per_judge,
        "strata": pair["strata"],
        "cosine": pair["cosine"],
    }


def _judge_view(run: dict, pid: str) -> dict:
    """What a judge concluded about a pair it did NOT gate."""
    v = run["triage"]["verdicts"].get(pid, {})
    if not v.get("plausible", True):
        return {"outcome": "triaged_out", "reason": v.get("reason", "")}
    d = run["decisions"].get(pid)
    if d is None:
        return {"outcome": "no_decision"}
    return {"outcome": "below_gate" if not d["source"] or d["agreement_score"]
            < AGREEMENT_GATE else "no_majority",
            "source": d["source"], "target": d["target"],
            "relation": d["relation"], "agreement_score": d["agreement_score"],
            "support_by_order": d["support_by_order"]}


def run_consensus(judges: tuple[str, ...] | None = None) -> dict:
    """Stage 11c (v3.2): keep a link only when EVERY judge's own Stage 11
    run gates it (v3.3 gate: agreement >= 0.55 with a majority direction)
    in the SAME direction. ``judges`` defaults to the judges chosen per slot
    (``judges/selection.json``).

    Reads ``out/judges/<tag>/arbitration_raw.json`` per judge and writes the
    consensus edge set to ``out/arbitration_raw.json`` — the unchanged input
    of Stages 11b/12/13/14. Disagreements are kept for audit: pairs gated
    in opposite directions, and pairs only one judge gated (with what the
    other judge concluded).
    """
    _configure_logging()
    t_start = time.time()
    judges = tuple(judges or consensus_judges())
    tags = [judge_tag(m) for m in judges]
    runs = {t: read_json(judge_artifact(t)) for t in tags}
    pairs = {p["pair_id"]: p for p in read_json("candidate_pairs.json")["pairs"]}
    nodes = {n["concept_id"]: n for n in read_json("meta_theme_nodes.json")["nodes"]}
    valid_ids = set(nodes)
    gated = {t: {e["pair_id"]: e for e in runs[t]["edges"]} for t in tags}

    common_ids = sorted(set.intersection(*(set(g) for g in gated.values())))
    edges, conflicts = [], []
    for pid in common_ids:
        dirs = {(gated[t][pid]["source"], gated[t][pid]["target"]) for t in tags}
        if len(dirs) > 1:
            conflicts.append({"pair_id": pid} | {
                t: {k: gated[t][pid][k] for k in
                    ("source", "target", "relation", "agreement_score")}
                for t in tags})
            continue
        edges.append(_pooled_edge(pid, runs, pairs[pid], valid_ids))
    edges.sort(key=lambda e: (-e["agreement_score"], e["pair_id"]))

    single = {}
    for t in tags:
        rows = []
        for pid in sorted(set(gated[t]) - set(common_ids)):
            e = gated[t][pid]
            rows.append({"pair_id": pid, "source": e["source"],
                         "target": e["target"], "relation": e["relation"],
                         "agreement_score": e["agreement_score"],
                         "others": {o: _judge_view(runs[o], pid)
                                    for o in tags if o != t}})
        single[t] = rows

    per_judge = {}
    finals = {}
    for t in tags:
        r = runs[t]
        finals[t] = {(e["source"], e["target"])
                     for e in _judge_final(r["edges"], nodes)}
        per_judge[t] = {
            "judge_models": r["params"].get("judge_models", []),
            "samples_by_model": r["llm"].get("samples_by_model", {}),
            "n_plausible": r["triage"]["n_plausible"],
            "n_failed_samples": sum(d["n_failed_samples"]
                                    for d in r["decisions"].values()),
            "n_gated": len(gated[t]),
            "n_after_checks": len(finals[t]),
            "first_listed_share": _first_listed_share(r, pairs, valid_ids),
            "wall_clock_seconds": r.get("wall_clock_seconds"),
        }
    consensus_final = {(e["source"], e["target"])
                       for e in _judge_final(edges, nodes)}
    judge_final_common = set.intersection(*finals.values())

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "pipeline_version": PIPELINE_VERSION,
        "params": {
            "protocol": CONSENSUS_PROTOCOL,
            "per_judge_protocol": PROTOCOL,
            "judges": list(judges),
            "agreement_gate": AGREEMENT_GATE,
            "rule": ("keep a pair only when every judge gates it (agreement "
                     ">= gate AND a majority direction; no order rule) in "
                     "the same direction"),
            "pooled_scoring": ("agreement = samples of all judges asserting "
                               "the agreed direction / all samples"),
            "relation_rule": ("majority type among the agreeing samples; an "
                              "even split goes to the less committal type "
                              + " < ".join(_RELATION_COMMITMENT)),
        },
        "per_judge": per_judge,
        "n_edges": len(edges),
        "n_direction_conflicts": len(conflicts),
        "n_relation_agreed": sum(e["relation_agreed"] for e in edges),
        "single_judge_counts": {t: len(v) for t, v in single.items()},
        "final_check": {
            "n_consensus_after_checks": len(consensus_final),
            "n_common_to_judge_finals": len(judge_final_common),
            "identical": consensus_final == judge_final_common,
        },
        "edges": edges,
        "direction_conflicts": conflicts,
        "single_judge": single,
        "wall_clock_seconds": round(time.time() - t_start, 1),
    }
    path = write_json("arbitration_raw.json", payload)
    logger.info("Wrote %s: %d consensus edges (%d with the same relation), "
                "%d direction conflicts, gated by one judge only %s; per-judge "
                "gated %s", path, len(edges), payload["n_relation_agreed"],
                len(conflicts), payload["single_judge_counts"],
                {t: v["n_gated"] for t, v in per_judge.items()})
    return payload


# --------------------------------------------------------------------------- #
# Stage 11b — direction-dispute re-arbitration (Phase A, 2026-08-30)
# --------------------------------------------------------------------------- #
def _collect_direction_flips(arb: dict) -> list[dict]:
    """Cross-model drops that are direction flips, not existence disagreements.

    A flip = a shortlisted pair that gptoss answered with a valid relation in
    the OPPOSITE direction of the primary model's shortlist assertion. Such a
    link is believed by both models — only its direction is disputed — so it is
    recoverable evidence. gptoss NONE answers and infra failures are not
    flips (those are genuine disagreements / no verdicts).
    """
    final = {(e["source"], e["target"]) for e in arb.get("edges", [])}
    flips = []
    for s in arb.get("shortlist", []):
        if (s["source"], s["target"]) in final:
            continue                                  # became an edge already
        c = arb.get("crossmodel", {}).get(s["pair_id"])
        if not c or not c.get("ok"):
            continue                                  # infra failure / no call
        gpt_rel = c.get("relation_normalized") or _normalize_relation(
            c.get("relation", ""))
        if gpt_rel not in RELATION_TYPES:
            continue                                  # gptoss NONE = real drop
        gs, gt = c.get("source", ""), c.get("target", "")
        if not gs or not gt or (gs, gt) == (s["source"], s["target"]):
            continue                                  # same direction or echo
        flips.append({
            "pair_id": s["pair_id"],
            "primary": {"source": s["source"], "target": s["target"],
                        "relation": s["relation"],
                        "agreement_score": s["agreement_score"],
                        "direction_stability": s["direction_stability"],
                        "n_samples": s["n_samples"]},
            "gptoss": {"source": gs, "target": gt, "relation": gpt_rel},
        })
    return flips


def run_rearbitration(workers: int = 32) -> dict:
    """Stage 11b: recover temporally-winnable direction disputes (one call each).

    Acceptance rule (user-directed 2026-08-30): a flipped pair is recovered iff
    ONE fresh ``deepseekv4`` call (the primary model, which owns relation
    types per spec) asserts a non-NONE relation in the gptoss direction. The
    strict Stage 12 temporal rule (``year_min`` margin 0) pre-filters which
    flips are even worth a call — temporally-dead flips are logged with zero
    LLM spend. Never mutates ``arbitration_raw.json``; emits its own artifact.
    """
    _configure_logging()
    t_start = time.time()
    configure_llm_pool(workers)

    arb = read_json("arbitration_raw.json")
    if arb.get("params", {}).get("protocol") in (PROTOCOL, CONSENSUS_PROTOCOL):
        # v3.1: retired. Stage 11b recovered a disputed link from ONE fresh
        # call in AB order — exactly the single-order evidence the balanced
        # protocol rejects. Direction disputes are now settled by the six
        # order-balanced samples of the single judge.
        payload = {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "pipeline_version": PIPELINE_VERSION,
            "retired": True,
            "reason": ("order-balanced protocol: a single-order re-ask is "
                       "position-biased evidence; direction disputes are "
                       "resolved by the six order-balanced samples"),
            "n_flips": 0, "n_winnable": 0, "n_temporal_dead": 0,
            "n_recovered": 0, "flips": [], "recovered_edges": [],
        }
        write_json("rearbitration.json", payload)
        logger.info("Stage 11b retired under the %s protocol — no recovery "
                    "pass", arb["params"]["protocol"])
        return payload
    nodes = {n["concept_id"]: n for n in read_json("meta_theme_nodes.json")["nodes"]}
    flips = _collect_direction_flips(arb)
    logger.info("Stage 11b: %d cross-model direction flips found "
                "(of %d shortlist, %d edges)", len(flips),
                len(arb.get("shortlist", [])), len(arb.get("edges", [])))

    # -- temporal pre-filter (strict Stage 12 rule, margin 0) ---------------- #
    winnable, dead = [], []
    for f in flips:
        gs, gt = nodes.get(f["gptoss"]["source"]), nodes.get(f["gptoss"]["target"])
        ys = gs.get("year_min") if gs else None
        yt = gt.get("year_min") if gt else None
        f["temporal"] = {"year_min_source": ys, "year_min_target": yt}
        if ys is not None and yt is not None and yt >= ys:
            f["temporal"]["outcome"] = "pass"
            winnable.append(f)
        else:
            f["temporal"]["outcome"] = "dead"
            f["outcome"] = "temporal_dead"
            dead.append(f)
    logger.info("temporal pre-filter: %d winnable / %d dead (strict year_min rule)",
                len(winnable), len(dead))

    # -- one deepseekv4 call per winnable flip (checkpoint-resumable) --------- #
    pool = llm_pool()
    api = llm_api()
    primary_model = api.deepseekv4
    ckptr = _Checkpointer(REARBITRATION_CKPT_NAME)
    try:
        ckptr.load(json.loads(_ckpt_path(REARBITRATION_CKPT_NAME).read_text(
            encoding="utf-8")))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        pass

    if winnable:
        pool.check_budget(len(winnable))

        def rearbitrate_wrapped(f: dict):
            pid = f["pair_id"]
            have = ckptr.state["decisions"].get(pid, {}).get("samples", [])
            if have and have[0] is not None:
                f["sample"] = have[0]        # resumed: no new call
                return f
            a, b = nodes[f["primary"]["source"]], nodes[f["primary"]["target"]]
            try:
                # Same evidence prompt as Pass 2 (full block + rubric), AB
                # order, no direction hint, no temporal hint — an unbiased
                # re-ask of the disputed pair.
                res = _decision_task(pool, primary_model, a, b, "AB")
            except Exception as exc:  # noqa: BLE001 — logged, not recovered
                res = {"order": "AB", "ok": False,
                       "error": f"{type(exc).__name__}: {exc}"}
            ckptr.record_sample(pid, 0, res)
            f["sample"] = res
            return f

        tasks = [(lambda f=f: rearbitrate_wrapped(f)) for f in winnable]
        pool.run_tasks(tasks, desc="rearbitrate")
        ckptr.flush()

    # -- verdicts ------------------------------------------------------------- #
    recovered = []
    for f in flips:
        if f.get("outcome") == "temporal_dead":
            continue
        res = f.get("sample", {})
        rel = _normalize_relation(res.get("relation", "")) if res.get("ok") else ""
        same_dir = (res.get("source") == f["gptoss"]["source"]
                    and res.get("target") == f["gptoss"]["target"])
        if not res.get("ok"):
            f["outcome"] = "error"
        elif rel in RELATION_TYPES and same_dir:
            f["outcome"] = "recovered"
            # Single fresh sample: assert_rate 1.0, direction 1.0 — honest only
            # because `n_samples: 1` marks the provenance and the Stage 14
            # tier rule forces these edges to `weak` regardless.
            recovered.append({
                "pair_id": f["pair_id"],
                "source": f["gptoss"]["source"],
                "target": f["gptoss"]["target"],
                "relation": rel,
                "agreement_score": 1.0,
                "direction_stability": 1.0,
                "n_samples": 1,
                "confidence": float(res.get("confidence", 0.0)),
                "rationale": res.get("rationale", ""),
                "asserted_by": primary_model,
                "confirmed_by": "gptoss+deepseekv4-rearbitration",
                "arbitration": REARBITRATION_FLAG,
                "strata": next(
                    (p["strata"] for p in read_json("candidate_pairs.json")["pairs"]
                     if p["pair_id"] == f["pair_id"]), []),
                "cosine": next(
                    (p["cosine"] for p in read_json("candidate_pairs.json")["pairs"]
                     if p["pair_id"] == f["pair_id"]), None),
            })
        elif rel in RELATION_TYPES:
            f["outcome"] = "rejected_direction"
        else:
            f["outcome"] = "rejected_none"

    logger.info("Stage 11b verdicts: %d recovered, %d dead, %d rejected",
                len(recovered), len(dead),
                len(winnable) - len(recovered))

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "pipeline_version": PIPELINE_VERSION,
        "params": {
            "model": primary_model,
            "temperature": REARBITRATION_TEMPERATURE,
            "prompt": "Stage 11 Pass-2 decision prompt (full evidence + rubric), "
                      "AB order, no direction/temporal hints",
            "acceptance_rule": ("recover iff one primary-model call asserts a "
                                "non-NONE relation in the gptoss direction; "
                                "relation type from the re-call (primary model "
                                "owns type)"),
            "veto_rule": "strict Stage 12 year_min rule, margin 0 (pre-filter)",
            "user_decisions": [
                "re-arbitrate flips with the primary model (deepseekv4), not "
                "gptoss (it was the original confirming model)",
                "strict min-only temporal veto retained; median-decade outlier "
                "analysis recorded in Enhanced-Ontology.md only",
                "no redundant LLM calls: temporally-dead flips get zero calls",
            ],
        },
        "n_flips": len(flips),
        "n_winnable": len(winnable),
        "n_temporal_dead": len(dead),
        "n_recovered": len(recovered),
        "flips": flips,
        "recovered_edges": recovered,
        "llm": {
            "model": primary_model,
            "workers": workers,
            "stats": pool.stats_snapshot(),
            "providers": api.provider_stats(),
        },
        "wall_clock_seconds": round(time.time() - t_start, 1),
    }
    path = write_json("rearbitration.json", payload)
    logger.info("Wrote %s (%d flips: %d recovered / %d dead / %d rejected, "
                "%.1fs)", path, len(flips), len(recovered), len(dead),
                len(winnable) - len(recovered), time.time() - t_start)
    return payload


# --------------------------------------------------------------------------- #
# Stage 14 — DAG enforcement + edge-strength tiers
# --------------------------------------------------------------------------- #
def _acyclic(edges: list[dict]) -> tuple[list[dict], list[dict]]:
    """Greedily keep edges (highest agreement_score first) that form no cycle."""
    kept: list[dict] = []
    dropped: list[dict] = []
    adj: dict[str, set[str]] = {}

    def reaches(src: str, dst: str) -> bool:
        stack, seen = [src], set()
        while stack:
            cur = stack.pop()
            if cur == dst:
                return True
            if cur in seen:
                continue
            seen.add(cur)
            stack.extend(adj.get(cur, ()))
        return False

    order = sorted(edges, key=lambda e: (-e["agreement_score"],
                                         -e.get("direction_stability", 0.0),
                                         e.get("pair_id", "")))
    for e in order:
        s, t = e["source"], e["target"]
        if reaches(t, s):                # adding s->t would close a cycle
            logger.info("drop cyclic edge %s -[%s]-> %s (agreement %.2f)",
                        s, e["relation"], t, e["agreement_score"])
            dropped.append(e)
            continue
        adj.setdefault(s, set()).add(t)
        kept.append(e)
    return kept, dropped


def _edge_strength(e: dict) -> str:
    """Tiered edge-strength label from already-persisted mechanical signals.

    strong   — unanimous multi-sample arbitration (agreement 1.0, direction
               1.0, n_samples >= 3), or Granger-corroborated (p < 0.05).
    standard — direction-stable multi-sample edges without any dispute flag.
    weak     — everything else: single-sample edges (all Stage 11b recoveries,
               forced here regardless of their scores — the direction was
               genuinely disputed), and direction-unstable edges.
    """
    n = e.get("n_samples", 0)
    if e.get("corroborated"):
        return "strong"
    if (e.get("agreement_score") == 1.0
            and e.get("direction_stability") == 1.0 and n >= 3):
        return "strong"
    if (e.get("direction_stability") == 1.0 and n >= 3
            and not e.get("arbitration")):
        return "standard"
    return "weak"


def _timeline(src: dict | None, tgt: dict | None) -> dict:
    """Decade-timeline relation of a link's two themes (from the nodes'
    ``decades`` / ``decade_counts`` member histograms).

    shared_decades      decades in which BOTH themes have member documents
                        (where the linked events co-occur in the corpus)
    decade_overlap      histogram intersection of the two normalized decade
                        profiles, 0 (disjoint eras) .. 1 (identical
                        timelines)
    co_peak_decades     the (up to 3) shared decades where both themes are
                        most strongly documented together — highest
                        min(share_source, share_target), in time order
    *_peak_decade       each theme's most-documented decade
    peak_lag_years      target peak - source peak (> 0: the effect theme
                        peaks later)
    """
    def hist(n):
        return {d: c for d, c in zip((n or {}).get("decades") or [],
                                     (n or {}).get("decade_counts") or [])
                if c and c > 0}

    hs, ht = hist(src), hist(tgt)
    shared = sorted(set(hs) & set(ht))
    ns, nt = sum(hs.values()), sum(ht.values())
    overlap = (sum(min(hs[d] / ns, ht[d] / nt) for d in shared)
               if ns and nt else 0.0)

    def peak(h):
        return min(h, key=lambda d: (-h[d], d)) if h else None

    ps, pt = peak(hs), peak(ht)
    co = sorted(shared, key=lambda d: (-min(hs[d] / ns, ht[d] / nt), d))[:3]
    return {
        "shared_decades": shared,
        "decade_overlap": round(overlap, 4),
        "co_peak_decades": sorted(co),
        "source_peak_decade": ps,
        "target_peak_decade": pt,
        "peak_lag_years": (pt - ps) if ps is not None and pt is not None else None,
    }


def run_dag() -> dict:
    _configure_logging()
    # Input chain: granger_report.json (Stage 13) carries the fully annotated
    # edges; fall back for out-of-band runs is documented in the orchestrator.
    src = read_json("granger_report.json")
    edges = src["edges"]

    kept, dropped = _acyclic(edges)
    nodes = {n["concept_id"]: n for n in read_json("meta_theme_nodes.json")["nodes"]}
    final_edges = []
    for e in sorted(kept, key=lambda e: (-e["agreement_score"], e["pair_id"])):
        final_edges.append({
            "pair_id": e.get("pair_id"),
            "source": e["source"],
            "target": e["target"],
            "relation": e["relation"],
            "agreement_score": e["agreement_score"],
            "direction_stability": e["direction_stability"],
            "n_samples": e["n_samples"],
            "support_ab": e.get("support_ab"),
            "support_ba": e.get("support_ba"),
            "judges": e.get("judges"),
            "judge_agreements": e.get("judge_agreements"),
            "judge_relations": e.get("judge_relations"),
            "relation_agreed": e.get("relation_agreed"),
            "confidence": e.get("confidence", 0.0),
            "rationale": e["rationale"],
            "asserted_by": e["asserted_by"],
            "confirmed_by": e.get("confirmed_by", ""),
            "arbitration": e.get("arbitration", ""),
            "temporal_check": e.get("temporal_check", "na"),
            "granger_p": e.get("granger_p"),
            "corroborated": bool(e.get("corroborated", False)),
            "edge_strength": _edge_strength(e),
            # decade timeline of the two themes (2026-10-04)
            **_timeline(nodes.get(e["source"]), nodes.get(e["target"])),
        })

    rel_hist = Counter(e["relation"] for e in final_edges)
    tier_hist = Counter(e["edge_strength"] for e in final_edges)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "pipeline_version": PIPELINE_VERSION,
        "params": {"order": "descending agreement_score", "gate": AGREEMENT_GATE,
                   "timeline": ("shared_decades / decade_overlap / peak decades "
                                "from the endpoint themes' decade histograms"),
                   "edge_strength_rule": {
                       "strong": "agreement=1.0 AND direction=1.0 AND n_samples>=3, "
                                 "OR granger corroborated (p<0.05)",
                       "standard": "direction_stability=1.0 AND n_samples>=3 AND "
                                   "no arbitration dispute flag",
                       "weak": "everything else (single-sample Stage 11b "
                               "recoveries forced here; direction-unstable edges)",
                   }},
        "n_input": len(edges),
        "n_dropped_cyclic": len(dropped),
        "relation_histogram": dict(rel_hist),
        "edge_strength_histogram": dict(tier_hist),
        "dropped_cyclic": [
            {k: e.get(k) for k in ("pair_id", "source", "target", "relation",
                                   "agreement_score")}
            for e in dropped
        ],
        "edges": final_edges,
    }
    path = write_json("causal_edges.json", payload)
    logger.info("Wrote %s (%d edges kept, %d cyclic dropped; types %s; tiers %s)",
                path, len(final_edges), len(dropped), dict(rel_hist),
                dict(tier_hist))
    return payload


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage",
                    choices=("candidates", "arbitrate", "consensus",
                             "rearbitrate", "dag", "all"),
                    default="all")
    ap.add_argument("--llm-workers", type=int, default=64,
                    help="concurrent LLM calls (§9; 4 NVIDIA keys x 16 lanes)")
    ap.add_argument("--judge-models", default="",
                    help="arbitrate ONE judge: comma-separated preference "
                         "list (nim:<id> = NVIDIA lanes, fau:<id> = FAU/NHR "
                         "gateway, exp:<id> = experimental gateway); the "
                         "first model is the judge, later ones only stand in "
                         "when it fails. Default: every judge slot in turn, "
                         "each judge chosen by select_judge")
    ap.add_argument("--slot", type=int, default=None,
                    help="arbitrate only this JUDGE_SLOTS index (lets the "
                         "slots run as parallel processes)")
    ap.add_argument("--consensus-judges", default="",
                    help="comma-separated judges whose per-judge runs "
                         "Stage 11c intersects (default: judges/"
                         "selection.json, else each slot's first model)")
    args = ap.parse_args()

    def _models(arg: str) -> tuple[str, ...]:
        return tuple(m.strip() for m in arg.split(",") if m.strip())

    if args.stage in ("candidates", "all"):
        run_candidates()
    if args.stage in ("arbitrate", "all"):
        if args.judge_models:
            run_arbitration(workers=args.llm_workers,
                            judge_models=_models(args.judge_models))
        else:
            slots = ([args.slot] if args.slot is not None
                     else range(len(JUDGE_SLOTS)))
            for i in slots:
                _configure_logging()
                run_arbitration(workers=args.llm_workers,
                                judge_models=(select_judge(i),))
    if args.stage in ("consensus", "all"):
        run_consensus(_models(args.consensus_judges) or None)
    if args.stage in ("rearbitrate", "all"):
        run_rearbitration(workers=args.llm_workers)
    if args.stage in ("dag", "all"):
        run_dag()


if __name__ == "__main__":
    main()

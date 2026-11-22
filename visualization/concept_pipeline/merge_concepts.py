"""Stage 8: duplicate merging + hierarchy (``merge_concepts.py``).

Merges near-duplicate clusters among all retained (non-dropped) clusters via
LLM arbitration, then assigns each final cluster a ``parent_theme`` **string
property** via agglomerative hierarchy + LLM super-theme naming. **No
hierarchy edges are created** (spec-compliant: hierarchy is a node property).

Design decisions (documented per §13.4 / §5.8):

* Operates on **all retained clusters**. Under the Stage 7 hybrid no-drop
  amendment no cluster is dropped, so "accepted clusters" = all 70. The
  newspaper-paraphrase family Stage 8 exists to eliminate now lives largely
  among the ``kept_flagged`` genre clusters, so they must participate.
* Merge-candidate threshold = ``baseline.mean + k·δ_merge`` where
  ``δ_merge = baseline.p90 − baseline.mean``. The spec *initializes* ``k = 1``
  (i.e. ``threshold = baseline.p90`` ≈ 0.120, 278 candidates); ``k`` is set to
  ``1.4`` (threshold ≈ 0.168, ~135 candidates) here. Rationale: this corpus has
  a large newspaper/periodical duplicate family whose member-pair centroid
  cosines sit in ≈ 0.17–0.40. An empirical run at ``k = 2.0`` (threshold 0.240)
  surfaced only the top pairs and merged just 1 pair, leaving that family
  un-merged; a run at ``k = 1.4`` surfaced the family and the LLM merged a
  multi-cluster duplicate group. ``k = 1.4`` is therefore the recall/cost
  balance: it catches the duplicate family while trimming the ~278 candidates
  of ``k = 1``. The high LLM rejection rate (~98 %) is expected — the threshold
  only *surfaces* candidates, the LLM arbitration is the decision rule. The FAU
  gateway rate-limits concurrent bursts (``Retry-After: 60`` on 429), so this
  stage runs at ``--llm-workers 1`` (sequential avoids the 429 storm and is
  faster overall than concurrent runs that stall on 60 s retries).
* Member Jaccard ≥ 0.3 is also a candidate criterion (spec). Under hard
  clustering member sets are disjoint, so it is dormant initially but kept for
  correctness once unions create overlap.
* On merge: union members, recompute centroid / representatives / coherence
  from the whitened member vectors (identical to the Stage 4–5 method), and
  keep the full label (concept / concept_de / definition / alternatives /
  alternatives_de) of the input with the better NLI entailment rate
  (tie → the input whose centroid is closer to the merged centroid).
* Iterate to fixpoint, capped at 3 rounds.
* Hierarchy: average-linkage agglomerative clustering on final centroids, cut
  at the baseline-relative distance ``1 − (mean + δ_merge/2)`` — coarser than
  the merge threshold, as required. Multi-cluster groups get an LLM-named
  super-theme; singleton groups take their own concept as ``parent_theme``.

Inputs:  ``out/nli_report.json``, ``out/labeled_concepts.json``,
         ``out/space_baseline.json``, ``cache/description_v2``
Output:  ``out/merged_concepts.json``
"""

from __future__ import annotations

import argparse
import logging
import time
from datetime import datetime, timezone

import numpy as np

from .common import (
    LlmTaskFailure,
    apply_whitening,
    configure_llm_pool,
    index_by_point_id,
    llm_api,
    llm_pool,
    load_cache,
    read_json,
    structured_response_base,
    write_json,
)
from .label_concepts import MAX_CONCEPT_WORDS, _language_check

logger = logging.getLogger("merge_concepts")

LLM_WORKERS_DEFAULT = 32        # FAU gateway sustained capacity (§9)
MERGE_TEMPERATURE = 0.1         # spec: merge arbitration at temp 0.1
HIERARCHY_TEMPERATURE = 0.3
MAX_MERGE_ROUNDS = 3
JACCARD_THRESHOLD = 0.3
MERGE_DELTA_MULTIPLIER = 1.4    # k in threshold = mean + k*δ_merge (see docstring)
REP_K = 8
SNIPPET_CHARS = 300
MAX_THEME_WORDS = 6
MAX_VALIDATION_RETRIES = 1

_MERGE_SYSTEM = (
    "You are an expert ontology engineer curating thematic clusters of a "
    "historical German literary corpus. Decide whether two clusters are "
    "near-duplicates of the SAME theme. Be conservative: merge only genuine "
    "duplicates/paraphrases, never themes that are merely related or adjacent."
)

_THEME_SYSTEM = (
    "You are naming a super-theme that groups several related thematic "
    "clusters of a historical German literary corpus. Produce one concise "
    "English label that subsumes every member cluster."
)


# --------------------------------------------------------------------------- #
# Structured response models
# --------------------------------------------------------------------------- #
def _merge_model():
    Base = structured_response_base()

    class MergeDecision(Base):
        merge: bool
        canonical_concept: str
        reason: str

    return MergeDecision


def _theme_model():
    Base = structured_response_base()

    class ThemeName(Base):
        parent_theme: str

    return ThemeName


# --------------------------------------------------------------------------- #
# Record construction
# --------------------------------------------------------------------------- #
def _effective_label(rec: dict, labeled_by_id: dict) -> dict:
    """Return the effective full label for a Stage 7 record.

    The relabel label is effective for ``accepted_relabel`` clusters and for
    ``kept_flagged`` clusters whose relabel was adopted; otherwise the original
    Stage 6 label (from ``labeled_concepts.json``) is used. ``concept`` /
    ``concept_de`` on the record are already effective.
    """
    rl = rec.get("relabel")
    from_relabel = (
        rec["status"] == "accepted_relabel"
        or (rec["status"] == "kept_flagged"
            and isinstance(rl, dict) and rl.get("adopted"))
    )
    src = labeled_by_id[rec["cluster_id"]]
    if from_relabel and isinstance(rl, dict) and rl.get("valid"):
        definition = rl.get("definition") or src.get("definition", "")
        alternatives = rl.get("alternatives") or src.get("alternatives", [])
        alternatives_de = rl.get("alternatives_de") or src.get("alternatives_de", [])
    else:
        definition = src.get("definition", "")
        alternatives = src.get("alternatives", [])
        alternatives_de = src.get("alternatives_de", [])
    return {
        "concept": rec["concept"],
        "concept_de": rec["concept_de"],
        "definition": definition,
        "alternatives": alternatives,
        "alternatives_de": alternatives_de,
    }


def _build_records(nli: list, labeled: list) -> list:
    labeled_by_id = {c["cluster_id"]: c for c in labeled}
    records = []
    for rec in nli:
        src = labeled_by_id[rec["cluster_id"]]
        label = _effective_label(rec, labeled_by_id)
        records.append({
            "cluster_ids": [rec["cluster_id"]],
            "primary_cluster_id": rec["cluster_id"],
            "member_point_ids": list(src["member_point_ids"]),
            "excluded_point_ids": list(rec.get("excluded_point_ids", [])),
            "centroid": np.array(src["centroid"], dtype=np.float32),
            "representative_point_ids": list(src["representative_point_ids"]),
            "representative_snippets": list(src.get("representative_snippets", [])),
            "top_keyphrases": list(src.get("top_keyphrases", [])),
            "status": rec["status"],
            "nli_entailment_rate": float(rec["nli_entailment_rate"]),
            "nli_min_prob": float(rec["nli_min_prob"]),
            "coherence_mean": float(src.get("coherence_mean", 0.0)),
            "coherence_min": float(rec.get("coherence_min", src.get("coherence_min", 0.0))),
            "subsumption_mean": float(src.get("subsumption_mean", 0.0)),
            "subsumption_min": float(src.get("subsumption_min", 0.0)),
            "n_merges": 0,
            **label,
        })
    return records


# --------------------------------------------------------------------------- #
# Geometry helpers (whitened member vectors)
# --------------------------------------------------------------------------- #
def _norm(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def _recompute_geometry(rec: dict, W: np.ndarray, p2i: dict, rows: list) -> None:
    """Recompute centroid / representatives / coherence from member vectors."""
    idx = [p2i[p] for p in rec["member_point_ids"] if p in p2i]
    if not idx:
        return
    vecs = W[idx]
    centroid = _norm(vecs.mean(axis=0))
    cos = vecs @ centroid
    order = np.argsort(-cos)
    rep_idx = [idx[i] for i in order[:REP_K]]
    rec["centroid"] = centroid.astype(np.float32)
    rec["coherence_mean"] = float(cos.mean())
    rec["coherence_min"] = float(cos.min())
    rec["representative_point_ids"] = [rows[i]["point_id"] for i in rep_idx]
    rec["representative_snippets"] = [
        (rows[i].get("description") or rows[i].get("text") or "")[:SNIPPET_CHARS]
        for i in rep_idx
    ]


# --------------------------------------------------------------------------- #
# Merge candidate generation
# --------------------------------------------------------------------------- #
def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def _candidate_pairs(records: list, threshold: float) -> list:
    C = np.array([_norm(r["centroid"]) for r in records], dtype=np.float32)
    S = C @ C.T
    member_sets = [set(r["member_point_ids"]) for r in records]
    pairs = []
    n = len(records)
    for i in range(n):
        for j in range(i + 1, n):
            cos = float(S[i, j])
            jac = _jaccard(member_sets[i], member_sets[j])
            if cos >= threshold or jac >= JACCARD_THRESHOLD:
                pairs.append((i, j, cos, jac))
    return pairs


# --------------------------------------------------------------------------- #
# LLM tasks
# --------------------------------------------------------------------------- #
def _merge_task(pool, model: str, a: dict, b: dict) -> dict:
    MergeDecision = _merge_model()

    def block(r: dict) -> str:
        kps = ", ".join(r["top_keyphrases"][:6])
        return (f"  concept (EN): {r['concept']}\n"
                f"  Konzept (DE): {r.get('concept_de') or 'n/a'}\n"
                f"  definition: {r['definition']}\n"
                f"  keyphrases: {kps}")

    user = (
        "Decide whether these two thematic clusters are near-duplicates of the "
        "SAME theme and should be merged.\n\n"
        f"Cluster A:\n{block(a)}\n\nCluster B:\n{block(b)}\n\n"
        "Merge ONLY if both describe essentially the same underlying theme "
        "(duplicates or paraphrases). Do NOT merge themes that are merely "
        "related, topically adjacent, or co-occurring.\n\n"
        "Return: merge (bool); canonical_concept (the shared theme name if "
        "merging, else the more distinctive of the two); reason (one short "
        "sentence)."
    )
    call = pool.llm_call(model=model, system_prompt=_MERGE_SYSTEM,
                         user_prompt=user, temperature=MERGE_TEMPERATURE,
                         response_model=MergeDecision)
    if not call.ok:
        return {"merge": False, "canonical_concept": "", "reason": "",
                "error": call.error}
    v = call.value
    return {"merge": bool(v.merge),
            "canonical_concept": (v.canonical_concept or "").strip(),
            "reason": (v.reason or "").strip(), "error": None}


def _theme_task(pool, model: str, members: list) -> dict:
    ThemeName = _theme_model()
    lines = "\n".join(
        f"- {r['concept']} (DE: {r.get('concept_de') or 'n/a'}): "
        f"{(r['definition'] or '')[:140]}"
        for r in members
    )
    user = (
        "Member clusters of one super-theme:\n" + lines + "\n\n"
        "Return a single concise English super-theme label (2-"
        f"{MAX_THEME_WORDS} words) that subsumes ALL member clusters."
    )
    for _ in range(1 + MAX_VALIDATION_RETRIES):
        call = pool.llm_call(model=model, system_prompt=_THEME_SYSTEM,
                             user_prompt=user, temperature=HIERARCHY_TEMPERATURE,
                             response_model=ThemeName)
        if not call.ok:
            continue
        theme = (call.value.parent_theme or "").strip().strip('"')
        ok, _ = _language_check(theme)
        if theme and ok and 1 <= len(theme.split()) <= MAX_THEME_WORDS:
            return {"parent_theme": theme, "error": None}
    return {"parent_theme": "", "error": "validation failed"}


# --------------------------------------------------------------------------- #
# Union-find
# --------------------------------------------------------------------------- #
class _UF:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def _merge_component(comp: list, W: np.ndarray, p2i: dict, rows: list) -> dict:
    """Merge a list of records (a connected merge component) into one record."""
    # Label keeper: best NLI rate; tie -> centroid closest to merged centroid.
    members: list[str] = []
    seen: set = set()
    excluded: list[str] = []
    eseen: set = set()
    for r in comp:
        for p in r["member_point_ids"]:
            if p not in seen:
                seen.add(p)
                members.append(p)
        for p in r["excluded_point_ids"]:
            if p not in eseen:
                eseen.add(p)
                excluded.append(p)

    idx = [p2i[p] for p in members if p in p2i]
    merged_centroid = _norm(W[idx].mean(axis=0)) if idx else comp[0]["centroid"]

    def sort_key(r: dict):
        closeness = float(_norm(r["centroid"]) @ merged_centroid)
        return (-r["nli_entailment_rate"], -closeness)

    keeper = sorted(comp, key=sort_key)[0]

    merged = {
        "cluster_ids": sorted({cid for r in comp for cid in r["cluster_ids"]}),
        "primary_cluster_id": keeper["primary_cluster_id"],
        "member_point_ids": members,
        "excluded_point_ids": excluded,
        "centroid": merged_centroid.astype(np.float32),
        "concept": keeper["concept"],
        "concept_de": keeper["concept_de"],
        "definition": keeper["definition"],
        "alternatives": keeper["alternatives"],
        "alternatives_de": keeper["alternatives_de"],
        "top_keyphrases": keeper["top_keyphrases"],
        "status": keeper["status"],
        "nli_entailment_rate": keeper["nli_entailment_rate"],
        "nli_min_prob": min(r["nli_min_prob"] for r in comp),
        "subsumption_mean": keeper["subsumption_mean"],
        "subsumption_min": keeper["subsumption_min"],
        "n_merges": sum(r["n_merges"] for r in comp) + len(comp) - 1,
        "representative_point_ids": [],
        "representative_snippets": [],
        "coherence_mean": 0.0,
        "coherence_min": 0.0,
    }
    _recompute_geometry(merged, W, p2i, rows)
    return merged


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def run(workers: int = LLM_WORKERS_DEFAULT) -> dict:
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    t_start = time.time()
    configure_llm_pool(workers)

    nli = read_json("nli_report.json")
    labeled = read_json("labeled_concepts.json")["concepts"]
    baseline = read_json("space_baseline.json")
    cache = load_cache("description_v2")
    p2i = index_by_point_id(cache)
    W = apply_whitening(cache.emb)

    delta_merge = baseline["p90"] - baseline["mean"]
    threshold = baseline["mean"] + MERGE_DELTA_MULTIPLIER * delta_merge
    cut_distance = 1.0 - (baseline["mean"] + delta_merge / 2.0)

    records = _build_records(nli["concepts"], labeled)
    logger.info("Stage 8 start: %d retained clusters | δ_merge=%.4f k=%.2f "
                "merge_threshold=%.4f hierarchy_cut_distance=%.4f",
                len(records), delta_merge, MERGE_DELTA_MULTIPLIER, threshold,
                cut_distance)

    pool = llm_pool()
    model = llm_api().deepseekv4
    merge_log: list = []

    # -- iterative duplicate merging --------------------------------------- #
    for rnd in range(1, MAX_MERGE_ROUNDS + 1):
        pairs = _candidate_pairs(records, threshold)
        if not pairs:
            logger.info("round %d: no candidate pairs — fixpoint reached", rnd)
            break
        pool.check_budget(len(pairs))
        logger.info("round %d: %d candidate pairs -> LLM arbitration", rnd, len(pairs))
        tasks = [
            (lambda a=records[i], b=records[j]: _merge_task(pool, model, a, b))
            for (i, j, _, _) in pairs
        ]
        results = pool.run_tasks(tasks, desc=f"merge arbitration r{rnd}")

        uf = _UF(len(records))
        for (i, j, cos, jac), res in zip(pairs, results):
            if isinstance(res, LlmTaskFailure):
                merge_log.append({"round": rnd, "a": records[i]["primary_cluster_id"],
                                  "b": records[j]["primary_cluster_id"], "cos": round(cos, 4),
                                  "jaccard": round(jac, 4), "merge": False, "error": str(res)})
                continue
            merge_log.append({"round": rnd, "a": records[i]["primary_cluster_id"],
                              "b": records[j]["primary_cluster_id"], "cos": round(cos, 4),
                              "jaccard": round(jac, 4), "merge": bool(res["merge"]),
                              "canonical_concept": res["canonical_concept"],
                              "reason": res["reason"], "error": res.get("error")})
            if res["merge"]:
                uf.union(i, j)

        comps: dict = {}
        for i in range(len(records)):
            comps.setdefault(uf.find(i), []).append(i)
        new_records = []
        n_merged = 0
        for idxs in comps.values():
            if len(idxs) == 1:
                new_records.append(records[idxs[0]])
            else:
                new_records.append(_merge_component([records[i] for i in idxs], W, p2i, cache.rows))
                n_merged += 1
        logger.info("round %d: %d merges -> %d clusters", rnd, n_merged, len(new_records))
        records = new_records
        if n_merged == 0:
            break

    # -- hierarchy (average linkage, baseline-relative cut) ---------------- #
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    C = np.array([_norm(r["centroid"]) for r in records], dtype=np.float32)
    D = 1.0 - C @ C.T
    np.fill_diagonal(D, 0.0)
    if len(records) > 1:
        Z = linkage(squareform(D, checks=False), method="average")
        group_ids = fcluster(Z, t=cut_distance, criterion="distance")
    else:
        group_ids = np.array([1])
    groups: dict = {}
    for r, gid in zip(records, group_ids.tolist()):
        groups.setdefault(int(gid), []).append(r)
    logger.info("hierarchy: %d super-theme groups at cut_distance=%.4f",
                len(groups), cut_distance)

    # LLM-name multi-member groups; singletons keep their own concept.
    naming_tasks, naming_keys = [], []
    for gid, members in groups.items():
        if len(members) >= 2:
            naming_keys.append(gid)
            naming_tasks.append(lambda m=members: _theme_task(pool, model, m))
    if naming_tasks:
        pool.check_budget(len(naming_tasks))
        names = pool.run_tasks(naming_tasks, desc="super-theme naming")
    else:
        names = []
    theme_by_group = {}
    for gid, res in zip(naming_keys, names):
        if isinstance(res, LlmTaskFailure) or not res.get("parent_theme"):
            biggest = max(groups[gid], key=lambda r: len(r["member_point_ids"]))
            theme_by_group[gid] = biggest["concept"]
        else:
            theme_by_group[gid] = res["parent_theme"]
    for gid, members in groups.items():
        theme = theme_by_group.get(gid) or members[0]["concept"]
        for r in members:
            r["parent_theme"] = theme

    # -- serialize --------------------------------------------------------- #
    out_records = []
    for r in sorted(records, key=lambda x: x["primary_cluster_id"]):
        out_records.append({
            "cluster_id": r["primary_cluster_id"],
            "merged_cluster_ids": r["cluster_ids"],
            "concept": r["concept"],
            "concept_de": r["concept_de"],
            "definition": r["definition"],
            "alternatives": r["alternatives"],
            "alternatives_de": r["alternatives_de"],
            "parent_theme": r["parent_theme"],
            "status": r["status"],
            "nli_entailment_rate": round(r["nli_entailment_rate"], 4),
            "nli_min_prob": round(r["nli_min_prob"], 4),
            "coherence_mean": round(r["coherence_mean"], 4),
            "coherence_min": round(r["coherence_min"], 4),
            "subsumption_mean": round(r["subsumption_mean"], 4),
            "subsumption_min": round(r["subsumption_min"], 4),
            "member_count": len(r["member_point_ids"]),
            "member_point_ids": r["member_point_ids"],
            "excluded_point_ids": r["excluded_point_ids"],
            "representative_point_ids": r["representative_point_ids"],
            "representative_snippets": r["representative_snippets"],
            "top_keyphrases": r["top_keyphrases"],
            "n_merges": r["n_merges"],
        })

    n_merged_clusters = sum(1 for r in out_records if len(r["merged_cluster_ids"]) > 1)
    out = {
        "source": "description_v2",
        "corpus_hash": nli.get("corpus_hash", ""),
        "pipeline_version": "2.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "merge": {
            "delta_merge": round(delta_merge, 6),
            "delta_multiplier": MERGE_DELTA_MULTIPLIER,
            "merge_threshold_cosine": round(threshold, 6),
            "jaccard_threshold": JACCARD_THRESHOLD,
            "max_rounds": MAX_MERGE_ROUNDS,
            "temperature": MERGE_TEMPERATURE,
            "n_input_clusters": len(labeled),
            "n_output_clusters": len(out_records),
            "n_merged_clusters": n_merged_clusters,
            "n_merge_llm_calls": sum(1 for m in merge_log),
        },
        "hierarchy": {
            "method": "average_linkage_cosine",
            "cut_distance": round(cut_distance, 6),
            "cut_rule": "1 - (baseline.mean + delta_merge/2)",
            "n_groups": len(groups),
            "temperature": HIERARCHY_TEMPERATURE,
        },
        "llm": {"model": model, "stats": pool.stats_snapshot()},
        "concepts": out_records,
    }
    path = write_json("merged_concepts.json", out)
    logger.info("Wrote %s (%d clusters, %d merged, %d super-themes) in %.1fs",
                path, len(out_records), n_merged_clusters, len(groups),
                time.time() - t_start)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--llm-workers", type=int, default=LLM_WORKERS_DEFAULT,
                    help="concurrent LLM calls (§9; FAU gateway sustains ~32)")
    args = ap.parse_args()
    run(workers=args.llm_workers)


if __name__ == "__main__":
    main()

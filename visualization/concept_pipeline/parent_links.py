"""v4: Claude-reviewed parent links + RELATES_TO (Ontology_v4.md).

The 18 v3.3 causal links are re-judged and a parent-only ``RELATES_TO``
relation is added. Every link is established by Claude's own judgment (no
external LLM call anywhere in this module); the geometry that grounds the
judgment is the HDBSCAN recipe of Stage C1 (UMAP-10D cosine + leaf-HDBSCAN
in the whitened v2 space), run over all parent-member files at once.

Stages (each ``--stage`` writes its own artifacts; no v2/v3 artifact is read
for writing — the Ontology_v3.md §1.3 resume-cascade protection holds):

  evidence  L1  6 HDBSCAN runs (3 UMAP seeds x 2 leaf configs); per parent
                pair: co-clustered member files, support runs, bridge
                children, bridge chronology  -> out/parent_link_evidence.json
  packets   L2  review material for Claude: one parent dossier + pair
                packets (existing links first, blind; then HDBSCAN-supported
                pairs; then Claude's definition-first nominations), each pair
                with its HDBSCAN evidence and its parent-node property
                overlap (shared series, authors, persons, topics,
                keyphrases, categories, decade overlap)
                                              -> out/v4_review/*.md
  (review)      Claude reads the packets and writes
                out/v4_review/judgments/packet_NN.json by hand
  strict    L4  v4.1 (user directive 2026-10-18): timeline order of every
                link and the strict node-property gates for RELATES_TO
                (category overlap, specific shared topics)
                                              -> out/v4_review/strict_review.md,
                                                 out/v4_review/strict_metrics.json
  (review)      Claude re-reviews every round-1 link against them and writes
                out/v4_review/judgments_strict.json by hand
  assemble  L3  validate the judgments, build the link set (v4.1 when the
                strict round exists: every link points from the parent with
                the earlier timeline to the later one, RELATES_TO included;
                v4.3: agreement_score graded by the evidence inside the band
                of Claude's tier, graded_strength)
                -> out/causal_edges.json (the loader's edge artifact),
                   out/parent_links_report.json

The v3.3 links are always read from the frozen snapshot
``out/v3_4/causal_edges.json``, so every stage can be re-run after
``out/causal_edges.json`` holds the v4 set.
"""

from __future__ import annotations

import argparse
import bisect
import json
import logging
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone

import numpy as np

from .causal_edges import _RELATION_COMMITMENT, _acyclic, _timeline
from .cluster_concepts import (
    UMAP_METRIC,
    UMAP_MIN_DIST,
    UMAP_N_COMPONENTS,
    UMAP_N_NEIGHBORS,
    _umap_reduce,
    cluster_hdbscan,
)
from .common import (
    OUT_DIR,
    apply_whitening,
    index_by_point_id,
    load_cache,
    read_json,
    write_json,
)

logger = logging.getLogger("parent_links")

PIPELINE_VERSION = "4.0"
PIPELINE_VERSION_STRICT = "4.1"
NODES_ARTIFACT = "v3_nodes.json"          # v4.0 / v4.1 input
NODES_ARTIFACT_V42 = "v4_nodes.json"      # v4.2: + children of the 7 formerly
                                          # childless parents (complete_children)
V33_LINKS = "v3_4/causal_edges.json"      # frozen v3.3 link set (v3.4 snapshot)
EVIDENCE_ARTIFACT = "parent_link_evidence.json"
REVIEW_DIR = "v4_review"
DEFINITION_PAIRS = f"{REVIEW_DIR}/definition_pairs.json"
JUDGMENTS_DIR = f"{REVIEW_DIR}/judgments"
REPORT_ARTIFACT = "parent_links_report.json"
STRICT_METRICS = f"{REVIEW_DIR}/strict_metrics.json"
STRICT_JUDGMENTS = f"{REVIEW_DIR}/judgments_strict.json"
EDGES_ARTIFACT = "causal_edges.json"

# --- Stage L1: HDBSCAN runs (C1 recipe; user decision 2026-10-18) ---------- #
RUN_SEEDS = (42, 7, 123)                  # UMAP projections
RUN_CONFIGS = ((5, 3), (8, 5))            # leaf-HDBSCAN (min_cluster_size, min_samples)
SUPPORT_MIN_MEMBERS = 3                   # co-clustered members in one run ...
SUPPORT_MIN_RUNS = 4                      # ... in at least this many of the 6 runs
BRIDGE_MIN_RUNS = 3                       # a file co-clustered this often is a bridge file
BRIDGE_FILES_MAX = 6                      # bridge files per side on an edge
PACKET_FILES_MAX = 4                      # co-clustered files per side in a packet

# --- Stage L2 / review ------------------------------------------------------ #
PACKET_SIZE = 15
JUDGE = "claude-opus-5-5"
CAUSAL_RELATIONS = ("CAUSES", "ENABLES", "PRECONDITION_OF", "INFLUENCES")
RELATED = "RELATES_TO"
VERDICTS = CAUSAL_RELATIONS + (RELATED, "NONE")
STRENGTH_SCORE = {"strong": 1.0, "standard": 0.833}   # v4.0/v4.1 agreement
MAX_RELATED_PER_PARENT = 6
BASES = ("definition+hdbscan", "definition+files")

# --- v4.1 strict round (user directive 2026-10-18) -------------------------- #
# Timeline: a parent's position is the interpolated median year of its member
# decade histogram (decades / decade_counts); ties fall to the weighted mean
# year, then to the concept_id. Every link must point from the earlier to the
# later parent ("only parents of the past timeline can have out-edges towards
# parents of the later timeline").
# RELATES_TO gates on the parent-node properties:
#   G1  category overlap — histogram intersection of the two source_categories
#       distributions (category_counts), after mapping the DTA's per-section
#       synonyms (CATEGORY_SYNONYMS) — at least GATE_CATEGORY_MIN
#   G2  at least GATE_SPECIFIC_TOPICS_MIN shared specific topics — topics of
#       topics_normalized ∪ the comma-split representative_topics that occur
#       in at most GATE_TOPIC_DF_MAX of the 66 parents (more common ones,
#       e.g. "truppenbewegungen" in 14 parents, are generic)
GATE_CATEGORY_MIN = 0.20
GATE_TOPIC_DF_MAX = 4
GATE_SPECIFIC_TOPICS_MIN = 1
CATEGORY_SYNONYMS = {           # same subject, different DTA section vocabulary
    "recht": "jurisprudenz", "naturkunde": "physica",
    "andachtsbuch": "theologie", "agrarwissenschaft": "landwirtschaft",
    "gedichte": "lyrik", "militaerwissenschaft": "militaer",
}
STRICT_VERDICTS = ("keep", "drop")

# --- v4.3 graded agreement (user directive 2026-10-18) ---------------------- #
# The walk passes d × agreement_score of a link's share and dissipates the
# rest (agents/graph_walk.py, CAUSAL_WEIGHT_MODE=damping and RELATES_TO), so
# the score must grade the relational strength. Claude's tier fixes the band
# (no standard link outranks a strong one); the measured evidence E ∈ [0, 1]
# places the link inside it: agreement = lo + (hi − lo) · E. The bands are
# the v3.3 k/6 scale: strong [5/6, 1], standard [4/6, 5/6]; the v4.1 values
# (STRENGTH_SCORE) are the band tops, reached only with full evidence.
#   G  geometry   ½ · HDBSCAN support runs / 6 + ½ · rank of the link's
#                 co-clustered share among the HDBSCAN-supported pairs
#   C  categories the G1 category overlap
#   T  topics     shared specific topics weighted by specificity — a topic in
#                 2 / 3 / 4 parents weighs 1 / ⅔ / ⅓ — summed and saturated at
#                 TOPIC_SATURATION
#   E  RELATES_TO: (G + C + T) / 3; causal links: G — a causal link joins two
#      different subjects by design, so shared categories and topics are no
#      evidence of its strength (its mechanism is judged in the tier)
GRADED_AGREEMENT = True        # False reproduces the two-level v4.1 scores
PIPELINE_VERSION_GRADED = "4.3"
STRENGTH_BAND = {"strong": (5 / 6, 1.0), "standard": (4 / 6, 5 / 6)}
TOPIC_SATURATION = 2.0


def _configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    for noisy in ("numba", "umap", "pynndescent"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def pair_key(a: str, b: str) -> str:
    """Unordered pair id: the two concept_ids in sorted order."""
    lo, hi = sorted((a, b))
    return f"{lo}|{hi}"


def _year(row: dict) -> int | None:
    y = str(row.get("year") or "")[:4]
    return int(y) if y.isdigit() else None


def _load_parents() -> tuple[list[dict], dict[str, dict], dict[str, str]]:
    """(parents, children by id, point_id -> child id) from the v4 nodes
    artifact once v4.2 built it (the same 66 parents; its new children name
    the bridge children of the formerly childless parents), else from
    v3_nodes.json."""
    name = (NODES_ARTIFACT_V42 if (OUT_DIR / NODES_ARTIFACT_V42).exists()
            else NODES_ARTIFACT)
    nodes = read_json(name)["nodes"]
    parents = [n for n in nodes if n.get("granularity") != "child"]
    children = {n["concept_id"]: n for n in nodes
                if n.get("granularity") == "child"}
    child_of_point = {p: cid for cid, n in children.items()
                      for p in n["member_point_ids"]}
    return parents, children, child_of_point


def _v33_links() -> list[dict]:
    return read_json(V33_LINKS)["edges"]


# --------------------------------------------------------------------------- #
# Parent-node property overlap (user addition 2026-10-18: "additionally
# consider parent node properties") — evidence next to the HDBSCAN geometry
# --------------------------------------------------------------------------- #
OVERLAP_MAX = 10                          # listed items per overlap field
_KEYPHRASE_MIN_CHARS = 5                  # drops c-TF-IDF fragments ("zur", "oder")


def _member_profiles(parents: list[dict], cache) -> dict[str, dict[str, Counter]]:
    """Per parent: Counter of member-file series ids and authors (cache rows)."""
    p2i = index_by_point_id(cache)
    out = {}
    for n in parents:
        rows = [cache.rows[p2i[p]] for p in n["member_point_ids"] if p in p2i]
        out[n["concept_id"]] = {
            "series": Counter(r["series_id"] for r in rows if r.get("series_id")),
            "authors": Counter(" ".join(r["author"].split()) for r in rows
                               if (r.get("author") or "").strip()),
        }
    return out


def _ranked_shared(a: list, ca: list | None, b: list, cb: list | None) -> list[str]:
    """Items in both lists, ranked by the smaller of their two counts (list
    position when there are no counts), then alphabetically."""
    wa = {x: (ca[i] if ca else len(a) - i) for i, x in enumerate(a)}
    wb = {x: (cb[i] if cb else len(b) - i) for i, x in enumerate(b)}
    shared = set(wa) & set(wb)
    return sorted(shared, key=lambda x: (-min(wa[x], wb[x]), x))[:OVERLAP_MAX]


def node_overlap(na: dict, nb: dict, profiles: dict) -> dict:
    """Shared parent-node properties of two parents (Ontology_v4.md §4.7)."""
    pa, pb = profiles[na["concept_id"]], profiles[nb["concept_id"]]

    def shared_counter(key: str) -> list[str]:
        common = set(pa[key]) & set(pb[key])
        return [f"{x} ({pa[key][x]}/{pb[key][x]})" for x in sorted(
            common, key=lambda x: (-min(pa[key][x], pb[key][x]), x))][:OVERLAP_MAX]

    kp = [k for k in na.get("top_keyphrases") or [] if len(k) >= _KEYPHRASE_MIN_CHARS]
    kq = [k for k in nb.get("top_keyphrases") or [] if len(k) >= _KEYPHRASE_MIN_CHARS]
    tl = _timeline(na, nb)
    return {
        "shared_series": shared_counter("series"),
        "shared_authors": shared_counter("authors"),
        "shared_persons": _ranked_shared(na.get("persons") or [], na.get("person_counts"),
                                         nb.get("persons") or [], nb.get("person_counts")),
        "shared_topics": _ranked_shared(na.get("topics_normalized") or [], None,
                                        nb.get("topics_normalized") or [], None),
        "shared_keyphrases": _ranked_shared(kp, None, kq, None),
        "shared_categories": _ranked_shared(na.get("source_categories") or [],
                                            na.get("category_counts"),
                                            nb.get("source_categories") or [],
                                            nb.get("category_counts")),
        "decade_overlap": tl["decade_overlap"],
        "years": [f"{na.get('year_min')}–{na.get('year_max')}",
                  f"{nb.get('year_min')}–{nb.get('year_max')}"],
    }


# --------------------------------------------------------------------------- #
# v4.1 — timeline order and strict node-property gates
# --------------------------------------------------------------------------- #
def timeline_year(node: dict) -> tuple[float, float]:
    """(interpolated median year, weighted mean year) of a parent's member
    decade histogram — its position on the corpus timeline."""
    hist = sorted((d, c) for d, c in zip(node.get("decades") or [],
                                         node.get("decade_counts") or []) if c)
    total = sum(c for _, c in hist)
    if not total:
        return (float("inf"), float("inf"))
    half, cum, median = total / 2, 0, float(hist[-1][0])
    for d, c in hist:
        if cum + c >= half:
            median = d + (half - cum) / c * 10
            break
        cum += c
    mean = sum((d + 5) * c for d, c in hist) / total
    return (round(median, 1), round(mean, 1))


def timeline_order(a: dict, b: dict) -> tuple[dict, dict]:
    """(earlier, later) of two parents by (median, mean, concept_id)."""
    ka = timeline_year(a) + (a["concept_id"],)
    kb = timeline_year(b) + (b["concept_id"],)
    return (a, b) if ka <= kb else (b, a)


def _category_profile(node: dict) -> Counter:
    total = sum(node.get("category_counts") or []) or 1
    prof = Counter()
    for c, k in zip(node.get("source_categories") or [],
                    node.get("category_counts") or []):
        prof[CATEGORY_SYNONYMS.get(c, c)] += k / total
    return prof


def category_overlap(a: dict, b: dict) -> float:
    pa, pb = _category_profile(a), _category_profile(b)
    return round(sum(min(pa[c], pb[c]) for c in set(pa) & set(pb)), 4)


def node_topics(node: dict) -> set[str]:
    return set(node.get("topics_normalized") or []) | {
        t.strip().lower() for s in node.get("representative_topics") or []
        for t in s.replace(";", ",").split(",") if t.strip()}


def topic_df(parents: list[dict]) -> Counter:
    return Counter(t for n in parents for t in node_topics(n))


def strict_gate(a: dict, b: dict, df: Counter) -> dict:
    """G1 / G2 of the v4.1 strict round for one parent pair."""
    shared = node_topics(a) & node_topics(b)
    specific = sorted(t for t in shared if df[t] <= GATE_TOPIC_DF_MAX)
    cat = category_overlap(a, b)
    return {
        "category_overlap": cat,
        "shared_specific_topics": specific,
        "shared_generic_topics": sorted(shared - set(specific)),
        "gate_categories": cat >= GATE_CATEGORY_MIN,
        "gate_topics": len(specific) >= GATE_SPECIFIC_TOPICS_MIN,
    }


# --------------------------------------------------------------------------- #
# Stage L1 — HDBSCAN evidence
# --------------------------------------------------------------------------- #
def parent_member_matrix(parents: list[dict], p2i: dict, W: np.ndarray
                         ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(cache rows, owning parent index, whitened vectors): one point per
    parent-member file (the parents partition their members)."""
    rows, owner = [], []
    for k, n in enumerate(parents):
        for p in n["member_point_ids"]:
            if p in p2i:
                rows.append(p2i[p])
                owner.append(k)
    rows_arr = np.array(rows)
    return rows_arr, np.array(owner), W[rows_arr]


def hdbscan_runs(X: np.ndarray):
    """The 6 L1 runs: yields (seed, mcs, ms, labels, validity) in run order."""
    for seed in RUN_SEEDS:
        reduced = _umap_reduce(X, seed=seed)
        for mcs, ms in RUN_CONFIGS:
            labels, validity = cluster_hdbscan(reduced, mcs, ms)
            yield seed, mcs, ms, labels, validity


def run_evidence() -> dict:
    _configure_logging()
    parents, children, child_of_point = _load_parents()
    cache = load_cache("description_v2")
    p2i = index_by_point_id(cache)
    W = apply_whitening(cache.emb)

    rows_arr, owner_arr, X = parent_member_matrix(parents, p2i, W)
    owner = owner_arr.tolist()
    ids = [n["concept_id"] for n in parents]
    logger.info("L1: %d parent-member files over %d parents", len(rows_arr),
                len(ids))

    runs = []
    # per pair: per-run co-clustered member counts, per-file run counts
    co_counts: dict[tuple[int, int], list[int]] = defaultdict(
        lambda: [0] * (len(RUN_SEEDS) * len(RUN_CONFIGS)))
    file_runs: dict[tuple[int, int], Counter] = defaultdict(Counter)
    for r, (seed, mcs, ms, labels, validity) in enumerate(hdbscan_runs(X)):
        clusters: dict[int, list[int]] = defaultdict(list)
        for i, lab in enumerate(labels):
            if lab >= 0:
                clusters[int(lab)].append(i)
        purity = []
        for members in clusters.values():
            present = Counter(int(owner_arr[i]) for i in members)
            purity.append(max(present.values()) / len(members))
            for i in members:
                a = int(owner_arr[i])
                for b in present:
                    if b == a:
                        continue
                    key = (min(a, b), max(a, b))
                    co_counts[key][r] += 1
                    file_runs[key][i] += 1
        runs.append({
            "run": r, "umap_seed": seed, "min_cluster_size": mcs,
            "min_samples": ms, "n_clusters": len(clusters),
            "noise_fraction": round(float((labels < 0).mean()), 4),
            "mean_parent_purity": round(float(np.mean(purity)), 4),
            "relative_validity": round(validity, 4),
        })
        logger.info("run %d (seed %d, mcs %d, ms %d): %d clusters, noise "
                    "%.3f, mean parent purity %.3f", r, seed, mcs, ms,
                    len(clusters), runs[-1]["noise_fraction"],
                    runs[-1]["mean_parent_purity"])

    sizes = Counter(owner)
    pairs = {}
    for (a, b), counts in co_counts.items():
        runs_supported = sum(1 for c in counts if c >= SUPPORT_MIN_MEMBERS)
        mean_co = sum(counts) / len(counts)
        sides = {a: [], b: []}
        for i, nr in file_runs[(a, b)].items():
            sides[int(owner_arr[i])].append((i, nr))

        def side(k: int) -> dict:
            files = []
            for i, nr in sorted(sides[k], key=lambda t: (-t[1], t[0])):
                row = cache.rows[int(rows_arr[i])]
                files.append({
                    "filepath": row["filepath"], "title": row.get("title"),
                    "year": _year(row), "author": row.get("author"),
                    "child": child_of_point.get(row["point_id"],
                                                f"{ids[k]}::noise"),
                    "runs": nr,
                })
            bridge = [f for f in files if f["runs"] >= BRIDGE_MIN_RUNS] or files
            years = [f["year"] for f in bridge if f["year"]]
            return {
                "concept_id": ids[k],
                "files": files,
                "bridge_children": dict(Counter(f["child"] for f in bridge)
                                        .most_common()),
                "bridge_median_year": (int(statistics.median(years))
                                       if years else None),
            }

        sa, sb = side(a), side(b)
        lo, hi = sorted((sa, sb), key=lambda s: s["concept_id"])
        lag = (hi["bridge_median_year"] - lo["bridge_median_year"]
               if lo["bridge_median_year"] and hi["bridge_median_year"]
               else None)
        pairs[pair_key(ids[a], ids[b])] = {
            "a": lo["concept_id"], "b": hi["concept_id"],
            "co_members_per_run": counts,
            "runs_supported": runs_supported,
            "co_members_mean": round(mean_co, 2),
            "co_frac": round(mean_co / (sizes[a] + sizes[b]), 4),
            "supported": runs_supported >= SUPPORT_MIN_RUNS,
            "side_a": lo, "side_b": hi,
            "bridge_lag_years": lag,
        }

    supported = sorted(k for k, v in pairs.items() if v["supported"])
    touched = {x for k in supported for x in k.split("|")}
    payload = {
        "generated_at": _utcnow(),
        "pipeline_version": PIPELINE_VERSION,
        "stage": "L1-evidence",
        "space": "whitened jina-v3 description_v2 (C1 space)",
        "corpus_hash": cache.corpus_hash,
        "params": {
            "umap": {"n_components": UMAP_N_COMPONENTS,
                     "n_neighbors": UMAP_N_NEIGHBORS,
                     "min_dist": UMAP_MIN_DIST, "metric": UMAP_METRIC,
                     "seeds": list(RUN_SEEDS)},
            "hdbscan": {"selection": "leaf",
                        "configs": [list(c) for c in RUN_CONFIGS]},
            "support_rule": (f">= {SUPPORT_MIN_MEMBERS} co-clustered members "
                             f"in >= {SUPPORT_MIN_RUNS} of "
                             f"{len(runs)} runs"),
            "bridge_file_rule": (f"co-clustered in >= {BRIDGE_MIN_RUNS} runs "
                                 "(all co-clustered files when none is)"),
        },
        "n_points": len(rows_arr),
        "n_parents": len(ids),
        "runs": runs,
        "n_pairs_coclustered": len(pairs),
        "n_pairs_supported": len(supported),
        "n_parents_supported": len(touched),
        "parents_unsupported": sorted(set(ids) - touched),
        "supported_pairs": supported,
        "pairs": dict(sorted(pairs.items())),
    }
    path = write_json(EVIDENCE_ARTIFACT, payload)
    logger.info("Wrote %s: %d co-clustered pairs, %d supported, %d/%d parents",
                path, len(pairs), len(supported), len(touched), len(ids))
    return payload


# --------------------------------------------------------------------------- #
# Stage L2 — review packets
# --------------------------------------------------------------------------- #
def _empty_evidence(a: str, b: str) -> dict:
    lo, hi = sorted((a, b))
    blank = {"files": [], "bridge_children": {}, "bridge_median_year": None}
    return {"a": lo, "b": hi, "co_members_per_run": [0] * 6,
            "runs_supported": 0, "co_members_mean": 0.0, "co_frac": 0.0,
            "supported": False, "side_a": {"concept_id": lo, **blank},
            "side_b": {"concept_id": hi, **blank}, "bridge_lag_years": None}


def _review_pairs() -> list[dict]:
    """Review order: the 18 existing links (blind), then HDBSCAN-supported
    pairs by co_frac, then Claude's definition-first nominations."""
    ev = read_json(EVIDENCE_ARTIFACT)
    out, seen = [], set()
    for k, e in enumerate(_v33_links(), 1):
        key = pair_key(e["source"], e["target"])
        out.append({"id": f"E{k:02d}", "key": key, "existing": True})
        seen.add(key)
    for key in sorted(ev["supported_pairs"],
                      key=lambda k: (-ev["pairs"][k]["co_frac"], k)):
        if key not in seen:
            out.append({"id": f"H{len(out) + 1:03d}", "key": key,
                        "existing": False})
            seen.add(key)
    dpath = OUT_DIR / DEFINITION_PAIRS
    if dpath.exists():
        for k, (a, b) in enumerate(read_json(DEFINITION_PAIRS)["pairs"], 1):
            key = pair_key(a, b)
            if key not in seen:
                out.append({"id": f"D{k:02d}", "key": key, "existing": False})
                seen.add(key)
    else:
        logger.warning("%s missing — packets hold existing + supported pairs "
                       "only", DEFINITION_PAIRS)
    return out


def _parent_dossier(parents: list[dict], children: dict[str, dict]) -> str:
    lines = ["# Parent dossier (v3.4 parents, for the v4 link review)", ""]
    for n in sorted(parents, key=lambda x: x["concept_id"]):
        kids = sorted((children[c] for c in n.get("child_theme_ids") or []),
                      key=lambda c: -c["member_count"])
        lines += [
            f"## {n['concept_id']}",
            f"- concept: {n['concept']}  |  DE: {n.get('concept_de') or 'n/a'}",
            f"- definition: {n['definition']}",
            f"- alternatives: {', '.join((n.get('alternatives') or [])[:3])}",
            f"- keyphrases: {', '.join((n.get('top_keyphrases') or [])[:8])}",
            f"- members: {n['member_count']}  |  years {n.get('year_min')}–"
            f"{n.get('year_max')}  |  categories: "
            f"{', '.join((n.get('source_categories') or [])[:5])}",
            "- children: " + ("; ".join(f"{c['concept']} ({c['member_count']})"
                                         for c in kids) or "none (leaf)"),
            "- representative titles: " + " · ".join(
                t[:90] for t in (n.get("representative_titles") or [])[:4]),
            "",
        ]
    return "\n".join(lines)


def _side_lines(side: dict, children: dict[str, dict], descr: dict) -> list[str]:
    out = []
    for f in side["files"][:PACKET_FILES_MAX]:
        child = children.get(f["child"], {}).get("concept", "noise")
        out.append(f"    - [{f['year']}] {(f['title'] or '')[:75]} "
                   f"({f['runs']}/6; {child}) — "
                   f"{descr.get(f['filepath'], '')[:120]}")
    return out


def run_packets() -> dict:
    _configure_logging()
    parents, children, _ = _load_parents()
    by_id = {n["concept_id"]: n for n in parents}
    ev = read_json(EVIDENCE_ARTIFACT)
    cache = load_cache("description_v2")
    profiles = _member_profiles(parents, cache)
    descr = {r["filepath"]: (r.get("description") or "").replace("\n", " ")
             for r in cache.rows}
    review = _review_pairs()
    rdir = OUT_DIR / REVIEW_DIR
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / "parents.md").write_text(_parent_dossier(parents, children),
                                     encoding="utf-8")
    packets = []
    for p0 in range(0, len(review), PACKET_SIZE):
        chunk = review[p0:p0 + PACKET_SIZE]
        no = p0 // PACKET_SIZE + 1
        lines = [f"# Review packet {no:02d}", "",
                 "Parents: see parents.md. Verdict per pair -> "
                 f"judgments/packet_{no:02d}.json", ""]
        for item in chunk:
            a, b = item["key"].split("|")
            e = ev["pairs"].get(item["key"]) or _empty_evidence(a, b)
            tag = "EXISTING LINK (relation withheld)" if item["existing"] else "candidate"
            ov = node_overlap(by_id[a], by_id[b], profiles)
            lines += [
                f"## {item['id']}  {a}  ↔  {b}   [{tag}]",
                f"- node properties: years {ov['years'][0]} | {ov['years'][1]}; "
                f"decade_overlap {ov['decade_overlap']}; shared categories "
                f"{ov['shared_categories']}; shared series {ov['shared_series']}",
                f"  shared authors {ov['shared_authors']}; shared persons "
                f"{ov['shared_persons']}",
                f"  shared topics {ov['shared_topics']}; shared keyphrases "
                f"{ov['shared_keyphrases']}",
                f"- HDBSCAN: supported {e['runs_supported']}/6 runs "
                f"(co-clustered members per run {e['co_members_per_run']}), "
                f"mean {e['co_members_mean']}, co_frac {e['co_frac']}",
                f"- bridge chronology: {a} median {e['side_a']['bridge_median_year']}"
                f" | {b} median {e['side_b']['bridge_median_year']}"
                f" | lag (b − a) {e['bridge_lag_years']}",
                f"- bridge children {a}: " + ", ".join(
                    f"{children.get(c, {}).get('concept', 'noise')} ({k})"
                    for c, k in e["side_a"]["bridge_children"].items()),
                f"- bridge children {b}: " + ", ".join(
                    f"{children.get(c, {}).get('concept', 'noise')} ({k})"
                    for c, k in e["side_b"]["bridge_children"].items()),
                f"  files of {a}:",
                *_side_lines(e["side_a"], children, descr),
                f"  files of {b}:",
                *_side_lines(e["side_b"], children, descr),
                "",
            ]
        name = f"packet_{no:02d}.md"
        (rdir / name).write_text("\n".join(lines), encoding="utf-8")
        packets.append({"packet": name,
                        "pairs": [{"id": i["id"], "key": i["key"],
                                   "existing": i["existing"]} for i in chunk]})
    index = {"generated_at": _utcnow(), "pipeline_version": PIPELINE_VERSION,
             "n_pairs": len(review),
             "n_existing": sum(1 for i in review if i["existing"]),
             "packets": packets}
    write_json(f"{REVIEW_DIR}/index.json", index)
    logger.info("Wrote %d packets (%d pairs) + parents.md under %s",
                len(packets), len(review), rdir)
    return index


# --------------------------------------------------------------------------- #
# Stage L4 — v4.1 strict review material
# --------------------------------------------------------------------------- #
def _round1_links(judgments: list[dict]) -> list[dict]:
    return [j for j in judgments if j["verdict"] != "NONE"]


def topic_specificity(df_t: int) -> float:
    """Weight of a shared specific topic: 1 in 2 parents, ⅓ in GATE_TOPIC_DF_MAX."""
    return (GATE_TOPIC_DF_MAX + 1 - df_t) / (GATE_TOPIC_DF_MAX - 1)


def graded_strength(relation: str, tier: str, runs: int, co_frac: float,
                    category: float, topics: list[str], df: Counter,
                    supported_fracs: list[float]) -> dict:
    """v4.3: the link's evidence components and its graded agreement_score."""
    n_runs = len(RUN_SEEDS) * len(RUN_CONFIGS)
    rank = (bisect.bisect_right(supported_fracs, co_frac) / len(supported_fracs)
            if co_frac > 0 and supported_fracs else 0.0)
    g = (runs / n_runs + rank) / 2
    t = min(1.0, sum(topic_specificity(df[x]) for x in topics)
            / TOPIC_SATURATION)
    related = relation == RELATED
    e = (g + category + t) / 3 if related else g
    lo, hi = STRENGTH_BAND[tier]
    return {
        "agreement_score": round(lo + (hi - lo) * e, 4),
        "strength_evidence": round(e, 4),
        "strength_evidence_basis": ("geometry+categories+topics" if related
                                    else "geometry"),
        "evidence_geometry": round(g, 4),
        "evidence_categories": round(category, 4),
        "evidence_topics": round(t, 4),
        "agreement_tier_top": STRENGTH_SCORE[tier],
    }


def run_strict() -> dict:
    """Timeline order of every round-1 link and the RELATES_TO gates, as
    review material for Claude's strict round (no LLM)."""
    _configure_logging()
    parents, _, _ = _load_parents()
    nodes = {n["concept_id"]: n for n in parents}
    df = topic_df(parents)
    rows = []
    for j in _round1_links(_load_judgments()):
        a, b = nodes[j["a"]], nodes[j["b"]]
        early, late = timeline_order(a, b)
        g = strict_gate(a, b, df)
        row = {
            "id": j["id"], "pair": pair_key(j["a"], j["b"]),
            "relation": j["verdict"], "strength_round1": j["strength"],
            "earlier": early["concept_id"], "later": late["concept_id"],
            "earlier_year": timeline_year(early),
            "later_year": timeline_year(late), **g,
        }
        if j["verdict"] in CAUSAL_RELATIONS:
            row["causal_source"], row["causal_target"] = j["source"], j["target"]
            row["timeline_ok"] = j["source"] == early["concept_id"]
        else:
            row["gates_pass"] = g["gate_categories"] and g["gate_topics"]
        rows.append(row)
    write_json(STRICT_METRICS, {
        "generated_at": _utcnow(), "pipeline_version": PIPELINE_VERSION_STRICT,
        "params": {"timeline": "interpolated median year of decades / "
                               "decade_counts; ties: weighted mean, concept_id",
                   "gate_category_min": GATE_CATEGORY_MIN,
                   "gate_topic_df_max": GATE_TOPIC_DF_MAX,
                   "gate_specific_topics_min": GATE_SPECIFIC_TOPICS_MIN,
                   "category_synonyms": CATEGORY_SYNONYMS},
        "links": rows})
    lines = ["# v4.1 strict review — timeline order and node-property gates", "",
             f"Gates for RELATES_TO: category overlap ≥ {GATE_CATEGORY_MIN}; "
             f"≥ {GATE_SPECIFIC_TOPICS_MIN} shared topic(s) found in ≤ "
             f"{GATE_TOPIC_DF_MAX} of the 66 parents. Every link must point "
             "from the earlier to the later parent.", "",
             "| id | relation | earlier (median, mean) | later (median, mean) | "
             "categories | specific topics | verdict input |",
             "|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (r["relation"] == RELATED, r["id"])):
        flag = (("timeline OK" if r["timeline_ok"] else "AGAINST TIMELINE")
                if "timeline_ok" in r else
                ("gates pass" if r["gates_pass"] else "gates FAIL"))
        lines.append(
            f"| {r['id']} | {r['relation']} | {r['earlier']} {r['earlier_year']} "
            f"| {r['later']} {r['later_year']} | {r['category_overlap']:.2f} | "
            f"{', '.join(r['shared_specific_topics'][:6]) or '—'} | {flag} |")
    (OUT_DIR / REVIEW_DIR / "strict_review.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")
    n_rel = [r for r in rows if r["relation"] == RELATED]
    logger.info("strict: %d links; RELATES_TO gates pass %d/%d; causal against "
                "the timeline: %s", len(rows),
                sum(r["gates_pass"] for r in n_rel), len(n_rel),
                [r["id"] for r in rows if r.get("timeline_ok") is False])
    return {"links": rows}


def _load_strict() -> dict[str, dict] | None:
    path = OUT_DIR / STRICT_JUDGMENTS
    if not path.exists():
        return None
    return {pair_key(j["a"], j["b"]): j
            for j in json.loads(path.read_text(encoding="utf-8"))["judgments"]}


# --------------------------------------------------------------------------- #
# Stage L3 — assemble
# --------------------------------------------------------------------------- #
def _load_judgments() -> list[dict]:
    jdir = OUT_DIR / JUDGMENTS_DIR
    out = []
    for path in sorted(jdir.glob("packet_*.json")):
        for j in json.loads(path.read_text(encoding="utf-8"))["judgments"]:
            out.append({**j, "_file": path.name})
    return out


def _validate(judgments: list[dict], review: dict[str, dict],
              parent_ids: set[str]) -> list[str]:
    errors = []
    seen = set()
    for j in judgments:
        where = f"{j['_file']}:{j.get('id')}"
        a, b = j.get("a"), j.get("b")
        key = pair_key(a, b) if a and b else None
        if key not in review:
            errors.append(f"{where}: pair {a}|{b} was not in the review")
            continue
        if review[key]["id"] != j.get("id"):
            errors.append(f"{where}: id does not match the packet ({review[key]['id']})")
        if key in seen:
            errors.append(f"{where}: pair judged twice")
        seen.add(key)
        v = j.get("verdict")
        if v not in VERDICTS:
            errors.append(f"{where}: verdict {v!r}")
            continue
        if not (j.get("rationale") or "").strip():
            errors.append(f"{where}: rationale missing")
        if v == "NONE":
            continue
        if a not in parent_ids or b not in parent_ids:
            errors.append(f"{where}: links join parents only")
        if not review[key]["existing"] and v != RELATED:
            errors.append(f"{where}: new pairs may only be RELATES_TO / NONE")
        if j.get("strength") not in STRENGTH_SCORE:
            errors.append(f"{where}: strength {j.get('strength')!r}")
        if j.get("basis") not in BASES:
            errors.append(f"{where}: basis {j.get('basis')!r}")
        if v in CAUSAL_RELATIONS and {j.get("source"), j.get("target")} != {a, b}:
            errors.append(f"{where}: source/target must be the pair's own ids")
    missing = sorted(set(review) - seen)
    if missing:
        errors.append(f"{len(missing)} reviewed pairs have no verdict: "
                      + ", ".join(review[k]["id"] for k in missing[:20]))
    related_deg = Counter()
    for j in judgments:
        if j.get("verdict") == RELATED:
            related_deg[j["a"]] += 1
            related_deg[j["b"]] += 1
    for cid, d in related_deg.items():
        if d > MAX_RELATED_PER_PARENT:
            errors.append(f"{cid}: {d} RELATES_TO links > cap "
                          f"{MAX_RELATED_PER_PARENT}")
    return errors


def _review_verdict(j: dict, old: dict | None) -> str:
    if old is None:
        return "new"
    v = j["verdict"]
    if v == "NONE":
        return "dropped"
    if v == RELATED:
        return "converted"
    if (j["source"], j["target"]) != (old["source"], old["target"]):
        return "reversed"
    return "kept" if v == old["relation"] else "retyped"


def run_assemble() -> dict:
    _configure_logging()
    parents, children, _ = _load_parents()
    nodes = {n["concept_id"]: n for n in parents}
    profiles = _member_profiles(parents, load_cache("description_v2"))
    ev = read_json(EVIDENCE_ARTIFACT)
    index = read_json(f"{REVIEW_DIR}/index.json")
    review = {p["key"]: p for pk in index["packets"] for p in pk["pairs"]}
    judgments = _load_judgments()
    errors = _validate(judgments, review, set(nodes))
    if errors:
        for e in errors:
            logger.error(e)
        raise SystemExit(f"assemble: {len(errors)} validation error(s)")
    old_by_key = {pair_key(e["source"], e["target"]): e for e in _v33_links()}
    strict = _load_strict()
    df = topic_df(parents)
    graded = strict is not None and GRADED_AGREEMENT
    supported_fracs = sorted(p["co_frac"] for p in ev["pairs"].values()
                             if p["supported"])
    if strict is not None:
        links = {pair_key(j["a"], j["b"]): j for j in _round1_links(judgments)}
        errors = [f"strict: no verdict for {links[k]['id']}"
                  for k in sorted(set(links) - set(strict))]
        errors += [f"strict: {j.get('id')} is not a round-1 link"
                   for k, j in strict.items() if k not in links]
        for k, sj in strict.items():
            if sj.get("verdict") not in STRICT_VERDICTS:
                errors.append(f"strict: {sj.get('id')}: verdict {sj.get('verdict')!r}")
            elif sj["verdict"] == "keep" and sj.get("strength") not in STRENGTH_SCORE:
                errors.append(f"strict: {sj.get('id')}: strength {sj.get('strength')!r}")
            if not (sj.get("rationale") or "").strip():
                errors.append(f"strict: {sj.get('id')}: rationale missing")
        if errors:
            for e in errors:
                logger.error(e)
            raise SystemExit(f"assemble: {len(errors)} strict-round error(s)")

    edges, rejected, existing_rows = [], [], []
    for j in judgments:
        key = pair_key(j["a"], j["b"])
        old = old_by_key.get(key)
        verdict = _review_verdict(j, old)
        e = ev["pairs"].get(key) or _empty_evidence(j["a"], j["b"])
        sj = strict.get(key) if strict is not None else None
        if j["verdict"] == RELATED:
            src, tgt = sorted((j["a"], j["b"]))
            if strict is not None:          # v4.1: from the earlier parent
                early, late = timeline_order(nodes[j["a"]], nodes[j["b"]])
                src, tgt = early["concept_id"], late["concept_id"]
        elif j["verdict"] in CAUSAL_RELATIONS:
            src, tgt = j["source"], j["target"]
        else:
            src = tgt = None
        if src is not None and sj is not None and sj["verdict"] == "drop":
            rejected.append({"id": j["id"], "pair": key, "stage": "strict",
                             "existing": old is not None,
                             "relation_round1": j["verdict"],
                             "hdbscan_runs": e["runs_supported"],
                             "rationale": sj["rationale"]})
            if old is not None:
                existing_rows.append({
                    "id": j["id"], "pair": key,
                    "v33": f"{old['source']} -{old['relation']}-> {old['target']}",
                    "v33_agreement": old.get("agreement_score"),
                    "v4": f"{src} -{j['verdict']}-> {tgt}", "v4_1": "NONE",
                    "verdict": "dropped (v4.1)", "strength": None,
                    "hdbscan_runs": e["runs_supported"],
                    "rationale": sj["rationale"]})
            continue
        if old is not None:
            existing_rows.append({
                "id": j["id"], "pair": key,
                "v33": f"{old['source']} -{old['relation']}-> {old['target']}",
                "v33_agreement": old.get("agreement_score"),
                "v4": (f"{src} -{j['verdict']}-> {tgt}" if src else "NONE"),
                "verdict": verdict, "strength": j.get("strength"),
                "hdbscan_runs": e["runs_supported"],
                "rationale": j["rationale"],
            })
        if src is None:
            rejected.append({"id": j["id"], "pair": key,
                             "existing": old is not None,
                             "hdbscan_runs": e["runs_supported"],
                             "rationale": j["rationale"]})
            continue
        side = {e["side_a"]["concept_id"]: e["side_a"],
                e["side_b"]["concept_id"]: e["side_b"]}
        bridge_children = sorted(
            c for s in (side[src], side[tgt]) for c in s["bridge_children"]
            if c in children)
        bridge_files = [f["filepath"] for s in (side[src], side[tgt])
                        for f in s["files"][:BRIDGE_FILES_MAX]]
        ys, yt = side[src]["bridge_median_year"], side[tgt]["bridge_median_year"]
        ov = node_overlap(nodes[src], nodes[tgt], profiles)
        strength = sj["strength"] if sj is not None else j["strength"]
        edge = {
            "pair_id": key, "source": src, "target": tgt,
            "relation": j["verdict"],
            "agreement_score": STRENGTH_SCORE[strength],
            "edge_strength": strength,
            "judged_by": JUDGE,
            "review_verdict": verdict,
            "rationale": j["rationale"].strip(),
            "basis": j["basis"],
            "symmetric": j["verdict"] == RELATED and strict is None,
            "hdbscan_runs": e["runs_supported"],
            "hdbscan_co_members": e["co_members_mean"],
            "hdbscan_co_frac": e["co_frac"],
            "bridge_children": bridge_children,
            "bridge_files": bridge_files,
            "bridge_year_source": ys,
            "bridge_year_target": yt,
            "bridge_lag_years": (yt - ys) if ys and yt else None,
            **{k: ov[k] for k in ("shared_series", "shared_authors",
                                  "shared_persons", "shared_topics",
                                  "shared_categories")},
            **_timeline(nodes.get(src), nodes.get(tgt)),
        }
        if strict is not None:
            g = strict_gate(nodes[src], nodes[tgt], df)
            ys_t, yt_t = timeline_year(nodes[src]), timeline_year(nodes[tgt])
            edge.update({
                "timeline_directed": True,
                "timeline_source_year": ys_t[0],
                "timeline_target_year": yt_t[0],
                "timeline_lag_years": round(yt_t[0] - ys_t[0], 1),
                "category_overlap": g["category_overlap"],
                "shared_specific_topics": g["shared_specific_topics"][:OVERLAP_MAX],
                "strict_verdict": "kept",
                "strict_rationale": sj["rationale"].strip(),
            })
            if graded:
                edge.update(graded_strength(
                    j["verdict"], strength, e["runs_supported"],
                    e["co_frac"], g["category_overlap"],
                    g["shared_specific_topics"], df, supported_fracs))
        if old is not None:
            edge.update({
                "llm_agreement_score": old.get("agreement_score"),
                "judges": old.get("judges"),
                "judge_agreements": old.get("judge_agreements"),
                "judge_relations": old.get("judge_relations"),
            })
            if verdict in ("kept", "retyped"):
                edge.update({"granger_p": old.get("granger_p"),
                             "corroborated": old.get("corroborated")})
        edges.append(edge)

    if strict is not None:
        errors = []
        for e in edges:
            early, _late = timeline_order(nodes[e["source"]], nodes[e["target"]])
            if early["concept_id"] != e["source"]:
                errors.append(f"strict: {e['pair_id']} points against the timeline")
            if e["relation"] == RELATED:
                g = strict_gate(nodes[e["source"]], nodes[e["target"]], df)
                if not (g["gate_categories"] and g["gate_topics"]):
                    errors.append(f"strict: {e['pair_id']} kept but fails the gates")
        if errors:
            for e in errors:
                logger.error(e)
            raise SystemExit(f"assemble: {len(errors)} strict-round error(s)")

    causal = [e for e in edges if e["relation"] in CAUSAL_RELATIONS]
    kept_causal, dropped_cyclic = _acyclic(causal)
    related = [e for e in edges if e["relation"] == RELATED]
    edges = sorted(kept_causal + related,
                   key=lambda e: (e["relation"] == RELATED, e["source"], e["target"]))

    degree = Counter()
    for e in related:
        degree[e["source"]] += 1
        degree[e["target"]] += 1
    touched = {e["source"] for e in edges} | {e["target"] for e in edges}
    rel_hist = dict(Counter(e["relation"] for e in edges))
    version = (PIPELINE_VERSION_GRADED if graded else
               PIPELINE_VERSION_STRICT if strict is not None else PIPELINE_VERSION)
    payload = {
        "generated_at": _utcnow(),
        "pipeline_version": version,
        "params": {
            "judged_by": JUDGE,
            "strength_score": STRENGTH_SCORE,
            "agreement_grading": ({
                "bands": STRENGTH_BAND,
                "agreement": "band low + (band high - band low) * E",
                "evidence_relates_to": "E = (G + C + T) / 3",
                "evidence_causal": "E = G",
                "geometry": ("G = (HDBSCAN support runs / 6 + rank of the "
                             "co-clustered share among the HDBSCAN-supported "
                             "pairs) / 2"),
                "categories": "C = G1 category overlap",
                "topics": (f"T = min(1, sum of specificity weights / "
                           f"{TOPIC_SATURATION}); weight = "
                           f"({GATE_TOPIC_DF_MAX} + 1 - df) / "
                           f"({GATE_TOPIC_DF_MAX} - 1)"),
                "n_supported_pairs": len(supported_fracs),
            } if graded else None),
            "evidence": EVIDENCE_ARTIFACT,
            "support_rule": ev["params"]["support_rule"],
            "max_related_per_parent": MAX_RELATED_PER_PARENT,
            "relates_to": ("directed from the earlier to the later parent "
                           "(timeline median), strict node-property gates"
                           if strict is not None else
                           "symmetric, stored once with source < target"),
            "timeline": ("every link points from the earlier to the later "
                         "parent: interpolated median year of the decade "
                         "histogram, ties by weighted mean"
                         if strict is not None else None),
            "strict_gates": ({"category_min": GATE_CATEGORY_MIN,
                              "topic_df_max": GATE_TOPIC_DF_MAX,
                              "specific_topics_min": GATE_SPECIFIC_TOPICS_MIN,
                              "category_synonyms": CATEGORY_SYNONYMS}
                             if strict is not None else None),
            "relation_commitment": list(_RELATION_COMMITMENT),
        },
        "n_input": len(causal) + len(related),
        "n_dropped_cyclic": len(dropped_cyclic),
        "relation_histogram": rel_hist,
        "edge_strength_histogram": dict(Counter(e["edge_strength"] for e in edges)),
        "dropped_cyclic": dropped_cyclic,
        "edges": edges,
    }
    write_json(EDGES_ARTIFACT, payload)
    report = {
        "generated_at": _utcnow(),
        "pipeline_version": version,
        "strict_round": ({"n_round1_links": len(_round1_links(judgments)),
                          "kept": sum(1 for v in strict.values()
                                      if v["verdict"] == "keep"),
                          "dropped": sum(1 for v in strict.values()
                                         if v["verdict"] == "drop")}
                         if strict is not None else None),
        "n_reviewed": len(judgments),
        "n_links": len(edges),
        "relation_histogram": rel_hist,
        "existing_verdicts": dict(Counter(r["verdict"] for r in existing_rows)),
        "existing": existing_rows,
        "relates_to": [{"pair": e["pair_id"], "strength": e["edge_strength"],
                        "agreement_score": e["agreement_score"],
                        "hdbscan_runs": e["hdbscan_runs"],
                        "rationale": e["rationale"]} for e in related],
        "agreement": ({e["pair_id"]: {k: e[k] for k in (
            "relation", "edge_strength", "agreement_score",
            "strength_evidence", "evidence_geometry", "evidence_categories",
            "evidence_topics", "agreement_tier_top")} for e in edges}
            if graded else None),
        "rejected": rejected,
        "parents_touched": len(touched),
        "parents_untouched": sorted(set(nodes) - touched),
        "relates_to_degree": dict(sorted(degree.items())),
        "relates_to_degree_histogram": dict(sorted(Counter(
            degree.get(c, 0) for c in nodes).items())),
    }
    write_json(REPORT_ARTIFACT, report)
    logger.info("Wrote %s: %d links %s; %d parents touched; existing %s",
                EDGES_ARTIFACT, len(edges), rel_hist, len(touched),
                report["existing_verdicts"])
    return payload


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
_STAGES = {
    "evidence": run_evidence,
    "packets": run_packets,
    "strict": run_strict,
    "assemble": run_assemble,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", required=True, choices=sorted(_STAGES),
                    help="run exactly one v4 stage")
    args = ap.parse_args()
    _STAGES[args.stage]()


if __name__ == "__main__":
    main()

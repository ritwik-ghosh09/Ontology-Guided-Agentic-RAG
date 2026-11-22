"""v4.2: sub-themes for the parents that v3 left without children
(Ontology_v4.md §17).

v3 Stage C1 split 59 of the 66 parents into children; 7 got none — 4
leaves (fewer than 12 members, the user's 2026-08-30 threshold) and 3
single themes (no intra-mesh HDBSCAN configuration passed the sane rule).
In the graph these parents had no HAS_SUBTHEME edge. v4.2 (user directive
2026-10-18: "inspect the parent nodes with no has_subtheme children and fix
them") gives each of them children by Claude's own review — no external LLM
call anywhere in this module — grounded in the geometry of the v4 parent
links (Ontology_v4.md §4: the six L1 HDBSCAN runs over all parent-member
files) and in the whitened cosine structure of the parent's members.

Stages (each ``--stage`` writes its own artifacts):

  evidence  K1  per childless parent: its members' co-association over the
                6 L1 HDBSCAN runs, where each run puts each member (whose
                files share its cluster), the whitened cosine matrix and a
                member dossier
                -> out/v4_children/evidence.json, out/v4_children/review.md
  (review)      Claude reads the dossier and writes
                out/v4_children/partitions.json by hand: the children
                (members, EN/DE label, definitions, alternatives, basis,
                rationale) and the members left to the parent alone, each
                with its reason
  assemble  K2  validate the partitions; per child the geometry (cosine
                inside vs to the rest of the parent, silhouette,
                co-association) and per parent a permutation test; the
                Stage C4 NLI gate (local mDeBERTa); Stage C6 property bags,
                C9 family colours and C10 persons
                -> out/v4_nodes.json (v3_nodes.json + the new children; the
                   7 parents' child_theme_ids / n_child_themes /
                   child_mesh_status updated), out/v4_children/report.json

v3_nodes.json is read, never written: DTA-Corpus keeps its v3.4 nodes; the
Ontology_v4 instance loads v4_nodes.json.
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import math
from collections import Counter
from datetime import datetime, timezone

import numpy as np

from .common import (
    OUT_DIR,
    apply_whitening,
    embed_phrases,
    index_by_point_id,
    load_cache,
    read_json,
    write_json,
)

logger = logging.getLogger("complete_children")

PIPELINE_VERSION = "4.2"
NODES_IN = "v3_nodes.json"
NODES_OUT = "v4_nodes.json"
REVIEW_DIR = "v4_children"
EVIDENCE = f"{REVIEW_DIR}/evidence.json"
REVIEW_MD = f"{REVIEW_DIR}/review.md"
PARTITIONS = f"{REVIEW_DIR}/partitions.json"
REPORT = f"{REVIEW_DIR}/report.json"

JUDGE = "claude-opus-5-5"
CHILD_MESH_STATUS = "claude_split"
CLUSTER_METHOD = ("claude-review (L1 HDBSCAN co-association + whitened "
                  "cosine, v4.2)")
CHILD_MIN_MEMBERS = 3          # the smallest v3 child (C1 mcs grid starts at 3)
MAX_CONCEPT_WORDS = 8          # v3 C2 label rule
NOISE_CEILING = 0.40           # v3 C1: at most 40 % of a parent left unassigned
LARGEST_CHILD_SHARE = 0.60     # v3 C1 trivial-split guard — reported only
# "hdbscan+content": the child's members share L1 clusters far more often
# than with the rest of the parent; "content+cosine": the runs do not
# separate it (whole parent in one cluster, or members scattered), the
# split follows the definitions and the whitened cosine structure
BASES = ("hdbscan+content", "content+cosine")
HDBSCAN_SEPARATION_MIN = 0.5   # co-association inside − to the rest of the parent
EXACT_MAX = 200_000            # labelled splits enumerated exactly up to this
PERMUTATIONS = 5000            # Monte Carlo relabelings above it
PERM_SEED = 0
DOSSIER_CHARS = 420


def _configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _year(row: dict) -> int | None:
    y = str(row.get("year") or "")[:4]
    return int(y) if y.isdigit() else None


def _load():
    """(v3 nodes payload, parents, childless parents, cache, p2i, W)."""
    payload = read_json(NODES_IN)
    parents = [n for n in payload["nodes"] if n.get("granularity") != "child"]
    childless = [n for n in parents if not n.get("child_theme_ids")]
    cache = load_cache("description_v2")
    p2i = index_by_point_id(cache)
    return payload, parents, childless, cache, p2i, apply_whitening(cache.emb)


def _members(node: dict, p2i: dict) -> list[str]:
    return [p for p in node["member_point_ids"] if p in p2i]


# --------------------------------------------------------------------------- #
# Stage K1 — evidence + review dossier
# --------------------------------------------------------------------------- #
def run_evidence() -> dict:
    from . import parent_links as pl

    _configure_logging()
    payload, parents, childless, cache, p2i, W = _load()
    meshes = {m["parent_concept_id"]: m
              for m in read_json("child_meshes.json")["meshes"]}
    rows_arr, owner_arr, X = pl.parent_member_matrix(parents, p2i, W)
    ids = [n["concept_id"] for n in parents]
    pos = {cache.rows[int(r)]["point_id"]: i for i, r in enumerate(rows_arr)}
    runs = [labels for *_, labels, _ in pl.hdbscan_runs(X)]
    logger.info("K1: %d childless parents, %d L1 runs over %d files",
                len(childless), len(runs), len(rows_arr))

    out = {}
    for node in childless:
        cid = node["concept_id"]
        pids = _members(node, p2i)
        idx = [pos[p] for p in pids]
        co = np.zeros((len(pids), len(pids)))
        placement = [[] for _ in pids]
        for labels in runs:
            lab = labels[idx]
            co += (lab[:, None] == lab[None, :]) & (lab[:, None] >= 0)
            for i, li in enumerate(lab):
                if li < 0:
                    placement[i].append("noise")
                    continue
                mates = Counter(ids[int(owner_arr[j])]
                                for j in np.where(labels == li)[0])
                placement[i].append(", ".join(
                    f"{o} {c}" for o, c in mates.most_common(2)))
        co /= len(runs)
        V = W[[p2i[p] for p in pids]]
        S = V @ V.T
        members = []
        for i, p in enumerate(pids):
            r = cache.rows[p2i[p]]
            members.append({
                "i": i, "point_id": p, "filepath": r["filepath"],
                "year": _year(r), "author": r.get("author") or "",
                "title": r.get("title") or "", "category": r.get("category"),
                "series_id": r.get("series_id"), "topics": r.get("topics"),
                "description": r.get("description") or "",
                "hdbscan_placement": placement[i],
            })
        mesh = meshes.get(cid, {})
        out[cid] = {
            "concept": node["concept"], "concept_de": node.get("concept_de"),
            "definition": node.get("definition"),
            "v3_status": mesh.get("status"),
            "v3_reason": (mesh.get("config") or {}).get("reason"),
            "n_members": len(pids),
            "members": members,
            "co_association": np.round(co, 3).tolist(),
            "cosine": np.round(S, 3).tolist(),
            "mean_cosine": round(float(S[np.triu_indices(len(pids), 1)]
                                       .mean()), 4),
        }
    evidence = {
        "generated_at": _utcnow(), "pipeline_version": PIPELINE_VERSION,
        "stage": "K1-evidence",
        "space": "whitened jina-v3 description_v2 (C1 space)",
        "runs": "the 6 L1 runs of parent_links (Ontology_v4.md §4)",
        "parents": out,
    }
    write_json(EVIDENCE, evidence)
    (OUT_DIR / REVIEW_MD).write_text(_dossier(out), encoding="utf-8")
    logger.info("Wrote %s and %s", EVIDENCE, REVIEW_MD)
    return evidence


def _dossier(parents: dict) -> str:
    lines = ["# v4.2 review — children for the childless parents", "",
             "Per parent: the v3 reason, every member, where each L1 HDBSCAN "
             "run puts it (the two parents with most files in its cluster), "
             "the co-association matrix (runs out of 6 in which two members "
             "share a cluster) and the whitened cosine matrix (×100). "
             f"Partitions -> {PARTITIONS}", ""]
    for cid, p in parents.items():
        k = p["n_members"]
        lines += [f"## {cid} — {p['concept']} / {p['concept_de']} (n={k})",
                  f"- definition: {p['definition']}",
                  f"- v3: {p['v3_status']} — {p['v3_reason']}",
                  f"- mean member cosine {p['mean_cosine']}", ""]
        for m in p["members"]:
            lines += [f"**{m['i']}** [{m['year']}] {m['author']} — "
                      f"{m['title']} ({m['category']}; {m['filepath']})",
                      f"  - topics: {m['topics']}",
                      f"  - {m['description'][:DOSSIER_CHARS]}",
                      "  - HDBSCAN: " + " | ".join(m["hdbscan_placement"]),
                      ""]
        lines.append("co-association (runs of 6):")
        lines.append("```")
        lines.append("    " + " ".join(f"{j:>3d}" for j in range(k)))
        for i, row in enumerate(p["co_association"]):
            lines.append(f"{i:>3d} " + " ".join(
                "  ." if i == j else f"{round(v * 6):>3d}"
                for j, v in enumerate(row)))
        lines.append("```")
        lines.append("cosine ×100:")
        lines.append("```")
        lines.append("    " + " ".join(f"{j:>3d}" for j in range(k)))
        for i, row in enumerate(p["cosine"]):
            lines.append(f"{i:>3d} " + " ".join(
                "  ." if i == j else f"{round(v * 100):>3d}"
                for j, v in enumerate(row)))
        lines += ["```", ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Stage K2 — validate, measure, build v4_nodes.json
# --------------------------------------------------------------------------- #
def _validate(partitions: dict, childless: list[dict], p2i: dict,
              cache) -> list[str]:
    errors = []
    want = {n["concept_id"] for n in childless}
    got = set(partitions)
    if got != want:
        errors.append(f"partitions cover {sorted(got ^ want)} wrongly "
                      f"(must be exactly the {len(want)} childless parents)")
    by_id = {n["concept_id"]: n for n in childless}
    for cid, part in partitions.items():
        node = by_id.get(cid)
        if node is None:
            continue
        files = {cache.rows[p2i[p]]["filepath"] for p in _members(node, p2i)}
        kids = part.get("children") or []
        if not kids:
            errors.append(f"{cid}: no child")
        seen: set[str] = set()
        labels: set[str] = set()
        for ch in kids:
            name = ch.get("concept", "")
            ms = ch.get("members") or []
            if len(ms) < CHILD_MIN_MEMBERS:
                errors.append(f"{cid}/{name}: {len(ms)} < {CHILD_MIN_MEMBERS} "
                              "members")
            if set(ms) - files:
                errors.append(f"{cid}/{name}: members outside the parent "
                              f"{sorted(set(ms) - files)}")
            if seen & set(ms):
                errors.append(f"{cid}/{name}: members in two children "
                              f"{sorted(seen & set(ms))}")
            seen |= set(ms)
            for key in ("concept", "definition", "concept_de",
                        "definition_de", "rationale"):
                if not (ch.get(key) or "").strip():
                    errors.append(f"{cid}/{name}: empty {key}")
            if not 1 <= len(name.split()) <= MAX_CONCEPT_WORDS:
                errors.append(f"{cid}/{name}: label length")
            low = name.strip().lower()
            if low == node["concept"].strip().lower() or low in labels:
                errors.append(f"{cid}/{name}: label equals the parent's or "
                              "a sibling's")
            labels.add(low)
            if ch.get("basis") not in BASES:
                errors.append(f"{cid}/{name}: basis {ch.get('basis')!r} "
                              f"not in {BASES}")
        rest = part.get("unassigned") or {}
        if set(rest) & seen:
            errors.append(f"{cid}: unassigned members also in a child")
        if seen | set(rest) != files:
            errors.append(f"{cid}: {len(files - seen - set(rest))} members "
                          "neither in a child nor listed as unassigned")
        if any(not (r or "").strip() for r in rest.values()):
            errors.append(f"{cid}: unassigned member without a reason")
        if len(rest) > NOISE_CEILING * len(files):
            errors.append(f"{cid}: {len(rest)}/{len(files)} unassigned > "
                          f"{NOISE_CEILING}")
    return errors


def _geometry(S: np.ndarray, co: np.ndarray, assign: np.ndarray,
              n_children: int) -> dict:
    """Per child: mean cosine and co-association inside vs to the rest of
    the parent, silhouette (cosine distance, siblings only); per parent: the
    permutation test of the mean within-child cosine."""
    k = len(assign)
    sel = np.where(assign >= 0)[0]

    def within(a: np.ndarray) -> float:
        vals = [S[i, j] for i, j in itertools.combinations(range(k), 2)
                if a[i] >= 0 and a[i] == a[j]]
        return float(np.mean(vals)) if vals else float("nan")

    per_child = []
    for c in range(n_children):
        inside = np.where(assign == c)[0]
        outside = [i for i in range(k) if assign[i] != c]
        pairs = list(itertools.combinations(inside, 2))
        sil = None
        if n_children > 1:
            vals = []
            for i in inside:
                a_ = np.mean([1 - S[i, j] for j in inside if j != i])
                b_ = min(np.mean([1 - S[i, j] for j in sel if assign[j] == o])
                         for o in range(n_children) if o != c)
                vals.append((b_ - a_) / max(a_, b_))
            sil = round(float(np.mean(vals)), 4)
        co_in = float(np.mean([co[i, j] for i, j in pairs]))
        co_out = (float(np.mean([co[i, j] for i in inside for j in outside]))
                  if outside else 0.0)
        per_child.append({
            "cosine_inside": round(float(np.mean([S[i, j] for i, j in pairs])),
                                   4),
            "cosine_to_rest": (round(float(np.mean(
                [S[i, j] for i in inside for j in outside])), 4)
                if outside else None),
            "hdbscan_coassociation": round(co_in, 4),
            "hdbscan_coassociation_to_rest": round(co_out, 4),
            "hdbscan_separation": round(co_in - co_out, 4),
            "silhouette": sil,
        })
    parent = {"mean_cosine": round(float(S[np.triu_indices(k, 1)].mean()), 4),
              "within_child_cosine": round(within(assign), 4),
              "permutation_p": None, "permutation_test": None,
              "rank": None, "n_partitions": None}
    if n_children > 1:
        obs = within(assign)
        sizes = [int((assign == c).sum()) for c in range(n_children)]
        n_assign = math.factorial(len(sel))
        for s in sizes:
            n_assign //= math.factorial(s)
        # equal-sized children are interchangeable: distinct partitions
        sym = math.prod(math.factorial(m) for m in Counter(sizes).values())
        if n_assign <= EXACT_MAX:
            stats = [within_groups(S, groups)
                     for groups in _assignments(sel.tolist(), sizes)]
            parent["permutation_p"] = round(
                sum(s >= obs - 1e-12 for s in stats) / len(stats), 4)
            parent["permutation_test"] = "exact"
            parent["rank"] = 1 + sum(s > obs + 1e-12 for s in stats) // sym
        else:
            rng = np.random.default_rng(PERM_SEED)
            hits = 0
            for _ in range(PERMUTATIONS):
                a = assign.copy()
                a[sel] = rng.permutation(assign[sel])
                hits += within(a) >= obs - 1e-12
            parent["permutation_p"] = round(hits / PERMUTATIONS, 4)
            parent["permutation_test"] = f"monte-carlo ({PERMUTATIONS})"
        parent["n_partitions"] = n_assign // sym
    return {"children": per_child, "parent": parent}


def _assignments(items: list[int], sizes: list[int]):
    """Every split of ``items`` into labelled groups of the given sizes."""
    if not sizes:
        yield []
        return
    for first in itertools.combinations(items, sizes[0]):
        rest = [x for x in items if x not in first]
        for tail in _assignments(rest, sizes[1:]):
            yield [first] + tail


def within_groups(S: np.ndarray, groups: list[tuple[int, ...]]) -> float:
    vals = [S[i, j] for g in groups for i, j in itertools.combinations(g, 2)]
    return float(np.mean(vals))


def _nli(premises: list[str], concept_de: str) -> list[float]:
    from .nli_verify import HYPOTHESIS_TEMPLATE, _p_entailment

    return [float(v) for v in
            _p_entailment(premises, HYPOTHESIS_TEMPLATE.format(concept_de))]


def run_assemble() -> dict:
    from . import filter_vocab
    from .nli_verify import ACCEPT_RATE, ENTAIL_CUTOFF
    from .refine_children import (REP_K, _coherence, _slug,
                                  child_member_fields)

    _configure_logging()
    payload, parents, childless, cache, p2i, W = _load()
    review = read_json(PARTITIONS)
    evidence = read_json(EVIDENCE)["parents"]
    partitions = review["parents"]
    errors = _validate(partitions, childless, p2i, cache)
    if errors:
        raise SystemExit("partitions.json invalid:\n  " + "\n  ".join(errors))

    index = json.loads(filter_vocab.INDEX_JSON.read_text(encoding="utf-8"))
    generated = _utcnow()
    new_children: list[dict] = []
    report_parents = {}
    by_id = {n["concept_id"]: n for n in childless}
    for cid, part in partitions.items():
        node = by_id[cid]
        ev = evidence[cid]
        pids = [m["point_id"] for m in ev["members"]]
        if pids != _members(node, p2i):
            raise SystemExit(f"{cid}: evidence.json is stale — rerun "
                             "--stage evidence")
        pid_of = {m["filepath"]: m["point_id"] for m in ev["members"]}
        S, co = np.array(ev["cosine"]), np.array(ev["co_association"])
        assign = -np.ones(len(pids), dtype=int)
        pos = {p: i for i, p in enumerate(pids)}
        for c, ch in enumerate(part["children"]):
            for f in ch["members"]:
                assign[pos[pid_of[f]]] = c
        geo = _geometry(S, co, assign, len(part["children"]))

        kids_report = []
        for c, ch in enumerate(part["children"]):
            g = geo["children"][c]
            if (ch["basis"] == "hdbscan+content"
                    and g["hdbscan_separation"] < HDBSCAN_SEPARATION_MIN):
                raise SystemExit(
                    f"{cid}/{ch['concept']}: basis hdbscan+content but the "
                    f"L1 separation is {g['hdbscan_separation']} < "
                    f"{HDBSCAN_SEPARATION_MIN}")
            cpids = [pid_of[f] for f in ch["members"]]
            vecs = W[[p2i[p] for p in cpids]]
            coh_mean, coh_min, centroid = _coherence(vecs)
            sims = vecs @ centroid
            rep = vecs[np.argsort(-sims)[:REP_K]]
            label_vec = embed_phrases([ch["concept"]])[0]
            premises = [cache.rows[p2i[p]]["description"] for p in cpids]
            p_ent = _nli(premises, ch["concept_de"])
            rate = sum(v > ENTAIL_CUTOFF for v in p_ent) / len(p_ent)
            accepted = rate >= ACCEPT_RATE
            excluded = ([p for p, v in zip(cpids, p_ent) if v <= ENTAIL_CUTOFF]
                        if accepted else [])
            slug = _slug(ch["concept"])
            child_id = f"{cid}__{c}_{slug}"
            child = {
                "concept_id": child_id,
                "cluster_id": f"p{node['cluster_id']}c{c}",
                "parent_cluster_id": node["cluster_id"],
                "child_local_id": c,
                "granularity": "child",
                "parent_concept": cid,
                "concept": ch["concept"],
                "definition": ch["definition"],
                "alternatives": ch.get("alternatives", []),
                "concept_de": ch["concept_de"],
                "alternatives_de": ch.get("alternatives_de", []),
                "parent_theme": node.get("parent_theme", ""),
                "status": "accepted" if accepted else "kept_flagged",
                "coherence": round(coh_mean, 4),
                "coherence_min": round(coh_min, 4),
                "subsumption_mean": round(float(label_vec @ centroid), 4),
                "subsumption_min": round(float((label_vec @ rep.T).min()), 4),
                "nli_entailment_rate": round(rate, 4),
                "nli_min_prob": round(min(p_ent), 4),
                **child_member_fields(
                    cpids, cache, p2i, W, excluded,
                    [ch["concept"]] + list(ch.get("alternatives", [])), []),
                "family_component_id": node.get("family_component_id"),
                "theme_color": node.get("theme_color"),
                "theme_color_group": node.get("theme_color_group"),
                "definition_de": ch["definition_de"],
                "definition_de_source": JUDGE,
                # v4.2 provenance and review record (node values win over
                # the artifact-level block folded in at load)
                "pipeline_version": PIPELINE_VERSION,
                "cluster_method": CLUSTER_METHOD,
                "label_model": JUDGE,
                "generated_at": generated,
                "split_basis": ch["basis"],
                "review_rationale": ch["rationale"],
                "hdbscan_coassociation": g["hdbscan_coassociation"],
                "hdbscan_separation": g["hdbscan_separation"],
                "silhouette": g["silhouette"],
            }
            new_children.append(child)
            kids_report.append({
                "concept_id": child_id, "concept": ch["concept"],
                "concept_de": ch["concept_de"], "basis": ch["basis"],
                "n_members": len(cpids), "status": child["status"],
                "nli_entailment_rate": child["nli_entailment_rate"],
                "nli_member_p_ent": {f: round(v, 4) for f, v in
                                     zip(ch["members"], p_ent)},
                "coherence": child["coherence"],
                "subsumption_mean": child["subsumption_mean"],
                **g,
                "members": ch["members"],
                "rationale": ch["rationale"],
            })
        n = len(pids)
        report_parents[cid] = {
            "concept": node["concept"], "v3_status": ev["v3_status"],
            "n_members": n, "n_children": len(part["children"]),
            "n_unassigned": len(part.get("unassigned") or {}),
            "unassigned_share": round(len(part.get("unassigned") or {}) / n,
                                      4),
            "largest_child_share": round(max(len(ch["members"]) for ch in
                                             part["children"]) / n, 4),
            "largest_child_guard_v3": max(len(ch["members"]) for ch in
                                          part["children"]) / n
                                      <= LARGEST_CHILD_SHARE,
            **geo["parent"],
            "rationale": part.get("rationale", ""),
            "children": kids_report,
            "unassigned": part.get("unassigned") or {},
        }

    persons = filter_vocab.build(new_children, index)
    for child in new_children:
        child.update(persons[child["concept_id"]])

    kids_of: dict[str, list[str]] = {}
    for child in new_children:
        kids_of.setdefault(child["parent_concept"], []).append(
            child["concept_id"])
    nodes_out = []
    for n in payload["nodes"]:
        n = dict(n)
        if n["concept_id"] in kids_of:
            n["child_theme_ids"] = kids_of[n["concept_id"]]
            n["n_child_themes"] = len(kids_of[n["concept_id"]])
            n["child_mesh_status"] = CHILD_MESH_STATUS
        nodes_out.append(n)
    nodes_out += new_children
    out_parents = [n for n in nodes_out if n.get("granularity") != "child"]
    status = Counter(n.get("child_mesh_status") for n in out_parents)
    v4 = {
        "provenance": dict(payload["provenance"]),
        "summary": {
            "n_parent_nodes": len(out_parents),
            "n_child_nodes": len(nodes_out) - len(out_parents),
            "n_members_in_children": sum(
                n["member_count"] for n in nodes_out
                if n.get("granularity") == "child"),
            "leaf_parents": status.get("leaf", 0),
            "single_theme_parents": status.get("single_theme", 0),
            "split_parents": status.get("split", 0),
            "claude_split_parents": status.get(CHILD_MESH_STATUS, 0),
            "parents_without_children": sum(
                1 for n in out_parents if not n.get("child_theme_ids")),
        },
        "nodes": nodes_out,
        "color_groups": payload.get("color_groups"),
        "v4_2": {
            "stage": "K2-assemble", "pipeline_version": PIPELINE_VERSION,
            "judge": JUDGE, "generated_at": generated,
            "base": NODES_IN, "partitions": PARTITIONS,
            "new_children": [c["concept_id"] for c in new_children],
        },
    }
    write_json(NODES_OUT, v4)
    statuses = Counter(c["status"] for c in new_children)
    report = {
        "generated_at": generated, "pipeline_version": PIPELINE_VERSION,
        "judge": JUDGE, "stage": "K2-assemble",
        "rules": {
            "child_min_members": CHILD_MIN_MEMBERS,
            "noise_ceiling": NOISE_CEILING,
            "largest_child_share_v3_guard": (f"<= {LARGEST_CHILD_SHARE} "
                                             "(reported, not enforced)"),
            "bases": list(BASES),
            "hdbscan_separation_min": HDBSCAN_SEPARATION_MIN,
            "nli": (f"mDeBERTa C4 gate: share of members with p_ent > "
                    f"{ENTAIL_CUTOFF} >= {ACCEPT_RATE} -> accepted, else "
                    "kept_flagged"),
            "permutation_test": ("statistic = mean within-child cosine of "
                                 "the assigned members, child sizes kept; "
                                 "exact over every split when there are at "
                                 f"most {EXACT_MAX:,} labelled splits, else "
                                 f"{PERMUTATIONS} random relabelings (seed "
                                 f"{PERM_SEED}); rank = place of the chosen "
                                 "split among all distinct splits"),
        },
        "summary": {
            "parents": len(report_parents),
            "new_children": len(new_children),
            "statuses": dict(statuses),
            "members_in_new_children": sum(c["member_count"]
                                           for c in new_children),
            "unassigned": sum(p["n_unassigned"]
                              for p in report_parents.values()),
            **v4["summary"],
        },
        "parents": report_parents,
    }
    write_json(REPORT, report)
    logger.info("Wrote %s: %d parents + %d children (%d new: %s); %s",
                NODES_OUT, v4["summary"]["n_parent_nodes"],
                v4["summary"]["n_child_nodes"], len(new_children),
                dict(statuses), REPORT)
    return report


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
_STAGES = {"evidence": run_evidence, "assemble": run_assemble}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", required=True, choices=sorted(_STAGES),
                    help="run exactly one v4.2 stage")
    args = ap.parse_args()
    _STAGES[args.stage]()


if __name__ == "__main__":
    main()

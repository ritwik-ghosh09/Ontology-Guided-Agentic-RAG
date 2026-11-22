"""v2 (flat ablation arm) vs v4.3: offline replay (Enhanced-Ontology.md §14).

The recorded v4.3 TODOs of the v7 runs (seeds, causal intent, decade and
author filters, the prior and the chunks the live pipeline used) are walked
again on the flat v2 graph — no LLM call. The seeds are parent concepts,
which v2 shares with v4.3 (same ids and member files).

(a) Which v2 prior differs most from v4.3's (the arm's design criterion)?
    Arms per TODO:
      walk_<links>  the v2 walk's top-30 files (live v2 path: no sub-theme,
                    so Stage 5 is skipped and the walk's files are the prior)
      rrf_<links>   RRF (k = 60) of Layer 1 (exact cosine over the 3,337
                    Descriptions, S0-gated, top 50) and the walk, top 40
      z_own23       the magnitude-aware z-fusion of the same lanes, top 40
      L1top40       Layer 1 alone, top 40 (the no-ontology reference)
    with <links> = own23 (v2's own links), v34links (the 18 v3.4 links),
    v43links (the 39 v4.3 links) on the 66 v2 parents.
    Metrics: share of v4.3's prior files and of the files of v4.3's chunks
    that the arm's prior contains (lower = more different; a file outside
    the prior cannot yield a chunk), Jaccard with v4.3's prior, prior size.
(b) Dissipation granularity (user directive: an ablation advantage of
    v4.3). A link passes d × agreement_score of its share of the source's
    out-flow and dissipates the rest. Per walk (recorded seeds, v2 vs the
    v4.3 graph with its sub-themes): the share of the link-borne mass that
    dissipates, and the number of distinct loss levels (1 − agreement)
    among the links that carried mass; plus the levels each graph offers.

Run:  .venv/bin/python eval/test/ab_walk_v2.py
Out:  eval/test/results/ab_walk_v2.json
"""
import argparse
import json
import math
import os
import statistics as st
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from dotenv import load_dotenv  # noqa: E402

load_dotenv(REPO / ".env")
import numpy as np  # noqa: E402
from qdrant_client import QdrantClient  # noqa: E402

from agents.graph_retriever_agent import GraphRetrieverAgent as GRA  # noqa: E402
from agents.graph_walk import (DAMPING, RELATED_REL, GraphSnapshot,  # noqa: E402
                               GraphWalker, child_file_relevance,
                               description_matrix, parent_file_relevance,
                               query_file_cosines)
from agents.llm import get_dense_embedder  # noqa: E402
from agents.vector_retriever_agent import (_in_decades, _winsorize,  # noqa: E402
                                           _z_scores, description_payloads)

O = REPO / "visualization/concept_pipeline/out"
R = REPO / "eval/test/results"
CAPTURES = ("gpt-oss-120b_v7.raw.jsonl", "qwen3.8-27b_v7.raw.jsonl")
WALK_K, L1_K, PRIOR_K, RRF_K = 30, 50, 40, 60
Z_LAMBDA, Z_ALPHA = 0.3, 0.1          # vector_retriever_agent fallbacks


def snapshot(nodes_path: Path, edges_path: Path, flat: bool) -> GraphSnapshot:
    """A GraphSnapshot from snapshot files; ``flat`` keeps the parents only."""
    nodes = {}
    for n in json.loads(nodes_path.read_text())["nodes"]:
        if flat and n.get("granularity") == "child":
            continue
        nodes[n["concept_id"]] = dict(n)
    parents = [c for c, n in nodes.items() if n.get("granularity") != "child"]
    children_of = {} if flat else {
        p: list(nodes[p].get("child_theme_ids") or []) for p in parents
        if nodes[p].get("child_theme_ids")}
    co, rel = {}, {}
    for e in json.loads(edges_path.read_text())["edges"]:
        w = float(e["agreement_score"])
        if e["relation"] == RELATED_REL:
            rel.setdefault(e["source"], []).append((e["target"], w, e))
        else:
            co.setdefault(e["source"], []).append(
                (e["target"], e["relation"], w, e))
    n2f = {c: list(n.get("member_filepaths") or []) for c, n in nodes.items()}
    f2n = {}
    for c, fs in n2f.items():
        for f in fs:
            f2n.setdefault(f, []).append(c)
    return GraphSnapshot(
        nodes=nodes, parents=parents,
        children=[c for c in nodes if c not in parents],
        children_of=children_of,
        parent_of={c: p for p, ks in children_of.items() for c in ks},
        causal_out=co, file_to_nodes=f2n, node_to_files=n2f, edges=[],
        related=rel)


def walker(s: GraphSnapshot) -> GraphWalker:
    return GraphWalker(type("S", (), {"snapshot": lambda self, refresh=False: s})())


V2_NODES = O / "v2/meta_theme_nodes.json"
ARMS = {
    "own23": snapshot(V2_NODES, O / "v2/causal_edges.json", flat=True),
    "v34links": snapshot(V2_NODES, O / "v3_4/causal_edges.json", flat=True),
    "v43links": snapshot(O / "v4_3/v4_nodes.json",
                         O / "v4_3/causal_edges.json", flat=True),
}
V43 = snapshot(O / "v4_3/v4_nodes.json", O / "v4_3/causal_edges.json",
               flat=False)


def gated_walk(s, todo, qcos, seeds, direction, decades, authors):
    """The live walk + post-walk gates (graph_retriever_agent.retrieve_todo)."""
    seeds = [c for c in seeds if c in s.nodes]
    child_w = child_file_relevance(s, qcos)
    rel_w = parent_file_relevance(s, qcos) if s.related else None
    m = walker(s).ppr(seeds, child_w, direction=direction,
                      related_relevance=rel_w)
    raw = dict(m)
    if decades:
        GRA._decade_gate_masses(s, m, decades, todo)
    if authors:
        t = dict(m)
        GRA._filter_masses_by_authors(s, t, authors)
        if not (any(v > 0 for v in m.values())
                and not any(v > 0 for v in t.values())):
            m = t
    return m, raw, child_w, rel_w


def link_loss(s, masses, child_w, rel_w, direction):
    """(dissipated, carried, loss levels) over the links (not HAS_SUBTHEME)
    of one walk: a source u sends d · m_u · w / W along each out-edge, of
    which the share (1 − t) dissipates."""
    out = GraphWalker._out_edges(s, child_w or {}, 1.0, direction=direction,
                                 related_relevance=rel_w)
    lost = carried = 0.0
    levels = set()
    for u, mu in masses.items():
        edges = out.get(u) or []
        total = sum(w for _, w, _t in edges)
        kids = set(s.children_of.get(u, ()))
        for v, w, t in edges:
            if v in kids or mu <= 0:
                continue
            lost += DAMPING * mu * (1 - t) * w / total
            carried += DAMPING * mu * t * w / total
            levels.add(round(1 - t, 6))
    return lost, carried, levels


def rrf(*rankings, top=PRIOR_K):
    s = {}
    for ranking in rankings:
        for r, fp in enumerate(dict.fromkeys(ranking), 1):
            s[fp] = s.get(fp, 0.0) + 1.0 / (RRF_K + r)
    return [f for f, _ in sorted(s.items(), key=lambda kv: (-kv[1], kv[0]))][:top]


def zfuse(l1, gscores, cos, pos, top=PRIOR_K):
    """vector_retriever_agent.fuse (z branch, corpus-normalised cosines)."""
    union = set(l1) | set(gscores)
    ppr = {f: v for f, v in gscores.items() if v > 0}
    eps = Z_ALPHA * (min(ppr.values()) if ppr else 1e-6)
    lp = _winsorize({f: math.log(ppr.get(f, eps) + eps) for f in union})
    mu, sd = float(cos.mean()), float(cos.std()) or 1e-9
    zc = {f: ((float(cos[pos[f]]) - mu) / sd if f in pos else 0.0) for f in union}
    zp = _z_scores(lp)
    sc = {f: zc[f] + Z_LAMBDA * zp.get(f, 0.0) for f in union}
    return [f for f, _ in sorted(sc.items(), key=lambda kv: (-kv[1], kv[0]))][:top]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--captures", nargs="*", default=list(CAPTURES))
    args = ap.parse_args()
    emb = get_dense_embedder()
    ids, mat = description_matrix()
    pos = {fp: j for j, fp in enumerate(ids)}
    client = QdrantClient(url=os.getenv("QDRANT_URL"),
                          api_key=os.getenv("QDRANT_API_KEY"), timeout=120)
    meta = description_payloads(
        client, os.getenv("QDRANT_DESCRIPTIONS_COLLECTION", "descriptions"))

    rows = []
    for name in args.captures:
        for line in open(R / name, encoding="utf-8"):
            rec = json.loads(line)
            for tr in (rec.get("result") or {}).get("todo_results") or []:
                g = tr.get("graph") or {}
                seeds = [s_["concept_id"] for s_ in g.get("seeds") or []]
                p43 = set(tr.get("prior_files") or [])
                c43 = {c["id"] for c in tr.get("chunks") or [] if c.get("id")}
                if not seeds or not p43:
                    continue
                decades = (g.get("decade_filter") or {}).get("decades") or None
                authors = g.get("author_filter") or []
                direction = g.get("causal_direction") or "none"
                qvec = emb.embed_query(tr["todo"])
                qcos = query_file_cosines(qvec)
                q = np.asarray(qvec, dtype=np.float32)
                cos = mat @ (q / (np.linalg.norm(q) or 1.0))
                order = list(np.argsort(-cos))
                if decades:
                    gated = [j for j in order if _in_decades(
                        (meta.get(ids[j]) or {}).get("Year"), decades)]
                    order = gated or order
                l1 = [ids[j] for j in order[:L1_K]]

                priors = {"L1top40": l1[:PRIOR_K]}
                row = {"capture": name, "id": rec["id"], "todo": tr["todo"],
                       "v43_prior_source": (tr.get("prior_info") or {}).get("source"),
                       "v43_prior_n": len(p43)}
                for arm, s in ARMS.items():
                    m, raw, cw, rw = gated_walk(s, tr["todo"], qcos, seeds,
                                                direction, decades, authors)
                    fs = GraphWalker.files_from_masses(s, m, file_weight=qcos)
                    ranked = sorted(fs.items(), key=lambda kv: (-kv[1], kv[0]))
                    walk = [f for f, _ in ranked[:WALK_K]]
                    priors[f"walk_{arm}"] = walk
                    priors[f"rrf_{arm}"] = rrf(l1, walk)
                    if arm == "own23":
                        priors["z_own23"] = zfuse(l1, dict(ranked[:WALK_K]),
                                                  cos, pos)
                        lost, carried, lv = link_loss(s, raw, cw, rw, direction)
                        row["v2_lost"], row["v2_carried"] = lost, carried
                        row["v2_levels"] = sorted(lv)
                m43, raw43, cw43, rw43 = gated_walk(
                    V43, tr["todo"], qcos, seeds, direction, decades, authors)
                lost, carried, lv = link_loss(V43, raw43, cw43, rw43, direction)
                row["v43_lost"], row["v43_carried"] = lost, carried
                row["v43_levels"] = sorted(lv)
                for arm, prior in priors.items():
                    x = set(prior)
                    row[f"{arm}|prior_kept"] = len(p43 & x) / len(p43)
                    row[f"{arm}|chunk_files_kept"] = (
                        len(c43 & x) / len(c43) if c43 else None)
                    row[f"{arm}|jaccard"] = len(p43 & x) / len(p43 | x)
                    row[f"{arm}|size"] = len(x)
                rows.append(row)

    def mean(key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return round(sum(vals) / len(vals), 3) if vals else None

    arm_names = ["walk_own23", "walk_v34links", "walk_v43links", "rrf_own23",
                 "rrf_v34links", "rrf_v43links", "z_own23", "L1top40"]
    table = {a: {m: mean(f"{a}|{m}") for m in
                 ("prior_kept", "chunk_files_kept", "jaccard", "size")}
             for a in arm_names}

    def loss_summary(prefix, snap_links):
        walks = [r for r in rows if r[f"{prefix}_carried"] + r[f"{prefix}_lost"] > 0]
        shares = [r[f"{prefix}_lost"] / (r[f"{prefix}_lost"] + r[f"{prefix}_carried"])
                  for r in walks]
        levels = sorted({lv for r in rows for lv in r[f"{prefix}_levels"]})
        return {
            "loss_levels_offered": len(snap_links),
            "walks_with_link_traffic": f"{len(walks)}/{len(rows)}",
            "lost_share_mean": round(st.mean(shares), 4) if shares else None,
            "lost_share_sd": round(st.pstdev(shares), 4) if shares else None,
            "lost_share_min_max": ([round(min(shares), 4), round(max(shares), 4)]
                                   if shares else None),
            "distinct_levels_per_walk_mean": round(st.mean(
                len(r[f"{prefix}_levels"]) for r in walks), 2) if walks else None,
            "distinct_levels_crossed_overall": len(levels),
        }

    def levels_of(edges_path):
        return {round(1 - float(e["agreement_score"]), 6)
                for e in json.loads(edges_path.read_text())["edges"]}

    dissipation = {
        "v2": loss_summary("v2", levels_of(O / "v2/causal_edges.json")),
        "v4.3": loss_summary("v43", levels_of(O / "v4_3/causal_edges.json")),
    }
    summary = {"todos": len(rows),
               "v43_prior_from_graph_picks": sum(
                   r["v43_prior_source"] == "graph_picks" for r in rows),
               "v43_prior_size_median": st.median(r["v43_prior_n"] for r in rows),
               "priors": table, "dissipation": dissipation}
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    json.dump({"captures": args.captures,
               "params": {"walk_k": WALK_K, "layer1_k": L1_K,
                          "prior_k": PRIOR_K, "rrf_k": RRF_K,
                          "z_lambda": Z_LAMBDA, "z_alpha": Z_ALPHA,
                          "damping": DAMPING},
               "summary": summary, "rows": rows},
              open(R / "ab_walk_v2.json", "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()

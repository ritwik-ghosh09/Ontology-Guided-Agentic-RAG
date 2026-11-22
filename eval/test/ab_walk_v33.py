"""v3.2 vs v3.3 graph-lane top-30 on the 12 causal probes (offline walk, 2026-10-09).

Arms per probe question (seeds and causal intent as recorded in
results/ab_causal_hints/runs.jsonl):
  v3.2  — the 14 v3.2 links (out/v3_2/causal_edges.json), agreement as the
          normalization weight, sibling-relative definition cosines, member
          alignment file weights (the pre-v3.3 walk)
  v3.3  — the 18 v3.3 links, agreement-scaled damping, raw member-file
          relevance, query-cosine file weights (the live walk)
  w     — the v3.3 weights on the v3.2 links (isolates the weight change)
Metrics: top-30 Jaccard, causal-neighbour files (outside the seed families)
in the top 30, parents reached, top-30 files set by the beta branch.

Run:  .venv/bin/python eval/test/ab_walk_v33.py
Out:  eval/test/results/ab_walk_v33.json
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from agents.graph_walk import (GraphSnapshot, GraphWalker, child_file_relevance,
                               query_file_cosines, member_alignment)
from agents.graph_retriever_agent import concept_scores
from agents.llm import get_dense_embedder

O = REPO / "visualization/concept_pipeline/out"
nodes = {}
for n in json.load(open(O / "v3_nodes.json"))["nodes"]:
    n = dict(n)
    n["granularity"] = "child" if "__" in n["concept_id"] else None
    nodes[n["concept_id"]] = n
parents = [c for c, n in nodes.items() if n["granularity"] != "child"]
children = [c for c in nodes if c not in parents]
children_of = {p: list(nodes[p].get("child_theme_ids") or []) for p in parents
               if nodes[p].get("child_theme_ids")}
node_to_files = {c: list(n.get("member_filepaths") or []) for c, n in nodes.items()}
file_to_nodes = {}
for c, fs in node_to_files.items():
    for f in fs:
        file_to_nodes.setdefault(f, []).append(c)


def snap_for(edges_path):
    co = {}
    for e in json.load(open(edges_path))["edges"]:
        co.setdefault(e["source"], []).append(
            (e["target"], e["relation"], float(e["agreement_score"]), e))
    return GraphSnapshot(nodes=nodes, parents=parents, children=children,
                         children_of=children_of,
                         parent_of={c: p for p, ks in children_of.items() for c in ks},
                         causal_out=co, file_to_nodes=file_to_nodes,
                         node_to_files=node_to_files, edges=[]), len(sum(co.values(), []))


def walker(s):
    return GraphWalker(type("S", (), {"snapshot": lambda self, refresh=False: s})())


S32, n32 = snap_for(O / "v3_2/causal_edges.json")
S33, n33 = snap_for(O / "v3_3/causal_edges.json")   # out/causal_edges.json holds v4 since 2026-10-18
print(f"edges v3.2={n32} v3.3={n33}")
align = member_alignment()
emb = get_dense_embedder()


def top(fs, k=30):
    return [f for f, _ in sorted(fs.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]


def beta_hits(s, m, fs, t, qcos):
    """top-30 files whose score came from the β branch (parent × w × β)."""
    n = 0
    for f in t:
        for cid in s.file_to_nodes.get(f, []):
            if nodes[cid]["granularity"] == "child" or cid not in m:
                continue
            r = nodes[cid].get("nli_entailment_rate")
            me = m[cid] * (0.5 + 0.5 * r) if nodes[cid].get("status") == "kept_flagged" and r is not None else m[cid]
            if abs(me * qcos.get(f, 0.01) * 0.05 - fs[f]) < 1e-12:
                n += 1
                break
    return n


rows = []
for line in open(REPO / "eval/test/results/ab_causal_hints/runs.jsonl"):
    r = json.loads(line)
    q, seeds, d = r["todos"][0], r["seeds"], r["causal_directions"][0]
    qv = emb.embed_query(q)
    fam = set().union(*(node_to_files[p] for p in seeds))
    # v3.2: definition cosines, sibling_relative + share, concept alignment
    cc = dict(concept_scores(qv, "child"))
    m32 = walker(S32).ppr(seeds, cc, direction=d, causal_mode="share",
                          hierarchy_mode="sibling_relative")
    f32 = GraphWalker.files_from_masses(S32, m32, align=align)
    # v3.3: file relevance, raw + damping, query cosines
    qcos = query_file_cosines(qv)
    rel33 = child_file_relevance(S33, qcos)
    m33 = walker(S33).ppr(seeds, rel33, direction=d)
    f33 = GraphWalker.files_from_masses(S33, m33, file_weight=qcos)
    # v3.3 weights on the v3.2 links (isolates the weight change)
    rel32 = child_file_relevance(S32, qcos)
    m3w = walker(S32).ppr(seeds, rel32, direction=d)
    f3w = GraphWalker.files_from_masses(S32, m3w, file_weight=qcos)
    t32, t33, t3w = top(f32), top(f33), top(f3w)
    reached = lambda m: sorted(p for p in m if p in parents and p not in seeds)
    rows.append({
        "id": r["id"], "dir": d,
        "jacc_32_33": len(set(t32) & set(t33)) / len(set(t32) | set(t33)),
        "jacc_32_w": len(set(t32) & set(t3w)) / len(set(t32) | set(t3w)),
        "nbr_32": sum(f not in fam for f in t32),
        "nbr_33": sum(f not in fam for f in t33),
        "reached_32": reached(m32), "reached_33": reached(m33),
        "beta_33": beta_hits(S33, m33, f33, t33, qcos),
    })
for x in rows:
    print(f"{x['id']:45s} {x['dir']:13s} J(3.2,3.3)={x['jacc_32_33']:.2f} "
          f"J(3.2,w)={x['jacc_32_w']:.2f} nbr {x['nbr_32']}->{x['nbr_33']} "
          f"parents reached {len(x['reached_32'])}->{len(x['reached_33'])} beta={x['beta_33']}")
n = len(rows)
summary = {
    "n": n,
    "mean_jaccard_v32_v33": round(sum(x["jacc_32_33"] for x in rows) / n, 3),
    "mean_jaccard_v32_weights_only": round(sum(x["jacc_32_w"] for x in rows) / n, 3),
    "neighbour_files_top30_v32": round(sum(x["nbr_32"] for x in rows) / n, 2),
    "neighbour_files_top30_v33": round(sum(x["nbr_33"] for x in rows) / n, 2),
    "parents_reached_v32": round(sum(len(x["reached_32"]) for x in rows) / n, 2),
    "parents_reached_v33": round(sum(len(x["reached_33"]) for x in rows) / n, 2),
    "beta_branch_files_top30_v33": sum(x["beta_33"] for x in rows),
}
print(json.dumps(summary, indent=1))
json.dump({"summary": summary, "rows": rows},
          open(REPO / "eval/test/results/ab_walk_v33.json", "w"), indent=1)

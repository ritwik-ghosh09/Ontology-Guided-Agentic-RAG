"""v3.4 vs v4 parent links: offline graph-lane walk A/B (Ontology_v4.md §12).

Same live v3.3 walk (raw child file relevance, agreement-scaled damping,
query-cosine file weights); the arms differ in the parent links and, for
v4.2, in the nodes (all other arms: v3_nodes.json):
  v3.4      — the 18 v3.3 links (out/v3_4/causal_edges.json)
  v4.0      — the round-1 v4 links (out/v4/causal_edges.json): 7 causal +
              87 symmetric RELATES_TO, RELATED_WEIGHT_MODE=query
  v4.1      — the strict-round links (out/v4_1/causal_edges.json): 6 causal
              + 33 timeline-directed RELATES_TO at two levels (1.0 / 0.833),
              RELATED_WEIGHT_MODE=query (default)
  v4.1-unit — v4.1 with RELATES_TO at the causal unit weight
  v4.1-causal — v4.1 with RELATES_TO switched off (its causal links only)
  v4.2      — v4.1 links on the v4.2 nodes (out/v4_nodes.json): the 7
              formerly childless parents pass their mass through their new
              children
  v4.3      — the current links (out/causal_edges.json): the v4.1 links
              with the evidence-graded agreement_score, on the v4.2 nodes
Question sets (seeds and causal intent as recorded, no LLM call):
  probes — the 12 causal probe questions (results/ab_causal_hints/runs.jsonl)
  v6     — every TODO of the 60 v6 items, seeds from the gpt-oss-120b v6
           capture (results/gpt-oss-120b_v6_upgraded.raw.jsonl)
Metrics: graph-lane top-30 Jaccard vs v3.4; parents reached beyond the
seeds with a mass of at least REACH_MIN (RELATES_TO connects the parents,
so a cut-off is needed: below it a parent holds a trace of mass); top-30
files from outside the seed families; and on v6 the gold-file recall@30,
the gold files among the outside-family top-30 files, and the gold-parent
reach (union over an item's TODOs). The live pipeline's post-walk decade / author gates are
not applied (identical for every arm).

Run:  .venv/bin/python eval/test/ab_walk_v4.py
Out:  eval/test/results/ab_walk_v4.json
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from agents.graph_walk import (RELATED_REL, GraphSnapshot, GraphWalker,
                               child_file_relevance, parent_file_relevance,
                               query_file_cosines)
from agents.llm import get_dense_embedder

O = REPO / "visualization/concept_pipeline/out"
R = REPO / "eval/test/results"


def load_nodes(path):
    nodes = {}
    for n in json.load(open(path))["nodes"]:
        n = dict(n)
        n["granularity"] = "child" if "__" in n["concept_id"] else None
        nodes[n["concept_id"]] = n
    parents = [c for c, n in nodes.items() if n["granularity"] != "child"]
    children_of = {p: list(nodes[p].get("child_theme_ids") or [])
                   for p in parents if nodes[p].get("child_theme_ids")}
    node_to_files = {c: list(n.get("member_filepaths") or [])
                     for c, n in nodes.items()}
    file_to_nodes = {}
    for c, fs in node_to_files.items():
        for f in fs:
            file_to_nodes.setdefault(f, []).append(c)
    return nodes, parents, children_of, node_to_files, file_to_nodes


# the parents (and their files) are the same in both node artifacts
NODES_V3, NODES_V42 = load_nodes(O / "v3_nodes.json"), load_nodes(O / "v4_nodes.json")
nodes, parents, _, node_to_files, _ = NODES_V3


def snap_for(edges_path, node_set=NODES_V3):
    nodes, parents, children_of, node_to_files, file_to_nodes = node_set
    children = [c for c in nodes if c not in parents]
    co, rel = {}, {}
    for e in json.load(open(edges_path))["edges"]:
        w = float(e["agreement_score"])
        if e["relation"] == RELATED_REL:
            rel.setdefault(e["source"], []).append((e["target"], w, e))
            if e.get("symmetric"):          # v4.0 links; v4.1 is directed
                rel.setdefault(e["target"], []).append((e["source"], w, e))
        else:
            co.setdefault(e["source"], []).append((e["target"], e["relation"], w, e))
    return GraphSnapshot(nodes=nodes, parents=parents, children=children,
                         children_of=children_of,
                         parent_of={c: p for p, ks in children_of.items() for c in ks},
                         causal_out=co, file_to_nodes=file_to_nodes,
                         node_to_files=node_to_files, edges=[], related=rel)


def walker(s):
    return GraphWalker(type("S", (), {"snapshot": lambda self, refresh=False: s})())


S34, S41 = snap_for(O / "v3_4/causal_edges.json"), snap_for(O / "v4_1/causal_edges.json")
S40 = snap_for(O / "v4/causal_edges.json")
S42 = snap_for(O / "v4_1/causal_edges.json", NODES_V42)
S43 = snap_for(O / "causal_edges.json", NODES_V42)
ARMS = {"v3.4": (S34, None), "v4.0": (S40, "query"), "v4.1": (S41, "query"),
        "v4.1-unit": (S41, "unit"), "v4.1-causal": (S41, "off"),
        "v4.2": (S42, "query"), "v4.3": (S43, "query")}
ARM_INPUTS = {id(S34): ("v3_4", "v3_nodes"), id(S40): ("v4", "v3_nodes"),
              id(S41): ("v4_1", "v3_nodes"), id(S42): ("v4_1", "v4_nodes"),
              id(S43): ("current", "v4_nodes")}
emb = get_dense_embedder()
_qcache: dict[str, dict] = {}


REACH_MIN = 1e-3     # ≈ 0.7 % of a seed's own mass (1 − d = 0.15)


def top(fs, k=30):
    return [f for f, _ in sorted(fs.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]


def walk(arm, todo, seeds, direction):
    s, mode = ARMS[arm]
    if todo not in _qcache:
        _qcache[todo] = query_file_cosines(emb.embed_query(todo))
    qcos = _qcache[todo]
    m = walker(s).ppr(seeds, child_file_relevance(s, qcos), direction=direction,
                      related_relevance=parent_file_relevance(s, qcos),
                      related_mode=mode)
    files = top(GraphWalker.files_from_masses(s, m, file_weight=qcos))
    return m, files


def jacc(a, b):
    return len(set(a) & set(b)) / len(set(a) | set(b)) if a or b else 1.0


def summarize(rows, keys):
    n = len(rows)
    return {k: round(sum(r[k] for r in rows) / n, 3) for k in keys} | {"n": n}


# ---- the 12 causal probes ------------------------------------------------- #
probe_rows = []
for line in open(R / "ab_causal_hints/runs.jsonl"):
    r = json.loads(line)
    q, seeds, d = r["todos"][0], r["seeds"], r["causal_directions"][0]
    out = {a: walk(a, q, seeds, d) for a in ARMS}
    row = {"id": r["id"], "dir": d}
    fam = set().union(*(node_to_files[p] for p in seeds))
    for a, (m, files) in out.items():
        row[f"reached_{a}"] = len([p for p in m if p in parents
                                   and p not in seeds and m[p] >= REACH_MIN])
        row[f"outside_{a}"] = sum(f not in fam for f in files)
        row[f"jacc_{a}"] = jacc(files, out["v3.4"][1])
    probe_rows.append(row)

# ---- the v6 items --------------------------------------------------------- #
gold = {}
for f in ("eval_main_v6.jsonl", "eval_diagnostic_v6.jsonl"):
    for line in open(REPO / "eval" / f):
        g = json.loads(line)
        gold[g["id"]] = (set(filter(None, g["gold_files"].split("|"))),
                         set(filter(None, g["gold_seed_concepts"].split("|"))),
                         g["set"] if "set" in g else f.split("_")[1])
v6_rows = []
for line in open(R / "gpt-oss-120b_v6_upgraded.raw.jsonl"):
    r = json.loads(line)
    if r["id"] not in gold or not r.get("result"):
        continue
    gfiles, gparents, gset = gold[r["id"]]
    res = r["result"]
    dirs = res.get("causal_directions") or []
    union = {a: (set(), set(), 0, set()) for a in ARMS}
    per_arm_files = {a: [] for a in ARMS}
    for i, tr in enumerate(res.get("todo_results") or []):
        g = tr.get("graph") or {}
        seeds = [s["concept_id"] for s in g.get("seeds") or []]
        if not seeds:
            continue
        d = dirs[i] if i < len(dirs) else "none"
        fam = set().union(*(node_to_files[p] for p in seeds))
        for a in ARMS:
            m, files = walk(a, tr["todo"], seeds, d)
            fs, ps, nr, out_f = union[a]
            held = {p for p in m if p in parents and m[p] >= REACH_MIN}
            union[a] = (fs | set(files), ps | held,
                        nr + len(held - set(seeds)),
                        out_f | {f for f in files if f not in fam})
            per_arm_files[a].append(files)
    if not per_arm_files["v3.4"]:
        continue
    row = {"id": r["id"], "set": gset}
    for a in ARMS:
        fs, ps, nr, out_f = union[a]
        row[f"recall30_{a}"] = len(gfiles & fs) / len(gfiles) if gfiles else 0.0
        row[f"outside_{a}"] = len(out_f)
        row[f"outside_gold_{a}"] = len(out_f & gfiles)
        row[f"gold_parent_reach_{a}"] = len(gparents & ps) / len(gparents) if gparents else 0.0
        row[f"reached_{a}"] = nr
        row[f"jacc_{a}"] = sum(jacc(x, y) for x, y in zip(per_arm_files[a],
                                                          per_arm_files["v3.4"])) / len(per_arm_files[a])
    v6_rows.append(row)

keys_p = [f"{k}_{a}" for a in ARMS for k in ("reached", "outside", "jacc")]
keys_v = [f"{k}_{a}" for a in ARMS for k in ("recall30", "outside", "outside_gold",
                                              "gold_parent_reach", "reached", "jacc")]
summary = {
    "probes": summarize(probe_rows, keys_p),
    "v6_all": summarize(v6_rows, keys_v),
    "v6_main": summarize([x for x in v6_rows if x["set"] == "main"], keys_v),
    "v6_diagnostic": summarize([x for x in v6_rows if x["set"] != "main"], keys_v),
}
print(json.dumps(summary, indent=1))
json.dump({"arms": {a: {"links": ARM_INPUTS[id(ARMS[a][0])][0],
                        "nodes": ARM_INPUTS[id(ARMS[a][0])][1],
                        "related_mode": ARMS[a][1]} for a in ARMS},
           "reach_min": REACH_MIN,
           "summary": summary, "probes": probe_rows, "v6": v6_rows},
          open(R / "ab_walk_v4.json", "w"), indent=1)

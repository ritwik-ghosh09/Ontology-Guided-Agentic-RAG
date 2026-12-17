"""v3.4 vs v4 parent links: offline A/B of the graph lane walk.

Same walk settings; the arms only differ in the parent links.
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


# the parents (and their files) are the same in both node files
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


REACH_MIN = 1e-3     # about 0.7% of a seed's own mass (1 - d = 0.15)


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


# ---- the 12 causal probes ----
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

# ---- the v6 items ----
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

"""v4.3 link loss: dissipate vs redistribute (Ontology_v4.md §18.6).

A link transmits agreement_score of its share of the sending parent's
out-flow. The untransmitted (1 − agreement) part either leaves the walk
(LINK_LOSS_MODE=dissipate) or goes to the sending parent's own children
(redistribute). Both arms walk the current graph — the v4.3 graded links on
the v4.2 nodes (out/causal_edges.json, out/v4_nodes.json) — with the live
query weights: child relevance from member-file query cosines, RELATES_TO
weights from the target parent's relevance, files scored max(child, parent
mass) × cos(query, file); the live post-walk decade and author gates are
applied.

Question set: every TODO of the v6 items with seeds, causal intent and
filters as recorded in the gpt-oss-120b v6 capture (no LLM call).
Metrics per item (union over its TODOs), scored against the gold files:
  recall30        graph-lane top-30 files by walk score
  mrr30           reciprocal rank of the best-ranked gold file in a TODO's
                  top-30 (max over TODOs)
  pool_cov        gold files that are members of a child in the reflection
                  pool (the CHILD_REFLECT_POOL heaviest children — the
                  Reflector can only pick files of pooled children; the
                  chunk-probe slots are the same in both arms)
  shortlist_cov   gold files in the pooled children's FILE_SCORE_SLOTS
                  shortlists (what the Reflector is shown, by walk score)
  pick2           gold files among each pooled child's top-2 files by walk
                  score (a proxy for the Reflector's ≤ 2 picks per child)
  gold_parent_reach  gold parents holding mass ≥ REACH_MIN
Paired comparison: per-item wins / losses / ties, two-sided sign test.

Run:  .venv/bin/python eval/test/ab_link_loss.py
Out:  eval/test/results/ab_link_loss.json
"""
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from agents.graph_retriever_agent import (CHILD_REFLECT_POOL, FILE_SCORE_SLOTS,
                                          GraphRetrieverAgent as GRA)
from agents.graph_walk import (RELATED_REL, GraphSnapshot, GraphWalker,
                               child_file_relevance, parent_file_relevance,
                               query_file_cosines)
from agents.llm import get_dense_embedder

O = REPO / "visualization/concept_pipeline/out"
R = REPO / "eval/test/results"
ARMS = ("dissipate", "redistribute")
REACH_MIN = 1e-3
PICKS = 2

nodes = {n["concept_id"]: n for n in json.load(open(O / "v4_nodes.json"))["nodes"]}
parents = [c for c, n in nodes.items() if n.get("granularity") != "child"]
children_of = {p: list(nodes[p].get("child_theme_ids") or []) for p in parents
               if nodes[p].get("child_theme_ids")}
node_to_files = {c: list(n.get("member_filepaths") or []) for c, n in nodes.items()}
file_to_nodes = {}
for c, fs in node_to_files.items():
    for f in fs:
        file_to_nodes.setdefault(f, []).append(c)
co, rel = {}, {}
for e in json.load(open(O / "causal_edges.json"))["edges"]:
    w = float(e["agreement_score"])
    if e["relation"] == RELATED_REL:
        rel.setdefault(e["source"], []).append((e["target"], w, e))
    else:
        co.setdefault(e["source"], []).append((e["target"], e["relation"], w, e))
SNAP = GraphSnapshot(nodes=nodes, parents=parents,
                     children=[c for c in nodes if c not in parents],
                     children_of=children_of,
                     parent_of={c: p for p, ks in children_of.items() for c in ks},
                     causal_out=co, file_to_nodes=file_to_nodes,
                     node_to_files=node_to_files, edges=[], related=rel)
WALKER = GraphWalker(type("S", (), {"snapshot": lambda self, refresh=False: SNAP})())
emb = get_dense_embedder()


def walk(todo, seeds, direction, decades, authors, arm):
    qcos = query_file_cosines(emb.embed_query(todo))
    m = WALKER.ppr(seeds, child_file_relevance(SNAP, qcos), direction=direction,
                   related_relevance=parent_file_relevance(SNAP, qcos),
                   link_loss=arm)
    if decades:
        GRA._decade_gate_masses(SNAP, m, decades, todo)
    if authors:
        GRA._filter_masses_by_authors(SNAP, m, authors)
    fs = GraphWalker.files_from_masses(SNAP, m, file_weight=qcos)
    ranked = [f for f, _ in sorted(fs.items(), key=lambda kv: (-kv[1], kv[0]))]
    pool = [c for c, _ in sorted(((c, v) for c, v in m.items()
                                  if v > 0 and c in SNAP.parent_of),
                                 key=lambda kv: (-kv[1], kv[0]))][:CHILD_REFLECT_POOL]
    by_score = {c: sorted(node_to_files[c], key=lambda f: (-fs.get(f, 0), f))
                for c in pool}
    return {"mass": m, "top30": ranked[:30], "pool": pool,
            "pool_files": {f for c in pool for f in node_to_files[c]},
            "shortlist": {f for c in pool for f in by_score[c][:FILE_SCORE_SLOTS]},
            "picks": {f for c in pool for f in by_score[c][:PICKS]}}


gold = {}
for name in ("eval_main_v6.jsonl", "eval_diagnostic_v6.jsonl"):
    for line in open(REPO / "eval" / name):
        g = json.loads(line)
        gold[g["id"]] = (set(filter(None, g["gold_files"].split("|"))),
                         set(filter(None, g["gold_seed_concepts"].split("|"))),
                         "main" if "main" in name else "diagnostic")

rows, n_todos, pool_changed = [], 0, 0
for line in open(R / "gpt-oss-120b_v6_upgraded.raw.jsonl"):
    r = json.loads(line)
    if r["id"] not in gold or not r.get("result"):
        continue
    gfiles, gparents, gset = gold[r["id"]]
    res = r["result"]
    dirs = res.get("causal_directions") or []
    acc = {a: {"top30": set(), "mrr": 0.0, "pool": set(), "short": set(),
               "picks": set(), "parents": set()} for a in ARMS}
    seen = False
    for i, tr in enumerate(res.get("todo_results") or []):
        g = tr.get("graph") or {}
        seeds = [s["concept_id"] for s in g.get("seeds") or []
                 if s["concept_id"] in nodes]
        if not seeds:
            continue
        seen = True
        n_todos += 1
        d = dirs[i] if i < len(dirs) else "none"
        out = {a: walk(tr["todo"], seeds, d,
                       (g.get("decade_filter") or {}).get("decades") or [],
                       g.get("author_filter") or [], a) for a in ARMS}
        pool_changed += set(out["dissipate"]["pool"]) != set(out["redistribute"]["pool"])
        for a, o in out.items():
            x = acc[a]
            x["top30"] |= set(o["top30"])
            hits = [k for k, f in enumerate(o["top30"], 1) if f in gfiles]
            x["mrr"] = max(x["mrr"], 1 / hits[0] if hits else 0.0)
            x["pool"] |= o["pool_files"]
            x["short"] |= o["shortlist"]
            x["picks"] |= o["picks"]
            x["parents"] |= {p for p in parents if o["mass"].get(p, 0) >= REACH_MIN}
    if not seen or not gfiles:
        continue
    row = {"id": r["id"], "set": gset}
    for a, x in acc.items():
        row[f"recall30_{a}"] = len(gfiles & x["top30"]) / len(gfiles)
        row[f"mrr30_{a}"] = x["mrr"]
        row[f"pool_cov_{a}"] = len(gfiles & x["pool"]) / len(gfiles)
        row[f"shortlist_cov_{a}"] = len(gfiles & x["short"]) / len(gfiles)
        row[f"pick2_{a}"] = len(gfiles & x["picks"]) / len(gfiles)
        row[f"gold_parent_reach_{a}"] = (len(gparents & x["parents"]) / len(gparents)
                                         if gparents else 0.0)
    rows.append(row)

METRICS = ("recall30", "mrr30", "pool_cov", "shortlist_cov", "pick2",
           "gold_parent_reach")


def sign_test(wins, losses):
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def summarize(rs):
    out = {"n": len(rs)}
    for m in METRICS:
        d = [x[f"{m}_redistribute"] - x[f"{m}_dissipate"] for x in rs]
        w, l = sum(v > 1e-12 for v in d), sum(v < -1e-12 for v in d)
        out[m] = {a: round(sum(x[f"{m}_{a}"] for x in rs) / len(rs), 4)
                  for a in ARMS}
        out[m].update(redistribute_wins=w, dissipate_wins=l,
                      ties=len(rs) - w - l, sign_test_p=round(sign_test(w, l), 4))
    return out


summary = {"todos": n_todos, "todos_pool_changed": pool_changed,
           "all": summarize(rows),
           "main": summarize([x for x in rows if x["set"] == "main"]),
           "diagnostic": summarize([x for x in rows if x["set"] != "main"])}
print(json.dumps(summary, indent=1))
json.dump({"arms": ARMS, "links": "out/causal_edges.json (v4.3 graded)",
           "nodes": "out/v4_nodes.json", "reach_min": REACH_MIN,
           "pool": CHILD_REFLECT_POOL, "shortlist": FILE_SCORE_SLOTS,
           "picks_proxy": PICKS, "summary": summary, "items": rows},
          open(R / "ab_link_loss.json", "w"), indent=1)

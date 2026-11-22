"""Where do the eval_v7 gold chunks get lost? A stage-by-stage funnel of
Layer 2 for every arm of ``ab_walk_gold_v2.py`` (Enhanced-Ontology.md
§14.10). No LLM call: it reads that script's plan, Layer-2 cache and Tier-2
scores, and re-queries only the two first-stage lanes (local Qdrant; the
dense query vector comes from the FAU embedding gateway).

Per gold chunk (a question's gold chunk counts once; a stage is passed when
any of the question's sub-questions passes it), the first stage it misses:
  prior        its file is in no sub-question's prior
  lanes        outside the top 100 of both first-stage lanes (dense MaxSim
               over raw-text windows, BM25) inside the prior
  rrf          in a lane's top 100 but outside the RRF top 100 sent to the
               cross-encoder
  top20        in the RRF top 100, outside the top 20 after the
               cross-encoder rank is fused with the RRF rank
  tier2        dropped by the Tier-2 triage (the +T2 arms)
  merge        in a sub-question's top 20, cut when the question's
               selection keeps 20 chunks across its sub-questions
  selected     in the final selection

Diagnostics:
  - the lanes: each lane's top-100 hit rate on the reachable gold chunks and
    their deep ranks (lanes re-queried with limit DEEP);
  - the cross-encoder: gold chunks in the top 20 of the RRF order alone vs
    the live (fused cross-encoder) top 20 — rescued and pushed out;
  - budgets: gold chunks in the RRF top 50 / top 100, and in the union of
    the sub-questions' top 20s (no 20-chunk merge cap);
  - the selection's composition: gold, graded context (other topic chunks of
    the gold documents), within ±2 chunks of a gold chunk, elsewhere in a
    gold file, other files; and the precision ceiling min(gold, n) / n.

Run:  .venv/bin/python eval/test/ab_l2_funnel_v7.py   (after ab_walk_gold_v2)
Out:  eval/test/results/ab_l2_funnel_v7.json
"""
from __future__ import annotations

import json
import statistics as st
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ab_walk_gold_v2 as gv  # noqa: E402  (repo paths)
import run_v7  # noqa: E402

STAGES = ["prior", "lanes", "rrf", "top20", "tier2", "merge", "selected"]
PREFETCH, FUSED, DEEP = 100, 100, 3000


class FirstStage:
    """The live Layer-2 first stage, instrumented: lane lists with their
    payload keys, the RRF order, deep lane ranks."""

    def __init__(self):
        from qdrant_client.models import FieldCondition, Filter, MatchAny

        from agents.llm import get_raw_dense_embedder, get_raw_sparse_embedder
        from retrieval.layer2_retriever import (DENSE_VECTOR_NAME, RRF_K,
                                                SPARSE_VECTOR_NAME, l2_client)

        self.F, self.FC, self.MA = Filter, FieldCondition, MatchAny
        self.client, self.rrf_k = l2_client(), RRF_K
        self.dense, self.sparse = get_raw_dense_embedder(), get_raw_sparse_embedder()
        self.names = (DENSE_VECTOR_NAME, SPARSE_VECTOR_NAME)
        self._qv: dict[str, tuple] = {}

    def _vecs(self, todo):
        if todo not in self._qv:
            self._qv[todo] = (self.dense.embed_query(todo),
                              self.sparse.embed_query(todo))
        return self._qv[todo]

    def _lane(self, query, using, prior, limit):
        res = self.client.query_points(
            "chunks_raw", query=query, using=using, limit=limit,
            query_filter=self.F(must=[self.FC(key="ID",
                                              match=self.MA(any=prior))]),
            with_payload=["ID", "chunk_index"])
        return [f'{p.payload["ID"]}#{p.payload["chunk_index"]}'
                for p in res.points]

    def run(self, todo: str, prior: list[str]) -> dict:
        dv, sv = self._vecs(todo)
        dense = self._lane([dv], self.names[0], prior, PREFETCH) if dv is not None else []
        bm25 = self._lane(sv, self.names[1], prior, PREFETCH) if sv.indices else []
        deep_d = self._lane([dv], self.names[0], prior, DEEP) if dv is not None else []
        deep_s = self._lane(sv, self.names[1], prior, DEEP) if sv.indices else []
        rrf: dict[str, float] = {}
        for lane in (dense, bm25):
            for r, k in enumerate(lane, 1):
                rrf[k] = rrf.get(k, 0.0) + 1.0 / (self.rrf_k + r - 1)
        fused = sorted(rrf, key=lambda k: -rrf[k])[:FUSED]
        return {"dense": dense, "bm25": bm25, "fused": fused,
                "deep_dense": {k: r for r, k in enumerate(deep_d, 1)},
                "deep_bm25": {k: r for r, k in enumerate(deep_s, 1)}}


def main() -> None:
    res = json.loads((gv.R / "ab_walk_gold_v2.json").read_text())
    cache = json.loads(gv.CACHE.read_text())
    gold = {r["id"]: r for r in run_v7.load_rows()}
    live_t2 = {}
    for line in open(gv.R / f'{res["capture"]}.raw.jsonl', encoding="utf-8"):
        rec = json.loads(line)
        live_t2[rec["id"]] = {tr["todo"]: {f'{c["id"]}#{c["chunk_index"]}'
                                           for c in tr.get("chunks") or []}
                              for tr in rec["result"]["todo_results"]}
    plan, rows = res["plan"], {r["id"]: r for r in res["rows"]}

    fs = FirstStage()
    pairs = list(dict.fromkeys((p["todo"], tuple(pr)) for p in plan
                               for pr in p["priors"].values()))
    with ThreadPoolExecutor(4) as ex:
        runs = dict(zip(pairs, ex.map(lambda x: fs.run(x[0], list(x[1])),
                                      pairs)))
    print(f"{len(pairs)} (sub-question, prior) pairs re-queried", flush=True)

    def l2_top20(todo, prior):
        return [f'{h["id"]}#{h["chunk_index"]}'
                for h in cache[gv._key(todo, prior)]]

    def t2_kept(arm, qid, todo, prior):
        if arm == "v43-graph-lane+T2":
            return live_t2[qid][todo]
        q = cache["t2:" + gv._key(todo, prior)]
        hits = cache[gv._key(todo, prior)]
        chunks = [{**h, "quality": q[f'{h["id"]}#{h["chunk_index"]}'],
                   "pass": q[f'{h["id"]}#{h["chunk_index"]}'] >= 3}
                  for h in hits if f'{h["id"]}#{h["chunk_index"]}' in q]
        from agents.orchestrator import AgenticPipeline as AP
        kept, _ = AP._triage_chunks(chunks, {})
        return {f'{c["id"]}#{c["chunk_index"]}' for c in kept}

    out = {}
    consistency = []
    for arm in gv.ARMS:
        src = arm.removesuffix("+T2")
        lost = {s: 0 for s in STAGES}
        lane = {"dense": 0, "bm25": 0, "both": 0, "neither": 0,
                "deep_dense": [], "deep_bm25": []}
        rerank = {"rrf_top20": 0, "live_top20": 0, "rescued": 0,
                  "pushed_out": 0}
        budget = {"rrf_top50": 0, "rrf_top100": 0, "union_top20": 0}
        comp = {"gold": 0, "context": 0, "near_gold": 0, "gold_file": 0,
                "other_file": 0, "n": 0}
        ceilings, n_gold = [], 0
        for qid, g in gold.items():
            todos = [p for p in plan if p["id"] == qid]
            gchunks = g["_gold_chunks"]
            n_gold += len(gchunks)
            sel = rows[qid][arm]["selected_chunks"]
            for c in gchunks:
                fp = c.rsplit("#", 1)[0]
                reach = [p for p in todos if fp in p["priors"][src]]
                if not reach:
                    lost["prior"] += 1
                    continue
                fr = [runs[(p["todo"], tuple(p["priors"][src]))] for p in reach]
                in_d = any(c in f["dense"] for f in fr)
                in_s = any(c in f["bm25"] for f in fr)
                lane["both" if in_d and in_s else "dense" if in_d
                     else "bm25" if in_s else "neither"] += 1
                dd = [f["deep_dense"].get(c) for f in fr if f["deep_dense"].get(c)]
                ds = [f["deep_bm25"].get(c) for f in fr if f["deep_bm25"].get(c)]
                lane["deep_dense"].append(min(dd) if dd else None)
                lane["deep_bm25"].append(min(ds) if ds else None)
                in_fused = any(c in f["fused"] for f in fr)
                rrf20 = any(c in f["fused"][:20] for f in fr)
                budget["rrf_top50"] += any(c in f["fused"][:50] for f in fr)
                budget["rrf_top100"] += in_fused
                top20 = any(c in l2_top20(p["todo"], p["priors"][src])
                            for p in reach)
                rerank["rrf_top20"] += rrf20
                rerank["live_top20"] += top20
                rerank["rescued"] += top20 and not rrf20
                rerank["pushed_out"] += rrf20 and not top20
                budget["union_top20"] += top20
                if not (in_d or in_s):
                    lost["lanes"] += 1
                elif not in_fused:
                    lost["rrf"] += 1
                elif not top20:
                    lost["top20"] += 1
                elif arm.endswith("+T2") and not any(
                        c in t2_kept(arm, qid, p["todo"], p["priors"][src])
                        for p in reach):
                    lost["tier2"] += 1
                elif c not in sel:
                    lost["merge"] += 1
                else:
                    lost["selected"] += 1
            # consistency: the cached top 20 inside the re-queried RRF top 100
            if not arm.endswith("+T2"):
                for p in todos:
                    f = runs[(p["todo"], tuple(p["priors"][src]))]
                    t20 = l2_top20(p["todo"], p["priors"][src])
                    if t20:
                        consistency.append(
                            sum(k in set(f["fused"]) for k in t20) / len(t20))
            gs, ctx = set(gchunks), set(g["_context_chunks"])
            gidx = {}
            for c in gchunks:
                f_, i = c.rsplit("#", 1)
                gidx.setdefault(f_, []).append(int(i))
            for c in sel:
                f_, i = c.rsplit("#", 1)
                comp["n"] += 1
                if c in gs:
                    comp["gold"] += 1
                elif c in ctx:
                    comp["context"] += 1
                elif f_ in gidx and min(abs(int(i) - j) for j in gidx[f_]) <= 2:
                    comp["near_gold"] += 1
                elif f_ in gidx:
                    comp["gold_file"] += 1
                else:
                    comp["other_file"] += 1
            if sel:
                ceilings.append(min(len(gchunks), len(sel)) / len(sel))
        dd = [x for x in lane["deep_dense"] if x]
        ds = [x for x in lane["deep_bm25"] if x]
        reach_n = n_gold - lost["prior"]
        out[arm] = {
            "label": gv.LABELS[arm], "n_gold": n_gold,
            "first_loss": lost,
            "lanes": {"reachable": reach_n,
                      **{k: lane[k] for k in ("dense", "bm25", "both", "neither")},
                      "dense_deep_rank_median": st.median(dd) if dd else None,
                      "bm25_deep_rank_median": st.median(ds) if ds else None,
                      "dense_not_in_top3000": len(lane["deep_dense"]) - len(dd),
                      "bm25_not_in_top3000": len(lane["deep_bm25"]) - len(ds)},
            "rerank": rerank, "budget": budget,
            "selection": {**comp, "precision_ceiling": round(
                st.mean(ceilings), 3) if ceilings else None},
        }

    print(f"\ncached top 20 inside the re-queried RRF top 100: "
          f"{st.mean(consistency):.3f}")
    print("\n### first stage where a gold chunk is lost (of %d)" % n_gold)
    print("| arm | " + " | ".join(STAGES) + " |")
    print("|---" * (len(STAGES) + 1) + "|")
    for arm, o in out.items():
        print(f"| {o['label']} | " + " | ".join(
            str(o["first_loss"][s]) for s in STAGES) + " |")
    print("\n### lanes on the reachable gold chunks (top 100 each)")
    for arm, o in out.items():
        x = o["lanes"]
        print(f"{o['label']:45s} reach {x['reachable']:3d}  both {x['both']:3d}"
              f"  dense-only {x['dense']:3d}  bm25-only {x['bm25']:3d}  "
              f"neither {x['neither']:3d}  deep median d={x['dense_deep_rank_median']}"
              f" b={x['bm25_deep_rank_median']}")
    print("\n### cross-encoder (gold chunks in a sub-question's top 20)")
    for arm, o in out.items():
        x, b = o["rerank"], o["budget"]
        print(f"{o['label']:45s} RRF-only {x['rrf_top20']:3d}  live {x['live_top20']:3d}"
              f"  rescued {x['rescued']:3d}  pushed out {x['pushed_out']:3d}  | "
              f"RRF top50 {b['rrf_top50']:3d}  top100 {b['rrf_top100']:3d}")
    print("\n### the final selection's composition")
    for arm, o in out.items():
        x = o["selection"]
        n = x["n"] or 1
        print(f"{o['label']:45s} n {n:4d}  gold {x['gold']/n:.3f}  context "
              f"{x['context']/n:.3f}  ±2 of gold {x['near_gold']/n:.3f}  "
              f"gold file {x['gold_file']/n:.3f}  other {x['other_file']/n:.3f}"
              f"  ceiling {x['precision_ceiling']}")
    json.dump({"capture": res["capture"], "prefetch": PREFETCH,
               "fused": FUSED, "deep": DEEP,
               "consistency_top20_in_rrf100": round(st.mean(consistency), 3),
               "arms": out},
              open(gv.R / "ab_l2_funnel_v7.json", "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()

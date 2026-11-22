"""Ontology v2 vs v4.3 vs the vector-only lane, scored on the eval_v7 gold
(Enhanced-Ontology.md §14.9).

The recorded v4.3 run of one model (default gpt-oss-120b_v7, 24 questions)
fixes the sub-questions (TODOs) and, for the graph arms, each TODO's seeds,
causal direction and decade + author filters. Every arm's prior goes through
the live Layer 2 (hybrid + rerank + prior soft boost, top 20); the per-
question selection is the orchestrator's ``_best_chunks`` (fair select, top
20). Scored with the v7 scorer's own functions (``file_match_scores`` /
``chunk_match_scores``, k = 10) — on the CSV's selections they reproduce
every retrieval column of ``<model>_v7.csv``.

Arms (per TODO prior → Layer 2; labels in ``LABELS``):
  v2 — flat, 66 parents, no sub-themes (so no child selection):
    v2-walk-own-links    the v2 walk's top 30 files (the live v2 arm)
    v2-walk-v34-links    the same walk over the 18 v3.4 links
    v2-walk-v43-links    the same walk over the 39 v4.3 links
    v2-walk-cut          v2-walk-own-links cut to v4.3's live prior size
    v2-walk+L1-rrf       RRF (k = 60) of Layer 1 (top 50) and the walk, top 40
    v2-walk+L1-z         z-fusion of the same lanes, top 40
  v4.3 — 66 parents + 191 sub-themes:
    v43-walk             the live walk's file ranking, top 30 (before the
                         Reflector's child selection)
    v43-walk-cut         v43-walk cut to v4.3's live prior size
    v43-graph-lane       the live prior: the Reflector's per-sub-theme file
                         picks (Stage 5), or the Layer-1 alternate when it
                         picked none
    v43-graph-lane+T2    the recorded live selection (``<model>_v7.csv``)
  no graph lane (GRAPH_LANE=0):
    vector-only          the Layer-1 alternate (exact cosine over the 3,337
                         Descriptions, S0-decade-gated, top 40) is the prior
    vector-only+T2       vector-only plus Tier 2 and triage (no graph probe,
                         so only the BM25 rescue); the selection orders by
                         Tier-2 quality
All other arms skip Tier 2 (an LLM), so they compare on equal footing.

Tier 2 runs on the capture's model and provider; its scores and the Layer-2
hits are cached (``ab_walk_gold_v2.cache.json``), so a rerun makes no LLM
call.

Run:  .venv/bin/python eval/test/ab_walk_gold_v2.py
Out:  eval/test/results/ab_walk_gold_v2.json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_v7  # noqa: E402  (repo paths)

R = REPO / "eval/test/results"
CACHE = R / "ab_walk_gold_v2.cache.json"
K = 10
WALK_K = 30
LABELS = {
    "v2-walk-own-links": "v2 walk, own 23 links (the v2 arm)",
    "v2-walk-v34-links": "v2 walk, v3.4 links",
    "v2-walk-v43-links": "v2 walk, v4.3 links",
    "v2-walk-cut": "v2 walk, cut to v4.3's prior size",
    "v2-walk+L1-rrf": "v2 walk + Layer 1, RRF fusion",
    "v2-walk+L1-z": "v2 walk + Layer 1, z-fusion",
    "v43-walk": "v4.3 walk only (before child selection)",
    "v43-walk-cut": "v4.3 walk only, cut to its prior size",
    "v43-graph-lane": "v4.3 graph lane (child selection)",
    "v43-graph-lane+T2": "v4.3 graph lane + Tier 2 (live run)",
    "vector-only": "Vector only (Layer 1 → Layer 2)",
    "vector-only+T2": "Vector only + Tier 2",
}
ARMS = list(LABELS)
PRIOR_ARMS = [a for a in ARMS if not a.endswith("+T2")]
WALK_LINKS = {"v2-walk-own-links": "own23", "v2-walk-v34-links": "v34links",
              "v2-walk-v43-links": "v43links"}
METRICS = [("precision", "P"), ("recall", "R"), ("f1", "F1"),
           ("hit_rate_at_k", "Hit@10"), ("mrr", "MRR")]
CONTRASTS = [
    ("v43-walk", "v2-walk-own-links"),       # the walk's file ranking alone
    ("v43-graph-lane", "v43-walk-cut"),      # child selection vs a cut
    *(("v43-graph-lane", a) for a in ARMS if a.startswith("v2-")),
    ("v43-graph-lane", "vector-only"),
    ("v2-walk-own-links", "vector-only"),
    ("v43-graph-lane+T2", "vector-only+T2"),
    ("vector-only+T2", "vector-only"),
]


def _key(todo: str, prior: list[str]) -> str:
    return hashlib.sha1((todo + "\n" + "\n".join(prior)).encode()).hexdigest()


def _top(scores: dict, k: int) -> list[str]:
    return [f for f, _ in sorted(scores.items(),
                                 key=lambda kv: (-kv[1], kv[0]))][:k]


def _round_robin(lists: list[list[str]]) -> list[str]:
    out, i = [], 0
    while any(i < len(x) for x in lists):
        for x in lists:
            if i < len(x) and x[i] not in out:
                out.append(x[i])
        i += 1
    return out


class Lanes:
    """Layer 2 + Tier 2 with a JSON cache (hits without text, Tier-2
    scores by chunk key)."""

    def __init__(self, pipe):
        self.pipe = pipe
        self.cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
        self.lock = threading.Lock()

    def _save(self, key: str, value) -> None:
        with self.lock:
            self.cache[key] = value
            CACHE.write_text(json.dumps(self.cache))

    def _hits(self, todo: str, prior: list[str]) -> list[dict]:
        from agents.orchestrator import AgenticPipeline as AP

        w = {fp: 1.0 / (AP.PRIOR_RRF_K + r) for r, fp in enumerate(prior, 1)}
        return [h.__dict__ for h in self.pipe.vector_agent.layer2_chunks(
            todo, prior_files=prior, prior_weights=w, top_k=20, rerank=True)]

    @staticmethod
    def _slim(hits: list[dict]) -> list[dict]:
        return [{"id": h["id"], "chunk_index": h["chunk_index"],
                 "score": h["score"], "lexical_rank": h.get("lexical_rank")}
                for h in hits]

    def layer2(self, todo: str, prior: list[str]) -> list[dict]:
        key = _key(todo, prior)
        if key not in self.cache:
            self._save(key, self._slim(self._hits(todo, prior)))
        return self.cache[key]

    def tier2(self, todo: str, prior: list[str]) -> list[dict]:
        """The live run_todo tail: Tier 2 on the 20 chunks, then triage
        (no graph probe chunks on the vector-only lane)."""
        key = "t2:" + _key(todo, prior)
        if key not in self.cache or _key(todo, prior) not in self.cache:
            full = self._hits(todo, prior)
            scored = self.pipe.reflector.score_tier2_chunks(todo, full)
            self._save(_key(todo, prior), self._slim(full))
            self._save(key, {f'{c["id"]}#{c["chunk_index"]}': c["quality"]
                             for c in scored})
        q = self.cache[key]
        chunks = []
        for h in self.cache[_key(todo, prior)]:
            qual = q.get(f'{h["id"]}#{h["chunk_index"]}')
            if qual is not None:
                chunks.append({**h, "quality": qual, "pass": qual >= 3})
        kept, _ = self.pipe._triage_chunks(chunks, {})
        return kept


def build_priors(recs, pipe):
    """Per TODO: the graph arms' priors (recorded seeds and filters) and the
    vector-only prior (the live GRAPH_LANE=0 path)."""
    import numpy as np
    from qdrant_client import QdrantClient

    import ab_walk_v2 as ab

    emb = ab.get_dense_embedder()
    ids, mat = ab.description_matrix()
    pos = {fp: j for j, fp in enumerate(ids)}
    meta = ab.description_payloads(
        QdrantClient(url=os.getenv("QDRANT_URL"),
                     api_key=os.getenv("QDRANT_API_KEY"), timeout=120),
        os.getenv("QDRANT_DESCRIPTIONS_COLLECTION", "descriptions"))
    plan = []
    pipe.graph_lane = False
    for qid, rec in recs.items():
        for tr in rec["result"]["todo_results"]:
            g, todo = tr["graph"], tr["todo"]
            seeds = [s["concept_id"] for s in g.get("seeds") or []]
            decades = (g.get("decade_filter") or {}).get("decades") or None
            authors = g.get("author_filter") or []
            direction = g.get("causal_direction") or "none"
            qvec = emb.embed_query(todo)
            qcos = ab.query_file_cosines(qvec)
            q = np.asarray(qvec, dtype=np.float32)
            cos = mat @ (q / (np.linalg.norm(q) or 1.0))
            order = list(np.argsort(-cos))
            if decades:          # Layer 1 for the fusion arms (§14.4)
                order = [j for j in order if ab._in_decades(
                    (meta.get(ids[j]) or {}).get("Year"), decades)] or order
            l1 = [ids[j] for j in order[:ab.L1_K]]
            priors = {}
            for arm, links in WALK_LINKS.items():
                s = ab.ARMS[links]
                m, *_ = ab.gated_walk(s, todo, qcos, seeds, direction,
                                      decades, authors)
                fs = ab.GraphWalker.files_from_masses(s, m, file_weight=qcos)
                priors[arm] = _top(fs, WALK_K)
                if links == "own23":
                    ranked = sorted(fs.items(), key=lambda kv: (-kv[1], kv[0]))
                    priors["v2-walk+L1-rrf"] = ab.rrf(l1, priors[arm])
                    priors["v2-walk+L1-z"] = ab.zfuse(
                        l1, dict(ranked[:WALK_K]), cos, pos)
            v43w = _top(g["walk"].get("file_scores") or {}, WALK_K)
            if tr["prior_info"]["source"] == "graph_picks":
                live = list(tr["prior_files"])
            else:      # the Layer-1 alternate under the graph lane's decades
                hits, _ = pipe.vector_agent.layer1(todo, decades=decades)
                live = list(dict.fromkeys(
                    h["filepath"] for h in hits if h.get("filepath")
                ))[:pipe.vector_agent.prior_top_k]
                assert live[:15] == tr["prior_files"][:15], qid
            vec, _w, _info, _l1 = pipe._prior(
                todo, pipe._no_graph_result(todo))
            n = min(len(live), WALK_K)
            priors.update({"v2-walk-cut": priors["v2-walk-own-links"][:n],
                           "v43-walk": v43w, "v43-walk-cut": v43w[:n],
                           "v43-graph-lane": live, "vector-only": vec})
            plan.append({"id": qid, "todo": todo,
                         "v43_prior_source": tr["prior_info"]["source"],
                         "priors": {a: priors[a] for a in PRIOR_ARMS}})
    pipe.graph_lane = True
    return plan


def score_rows(plan, lanes, gold, csv_rows):
    from agents.orchestrator import AgenticPipeline as AP
    from matching import chunk_match_scores, file_match_scores

    rows = []
    for qid in dict.fromkeys(p["id"] for p in plan):
        g = gold[qid]
        todos = [p for p in plan if p["id"] == qid]
        row = {"id": qid, "n_todos": len(todos),
               "v43_prior_sources": [p["v43_prior_source"] for p in todos]}
        gc = g["_gold_chunks"]

        def scored(files, chunks):
            return {"files": file_match_scores(files, g["_gold_files"], k=K),
                    "chunks": chunk_match_scores(
                        chunks, gc, g["_context_chunks"], k=K)}

        for arm in ARMS:
            if arm == "v43-graph-lane+T2":
                c = csv_rows[qid]
                sel_f = json.loads(c["selected_files"])
                sel_c = json.loads(c["selected_chunks"])
                row[arm] = {"final": scored(sel_f, sel_c),
                            "selected_chunks": sel_c}
                continue
            src = arm.removesuffix("+T2")
            prior = _round_robin([p["priors"][src] for p in todos])
            reach = (sum(1 for x in gc if x.split("#")[0] in set(prior))
                     / len(gc)) if gc else None
            per_todo = [{"chunks": (lanes.tier2 if arm.endswith("+T2")
                                    else lanes.layer2)(p["todo"],
                                                       p["priors"][src])}
                        for p in todos]
            best = AP._best_chunks(per_todo, fair_select=True)
            sel_c = list(dict.fromkeys(f'{c["id"]}#{c["chunk_index"]}'
                                       for c in best))
            sel_f = list(dict.fromkeys(c["id"] for c in best))
            row[arm] = {"prior": {"files": file_match_scores(
                            prior, g["_gold_files"], k=K),
                            "gold_chunks_reachable": reach,
                            "size": len(prior)},
                        "final": scored(sel_f, sel_c),
                        "selected_chunks": sel_c}
        rows.append(row)
    return rows


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def summarize(rows):
    from scipy.stats import wilcoxon

    def v(r, arm, kind, m, level="final"):
        return r[arm][level][kind].get(m)

    table = {}
    for arm in ARMS:
        t = {kind: {s: round(_mean(v(r, arm, kind, m) for r in rows), 3)
                    for m, s in METRICS} for kind in ("files", "chunks")}
        if "prior" in rows[0][arm]:
            t["prior_files"] = {s: round(_mean(
                v(r, arm, "files", m, "prior") for r in rows), 3)
                for m, s in METRICS}
            t["prior_gold_chunks_reachable"] = round(_mean(
                r[arm]["prior"]["gold_chunks_reachable"] for r in rows), 3)
            t["prior_size"] = round(_mean(
                r[arm]["prior"]["size"] for r in rows), 1)
        table[arm] = t

    tests = {}
    rnd = random.Random(0)
    for a, b in CONTRASTS:
        res = []
        for kind in ("files", "chunks"):
            for m, s in METRICS:
                d = [v(r, a, kind, m) - v(r, b, kind, m) for r in rows]
                boots = sorted(_mean([d[rnd.randrange(len(d))] for _ in d])
                               for _ in range(10000))
                nz = [x for x in d if abs(x) > 1e-12]
                p = float(wilcoxon(nz).pvalue) if nz else 1.0
                res.append({"level": kind, "metric": s,
                            "delta": round(_mean(d), 3),
                            "ci95": [round(boots[250], 3),
                                     round(boots[9750], 3)],
                            "p": round(p, 4),
                            "wins": sum(x > 1e-12 for x in d),
                            "losses": sum(x < -1e-12 for x in d)})
        for x, ph in zip(res, _holm([x["p"] for x in res])):
            x["p_holm"] = round(ph, 4)
        tests[f"{a} vs {b}"] = res
    return table, tests


def print_tables(table, tests):
    for kind in ("files", "chunks"):
        print(f"\n### gold {kind} (final selection, k = {K})")
        print("| arm | " + " | ".join(s for _, s in METRICS) + " |")
        print("|---" * (len(METRICS) + 1) + "|")
        for arm in ARMS:
            print(f"| {LABELS[arm]} | " + " | ".join(
                f"{table[arm][kind][s]:.3f}" for _, s in METRICS) + " |")
    print("\n### paired (24 questions): Δ [95% CI], Wilcoxon p (Holm), W/L")
    for name, res in tests.items():
        print(f"\n{name}")
        for x in res:
            print(f"  {x['level']:6s} {x['metric']:6s} Δ {x['delta']:+.3f} "
                  f"[{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}]  "
                  f"p={x['p']:.3f} ({x['p_holm']:.3f})  "
                  f"{x['wins']}/{x['losses']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt-oss-120b")
    ap.add_argument("--provider", default="fau")
    args = ap.parse_args()
    csv.field_size_limit(sys.maxsize)

    pipe, _ = run_v7.build_pipeline(args.model, args.provider)
    gold = {r["id"]: r for r in run_v7.load_rows()}
    recs = {}
    for line in open(R / f"{args.model}_v7.raw.jsonl", encoding="utf-8"):
        rec = json.loads(line)
        recs[rec["id"]] = rec                   # the last run per question
    csv_rows = {r["id"]: r for r in csv.DictReader(
        open(R / f"{args.model}_v7.csv", encoding="utf-8"))}

    plan = build_priors(recs, pipe)
    lanes = Lanes(pipe)
    # the vector-only lane's Layer 2 runs inside its Tier-2 job (Tier 2
    # needs the chunk texts the cache does not keep)
    jobs = list(dict.fromkeys(
        (p["todo"], tuple(pri)) for p in plan
        for arm, pri in p["priors"].items() if arm != "vector-only"))
    print(f"{len(recs)} questions, {len(plan)} TODOs, {len(jobs)} distinct "
          f"Layer-2 jobs ({sum(_key(t, list(p)) in lanes.cache for t, p in jobs)}"
          f" cached)", flush=True)
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda p: lanes.tier2(p["todo"],
                                          p["priors"]["vector-only"]), plan))
        list(ex.map(lambda j: lanes.layer2(j[0], list(j[1])), jobs))

    rows = score_rows(plan, lanes, gold, csv_rows)
    table, tests = summarize(rows)
    print_tables(table, tests)
    json.dump({"capture": f"{args.model}_v7", "k": K, "walk_k": WALK_K,
               "labels": LABELS, "table": table, "tests": tests,
               "plan": plan, "rows": rows},
              open(R / "ab_walk_gold_v2.json", "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()

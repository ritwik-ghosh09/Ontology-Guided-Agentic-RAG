"""Tier 2 with two judges on the v4.3 graph lane (Enhanced-Ontology.md
§14.12): does a second Reflector improve chunk recall and precision over
gpt-oss-120b?

The v4.3 graph lane's 42 sub-questions × their 20 Layer-2 chunks (the
``ab_walk_gold_v2.py`` replay of the live prior) are split by the live
batch plan — 5 calls of 4 distinct chunks per sub-question, no chunk in two
calls — and every call carries exactly the live Tier-2 prompt
(``ReflectorAgent._TIER2_SYSTEM`` + ``tier2_user_message``: the
sub-question, the numbered raw chunk texts at TIER2_CHUNK_MAX_CHARS, the
rubric; no title, id, rank or score). Judges:
  gpt-oss-120b   the live model (FAU), one call per batch (cached)
  second judge   scores entered per batch (``show`` / ``record``)
Each judge's scores go through the live triage (>= 3 + rescue: the graph
probe or BM25 rank <= 10) and the stricter ">= 4, floor 2 at >= 3"
(§14.11), then the orchestrator's selection (``_best_chunks``, 20).
Scored with the v7 scorer's functions; paired Wilcoxon (Holm).

Commands:
  build              batches → BATCHES (texts for display; not a result)
  llm                gpt-oss-120b over every batch (cached)
  show N             print batch N exactly as the judge reads it
  record N s1..sk    store the second judge's scores for batch N
  eval               tables → eval/test/results/ab_tier2_judges_v7.json
"""
from __future__ import annotations

import csv
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ab_walk_gold_v2 as gv  # noqa: E402  (repo paths)

BATCHES = gv.R / "ab_tier2_judges_v7.batches.json"
LLM = gv.R / "ab_tier2_judges_v7.llm.json"
SECOND = gv.R / "ab_tier2_judges_v7.second.json"
OUT = gv.R / "ab_tier2_judges_v7.json"
ARM = "v43-graph-lane"


def _pipe():
    import run_v7

    return run_v7.build_pipeline("gpt-oss-120b", "fau")[0]


def build() -> None:
    import ab_tier2_triage_v7 as tt
    from agents.reflector_agent import TIER2_CHUNK_MAX_CHARS, TIER2_MAX_CONCURRENT
    from retrieval.text_windows import best_windows

    refl = _pipe().reflector
    budget = refl._tier2_budget_chars()
    cap = min(TIER2_CHUNK_MAX_CHARS, budget)
    res = json.loads((gv.R / "ab_walk_gold_v2.json").read_text())
    cache = json.loads(gv.CACHE.read_text())
    todos = []
    for p in res["plan"]:
        hits = cache[gv._key(p["todo"], p["priors"][ARM])][:20]
        todos.append((p["id"], p["todo"], hits))
    texts = tt.chunk_texts({f'{h["id"]}#{h["chunk_index"]}'
                            for _, _, hs in todos for h in hs})
    batches = []
    for qid, todo, hits in todos:
        keys = [f'{h["id"]}#{h["chunk_index"]}' for h in hits]
        shown = [best_windows(texts[k][0], todo, cap) for k in keys]
        n = len(keys)
        plan = refl._tier2_batches(
            [len(x) + 200 for x in shown], budget,
            math.ceil(n / math.ceil(n / TIER2_MAX_CONCURRENT)))
        for b in plan:
            batches.append({"n": len(batches), "id": qid, "todo": todo,
                            "keys": [keys[i] for i in b],
                            "texts": [shown[i] for i in b]})
    BATCHES.write_text(json.dumps(batches, ensure_ascii=False))
    print(f"{len(batches)} batches over {len(todos)} sub-questions "
          f"({sum(len(b['keys']) for b in batches)} chunks)")


def llm() -> None:
    from agents.reflector_agent import ChunkScores

    refl = _pipe().reflector
    batches = json.loads(BATCHES.read_text())
    done = json.loads(LLM.read_text()) if LLM.exists() else {}

    def one(b):
        if str(b["n"]) in done:
            return b["n"], done[str(b["n"])]
        res = refl.llm.structured(
            refl._current_model(), refl._TIER2_SYSTEM,
            refl.tier2_user_message(b["todo"], b["texts"]), ChunkScores,
            temperature=refl.temperature)
        by = {v.chunk: v.score for v in (res.verdicts if res else [])}
        return b["n"], [by.get(i + 1) for i in range(len(b["texts"]))]

    with ThreadPoolExecutor(6) as ex:
        for n, sc in ex.map(one, batches):
            done[str(n)] = sc
            LLM.write_text(json.dumps(done))
    print(f"{len(done)} batches scored; missing verdicts: "
          f"{sum(s is None for v in done.values() for s in v)}")


def show(n: int) -> None:
    from agents.reflector_agent import ReflectorAgent

    b = json.loads(BATCHES.read_text())[n]
    print(f"=== batch {n} ===")
    print(ReflectorAgent.tier2_user_message(b["todo"], b["texts"]))


def record(n: int, scores: list[int]) -> None:
    b = json.loads(BATCHES.read_text())[n]
    assert len(scores) == len(b["keys"]) and all(1 <= s <= 5 for s in scores)
    done = json.loads(SECOND.read_text()) if SECOND.exists() else {}
    done[str(n)] = scores
    SECOND.write_text(json.dumps(done))
    print(f"batch {n}: {scores} ({len(done)} recorded)")


def evaluate() -> None:
    import ab_tier2_triage_v7 as tt
    import run_v7
    from scipy.stats import wilcoxon

    from agents.orchestrator import AgenticPipeline as AP
    from matching import chunk_match_scores, file_match_scores

    csv.field_size_limit(sys.maxsize)
    gold = {r["id"]: r for r in run_v7.load_rows()}
    batches = json.loads(BATCHES.read_text())
    judges = {"gpt-oss-120b": json.loads(LLM.read_text()),
              "second judge": json.loads(SECOND.read_text())}
    assert all(len(j) == len(batches) for j in judges.values()), \
        {k: len(v) for k, v in judges.items()}
    res = json.loads((gv.R / "ab_walk_gold_v2.json").read_text())
    cache = json.loads(gv.CACHE.read_text())
    probes = {}
    for line in open(gv.R / f'{res["capture"]}.raw.jsonl', encoding="utf-8"):
        rec = json.loads(line)
        for tr in rec["result"]["todo_results"]:
            probes[(rec["id"], tr["todo"])] = (tr.get("graph") or {}).get(
                "probe_chunks") or {}
    live_csv = {r["id"]: r for r in csv.DictReader(
        open(gv.R / f'{res["capture"]}.csv', encoding="utf-8"))}

    scores = {j: {} for j in judges}
    for j, d in judges.items():
        for b in batches:
            for k, s in zip(b["keys"], d[str(b["n"])]):
                scores[j][(b["id"], b["todo"], k)] = 4 if s is None else s

    # chunk-level discrimination and agreement
    rows = [(key, key[2] in set(gold[key[0]]["_gold_chunks"]))
            for key in scores["gpt-oss-120b"]]
    disc = {}
    for j in judges:
        pos = [scores[j][k] for k, g in rows if g]
        neg = [scores[j][k] for k, g in rows if not g]
        disc[j] = {"auc_gold_vs_other": round(tt.auc(pos, neg), 3),
                   "gold_mean": round(sum(pos) / len(pos), 2),
                   "other_mean": round(sum(neg) / len(neg), 2),
                   **{f"gold>={t}": round(sum(x >= t for x in pos) / len(pos), 3)
                      for t in (3, 4, 5)},
                   **{f"other>={t}": round(sum(x >= t for x in neg) / len(neg), 3)
                      for t in (3, 4, 5)}}
    a = [scores["gpt-oss-120b"][k] for k, _ in rows]
    b = [scores["second judge"][k] for k, _ in rows]
    agree = {"exact": round(sum(x == y for x, y in zip(a, b)) / len(a), 3),
             "within_1": round(sum(abs(x - y) <= 1 for x, y in zip(a, b)) / len(a), 3),
             "qwk": round(tt.qwk(a, b), 3)}

    # selection-level metrics per judge × triage policy
    plan = res["plan"]
    pols = {"live: >=3 + rescue": (3, True, None),
            ">=4, floor 2 at >=3": (4, False, 2)}
    per_q, table = {}, {}

    def metrics(sel_c, qid):
        g = gold[qid]
        sel_f = list(dict.fromkeys(c.rsplit("#", 1)[0] for c in sel_c))
        return {"n": len(sel_c),
                "files": file_match_scores(sel_f, g["_gold_files"], k=gv.K),
                "chunks": chunk_match_scores(sel_c, g["_gold_chunks"],
                                             g["_context_chunks"], k=gv.K)}

    for qid in gold:
        c = live_csv[qid]
        per_q.setdefault(("live run (old prompt)", "live: >=3 + rescue"), []).append(
            metrics(json.loads(c["selected_chunks"]), qid))
    for j in judges:
        for pol, (thr, resc, floor) in pols.items():
            for qid in gold:
                trs = []
                for p in (p for p in plan if p["id"] == qid):
                    hits = cache[gv._key(p["todo"], p["priors"][ARM])][:20]
                    ch = [{**h, "quality": scores[j][(qid, p["todo"],
                                                      f'{h["id"]}#{h["chunk_index"]}')]}
                          for h in hits]
                    trs.append({"chunks": tt.triage(ch, probes[(qid, p["todo"])],
                                                    thr, resc, floor)})
                best = AP._best_chunks(trs, fair_select=True)
                sel = list(dict.fromkeys(f'{x["id"]}#{x["chunk_index"]}' for x in best))
                per_q.setdefault((j, pol), []).append(metrics(sel, qid))
    for (j, pol), res_q in per_q.items():
        t = {kind: {s: round(sum(r[kind].get(m, 0.0) for r in res_q) / len(res_q), 3)
                    for m, s in gv.METRICS} for kind in ("chunks", "files")}
        t["selected"] = round(sum(r["n"] for r in res_q) / len(res_q), 1)
        table[f"{j} | {pol}"] = t
    tests = {}
    for pol in pols:
        A, B = per_q[("second judge", pol)], per_q[("gpt-oss-120b", pol)]
        out = []
        for kind in ("chunks", "files"):
            for m, s in gv.METRICS:
                d = [x[kind].get(m, 0.0) - y[kind].get(m, 0.0) for x, y in zip(A, B)]
                nz = [x for x in d if abs(x) > 1e-12]
                out.append({"level": kind, "metric": s,
                            "delta": round(sum(d) / len(d), 3),
                            "p": round(float(wilcoxon(nz).pvalue), 4) if nz else 1.0,
                            "wins": sum(x > 1e-12 for x in d),
                            "losses": sum(x < -1e-12 for x in d)})
        for x, ph in zip(out, gv._holm([x["p"] for x in out])):
            x["p_holm"] = round(ph, 4)
        tests[f"second judge vs gpt-oss-120b | {pol}"] = out
    json.dump({"n_batches": len(batches), "discrimination": disc,
               "agreement": agree, "table": table, "tests": tests},
              open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps({"discrimination": disc, "agreement": agree}, indent=1))
    print("| judge | policy | sel. | chunk P | R | F1 | Hit@10 | MRR | file P | file R | file F1 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for name, t in table.items():
        j, pol = name.split(" | ")
        c, f = t["chunks"], t["files"]
        print(f"| {j} | {pol} | {t['selected']} | {c['P']:.3f} | {c['R']:.3f} | "
              f"{c['F1']:.3f} | {c['Hit@10']:.3f} | {c['MRR']:.3f} | {f['P']:.3f} | "
              f"{f['R']:.3f} | {f['F1']:.3f} |")
    for name, out in tests.items():
        print(f"\n{name}")
        for x in out:
            print(f"  {x['level']:6s} {x['metric']:6s} Δ {x['delta']:+.3f}  "
                  f"p={x['p']:.3f} ({x['p_holm']:.3f})  {x['wins']}/{x['losses']}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build":
        build()
    elif cmd == "llm":
        llm()
    elif cmd == "show":
        show(int(sys.argv[2]))
    elif cmd == "record":
        record(int(sys.argv[2]), [int(x) for x in sys.argv[3:]])
    elif cmd == "eval":
        evaluate()

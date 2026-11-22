"""Tier 2 in 2 calls instead of 5: do larger batches change chunk recall or
precision? (user, 2026-11-10: size the batches by the model's context
window, aim at 2 calls per sub-question)

Inputs (fixed, no retrieval): the 20 Layer-2 chunks of
  v7       42 sub-questions of the v4.3 graph lane (ab_tier2_judges_v7
           batches: keys + texts at TIER2_CHUNK_MAX_CHARS, Layer-2 order
           from the ab_walk_gold_v2 cache)
  v7_ext   49 sub-questions of the GPT-6.1-Sol session run (texts exactly as
           recorded in its Tier-2 requests, mapped back to chunk ids through
           the corpus; Layer-2 order unknown for dropped chunks, so the
           recorded order stands in — identical in every arm)
Arms, one model at a time (pinned to FAU like run_v7_ext_retrieval.py), the
live prompt, schema and temperature:
  c5    the live plan: ``_tier2_batches`` with ceil(n / ceil(n / 6)) = 5 calls
  c2    the same planner with 2 calls (split further when a batch would
        exceed the model's budget, as live)
  c5r   5 calls of the same sizes, chunks shuffled into other batches
        (seeded): the re-batching noise floor at the live size
Each arm's scores go through the live strict triage (>= 4, floor 2 at 3;
a missing verdict = the optimistic fallback 4) and ``_best_chunks``
(fair select, file cap 2), scored with the runner's chunk_match_scores.

Result (2026-11-10). The user stopped the run partway:
  gpt-oss-120b, c5 and c2 on all 91 sub-questions, c5r on 11 sub-questions:
    chunk P .358 → .375 and R .531 → .548 (both CIs span 0), gold AUC
    .847 → .869, 0 null replies, 22 s a call against 12 s. Agreement
    with c5 is QWK .76 (c5r vs c5: .74), so c2 differs from c5 no more
    than re-batching does.
  DeepSeek-V4-Flash, 11 sub-questions: the 10-chunk calls took a median
    131 s, over the client's 90 s call timeout; 13 % null replies
    against 8.5 %.
  Phi-4-mini: not reached.
  Adopted: TIER2_CALLS_BY_MODEL = {gpt-oss-120b: 2}; every other model
  keeps 5 calls.

Commands:
  build                 inputs → RESULTS/ab_tier2_calls.inputs.json
  run --model oss|deepseek|phi   score every arm (cached per batch)
  eval                  tables → RESULTS/ab_tier2_calls.json
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import math
import random
import re
import statistics as st
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
RESULTS = REPO / "eval/test/results"
INPUTS = RESULTS / "ab_tier2_calls.inputs.json"
OUT = RESULTS / "ab_tier2_calls.json"
MODELS = {"oss": "gpt-oss-120b",
          "deepseek": "deepseek-ai/DeepSeek-V4-Flash-0731",
          "phi": "Microsoft/Phi-4-mini-instruct"}
ARMS = ("c5", "c2", "c5r")
FILE_CAP = 2


def _h(*parts) -> str:
    return hashlib.sha1("\n".join(map(str, parts)).encode()).hexdigest()


# --------------------------------------------------------------------- #
# build
# --------------------------------------------------------------------- #
def _v7_inputs() -> list[dict]:
    import ab_walk_gold_v2 as gv

    batches = json.loads((RESULTS / "ab_tier2_judges_v7.batches.json").read_text())
    text = {(b["id"], b["todo"], k): x for b in batches
            for k, x in zip(b["keys"], b["texts"])}
    res = json.loads((RESULTS / "ab_walk_gold_v2.json").read_text())
    cache = json.loads(gv.CACHE.read_text())
    out = []
    for p in res["plan"]:
        hits = cache[gv._key(p["todo"], p["priors"]["v43-graph-lane"])][:20]
        keys = [f'{h["id"]}#{h["chunk_index"]}' for h in hits]
        out.append({"set": "v7", "id": p["id"], "todo": p["todo"], "keys": keys,
                    "texts": [text[(p["id"], p["todo"], k)] for k in keys],
                    "l2_score": [h["score"] for h in hits]})
    return out


def _v7ext_inputs() -> list[dict]:
    """The session run's Tier-2 requests: texts as recorded, chunk ids by
    the chunk's whitespace-normalised text (a windowed chunk by its first
    window inside the long chunks); a duplicate text resolves to the id the
    run kept."""
    sys.path.insert(0, str(REPO / "ingestion"))
    from run_ingestion import parse_markdown

    norm = lambda s: re.sub(r"\s+", " ", s).strip()  # noqa: E731
    split = re.compile(r"^\[(\d+)\]$", re.M)
    base = RESULTS / "gpt-6-1-sol-eval_v7_ext"
    todos: dict = collections.OrderedDict()
    for line in base.with_suffix(".llm.jsonl").open():
        c = json.loads(line)
        if c["schema_name"] != "ChunkScores":
            continue
        u = c["user"]
        q = u.split("\n", 1)[0][len("Sub-question: "):]
        parts = split.split(u.split(
            "Chunks (score each against the sub-question):", 1)[1])
        t = todos.setdefault((c["sample"], q), {
            "set": "v7_ext", "id": c["sample"], "todo": q, "texts": []})
        t["texts"] += [parts[i + 1].strip() for i in range(1, len(parts) - 1, 2)]
    prefix, longs = collections.defaultdict(list), []
    for f in sorted((REPO / "dta_corpus").rglob("*.md")):
        rel = str(f.relative_to(REPO))
        d = parse_markdown(rel)
        for ch in (d.chunks if d else []):
            nt = norm(ch.text)
            prefix[nt[:300]].append(f"{rel}#{ch.index}")
            if len(ch.text) > 11000:
                longs.append((f"{rel}#{ch.index}", nt))
    kept = collections.defaultdict(set)
    for line in base.with_suffix(".raw.jsonl").open():
        r = json.loads(line)
        for tr in (r["result"] or {}).get("todo_results", []):
            kept[(r["id"], tr["todo"])] |= {
                f'{c["id"]}#{c["chunk_index"]}' for c in tr["chunks"]}
    for t in todos.values():
        t["keys"] = []
        for x in t["texts"]:
            nx = norm(x)
            cand = prefix.get(nx[:300]) if " […] " not in x else None
            if not cand:
                needle = norm(x.split(" […] ")[0])[:400]
                cand = [k for k, nt in longs if needle in nt]
            if not cand:
                raise ValueError(f"unmatched chunk text in {t['id']}")
            mine = [k for k in cand if k in kept[(t["id"], t["todo"])]]
            t["keys"].append((mine or cand)[0])
        t["l2_score"] = [-i for i in range(len(t["keys"]))]
    return list(todos.values())


def build() -> None:
    import run_v7
    from v6_data import load_v6

    todos = _v7_inputs() + _v7ext_inputs()
    gold = {}
    for r in run_v7.load_rows() + load_v6(path=REPO / "eval/eval_v7_ext.csv"):
        gold[r["id"]] = {"gold": r["_gold_chunks"], "context": r["_context_chunks"]}
    INPUTS.write_text(json.dumps({"todos": todos, "gold": gold},
                                 ensure_ascii=False))
    for s in ("v7", "v7_ext"):
        ts = [t for t in todos if t["set"] == s]
        print(f"{s}: {len(ts)} sub-questions, {len({t['id'] for t in ts})} items, "
              f"{sum(len(t['keys']) for t in ts)} chunks, gold among them "
              f"{sum(k in gold[t['id']]['gold'] for t in ts for k in t['keys'])}")


# --------------------------------------------------------------------- #
# run
# --------------------------------------------------------------------- #
def shown(todo: dict, budget: int) -> list[str]:
    """The chunk texts at the model's cap, min(TIER2_CHUNK_MAX_CHARS,
    budget) — the recorded 12k texts unchanged for gpt-oss / DeepSeek; for
    a smaller window (Phi-4-mini) their best windows (the live code windows
    the full chunk)."""
    from agents.reflector_agent import TIER2_CHUNK_MAX_CHARS
    from retrieval.text_windows import best_windows

    cap = min(TIER2_CHUNK_MAX_CHARS, budget)
    return [best_windows(x, todo["todo"], cap) for x in todo["texts"]]


def plans(refl, todo: dict, budget: int) -> dict[str, list[list[int]]]:
    from agents.reflector_agent import TIER2_MAX_CONCURRENT

    lens = [len(x) + 200 for x in shown(todo, budget)]
    n = len(lens)
    c5 = refl._tier2_batches(lens, budget, math.ceil(
        n / math.ceil(n / TIER2_MAX_CONCURRENT)))
    c2 = refl._tier2_batches(lens, budget, 2)
    # same batch sizes as c5, other neighbours (the first seeded shuffle
    # whose batches stay within the budget)
    rnd = random.Random(_h("c5r", todo["id"], todo["todo"]))
    c5r = c5
    for _ in range(500):
        order = list(range(n))
        rnd.shuffle(order)
        cand, i = [], 0
        for b in c5:
            cand.append(sorted(order[i:i + len(b)]))
            i += len(b)
        if all(sum(lens[j] for j in b) <= budget for b in cand):
            c5r = cand
            break
    return {"c5": c5, "c2": c2, "c5r": c5r}


def run(which: str) -> None:
    import agents.llm as lm
    from agents.reflector_agent import ChunkScores, ReflectorAgent

    model = MODELS[which]
    llm = lm.get_llm()
    if not llm.register_user_model(model, "fau") or not llm.apply_model(
            model, provider="fau", persist=False, pin=True):
        raise RuntimeError("Model unavailable on FAU: " + model)
    refl = ReflectorAgent()
    assert refl._current_model() == model
    budget = refl._tier2_budget_chars()
    data = json.loads(INPUTS.read_text())
    cache_p = RESULTS / f"ab_tier2_calls.{which}.cache.json"
    cache = json.loads(cache_p.read_text()) if cache_p.exists() else {}
    lock = threading.Lock()
    jobs, seen = [], set()
    # the live and the 2-call arm first (rotating per sub-question), then
    # the noise floor
    for phase in (("c5", "c2"), ("c5r",)):
        for ti, t in enumerate(data["todos"]):
            p = plans(refl, t, budget)
            arms = phase if ti % 2 == 0 else phase[::-1]
            for arm in arms:
                for b in p[arm]:
                    key = _h(model, t["todo"], *[t["keys"][i] for i in b])
                    if key not in cache and key not in seen:
                        seen.add(key)
                        jobs.append((key, ti, b))
    print(f"{which}: budget {budget} chars/call, {len(jobs)} calls to make "
          f"({len(cache)} cached)", flush=True)

    texts = {ti: shown(t, budget) for ti, t in enumerate(data["todos"])}

    def one(job):
        key, ti, b = job
        user = refl.tier2_user_message(data["todos"][ti]["todo"],
                                       [texts[ti][i] for i in b])
        t0 = time.perf_counter()
        res = llm.structured(model, refl._TIER2_SYSTEM, user, ChunkScores,
                             temperature=refl.temperature)
        dt = time.perf_counter() - t0
        by = {v.chunk: v.score for v in (res.verdicts if res else [])}
        rec = {"scores": [by.get(n + 1) for n in range(len(b))],
               "null": res is None, "s": round(dt, 2),
               "chars": len(user)}
        with lock:
            cache[key] = rec
            tmp = cache_p.with_suffix(".tmp")
            tmp.write_text(json.dumps(cache))
            tmp.replace(cache_p)
        return rec

    done = 0
    with ThreadPoolExecutor(6) as ex:
        for rec in ex.map(one, jobs):
            done += 1
            if done % 25 == 0 or done == len(jobs):
                print(f"{which}: {done}/{len(jobs)} calls", flush=True)


# --------------------------------------------------------------------- #
# eval
# --------------------------------------------------------------------- #
def _auc(pos, neg):
    if not pos or not neg:
        return None
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (
        len(pos) * len(neg))


def _qwk(a, b, lo=1, hi=5):
    n = hi - lo + 1
    obs = [[0] * n for _ in range(n)]
    for x, y in zip(a, b):
        obs[x - lo][y - lo] += 1
    tot = len(a)
    ha = [sum(r) for r in obs]
    hb = [sum(obs[i][j] for i in range(n)) for j in range(n)]
    w = lambda i, j: (i - j) ** 2 / (n - 1) ** 2  # noqa: E731
    o = sum(w(i, j) * obs[i][j] for i in range(n) for j in range(n)) / tot
    e = sum(w(i, j) * ha[i] * hb[j] for i in range(n) for j in range(n)) / tot ** 2
    return 1 - o / e if e else None


def _boot(deltas, n=5000, seed=7):
    rnd = random.Random(seed)
    m = [st.mean(rnd.choices(deltas, k=len(deltas))) for _ in range(n)]
    m.sort()
    return round(m[int(0.025 * n)], 3), round(m[int(0.975 * n)], 3)


def evaluate() -> None:
    from scipy.stats import wilcoxon

    import agents.llm as lm
    from agents.orchestrator import AgenticPipeline as AP
    from agents.reflector_agent import TIER2_FALLBACK_SCORE, ReflectorAgent
    from matching import chunk_match_scores

    data = json.loads(INPUTS.read_text())
    gold = data["gold"]
    report = {}
    for which, model in MODELS.items():
        cache_p = RESULTS / f"ab_tier2_calls.{which}.cache.json"
        if not cache_p.exists():
            continue
        cache = json.loads(cache_p.read_text())
        llm = lm.get_llm()
        ctx = llm.context_window(model)
        refl = ReflectorAgent(model=model)
        budget = refl._tier2_budget_chars()
        arms = {a: {} for a in ARMS}       # arm -> (todo idx) -> scores
        calls = {a: [] for a in ARMS}      # every call made, complete or not
        pos_rows = []                      # (arm, position, gold, score)
        for ti, t in enumerate(data["todos"]):
            for arm, plan in plans(refl, t, budget).items():
                recs = [cache.get(_h(model, t["todo"], *[t["keys"][i] for i in b]))
                        for b in plan]
                calls[arm] += [r for r in recs if r is not None]
                if any(r is None for r in recs):
                    continue
                sc = [None] * len(t["keys"])
                for b, r in zip(plan, recs):
                    for pos, (i, s) in enumerate(zip(b, r["scores"])):
                        sc[i] = s
                        if s is not None:
                            pos_rows.append((arm, pos + 1, t["keys"][i] in gold[t["id"]]["gold"], s))
                arms[arm][ti] = sc
        if not arms["c5"]:
            continue
        rep = {"model": model, "context_window": ctx, "budget_chars": budget,
               "sub_questions_scored": {a: len(arms[a]) for a in ARMS}}
        # calls, latency, failures (over every call made; a stopped run
        # leaves some sub-questions incomplete)
        rep["calls"] = {a: {
            "chunks_per_call_median": st.median(len(r["scores"]) for r in calls[a]),
            "calls_made": len(calls[a]),
            "null_replies": sum(r["null"] for r in calls[a]),
            "null_rate": round(sum(r["null"] for r in calls[a]) / len(calls[a]), 3),
            "missing_verdict_rate": round(sum(s is None for r in calls[a] for s in r["scores"])
                                          / sum(len(r["scores"]) for r in calls[a]), 3),
            "s_per_call_median": round(st.median(r["s"] for r in calls[a]), 1),
            "s_per_call_p90": round(sorted(r["s"] for r in calls[a])[int(0.9 * (len(calls[a]) - 1))], 1),
            "prompt_chars_max": max(r["chars"] for r in calls[a]),
        } for a in ARMS if calls[a]}
        rep["score_by_position_non_gold"] = {
            a: {p: round(st.mean(s for aa, pp, g, s in pos_rows if aa == a and pp == p and not g), 2)
                for p in sorted({pp for aa, pp, *_ in pos_rows if aa == a})}
            for a in ARMS if arms[a]}
        # each arm against the live c5, on the sub-questions both scored
        rep["vs_c5"] = {}
        for a in ("c2", "c5r"):
            both = sorted(set(arms[a]) & set(arms["c5"]))
            if not both:
                continue
            fill = lambda arm: [(s if s is not None else TIER2_FALLBACK_SCORE)  # noqa: E731
                                for ti in both for s in arms[arm][ti]]
            live, other = fill("c5"), fill(a)
            walls = {arm: st.median(max(cache[_h(model, data["todos"][ti]["todo"],
                                                 *[data["todos"][ti]["keys"][i] for i in b])]["s"]
                                        for b in plans(refl, data["todos"][ti], budget)[arm])
                                    for ti in both) for arm in ("c5", a)}
            blk = {"sub_questions": len(both),
                   "wall_s_per_sub_question_median": {arm: round(w, 1) for arm, w in walls.items()},
                   "agreement": {
                       "exact": round(sum(x == y for x, y in zip(live, other)) / len(live), 3),
                       "within_1": round(sum(abs(x - y) <= 1 for x, y in zip(live, other)) / len(live), 3),
                       "qwk": round(_qwk(live, other), 3),
                       "keep>=4_flips": round(sum((x >= 4) != (y >= 4) for x, y in zip(live, other)) / len(live), 3),
                       "mean_shift": round(st.mean(other) - st.mean(live), 3)}}
            blk["scores"] = {}
            for arm in ("c5", a):
                pos = [sc for ti in both for k, sc in zip(data["todos"][ti]["keys"], arms[arm][ti])
                       if sc is not None and k in gold[data["todos"][ti]["id"]]["gold"]]
                neg = [sc for ti in both for k, sc in zip(data["todos"][ti]["keys"], arms[arm][ti])
                       if sc is not None and k not in gold[data["todos"][ti]["id"]]["gold"]]
                blk["scores"][arm] = {
                    "auc_gold_vs_other": round(_auc(pos, neg), 3) if pos and neg else None,
                    "gold_mean": round(st.mean(pos), 2) if pos else None,
                    "other_mean": round(st.mean(neg), 2) if neg else None,
                    "gold_>=4": round(sum(x >= 4 for x in pos) / len(pos), 3) if pos else None,
                    "other_>=4": round(sum(x >= 4 for x in neg) / len(neg), 3) if neg else None,
                    "n_gold": len(pos)}
            # selection → chunk metrics per item (every sub-question of the
            # item scored in both arms), per set
            blk["chunks"] = {}
            for sname in ("v7", "v7_ext", "all"):
                items = collections.defaultdict(list)
                for ti, t in enumerate(data["todos"]):
                    if sname in (t["set"], "all"):
                        items[t["id"]].append(ti)
                per = {arm: {} for arm in ("c5", a)}
                for qid, tis in items.items():
                    g = gold[qid]
                    if not g["gold"] or any(ti not in both for ti in tis):
                        continue
                    for arm in ("c5", a):
                        trs = []
                        for ti in tis:
                            t = data["todos"][ti]
                            chunks = [{"id": k.rsplit("#", 1)[0],
                                       "chunk_index": int(k.rsplit("#", 1)[1]),
                                       "score": t["l2_score"][i],
                                       "quality": (sc if sc is not None else TIER2_FALLBACK_SCORE)}
                                      for i, (k, sc) in enumerate(zip(t["keys"], arms[arm][ti]))]
                            kept, _ = AP._triage_strict(chunks)
                            trs.append({"chunks": kept})
                        best = AP._best_chunks(trs, fair_select=True, file_cap=FILE_CAP)
                        sel = [f'{c["id"]}#{c["chunk_index"]}' for c in best]
                        m = chunk_match_scores(sel, g["gold"], g["context"], k=10)
                        per[arm][qid] = {"precision": m["precision"], "recall": m["recall"],
                                         "f1": m["f1"], "n": len(sel)}
                qids = sorted(per["c5"])
                if not qids:
                    continue
                cb = {"items": len(qids)}
                for arm in ("c5", a):
                    cb[arm] = {k: round(st.mean(per[arm][q][k] for q in qids), 3)
                               for k in ("precision", "recall", "f1", "n")}
                for k in ("precision", "recall", "f1"):
                    d = [per[a][q][k] - per["c5"][q][k] for q in qids]
                    nz = [x for x in d if x]
                    cb[f"delta_{k}"] = {
                        "mean": round(st.mean(d), 3), "ci95": _boot(d),
                        "items_changed": len(nz),
                        "wilcoxon_p": round(wilcoxon(nz).pvalue, 3) if len(nz) >= 6 else None}
                blk["chunks"][sname] = cb
            rep["vs_c5"][a] = blk
        report[which] = rep
    OUT.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    csv.field_size_limit(sys.maxsize)
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("build", "run", "eval"))
    ap.add_argument("--model", choices=MODELS)
    a = ap.parse_args()
    if a.cmd == "build":
        build()
    elif a.cmd == "run":
        run(a.model)
    else:
        evaluate()

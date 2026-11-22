"""Tier 2 under the batch: how reliably does the Reflector score each raw
chunk inside a batch call, and would a stricter Orchestrator triage cut the
chunks that cost chunk precision? (Enhanced-Ontology.md §14.11)

Part A — Tier-2 reliability, on the vector-only lane of
``ab_walk_gold_v2.py`` (42 sub-questions × their 20 Layer-2 chunks, all
scored there). The live batch plan is rebuilt exactly (``best_windows`` text
at TIER2_CHUNK_MAX_CHARS, ``_tier2_batches`` over the model's budget, 5
calls of ~4 chunks), and every chunk is scored again
  batched   the same batches, a second sample (test-retest)
  single    alone, one chunk per call (no batch neighbours)
with the system prompt, schema and temperature live on 2026-10-27 before
the Tier-2 prompt dropped the work's title (this script keeps the title
line, so its cached scores stay reproducible; ab_tier2_judges_v7.py uses
the current prompt). A missing verdict is
recorded (live: the optimistic fallback score 4). Reported: gold-vs-other
AUC per mode, pass rates, agreement between modes (exact, ±1, quadratic
weighted kappa), the score by position in the batch, windowed chunks.

Part B — stricter triage, simulated exactly (no LLM) on
  - the live v4.3 run (its kept chunks + rescue flags; the selection is
    rebuilt with ``_best_chunks`` and reproduces the CSV 24/24), and
  - the vector-only lane (all 20 scores per sub-question; batched sample 1,
    and the single-call scores of Part A).
Policies: keep >= 3 + rescue (live), >= 3 no rescue, >= 4 + rescue,
>= 4 no rescue, >= 5, and >= 4 with a recall floor (a sub-question keeps
its >= 3 chunks when fewer than 2 reach 4). Rescue = the live rule (<= 3
low chunks the graph probe found or the BM25 lane ranked <= 10).
Scored with the v7 scorer's functions; paired Wilcoxon (Holm) vs live.

Run:  .venv/bin/python eval/test/ab_tier2_triage_v7.py   (after ab_walk_gold_v2)
Out:  eval/test/results/ab_tier2_triage_v7.json
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ab_walk_gold_v2 as gv  # noqa: E402  (repo paths)
import run_v7  # noqa: E402

CACHE = gv.R / "ab_tier2_triage_v7.cache.json"
OUT = gv.R / "ab_tier2_triage_v7.json"
RESCUE_MAX, LEXICAL_RANK = 3, 10
POLICIES = {
    "live: >=3 + rescue": (3, True, None),
    ">=3, no rescue": (3, False, None),
    ">=4 + rescue": (4, True, None),
    ">=4, no rescue": (4, False, None),
    ">=5, no rescue": (5, False, None),
    ">=4, floor 2 at >=3": (4, False, 2),
}
METRICS = gv.METRICS


def _h(*parts) -> str:
    return hashlib.sha1("\n".join(map(str, parts)).encode()).hexdigest()


class Judge:
    """The live Tier-2 call (prompt, schema, temperature), cached; returns a
    score per chunk or None where the reply had no verdict."""

    def __init__(self, refl):
        from agents.reflector_agent import ChunkScores

        self.refl, self.schema = refl, ChunkScores
        self.cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
        self.lock = threading.Lock()

    def __call__(self, mode, todo, titles, texts, keys):
        key = _h(mode, todo, *keys)
        if key in self.cache:
            return self.cache[key]
        items = "\n\n".join(f"[{n+1}] Title: {t or '?'}\n{x.strip()}"
                            for n, (t, x) in enumerate(zip(titles, texts)))
        user = (f"Sub-question: {todo}\n\n"
                f"Chunks (score each against the sub-question):\n\n{items}")
        res = self.refl.llm.structured(
            self.refl._current_model(), self.refl._TIER2_SYSTEM, user,
            self.schema, temperature=self.refl.temperature)
        by = {v.chunk: v.score for v in (res.verdicts if res else [])}
        out = [by.get(n + 1) for n in range(len(texts))]
        with self.lock:
            self.cache[key] = out
            CACHE.write_text(json.dumps(self.cache))
        return out


def chunk_texts(keys):
    """Text_Chunk + Title of chunk keys "<ID>#<chunk_index>" (chunks_raw)."""
    from qdrant_client.models import FieldCondition, Filter, MatchValue

    from retrieval.layer2_retriever import l2_client

    c = l2_client()

    def one(k):
        fp, idx = k.rsplit("#", 1)
        pts, _ = c.scroll("chunks_raw", scroll_filter=Filter(must=[
            FieldCondition(key="ID", match=MatchValue(value=fp)),
            FieldCondition(key="chunk_index", match=MatchValue(value=int(idx)))]),
            limit=1, with_payload=["Text_Chunk", "Title"])
        p = pts[0].payload if pts else {}
        return k, (p.get("Text_Chunk") or "", p.get("Title") or "")

    with ThreadPoolExecutor(8) as ex:
        return dict(ex.map(one, keys))


# --------------------------------------------------------------------- #
# Part A
# --------------------------------------------------------------------- #
def auc(pos, neg):
    if not pos or not neg:
        return None
    s = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return s / (len(pos) * len(neg))


def qwk(a, b, lo=1, hi=5):
    """Quadratic weighted kappa of two integer score lists."""
    n = hi - lo + 1
    pairs = [(x - lo, y - lo) for x, y in zip(a, b)]
    if not pairs:
        return None
    obs = [[0] * n for _ in range(n)]
    for x, y in pairs:
        obs[x][y] += 1
    ha = [sum(r) for r in obs]
    hb = [sum(obs[i][j] for i in range(n)) for j in range(n)]
    tot = len(pairs)
    num = den = 0.0
    for i in range(n):
        for j in range(n):
            w = (i - j) ** 2 / (n - 1) ** 2
            num += w * obs[i][j]
            den += w * ha[i] * hb[j] / tot
    return 1 - num / den if den else None


def part_a(pipe, plan, l2cache, gold):
    from retrieval.text_windows import best_windows

    from agents.reflector_agent import (TIER2_CHUNK_MAX_CHARS,
                                        TIER2_MAX_CONCURRENT)

    refl = pipe.reflector
    budget = refl._tier2_budget_chars()
    cap = min(TIER2_CHUNK_MAX_CHARS, budget)
    todos = []
    for p in plan:
        prior = p["priors"]["vector-only"]
        hits = l2cache[gv._key(p["todo"], prior)][:20]
        q1 = l2cache["t2:" + gv._key(p["todo"], prior)]
        todos.append({"id": p["id"], "todo": p["todo"], "hits": hits,
                      "keys": [f'{h["id"]}#{h["chunk_index"]}' for h in hits],
                      "batched_1": q1})
    texts = chunk_texts({k for t in todos for k in t["keys"]})
    judge = Judge(refl)
    jobs = []
    for t in todos:
        raw = [texts[k][0] for k in t["keys"]]
        t["titles"] = [texts[k][1] for k in t["keys"]]
        t["shown"] = [best_windows(x, t["todo"], cap) for x in raw]
        t["windowed"] = [len(x) > cap for x in raw]
        t["chars"] = [len(x) for x in t["shown"]]
        n = len(t["keys"])
        t["plan"] = refl._tier2_batches(
            [c + 200 for c in t["chars"]], budget,
            math.ceil(n / math.ceil(n / TIER2_MAX_CONCURRENT)))
        for b in t["plan"]:
            jobs.append(("batched", t, b))
        for i in range(n):
            jobs.append(("single", t, [i]))

    def run(job):
        mode, t, b = job
        return job, judge(mode, t["todo"], [t["titles"][i] for i in b],
                          [t["shown"][i] for i in b],
                          [t["keys"][i] for i in b])

    print(f"Part A: {len(todos)} sub-questions, {sum(len(t['keys']) for t in todos)}"
          f" chunks, {len(jobs)} Tier-2 calls "
          f"({sum(_h(m, t['todo'], *[t['keys'][i] for i in b]) in judge.cache for m, t, b in jobs)} cached)",
          flush=True)
    with ThreadPoolExecutor(6) as ex:
        results = list(ex.map(run, jobs))
    for t in todos:
        t["batched_2"] = [None] * len(t["keys"])
        t["single"] = [None] * len(t["keys"])
        t["batch_pos"] = [None] * len(t["keys"])
        t["batch_size"] = [None] * len(t["keys"])
        for b in t["plan"]:
            for pos, i in enumerate(b, 1):
                t["batch_pos"][i], t["batch_size"][i] = pos, len(b)
    for (mode, t, b), scores in results:
        for i, s in zip(b, scores):
            t["batched_2" if mode == "batched" else "single"][i] = s

    rows = []
    for t in todos:
        gs = set(gold[t["id"]]["_gold_chunks"])
        for i, k in enumerate(t["keys"]):
            rows.append({"id": t["id"], "todo": t["todo"], "key": k,
                         "gold": k in gs, "rank": i + 1,
                         "batch_pos": t["batch_pos"][i],
                         "batch_size": t["batch_size"][i],
                         "chars": t["chars"][i], "windowed": t["windowed"][i],
                         "batched_1": t["batched_1"].get(k),
                         "batched_2": t["batched_2"][i],
                         "single": t["single"][i]})
    modes = ["batched_1", "batched_2", "single"]
    rep = {"n_chunks": len(rows), "n_gold": sum(r["gold"] for r in rows),
           "budget_chars": budget, "chunk_cap_chars": cap,
           "calls_per_subquestion": round(st_mean(len(t["plan"]) for t in todos), 2),
           "chunks_per_call": round(st_mean(len(b) for t in todos for b in t["plan"]), 2),
           "chars_per_call_max": max(sum(t["chars"][i] + 200 for i in b)
                                     for t in todos for b in t["plan"]),
           "windowed": sum(r["windowed"] for r in rows),
           "windowed_gold": sum(r["windowed"] and r["gold"] for r in rows),
           "modes": {}, "agreement": {}, "position": {}}
    for m in modes:
        sc = [r for r in rows if r[m] is not None]
        pos = [r[m] for r in sc if r["gold"]]
        neg = [r[m] for r in sc if not r["gold"]]
        rep["modes"][m] = {
            "missing_verdicts": sum(r[m] is None for r in rows),
            "auc_gold_vs_other": round(auc(pos, neg), 3),
            "gold_mean": round(st_mean(pos), 2),
            "other_mean": round(st_mean(neg), 2),
            **{f"pass>={k}_gold": round(sum(x >= k for x in pos) / len(pos), 3)
               for k in (3, 4, 5)},
            **{f"pass>={k}_other": round(sum(x >= k for x in neg) / len(neg), 3)
               for k in (3, 4, 5)}}
    for a, b in (("batched_1", "batched_2"), ("batched_1", "single"),
                 ("batched_2", "single")):
        pr = [(r[a], r[b]) for r in rows if r[a] is not None and r[b] is not None]
        rep["agreement"][f"{a} vs {b}"] = {
            "n": len(pr),
            "exact": round(sum(x == y for x, y in pr) / len(pr), 3),
            "within_1": round(sum(abs(x - y) <= 1 for x, y in pr) / len(pr), 3),
            "qwk": round(qwk([x for x, _ in pr], [y for _, y in pr]), 3),
            "mean_diff": round(st_mean(x - y for x, y in pr), 3),
            "pass3_flips": sum((x >= 3) != (y >= 3) for x, y in pr)}
    for p_ in sorted({r["batch_pos"] for r in rows}):
        sel = [r for r in rows if r["batch_pos"] == p_ and r["batched_2"] is not None
               and r["single"] is not None]
        if sel:
            rep["position"][str(p_)] = {
                "n": len(sel),
                "batched_minus_single": round(st_mean(
                    r["batched_2"] - r["single"] for r in sel), 3),
                "batched_mean": round(st_mean(r["batched_2"] for r in sel), 2)}
    return rep, rows


def st_mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


# --------------------------------------------------------------------- #
# Part B
# --------------------------------------------------------------------- #
def triage(chunks, probe, threshold, rescue, floor):
    """Keep quality >= threshold; optionally rescue <= 3 lower chunks the
    probe found or BM25 ranked <= 10 (best rank first, probe wins ties);
    with ``floor``, a sub-question that keeps fewer than ``floor`` chunks
    keeps its >= 3 chunks instead."""
    def key(c):
        return f'{c["id"]}#{c.get("chunk_index")}'

    def lexical(c):
        r = c.get("lexical_rank")
        return r if r and r <= LEXICAL_RANK else None

    q = lambda c: c.get("quality") or 0  # noqa: E731
    kept = [c for c in chunks if q(c) >= threshold]
    if floor and len(kept) < floor:
        kept = [c for c in chunks if q(c) >= 3]
    if rescue:
        low = [c for c in chunks if c not in kept]
        elig = [c for c in low if key(c) in probe or lexical(c) is not None]

        def order(c):
            p, lx = probe.get(key(c)), lexical(c)
            return (min(r for r in (p, lx) if r is not None), p is None)

        kept = kept + sorted(elig, key=order)[:RESCUE_MAX]
    return kept


def part_b(arms, gold):
    """arms: {arm: {qid: [(chunks with quality, probe map), ...]}}."""
    from scipy.stats import wilcoxon

    from agents.orchestrator import AgenticPipeline as AP
    from matching import chunk_match_scores, file_match_scores

    table, per_q = {}, {}
    for arm, qs in arms.items():
        for pol, (thr, resc, floor) in POLICIES.items():
            res = []
            for qid, todos in qs.items():
                trs = [{"chunks": triage(ch, probe, thr, resc, floor)}
                       for ch, probe in todos]
                best = AP._best_chunks(trs, fair_select=True)
                sel_c = list(dict.fromkeys(f'{c["id"]}#{c["chunk_index"]}'
                                           for c in best))
                sel_f = list(dict.fromkeys(c["id"] for c in best))
                g = gold[qid]
                res.append({"id": qid, "n": len(sel_c),
                            "files": file_match_scores(sel_f, g["_gold_files"], k=gv.K),
                            "chunks": chunk_match_scores(sel_c, g["_gold_chunks"],
                                                         g["_context_chunks"], k=gv.K),
                            "ceiling": (min(len(g["_gold_chunks"]), len(sel_c))
                                        / len(sel_c)) if sel_c else 0.0})
            per_q[(arm, pol)] = res
            t = {kind: {s: round(st_mean(r[kind].get(m, 0.0) for r in res), 3)
                        for m, s in METRICS} for kind in ("chunks", "files")}
            t["selected"] = round(st_mean(r["n"] for r in res), 1)
            t["ceiling"] = round(st_mean(r["ceiling"] for r in res), 3)
            table[f"{arm} | {pol}"] = t
        base = per_q[(arm, "live: >=3 + rescue")]
        for pol in POLICIES:
            if pol.startswith("live"):
                continue
            cur, out = per_q[(arm, pol)], []
            for kind in ("chunks", "files"):
                for m, s in METRICS:
                    d = [c[kind].get(m, 0.0) - b[kind].get(m, 0.0)
                         for c, b in zip(cur, base)]
                    nz = [x for x in d if abs(x) > 1e-12]
                    out.append({"level": kind, "metric": s,
                                "delta": round(st_mean(d), 3),
                                "p": round(float(wilcoxon(nz).pvalue), 4) if nz else 1.0,
                                "wins": sum(x > 1e-12 for x in d),
                                "losses": sum(x < -1e-12 for x in d)})
            for x, ph in zip(out, gv._holm([x["p"] for x in out])):
                x["p_holm"] = round(ph, 4)
            table[f"{arm} | {pol}"]["vs_live"] = out
    return table


def main() -> None:
    csv.field_size_limit(sys.maxsize)
    pipe, _ = run_v7.build_pipeline("gpt-oss-120b", "fau")
    gold = {r["id"]: r for r in run_v7.load_rows()}
    res = json.loads((gv.R / "ab_walk_gold_v2.json").read_text())
    l2cache = json.loads(gv.CACHE.read_text())
    rep_a, rows_a = part_a(pipe, res["plan"], l2cache, gold)

    # Part B inputs
    live = {}
    for line in open(gv.R / f'{res["capture"]}.raw.jsonl', encoding="utf-8"):
        rec = json.loads(line)
        live[rec["id"]] = [(tr.get("chunks") or [],
                            (tr.get("graph") or {}).get("probe_chunks") or {})
                           for tr in rec["result"]["todo_results"]]
    by_todo = {}
    for r in rows_a:
        by_todo.setdefault((r["id"], r["todo"]), []).append(r)
    hits = {}
    for p in res["plan"]:
        prior = p["priors"]["vector-only"]
        hits[(p["id"], p["todo"])] = l2cache[gv._key(p["todo"], prior)][:20]

    def vec_arm(mode):
        out = {}
        for p in res["plan"]:
            k = (p["id"], p["todo"])
            score = {r["key"]: r[mode] for r in by_todo[k]}
            ch = []
            for h in hits[k]:
                s = score.get(f'{h["id"]}#{h["chunk_index"]}')
                ch.append({**h, "quality": 4 if s is None else s})  # live fallback
            out.setdefault(p["id"], []).append((ch, {}))
        return out

    arms = {"v4.3 graph lane (live run)": live,
            "vector only, batched scores": vec_arm("batched_1"),
            "vector only, single-call scores": vec_arm("single")}
    table = part_b(arms, gold)

    print("\n### Part A — Tier-2 reliability")
    print(json.dumps({k: v for k, v in rep_a.items()}, indent=1))
    print("\n### Part B — triage policies (final selection, k = 10)")
    print("| arm | policy | sel. | chunk P | R | F1 | Hit@10 | MRR | file P | file F1 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for name, t in table.items():
        arm, pol = name.split(" | ")
        c, f = t["chunks"], t["files"]
        print(f"| {arm} | {pol} | {t['selected']} | {c['P']:.3f} | {c['R']:.3f} | "
              f"{c['F1']:.3f} | {c['Hit@10']:.3f} | {c['MRR']:.3f} | {f['P']:.3f} | "
              f"{f['F1']:.3f} |")
    print("\n### vs the live policy: chunk P / R / F1  Δ (Holm p) W/L")
    for name, t in table.items():
        if "vs_live" not in t:
            continue
        cells = []
        for m in ("P", "R", "F1"):
            x = next(x for x in t["vs_live"] if x["level"] == "chunks" and x["metric"] == m)
            cells.append(f"{m} {x['delta']:+.3f} ({x['p_holm']:.3f}) {x['wins']}/{x['losses']}")
        print(f"{name:60s} " + "  ".join(cells))
    json.dump({"part_a": rep_a, "part_a_rows": rows_a, "part_b": table},
              open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()

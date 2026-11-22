"""Stage-5 pick cap on eval_v7 (user request 2026-11-04): does a cap of 2
documents per kept sub-theme (FILE_SELECT_MAX = 2, the value until
2026-10-18) give a better document prior than the live 6?

Truncating the stored v7 runs' picks to the Reflector's first 2 offline
raised prior precision by +0.03 to +0.14 at unchanged recall on all three
backbones; this run checks it live, because the Reflector may pick
differently when its prompt says "AT MOST 2".

Arms, in one process, gpt-oss-120b (FAU), one question at a time, the arm
order alternating per question:
    cap6   FILE_SELECT_MAX = 6 (live)
    cap2   FILE_SELECT_MAX = 2
Everything else is the live pipeline. The Generator is skipped (a stub
answer): every measured quantity ends at the evidence set. The upstream LLM
calls (decomposition, theme nomination, seed arbitration, sub-theme
reflection) send the same requests in both arms, which the FAU gateway
answers from its cache, so the arms differ from Stage 5 on.

Recorded per question and arm (``eval/test/results/ab_file_select_v7/<arm>.raw.jsonl``):
the capture (as run_v7.py), the full document prior of every sub-question
(the argument Layer 2 receives; the capture keeps 15), the Stage-5 picks per
kept sub-theme, and the v7 scores. Reported (``summary.json``): prior size,
precision and recall against gold_files (union over the sub-questions),
document and chunk P / R / F1 / Hit@10 / MRR at k = 10, sub-theme P / R and
chunk hop recall per arm; paired cap2 - cap6 deltas with a bootstrap 95% CI,
the Wilcoxon signed-rank p and the Holm correction over the quality metrics.

Usage (repo root):
    .venv/bin/python eval/test/ab_file_select_v7.py            # run / resume
    .venv/bin/python eval/test/ab_file_select_v7.py --limit 1  # first question
    .venv/bin/python eval/test/ab_file_select_v7.py --report   # summary only
"""

from __future__ import annotations

import argparse
import json
import random
import statistics as st
import sys
import threading
import time
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "eval"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

OUT_DIR = REPO_ROOT / "eval" / "test" / "results" / "ab_file_select_v7"
MODEL, PROVIDER = "gpt-oss-120b", "fau"
ARMS = {"cap6": 6, "cap2": 2}
ORDER = list(ARMS)
MAX_ATTEMPTS = 2
SKIPPED_ANSWER = "(generation skipped)"
# (group, name, key); prior_* are computed here, the rest by run_v7.Scorer
QUALITY = [("prior", "P", "prior_precision"), ("prior", "R", "prior_recall"),
           ("prior/sub-q", "P", "subq_prior_precision"),
           ("files", "P", "files_precision"), ("files", "R", "files_recall"),
           ("files", "F1", "files_f1"), ("files", "Hit@10", "files_hit_at_10"),
           ("files", "MRR", "files_mrr"), ("chunks", "P", "chunks_precision"),
           ("chunks", "R", "chunks_recall"), ("chunks", "F1", "chunks_f1"),
           ("chunks", "Hit@10", "chunks_hit_at_10"),
           ("chunks", "MRR", "chunks_mrr")]
DESCRIPTIVE = [("prior", "size", "prior_size"),
               ("prior/sub-q", "size", "subq_prior_size"),
               ("sub-themes", "P", "children_precision"),
               ("sub-themes", "R", "children_recall"),
               ("hops", "chunk recall", "hop_recall_chunk")]


def set_cap(k: int) -> None:
    """The Stage-5 cap for the next question: the Reflector's prompt and
    pick limit (a default argument) and the Graph Retriever's fallback."""
    import agents.graph_retriever_agent as gra
    from agents.reflector_agent import ReflectorAgent

    gra.FILE_SELECT_MAX = k
    ReflectorAgent.select_child_files.__defaults__ = (k,)


def instrument(pipe) -> dict[str, list[str]]:
    """Record each sub-question's full prior; skip the Generator."""
    priors: dict[str, list[str]] = {}
    lock = threading.Lock()
    layer2 = pipe.vector_agent.layer2_chunks

    def layer2_chunks(todo, prior_files=None, **kw):
        with lock:
            priors[todo] = list(prior_files or [])
        return layer2(todo, prior_files=prior_files, **kw)

    def generate(query, todo_results, history=None, stream=False,
                 causal_links=None):
        best = pipe._best_chunks(todo_results, fair_select=pipe.l2_fair_select)
        return {"answer": SKIPPED_ANSWER if best else "", "citations": best}

    pipe.vector_agent.layer2_chunks = layer2_chunks
    pipe.generate = generate
    return priors


def _gold_files(row: dict) -> set[str]:
    g = row.get("gold_files") or ""
    return set(g if isinstance(g, list) else [x for x in g.split("|") if x])


def prior_scores(priors: dict[str, list[str]], row: dict) -> dict:
    """The question's prior (union over its sub-questions) against
    gold_files, and the mean size and precision of the sub-questions' own
    priors (the sets Layer 2 searches)."""
    gold = _gold_files(row)
    prior = set().union(*map(set, priors.values())) if priors else set()
    tp = len(prior & gold)
    subs = [set(v) for v in priors.values() if v]
    return {"prior_size": len(prior),
            "prior_precision": tp / len(prior) if prior else 0.0,
            "prior_recall": tp / len(gold) if gold else 0.0,
            "subq_prior_size": st.mean(len(v) for v in subs) if subs else 0.0,
            "subq_prior_precision": (st.mean(len(v & gold) / len(v)
                                             for v in subs) if subs else 0.0)}


def stage5(cap: dict) -> dict:
    """Picks per kept sub-theme and the sub-questions whose prior fell back
    to Layer 1 (no pick at all)."""
    picks, fallback = [], 0
    for tr in cap.get("todo_results") or []:
        g = tr.get("graph") or {}
        fa = g.get("file_analysis") or {}
        for c in g.get("reflected_children") or []:
            picks.append(sum(1 for a in fa.values()
                             if a.get("selected")
                             and a.get("child") == c["concept_id"]))
        if (tr.get("prior_info") or {}).get("source") != "graph_picks":
            fallback += 1
    return {"picks_per_subtheme": picks, "layer1_fallback": fallback}


def _path(arm: str) -> Path:
    return OUT_DIR / f"{arm}.raw.jsonl"


def _load(arm: str) -> dict[str, dict]:
    p = _path(arm)
    if not p.exists():
        return {}
    recs = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    return {r["id"]: r for r in recs if not r.get("error")}


def run(limit: int | None) -> None:
    import run_v7
    from capture_v6 import capture, cooldown, is_degraded

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = run_v7.load_rows()[: limit or None]
    done = {a: set(_load(a)) for a in ORDER}
    if all(r["id"] in done[a] for r in rows for a in ORDER):
        print("all done", flush=True)
        return
    pipe, _ = run_v7.build_pipeline(MODEL, PROVIDER)
    priors = instrument(pipe)
    scorer = run_v7.Scorer()
    for qi, row in enumerate(rows):
        order = ORDER if qi % 2 == 0 else ORDER[::-1]
        for slot, arm in enumerate(order):
            if row["id"] in done[arm]:
                continue
            set_cap(ARMS[arm])
            t0 = time.time()
            cap, err, attempt = None, "", 0
            for attempt in range(1, MAX_ATTEMPTS + 1):
                priors.clear()
                try:
                    res = pipe.run(row["question"], history=[])
                    cap, err = capture(pipe, res), ""
                except Exception as exc:  # noqa: BLE001
                    cap, err = None, f"{type(exc).__name__}: {exc}"
                    traceback.print_exc()
                finally:
                    pipe._cancel_event.clear()
                if cap is not None and not is_degraded(cap):
                    break
                if attempt < MAX_ATTEMPTS:
                    time.sleep(cooldown(pipe, MODEL) + 10.0)
            if cap is not None and is_degraded(cap) and not err:
                err = "degraded: no chunks"
            scores = None
            if cap is not None:
                try:
                    scores = {**scorer.score(cap, row),
                              **prior_scores(priors, row)}
                except Exception as exc:  # noqa: BLE001
                    traceback.print_exc()
                    err = err or f"scoring: {exc}"
            rec = {"id": row["id"], "arm": arm, "cap": ARMS[arm],
                   "slot": slot, "attempts": attempt, "error": err,
                   "elapsed_s": round(time.time() - t0, 1),
                   "priors": dict(priors),
                   **(stage5(cap) if cap else {}),
                   "scores": scores, "capture": cap}
            with _path(arm).open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False, default=str)
                         + "\n")
            sc = scores or {}
            print(f"[{qi + 1}/{len(rows)}] {row['id']} {arm} "
                  f"{rec['elapsed_s']}s prior={sc.get('prior_size')} "
                  f"P={sc.get('prior_precision')} R={sc.get('prior_recall')} "
                  f"chunkR={sc.get('chunks_recall')} "
                  f"{'ERROR ' + err[:80] if err else 'ok'}", flush=True)


def report() -> dict:
    from scipy.stats import wilcoxon

    import run_v7
    from ab_runtime_v7 import _holm

    rows = {r["id"]: r for r in run_v7.load_rows()}
    data = {a: _load(a) for a in ORDER}
    ok = [i for i in data[ORDER[0]] if all(i in data[a] for a in ORDER)]
    for a in ORDER:            # prior metrics from the recorded priors
        for i in ok:
            data[a][i]["scores"] = {**(data[a][i].get("scores") or {}),
                                    **prior_scores(data[a][i]["priors"],
                                                   rows[i])}
    val = lambda a, i, key: (data[a][i].get("scores") or {}).get(key) or 0.0
    table = {a: {} for a in ORDER}
    for a in ORDER:
        for grp, name, key in QUALITY + DESCRIPTIVE:
            table[a][f"{grp} {name}"] = round(
                st.mean(val(a, i, key) for i in ok), 3)
        picks = [p for i in ok for p in data[a][i].get("picks_per_subtheme", [])]
        table[a]["picks per kept sub-theme"] = round(st.mean(picks), 2)
        table[a]["Layer-1 fallback sub-questions"] = sum(
            data[a][i].get("layer1_fallback", 0) for i in ok)
    rnd, tests = random.Random(0), []
    for grp, name, key in QUALITY:
        d = [val("cap2", i, key) - val("cap6", i, key) for i in ok]
        boots = sorted(st.mean(rnd.choices(d, k=len(d))) for _ in range(10000))
        nz = [v for v in d if abs(v) > 1e-12]
        p = float(wilcoxon(nz).pvalue) if nz else 1.0
        tests.append({"metric": f"{grp} {name}", "delta": round(st.mean(d), 3),
                      "ci95": [round(boots[250], 3), round(boots[9750], 3)],
                      "p": round(p, 4), "wins": sum(v > 1e-12 for v in d),
                      "losses": sum(v < -1e-12 for v in d)})
    for t, ph in zip(tests, _holm([t["p"] for t in tests])):
        t["p_holm"] = round(ph, 4)
    summary = {"n": len(ok), "k": 10, "arms": ARMS, "table": table,
               "cap2_vs_cap6": tests}
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"n = {len(ok)} questions with both arms")
    keys = list(table[ORDER[0]])
    print(f"{'metric':34s} " + " ".join(f"{a:>8s}" for a in ORDER))
    for k in keys:
        print(f"{k:34s} " + " ".join(f"{table[a][k]:>8}" for a in ORDER))
    print("\ncap2 - cap6: delta [95% CI] wins/losses p (Holm)")
    for t in tests:
        print(f"{t['metric']:16s} {t['delta']:+.3f} [{t['ci95'][0]:+.3f}, "
              f"{t['ci95'][1]:+.3f}] {t['wins']}/{t['losses']} "
              f"p={t['p']:.3f} ({t['p_holm']:.3f})")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    if not a.report:
        run(a.limit)
    report()


if __name__ == "__main__":
    main()

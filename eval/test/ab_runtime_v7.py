"""Runtime ablation on eval_v7 (user directive 2026-10-31): the time the live
pipeline takes per question and per stage, in three arms, on gpt-oss-120b
(FAU), measured in one interleaved session:

    v4.3      Ontology v4.3, graph lane on: seeds -> PPR walk -> sub-theme
              reflection -> Stage-5 picks -> Layer 2 -> Tier 2 -> Generator
              (the full traversal; the pipeline as the chat UI runs it)
    v2        the flat v2 snapshot (ONTOLOGY_GRAPH=v2, Enhanced-Ontology.md
              §14): seeds -> walk, top 30 as the prior -> Layer 2 -> Tier 2
    no-graph  GRAPH_LANE off: the Layer-1 alternate (cosine over the 3,337
              descriptions, top 40) is every sub-question's prior ->
              Layer 2 -> Tier 2

Why one driver and two workers: ``ONTOLOGY_GRAPH`` is read at import
(agents/graph_walk.py, agents/reasoning_context.py), so v2 and v4.3 cannot
share a process; v4.3 and no-graph can (``pipeline.graph_lane`` is set per
question), which keeps the memory to two resident pipelines. Each worker has
warm caches and one warm-up question that is not recorded; the driver sends
one question at a time and waits, so the arms never compete for the LLM
gateway, and it rotates the arm order per question (Latin square over 3 arms)
so slow and fast gateway periods fall on every arm alike.

Recorded per question and arm (``eval/test/results/ab_runtime_v7/<arm>.raw.jsonl``):
total, decomposition, graph phase (phase 1 = nomination + seed arbitration,
walk, phase 3 = sub-theme reflection + Stage 5), per sub-question prior /
Layer 2 / Tier 2, generation, LLM calls, attempts. Retrieval scores come from
the v4.3 scorer of run_v7.py (driver process), so all arms are scored against
the same eval_v7 gold.

Gateway cache (probed 2026-10-31): the FAU gateway answers a repeated
identical request from a cache (1.8 s first call, 0.02-0.4 s repeats, also
across processes). The decomposition prompt is the same in all three arms,
so only the first arm of each question pays it (slot 0); Tier-2 and theme
nomination prompts can repeat across arms too. The Latin square puts every
arm in every slot 8 times, and the report adds the contrasts without the
decomposition and the totals per slot, so the arm ranking can be checked
against the order.

Retrieval quality of the same session (user directive 2026-11-02, the Ch.4
ablation with Tier 2 in every arm): document and chunk P / R / F1 / Hit@10 /
MRR at k = 10 per arm, and paired contrasts with a bootstrap 95% CI, the
Wilcoxon signed-rank p and the Holm correction over the 10 metrics of a
contrast, as ``ab_walk_gold_v2.py`` does for the replay arms (``quality``
in ``summary.json``).

Usage (repo root):
    .venv/bin/python eval/test/ab_runtime_v7.py            # run / resume
    .venv/bin/python eval/test/ab_runtime_v7.py --report   # summary only
"""

from __future__ import annotations

import argparse
import json
import os
import statistics as st
import subprocess
import sys
import time
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "eval"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

OUT_DIR = REPO_ROOT / "eval" / "test" / "results" / "ab_runtime_v7"
MODEL, PROVIDER = "gpt-oss-120b", "fau"
WORKERS = {"v4": {"ONTOLOGY_GRAPH": "v4"}, "v2": {"ONTOLOGY_GRAPH": "v2"}}
ARMS = {                                   # arm -> (worker, graph lane)
    "v4.3": ("v4", True),
    "v2": ("v2", True),
    "no-graph": ("v4", False),
}
ORDER = list(ARMS)
MAX_ATTEMPTS = 2
WARMUP_QUESTION = "Was berichten die Zeitungen über die Cholera in Paris um 1832?"


# --------------------------------------------------------------------------- #
# worker: one arm, one resident pipeline, questions from stdin
# --------------------------------------------------------------------------- #
def _timings(events: list[dict], res: dict) -> dict:
    """Stage times of one pipeline.run from its events and result."""
    t = {"total_ms": res.get("total_ms"), "decompose_ms": None,
         "generate_ms": None, "graph_ms": [], "graph_phase_ms": [],
         "todo": []}
    for e in events:
        if "decompose_ms" in e:
            t["decompose_ms"] = e["decompose_ms"]
        if "generate_ms" in e:
            t["generate_ms"] = e["generate_ms"]
        if e.get("status") == "graph_done" and "graph_ms" in e:
            t["graph_ms"].append(e["graph_ms"])
        if e.get("phase_ms"):
            t["graph_phase_ms"].append(e["phase_ms"])
    for tr in res.get("todo_results") or []:
        g = tr.get("graph") or {}
        t["todo"].append({
            "prior_source": (tr.get("prior_info") or {}).get("source"),
            "n_prior": (tr.get("prior_info") or {}).get("n_prior"),
            "graph_elapsed_ms": g.get("elapsed_ms"),
            "graph_phase_ms": g.get("phase_ms"),
            "stage_ms": tr.get("stage_ms"),
            "elapsed_ms": tr.get("elapsed_ms"),
        })
    return t


def worker(name: str) -> None:
    os.environ["LLM_PROVIDERS"] = "fau"
    from agents.orchestrator import AgenticPipeline
    from capture_v6 import capture, is_degraded

    events: list[dict] = []
    pipe = AgenticPipeline(progress_callback=events.append)
    llm = pipe.llm
    if not (llm.register_user_model(MODEL, PROVIDER)
            and llm.apply_model(MODEL, provider=PROVIDER, persist=False)):
        print(json.dumps({"fatal": f"{MODEL} not usable on {PROVIDER}"}), flush=True)
        return
    pipe.reflector._model_override = None
    pipe.reflector.model = MODEL
    pipe.use_llm_orchestration = True

    def calls() -> int:
        return sum(p.stats.get("calls", 0) for p in llm._api.providers)

    def one(question: str, graph_lane: bool) -> dict:
        pipe.graph_lane = graph_lane
        attempts = []
        cap, res = None, None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            events.clear()
            c0, t0 = calls(), time.perf_counter()
            err = ""
            try:
                res = pipe.run(question, history=[])
                cap = capture(pipe, res)
            except Exception as exc:  # noqa: BLE001
                cap, err = None, f"{type(exc).__name__}: {exc}"
                traceback.print_exc(file=sys.stderr)
            finally:
                pipe._cancel_event.clear()
            wall = round((time.perf_counter() - t0) * 1000, 1)
            degraded = cap is None or is_degraded(cap)
            attempts.append({"attempt": attempt, "wall_ms": wall,
                             "llm_calls": calls() - c0, "error": err,
                             "degraded": degraded,
                             "timings": _timings(list(events), res or {})})
            if not degraded:
                break
            time.sleep(15.0)
        return {"attempts": attempts, "capture": cap,
                "graph_lane": pipe.graph_lane}

    print(json.dumps({"ready": name,
                      "ontology": os.getenv("ONTOLOGY_GRAPH")}), flush=True)
    for line in sys.stdin:
        msg = json.loads(line)
        if msg.get("cmd") == "quit":
            break
        out = one(msg["question"], bool(msg.get("graph_lane", True)))
        out["id"] = msg["id"]
        print(json.dumps(out, ensure_ascii=False, default=str), flush=True)


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
class Worker:
    def __init__(self, name: str):
        env = dict(os.environ, **WORKERS[name], PYTHONUNBUFFERED="1")
        log = (OUT_DIR / f"{name}.worker.log").open("a")
        self.arm = name
        self.proc = subprocess.Popen(
            [sys.executable, __file__, "--worker", name], cwd=REPO_ROOT, env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True,
            bufsize=1)
        hello = self._read()
        if "ready" not in hello:
            raise RuntimeError(f"{arm}: {hello}")

    def _read(self) -> dict:
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f"{self.arm} worker exited")
            line = line.strip()
            if line.startswith("{"):
                return json.loads(line)

    def ask(self, qid: str, question: str, graph_lane: bool = True) -> dict:
        self.proc.stdin.write(json.dumps({"id": qid, "question": question,
                                          "graph_lane": graph_lane},
                                         ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        return self._read()

    def close(self) -> None:
        try:
            self.proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=60)
        except Exception:  # noqa: BLE001
            self.proc.kill()


def _done(arm: str) -> set[str]:
    p = OUT_DIR / f"{arm}.raw.jsonl"
    if not p.exists():
        return set()
    return {json.loads(l)["id"] for l in p.open() if l.strip()}


def drive() -> None:
    from run_v7 import Scorer, load_rows

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    todo = [r for r in rows if any(r["id"] not in _done(a) for a in ORDER)]
    print(f"{len(rows)} items, {len(rows) - len(todo)} complete in all arms",
          flush=True)
    if not todo:
        report()
        return
    scorer = Scorer()
    workers = {w: Worker(w) for w in WORKERS}
    try:
        for a, w in workers.items():                 # warm-up, not recorded
            t0 = time.time()
            w.ask("warmup", WARMUP_QUESTION)
            print(f"warm-up {a}: {time.time() - t0:.0f}s", flush=True)
        for i, row in enumerate(rows):
            k = i % len(ORDER)
            order = ORDER[k:] + ORDER[:k]            # Latin-square rotation
            for arm in order:
                if row["id"] in _done(arm):
                    continue
                wname, lane = ARMS[arm]
                out = workers[wname].ask(row["id"], row["question"], lane)
                cap = out.pop("capture", None)
                scores = None
                if cap is not None:
                    try:
                        scores = scorer.score(cap, row)
                    except Exception as exc:  # noqa: BLE001
                        scores = {"error": str(exc)}
                last = out["attempts"][-1]
                rec = {"id": row["id"], "arm": arm, "slot": order.index(arm),
                       "question_type": row.get("question_type"),
                       "hops": row.get("hops"), **out, "scores": scores,
                       "selected_files": (cap or {}).get("selected_files"),
                       "selected_chunks": (cap or {}).get("selected_chunks"),
                       "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
                with (OUT_DIR / f"{arm}.raw.jsonl").open("a") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
                print(f"[{i + 1}/{len(rows)}] {row['id']} {arm:8s} "
                      f"{last['wall_ms'] / 1000:6.1f}s calls={last['llm_calls']} "
                      f"attempts={len(out['attempts'])}"
                      f"{' DEGRADED' if last['degraded'] else ''}", flush=True)
    finally:
        for w in workers.values():
            w.close()
    report()


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def _load(arm: str) -> dict[str, dict]:
    p = OUT_DIR / f"{arm}.raw.jsonl"
    return {r["id"]: r for r in map(json.loads, p.open())} if p.exists() else {}


def _stage_sums(rec: dict) -> dict:
    t = rec["attempts"][-1]["timings"]
    todo = t.get("todo") or []
    ph = t.get("graph_phase_ms") or [{}]
    ph = ph[0] if ph else {}
    s = lambda key: sum((x.get("stage_ms") or {}).get(key) or 0 for x in todo)
    total = (t.get("total_ms") or 0) / 1000
    decompose = (t.get("decompose_ms") or 0) / 1000
    # seconds, except walk_ms (the PPR walk takes milliseconds); layer1_prior,
    # layer2 and tier2 are summed over the sub-questions, which run
    # concurrently, so subq_wall (the slowest sub-question chain after the
    # graph phase) is the wall-clock share of that phase
    return {
        "total": total,
        "total_excl_decompose": total - decompose,
        "decompose": decompose,
        "graph_phase": (max(t.get("graph_ms") or [0])) / 1000,
        "phase1": (ph.get("phase1_ms") or 0) / 1000,
        "walk_ms": ph.get("walk_ms") or 0,
        "phase3": (ph.get("phase3_ms") or 0) / 1000,
        "reflect": (ph.get("reflect_ms") or 0) / 1000,
        "stage5": (ph.get("stage5_ms") or 0) / 1000,
        "subq_wall": max([x.get("elapsed_ms") or 0 for x in todo] or [0]) / 1000,
        "layer1_prior": s("prior_ms") / 1000,
        "layer2": s("l2_ms") / 1000,
        "tier2": s("tier2_ms") / 1000,
        "generate": (t.get("generate_ms") or 0) / 1000,
        "llm_calls": rec["attempts"][-1]["llm_calls"],
        "n_subq": len(todo),
        "n_layer1_fallback": sum(x.get("prior_source") == "layer1" for x in todo),
    }


def _paired(a: list[float], b: list[float], n_boot: int = 10000) -> dict:
    import random

    d = [x - y for x, y in zip(a, b)]
    rnd = random.Random(7)
    boots = sorted(st.mean(rnd.choices(d, k=len(d))) for _ in range(n_boot))
    try:
        from scipy.stats import wilcoxon
        p = float(wilcoxon(a, b).pvalue)
    except Exception:  # noqa: BLE001
        p = None
    return {"n": len(d), "mean_diff_s": round(st.mean(d), 1),
            "ci95": [round(boots[int(.025 * n_boot)], 1),
                     round(boots[int(.975 * n_boot)], 1)],
            "ratio_median": round(st.median(x / y for x, y in zip(a, b) if y), 3),
            "wilcoxon_p": p}


QUALITY = [("files", "P", "files_precision"), ("files", "R", "files_recall"),
           ("files", "F1", "files_f1"), ("files", "Hit@10", "files_hit_at_10"),
           ("files", "MRR", "files_mrr"), ("chunks", "P", "chunks_precision"),
           ("chunks", "R", "chunks_recall"), ("chunks", "F1", "chunks_f1"),
           ("chunks", "Hit@10", "chunks_hit_at_10"), ("chunks", "MRR", "chunks_mrr")]


def _holm(ps: list[float]) -> list[float]:
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def _quality(data: dict, ok: list[str]) -> dict:
    """Per-arm means and paired contrasts of the 10 retrieval metrics."""
    import random

    from scipy.stats import wilcoxon

    val = lambda a, i, key: (data[a][i].get("scores") or {}).get(key) or 0.0
    table = {a: {lvl: {} for lvl in ("files", "chunks")} for a in ORDER}
    for a in ORDER:
        for lvl, name, key in QUALITY:
            table[a][lvl][name] = round(st.mean(val(a, i, key) for i in ok), 3)
    tests, rnd = {}, random.Random(0)
    for x, y in (("v4.3", "no-graph"), ("v4.3", "v2"), ("v2", "no-graph")):
        res = []
        for lvl, name, key in QUALITY:
            d = [val(x, i, key) - val(y, i, key) for i in ok]
            boots = sorted(st.mean(rnd.choices(d, k=len(d))) for _ in range(10000))
            nz = [v for v in d if abs(v) > 1e-12]
            p = float(wilcoxon(nz).pvalue) if nz else 1.0
            res.append({"level": lvl, "metric": name, "delta": round(st.mean(d), 3),
                        "ci95": [round(boots[250], 3), round(boots[9750], 3)],
                        "p": round(p, 4), "wins": sum(v > 1e-12 for v in d),
                        "losses": sum(v < -1e-12 for v in d)})
        for r, ph in zip(res, _holm([r["p"] for r in res])):
            r["p_holm"] = round(ph, 4)
        tests[f"{x} vs {y}"] = res
    return {"k": 10, "table": table, "tests": tests}


def report() -> dict:
    data = {a: _load(a) for a in ORDER}
    ids = sorted(set.intersection(*(set(d) for d in data.values()))) if all(data.values()) else []
    ok = [i for i in ids
          if not any(data[a][i]["attempts"][-1]["degraded"] for a in ORDER)]
    summary = {"n_complete": len(ids), "n_ok": len(ok), "arms": {}, "contrasts": {}}
    stages = {a: {i: _stage_sums(data[a][i]) for i in ok} for a in ORDER}
    for a in ORDER:
        keys = next(iter(stages[a].values()), {}).keys()
        summary["arms"][a] = {
            k: {"mean": round(st.mean(v[k] for v in stages[a].values()), 2),
                "median": round(st.median(v[k] for v in stages[a].values()), 2)}
            for k in keys} if ok else {}
        sc = [data[a][i].get("scores") or {} for i in ok]
        for m in ("files_f1", "chunks_recall", "chunks_f1"):
            vals = [x[m] for x in sc if isinstance(x.get(m), (int, float))]
            if vals:
                summary["arms"][a][m] = round(st.mean(vals), 3)
        if ok:
            summary["arms"][a]["n_subq_total"] = sum(v["n_subq"] for v in stages[a].values())
            summary["arms"][a]["n_layer1_fallback_total"] = sum(
                v["n_layer1_fallback"] for v in stages[a].values())
            summary["arms"][a]["total_by_slot"] = {
                slot: round(st.mean(stages[a][i]["total"] for i in ok
                                    if data[a][i]["slot"] == slot), 2)
                for slot in sorted({data[a][i]["slot"] for i in ok})}
    if ok:
        for x, y in (("v4.3", "v2"), ("v4.3", "no-graph"), ("v2", "no-graph")):
            for key, label in (("total", ""), ("total_excl_decompose", " excl. decompose")):
                summary["contrasts"][f"{x} vs {y}{label}"] = _paired(
                    [stages[x][i][key] for i in ok],
                    [stages[y][i][key] for i in ok])
    if ok:
        summary["quality"] = _quality(data, ok)
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", choices=list(WORKERS))
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    if args.worker:
        worker(args.worker)
    elif args.report:
        report()
    else:
        drive()


if __name__ == "__main__":
    main()

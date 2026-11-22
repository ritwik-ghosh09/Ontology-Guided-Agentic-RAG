"""Deterministic A/B of the concept-vector space (dense / dense_de / margin).

Isolates the effect of CONCEPT_VECTOR_MODE + CONCEPT_EN_MARGIN on the graph
retriever: every LLM touch-point is OFF (no LLM nomination, no Reflector —
seed arbitration falls back to the merged vector+probe nomination order,
child reflection to top-k by walk mass — and Stage-5 takes its
description-cosine fallback), so the only varying input is the concept
vectors. Everything the mode touches is exercised: parent vector nomination,
child cosines (HAS_SUBTHEME PPR weights) and member alignment (W2 masses).

One subprocess per arm (the mode is read from the environment and the member
alignment cache is per process):

    python eval/test/ab_concept_vectors.py                      # default arms
    python eval/test/ab_concept_vectors.py --arms hetero de de_margin:0.5
    python eval/test/ab_concept_vectors.py --arm de_margin:0.5  # one arm (child)

Writes eval/test/results/ab_concept_vectors.json (per-arm aggregates +
per-row predictions).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

DEFAULT_ARMS = ["hetero", "de", "de_margin:0.25", "de_margin:0.5",
                "de_margin:1.0"]
OUT = Path(__file__).resolve().parent / "results" / "ab_concept_vectors.json"
BATCH = 12   # sub-queries per retrieve_batch (one GDS projection each)


def _split(s: str) -> list[str]:
    return [x for x in (s or "").split("|") if x]


def _rss_mb() -> int:
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) // 1024
    return 0


def _start_mem_watchdog(limit_mb: int) -> None:
    """Log RSS every 5 s; past ``limit_mb`` dump every thread's stack and
    exit (the box has no swap — the kernel OOM killer would otherwise take
    the process without a trace)."""
    import faulthandler
    import threading

    def watch():
        peak = 0
        while True:
            rss = _rss_mb()
            if rss > peak + 1024:
                peak = rss
                print(f"[mem] rss={rss}MB", file=sys.stderr, flush=True)
            if rss > limit_mb:
                print(f"[mem] LIMIT {limit_mb}MB exceeded — stacks:",
                      file=sys.stderr, flush=True)
                faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
                os._exit(3)
            time.sleep(5)

    threading.Thread(target=watch, daemon=True).start()


def run_arm(arm: str) -> dict:
    """Run one arm in THIS process (env already set by the parent)."""
    import logging

    _start_mem_watchdog(int(os.getenv("AB_MEM_LIMIT_MB", "18000")))
    logging.disable(logging.WARNING)
    from dotenv import load_dotenv

    load_dotenv(REPO_ROOT / ".env")
    import agents.graph_retriever_agent as gra
    from agents.graph_walk import GraphStore
    from matching import file_regex_match
    from metrics import hit_rate_at_k, mrr_at_k, recall_at_k

    class _NoLLM:   # Stage-5: force the deterministic description cosine
        strong = None

        def structured(self, *a, **k):
            return None

    gra.get_llm = lambda: _NoLLM()

    from v6_data import load_v6          # the v6 sets (main + diagnostic)

    rows = load_v6("all")
    agent = gra.GraphRetrieverAgent(GraphStore(), reflector=None)
    results = []
    t0 = time.time()
    for i in range(0, len(rows), BATCH):
        batch = rows[i:i + BATCH]
        res = agent.retrieve_batch(
            [r["question"] for r in batch], llm_nomination=False,
        )
        results.extend(res)
        print(f"[{arm}] {len(results)}/{len(rows)} ({time.time() - t0:.0f}s)",
              file=sys.stderr, flush=True)

    per_row, agg = [], {}

    def add(key, v):
        agg.setdefault(key, []).append(v)

    n_het = n_tot = 0
    for r, g in zip(rows, results):
        seeds = [s["concept_id"] if isinstance(s, dict) else s
                 for s in g.seeds]
        children = [c["concept_id"] if isinstance(c, dict) else c
                    for c in g.reflected_children]
        vec_noms = [n for n in g.seed_nominations
                    if n.get("nominator") == "vector"]
        n_het += sum(1 for n in vec_noms if n.get("vector_used") == "dense")
        n_tot += len(vec_noms)
        vec_ids = [n["concept_id"] for n in vec_noms]
        files = [f["filepath"] for f in g.ranked_files]
        gold_seeds = _split(r["gold_seed_concepts"])
        gold_children = _split(r["gold_child_concepts"])
        gold_files = _split(r["gold_files"])
        # regex-tolerant file matching (multi-issue periodicals)
        matched = [next((gf for gf in gold_files if file_regex_match(f, gf)),
                        f) for f in files]

        add("vecnom.recall@10", recall_at_k(vec_ids, gold_seeds, 10))
        add("vecnom.mrr@10", mrr_at_k(vec_ids, gold_seeds, 10))
        add("seeds.hit@4", hit_rate_at_k(seeds, gold_seeds, 4))
        add("seeds.recall@4", recall_at_k(seeds, gold_seeds, 4))
        if gold_children:
            add("children.recall@10",
                recall_at_k(children, gold_children, 10))
        add("files.recall@10", recall_at_k(matched, gold_files, 10))
        add("files.hit@10", hit_rate_at_k(matched, gold_files, 10))
        add("files.mrr@10", mrr_at_k(matched, gold_files, 10))
        per_row.append({"id": r["id"], "seeds": seeds,
                        "children": children[:10], "files": files[:10],
                        "vector_nominations": vec_noms[:10]})
    summary = {k: round(sum(v) / len(v), 4) for k, v in sorted(agg.items())}
    summary["vecnom.het_share"] = round(n_het / max(n_tot, 1), 4)
    summary["n"] = len(rows)
    summary["elapsed_s"] = round(time.time() - t0, 1)
    return {"arm": arm, "summary": summary, "rows": per_row}


def _env_for(arm: str) -> dict:
    mode, _, margin = arm.partition(":")
    env = dict(os.environ, CONCEPT_VECTOR_MODE=mode)
    if margin:
        env["CONCEPT_EN_MARGIN"] = margin
    return env


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=DEFAULT_ARMS)
    ap.add_argument("--arm", help="(internal) run a single arm in-process")
    args = ap.parse_args()

    if args.arm:
        print(json.dumps(run_arm(args.arm), ensure_ascii=False))
        return

    out = {}
    for arm in args.arms:
        proc = subprocess.run(
            [sys.executable, __file__, "--arm", arm],
            env=_env_for(arm), capture_output=True, text=True,
        )
        if proc.returncode != 0:
            print(f"arm {arm} FAILED:\n{proc.stderr[-2000:]}")
            continue
        res = json.loads(proc.stdout.strip().splitlines()[-1])
        out[arm] = res
        print(arm, json.dumps(res["summary"]), flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False),
                   encoding="utf-8")
    print(f"written {OUT}")


if __name__ == "__main__":
    main()

"""Stage-wise retrieval scoring of the live pipeline on the v6 sets.

Stages scored (Evaluation.md §1 and §V6.10), per question type and set:
  S0  decade filter     — extract_decades(q) == decade_filter_expected
                          (offline determinism) and the live buckets
  S1  parent seeds      — gold_seed_concepts at k=4
  S3  child reflection  — gold_child_concepts at k=10 (parent-only rows: null)
  S4  graph file ranking— ranked_files vs gold_files
  S5  fused L1 files    — prior_files vs gold_files
  S6  Layer-2 chunks    — the TODOs' chunks: file recall@20, chunk recall@20
                          vs gold_chunk_ids, and per-step support of the gold
                          decomposition (hop recall, chain complete)

Runs the pipeline in deterministic mode (``use_llm_orchestration=False``);
``run_eval.py`` scores the full agentic pipeline and the answers.

Usage:
    python eval/test/run_retrieval_eval.py --offline            # S0 parser check
    python eval/test/run_retrieval_eval.py [--set main] [--k 10] [--limit N]
        [--dataset PATH] [--out eval/test/results/v6/retrieval_results.json]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from matching import chunk_match_scores, hop_support_scores  # noqa: E402
from metrics import (hit_rate_at_k, mean, mrr_at_k, ndcg_at_k,  # noqa: E402
                     precision_at_k, recall_at_k)
from v6_data import load_v6  # noqa: E402


def score_ranked(ranked: list[str], gold: list[str], k: int) -> dict:
    return {
        f"recall@{k}": recall_at_k(ranked, gold, k),
        f"mrr@{k}": mrr_at_k(ranked, gold, k),
        f"ndcg@{k}": ndcg_at_k(ranked, gold, k),
        "hit@4": hit_rate_at_k(ranked, gold, 4),
        f"precision@{k}": precision_at_k(ranked, gold, k),
    }


def _dedup(xs):
    seen, out = set(), []
    for x in xs:
        if x and x not in seen:
            seen.add(x)
            out.append(x)
    return out


def _expected(r: dict) -> str:
    return ",".join(str(d) for d in r["_decades_expected"])


def run_offline_mode(rows: list[dict]) -> list[dict]:
    """Deterministic S0-only mode: validates the decade parser on every row."""
    from agents.graph_retriever_agent import extract_decades
    out = []
    for r in rows:
        got = extract_decades(r["question"])
        dec = ",".join(str(d) for d in got["decades"]) if got else ""
        out.append({
            "id": r["id"], "set": r["set"], "question_type": r["question_type"],
            "s0_decade_ok": dec == _expected(r),
            "s0_got": dec, "s0_expected": _expected(r),
        })
    return out


def run_live(rows: list[dict], k: int, limit: int | None) -> list[dict]:
    from agents.orchestrator import AgenticPipeline
    pipe = AgenticPipeline(use_llm_orchestration=False)
    results = []
    for i, r in enumerate(rows[: limit or len(rows)]):
        t0 = time.time()
        try:
            res = pipe.run(r["question"])
        except Exception as e:  # never let one question kill the run
            results.append({"id": r["id"], "set": r["set"], "error": str(e),
                            "question_type": r["question_type"]})
            continue
        elapsed = time.time() - t0
        seeds, children, graph_files, l1_files, chunks = [], [], [], [], []
        live_dec: set[int] = set()
        for tr in res.get("todo_results", []):
            g = tr.get("graph") or {}
            seeds += [s.get("concept_id") for s in g.get("seeds", [])]
            children += [c.get("concept_id") for c in g.get("reflected_children", [])]
            graph_files += [f.get("filepath") for f in g.get("ranked_files", [])]
            l1_files += [f if isinstance(f, str) else f.get("filepath")
                         for f in tr.get("prior_files") or []]
            chunks += [(c.get("id"), c.get("chunk_index")) for c in tr.get("chunks") or []]
            live_dec.update((g.get("decade_filter") or {}).get("decades") or [])
        chunk_ids = _dedup(f"{fp}#{ix}" for fp, ix in chunks if fp and ix is not None)
        chunk_files = _dedup(fp for fp, _ in chunks if fp)
        s6 = {"file_recall@20": recall_at_k(chunk_files, r["_gold_files"], 20)}
        cm = chunk_match_scores(chunk_ids, r["_gold_chunks"], r["_context_chunks"], k=20)
        if cm:
            s6.update({"chunk_recall@20": cm["recall_at_20"],
                       "chunk_ndcg@20": cm["ndcg_at_k"]})
        hp = hop_support_scores(r["decomposition"], chunk_ids, chunk_files)
        if hp:
            s6.update({"hop_recall_chunk": hp["hop_recall_chunk"],
                       "chain_complete_chunk": hp["chain_complete_chunk"]})
        results.append({
            "id": r["id"], "set": r["set"], "question_type": r["question_type"],
            "reasoning_type": r.get("reasoning_type", ""),
            "elapsed_s": round(elapsed, 1),
            "s0_decade_ok": ",".join(str(d) for d in sorted(live_dec)) == _expected(r),
            "s1_seeds": score_ranked(_dedup(seeds), r["_seeds"], 4),
            # parent-only rows (no gold children): S3 is null (T.4)
            "s3_children": (score_ranked(_dedup(children), r["_children"], 10)
                            if r["_children"] else None),
            "s4_graph_files": score_ranked(_dedup(graph_files), r["_gold_files"], k),
            "s5_fused_l1": score_ranked(_dedup(l1_files), r["_gold_files"], k),
            "s6_l2_chunks": s6,
            "pred_seeds": _dedup(seeds)[:6], "gold_seeds": r["_seeds"],
            "pred_children": _dedup(children)[:10], "gold_children": r["_children"],
            "pred_files_top10": _dedup(graph_files)[:10], "gold_files": r["_gold_files"],
        })
        print(f"[{i+1}/{len(rows[:limit or len(rows)])}] {r['id']} done in {elapsed:.0f}s")
    return results


def aggregate(results: list[dict]) -> dict:
    groups: dict[str, dict[str, list[float]]] = {}
    for res in results:
        if "error" in res:
            continue
        for g in (res["question_type"], f"set:{res['set']}", "ALL"):
            bucket = groups.setdefault(g, {})
            for stage in ("s1_seeds", "s3_children", "s4_graph_files",
                          "s5_fused_l1", "s6_l2_chunks"):
                for mname, v in (res.get(stage) or {}).items():
                    bucket.setdefault(f"{stage}.{mname}", []).append(v)
            bucket.setdefault("s0_decade", []).append(1.0 if res["s0_decade_ok"] else 0.0)
    return {g: {m: round(mean(v), 4) for m, v in ms.items()}
            for g, ms in sorted(groups.items())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["main", "diagnostic", "all"], default="all")
    ap.add_argument("--dataset", default=None, help="any file in the v6 schema")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent
                                         / "results" / "v6" / "retrieval_results.json"))
    ap.add_argument("--offline", action="store_true",
                    help="S0 decade-parser check only (no live stores)")
    args = ap.parse_args()

    rows = load_v6(args.set, args.dataset)
    if args.offline:
        results = run_offline_mode(rows)
        ok = sum(1 for r in results if r["s0_decade_ok"])
        print(f"S0 decade determinism: {ok}/{len(results)} PASS")
        for r in results:
            if not r["s0_decade_ok"]:
                print(f"  {r['id']}: got {r['s0_got']!r} expected {r['s0_expected']!r}")
        return
    results = run_live(rows, args.k, args.limit)
    summary = aggregate(results)
    print(json.dumps(summary.get("ALL", {}), indent=2, ensure_ascii=False))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"summary_by_group": summary, "results": results}, fh,
                  ensure_ascii=False, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

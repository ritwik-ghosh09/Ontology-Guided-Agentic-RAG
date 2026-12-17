"""rerank_k benchmark for the local jina-reranker-v2.

How many fused Layer-2 candidates should the cross-encoder
see? More candidates can find better chunks but cost CPU time.
"""

from __future__ import annotations

import json
import resource
import statistics
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

KS = (20, 30, 40, 50, 75, 100)
TOP_N = 20
OVERLAP_MIN = 0.9
LATENCY_P90_MAX = 3.0
CONCURRENCY = 4
N_EVAL = 8
OUT = REPO / "eval/test/results/bench_rerank_k.json"


def _questions() -> list[dict]:
    qs = []
    for line in (REPO / "eval/test/results/ab_causal_hints/runs.jsonl").open():
        r = json.loads(line)
        qs.append({"q": (r.get("todos") or [r["question"]])[0],
                   "gold": [], "src": r["id"]})
    sys.path.insert(0, str(REPO / "eval" / "test"))
    from v6_data import load_v6          # the v6 sets (main + diagnostic)

    rows = [r for r in load_v6("all") if r["_gold_files"]]
    step = max(1, len(rows) // N_EVAL)
    for r in rows[::step][:N_EVAL]:
        qs.append({"q": r["question"], "src": r["id"],
                   "gold": [g for g in r["gold_files"].split("|") if g]})
    return qs


def _p90(xs: list[float]) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(0.9 * (len(xs) - 1))))]


def main() -> None:
    from agents.llm import get_raw_dense_embedder, get_raw_sparse_embedder
    from retrieval.layer2_retriever import Layer2Retriever
    from retrieval.reranker import JinaReranker

    l2 = Layer2Retriever(dense=get_raw_dense_embedder(),
                         sparse=get_raw_sparse_embedder())
    rr = JinaReranker()
    assert rr.backend == "local", f"expected the local backend, got {rr.backend}"
    qs = _questions()
    print(f"{len(qs)} sub-questions", flush=True)
    # candidates once per question: the RRF top-100 (no rerank)
    for q in qs:
        hits = l2.retrieve(q["q"], top_k=max(KS), rerank=False)
        q["ids"] = [h.id for h in hits]
        q["docs"] = [h.text_chunk for h in hits]
    rr.rerank("warm-up", ["a", "b"], top_n=2)

    per_k: dict[int, dict] = {}
    tops: dict[int, list[list[str]]] = {}
    for k in KS:
        lat, top_ids = [], []
        for q in qs:
            t = time.perf_counter()
            ranked = rr.rerank(q["q"], q["docs"][:k], top_n=TOP_N)
            lat.append(time.perf_counter() - t)
            top_ids.append([f"{q['ids'][i]}#{i}" for i, _ in ranked])
        tops[k] = top_ids
        # 4 TODOs at once: each thread reranks a different question
        conc = []
        lock = threading.Lock()

        def worker(chunk):
            for q in chunk:
                t = time.perf_counter()
                rr.rerank(q["q"], q["docs"][:k], top_n=TOP_N)
                with lock:
                    conc.append(time.perf_counter() - t)

        groups = [qs[i::CONCURRENCY] for i in range(CONCURRENCY)]
        ths = [threading.Thread(target=worker, args=(g,)) for g in groups]
        for th in ths:
            th.start()
        for th in ths:
            th.join()
        per_k[k] = {"latency_mean_s": round(statistics.mean(lat), 3),
                    "latency_p90_s": round(_p90(lat), 3),
                    "latency_conc4_p90_s": round(_p90(conc), 3),
                    "peak_rss_mb": resource.getrusage(
                        resource.RUSAGE_SELF).ru_maxrss // 1024}
        print(k, per_k[k], flush=True)
        OUT.with_suffix(".partial.json").write_text(
            json.dumps({str(x): v for x, v in per_k.items()}, indent=1))

    ref = tops[max(KS)]
    for k in KS:
        ov, gold_hits = [], 0
        for q, top_k, top_ref in zip(qs, tops[k], ref):
            ov.append(len(set(top_k) & set(top_ref)) / TOP_N)
            files = {t.split("#")[0] for t in top_k}
            gold_hits += sum(1 for g in q["gold"] if g in files)
        per_k[k].update(overlap_at20=round(statistics.mean(ov), 3),
                        gold_hits=gold_hits)
    g_ref = per_k[max(KS)]["gold_hits"]
    ok = [k for k in KS
          if per_k[k]["overlap_at20"] >= OVERLAP_MIN
          and per_k[k]["gold_hits"] >= g_ref - 1
          and per_k[k]["latency_conc4_p90_s"] <= LATENCY_P90_MAX]
    within = [k for k in KS if per_k[k]["latency_conc4_p90_s"] <= LATENCY_P90_MAX]
    quality = [k for k in KS
               if per_k[k]["overlap_at20"] >= OVERLAP_MIN
               and per_k[k]["gold_hits"] >= g_ref - 1]
    chosen = (min(ok) if ok else max(within) if within
              else min(quality) if quality else max(KS))
    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "n_questions": len(qs), "n_with_gold": sum(1 for q in qs if q["gold"]),
        "ks": list(KS), "top_n": TOP_N,
        "rule": (f"smallest k with overlap@20 >= {OVERLAP_MIN} vs k={max(KS)} "
                 f"and gold hits >= k={max(KS)}'s - 1, if its p90 latency with "
                 f"{CONCURRENCY} concurrent calls <= {LATENCY_P90_MAX}s; else "
                 "the largest k within that latency"),
        "per_k": {str(k): v for k, v in per_k.items()},
        "chosen_rerank_k": chosen,
        "reason": ("meets quality + latency" if ok else
                   "largest k within the latency budget" if within else
                   "latency budget infeasible on this CPU for every k — "
                   "smallest k meeting the quality bar"),
        "batch_size": __import__("retrieval.reranker", fromlist=["x"]).LOCAL_BATCH,
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({k: per_k[k] for k in KS}, indent=1))
    print("chosen rerank_k =", chosen, f"({payload['reason']})")


if __name__ == "__main__":
    main()

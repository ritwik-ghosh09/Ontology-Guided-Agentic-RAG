"""Score v6 captures (eval/test/capture_v6.py output) with the default v6
metric — Evaluation.md V6.10 "Default_Evaluation_Metric" / "How we report".

Per item, against the v6 gold (Ontology v3.3):

- chunks   : ``selected_chunks`` vs ``gold_chunk_ids`` — recall, precision,
             F1, hit@10, MRR (exact full-string ids ``<path>#<index>``)
- files    : ``selected_files`` vs ``gold_files`` — same metrics, fuzzy match
- seeds    : ``retrieved_seeds`` vs ``gold_seed_concepts`` — recall,
             precision, F1, hit, MRR (pipeline order)            [graph lane]
- children : ``retrieved_children`` vs ``gold_child_concepts`` — same; null
             when the item has no gold children                  [graph lane]
- evidence : 2Wiki evidence on ``gold_evidence_relations`` — each relation is
             a (source, REL, target) triple; walked triples rebuilt from
             ``todos`` (T.3, v3.3 links); EM + set P/R/F1; null when the
             gold relations are empty                            [graph lane]
- answer   : GraphRAG-Bench answer correctness vs ``gold_answer`` (judge;
             not on Unbeantwortbar items)
- joint    : 2Wiki Joint EM/F1 = answer (statement TP/FP/FN) × evidence
                                                                  [graph lane]

The graph-lane metrics are skipped for a Layer-1-only capture
(``graph_lane`` = False). Judge: gpt-oss-120b on FAU (one judge per run);
judge results are cached in ``<capture>.judge.jsonl`` so reruns resume.

    .venv/bin/python eval/test/score_v6_captures.py \\
        eval/test/results/gpt-oss-120b_v6_upgraded.csv \\
        eval/test/results/gpt-oss-120b_v6_upgraded_layer1_only.csv [--no-judge]

Other sets in the v6 schema: ``--dataset eval/eval_v7.csv --ontology v4
--out-dir eval/test/results/v7`` scores against that file's golds on the
v4.3 graph (causal + RELATES_TO links, as run_v7.py).

Generated answers are read by the judge up to a per-capture limit
(``bench_metrics.dynamic_answer_cap``): the mean answer length, no limit
when the longest answer is below 2,500 chars.

Outputs (eval/test/results/v6/): ``<capture>.scores.csv`` (one row per
item), ``<capture>.summary.json`` (means per question type / set / total),
and ``paired_<a>__<b>.json`` when two captures are given (per-item
differences on the shared metrics: 95 % bootstrap interval, paired
sign-flip p-value).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TEST_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(TEST_DIR))

ONTO_DIR = REPO_ROOT / "visualization/concept_pipeline/out"
NODES_JSON = ONTO_DIR / "v3_nodes.json"              # v3.3, as the v6 gold
CAUSAL_JSON = ONTO_DIR / "v3_4/causal_edges.json"    # v3.3 links (18)
OUT_DIR = TEST_DIR / "results" / "v6"
JUDGE_MODEL = os.getenv("EVAL_JUDGE_MODEL", "gpt-oss-120b")
JUDGE_PROVIDER = os.getenv("EVAL_JUDGE_PROVIDER", "fau")
K = 10

SHARED = ["chunks_recall", "chunks_precision", "chunks_f1", "chunks_hit10",
          "chunks_mrr", "files_recall", "files_precision", "files_f1",
          "files_hit10", "files_mrr", "answer_correctness"]
GRAPH = [f"{p}_{m}" for p in ("seeds", "children")
         for m in ("recall", "precision", "f1", "hit", "mrr")] + [
    "evidence_em", "evidence_precision", "evidence_recall", "evidence_f1",
    "joint_em", "joint_precision", "joint_recall", "joint_f1"]
# --answer-metric coverage (one-off test run, 2026-10-19): GraphRAG-Bench
# coverage vs the gold answer, faithfulness to the generator's excerpts as
# the padding guard; Joint R = coverage × evidence recall, Joint P =
# faithfulness × evidence precision. The generator's excerpts are read up to
# 64,000 chars (fixed cap: max 31,800 measured; shared budget since
# 2026-11-08: 60,000 + headers); answers up to the capture's dynamic cap
# (the v6 coverage run of 2026-10-19 used a fixed 10,000).
COVERAGE_ANSWER = ["coverage", "faithfulness"]
COVERAGE_JOINT = ["joint_precision", "joint_recall", "joint_f1"]
GENERATOR_CHUNK_CHARS = 1800      # agents/orchestrator.py, per-excerpt budget before 2026-11-08
JUDGE_CONTEXT_CHARS = 64_000
JUDGE_STATEMENT_CHARS = 20_000
ANSWER_DETAIL = ["answer_em", "answer_precision", "answer_recall",
                 "answer_factuality", "answer_semantic_sim",
                 "answer_tp", "answer_fp", "answer_fn"]


# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #

def _load_onto(version: str = "v3"):
    """(parent_of, links) of the graph the golds refer to: v3 = Ontology
    v3.3 files (v6 golds); v4 = the live v4.3 graph with its causal and
    RELATES_TO links (v7 golds, as run_v7.py scores them)."""
    if version == "v4":
        from agents.graph_walk import GraphStore

        snap = GraphStore().snapshot()
        dag = {(s, rel, t) for s, outs in snap.causal_out.items()
               for (t, rel, _w, _e) in outs}
        dag |= {(s, "RELATES_TO", t) for s, outs in snap.related.items()
                for (t, _a, _e) in outs}
        return snap.parent_of, dag
    nodes = json.loads(NODES_JSON.read_text(encoding="utf-8"))["nodes"]
    parent_of = {n["concept_id"]: n["parent_concept"] for n in nodes
                 if n.get("granularity") == "child"}
    edges = json.loads(CAUSAL_JSON.read_text(encoding="utf-8"))["edges"]
    dag = {(e["source"], e["relation"], e["target"]) for e in edges}
    return parent_of, dag


def _jl(s: str) -> list:
    try:
        v = json.loads(s) if s else []
    except json.JSONDecodeError:
        return []
    return v if isinstance(v, list) else []


def _read_capture(path: Path) -> list[dict]:
    csv.field_size_limit(10 ** 9)
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


# --------------------------------------------------------------------------- #
# Per-item metrics
# --------------------------------------------------------------------------- #

def _ranked(retrieved: list[str], gold: list[str]) -> dict:
    """Set P/R/F1 + hit (any gold in the list) + MRR, pipeline order."""
    from matching import prf

    r = [x for x in dict.fromkeys(retrieved) if x]
    s = prf(r, gold)
    first = next((i for i, x in enumerate(r, 1) if x in set(gold)), None)
    return {"recall": s["recall"], "precision": s["precision"], "f1": s["f1"],
            "hit": 1.0 if first else 0.0, "mrr": 1.0 / first if first else 0.0}


def _evidence(todos, gold_rel: str, easy_mode: bool, parent_of, dag) -> dict:
    """2Wiki evidence: gold relations as triples vs the walked triples."""
    from matching import parse_gold_relations, reconstruct_traversed

    gold = set(parse_gold_relations(gold_rel))
    if not gold:
        return {}
    walked = set(reconstruct_traversed(todos, parent_of, dag,
                                       easy_mode=easy_mode))
    hit = len(gold & walked)
    p = hit / len(walked) if walked else 0.0
    r = hit / len(gold)
    return {"evidence_em": 1.0 if walked == gold else 0.0,
            "evidence_precision": p, "evidence_recall": r,
            "evidence_f1": 2 * p * r / (p + r) if p + r else 0.0,
            "evidence_n_walked": len(walked), "evidence_n_gold": len(gold)}


def _answer_side(stats: dict) -> dict:
    """GraphRAG-Bench statement counts -> 2Wiki answer P / R / EM."""
    tp, fp, fn = stats.get("tp"), stats.get("fp"), stats.get("fn")
    if tp is None:
        return {}
    p = tp / (tp + fp) if tp + fp else (1.0 if not fn else 0.0)
    r = tp / (tp + fn) if tp + fn else (1.0 if not fp else 0.0)
    return {"answer_em": 1.0 if fp == 0 and fn == 0 else 0.0,
            "answer_precision": p, "answer_recall": r,
            "answer_factuality": stats.get("factuality"),
            "answer_semantic_sim": stats.get("semantic_sim"),
            "answer_tp": tp, "answer_fp": fp, "answer_fn": fn}


def _joint(row: dict) -> dict:
    """2Wiki Joint: P = P_ans × P_ev, R = R_ans × R_ev, EM = EM_ans × EM_ev."""
    need = ("answer_precision", "answer_recall", "answer_em",
            "evidence_precision", "evidence_recall", "evidence_em")
    if any(row.get(k) is None for k in need):
        return {}
    p = row["answer_precision"] * row["evidence_precision"]
    r = row["answer_recall"] * row["evidence_recall"]
    return {"joint_precision": p, "joint_recall": r,
            "joint_f1": 2 * p * r / (p + r) if p + r else 0.0,
            "joint_em": row["answer_em"] * row["evidence_em"]}


def _joint_coverage(row: dict) -> dict:
    """Joint R = coverage × evidence recall, P = faithfulness × evidence
    precision, F1 = 2PR / (P + R) (no EM in this mode)."""
    need = ("coverage", "faithfulness", "evidence_recall", "evidence_precision")
    if any(row.get(k) is None for k in need):
        return {}
    r = row["coverage"] * row["evidence_recall"]
    p = row["faithfulness"] * row["evidence_precision"]
    return {"joint_precision": p, "joint_recall": r,
            "joint_f1": 2 * p * r / (p + r) if p + r else 0.0}


def generator_excerpts(cap: dict) -> list[str]:
    """The excerpts the Generator was shown (agents/orchestrator.py
    ``_excerpts``): per chunk its question-matching windows within its
    budget, numbered as in the prompt. Since 2026-11-08 the citations carry
    each chunk's share of the evidence budget (``excerpt_chars``); older
    captures had a fixed 1,800 chars per selected chunk."""
    from retrieval.text_windows import best_windows

    cits = cap.get("citations")
    cits = cits if isinstance(cits, list) else _jl(cits)
    if cits and all("excerpt_chars" in c for c in cits):
        return [f"[{i}] {c.get('title', '')}\n"
                + best_windows(c.get("text_chunk", ""), cap["question"],
                               c["excerpt_chars"], size=900, overlap=100)
                for i, c in enumerate(cits, 1)]
    out = []
    for i, c in enumerate(_jl(cap.get("selected_chunk_texts")), 1):
        ex = best_windows(c.get("text", ""), cap["question"],
                          GENERATOR_CHUNK_CHARS, size=900, overlap=100)
        out.append(f"[{i}] {c.get('title', '')}\n{ex}")
    return out


def score_item(cap: dict, gold: dict, graph: bool, parent_of, dag) -> dict:
    from matching import chunk_match_scores, file_match_scores

    out = {"id": gold["id"], "set": gold["set"],
           "question_type": gold["question_type"],
           "difficulty": gold.get("difficulty", ""),
           "answerable": gold["answerable"], "graph_lane": graph,
           "error": bool(cap.get("error"))}
    sel_chunks = list(dict.fromkeys(_jl(cap.get("selected_chunks"))))
    sel_files = list(dict.fromkeys(_jl(cap.get("selected_files"))))
    ch = chunk_match_scores(sel_chunks, gold["_gold_chunks"], None, k=K)
    fi = file_match_scores(sel_files, gold["_gold_files"], k=K)
    out.update({"chunks_recall": ch["recall"], "chunks_precision": ch["precision"],
                "chunks_f1": ch["f1"], "chunks_hit10": ch["hit_rate_at_k"],
                "chunks_mrr": ch["mrr"], "files_recall": fi["recall"],
                "files_precision": fi["precision"], "files_f1": fi["f1"],
                "files_hit10": fi["hit_rate_at_k"], "files_mrr": fi["mrr"]})
    if graph:
        for name, ret, g in (("seeds", _jl(cap.get("retrieved_seeds")),
                              gold["_seeds"]),
                             ("children", _jl(cap.get("retrieved_children")),
                              gold["_children"])):
            if not g:          # parent-only item: children not scored
                continue
            out.update({f"{name}_{k}": v for k, v in _ranked(ret, g).items()})
        out.update(_evidence(_jl(cap.get("todos")),
                             gold.get("gold_evidence_relations", ""),
                             not gold["_children"], parent_of, dag))
    # an error row has empty selections, so it scores 0 (never dropped)
    return out


# --------------------------------------------------------------------------- #
# Judge (answer correctness), cached per capture
# --------------------------------------------------------------------------- #

def make_judge():
    if "glm" in JUDGE_MODEL.lower():
        sys.exit("GLM is never used as a judge")
    os.environ["LLM_PROVIDERS"] = JUDGE_PROVIDER     # pin before the client
    from agents.llm import get_llm
    from bench_metrics import _LlmJudge, semantic_similarity

    llm = get_llm()
    if not llm.register_user_model(JUDGE_MODEL, JUDGE_PROVIDER):
        sys.exit(f"judge {JUDGE_MODEL!r} not usable on {JUDGE_PROVIDER!r}")
    semantic_similarity("a", "b")                    # load the embedder once
    print(f"judge {JUDGE_MODEL} on {JUDGE_PROVIDER}", flush=True)
    return _LlmJudge(JUDGE_MODEL)


def judge_answers(judge, items: list[tuple[dict, dict]], cache_path: Path,
                  workers: int, mode: str = "correctness",
                  answer_cap: int | None = None) -> dict:
    """Judge results per id, merged from ``cache_path`` (one JSON record per
    line; records of both modes share the file). Only missing fields are
    judged; a failed judgement (None) is not cached, so a rerun retries it.
    ``answer_cap`` bounds the generated answer the judge reads (None: whole)."""
    from bench_metrics import (
        compute_answer_correctness, compute_coverage, compute_faithfulness,
    )

    need = ["tp"] if mode == "correctness" else COVERAGE_ANSWER
    cache: dict[str, dict] = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                cache.setdefault(d["id"], {}).update(d)
    todo = [(c, g) for c, g in items if g["answerable"] and not c.get("error")
            and any(cache.get(g["id"], {}).get(k) is None for k in need)]
    lock = threading.Lock()

    def job(cg):
        cap, gold = cg
        have = cache.get(gold["id"], {})
        rec: dict = {"id": gold["id"], "answer_cap": answer_cap}
        if mode == "correctness":
            stats: dict = {}
            ac = compute_answer_correctness(judge, gold["question"],
                                            cap["answer"], gold["gold_answer"],
                                            stats=stats,
                                            max_answer_chars=answer_cap)
            if stats.get("tp") is not None:
                rec.update(answer_correctness=ac, **stats)
        else:
            if have.get("coverage") is None:
                rec["coverage"] = compute_coverage(
                    judge, gold["question"], gold["gold_answer"], cap["answer"],
                    max_response_chars=answer_cap)
            if have.get("faithfulness") is None:
                rec["faithfulness"] = compute_faithfulness(
                    judge, gold["question"], cap["answer"],
                    generator_excerpts(cap),
                    max_answer_chars=answer_cap,
                    max_context_chars=JUDGE_CONTEXT_CHARS,
                    max_statement_chars=JUDGE_STATEMENT_CHARS)
        rec = {k: v for k, v in rec.items() if v is not None}
        if len(rec) > 2 or (answer_cap is None and len(rec) > 1):
            with lock:
                with cache_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        done = {k: rec.get(k, have.get(k)) for k in
                (["answer_correctness", "tp", "fp", "fn"]
                 if mode == "correctness" else COVERAGE_ANSWER)}
        print(f"  {gold['id']}: " + " ".join(
            f"{k}={'FAILED' if v is None else round(v, 3)}"
            for k, v in done.items()), flush=True)
        return rec

    if todo:
        print(f"judging {len(todo)} answers ({mode})", flush=True)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for rec in ex.map(job, todo):
                cache.setdefault(rec["id"], {}).update(rec)
    return cache


# --------------------------------------------------------------------------- #
# Aggregation and paired comparison
# --------------------------------------------------------------------------- #

def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def summarize(rows: list[dict], metrics: list[str]) -> dict:
    by_type, by_set = {}, {}
    for r in rows:
        by_type.setdefault(r["question_type"], []).append(r)
        by_set.setdefault(r["set"], []).append(r)

    def block(rs):
        return {m: _mean([r.get(m) for r in rs]) for m in metrics} | {
            "n": len(rs)}

    types = {t: block(rs) for t, rs in sorted(by_type.items())}
    macro = {m: _mean([types[t][m] for t in types]) for m in metrics}
    return {"per_question_type": types,
            "per_set": {s: block(rs) for s, rs in sorted(by_set.items())},
            "total_micro": block(rows), "total_macro_over_types": macro}


def paired(a: list[dict], b: list[dict], metrics: list[str],
           n_boot: int = 10000, seed: int = 13) -> dict:
    """a − b per item: mean, 95 % bootstrap interval, sign-flip p-value."""
    rb = {r["id"]: r for r in b}
    rng = random.Random(seed)
    out = {}
    for m in metrics:
        d = [ra[m] - rb[ra["id"]][m] for ra in a if ra["id"] in rb
             and ra.get(m) is not None and rb[ra["id"]].get(m) is not None]
        if not d:
            continue
        n, obs = len(d), sum(d) / len(d)
        boots = sorted(sum(rng.choice(d) for _ in range(n)) / n
                       for _ in range(n_boot))
        flips = sum(abs(sum(x if rng.random() < .5 else -x for x in d) / n)
                    >= abs(obs) - 1e-12 for _ in range(n_boot))
        out[m] = {"n": n, "mean_diff": obs,
                  "ci95": [boots[int(.025 * n_boot)], boots[int(.975 * n_boot) - 1]],
                  "p_sign_flip": (flips + 1) / (n_boot + 1)}
    return out


# --------------------------------------------------------------------------- #

def score_capture(path: Path, gold_by_id: dict, onto, judge, workers: int,
                  limit: int | None, mode: str = "correctness"):
    caps = [c for c in _read_capture(path) if c["id"] in gold_by_id]
    caps = caps[: limit or len(caps)]
    graph = all(str(c.get("graph_lane", "True")).lower() == "true" for c in caps)
    rows = [score_item(c, gold_by_id[c["id"]], graph, *onto) for c in caps]
    from bench_metrics import dynamic_answer_cap

    answer_cap = dynamic_answer_cap([c["answer"] for c in caps
                                     if not c.get("error")])
    metrics = SHARED[:-1] + (GRAPH[:14] if graph else [])
    if judge is not None and mode == "coverage":
        cache = judge_answers(judge, [(c, gold_by_id[c["id"]]) for c in caps],
                              OUT_DIR / f"{path.stem}.judge.jsonl", workers,
                              mode, answer_cap)
        for r in rows:
            j = cache.get(r["id"]) or {}
            if r["answerable"]:
                for k in COVERAGE_ANSWER:
                    r[k] = 0.0 if r["error"] else j.get(k)
                if graph:
                    r.update(_joint_coverage(r))
        metrics += COVERAGE_ANSWER + (COVERAGE_JOINT if graph else [])
    elif judge is not None:
        cache = judge_answers(judge, [(c, gold_by_id[c["id"]]) for c in caps],
                              OUT_DIR / f"{path.stem}.judge.jsonl", workers,
                              answer_cap=answer_cap)
        for r in rows:
            j = cache.get(r["id"])
            if j and r["answerable"]:
                r["answer_correctness"] = j["answer_correctness"]
                r.update(_answer_side(j))
                if graph:
                    r.update(_joint(r))
            elif r["error"] and r["answerable"]:
                r.update(answer_correctness=0.0, answer_em=0.0,
                         answer_precision=0.0, answer_recall=0.0)
        metrics = SHARED + ANSWER_DETAIL[:5] + (GRAPH if graph else [])
    base = ["id", "set", "question_type", "difficulty", "answerable",
            "graph_lane", "error"]
    ev = ["evidence_n_walked", "evidence_n_gold"]
    if mode == "coverage":
        cols = (base + SHARED[:-1] + COVERAGE_ANSWER
                + (GRAPH[:14] + COVERAGE_JOINT + ev if graph else []))
    else:
        cols = (base + SHARED + ANSWER_DETAIL + (GRAPH + ev if graph else []))
    tag = f"{path.stem}.coverage" if mode == "coverage" else path.stem
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUT_DIR / f"{tag}.scores.csv").open("w", newline="",
                                              encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    summary = {"capture": str(path.relative_to(REPO_ROOT)), "graph_lane": graph,
               "answer_metric": mode,
               "judge": f"{JUDGE_MODEL}@{JUDGE_PROVIDER}" if judge else None,
               "judge_answer_cap_chars": answer_cap if judge else None,
               "n_items": len(rows),
               "n_no_gold_relations": sum(r.get("evidence_em") is None
                                          for r in rows) if graph else None,
               "no_gold_relations": [r["id"] for r in rows
                                     if graph and r.get("evidence_em") is None],
               **summarize(rows, metrics)}
    (OUT_DIR / f"{tag}.summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{path.stem}: {len(rows)} items, graph_lane={graph} -> "
          f"{OUT_DIR.relative_to(REPO_ROOT)}/{tag}.scores.csv", flush=True)
    return rows, graph


def main() -> None:
    global OUT_DIR
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("captures", nargs="+", type=Path)
    ap.add_argument("--no-judge", action="store_true",
                    help="skip answer correctness and Joint (no LLM calls)")
    ap.add_argument("--answer-metric", choices=("correctness", "coverage"),
                    default="correctness",
                    help="correctness (default metric) or coverage + "
                         "faithfulness (one-off test run; outputs *.coverage.*)")
    ap.add_argument("--dataset", type=Path, default=None,
                    help="gold file in the v6 schema (default: v6 main + "
                         "diagnostic)")
    ap.add_argument("--ontology", choices=("v3", "v4"), default="v3",
                    help="graph of the golds: v3 = v3.3 (v6), v4 = v4.3 (v7)")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help=f"output directory (default {OUT_DIR})")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    from v6_data import load_v6

    if args.out_dir:
        OUT_DIR = args.out_dir.resolve()
    gold_by_id = {r["id"]: r for r in load_v6("all", path=args.dataset)}
    onto = _load_onto(args.ontology)
    judge = None if args.no_judge else make_judge()
    mode = args.answer_metric
    scored = [(p, *score_capture(p.resolve(), gold_by_id, onto, judge,
                                 args.workers, args.limit, mode))
              for p in args.captures]
    if len(scored) == 2:
        (pa, ra, _), (pb, rb, _) = scored
        cand = SHARED[:-1] + COVERAGE_ANSWER if mode == "coverage" else SHARED
        shared = [m for m in cand if any(r.get(m) is not None for r in ra)]
        res = {"a": pa.stem, "b": pb.stem, "diff": "a - b",
               "answer_metric": mode, "metrics": paired(ra, rb, shared)}
        tag = "paired_coverage" if mode == "coverage" else "paired"
        out = OUT_DIR / f"{tag}_{pa.stem}__{pb.stem}.json"
        out.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"paired differences -> {out.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()

"""Answer/citation evaluation for the GraphRAG eval dataset (GraphRAG-Bench style).

Per question_type, mirroring GraphRAG-Bench's leaderboard dimensions, for
all six v6 types:
  Faktentreue / Komplexes Schließen -> ROUGE-L, citation hit-rate
  Boolesche Logik                   -> Boolean accuracy, ROUGE-L
  Kontextuelle Zusammenfassung      -> coverage (best ROUGE-L vs evidence), ROUGE-L
  Zeitlicher Vergleich              -> ROUGE-L, years cited, citation hit-rate
  Unbeantwortbar                    -> abstention (the answer declines)
  answerable types                  -> false abstention (reported, not averaged in)

Reads a results JSON ({id, answer, cited_files} per row, or run_eval's
results/v6/<model>.jsonl) and scores the answers against the v6 gold
(eval/test/v6_data.py). The LLM-judge metrics live in run_eval.py.

Usage:
    python eval/test/run_generation_eval.py --results eval/test/results/v6/gpt-oss-120b.jsonl \
        [--set all] [--out eval/test/results/v6/generation_results.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from metrics import (abstains, boolean_accuracy, citation_hit_rate, mean,
                     rouge_l, years_cited)

TYPE_DIMENSIONS = {
    "Faktentreue": ["rouge_l_answer", "citation_hit_rate"],
    "Boolesche Logik": ["boolean_accuracy", "rouge_l_answer"],
    "Komplexes Schließen": ["rouge_l_answer", "citation_hit_rate"],
    "Kontextuelle Zusammenfassung": ["coverage_evidence", "rouge_l_answer"],
    "Zeitlicher Vergleich": ["rouge_l_answer", "years_cited", "citation_hit_rate"],
    "Unbeantwortbar": ["abstention_accuracy"],
}


def load_dataset(which: str = "all", path: str | None = None) -> dict[str, dict]:
    from v6_data import load_v6

    return {r["id"]: {
        "question_type": r["question_type"], "answer": r["gold_answer"],
        "evidence": r["_evidence"], "gold_files": r["_gold_files"],
        "years": r["_context_years"], "answerable": r["answerable"],
    } for r in load_v6(which, path)}


def evaluate(results: list[dict], dataset: dict[str, dict]) -> dict:
    by_type: dict[str, dict[str, list[float]]] = {}
    rows = []
    for res in results:
        qid = res["id"]
        gold = dataset.get(qid)
        if not gold or "error" in res:
            continue
        pred_answer = res.get("answer", "")
        cited = res.get("cited_files") or res.get("retrieved_files") or []
        declined = abstains(pred_answer)

        scores = {
            "rouge_l_answer": rouge_l(pred_answer, [gold["answer"]]),
            "coverage_evidence": rouge_l(pred_answer, gold["evidence"]),
            "citation_hit_rate": citation_hit_rate(cited, gold["gold_files"]),
            "boolean_accuracy": boolean_accuracy(pred_answer, gold["answer"]),
            "years_cited": years_cited(pred_answer, gold["years"]) or 0.0,
            "abstention_accuracy": 1.0 if declined else 0.0,
        }
        t = gold["question_type"]
        bucket = by_type.setdefault(t, {})
        for m in TYPE_DIMENSIONS[t]:
            bucket.setdefault(m, []).append(scores[m])
        if gold["answerable"]:
            by_type.setdefault("_answerable", {}).setdefault(
                "false_abstention", []).append(1.0 if declined else 0.0)
        rows.append({"id": qid, "question_type": t,
                     **{k: round(v, 4) for k, v in scores.items()}})

    summary = {}
    for t, metrics in sorted(by_type.items()):
        summary[t] = {m: round(mean(v), 4) for m, v in metrics.items()}
    allm: dict[str, list[float]] = {}
    for metrics in by_type.values():
        for m, v in metrics.items():
            allm.setdefault(m, []).extend(v)
    summary["ALL"] = {m: round(mean(v), 4) for m, v in allm.items()}
    return {"summary_by_type": summary, "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True,
                    help="JSON list of {id, answer, cited_files} or a run_eval JSONL")
    ap.add_argument("--set", choices=["main", "diagnostic", "all"], default="all")
    ap.add_argument("--dataset", default=None, help="any file in the v6 schema")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "results"
                                         / "v6" / "generation_results.json"))
    args = ap.parse_args()

    rp = Path(args.results)
    if rp.suffix == ".jsonl":
        results = [json.loads(x) for x in rp.read_text(encoding="utf-8").splitlines()
                   if x.strip()]
    else:
        results = json.loads(rp.read_text(encoding="utf-8"))
    if isinstance(results, dict) and "results" in results:
        results = results["results"]
    dataset = load_dataset(args.set, args.dataset)
    report = evaluate(results, dataset)
    print(json.dumps(report["summary_by_type"], indent=2, ensure_ascii=False))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

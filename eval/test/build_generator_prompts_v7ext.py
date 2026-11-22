"""Render the Generator's prompts over a finished v7_ext run's final evidence,
for answering outside the pipeline (no LLM call).

The retrieval runs stop before the Generator (``stop_after="evidence"``), and
the session bridge takes no text calls, so the answers are written from files:

1. The evidence is rebuilt as ``gated_triage_replay.py`` built the run's CSV:
   the recorded ``todo_results`` (raw.jsonl, the capture the pre-gated CSV
   row came from), unjudged chunks marked, the gated triage, then the
   pipeline's own ``prepare_evidence`` with the run's recorded excerpt budget.
2. The prompt is the pipeline's own ``_generation_prompts`` with that
   reasoning context and an empty history (the runner calls ``run`` with
   ``history=[]``), plus ``run_v7.CONCISE_INSTRUCTION`` as in the v7 test runs
   and the v7_ext gold answers (``--no-concise`` leaves it out).
3. Validation first: the rebuilt evidence (chunks, order, excerpt sizes,
   graph anchors) must equal every row of the run's CSV; nothing is written
   otherwise.

Writes ``<run>.genprompts/<id>.request.json`` ({"id", "system", "user"}: what
the Generator sees, nothing else) and ``index.json`` (the [n] -> chunk map and
the shown excerpts, for scoring). An item without evidence gets the pipeline's
``NO_EVIDENCE_ANSWER`` as its response directly (the Generator makes no call).
Answers go to ``<id>.response.txt``; ``--collect`` gathers them into
``<run>.answers.jsonl``.

Usage: build_generator_prompts_v7ext.py --run gpt-6-1-sol [--no-concise] [--collect]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(HERE)]

import gated_triage_replay as gt  # noqa: E402  (constants and helpers only)


def rows_of(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return [r for r in csv.DictReader(f) if r["id"] not in gt.STAT_ROWS]


def view(chunks: list[dict]) -> list[tuple]:
    return [(gt.key(c), c.get("excerpt_chars"),
             json.dumps(c.get("graph_anchor"), sort_keys=True)) for c in chunks]


def collect(out: Path, base: Path) -> None:
    index = json.loads((out / "index.json").read_text())
    missing, lines = [], []
    for qid, meta in index["items"].items():
        resp = out / f"{qid}.response.txt"
        if not resp.exists() or not resp.read_text().strip():
            missing.append(qid)
            continue
        lines.append(json.dumps({"id": qid, "question_type": meta["question_type"],
                                 "answer": resp.read_text().strip(),
                                 "citations": meta["citations"],
                                 "contexts": meta["excerpts"]}, ensure_ascii=False))
    if missing:
        sys.exit(f"{len(missing)} answers missing: {', '.join(missing)}")
    target = base.with_suffix(".answers.jsonl")
    target.write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} answers -> {target}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, choices=gt.RUNS)
    ap.add_argument("--no-concise", action="store_true")
    ap.add_argument("--collect", action="store_true")
    args = ap.parse_args()
    base, extra, graph = gt.RUNS[args.run]
    out = base.with_suffix(".genprompts")
    if args.collect:
        return collect(out, base)
    if os.environ.get("ONTOLOGY_GRAPH") != graph:     # set before any import
        env = {**os.environ, "ONTOLOGY_GRAPH": graph}
        sys.exit(subprocess.call([sys.executable, __file__, *sys.argv[1:]], env=env))
    os.environ.setdefault("TIER2_TRIAGE", "gated")
    import run_v7_ext_retrieval as rx
    os.environ["ONTOLOGY_GRAPH"] = graph      # rx pins v4 on import
    import agents.graph_walk as gw
    from agents.graph_walk import GraphStore
    from agents.orchestrator import AgenticPipeline as AP
    from run_v7 import CONCISE_INSTRUCTION
    if gw.ONTOLOGY_GRAPH != graph:
        sys.exit(f"graph {gw.ONTOLOGY_GRAPH} loaded, the run used {graph}")

    dataset = {r["id"]: r for r in rows_of(rx.DATA)}
    current = rows_of(base.with_suffix(".csv"))
    before = {r["id"]: r for r in rows_of(gt.BACKUP / base.with_suffix(".csv").name)}
    sources = [base] + (extra if args.run not in ("flat_v2", "vector") else [])
    raws: dict[str, list[dict]] = {}
    for b in sources:
        for x in gt.jl(b.with_suffix(".raw.jsonl")):
            if not x.get("error") and x.get("result"):
                raws.setdefault(x["id"], []).append(x["result"])
    rec_files = [base] + (extra if args.run in ("gpt-6-1-sol",) else [])
    verdicts = gt.verdicted_blocks([base] + extra)
    budget = gt.excerpt_budget([r for b in rec_files
                                for r in gt.jl(b.with_suffix(".records.jsonl"))])
    if not budget:
        sys.exit("no excerpt budget found")

    pipe = AP.__new__(AP)
    pipe.l2_fair_select, pipe.l2_file_cap, pipe.graph_context = True, 2, True
    pipe.llm, pipe.store = None, GraphStore()
    pipe._excerpt_budget = lambda n: max(budget, n * AP.GENERATOR_CHUNK_CHARS)

    prompts, mism, plain = {}, [], []
    for r in current:
        sel = json.loads(before[r["id"]]["selected_chunks"])
        cand = [x for x in raws.get(r["id"], [])
                if [gt.key(c) for c in x["evidence_chunks"]] == sel]
        if not cand:
            sys.exit(f"{r['id']}: no raw capture matches the pre-gated row")
        res = cand[-1]
        trs = json.loads(json.dumps(res["todo_results"]))
        gt.mark_unscored(trs, r["id"], verdicts)
        for t in trs:
            t["chunks"], t["tier2"] = AP._triage_chunks(t.get("chunks") or [], {},
                                                        strict="gated")
        best, reasoning = pipe.prepare_evidence(res["query"], trs)
        if view(best) != view(json.loads(r["selected_chunk_texts"])):
            mism.append(r["id"])
            continue
        if best and reasoning is None:
            plain.append(r["id"])
        system = user = None
        shown = []
        if best:
            system, user = pipe._generation_prompts(res["query"], best, [], None,
                                                    reasoning)
            if not args.no_concise:
                system += CONCISE_INSTRUCTION
            shown = pipe._excerpts(best, res["query"])
        prompts[r["id"]] = {
            "system": system, "user": user,
            "question_type": dataset[r["id"]]["question_type"],
            "citations": [[n, gt.key(c)] for n, c in enumerate(best, 1)],
            "excerpts": shown}
    if mism:
        sys.exit(f"evidence differs from the CSV for {len(mism)} rows: {mism}; "
                 "nothing written")

    out.mkdir(exist_ok=True)
    for qid, p in prompts.items():
        if p["system"] is None:
            (out / f"{qid}.response.txt").write_text(AP.NO_EVIDENCE_ANSWER + "\n")
            continue
        (out / f"{qid}.request.json").write_text(json.dumps(
            {"id": qid, "system": p["system"], "user": p["user"]},
            ensure_ascii=False, indent=1))
    (out / "index.json").write_text(json.dumps({
        "run": args.run, "excerpt_budget": budget,
        "concise": not args.no_concise, "temperature": 0.2,
        "items": {q: {k: p[k] for k in ("question_type", "citations", "excerpts")}
                  for q, p in prompts.items()}}, ensure_ascii=False, indent=1))
    n_empty = sum(p["system"] is None for p in prompts.values())
    print(f"{len(prompts)} rows validated against the CSV; "
          f"{len(prompts) - n_empty} prompts, {n_empty} without evidence; "
          f"plain prompt (no reasoning context): {plain or 'none'} -> {out}")


if __name__ == "__main__":
    main()

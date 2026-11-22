"""Rewrite finished v7_ext results under the gated Tier-2 triage (no LLM call).

2026-11-11 (user directive): the five model runs and the Chapter 4 ablation
arms were recorded under the strict triage (``TIER2_TRIAGE=strict``: keep
every chunk graded >= 4, an unjudged chunk counted as 4). The gated triage
(``AgenticPipeline._triage_gated``, the default since that day) keeps the
5s, and a 4 or an unjudged chunk only when a Layer-2 lane ranks it within
``TIER2_GATE_RANK``. Triage is a deterministic step after grading, so it is
replayed on the recorded runs instead of re-running them:

1. Each sub-question's recorded triaged list (raw.jsonl ``todo_results``)
   holds every chunk the strict triage kept — all chunks graded >= 4, plus
   the score-3 floor — with its grade and lane ranks. That is every chunk
   the gated triage can keep, so the replay is exact.
2. A chunk counts as unjudged when no answered ChunkScores call of that
   question and sub-question carries a verdict for it (llm.jsonl).
3. The pipeline's own code does the rest: ``_triage_chunks(strict="gated")``
   then ``prepare_evidence`` (fair select, 2 chunks per document, top 20,
   reasoning-context display order and graph anchors, excerpt budgets), and
   the runner's own ``capture`` + ``score``.
4. Validation first: the same assembly on the recorded triaged lists must
   reproduce every recorded evidence set (chunks, order, excerpt sizes,
   graph anchors) of the run's current pipeline segment, and the recorded
   scores; ``--write`` refuses otherwise.

``--write`` backs the originals up to ``results/pre_gated_triage/`` (once),
rewrites the evidence fields and the files/chunks scores in the CSV (stats
rows re-appended), the records and the summary means, and writes
``<run>.triage_replay.json``. raw.jsonl, llm.jsonl and the manifest stay as
recorded (the replay's source). Seeds and sub-themes do not change.

Usage: gated_triage_replay.py --run <name> [--write]   (ONTOLOGY_GRAPH must
match the run: v2 for flat_v2; the script sets it)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import statistics as st
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "eval/test/results"
AB = RES / "ab_ontology_v7ext"
BACKUP = RES / "pre_gated_triage"
A_BASE = RES / "gpt-oss-120b-eval_v7_ext"

RUNS = {   # name -> base, extra raw/records/llm sources, ONTOLOGY_GRAPH
    "qwen3-8-27b": (RES / "qwen3-8-27b-eval_v7_ext", [], "v4"),
    "gpt-oss-120b": (A_BASE, [], "v4"),
    "gpt-6-1-sol": (RES / "gpt-6-1-sol-eval_v7_ext",
                    [RES / "gpt-6-1-sol-rerun-eval_v7_ext"], "v4"),
    "deepseek-v4-1-flash": (RES / "deepseek-v4-1-flash-eval_v7_ext",
                            [RES / "deepseek-v4-flash-0731-eval_v7_ext"], "v4"),
    "phi-4-mini-instruct": (RES / "phi-4-mini-instruct-eval_v7_ext", [], "v4"),
    # the ablation arms: their Tier-2 grades are A's recorded ones first
    "flat_v2": (AB / "flat_v2", [A_BASE], "v2"),
    "vector": (AB / "vector", [A_BASE], "v4"),
}
EVIDENCE_FIELDS = ("selected_files", "selected_chunks", "selected_chunk_texts")
SCORE_FIELDS = [f"{a}_{b}" for a in ("files", "chunks")
                for b in ("precision", "recall", "f1", "mrr", "hit_at_10")]
STAT_ROWS = ("AVERAGE", "MEDIAN")
BLOCK = re.compile(r"^\[(\d+)\]\n", re.M)
HEAD = "\n\nChunks (score each against the sub-question):\n\n"

csv.field_size_limit(sys.maxsize)


def norm(s: str | None) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


def pieces(t: str) -> list[str]:
    return [p[:300] for p in (norm(x) for x in t.split("[…]")) if len(p) >= 30]


def key(c: dict) -> str:
    return f"{c['id']}#{c['chunk_index']}"


def jl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] \
        if path.exists() else []


def verdicted_blocks(bases: list[Path]) -> dict[tuple[str, str], list[list[str]]]:
    """(question id, sub-question) -> the judged texts that got a verdict."""
    out: dict[tuple[str, str], list[list[str]]] = {}
    for b in bases:
        for x in jl(b.with_suffix(".llm.jsonl")):
            if x.get("schema_name") != "ChunkScores" or not x.get("response"):
                continue
            head, _, body = x["user"].partition(HEAD)
            todo = head.removeprefix("Sub-question: ")
            parts = BLOCK.split(body)
            nums = {v["chunk"] for v in x["response"].get("verdicts", [])}
            for i in range(1, len(parts) - 1, 2):
                if int(parts[i]) in nums:
                    out.setdefault((x["sample"], todo), []).append(
                        pieces(parts[i + 1]))
    return out


def mark_unscored(todo_results: list[dict], qid: str, verdicts) -> int:
    """quality None + unscored on every chunk without a verdict (it carried
    the old fallback 4)."""
    n = 0
    for t in todo_results:
        vs = verdicts.get((qid, t.get("todo")), [])
        for c in t.get("chunks") or []:
            full = norm(c.get("text_chunk"))
            if not any(ps and all(s in full for s in ps) for ps in vs):
                c.update(quality=None, unscored=True)
                c["pass"] = None
                n += 1
    return n


def excerpt_budget(records: list[dict]) -> int | None:
    """The run's Generator chunk budget, from its recorded excerpt sizes:
    the total of every evidence set whose texts exceed it."""
    totals = []
    for r in records:
        cs = r.get("selected_chunk_texts") or []
        b = sum(c.get("excerpt_chars") or 0 for c in cs)
        if cs and sum(len(c.get("text_chunk") or "") for c in cs) > b:
            totals.append(b)
    return max(set(totals), key=totals.count) if totals else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, choices=RUNS)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    base, extra, graph = RUNS[args.run]
    if os.environ.get("ONTOLOGY_GRAPH") != graph:     # set before any import
        env = {**os.environ, "ONTOLOGY_GRAPH": graph}
        sys.exit(subprocess.call([sys.executable, __file__, *sys.argv[1:]],
                                 env=env))
    sys.path[:0] = [str(ROOT), str(ROOT / "eval/test")]
    os.environ.setdefault("TIER2_TRIAGE", "gated")
    import run_v7_ext_retrieval as rx
    os.environ["ONTOLOGY_GRAPH"] = graph      # rx pins v4 on import
    import agents.graph_walk as gw
    from agents.graph_walk import GraphStore
    from agents.orchestrator import AgenticPipeline as AP
    if gw.ONTOLOGY_GRAPH != graph:
        sys.exit(f"graph {gw.ONTOLOGY_GRAPH} loaded, the run used {graph}")

    rows = {r["id"]: r for r in rx.load_v6(path=rx.DATA)}
    # recorded results: the CSV's rows, the records and raw captures behind them
    with open(base.with_suffix(".csv"), newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        csv_rows = [r for r in reader if r["id"] not in STAT_ROWS]
    raws: dict[str, list[dict]] = {}
    for b in [base] + (extra if args.run not in ("flat_v2", "vector") else []):
        for x in jl(b.with_suffix(".raw.jsonl")):
            if not x.get("error") and x.get("result"):
                raws.setdefault(x["id"], []).append({**x["result"], "_src": b})
    rec_files = [base] + (extra if args.run in ("gpt-6-1-sol",) else [])
    verdicts = verdicted_blocks([base] + extra)
    budget = excerpt_budget([r for b in rec_files
                             for r in jl(b.with_suffix(".records.jsonl"))])
    if not budget:
        sys.exit("no excerpt budget found")

    pipe = AP.__new__(AP)
    pipe.l2_fair_select, pipe.l2_file_cap, pipe.graph_context = True, 2, True
    pipe.llm, pipe.store = None, GraphStore()
    snap = pipe.store.snapshot()
    if (len(snap.parents), len(snap.children) > 0) != (66, graph != "v2"):
        sys.exit(f"unexpected {graph} graph: {len(snap.parents)}/{len(snap.children)}")
    pipe._excerpt_budget = lambda n: max(budget, n * AP.GENERATOR_CHUNK_CHARS)

    def evidence(res: dict, todo_results: list[dict]) -> dict:
        trs = json.loads(json.dumps(todo_results))      # fresh dicts
        best, _ = pipe.prepare_evidence(res["query"], trs)
        return rx.capture({**res, "todo_results": trs, "evidence_chunks": best})

    def comparable(cap: dict) -> dict:
        return {"selected_chunks": cap["selected_chunks"],
                "texts": [(key(c), c.get("excerpt_chars"),
                           json.dumps(c.get("graph_anchor"), sort_keys=True))
                          for c in cap["selected_chunk_texts"]]}

    def recorded_view(r: dict) -> dict:
        return {"selected_chunks": json.loads(r["selected_chunks"]),
                "texts": [(key(c), c.get("excerpt_chars"),
                           json.dumps(c.get("graph_anchor"), sort_keys=True))
                          for c in json.loads(r["selected_chunk_texts"])]}

    def source_of(r: dict) -> dict:
        sel = json.loads(r["selected_chunks"])
        cand = [x for x in raws.get(r["id"], [])
                if [key(c) for c in x["evidence_chunks"]] == sel]
        if not cand:
            raise SystemExit(f"{args.run} {r['id']}: no raw capture matches")
        return cand[-1]

    # ---- the current pipeline segment's rows (older segments ran older code)
    man = json.loads(base.with_suffix(".manifest.json").read_text())
    segs = man.get("segments") or [man]
    old_ids = {i for s in segs[:-1] for i in s.get("ids", [])}

    report = {"run": args.run, "rule": "gated", "gate_rank": AP.TIER2_GATE_RANK,
              "excerpt_budget": budget, "items": {}}
    new_rows, mism, n_unscored = {}, [], 0
    for r in csv_rows:
        res = source_of(r)
        older = r["id"] in old_ids and res["_src"] == base
        trs = res["todo_results"]
        # validation: strict on the recorded lists reproduces the record
        strict = [{**t, "chunks": AP._triage_chunks(t.get("chunks") or [], {},
                                                    strict=True)[0]}
                  for t in json.loads(json.dumps(trs))]
        old_cap = evidence(res, strict)
        same = comparable(old_cap) == recorded_view(r)
        sc_old = rx.score(old_cap, rows[r["id"]])
        same_sc = all(abs((sc_old[k] or 0) - float(r[k] or 0)) < 1e-9
                      for k in SCORE_FIELDS)
        if not older and not (same and same_sc):
            mism.append(r["id"])
        # the gated triage
        g_trs = json.loads(json.dumps(trs))
        n_un = mark_unscored(g_trs, r["id"], verdicts)
        n_unscored += n_un
        tri = []
        for t in g_trs:
            kept, info = AP._triage_chunks(t.get("chunks") or [], {},
                                           strict="gated")
            t["chunks"], t["tier2"] = kept, info
            tri.append(info)
        cap = evidence(res, g_trs)
        sc = rx.score(cap, rows[r["id"]])
        new_rows[r["id"]] = (cap, sc)
        report["items"][r["id"]] = {
            "segment": "older" if older else "current",
            "strict_reproduced": same and same_sc, "unscored": n_un,
            "chunks_before": len(json.loads(r["selected_chunks"])),
            "chunks_after": len(cap["selected_chunks"]),
            "gated_out": sum(i["n_gated_out"] for i in tri),
            "unscored_kept": sum(i["n_unscored_kept"] for i in tri)}

    def mean(k, src):
        v = [float(x[k]) for x in src if x.get(k) not in (None, "")]
        return sum(v) / len(v)

    before = {k: mean(k, csv_rows) for k in SCORE_FIELDS}
    after = {k: mean(k, [s for _, s in new_rows.values()]) for k in SCORE_FIELDS}
    n_older = sum(1 for v in report["items"].values() if v["segment"] == "older")
    report.update(validation={
        "current_segment_rows": len(csv_rows) - n_older,
        "older_segment_rows": n_older,
        "mismatches": mism}, unscored_chunks=n_unscored,
        means_before={k: round(v, 4) for k, v in before.items()},
        means_after={k: round(v, 4) for k, v in after.items()})
    print(f"{args.run}: {len(new_rows)} rows, strict replay reproduces "
          f"{report['validation']['current_segment_rows'] - len(mism)}/"
          f"{report['validation']['current_segment_rows']} current-segment rows"
          f" (+{report['validation']['older_segment_rows']} older-segment rows, "
          f"{sum(1 for v in report['items'].values() if v['segment'] == 'older' and v['strict_reproduced'])} of them reproduced too);"
          f" unscored chunks {n_unscored}; excerpt budget {budget}")
    for k in SCORE_FIELDS:
        print(f"  {k:20} {before[k]:.3f} -> {after[k]:.3f}")
    if mism:
        print("  MISMATCH:", mism[:10])
    if not args.write:
        return
    if mism:
        sys.exit("refusing to write: the strict replay does not reproduce "
                 "the recorded evidence")

    # ---- write: backups first (never overwritten), then the new values
    BACKUP.mkdir(exist_ok=True)
    tag = base.name if base.parent == RES else f"ab_ontology_v7ext__{base.name}"
    for b in rec_files + [base]:
        for suf in (".csv", ".records.jsonl", ".summary.json"):
            src = b.with_suffix(suf)
            name = (b.name if b.parent == RES else f"ab_ontology_v7ext__{b.name}") + suf
            dst = BACKUP / name
            if src.exists() and not dst.exists():
                shutil.copy2(src, dst)

    def put(rec: dict, cap: dict, sc: dict, as_csv: bool) -> dict:
        for f in EVIDENCE_FIELDS:
            rec[f] = json.dumps(cap[f], ensure_ascii=False, default=str) \
                if as_csv else cap[f]
        for k in SCORE_FIELDS:
            rec[k] = sc.get(k)
        return rec

    # CSV: the same rows and columns, evidence + files/chunks scores replaced
    out_rows = [put(dict(r), *new_rows[r["id"]], True) for r in csv_rows]
    tmp = base.with_suffix(".csv.tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, quoting=csv.QUOTE_ALL)
        w.writeheader()
        w.writerows(out_rows)
    tmp.replace(base.with_suffix(".csv"))
    subprocess.check_call([sys.executable, str(ROOT / "eval/test/append_csv_stats.py"),
                           str(base.with_suffix(".csv"))])

    # records: every successful record the replay can rebuild
    for b in rec_files:
        recs = jl(b.with_suffix(".records.jsonl"))
        for rec in recs:
            if rec.get("error") or rec["id"] not in raws:
                continue
            sel = rec.get("selected_chunks")
            if rec["id"] in new_rows and sel == json.loads(
                    next(r for r in csv_rows if r["id"] == rec["id"])["selected_chunks"]):
                put(rec, *new_rows[rec["id"]], False)
                continue
            cand = [x for x in raws[rec["id"]]
                    if [key(c) for c in x["evidence_chunks"]] == sel]
            if not cand:
                continue           # superseded attempt without its capture
            g = json.loads(json.dumps(cand[-1]["todo_results"]))
            mark_unscored(g, rec["id"], verdicts)
            for t in g:
                t["chunks"] = AP._triage_chunks(t.get("chunks") or [], {},
                                                strict="gated")[0]
            cap = evidence(cand[-1], g)
            put(rec, cap, rx.score(cap, rows[rec["id"]]), False)
        tmp = b.with_suffix(".records.jsonl.tmp")
        tmp.write_text("".join(json.dumps(x, ensure_ascii=False, default=str)
                               + "\n" for x in recs))
        tmp.replace(b.with_suffix(".records.jsonl"))
        # summary means, the runner's own grouping, over the record set
        sp = b.with_suffix(".summary.json")
        if sp.exists():
            summ = json.loads(sp.read_text())
            by_id = {}
            for x in recs:
                by_id[x["id"]] = x
            ordered = [by_id[i] for i in rows if i in by_id]
            groups = {}
            for x in ordered:
                for g_ in ["ALL", "question_type:" + x["question_type"],
                           "difficulty:" + x["difficulty"],
                           "path:" + x["ontology_path_kind"]]:
                    groups.setdefault(g_, []).append(x)
            keys = [a + "_" + m for a in ["seeds", "children", "files", "chunks"]
                    for m in ["precision", "recall", "f1", "hit_at_10", "mrr"]]
            summ["means"] = {g_: {k: sum(x[k] for x in xs if x.get(k) is not None)
                                  / sum(x.get(k) is not None for x in xs)
                                  for k in keys if any(x.get(k) is not None for x in xs)}
                             for g_, xs in groups.items()}
            summ["triage_replay"] = (
                "2026-11-11: files/chunks fields and means replayed under the "
                f"gated Tier-2 triage (TIER2_GATE_RANK={AP.TIER2_GATE_RANK}) "
                "from the recorded grades; see " + base.name + ".triage_replay.json")
            sp.write_text(json.dumps(summ, ensure_ascii=False, default=str))
    report["written"] = True
    base.with_name(base.name + ".triage_replay.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1))
    print(f"  written; originals in {BACKUP.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

"""Live run of the v7 graph-traversal set (eval/eval_v7.jsonl, 24 items)
through the pipeline as the Chat UI backend runs it, scored against the
v7 gold on ontology v4.3.

Pipeline: ``capture_v6`` (one ``AgenticPipeline()`` with its default
flags, ``use_llm_orchestration=True``, a fresh session per question, every
LLM role on the selected model). Models and lanes:

    gpt-oss-120b   FAU gateway only (``LLM_PROVIDERS=fau``), the pipeline's
                   default call timeouts — as the v6 captures
    qwen3.8-27b    Groq keys (least usage → least busy), AcademicCloud
                   qwen3.8-27b once every key is spent for the day or the
                   request is too large for Groq (``lanes_v7``)
    glm-5.3-flash  AcademicCloud only (``lanes_v7``)

The lane models get longer call budgets (``LANE_TIMEOUTS``): their queues
(Groq per-minute windows, AcademicCloud 10 RPM) would otherwise turn
waiting into the agents' deterministic fallbacks.

Scores (``run_eval.score_sample``, Evaluation.md §V6.10) need no judge:
seeds / children / relations (v4.3 graph, RELATES_TO links included),
files and chunks of the generator's final selection, hop support, Boolean
polarity (explicit Ja / Nein only), years cited, S0 / S0b (the author gate
replayed on v4.3). The answer grades (``answer_correctness``, ``coverage``,
``faithfulness``) are Claude's (user decision 2026-10-19); they are merged
from a JSON file with ``--merge-grades``.

``--concise`` (test runs from 2026-10-20, user): a temporary instruction
appended to the Generator's system prompt asks for a precise, to-the-point
answer in 4–8 sentences covering every facet instead of long paragraphs
(``CONCISE_INSTRUCTION``; the pipeline code is unchanged).

Outputs: ``eval/test/results/<model>_v7.csv`` (one row per item: gold
columns, the run's output, scores) and ``<model>_v7.raw.jsonl`` (capture +
full ``pipeline.run`` result). Resumable: ids with a non-error row are
skipped. A run on another graph than the default v4.3 writes its own files:
``ONTOLOGY_GRAPH=v2`` (the flat ablation arm) → ``<model>_v7_ontology_v2.*``.

Usage:
    .venv/bin/python eval/test/run_v7.py --model gpt-oss-120b
    .venv/bin/python eval/test/run_v7.py --model qwen3.8-27b [--ids ...]
    .venv/bin/python eval/test/run_v7.py --model glm-5.3-flash [--concise]
    .venv/bin/python eval/test/run_v7.py --model gpt-oss-120b --concise --dataset v7_ext
    .venv/bin/python eval/test/run_v7.py --model qwen3.8-27b --rescore
    .venv/bin/python eval/test/run_v7.py --model glm-5.3-flash \\
        --merge-grades eval/test/results/v7_grades.json
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "eval"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

csv.field_size_limit(sys.maxsize)

# --dataset (2026-11-07): v7 = eval/eval_v7.jsonl (24 items); v7_ext = the
# extension eval/eval_v7_ext.jsonl (generate_dataset_v7_ext.py), whose
# results go to <model>_v7_ext.*
DATASETS = {"v7": REPO_ROOT / "eval" / "eval_v7.jsonl",
            "v7_ext": REPO_ROOT / "eval" / "eval_v7_ext.jsonl"}
DATASET_TAG = "v7"
DATASET = DATASETS[DATASET_TAG]
RESULTS = REPO_ROOT / "eval" / "test" / "results"
MODELS = {                      # model -> provider
    "gpt-oss-120b": "fau",
    "qwen3.8-27b": "lanes",
    "glm-5.3-flash": "lanes",
}
LANE_TIMEOUTS = (300.0, 1200.0)  # (per-call timeout, wall budget) s
# the graph the pipeline reads (agents/graph_walk.ONTOLOGY_GRAPH); a run on
# another graph than v4 must not overwrite the v4.3 captures
ONTOLOGY_GRAPH = os.getenv("ONTOLOGY_GRAPH", "v4").lower()


def results_csv(model: str) -> Path:
    """``<model>_v7.csv`` (``_v7_ext`` for the extension set);
    ``<model>_v7_ontology_<graph>.csv`` off v4."""
    tag = "" if ONTOLOGY_GRAPH == "v4" else f"_ontology_{ONTOLOGY_GRAPH}"
    return RESULTS / f"{model}_{DATASET_TAG}{tag}.csv"
K = 10
MAX_ATTEMPTS = 3

GOLD_COLS = ["id", "question_type", "difficulty", "reasoning_type", "hops",
             "ontology_path_kind", "question", "gold_answer",
             "gold_seed_concepts", "gold_child_concepts",
             "gold_evidence_relations", "gold_files", "gold_chunk_ids",
             "decade_filter_expected", "person_names"]
RUN_COLS = ["model", "provider", "lane_calls", "llm_calls", "attempts",
            "degraded", "error", "elapsed_s", "answer", "n_todos", "todos",
            "retrieved_seeds", "retrieved_children",
            "retrieved_evidence_relations", "decade_filter",
            "live_person_names", "selected_files", "selected_chunks",
            "l1_fused_files", "citations", "selected_chunk_texts"]
SCORE_COLS = [
    "seeds_precision", "seeds_recall", "seeds_f1",
    "children_precision", "children_recall", "children_f1",
    "relations_recall", "relations_precision", "relations_f1",
    "relations_er_single", "relations_dc", "relations_chain_complete",
    "files_precision", "files_recall", "files_f1", "files_hit_at_10",
    "files_mrr", "chunks_precision", "chunks_recall", "chunks_f1",
    "chunks_precision_graded", "chunks_hit_at_10", "chunks_mrr",
    "chunks_ndcg_at_10", "hop_recall_chunk", "hop_recall_file",
    "chain_complete_chunk", "chain_complete_file", "bridge_hop_chunk",
    "boolean_accuracy", "boolean_scoring", "false_abstention",
    "years_cited", "s0_exact", "s0_gold_kept", "s0_spurious",
    "s0b_names_f1", "s0b_gold_kept", "matched_files", "matched_chunks",
    "supported_steps", "covered_relations",
]
GRADE_COLS = ["answer_correctness", "coverage", "faithfulness",
              "grade_verdict", "grade_notes"]
COLUMNS = GOLD_COLS + RUN_COLS + SCORE_COLS + GRADE_COLS


def _j(x) -> str:
    return json.dumps(x, ensure_ascii=False, default=str)


def _cell(v):
    if v is None:
        return ""
    return v if isinstance(v, (str, int, float)) else _j(v)


def load_rows() -> list[dict]:
    from v6_data import load_v6

    return load_v6(path=DATASET)


# --------------------------------------------------------------------------- #
# Scoring context: the v4.3 graph (parent_of, causal + RELATES_TO links) and
# the v4.3 gate view for the S0b replay
# --------------------------------------------------------------------------- #
class Scorer:
    def __init__(self) -> None:
        from agents.graph_walk import GraphStore
        import generate_dataset_v7 as g7

        self.snap = GraphStore().snapshot()
        self.dag = {(s, rel, t) for s, outs in self.snap.causal_out.items()
                    for (t, rel, _w, _e) in outs}
        self.dag |= {(s, "RELATES_TO", t)
                     for s, outs in self.snap.related.items()
                     for (t, _a, _e) in outs}
        self.nodes_snap = g7.Onto4().snap()

    def score(self, cap: dict, row: dict) -> dict:
        from matching import reconstruct_traversed
        from run_eval import score_sample

        c = {"todos": cap["todos"], "answer": cap["answer"],
             "retrieved_seeds": cap["retrieved_seeds"],
             "retrieved_children": cap["retrieved_children"],
             "selected_files": cap["selected_files"],
             "selected_chunks": cap["selected_chunks"],
             "decade_filter": cap["decade_filter"],
             "person_names": cap["person_names"]}
        s = score_sample(c, row, self.snap, self.dag, K, judge=None,
                         nodes_snap=self.nodes_snap)
        trav = reconstruct_traversed(cap["todos"], self.snap.parent_of,
                                     self.dag, easy_mode=not row["_children"])
        sd, ch, rl, fl, ck, hp = (s["seeds"], s["children"], s["relations"],
                                  s["files"], s["chunks"], s["hops"])
        return {
            "retrieved_evidence_relations":
                "|".join(f"{u}-{r}->{v}" for u, r, v in trav),
            "seeds_precision": sd["precision"], "seeds_recall": sd["recall"],
            "seeds_f1": sd["f1"],
            "children_precision": ch["precision"],
            "children_recall": ch["recall"], "children_f1": ch["f1"],
            "relations_recall": rl.get("edge_recall"),
            "relations_precision": rl.get("edge_precision"),
            "relations_f1": rl.get("f1"),
            "relations_er_single": rl.get("er_single"),
            "relations_dc": rl.get("dc"),
            "relations_chain_complete": rl.get("chain_complete"),
            "files_precision": fl.get("precision"),
            "files_recall": fl.get("recall"), "files_f1": fl.get("f1"),
            "files_hit_at_10": fl.get("hit_rate_at_k"),
            "files_mrr": fl.get("mrr"),
            "chunks_precision": ck.get("precision"),
            "chunks_recall": ck.get("recall"), "chunks_f1": ck.get("f1"),
            "chunks_precision_graded": ck.get("precision_graded"),
            "chunks_hit_at_10": ck.get("hit_rate_at_k"),
            "chunks_mrr": ck.get("mrr"),
            "chunks_ndcg_at_10": ck.get("ndcg_at_k"),
            "hop_recall_chunk": hp.get("hop_recall_chunk"),
            "hop_recall_file": hp.get("hop_recall_file"),
            "chain_complete_chunk": hp.get("chain_complete_chunk"),
            "chain_complete_file": hp.get("chain_complete_file"),
            "bridge_hop_chunk": hp.get("bridge_hop_chunk"),
            "boolean_accuracy": s["boolean_accuracy"],
            "boolean_scoring": s["boolean_scoring"],
            "false_abstention": s["false_abstention"],
            "years_cited": s["years_cited"],
            "s0_exact": s["s0_exact"], "s0_gold_kept": s["s0_gold_kept"],
            "s0_spurious": s["s0_spurious"],
            "s0b_names_f1": s["s0b_names_f1"],
            "s0b_gold_kept": s["s0b_gold_kept"],
            "matched_files": fl.get("matched_gold"),
            "matched_chunks": ck.get("matched"),
            "supported_steps": hp.get("supported_steps"),
            "covered_relations": rl.get("covered"),
        }


def gold_part(row: dict) -> dict:
    return {c: row.get(c, "") for c in GOLD_COLS}


def record(row: dict, model: str, provider: str, cap: dict | None,
           scores: dict | None, meta: dict) -> dict:
    rec = {**gold_part(row), "model": model, "provider": provider, **meta}
    if cap:
        rec.update({
            "answer": cap["answer"], "n_todos": cap["n_todos"],
            "todos": cap["todos"], "retrieved_seeds": cap["retrieved_seeds"],
            "retrieved_children": cap["retrieved_children"],
            "decade_filter": cap["decade_filter"],
            "live_person_names": cap["person_names"],
            "selected_files": cap["selected_files"],
            "selected_chunks": cap["selected_chunks"],
            "l1_fused_files": cap["l1_fused_files"],
            "citations": cap["citations"],
            "selected_chunk_texts": cap["selected_chunk_texts"],
        })
    rec.update(scores or {})
    return {k: _cell(rec.get(k)) for k in COLUMNS}


def write_csv(path: Path, recs: list[dict]) -> None:
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, quoting=csv.QUOTE_ALL)
        w.writeheader()
        w.writerows(recs)
    tmp.replace(path)


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def in_dataset_order(rows: list[dict], recs: dict[str, dict]) -> list[dict]:
    return [recs[r["id"]] for r in rows if r["id"] in recs]


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
def _apply_lane_timeouts() -> None:
    import agents.llm as llm_mod

    t, wall = LANE_TIMEOUTS
    orig_s, orig_t = llm_mod.LlmClient.structured, llm_mod.LlmClient.text

    def structured(self, model, *a, timeout=None, wall_budget=None, **kw):
        return orig_s(self, model, *a, timeout=t, wall_budget=wall, **kw)

    def text(self, model, *a, timeout=None, wall_budget=None, **kw):
        return orig_t(self, model, *a, timeout=t, wall_budget=wall, **kw)

    llm_mod.LlmClient.structured = structured
    llm_mod.LlmClient.text = text


CONCISE_INSTRUCTION = (
    "\n\nLängenvorgabe für diese Antwort (hat Vorrang vor allen Hinweisen "
    "zu Aufbau und Gliederung): Antworte präzise und auf den Punkt in 4 bis "
    "8 Sätzen, die zusammen alle Facetten der Frage abdecken — keine langen "
    "Absätze, keine Überschriften, keine Gliederung je Teilfrage. Die "
    "Belegpflicht mit [n] gilt unverändert."
)


def _inject_concise() -> None:
    """Test-run only: append ``CONCISE_INSTRUCTION`` to the Generator's
    system prompt (every generation path builds it in ``_generation_prompts``)."""
    from agents.orchestrator import AgenticPipeline

    orig = AgenticPipeline._generation_prompts

    def generation_prompts(self, *a, **kw):
        system, user = orig(self, *a, **kw)
        return system + CONCISE_INSTRUCTION, user

    AgenticPipeline._generation_prompts = generation_prompts


def build_pipeline(model: str, provider: str, concise: bool = False):
    # pin the providers before the LLM client singleton is built; the lane
    # models are served by the lanes provider alone (FAU stays listed for
    # nothing but its own ids, none of which these models are)
    os.environ["LLM_PROVIDERS"] = "fau"
    if provider == "lanes":
        _apply_lane_timeouts()
    if concise:
        _inject_concise()
    from agents.orchestrator import AgenticPipeline

    pipe = AgenticPipeline(progress_callback=None)
    llm = pipe.llm
    lane_p = None
    if provider == "lanes":
        import lanes_v7

        lane_p = lanes_v7.make_provider(llm._mod, model)
        llm._api.providers.append(lane_p)
        ok = llm.apply_model(model, persist=False)
    else:
        ok = (llm.register_user_model(model, provider)
              and llm.apply_model(model, provider=provider, persist=False))
    if not ok:
        sys.exit(f"{model!r} not usable on {provider!r}")
    servers = [p.name for p in llm._api.providers if p.serves(model)]
    if servers != [lane_p.name if lane_p else provider]:
        sys.exit(f"{model!r} served by {servers}, expected one provider")
    pipe.reflector._model_override = None
    pipe.reflector.model = model
    pipe.use_llm_orchestration = True
    print(f"providers: {[p.name for p in llm._api.providers]} | serving "
          f"{model}: {servers} | roles fast={llm.fast} strong={llm.strong} "
          f"reasoning={llm.reasoning} | concise={concise}", flush=True)
    return pipe, lane_p


AC_DAY_RESERVE = 45   # AcademicCloud requests one question may need (GLM)


def _wait_ac_day(lane_p) -> None:
    """Start no question that AcademicCloud's 400 requests/day could cut
    short: below the reserve, sleep to the UTC day change (the router's
    per-date ledger resets there)."""
    import datetime as dt
    import llm_lanes_v6 as L

    r = lane_p.router
    with r._cv:
        used = sum(r._day(l)["requests"] for l in r.lanes
                   if l.provider == "academiccloud")
    if L.ACADEMIC_RPD - used >= AC_DAY_RESERVE:
        return
    now = dt.datetime.now(dt.timezone.utc)
    nxt = (now + dt.timedelta(days=1)).replace(hour=0, minute=2, second=0,
                                                microsecond=0)
    print(f"AcademicCloud {used}/{L.ACADEMIC_RPD} today — sleeping to "
          f"{nxt:%Y-%m-%d %H:%M} UTC", flush=True)
    time.sleep((nxt - now).total_seconds())


def _calls(pipe, lane_p) -> tuple[int, dict]:
    n = sum(p.stats.get("calls", 0) for p in pipe.llm._api.providers)
    return n, dict(lane_p.lane_calls) if lane_p else {}


def run(model: str, ids: list[str] | None, limit: int | None,
        concise: bool = False) -> None:
    from capture_v6 import capture, cooldown, is_degraded

    provider = MODELS[model]
    rows = load_rows()
    if ids:
        rows = [r for r in rows if r["id"] in set(ids)]
    rows = rows[: limit or len(rows)]
    out = results_csv(model)
    raw = out.with_suffix(".raw.jsonl")
    RESULTS.mkdir(parents=True, exist_ok=True)
    kept = {r["id"]: r for r in read_csv(out) if not r.get("error")}
    todo = [r for r in rows if r["id"] not in kept]
    print(f"{model}: {len(rows)} items, {len(rows) - len(todo)} done",
          flush=True)
    if not todo:
        return
    pipe, lane_p = build_pipeline(model, provider, concise)
    scorer = Scorer()
    all_rows = load_rows()
    recs = dict(kept)
    for i, row in enumerate(todo, 1):
        if lane_p and not any(l.provider == "academiccloud" for l in lane_p.router.lanes):
            pass                                     # --groq-only: no AC day budget
        elif lane_p:
            _wait_ac_day(lane_p)
        t0, (n0, l0) = time.time(), _calls(pipe, lane_p)
        cap, res, err = None, None, ""
        for attempt in range(1, MAX_ATTEMPTS + 1):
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
                wait = cooldown(pipe, model) + 10.0
                print(f"  [{i}] {row['id']} degraded/failed (attempt "
                      f"{attempt}) — retry in {wait:.0f}s", flush=True)
                time.sleep(wait)
        degraded = cap is None or is_degraded(cap)
        if degraded and not err:
            err = "degraded: empty answer / failed generation / no chunks"
        n1, l1 = _calls(pipe, lane_p)
        meta = {"attempts": attempt, "degraded": degraded, "error": err,
                "elapsed_s": round(time.time() - t0, 1),
                "llm_calls": n1 - n0,
                "lane_calls": {k: v - l0.get(k, 0) for k, v in l1.items()
                               if v - l0.get(k, 0)}}
        scores = None
        if cap is not None:
            try:
                scores = scorer.score(cap, row)
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                meta["error"] = err or f"scoring: {exc}"
        recs[row["id"]] = record(row, model, provider, cap, scores, meta)
        write_csv(out, in_dataset_order(all_rows, recs))
        with raw.open("a", encoding="utf-8") as fh:
            fh.write(_j({"id": row["id"], "model": model, "error": err,
                         "meta": meta, "capture": cap, "result": res}) + "\n")
        sc = scores or {}
        print(f"[{i}/{len(todo)}] {row['id']} {row['question_type']} "
              f"{meta['elapsed_s']}s calls={meta['llm_calls']} "
              f"{meta['lane_calls'] or ''} seedF1={sc.get('seeds_f1')} "
              f"childF1={sc.get('children_f1')} fileR={sc.get('files_recall')} "
              f"chunkR={sc.get('chunks_recall')} "
              f"hops={sc.get('hop_recall_chunk')} "
              f"{'ERROR ' + meta['error'][:80] if meta['error'] else 'ok'}",
              flush=True)
    if lane_p:
        print("lane usage:", _j(lane_p.router.usage_summary()), flush=True)


def rescore(model: str) -> None:
    """Recompute the scores from the raw captures (no pipeline calls);
    grades already merged are kept."""
    out = results_csv(model)
    raw = out.with_suffix(".raw.jsonl")
    rows = {r["id"]: r for r in load_rows()}
    old = {r["id"]: r for r in read_csv(out)}
    caps = {}
    with raw.open(encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            if d.get("capture") and not d.get("error"):
                caps[d["id"]] = d
    scorer = Scorer()
    recs = {}
    for rid, d in caps.items():
        prev = old.get(rid, {})
        meta = {k: d["meta"].get(k) for k in ("attempts", "degraded", "error",
                                               "elapsed_s", "llm_calls",
                                               "lane_calls")}
        rec = record(rows[rid], model, MODELS[model], d["capture"],
                     scorer.score(d["capture"], rows[rid]), meta)
        for g in GRADE_COLS:
            rec[g] = prev.get(g, "")
        recs[rid] = rec
    for rid, r in old.items():
        recs.setdefault(rid, r)
    write_csv(out, in_dataset_order(list(rows.values()), recs))
    print(f"rescored {len(caps)} rows -> {out}", flush=True)


def merge_grades(model: str, path: Path) -> None:
    """``path``: {"<model>": {"<id>": {"answer_correctness": .., ...}}}."""
    grades = json.loads(path.read_text(encoding="utf-8")).get(model, {})
    out = results_csv(model)
    recs = read_csv(out)
    n = 0
    for r in recs:
        g = grades.get(r["id"])
        if g:
            for c in GRADE_COLS:
                if c in g:
                    r[c] = _cell(g[c])
            # Boolean rows whose answer carries no explicit Ja / Nein: the
            # grader's polarity verdict fills the score
            if g.get("boolean_accuracy") is not None \
                    and r["question_type"] == "Boolesche Logik" \
                    and r["boolean_accuracy"] in ("", "judge_unklar"):
                r["boolean_accuracy"] = _cell(g["boolean_accuracy"])
                r["boolean_scoring"] = "grader"
            n += 1
    write_csv(out, recs)
    print(f"merged {n} grades into {out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--rescore", action="store_true")
    ap.add_argument("--merge-grades", type=Path)
    ap.add_argument("--concise", action="store_true",
                    help="test run: Generator answers in 4-8 sentences")
    ap.add_argument("--groq-only", action="store_true",
                    help="qwen3.8-27b on the Groq keys alone (no AcademicCloud lane)")
    ap.add_argument("--dataset", choices=list(DATASETS), default="v7",
                    help="v7 (default) or the extension set v7_ext")
    a = ap.parse_args()
    global DATASET, DATASET_TAG
    DATASET_TAG, DATASET = a.dataset, DATASETS[a.dataset]
    if a.groq_only:
        if a.model != "qwen3.8-27b":
            sys.exit("--groq-only applies to qwen3.8-27b")
        os.environ["V7_GROQ_ONLY"] = "1"
    if a.rescore:
        rescore(a.model)
    elif a.merge_grades:
        merge_grades(a.model, a.merge_grades)
    else:
        run(a.model, a.ids, a.limit, a.concise)


if __name__ == "__main__":
    main()

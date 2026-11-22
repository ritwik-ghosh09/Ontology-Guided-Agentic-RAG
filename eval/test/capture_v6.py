"""Capture-only live run of the v6 sets through the pipeline exactly as the
Chat UI backend (api/main.py) runs it — no scoring.

Mirrors ``api.main._run_pipeline``: one ``AgenticPipeline()`` singleton with
its default flags, ``use_llm_orchestration=True``, every question in a fresh
session (``history=[]``), all LLM roles on the selected model (the UI's
``/api/model`` path with ``persist=False``). The provider list is pinned to
the named provider (``LLM_PROVIDERS``) so no call leaves it — e.g. FAU's
``gpt-oss-120b`` never goes through the cerebras-first lane.

Per sample the CSV keeps the raw pipeline output the metrics need later
(V6.10): per-TODO seeds / children / prior files / chunks, the generator's
final chunk selection (``_best_chunks``, as the generator cites it), the
live S0 decade buckets, the Orchestrator's person names, the answer and the
citations; ``<out>.raw.jsonl`` keeps the full ``pipeline.run`` result.
Resumable: ids with a non-error row in the CSV are skipped.

``--no-graph-lane`` (2026-10-18 ablation): the pipeline skips the whole
Graph_Retriever and the Part-C fusion — the Layer-2 prior is the Layer-1
dense ranking alone (``AgenticPipeline.graph_lane = False``); everything
downstream is unchanged.

Usage:
    .venv/bin/python eval/test/capture_v6.py --model gpt-oss-120b --provider fau \
        --out eval/test/results/gpt-oss-120b_v6.csv [--set all] [--limit N] \
        [--no-graph-lane]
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

# the todo_results / chunk-text columns exceed the csv module's 128 KiB
# default field limit — readers of the output need the same line
csv.field_size_limit(sys.maxsize)

FAILED_GEN_MARK = "Die Antwortgenerierung ist fehlgeschlagen"
MAX_ATTEMPTS = 3

COLUMNS = [
    "id", "set", "question_type", "difficulty", "question", "model",
    "provider", "attempts", "degraded", "error", "elapsed_s", "total_ms",
    "answer", "n_todos", "todos", "retrieved_seeds", "retrieved_children",
    "decade_filter", "person_names", "selected_files", "selected_chunks",
    "selected_chunk_texts", "l1_fused_files", "citations",
    "causal_directions", "causal_links", "todo_results", "graph_lane",
]


def _dedup(xs):
    return list(dict.fromkeys(x for x in xs if x))


def _j(x) -> str:
    return json.dumps(x, ensure_ascii=False, default=str)


def capture(pipe, res: dict) -> dict:
    """The fields the V6.10 metrics read, taken from one ``pipeline.run``."""
    todos, fused, decades, todo_results = [], [], set(), []
    for tr in res.get("todo_results", []):
        g = tr.get("graph") or {}
        todos.append({
            "todo": tr.get("todo", ""),
            "seeds": [s.get("concept_id") for s in g.get("seeds", [])],
            "children": [c.get("concept_id")
                         for c in g.get("reflected_children", [])],
        })
        fused.extend(tr.get("prior_files") or [])
        decades.update(int(d) for d in
                       ((g.get("decade_filter") or {}).get("decades") or []))
        todo_results.append({
            "todo": tr.get("todo", ""),
            "graph": g,
            "fusion_info": tr.get("fusion_info"),   # runs before 2026-10-18
            "prior_info": tr.get("prior_info"),     # graph picks / Layer-1 alternate
            "prior_files": tr.get("prior_files"),
            "chunks": [{k: v for k, v in c.items() if k != "vector"}
                       for c in tr.get("chunks") or []],
            "stage_ms": tr.get("stage_ms"),
            "elapsed_ms": tr.get("elapsed_ms"),
        })
    best = pipe._best_chunks(res.get("todo_results", []),
                             fair_select=pipe.l2_fair_select)
    chunks = [{"filepath": c.get("id") or c.get("filepath"),
               "chunk_index": c.get("chunk_index"),
               "title": c.get("title", ""),
               "text": c.get("text_chunk") or c.get("text") or ""}
              for c in best]
    return {
        "answer": res.get("answer", ""),
        "total_ms": res.get("total_ms"),
        "n_todos": len(todos),
        "todos": todos,
        "retrieved_seeds": _dedup(s for t in todos for s in t["seeds"]),
        "retrieved_children": _dedup(c for t in todos for c in t["children"]),
        "decade_filter": sorted(decades),
        "person_names": list(res.get("person_names") or []),
        "selected_files": _dedup(c["filepath"] for c in chunks),
        "selected_chunks": _dedup(f"{c['filepath']}#{c['chunk_index']}"
                                  for c in chunks
                                  if c["filepath"] and c["chunk_index"] is not None),
        "selected_chunk_texts": chunks,
        "l1_fused_files": _dedup(fused),
        "citations": res.get("citations"),
        "causal_directions": res.get("causal_directions"),
        "causal_links": res.get("causal_links"),
        "todo_results": todo_results,
    }


def is_degraded(cap: dict) -> bool:
    a = cap["answer"] or ""
    return not a or a.startswith(FAILED_GEN_MARK) or not cap["selected_files"]


def cooldown(pipe, model_id: str) -> float:
    wait = 0.0
    for p in pipe.llm._api.providers:
        try:
            if p.serves(model_id):
                wait = max(wait, float(p.cooldown_remaining()))
        except Exception:  # noqa: BLE001
            continue
    return min(wait, 300.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt-oss-120b")
    ap.add_argument("--provider", default="fau")
    ap.add_argument("--out", default=None,
                    help="CSV path (default eval/test/results/gpt-oss-120b_v6"
                         ".csv; ONTOLOGY_GRAPH other than v4 adds "
                         "_ontology_<graph>, e.g. the flat v2 arm)")
    ap.add_argument("--set", default="all",
                    choices=["all", "main", "diagnostic"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--no-graph-lane", action="store_true",
                    help="ablation: Layer-1 dense prior only (no graph "
                         "walk, no fusion)")
    args = ap.parse_args()

    # pin the provider before the LLM client singleton is built
    os.environ["LLM_PROVIDERS"] = args.provider
    from agents.orchestrator import AgenticPipeline
    from v6_data import load_v6

    pipe = AgenticPipeline(progress_callback=None)    # api.main.get_pipeline
    llm = pipe.llm
    if not (llm.register_user_model(args.model, args.provider)
            and llm.apply_model(args.model, provider=args.provider,
                                persist=False)):      # api.main.select_model
        sys.exit(f"{args.model!r} not usable on {args.provider!r}")
    pipe.reflector._model_override = None
    pipe.reflector.model = args.model
    pipe.use_llm_orchestration = True                 # QueryBody default
    pipe.graph_lane = not args.no_graph_lane
    print(f"providers: {[p.name for p in llm._api.providers]} | roles: "
          f"fast={llm.fast} strong={llm.strong} reasoning={llm.reasoning} | "
          f"graph_lane={pipe.graph_lane}", flush=True)

    rows = load_v6(args.set)
    if args.ids:
        rows = [r for r in rows if r["id"] in set(args.ids)]
    rows = rows[: args.limit or len(rows)]

    graph = os.getenv("ONTOLOGY_GRAPH", "v4").lower()
    out = REPO_ROOT / (args.out or "eval/test/results/gpt-oss-120b_v6"
                       + ("" if graph == "v4" else f"_ontology_{graph}")
                       + ".csv")
    raw = out.with_suffix(".raw.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    done, kept = set(), []
    if out.exists():
        with out.open(newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if not r.get("error"):
                    done.add(r["id"])
                    kept.append(r)
        # rewrite without the error rows so a retried id appears once
        with out.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=COLUMNS, quoting=csv.QUOTE_ALL)
            w.writeheader()
            w.writerows(kept)
    print(f"{len(rows)} samples, {len(done)} already captured", flush=True)

    new_file = not out.exists()
    with out.open("a", newline="", encoding="utf-8") as fh, \
            raw.open("a", encoding="utf-8") as rfh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, quoting=csv.QUOTE_ALL)
        if new_file:
            w.writeheader()
        for i, row in enumerate(rows, 1):
            if row["id"] in done:
                continue
            t0, cap, res, err = time.time(), None, None, ""
            for attempt in range(1, MAX_ATTEMPTS + 1):
                try:
                    res = pipe.run(row["question"], history=[])
                    cap, err = capture(pipe, res), ""
                except Exception as exc:  # noqa: BLE001
                    cap, err = None, f"{type(exc).__name__}: {exc}"
                    traceback.print_exc()
                finally:
                    pipe._cancel_event.clear()        # as api.main does
                if cap is not None and not is_degraded(cap):
                    break
                if attempt < MAX_ATTEMPTS:
                    wait = cooldown(pipe, args.model) + 10.0
                    print(f"  [{i}] {row['id']} degraded/failed "
                          f"(attempt {attempt}) — retry in {wait:.0f}s",
                          flush=True)
                    time.sleep(wait)
            degraded = cap is None or is_degraded(cap)
            if degraded and not err:
                err = "degraded: empty answer / failed generation / no chunks"
            rec = {
                "id": row["id"], "set": row["set"],
                "question_type": row["question_type"],
                "difficulty": row.get("difficulty", ""),
                "question": row["question"], "model": args.model,
                "provider": args.provider, "attempts": attempt,
                "degraded": degraded, "error": err,
                "elapsed_s": round(time.time() - t0, 1),
                "graph_lane": pipe.graph_lane,
            }
            for k, v in (cap or {}).items():
                rec[k] = v if isinstance(v, (str, int, float)) or v is None \
                    else _j(v)
            w.writerow(rec)
            fh.flush()
            rfh.write(_j({"id": row["id"], "error": err, "result": res}) + "\n")
            rfh.flush()
            print(f"[{i}/{len(rows)}] {row['id']} {row['question_type']} "
                  f"{rec['elapsed_s']}s todos={rec.get('n_todos')} "
                  f"files={len((cap or {}).get('selected_files') or [])} "
                  f"{'ERROR ' + err[:80] if err else 'ok'}", flush=True)


if __name__ == "__main__":
    main()

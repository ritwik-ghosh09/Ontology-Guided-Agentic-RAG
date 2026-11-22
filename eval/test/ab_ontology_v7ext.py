"""Ch.4 ablations on eval_v7_ext with gpt-oss-120b, stopping at the evidence
set (no Generator; user, 2026-11-11).

The recorded v4.3 run ``gpt-oss-120b-eval_v7_ext.*`` is setup A and is never
re-run: its CSV holds A's scores, its decomposition fixes every setup's
sub-questions, its seeds and prior sizes fix the flat setup, and its 176
Tier-2 replies seed the grade cache.

Setups (``--setup``), each against A:
  flat_v2  Ontology v2 (66 parents, its own 23 links, no sub-themes) on the
           live v2 code path, started from A's seeds (no nomination or seed
           arbitration call); the walk's file ranking is cut to A's prior
           size per sub-question, then prior → Layer 2 → Tier 2 → strict
           triage → evidence set. Equal seeds and equal document count, so
           A − flat_v2 is what the hierarchy (sub-theme walk, Reflector
           sub-theme and file selection, probe pins) adds.
  vector   GRAPH_LANE=0: Layer 1 (exact cosine over the 3,337 Descriptions,
           decade-gated, top 40) is the prior, then the same tail. Compared
           on the final records only (documents and triaged, ordered chunks).
Both run the orchestrator's own ``run(stop_after='evidence')`` with A's
decomposition replayed. The only LLM calls allowed are Tier-2 ChunkScores;
any other call fails the item. Tier-2 grades are cached by (sub-question,
judged chunk text): A's recorded grades first (a missing verdict counts as
the fallback grade A used), then every new grade (``tier2.new.jsonl``), so a
chunk is graded once for all setups and only a batch's uncached chunks go out.

  --check  Layer 2 on A's own priors, no LLM call: the share of the top-20
           chunks whose judged text is in A's grade cache (1.0 = Layer 2
           reproduces A's Tier-2 inputs)
  --trace  A | flat_v2: the Reflector's Tier 2 per sub-question (the 20
           graded chunks with their grades, triage, gold) and the evidence
           set without Tier 2, no LLM call (``trace``)
  --stats  paired tests per contrast (fixed before the runs, 2026-11-11):
           Δ = first − second per question, one-sided sign-flip
           permutation test on the mean (H1: first better), 90% bootstrap
           CI; fixed-sequence testing at α = 0.05 over doc P → doc F1 →
           chunk F1 → chunk P → chunk R (stop at the first failure); the
           other five measures are exploratory (raw p)

Run:  .venv/bin/python eval/test/ab_ontology_v7ext.py --setup flat_v2
      .venv/bin/python eval/test/ab_ontology_v7ext.py --setup vector
      .venv/bin/python eval/test/ab_ontology_v7ext.py --stats
Out:  eval/test/results/ab_ontology_v7ext/
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
# the v7_ext runner's scorer, capture and result writer (it sets
# ONTOLOGY_GRAPH=v4 and LLM_PROVIDERS=fau and loads .env; main() sets the
# graph per setup before any agents import)
import run_v7_ext_retrieval as rx  # noqa: E402

A = rx.OUT / "gpt-oss-120b-eval_v7_ext"
OUT = rx.OUT / "ab_ontology_v7ext"
NEW = OUT / "tier2.new.jsonl"
MODEL = "gpt-oss-120b"
SETUPS = {"flat_v2": "v2", "vector": "v4"}       # setup → ONTOLOGY_GRAPH
LABELS = {"A": "Ontology-guided (v4.3, recorded)",
          "flat_v2": "Flat ontology (v2 walk from A's seeds, cut to A's prior size)",
          "vector": "Vector route (Layer 1 top 40)",
          "A_T2strict": "Ontology-guided, strict Tier 2 (rebuilt)",
          "A_noT2": "Ontology-guided without Tier 2",
          "flat_v2_T2strict": "Flat ontology, strict Tier 2 (rebuilt)",
          "flat_v2_noT2": "Flat ontology without Tier 2"}
# (first, second): Δ = first − second, H1: first better. A, flat_v2 and
# vector are the runs' records under the gated triage, the default since
# 2026-11-11 (gated_triage_replay.py rewrites them from the recorded
# grades; a run it has not rewritten yet is left out). The strict pairs
# take both sides from one --trace rebuild (one Layer-2 list per
# sub-question), so they differ in Tier 2 alone
CONTRASTS = [("A", "flat_v2"), ("A", "vector"),
             ("flat_v2", "flat_v2_noT2"), ("A", "A_noT2"),
             ("flat_v2_T2strict", "flat_v2_noT2"), ("A_T2strict", "A_noT2"),
             ("A", "flat_v2_noT2")]
PRIMARY = ["files_precision", "files_f1", "chunks_f1", "chunks_precision",
           "chunks_recall"]
SECONDARY = ["files_recall", "files_hit_at_10", "files_mrr",
             "chunks_hit_at_10", "chunks_mrr"]
ALPHA = 0.05
STAT_ROWS = ("AVERAGE", "MEDIAN")
ITEM_ATTEMPTS = 3
LOCK = threading.RLock()
_SUBQ = "Sub-question: "
_HEAD = "\n\nChunks (score each against the sub-question):\n\n"


def load_a() -> dict[str, dict]:
    """A's recorded results by question id (one line per id)."""
    out = {}
    for line in open(A.with_suffix(".raw.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        if r["error"] or not r["result"]:
            raise RuntimeError(f"A has a failed item: {r['id']}")
        out[r["id"]] = r["result"]
    return out


def t2key(todo: str, text: str) -> str:
    return hashlib.sha1((todo + "\x00" + text.strip()).encode()).hexdigest()


def parse_tier2(user: str) -> tuple[str, list[str]]:
    """(sub-question, judged texts) of one Tier-2 user message
    (``ReflectorAgent.tier2_user_message``); the markers are matched in
    sequence, so a "[n]" inside a text never splits it."""
    if not user.startswith(_SUBQ) or _HEAD not in user:
        raise ValueError("not a Tier-2 message")
    todo, body = user[len(_SUBQ):].split(_HEAD, 1)
    if not body.startswith("[1]\n"):
        raise ValueError("Tier-2 message without chunk [1]")
    texts, k, pos = [], 1, len("[1]\n")
    while True:
        mark = f"\n\n[{k + 1}]\n"
        nxt = body.find(mark, pos)
        if nxt < 0:
            texts.append(body[pos:])
            return todo, texts
        texts.append(body[pos:nxt])
        pos, k = nxt + len(mark), k + 1


class Grades:
    """The shared Tier-2 grade cache: A's recorded grades, then new ones."""

    def __init__(self):
        from agents.reflector_agent import TIER2_FALLBACK_SCORE

        self.fallback = TIER2_FALLBACK_SCORE
        self.cache: dict[str, int] = {}
        self.a_calls = self.a_grades = self.a_fallback = self.a_conflicts = 0
        for line in open(A.with_suffix(".llm.jsonl"), encoding="utf-8"):
            e = json.loads(line)
            if e["schema_name"] != "ChunkScores":
                continue
            todo, texts = parse_tier2(e["user"])
            by_num = {v["chunk"]: v["score"]
                      for v in ((e["response"] or {}).get("verdicts") or [])}
            self.a_calls += 1
            for n, t in enumerate(texts, 1):
                s = by_num.get(n, self.fallback)
                self.a_fallback += n not in by_num
                k = t2key(todo, t)
                if k in self.cache and self.cache[k] != s:
                    self.a_conflicts += 1      # the first grade stands
                self.cache.setdefault(k, s)
                self.a_grades += 1
        self.n_a = len(self.cache)
        if NEW.exists():
            for line in open(NEW, encoding="utf-8"):
                e = json.loads(line)
                self.cache.setdefault(e["key"], e["score"])
        self.counts = {"cached": 0, "new": 0}

    def install(self, setup: str, current: list[str]) -> None:
        """Route ``ReflectorAgent._score_tier2_batch`` through the cache:
        cached chunks keep their grade, the rest go out in one call. Every
        graded list (Layer-2 order, with its grades) is logged to
        ``<setup>.tier2.jsonl``."""
        from agents.reflector_agent import ReflectorAgent

        orig, g = ReflectorAgent._score_tier2_batch, self
        orig_list = ReflectorAgent.score_tier2_chunks

        def graded(agent, todo, chunks):
            out = orig_list(agent, todo, chunks)
            rx.append((OUT / setup).with_suffix(".tier2.jsonl"),
                      {"id": current[0], "todo": todo, "chunks": [
                          {"id": c["id"], "chunk_index": c.get("chunk_index"),
                           "score": c.get("score"), "quality": c["quality"]}
                          for c in out]})
            return out

        ReflectorAgent.score_tier2_chunks = graded

        def batch(agent, todo, chunks, texts):
            keys = [t2key(todo, t) if t.strip() else None for t in texts]
            with LOCK:
                miss = [i for i, k in enumerate(keys)
                        if k and k not in g.cache]
                g.counts["cached"] += sum(1 for k in keys
                                          if k and k in g.cache)
            out = [g.cache.get(k, g.fallback) if k else g.fallback
                   for k in keys]
            if miss:
                new = orig(agent, todo, [chunks[i] for i in miss],
                           [texts[i] for i in miss])
                with LOCK:
                    for i, s in zip(miss, new):
                        g.cache[keys[i]] = out[i] = int(s)
                        g.counts["new"] += 1
                        rx.append(NEW, {"key": keys[i], "score": int(s),
                                        "setup": setup, "id": current[0]})
            return out

        ReflectorAgent._score_tier2_batch = batch


def build_pipeline(graph: str):
    """The live pipeline on gpt-oss-120b (FAU, pinned), its switches checked
    against A's manifest."""
    from agents.orchestrator import AgenticPipeline

    pipe = AgenticPipeline()
    if not (pipe.llm.register_user_model(MODEL, "fau")
            and pipe.llm.apply_model(MODEL, provider="fau", persist=False,
                                     pin=True)):
        raise RuntimeError("gpt-oss-120b unavailable on FAU")
    seg = json.loads(A.with_suffix(".manifest.json").read_text())["segments"][-1]
    sw = rx.effective_switches(pipe)
    if sw != seg["switches"]:
        raise RuntimeError(f"switches differ from A: {sw} vs {seg['switches']}")
    snap = pipe.store.snapshot()
    want = (66, 0) if graph == "v2" else (66, 191)
    if (len(snap.parents), len(snap.children)) != want:
        raise RuntimeError(f"unexpected {graph} graph: "
                           f"{len(snap.parents)}/{len(snap.children)}")
    return pipe, sw


def provenance(setup: str, sw: dict) -> dict:
    seg = json.loads(A.with_suffix(".manifest.json").read_text())["segments"][-1]
    sources = {k: hashlib.sha256((ROOT / k).read_bytes()).hexdigest()
               for k in seg["sources"]}
    # the runner itself changed after A's run (harness only); the agents,
    # retrieval and the scorer must not have
    changed = [k for k in seg["sources"] if sources[k] != seg["sources"][k]
               and k != "eval/test/run_v7_ext_retrieval.py"]
    if changed:
        raise RuntimeError(f"pipeline code changed since A's run: {changed}")
    me = Path(__file__)
    sources[str(me.relative_to(ROOT))] = hashlib.sha256(
        me.read_bytes()).hexdigest()
    return {"setup": setup, "label": LABELS[setup], "baseline": A.name,
            "ontology_graph": SETUPS[setup], "model": MODEL,
            "provider": "fau", "stop_after": "evidence",
            "dataset_sha256": seg["dataset_sha256"], "switches": sw,
            "sources": sources}


def run(setup: str, limit: int | None = None) -> None:
    from agents.orchestrator import SourceBridgeDecomposition

    OUT.mkdir(exist_ok=True)
    base = OUT / setup
    a_res = load_a()
    rows = rx.load_v6(path=rx.DATA)[:limit] if limit else rx.load_v6(path=rx.DATA)
    grades = Grades()
    pipe, sw = build_pipeline(SETUPS[setup])
    prov = provenance(setup, sw)
    man = base.with_suffix(".manifest.json")
    me = str(Path(__file__).relative_to(ROOT))

    def pipeline_part(p):          # the harness's own hash may change
        return {**p, "sources": {k: v for k, v in p["sources"].items()
                                 if k != me}}

    if man.exists():
        if pipeline_part(json.loads(man.read_text())) != pipeline_part(prov):
            raise RuntimeError(f"{man.name}: run fingerprint changed; move "
                               "the earlier artifacts aside first")
    else:
        rx.atomic(man, prov)
    records = {}
    rp = base.with_suffix(".records.jsonl")
    if rp.exists():
        for line in rp.read_text().splitlines():
            r = json.loads(line)
            records[r["id"]] = r

    current, cur = [""], {}
    grades.install(setup, current)
    fails = {"calls": 0, "null": 0, "unavailable": 0, "last": "",
             "violations": []}

    def count_error(e):
        with LOCK:
            if e["error"].startswith("ValidationError"):
                return
            fails["unavailable"] += 1
            fails["last"] = e["error"][:300]

    pipe.llm.error_callback = count_error
    original = pipe.llm.structured

    def guarded(model, system_prompt, user_prompt, response_model, **kw):
        name = response_model.__name__
        if name != "ChunkScores":   # recorded or out-of-scope: never sent
            with LOCK:
                fails["violations"].append(name)
            raise RuntimeError(f"LLM call {name} is not allowed here")
        with LOCK:
            before = fails["unavailable"]
        result = original(model, system_prompt, user_prompt, response_model,
                          **kw)
        with LOCK:
            fails["calls"] += 1
            fails["null"] += result is None
            lost = result is None and fails["unavailable"] > before
        rx.append(base.with_suffix(".llm.jsonl"),
                  {"sample": current[0], "model": model, "schema_name": name,
                   "system": system_prompt, "user": user_prompt,
                   "response": result.model_dump() if result else None})
        if lost:
            raise RuntimeError("Tier-2 call unanswered: " + fails["last"])
        return result

    pipe.llm.structured = guarded
    pipe.decompose = lambda query, history=None: \
        SourceBridgeDecomposition.model_validate(cur["decomposition"])
    if setup == "vector":
        pipe.graph_lane = False
    else:
        g = pipe.graph_agent
        g.nominate_parents_llm = lambda *a, **k: []
        g.reflector.arbitrate_seeds = \
            lambda sub_query, *a, **k: list(cur["seeds"][sub_query])
        orig_rt = g.retrieve_todo

        def retrieve_todo(batch, i):
            gr = orig_rt(batch, i)
            gr.ranked_files = list(gr.ranked_files)[
                :cur["n_prior"][batch.sub_queries[i]]]
            return gr

        g.retrieve_todo = retrieve_todo

    for i, row in enumerate(rows, 1):
        if row["id"] in records and not records[row["id"]]["error"]:
            continue
        ar = a_res[row["id"]]
        cur.update(decomposition=ar["decomposition"],
                   seeds={t["todo"]: t["graph"]["walk"]["seed_ids"]
                          for t in ar["todo_results"]},
                   n_prior={t["todo"]: t["prior_info"]["n_prior"]
                            for t in ar["todo_results"]})
        current[0] = row["id"]
        t0, error, res = time.time(), "", None
        for attempt in range(1, ITEM_ATTEMPTS + 1):
            with LOCK:
                fails.update(calls=0, null=0, unavailable=0, last="",
                             violations=[])
                grades.counts.update(cached=0, new=0)
            try:
                res = pipe.run(row["question"], history=[],
                               stop_after="evidence")
                error = ""
                if fails["violations"]:
                    error = f"disallowed LLM calls: {fails['violations']}"
                elif res["todos"] != ar["todos"]:
                    error = "sub-questions differ from A's"
                elif fails["unavailable"]:
                    error = (f"LLM unavailable on {fails['unavailable']} of "
                             f"{fails['calls']} calls: {fails['last']}")
                if not error:
                    break
            except Exception as e:  # noqa: BLE001
                error = f"{type(e).__name__}: {e}"
                traceback.print_exc()
            print(f"{setup} {row['id']} attempt {attempt}: {error}",
                  flush=True)
            if fails["violations"]:
                break                # a design error, not a transient one
            if attempt < ITEM_ATTEMPTS:
                time.sleep(120 if fails["unavailable"] else 10)
        cap = rx.capture(res or {})
        rec = {k: v for k, v in row.items() if not k.startswith("_")}
        rec.update(cap)
        rec.update(rx.score(cap, row))
        # measures a setup does not have: no sub-themes in v2, no ontology
        # at all on the vector route
        drop = ("children",) if setup == "flat_v2" else ("seeds", "children")
        for k in list(rec):
            if k.split("_", 1)[0] in drop and not k.startswith("retrieved"):
                rec[k] = None
        trs = (res or {}).get("todo_results", [])
        rec.update(setup=setup, model=MODEL, provider="fau", error=error,
                   attempts=attempt, elapsed_s=round(time.time() - t0, 2),
                   llm_calls=fails["calls"], llm_null=fails["null"],
                   llm_unavailable=fails["unavailable"],
                   tier2_cached=grades.counts["cached"],
                   tier2_new=grades.counts["new"],
                   prior_sizes=[t["prior_info"]["n_prior"] for t in trs],
                   prior_sources=[t["prior_info"]["source"] for t in trs])
        rx.append(base.with_suffix(".raw.jsonl"),
                  {"id": row["id"], "result": res, "error": error})
        rx.append(rp, rec)
        records[row["id"]] = rec
        rx.write_results(base, rows, records, prov)
        print(f"{setup} [{i}/{len(rows)}] {row['id']} "
              f"prior={rec['prior_sizes']} chunks={len(cap['selected_chunks'])}"
              f" tier2 cached/new={rec['tier2_cached']}/{rec['tier2_new']} "
              f"calls={rec['llm_calls']} error={error}", flush=True)
        if fails["unavailable"] or fails["violations"]:
            pipe.store.close()
            raise SystemExit(f"{setup}: stopped at {row['id']}: {error[:200]}")
    pipe.store.close()


def check(limit: int | None = None) -> None:
    """Layer 2 on A's own priors (no LLM call): how many of each
    sub-question's top-20 chunks A's grade cache already holds."""
    from agents.orchestrator import AgenticPipeline as AP
    from agents.reflector_agent import TIER2_CHUNK_MAX_CHARS, TIER2_MAX_CHUNKS
    from retrieval.text_windows import best_windows

    grades = Grades()
    print(f"A's Tier-2 cache: {grades.a_calls} calls, {grades.a_grades} "
          f"grades ({grades.a_fallback} fallback), {grades.n_a} distinct, "
          f"{grades.a_conflicts} conflicting duplicates", flush=True)
    pipe, _ = build_pipeline("v2")
    cap = min(TIER2_CHUNK_MAX_CHARS, pipe.reflector._tier2_budget_chars())
    shares, skipped = [], 0
    for qid, res in list(load_a().items())[:limit]:
        for tr in res["todo_results"]:
            prior = tr["prior_files"]
            if tr["prior_info"]["n_prior"] > len(prior):
                skipped += 1        # the record keeps only the first 15
                continue
            w = {fp: 1.0 / (AP.PRIOR_RRF_K + r)
                 for r, fp in enumerate(prior, 1)}
            hits = pipe.vector_agent.layer2_chunks(
                tr["todo"], prior_files=prior, prior_weights=w, top_k=20,
                rerank=True)[:TIER2_MAX_CHUNKS]
            keys = [t2key(tr["todo"], best_windows(h.text_chunk or "",
                                                   tr["todo"], cap))
                    for h in hits]
            share = (sum(k in grades.cache for k in keys) / len(keys)
                     if keys else 1.0)
            kept = {f"{c['id']}#{c['chunk_index']}" for c in tr["chunks"]}
            found = {f"{h.id}#{h.chunk_index}" for h in hits}
            shares.append(share)
            print(f"{qid} {share:.2f} kept-in-top20 "
                  f"{len(kept & found)}/{len(kept)} | {tr['todo'][:60]}",
                  flush=True)
    print(f"\n{len(shares)} sub-questions (skipped {skipped} with a "
          f"truncated prior): mean share {sum(shares) / len(shares):.3f}, "
          f"min {min(shares):.2f}, all 1.0 in "
          f"{sum(s == 1.0 for s in shares)}", flush=True)
    pipe.store.close()


def trace(setup: str, limit: int | None = None) -> None:
    """The Reflector's Tier 2 (chunk grading + strict triage) per
    sub-question of a graph setup (A or flat_v2), and its evidence set
    without Tier 2. No LLM call.

    Layer 2 is re-queried on each sub-question's recorded prior (it returns
    the graded chunks exactly, see --check) to recover the 20 chunks that
    went to grading, in Layer-2 order; each takes its recorded grade from
    the cache. "with Tier 2" = strict triage of those grades and the
    pipeline's own evidence assembly (``prepare_evidence``: fair select,
    2 chunks per file, top 20, display order); it must reproduce the
    recorded evidence set. "without Tier 2" = all 20 chunks in Layer-2
    order through the same assembly. Out: ``trace_<setup>.json`` and the
    without-Tier-2 scores as ``<setup>_noT2.csv``.
    """
    from agents.orchestrator import AgenticPipeline as AP
    from agents.reflector_agent import TIER2_CHUNK_MAX_CHARS, TIER2_MAX_CHUNKS
    from retrieval.text_windows import best_windows

    grades = Grades()
    pipe, sw = build_pipeline("v4" if setup == "A" else SETUPS[setup])

    def no_call(*a, **k):
        raise RuntimeError("--trace makes no LLM call")

    pipe.llm.structured = no_call
    cap = min(TIER2_CHUNK_MAX_CHARS, pipe.reflector._tier2_budget_chars())
    if setup == "A":
        results = load_a()
    else:
        results = {}
        for line in open((OUT / setup).with_suffix(".raw.jsonl"),
                         encoding="utf-8"):
            r = json.loads(line)
            if not r["error"]:
                results[r["id"]] = r["result"]     # the last run per id
    rows = {r["id"]: r for r in rx.load_v6(path=rx.DATA)}
    top_k = pipe.vector_agent.prior_top_k

    def cid(c):
        return f"{c['id']}#{c['chunk_index']}"

    if limit:
        results = dict(list(results.items())[:limit])
    # one line per finished question, so an interrupted trace resumes
    done_path = OUT / f"trace_{setup}.items.jsonl"
    done = {}
    if done_path.exists():
        for line in open(done_path, encoding="utf-8"):
            d = json.loads(line)
            done[d["item"]["id"]] = d
    for n_q, (qid, res) in enumerate(results.items(), 1):
        if qid in done:
            continue
        row = rows[qid]
        gold = set(row["_gold_chunks"])
        on, off, subs = [], [], []
        for tr in res["todo_results"]:
            todo = tr["todo"]
            if tr["prior_info"]["source"] != "graph_picks":
                raise RuntimeError(f"{qid}: no graph prior to trace")
            prior = list(dict.fromkeys(
                f["filepath"] for f in tr["graph"]["ranked_files"]
                if f.get("filepath")))[:top_k]
            if prior[:15] != tr["prior_files"]:
                raise RuntimeError(f"{qid}: prior differs from the record")
            w = {fp: 1.0 / (AP.PRIOR_RRF_K + r)
                 for r, fp in enumerate(prior, 1)}
            hits = [h.__dict__ for h in pipe.vector_agent.layer2_chunks(
                todo, prior_files=prior, prior_weights=w, top_k=20,
                rerank=True)][:TIER2_MAX_CHUNKS]
            graded, uncached = [], 0
            for h in hits:
                t = best_windows(h.get("text_chunk") or "", todo, cap)
                q = (grades.cache.get(t2key(todo, t)) if t.strip()
                     else grades.fallback)
                if q is None:
                    uncached += 1
                    q = grades.fallback
                graded.append({**h, "quality": int(q), "pass": q >= 3})
            kept, _ = pipe._triage_chunks(
                graded, tr["graph"].get("probe_chunks") or {},
                strict=pipe.tier2_strict)
            kept_ids = [cid(c) for c in kept]
            on.append({**tr, "chunks": kept})
            off.append({**tr, "chunks": [dict(h) for h in hits]})
            subs.append({
                "todo": todo, "prior_size": len(prior),
                "grades": [c["quality"] for c in graded],
                "kept": len(kept), "uncached": uncached,
                "reproduced": kept_ids == [cid(c) for c in tr["chunks"]],
                "gold": [{"chunk": cid(c), "rank": r, "grade": c["quality"],
                          "kept": cid(c) in kept_ids}
                         for r, c in enumerate(graded, 1) if cid(c) in gold]})
        recorded = rx.capture(res)
        item = {"id": qid, "sub_questions": subs}
        for name, trs in (("with_tier2", on), ("without_tier2", off)):
            best, _ = pipe.prepare_evidence(row["question"], trs)
            cap_v = {"retrieved_seeds": recorded["retrieved_seeds"],
                     "retrieved_children": recorded["retrieved_children"],
                     "selected_files": rx.unique(c["id"] for c in best),
                     "selected_chunks": rx.unique(cid(c) for c in best)}
            sc = rx.score(cap_v, row)
            if setup == "flat_v2":
                sc.update({k: None for k in sc if k.startswith("children_")})
            item[name] = {"n_chunks": len(cap_v["selected_chunks"]),
                          "gold_in_evidence": len(gold & set(
                              cap_v["selected_chunks"])),
                          "scores": {k: v for k, v in sc.items()
                                     if k.startswith(("files_", "chunks_"))}}
            if name == "with_tier2":
                item["reproduced_evidence"] = (
                    cap_v["selected_chunks"] == recorded["selected_chunks"])
            else:
                rec = {k: v for k, v in row.items() if not k.startswith("_")}
                rec.update(cap_v)
                rec.update(sc)
                rec.update(setup=f"{setup}_noT2", error="")
                off_rec = rec
        done[qid] = {"item": item, "off_record": off_rec}
        rx.append(done_path, done[qid])
        print(f"{setup} trace [{n_q}/{len(results)}] {qid} reproduced="
              f"{item['reproduced_evidence']} chunks with/without Tier 2 = "
              f"{item['with_tier2']['n_chunks']}/"
              f"{item['without_tier2']['n_chunks']}", flush=True)
    pipe.store.close()

    items = [done[i]["item"] for i in results]
    off_records = {i: done[i]["off_record"] for i in results}
    subs = [s for it in items for s in it["sub_questions"]]
    all_g = [g for s in subs for g in s["grades"]]
    gold_g = [g["grade"] for s in subs for g in s["gold"]]
    non_g = len(all_g) - len(gold_g)
    # AUC of the grade for "gold chunk" among the graded chunks (ties 1/2)
    rest = sorted(all_g)
    for g in gold_g:
        rest.remove(g)
    auc = (sum(sum(1.0 if g > r else 0.5 if g == r else 0.0 for r in rest)
               for g in gold_g) / (len(gold_g) * len(rest))
           if gold_g and rest else None)
    n_gold = sum(len(set(rows[it["id"]]["_gold_chunks"])) for it in items)
    reached = sum(len({g["chunk"] for s in it["sub_questions"]
                       for g in s["gold"]}) for it in items)
    summary = {
        "setup": setup, "questions": len(items), "sub_questions": len(subs),
        "graded_chunks": len(all_g),
        "grade_counts": {g: all_g.count(g) for g in range(1, 6)},
        "kept_chunks": sum(s["kept"] for s in subs),
        "uncached_grades": sum(s["uncached"] for s in subs),
        "reproduced_sub_questions": sum(s["reproduced"] for s in subs),
        "reproduced_evidence_sets": sum(it["reproduced_evidence"]
                                        for it in items),
        "gold_chunks": n_gold, "gold_graded": reached,
        "gold_kept": len({(it["id"], g["chunk"]) for it in items
                          for s in it["sub_questions"] for g in s["gold"]
                          if g["kept"]}),
        "gold_grades": {g: gold_g.count(g) for g in range(1, 6)},
        "non_gold_graded": non_g, "grade_auc_gold": auc,
        "gold_in_evidence": {v: sum(it[v]["gold_in_evidence"] for it in items)
                             for v in ("with_tier2", "without_tier2")},
        "mean_evidence_chunks": {v: sum(it[v]["n_chunks"] for it in items)
                                 / len(items)
                                 for v in ("with_tier2", "without_tier2")},
        "means": {v: {m: sum(it[v]["scores"][m] for it in items) / len(items)
                      for m in PRIMARY + SECONDARY}
                  for v in ("with_tier2", "without_tier2")},
    }
    rx.atomic(OUT / f"trace_{setup}.json", {"summary": summary,
                                            "items": items})
    base = OUT / f"{setup}_noT2"
    rx.write_results(base, [rows[i] for i in results], off_records,
                     {"derived_from": setup, "variant": "without Tier 2: "
                      "Layer-2 top 20 per sub-question, no grading or "
                      "triage", "switches": sw})
    print(json.dumps(summary, indent=1))


def _csv_rows(path: Path) -> dict[str, dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return {r["id"]: r for r in csv.DictReader(f)
                if r["id"] not in STAT_ROWS}


def _measures(name: str) -> dict[str, dict] | None:
    """Per-question measures of a setup: the A CSV, a run's CSV, or a
    --trace variant (``<setup>_T2`` / ``<setup>_noT2``); None if missing
    or unfinished."""
    if name.endswith(("_T2strict", "_noT2")):
        setup, variant = name.rsplit("_", 1)
        path = OUT / f"trace_{setup}.json"
        if not path.exists():
            return None
        key = "with_tier2" if variant == "T2strict" else "without_tier2"
        return {it["id"]: it[key]["scores"]
                for it in json.loads(path.read_text())["items"]}
    base = A if name == "A" else OUT / name
    path = base.with_suffix(".csv")
    if not path.exists():
        return None
    if not base.with_name(base.name + ".triage_replay.json").exists():
        print(f"{name}: records not yet under the gated triage; left out")
        return None
    rows = _csv_rows(path)
    if any(r.get("error") for r in rows.values()):
        return None
    return rows


def stats(n_flip: int = 200_000, n_boot: int = 10_000) -> None:
    """Paired tests per contrast (first − second, H1: the first is better).
    The two A contrasts are the ablations; the without-Tier-2 contrasts
    (added 2026-11-11 at the user's request, before any result was seen)
    measure what the Reflector's Tier 2 adds to each setup."""
    import numpy as np

    rng = np.random.default_rng(0)
    out = {"alpha": ALPHA, "primary_sequence": PRIMARY,
           "exploratory": SECONDARY, "labels": LABELS, "contrasts": {}}

    def val(r, m):
        return float(r[m]) if r.get(m) not in (None, "") else None

    def test(x):
        flips = rng.choice([-1.0, 1.0], size=(n_flip, len(x)))
        p = float(((flips * np.abs(x)).mean(1) >= x.mean() - 1e-12).mean())
        boots = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1)
        lo, hi = np.quantile(boots, [0.05, 0.95])
        return p, float(lo), float(hi)

    for first, second in CONTRASTS:
        a, b = _measures(first), _measures(second)
        if a is None or b is None:
            continue
        if set(b) != set(a):
            print(f"{first} vs {second}: {len(b)}/{len(a)} items; skipped")
            continue
        ids = sorted(a)
        res, open_seq = [], True
        for m in PRIMARY + SECONDARY:
            x = np.array([val(a[i], m) - val(b[i], m) for i in ids])
            p, lo, hi = test(x)
            primary = m in PRIMARY
            sig = None
            if primary:
                sig = open_seq and p < ALPHA
                open_seq = bool(sig)
            res.append({"measure": m, "primary": primary,
                        "mean_first": round(float(np.mean([val(a[i], m) for i in ids])), 4),
                        "mean_second": round(float(np.mean([val(b[i], m) for i in ids])), 4),
                        "delta": round(float(x.mean()), 4),
                        "ci90": [round(lo, 4), round(hi, 4)],
                        "p_one_sided": round(p, 4),
                        "significant": sig,
                        "wins": int((x > 1e-12).sum()),
                        "ties": int((np.abs(x) <= 1e-12).sum()),
                        "losses": int((x < -1e-12).sum())})
        out["contrasts"][f"{first} vs {second}"] = res
        print(f"\n### {LABELS[first]} vs {LABELS[second]}, n = {len(ids)}")
        print("| measure | first | second | Δ [90% CI] | p (one-sided) | "
              "W/T/L | verdict |\n|---|---|---|---|---|---|---|")
        for r in res:
            verdict = ("significant" if r["significant"] else
                       "n.s." if r["significant"] is False else
                       "exploratory" + (", p < 0.05" if r["p_one_sided"] < ALPHA
                                        else ""))
            print(f"| {r['measure']} | {r['mean_first']:.3f} | "
                  f"{r['mean_second']:.3f} | {r['delta']:+.3f} "
                  f"[{r['ci90'][0]:+.3f}, {r['ci90'][1]:+.3f}] | "
                  f"{r['p_one_sided']:.4f} | {r['wins']}/{r['ties']}/"
                  f"{r['losses']} | {verdict} |")

    # the grader's verdicts on each setup's own 20 chunks per sub-question,
    # paired by question (mean over its sub-questions): a gold-free view of
    # what each prior hands to Layer 2
    ta, tb = OUT / "trace_A.json", OUT / "trace_flat_v2.json"
    if ta.exists() and tb.exists():
        qa = {it["id"]: it for it in json.loads(ta.read_text())["items"]}
        qb = {it["id"]: it for it in json.loads(tb.read_text())["items"]}
        ids = sorted(set(qa) & set(qb))

        def per_q(it, f):
            return float(np.mean([f(s) for s in it["sub_questions"]]))

        measures = {
            "mean_grade": lambda s: np.mean(s["grades"]) if s["grades"] else 0.0,
            "share_graded_4_plus": lambda s: (np.mean([g >= 4 for g in s["grades"]])
                                              if s["grades"] else 0.0),
            "share_graded_1_2": lambda s: (np.mean([g <= 2 for g in s["grades"]])
                                           if s["grades"] else 0.0),
            "gold_graded": lambda s: float(len(s["gold"])),
        }
        res = []
        print(f"\n### Tier-2 grades of each setup's Layer-2 chunks, A vs "
              f"flat_v2 (per question, n = {len(ids)}; exploratory)")
        print("| measure | A | flat_v2 | Δ [90% CI] | p (one-sided) | W/T/L |"
              "\n|---|---|---|---|---|---|")
        for m, f in measures.items():
            xa = np.array([per_q(qa[i], f) for i in ids])
            xb = np.array([per_q(qb[i], f) for i in ids])
            x = (xb - xa) if m == "share_graded_1_2" else (xa - xb)
            p, lo, hi = test(x)
            r = {"measure": m, "mean_A": round(float(xa.mean()), 4),
                 "mean_flat_v2": round(float(xb.mean()), 4),
                 "delta_in_A_favour": round(float(x.mean()), 4),
                 "ci90": [round(lo, 4), round(hi, 4)],
                 "p_one_sided": round(p, 4), "wins": int((x > 1e-12).sum()),
                 "ties": int((np.abs(x) <= 1e-12).sum()),
                 "losses": int((x < -1e-12).sum())}
            res.append(r)
            print(f"| {m} | {r['mean_A']:.3f} | {r['mean_flat_v2']:.3f} | "
                  f"{r['delta_in_A_favour']:+.3f} [{lo:+.3f}, {hi:+.3f}] | "
                  f"{p:.4f} | {r['wins']}/{r['ties']}/{r['losses']} |")
        out["tier2_grades_A_vs_flat_v2"] = res
    rx.atomic(OUT / "stats.json", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--setup", choices=SETUPS)
    p.add_argument("--check", action="store_true")
    p.add_argument("--trace", choices=["A", "flat_v2"])
    p.add_argument("--stats", action="store_true")
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    import logging
    logging.basicConfig(level=logging.WARNING)
    # A's run set TIER2_CALLS=2 (the per-model table gives gpt-oss-120b the
    # same 2 calls); set alike so the switch fingerprint matches A's
    os.environ["TIER2_CALLS"] = "2"
    if args.stats:
        stats()
    elif args.check:
        os.environ["ONTOLOGY_GRAPH"] = "v2"     # local graph; Layer 2 only
        check(args.limit)
    elif args.trace:
        os.environ["ONTOLOGY_GRAPH"] = ("v4" if args.trace == "A"
                                        else SETUPS[args.trace])
        trace(args.trace, args.limit)
    elif args.setup:
        os.environ["ONTOLOGY_GRAPH"] = SETUPS[args.setup]
        run(args.setup, args.limit)
    else:
        p.error("one of --setup, --check, --trace, --stats")

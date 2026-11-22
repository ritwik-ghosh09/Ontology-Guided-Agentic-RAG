"""Redundancy ablation of the retrieval pipeline's LLM calls.

Question: which LLM calls of the retrieval pipeline (everything before the
Generator) can be removed without changing the list of chunks the Generator
receives?

Call sites, each identified by its Pydantic response model:

  site              response model       agent                 calls
  decompose         QueryDecomposition   Orchestrator          1 per question
  nominate          ParentNominations    Graph_Retriever       1 per TODO
  arbitrate         SeedArbitration      Reflector             1 per TODO
  reflect_children  ChildReflection      Reflector             1 per TODO
  select_files      ChildFileSelection   Reflector (Stage 5)   1 per kept child
  tier1             QualityScores        Reflector (C-RAG)     1 per TODO
  tier2             ChunkScores          Reflector (C-RAG)     <= 2 per TODO

tier1 was removed from the pipeline on 2026-10-12 as a result of this
ablation (60/60 identical chunk lists and Generator prompts without it); the
site and the ``no_tier1`` arm stay so the recorded 2026-10-12 results remain
reproducible against the pipeline version that still made the call.

Removing a call: its ``structured()`` returns None, the pipeline's own
failure path, so the call site's deterministic fallback runs — decompose:
one TODO per asked question, no person names (no author filter); nominate:
no LLM nominations; arbitrate: the nominators' consensus order, <= 4 seeds;
reflect_children: the pool's top 5 by walk mass; select_files: each kept
child's 2 shortlisted files with the highest walk score; tier1: no scores;
tier2: every chunk scored 4 (kept), so the chunks keep their Layer-2 order.

Record and replay. ``full`` records every LLM reply. ``replay`` runs the full
pipeline again from the recording: it re-calls only what failed in ``full``,
checks that the non-LLM stages are deterministic, and is the reference for
every other arm. An ablation arm replays a recorded reply whenever a call's
prompt is byte-identical to a recorded one and calls the LLM only for the
prompts the removal changed. A difference in the final chunks is therefore
caused by the removed call and what it changed downstream — never by
sampling noise or by which provider served a call. Tier 2 is replayed per
(sub-question, chunk): its prompt asks for an independent verdict per chunk,
so a chunk keeps its recorded score when an ablation only changes its batch
neighbours. ``fresh`` runs the full pipeline with no replay at all: the
run-to-run noise, for scale.

Final chunks = ``AgenticPipeline._best_chunks()``, the list ``generate()``
hands the Generator. The Generator is not called; its prompt (chunks plus
the graph reasoning context, which carries walk masses and kept children)
is built and hashed, as a stricter second criterion.

    python eval/test/ab_llm_redundancy.py                    # all arms, 60 q
    python eval/test/ab_llm_redundancy.py --limit 3 --arms full replay no_tier1
    python eval/test/ab_llm_redundancy.py --arms no:tier1+select_files
    python eval/test/ab_llm_redundancy.py --report           # tables only

Writes eval/test/results/ab_llm_redundancy/: llm_cache.jsonl (recorded
replies), <arm>.json (per question), summary.json.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import copy
import hashlib
import json
import logging
import os
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

OUT_DIR = Path(__file__).resolve().parent / "results" / "ab_llm_redundancy"
CACHE = OUT_DIR / "llm_cache.jsonl"
# the v6 sets (main + diagnostic) via eval/test/v6_data.py

SITES = {
    "QueryDecomposition": "decompose",
    "ParentNominations": "nominate",
    "SeedArbitration": "arbitrate",
    "ChildReflection": "reflect_children",
    "ChildFileSelection": "select_files",
    "QualityScores": "tier1",
    "ChunkScores": "tier2",
}
SITE_ORDER = list(SITES.values())
GRAPH_SITES = ("nominate", "arbitrate", "reflect_children", "select_files")

# arm -> (removed call sites, replay recorded replies)
ARMS: dict[str, tuple[tuple[str, ...], bool]] = {
    "full": ((), True),
    "replay": ((), True),
    "no_tier1": (("tier1",), True),
    "no_tier2": (("tier2",), True),
    "no_select_files": (("select_files",), True),
    "no_reflect_children": (("reflect_children",), True),
    "no_arbitrate": (("arbitrate",), True),
    "no_nominate": (("nominate",), True),
    "no_graph_llm": (GRAPH_SITES, True),
    "no_decompose": (("decompose",), True),
    "fresh": ((), False),
}
DEFAULT_ARMS = list(ARMS)
REFERENCE = "replay"


def arm_spec(arm: str) -> tuple[tuple[str, ...], bool]:
    """Named arm, or ``no:site+site`` for any combination."""
    if arm in ARMS:
        return ARMS[arm]
    if arm.startswith("no:"):
        sites = tuple(s for s in arm[3:].split("+") if s)
        bad = [s for s in sites if s not in SITE_ORDER]
        if bad or not sites:
            raise SystemExit(f"unknown call site(s) {bad} in {arm!r}")
        return sites, True
    raise SystemExit(f"unknown arm {arm!r}")


def _split(s: str) -> list[str]:
    return [x for x in (s or "").split("|") if x]


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def ckey(c) -> str:
    """Chunk identity: "<file>#<chunk_index>" (dict or ChunkHit)."""
    if isinstance(c, dict):
        return f"{c['id']}#{c.get('chunk_index')}"
    return f"{c.id}#{c.chunk_index}"


# --------------------------------------------------------------------------- #
# LLM record / replay / removal
# --------------------------------------------------------------------------- #
class LlmRecorder:
    """Replaces the shared LlmClient's ``structured()``: removes the call
    sites of the current arm, replays recorded replies, records new ones."""

    def __init__(self, llm, cache_path: Path):
        self._call = llm.structured
        self.cache_path = cache_path
        self.cache: dict[str, str] = {}
        self._lock = threading.Lock()
        self._tls = threading.local()
        self.ablate: frozenset[str] = frozenset()
        self.replay = True
        self.record = True
        self.counts: Counter = Counter()
        self.latency: dict[str, list[float]] = defaultdict(list)
        self.prompt_chars: dict[str, list[int]] = defaultdict(list)
        if cache_path.exists():
            for line in cache_path.open(encoding="utf-8"):
                if line.strip():
                    rec = json.loads(line)
                    self.cache[rec["key"]] = rec["reply"]
        llm.structured = self.structured

    def start_arm(self, ablate, replay: bool, record: bool) -> None:
        self.ablate = frozenset(ablate)
        self.replay = replay
        self.record = record
        self.counts = Counter()
        self.latency = defaultdict(list)
        self.prompt_chars = defaultdict(list)

    def last_reply(self):
        """This thread's last reply (None: removed or failed)."""
        return getattr(self._tls, "last", None)

    def _count(self, site: str, outcome: str) -> None:
        with self._lock:
            self.counts[(site, outcome)] += 1

    def structured(self, model, system_prompt, user_prompt, response_model,
                   **kw):
        site = SITES.get(response_model.__name__, response_model.__name__)
        self._tls.last = None
        if site in self.ablate:
            self._count(site, "removed")
            return None
        key = _sha("\x1f".join((site, model or "", system_prompt,
                                user_prompt)))
        if self.replay:
            with self._lock:
                hit = self.cache.get(key)
            if hit is not None:
                self._count(site, "replayed")
                res = response_model.model_validate_json(hit)
                self._tls.last = res
                return res
        res, dt = None, 0.0
        for _ in range(2):   # structured() already retries; one more round
            t0 = time.perf_counter()
            res = self._call(model, system_prompt, user_prompt,
                             response_model, **kw)
            dt = time.perf_counter() - t0
            if res is not None:
                break
        if res is None:
            self._count(site, "failed")
            return None
        self._count(site, "fresh")
        with self._lock:
            self.latency[site].append(dt)
            self.prompt_chars[site].append(
                len(system_prompt) + len(user_prompt))
            if self.record and key not in self.cache:
                payload = res.model_dump_json()
                self.cache[key] = payload
                with self.cache_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"key": key, "site": site,
                                        "model": model, "reply": payload},
                                       ensure_ascii=False) + "\n")
        self._tls.last = res
        return res


class Tier2Memo:
    """Per-(sub-question, chunk) Tier-2 replay + capture of the Layer-2
    chunks each sub-question sent to Tier 2."""

    def __init__(self, reflector, recorder: LlmRecorder):
        self.rec = recorder
        self._batch = reflector._score_tier2_batch
        self._chunks = reflector.score_tier2_chunks
        self.memo: dict[tuple[str, str], int] = {}
        self.l2: dict[str, list[str]] = {}
        self._lock = threading.Lock()
        reflector._score_tier2_batch = self.score_batch
        reflector.score_tier2_chunks = self.score_chunks

    def score_chunks(self, todo: str, chunks: list[dict]) -> list[dict]:
        with self._lock:
            self.l2[todo] = [ckey(c) for c in chunks]
        return self._chunks(todo, chunks)

    def score_batch(self, todo: str, batch: list[dict],
                    texts: list[str]) -> list[int]:
        # 2026-10-18: Tier 2 judges the raw text (``texts``, windowed)
        if not self.rec.replay or "tier2" in self.rec.ablate:
            return self._batch(todo, batch, texts)
        with self._lock:
            scores = [self.memo.get((todo, ckey(c))) for c in batch]
        miss = [i for i, s in enumerate(scores) if s is None]
        if not miss:
            self.rec._count("tier2", "replayed")
            return scores
        sub = [batch[i] for i in miss]
        sub_texts = [texts[i] for i in miss]
        got = self._batch(todo, sub, sub_texts)   # recorded / replayed / fresh
        reply = self.rec.last_reply()
        judged = [j for j, t in enumerate(sub_texts) if t.strip()]
        answered = {v.chunk for v in reply.verdicts} if reply else set()
        with self._lock:
            for n, j in enumerate(judged):
                if n + 1 in answered:
                    self.memo[(todo, ckey(sub[j]))] = got[j]
        for i, s in zip(miss, got):
            scores[i] = s
        return scores


def memoize_layer2() -> None:
    """Layer-2 / chunk-probe searches are deterministic (Qdrant + local
    cross-encoder): memoize them so unchanged searches cost nothing."""
    from retrieval.layer2_retriever import Layer2Retriever

    orig = Layer2Retriever.retrieve
    memo: dict[str, list] = {}
    lock = threading.Lock()

    def retrieve(self, query, top_k=20, prefetch_k=100, rerank_k=None,
                 rerank=True, query_filter=None):
        k = _sha(repr((self.collection, query, top_k, prefetch_k, rerank_k,
                       rerank, query_filter)))
        with lock:
            hit = memo.get(k)
        if hit is None:
            hit = orig(self, query, top_k=top_k, prefetch_k=prefetch_k,
                       rerank_k=rerank_k, rerank=rerank,
                       query_filter=query_filter)
            with lock:
                memo[k] = hit
        return copy.deepcopy(hit)   # the soft boost mutates hit scores

    Layer2Retriever.retrieve = retrieve


# --------------------------------------------------------------------------- #
# One arm
# --------------------------------------------------------------------------- #
def build(recorder_holder: dict):
    from dotenv import load_dotenv

    load_dotenv(REPO_ROOT / ".env")
    from agents.llm import get_llm
    from agents.orchestrator import AgenticPipeline
    from agents.reasoning_context import build_reasoning_context

    llm = get_llm()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rec = LlmRecorder(llm, CACHE)
    memoize_layer2()
    pipe = AgenticPipeline(progress_callback=None)
    t2 = Tier2Memo(pipe.reflector, rec)
    prompts: dict[str, dict] = {}
    plock = threading.Lock()

    def generate(query, todo_results, history=None, stream=False,
                 causal_links=None):
        """The Generator's input, without the Generator call."""
        best = pipe._best_chunks(todo_results, fair_select=pipe.l2_fair_select)
        reasoning = None
        if best and pipe.graph_context:
            shown = dict(zip(map(id, best), pipe._excerpts(best, query)))
            reasoning = build_reasoning_context(
                todo_results, best, pipe.store.snapshot(),
                excerpt=lambda c: shown[id(c)])
        system, user = pipe._generation_prompts(query, best, history,
                                                causal_links, reasoning)
        with plock:
            prompts[query] = {
                "prompt_sha": _sha(system + "\x1f" + user),
                "reasoning_sha": _sha(reasoning.text) if reasoning else "",
            }
        return {"answer": "", "citations": best}

    pipe.generate = generate
    recorder_holder.update(rec=rec, t2=t2, pipe=pipe, prompts=prompts,
                           model=llm.strong)
    return pipe


def summarize_row(row: dict, res: dict, pipe, t2: Tier2Memo,
                  prompt: dict) -> dict:
    from matching import file_regex_match

    per_todo = []
    for tr in res["todo_results"]:
        g = tr["graph"]
        l1 = tr["l1_hits"]
        fused, _ = pipe.vector_agent.fuse(
            {r["filepath"]: r["graph_score"] for r in g["ranked_files"]}, l1)
        prior = [fp for fp, _ in sorted(fused.items(), key=lambda kv: -kv[1])
                 [: pipe.vector_agent.prior_top_k]]
        l1_fps = {h["filepath"] for h in l1}
        per_todo.append({
            "todo": tr["todo"],
            "seeds": [s["concept_id"] for s in g["seeds"]],
            "children": [c["concept_id"] for c in g["reflected_children"]],
            "graph_files": [r["filepath"] for r in g["ranked_files"]],
            "prior": prior,
            "prior_graph_only": sum(1 for fp in prior if fp not in l1_fps),
            "l2": list(t2.l2.get(tr["todo"], [])),
            "kept": [ckey(c) for c in tr["chunks"]],
            "tier2": tr.get("tier2"),
            "stage_ms": {**tr.get("stage_ms", {}),
                         **(g.get("phase_ms") or {})},
        })
    final = [ckey(c) for c in res["citations"]]
    final_files = list(dict.fromkeys(c["id"] for c in res["citations"]))
    gold = _split(row.get("gold_files", ""))
    gold_hit = [gf for gf in gold
                if any(file_regex_match(fp, gf) for fp in final_files)]
    return {
        "id": row["id"], "question": row["question"],
        "question_type": row.get("question_type"),
        "difficulty": row.get("difficulty"),
        "todos": res["todos"], "person_names": res.get("person_names", []),
        "causal_directions": res.get("causal_directions", []),
        "per_todo": per_todo, "final": final,
        "gold_files_hit": len(gold_hit), "n_gold_files": len(gold),
        "prompt_sha": prompt.get("prompt_sha", ""),
        "reasoning_sha": prompt.get("reasoning_sha", ""),
        "total_ms": res.get("total_ms"),
    }


def run_arm(arm: str, rows: list[dict], h: dict, workers: int) -> dict:
    ablate, replay = arm_spec(arm)
    rec: LlmRecorder = h["rec"]
    pipe = h["pipe"]
    rec.start_arm(ablate, replay=replay, record=replay)
    h["t2"].l2.clear()
    h["prompts"].clear()
    out: list[dict | None] = [None] * len(rows)
    errors: list[str] = []
    t0 = time.time()
    done = 0

    def one(i: int):
        row = rows[i]
        res = pipe.run(row["question"], use_langgraph=True)
        return i, summarize_row(row, res, pipe, h["t2"],
                                h["prompts"].get(row["question"], {}))

    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(one, i) for i in range(len(rows))]
        for f in cf.as_completed(futs):
            try:
                i, r = f.result()
                out[i] = r
            except Exception as exc:  # noqa: BLE001
                errors.append(repr(exc))
                logging.exception("question failed in arm %s", arm)
            done += 1
            fresh = sum(v for (s, o), v in rec.counts.items() if o == "fresh")
            print(f"[{arm}] {done}/{len(rows)}  fresh LLM calls {fresh}  "
                  f"({time.time() - t0:.0f}s)", file=sys.stderr, flush=True)
    calls = {s: {o: rec.counts[(s, o)]
                 for o in ("fresh", "replayed", "removed", "failed")
                 if rec.counts[(s, o)]}
             for s in SITE_ORDER}
    latency = {s: {"n": len(v), "mean_s": round(sum(v) / len(v), 1),
                   "mean_prompt_chars": round(
                       sum(rec.prompt_chars[s]) / len(rec.prompt_chars[s]))}
               for s, v in rec.latency.items() if v}
    result = {
        "arm": arm, "removed": list(ablate), "replay": replay,
        "model": h["model"], "n": len(rows),
        "elapsed_s": round(time.time() - t0, 1),
        "calls": {s: c for s, c in calls.items() if c},
        "latency": latency, "errors": errors,
        "rows": [r for r in out if r is not None],
    }
    (OUT_DIR / f"{arm}.json").write_text(
        json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    return result


# --------------------------------------------------------------------------- #
# Comparison against the reference arm
# --------------------------------------------------------------------------- #
def jaccard(a, b) -> float:
    a, b = set(a), set(b)
    return 1.0 if not a and not b else len(a & b) / len(a | b)


def compare(ref: dict, arm: dict) -> dict:
    refs = {r["id"]: r for r in ref["rows"]}
    rows = [r for r in arm["rows"] if r["id"] in refs]
    agg: dict[str, list] = defaultdict(list)
    changed = []
    for r in rows:
        f = refs[r["id"]]
        agg["todos_same"].append(r["todos"] == f["todos"])
        if r["todos"] == f["todos"]:
            for a, b in zip(r["per_todo"], f["per_todo"]):
                agg["seeds_same"].append(set(a["seeds"]) == set(b["seeds"]))
                agg["children_j"].append(jaccard(a["children"], b["children"]))
                agg["graph_files_j"].append(
                    jaccard(a["graph_files"], b["graph_files"]))
                agg["prior_same"].append(set(a["prior"]) == set(b["prior"]))
                agg["prior_j"].append(jaccard(a["prior"], b["prior"]))
                agg["l2_same"].append(a["l2"] == b["l2"])
                agg["kept_same"].append(a["kept"] == b["kept"])
        same_list = r["final"] == f["final"]
        same_set = set(r["final"]) == set(f["final"])
        agg["final_same"].append(same_list)
        agg["final_set_same"].append(same_set)
        agg["final_j"].append(jaccard(r["final"], f["final"]))
        agg["prompt_same"].append(r["prompt_sha"] == f["prompt_sha"])
        agg["gold_arm"].append(r["gold_files_hit"])
        agg["gold_ref"].append(f["gold_files_hit"])
        if not same_list:
            changed.append({
                "id": r["id"], "set_same": same_set,
                "jaccard": round(jaccard(r["final"], f["final"]), 3),
                "added": len(set(r["final"]) - set(f["final"])),
                "dropped": len(set(f["final"]) - set(r["final"])),
                "gold_delta": r["gold_files_hit"] - f["gold_files_hit"],
            })

    def rate(k):
        v = agg.get(k) or []
        return f"{sum(v)}/{len(v)}" if v else "—"

    def mean(k):
        v = agg.get(k) or []
        return round(sum(v) / len(v), 3) if v else None

    return {
        "n": len(rows),
        "todos_same": rate("todos_same"),
        "seeds_same": rate("seeds_same"),
        "children_jaccard": mean("children_j"),
        "graph_files_jaccard": mean("graph_files_j"),
        "prior_same": rate("prior_same"),
        "prior_jaccard": mean("prior_j"),
        "l2_same": rate("l2_same"),
        "kept_same": rate("kept_same"),
        "final_same": rate("final_same"),
        "final_set_same": rate("final_set_same"),
        "final_jaccard": mean("final_j"),
        "final_jaccard_min": round(min(agg["final_j"]), 3)
        if agg["final_j"] else None,
        "generator_prompt_same": rate("prompt_same"),
        "gold_files_hit": [sum(agg["gold_arm"]), sum(agg["gold_ref"])],
        "changed_questions": changed,
    }


def report(arms: list[str]) -> dict:
    loaded = {}
    for arm in arms:
        p = OUT_DIR / f"{arm}.json"
        if p.exists():
            loaded[arm] = json.loads(p.read_text(encoding="utf-8"))
    ref_name = REFERENCE if REFERENCE in loaded else "full"
    if ref_name not in loaded:
        print("no reference arm saved yet")
        return {}
    ref = loaded[ref_name]
    lat = (loaded.get("full") or ref)["latency"]
    summary = {"reference": ref_name, "model": ref.get("model"),
               "latency_full": lat, "arms": {}}
    hdr = ("| arm | removed calls | TODOs same | seeds same | prior same | "
           "L2 same | final list same | final set same | final Jaccard (min) "
           "| Generator prompt same | gold files (arm/ref) |")
    print(hdr)
    print("|" + "|".join(["---"] * (hdr.count("|") - 1)) + "|")
    for arm, data in loaded.items():
        if arm == ref_name:
            continue
        c = compare(ref, data)
        removed = sum(v.get("removed", 0) for v in data["calls"].values())
        failed = sum(v.get("failed", 0) for v in data["calls"].values())
        c.update(removed_calls=removed, failed_calls=failed,
                 calls=data["calls"], errors=len(data.get("errors", [])))
        summary["arms"][arm] = c
        print(f"| {arm} | {removed} | {c['todos_same']} | {c['seeds_same']} "
              f"| {c['prior_same']} | {c['l2_same']} | {c['final_same']} | "
              f"{c['final_set_same']} | {c['final_jaccard']} "
              f"({c['final_jaccard_min']}) | {c['generator_prompt_same']} | "
              f"{c['gold_files_hit'][0]}/{c['gold_files_hit'][1]} |"
              + (f" ⚠ {failed} failed calls" if failed else ""))
    ref_calls = {s: sum(v.values()) - v.get("removed", 0)
                 for s, v in (loaded.get("full") or ref)["calls"].items()}
    summary["reference_calls"] = ref_calls
    print(f"\nLLM calls per site, full pipeline ({ref['n']} questions):",
          json.dumps(ref_calls))
    print("Mean latency per fresh call (full arm):",
          json.dumps({s: v["mean_s"] for s, v in lat.items()}))
    (OUT_DIR / "summary.json").write_text(
        json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    return summary


def _all_arms(extra: list[str]) -> list[str]:
    """Every named arm, then the custom ``no:`` arms (saved ones only are
    reported)."""
    custom = sorted(p.stem for p in OUT_DIR.glob("no:*.json"))
    return list(dict.fromkeys([*DEFAULT_ARMS, *extra, *custom]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=DEFAULT_ARMS)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    for a in args.arms:
        arm_spec(a)
    if args.report:
        report(_all_arms(args.arms))
        return

    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    from v6_data import load_v6

    rows = load_v6("all")
    if args.limit:
        rows = rows[: args.limit]
    arms = list(args.arms)
    # the reference is rebuilt in-process first: it refills the Tier-2 and
    # Layer-2 memos the ablation arms replay (cheap once full is recorded)
    if any(a not in ("full", "replay", "fresh") for a in arms) \
            and "replay" not in arms:
        arms.insert(0, "replay")
    h: dict = {}
    build(h)
    for arm in arms:
        res = run_arm(arm, rows, h, args.workers)
        failed = sum(v.get("failed", 0) for v in res["calls"].values())
        print(f"[{arm}] done in {res['elapsed_s']}s — calls "
              f"{json.dumps(res['calls'])}"
              + (f"  ⚠ {failed} failed" if failed else ""), flush=True)
    report(_all_arms(args.arms))


if __name__ == "__main__":
    main()

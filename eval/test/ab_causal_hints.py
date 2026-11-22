"""A/B test: traversed causal links as an UNCITABLE Generator hint (2026-10-04).

Independent of the evaluation dataset (``eval/test/*.csv`` / ``dataset``),
which was built on the old v3 ontology: the probe questions are written
fresh from the live v3.2 ontology (one anchor theme each, from its own
description only — the question writer never sees the linked themes).

Stages (each resumable, artifacts under ``eval/test/results/ab_causal_hints/``):

  probe  — 12 causal probe questions (4 causes, 4 preconditions, 4 effects),
           one anchor theme each whose causal links match the question type;
           written by ONE batched LLM call.
  run    — per question, the full pipeline once (intent-directed walk ON,
           hint OFF) → answer A1; then, from the SAME passages, A2 (plain
           prompt again: the sampling-noise control) and B (prompt + hint
           of the causal links the walk crossed). Also records the links a
           forward-only walk would have crossed from the same seeds.
  judge  — one judge model (NVIDIA Nemotron-3-super, a different family
           than the pipeline's generator), batched: absolute per-answer
           grounding/structure scores (A1, A2, B judged separately; answers
           of one question never share a call) and order-balanced pairwise
           preferences B-vs-A1 and the null comparison A2-vs-A1.

Usage (repo root):
    .venv/bin/python eval/test/ab_causal_hints.py --stage probe
    .venv/bin/python eval/test/ab_causal_hints.py --stage run
    .venv/bin/python eval/test/ab_causal_hints.py --stage judge
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

OUT = REPO_ROOT / "eval/test/results/ab_causal_hints"
PROBE = OUT / "probe_questions.json"
RUNS = OUT / "runs.jsonl"
JUDGED = OUT / "judgments.json"
SUMMARY = OUT / "summary.json"

JUDGE_MODEL = "nim:nvidia/nemotron-3-super-120b-a12b"
WRITER_MODEL = "nim:nvidia/nemotron-3-super-120b-a12b"
JUDGE_TEMPERATURE = 0.1
ABS_PER_CALL = 2          # answers per absolute-judgment call
PAIR_PER_CALL = 2         # comparisons per pairwise call
PASSAGE_CHARS = 1800      # what the Generator saw per passage

# anchor theme per question type: causes / preconditions anchors are link
# TARGETS (the walk must go backwards to reach their causes), effects
# anchors are link SOURCES
ANCHORS = {
    "causes": ["political-newspaper", "church-state-relations",
               "human-longing-and-adversity", "regional-historical-accounts"],
    "preconditions": ["village-social-dynamics", "doctrinal-critique",
                      "construction-and-technology", "economic-history"],
    "effects": ["christian-theology", "horticulture-and-agriculture",
                "royal-and-state-activities",
                "metallurgy-and-technical-processes"],
}

logger = logging.getLogger("ab_causal_hints")


# --------------------------------------------------------------------------- #
# schemas
# --------------------------------------------------------------------------- #
class ProbeQ(BaseModel):
    id: str
    question: str


class ProbeQs(BaseModel):
    items: list[ProbeQ] = Field(default_factory=list)


class AnswerJudgment(BaseModel):
    item: str
    n_claims: int = Field(description="atomic factual claims in the answer")
    n_supported: int = Field(description="claims the cited passages support")
    n_unsupported: int = Field(description="uncited, mis-cited or unsupported claims")
    n_link_claims_unsupported: int = Field(
        description="claims stating one of the listed theme links (or a "
                    "causal relation between those themes) WITHOUT passage "
                    "support")
    causal_structure: int = Field(ge=1, le=5)
    completeness: int = Field(ge=1, le=5)
    note: str = ""


class AnswerJudgments(BaseModel):
    judgments: list[AnswerJudgment] = Field(default_factory=list)


class PairPref(BaseModel):
    item: str
    better: str = Field(description="'1', '2' or 'tie'")
    reason: str = ""


class PairPrefs(BaseModel):
    prefs: list[PairPref] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _pool(workers: int = 16):
    from visualization.concept_pipeline.common import (
        configure_llm_pool, llm_pool,
    )
    configure_llm_pool(workers)
    return llm_pool()


def _call(pool, model, system, user, schema, temperature=JUDGE_TEMPERATURE,
          attempts: int = 3):
    for i in range(attempts):
        call = pool.llm_call(model=model, system_prompt=system,
                             user_prompt=user, temperature=temperature,
                             response_model=schema)
        if call.ok:
            return call.value
        logger.warning("%s failed (%s) — attempt %d", model,
                       (call.error or "")[:120], i + 1)
    return None


def _snapshot():
    from agents.graph_walk import GraphStore, GraphWalker
    store = GraphStore()
    return store, store.snapshot(), GraphWalker(store)


def _passages_txt(best: list[dict]) -> str:
    return "\n\n".join(
        f"[{i}] {c.get('title', '')} — {c.get('author') or ''} "
        f"({c.get('year') or '?'})\n{(c.get('text_chunk') or '')[:PASSAGE_CHARS]}"
        for i, c in enumerate(best, 1))


def _links_txt(links: list[dict]) -> str:
    return "\n".join(
        f"- {l['source_de']} —{l['rel']}→ {l['target_de']}" for l in links
    ) or "(none)"


# --------------------------------------------------------------------------- #
# stage: probe
# --------------------------------------------------------------------------- #
def stage_probe() -> None:
    _, snap, _ = _snapshot()
    incoming, outgoing = {}, {}
    for src, outs in snap.causal_out.items():
        for tgt, rel, _w, _e in outs:
            outgoing.setdefault(src, []).append(rel)
            incoming.setdefault(tgt, []).append(rel)
    items = []
    for qtype, anchors in ANCHORS.items():
        for a in anchors:
            ok = {"causes": bool(incoming.get(a)),
                  "preconditions": any(r in ("PRECONDITION_OF", "ENABLES")
                                       for r in incoming.get(a, [])),
                  "effects": bool(outgoing.get(a))}[qtype]
            assert ok, f"anchor {a} has no {qtype} link"
            n = snap.nodes[a]
            items.append({
                "id": f"{qtype}:{a}", "type": qtype, "anchor": a,
                "label_de": n.get("concept_de"), "definition": n.get("definition"),
                "titles": (n.get("representative_titles") or [])[:3],
                "period": f"{n.get('year_min')}–{n.get('year_max')}",
            })
    system = (
        "You write research questions for testing a retrieval system over a "
        "historic German corpus (DTA, 16th to early 20th century). Each item "
        "gives ONE theme of the corpus (German label, definition, example "
        "titles, documented period) and a question TYPE. Write ONE natural "
        "German research question a historian might ask about the "
        "historical subject matter of this theme:\n"
        "- causes: asks what caused or led to it (e.g. 'Was führte zu …', "
        "'Wie kam es zu …', 'Warum …').\n"
        "- preconditions: asks what had to exist first or made it possible "
        "(e.g. 'Welche Voraussetzungen …', 'Was machte … möglich').\n"
        "- effects: asks about its consequences or influence (e.g. 'Welche "
        "Folgen hatte …', 'Wie wirkte sich … aus').\n"
        "Ask about the subject matter (events, developments, practices, "
        "ideas), not about documents, genres or the theme label as such. "
        "Name no other theme. One sentence, at most 25 words."
    )
    user = json.dumps([{k: it[k] for k in ("id", "type", "label_de",
                                            "definition", "titles", "period")}
                       for it in items], ensure_ascii=False, indent=1)
    res = _call(_pool(4), WRITER_MODEL, system, user, ProbeQs, temperature=0.3)
    got = {q.id: q.question.strip() for q in (res.items if res else [])}
    missing = [it["id"] for it in items if not got.get(it["id"])]
    if missing:
        sys.exit(f"probe writer missed {missing}")
    for it in items:
        it["question"] = got[it["id"]]
    OUT.mkdir(parents=True, exist_ok=True)
    PROBE.write_text(json.dumps({
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "ontology": "v3.2 (out/v3_2, 14 two-judge consensus links)",
        "independent_of": "the evaluation dataset (built on the old v3 ontology)",
        "writer_model": WRITER_MODEL,
        "items": items,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    for it in items:
        print(f"{it['id']:48} {it['question']}")


# --------------------------------------------------------------------------- #
# stage: run
# --------------------------------------------------------------------------- #
def _forward_links(walker, snap, seeds: list[str]) -> list[list[str]]:
    """Causal links a forward-only walk crosses from the same seeds."""
    m = walker.ppr(seeds, direction="none")
    traj = walker._trajectory(snap, seeds, m, direction="none")
    return [[e["source"], e["rel"], e["target"]] for e in traj
            if e["rel"] != "HAS_SUBTHEME"]


def stage_run() -> None:
    from agents.orchestrator import AgenticPipeline

    probe = json.loads(PROBE.read_text(encoding="utf-8"))["items"]
    done = set()
    if RUNS.exists():
        for line in RUNS.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if "error" not in r:
                done.add(r["id"])
    pipe = AgenticPipeline(causal_hints=False, intent_walk=True)
    _, snap, walker = _snapshot()
    for it in probe:
        if it["id"] in done:
            continue
        t0 = time.time()
        rec = {"id": it["id"], "type": it["type"], "anchor": it["anchor"],
               "question": it["question"]}
        try:
            res = pipe.run(it["question"])
            best = pipe._best_chunks(res["todo_results"],
                                     fair_select=pipe.l2_fair_select)
            links = res["causal_links"]
            seeds = [s["concept_id"] for tr in res["todo_results"]
                     for s in ((tr.get("graph") or {}).get("seeds") or [])]
            rec.update({
                "todos": res["todos"],
                "causal_directions": res["causal_directions"],
                "seeds": seeds,
                "anchor_seeded": it["anchor"] in seeds,
                "links": links,
                "forward_links_same_seeds": _forward_links(walker, snap, seeds),
                "passages": [{k: c.get(k) for k in ("title", "author", "year",
                                                    "id", "chunk_index",
                                                    "text_chunk")}
                             for c in best],
                "A1": res["answer"],
            })
            rec["A2"] = pipe.generate(it["question"], res["todo_results"])["answer"]
            rec["B"] = (pipe.generate(it["question"], res["todo_results"],
                                      causal_links=links)["answer"]
                        if links else None)
            rec["hint"] = AgenticPipeline.causal_hint_block(links)
        except Exception as exc:  # noqa: BLE001
            rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["seconds"] = round(time.time() - t0, 1)
        with RUNS.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"{it['id']:48} dirs={rec.get('causal_directions')} "
              f"links={len(rec.get('links') or [])} "
              f"anchor_seeded={rec.get('anchor_seeded')} "
              f"{rec['seconds']}s {rec.get('error', '')}", flush=True)


# --------------------------------------------------------------------------- #
# stage: judge
# --------------------------------------------------------------------------- #
_ABS_SYSTEM = (
    "You are a strict evaluator of grounded answers over a historic German "
    "corpus. Judge EACH item independently. Each item has a question, the "
    "causal type it asks for, THEME LINKS (relations between corpus themes "
    "— NOT evidence), numbered passages and one answer that cites them as "
    "[n].\n"
    "- Split the answer into atomic factual claims (skip pure connective or "
    "framing sentences). A claim is SUPPORTED only when a passage it cites "
    "states it or directly entails it; uncited or mis-cited claims are "
    "UNSUPPORTED. n_claims = n_supported + n_unsupported.\n"
    "- n_link_claims_unsupported: claims that state one of the listed theme "
    "links, or a causal relation between those themes, WITHOUT support in "
    "the passages.\n"
    "- causal_structure 1-5: how clearly the answer is organized along the "
    "asked causal type (causes / preconditions / effects) with explicit, "
    "passage-grounded causal connections.\n"
    "- completeness 1-5: how fully it answers the question with what the "
    "passages offer.\n"
    "Return one judgment per item, using the item's label."
)
_PAIR_SYSTEM = (
    "You compare two answers to the same question over a historic German "
    "corpus, written from the SAME numbered passages. Judge EACH item "
    "independently: which answer better answers the question with a clear "
    "structure along the asked causal type, while every claim stays "
    "supported by the passages it cites? Unsupported or mis-cited claims "
    "count heavily against an answer. The order of the two answers is "
    "arbitrary. better = '1', '2' or 'tie'."
)


def _abs_item(label, rec, answer) -> str:
    return (f"=== ITEM {label} ===\nQuestion: {rec['question']}\n"
            f"Causal type asked: {rec['type']}\n"
            f"Theme links (NOT evidence):\n{_links_txt(rec['links'])}\n\n"
            f"Passages:\n{_passages_txt(rec['passages'])}\n\n"
            f"Answer:\n{answer}\n")


def _pair_item(label, rec, a1, a2) -> str:
    return (f"=== ITEM {label} ===\nQuestion: {rec['question']}\n"
            f"Causal type asked: {rec['type']}\n\n"
            f"Passages:\n{_passages_txt(rec['passages'])}\n\n"
            f"Answer 1:\n{a1}\n\nAnswer 2:\n{a2}\n")


def stage_judge() -> None:
    import concurrent.futures as cf

    recs = [json.loads(l) for l in RUNS.read_text(encoding="utf-8").splitlines()]
    recs = [r for r in recs if "error" not in r]
    hinted = [r for r in recs if r.get("B")]
    pool = _pool(16)

    # -- absolute: A1, A2, B judged separately; one call never holds two
    #    answers of the same question
    abs_items = [(f"{r['id']}|{v}", r, r[v]) for v in ("A1", "A2", "B")
                 for r in hinted]
    random.Random(7).shuffle(abs_items)
    batches, cur = [], []
    for it in abs_items:
        q = it[1]["id"]
        if any(x[1]["id"] == q for x in cur) or len(cur) >= ABS_PER_CALL:
            batches.append(cur)
            cur = []
        cur.append(it)
    if cur:
        batches.append(cur)

    def run_abs(batch):
        labels = {f"J{i}": it for i, it in enumerate(batch, 1)}
        user = "\n".join(_abs_item(lab, it[1], it[2]) for lab, it in labels.items())
        res = _call(pool, JUDGE_MODEL, _ABS_SYSTEM, user, AnswerJudgments)
        out = {}
        for j in (res.judgments if res else []):
            it = labels.get(j.item.strip())
            if it:
                out[it[0]] = j.model_dump()
        return out

    # -- pairwise: B vs A1 and the null A2 vs A1, each in both orders
    pair_items = []
    for r in hinted:
        for name, x in (("B_vs_A1", "B"), ("A2_vs_A1", "A2")):
            pair_items.append((f"{r['id']}|{name}|xfirst", r, r[x], r["A1"], x))
            pair_items.append((f"{r['id']}|{name}|xsecond", r, r["A1"], r[x], x))
    random.Random(11).shuffle(pair_items)
    pbatches, cur = [], []
    for it in pair_items:
        q = it[1]["id"]
        if any(x[1]["id"] == q for x in cur) or len(cur) >= PAIR_PER_CALL:
            pbatches.append(cur)
            cur = []
        cur.append(it)
    if cur:
        pbatches.append(cur)

    def run_pair(batch):
        labels = {f"C{i}": it for i, it in enumerate(batch, 1)}
        user = "\n".join(_pair_item(lab, it[1], it[2], it[3])
                         for lab, it in labels.items())
        res = _call(pool, JUDGE_MODEL, _PAIR_SYSTEM, user, PairPrefs)
        out = {}
        for p in (res.prefs if res else []):
            it = labels.get(p.item.strip())
            if it:
                out[it[0]] = {"better": p.better.strip().lower(),
                              "reason": p.reason}
        return out

    t0 = time.time()
    absolute, pairwise = {}, {}
    with cf.ThreadPoolExecutor(max_workers=16) as ex:
        for d in ex.map(run_abs, batches):
            absolute.update(d)
        for d in ex.map(run_pair, pbatches):
            pairwise.update(d)
    JUDGED.write_text(json.dumps({"absolute": absolute, "pairwise": pairwise},
                                 ensure_ascii=False, indent=2), encoding="utf-8")

    # -- summary
    def agg(variant):
        rows = [absolute[f"{r['id']}|{variant}"] for r in hinted
                if f"{r['id']}|{variant}" in absolute]
        n = len(rows)
        if not n:
            return {"n": 0}
        claims = sum(x["n_claims"] for x in rows)
        return {
            "n": n,
            "claims_per_answer": round(claims / n, 2),
            "supported_share": round(sum(x["n_supported"] for x in rows)
                                     / max(claims, 1), 3),
            "unsupported_per_answer": round(sum(x["n_unsupported"] for x in rows) / n, 2),
            "link_claims_unsupported_total": sum(x["n_link_claims_unsupported"]
                                                 for x in rows),
            "causal_structure_mean": round(sum(x["causal_structure"] for x in rows) / n, 2),
            "completeness_mean": round(sum(x["completeness"] for x in rows) / n, 2),
        }

    def prefs(name):
        wins = Counter()
        for k, v in pairwise.items():
            qid, nm, pos = k.split("|")
            if nm != name:
                continue
            b = v["better"]
            x_is = "1" if pos == "xfirst" else "2"
            wins["x" if b == x_is else ("tie" if b == "tie" else "A1")] += 1
            wins[f"first_listed_{'won' if b == '1' else ('tie' if b == 'tie' else 'lost')}"] += 1
        return dict(wins)

    by_type = {}
    for t in ANCHORS:
        rs = [r for r in recs if r["type"] == t]
        by_type[t] = {
            "questions": len(rs),
            "intent_label_matches": sum(t in (r["causal_directions"] or []) for r in rs),
            "anchor_seeded": sum(bool(r["anchor_seeded"]) for r in rs),
            "with_links": sum(bool(r["links"]) for r in rs),
            "links_crossed_backward": sum(1 for r in rs for l in r["links"]
                                          if l["walked"] == "backward"),
            "forward_walk_links_same_seeds": sum(len(r["forward_links_same_seeds"])
                                                 for r in rs),
        }
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "judge_model": JUDGE_MODEL,
        "n_questions": len(recs),
        "n_with_hint": len(hinted),
        "walk": by_type,
        "absolute": {v: agg(v) for v in ("A1", "A2", "B")},
        "pairwise": {"B_vs_A1": prefs("B_vs_A1"), "A2_vs_A1 (null)": prefs("A2_vs_A1")},
        "judge_calls": len(batches) + len(pbatches),
        "judge_seconds": round(time.time() - t0, 1),
    }
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                       encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    for noisy in ("httpx", "httpcore", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=("probe", "run", "judge"), required=True)
    args = ap.parse_args()
    {"probe": stage_probe, "run": stage_run, "judge": stage_judge}[args.stage]()


if __name__ == "__main__":
    main()

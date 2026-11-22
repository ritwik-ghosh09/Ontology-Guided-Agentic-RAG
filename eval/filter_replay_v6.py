"""Replay the retrieval pipeline's hard filters on the v6 eval sets.

For every item the two deterministic Tier-1 gates of the Graph_Retriever
(agents/graph_retriever_agent.py) are run exactly as the pipeline runs them,
against the item's gold seeds (parents) and gold children:

- **S0 decade gate** — ``extract_decades(question)`` → decade buckets; a node
  passes when its ``decades`` property intersects them (``_decades_intersect``).
  The catalog / nomination gate checks the parents, the post-walk mass gate
  checks parents and children.
- **S0b author gate** — the person names the Orchestrator's LLM would extract
  gate parents family-wise (``_family_author_match``) and children node-wise
  (``_node_author_match``: ``top_authors``, then ``persons``). Names come
  from ``--names`` (JSON {item id: [names]}) when given, else from the row's
  ``person_names`` (the reviewer's reading of the question, written by the
  builder), else from the gazetteer proxy ``question_persons``.
  The pipeline skips the post-walk author gate only when it would zero EVERY
  positive mass, and falls back to the full catalog only when NO parent
  passes — neither rescues a gold seed while some other family matches.

Pure string math, no LLM. Writes ``eval/_v6_filter_replay.json`` and prints a
summary.

    python eval/filter_replay_v6.py [--nodes PATH] [--sets main diagnostic]
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "eval"))

from agents.graph_retriever_agent import (  # noqa: E402
    _decades_intersect, _family_author_match, _node_author_match,
    extract_decades,
)
from gazetteer_v6 import FAMOUS_PERSONS  # noqa: E402

NODES_JSON = REPO_ROOT / "visualization/concept_pipeline/out/v3_nodes.json"
INDEX_JSON = REPO_ROOT / "eval/_v6_corpus_index.json"
OUT_JSON = REPO_ROOT / "eval/_v6_filter_replay.json"

SETS = {"main": REPO_ROOT / "eval/eval_main_v6.jsonl",
        "diagnostic": REPO_ROOT / "eval/eval_diagnostic_v6.jsonl"}


def load_snapshot(path: Path) -> SimpleNamespace:
    nodes = {n["concept_id"]: n
             for n in json.loads(path.read_text(encoding="utf-8"))["nodes"]}
    for n in nodes.values():
        n.setdefault("granularity", "parent")
    return SimpleNamespace(nodes=nodes,
                           parents=[c for c, n in nodes.items()
                                    if n["granularity"] != "child"])


def _person_patterns() -> list[tuple[str, re.Pattern]]:
    pats = []
    for key, display, _role, _dates, patterns, *_ in FAMOUS_PERSONS:
        pats.append((display, re.compile(
            r"(?<![\wÄÖÜäöüß])(?:" + "|".join(patterns) + r")")))
    if INDEX_JSON.exists():
        from generate_dataset_v6 import _entity_ok   # vetted surnames only
        ents = json.loads(INDEX_JSON.read_text(encoding="utf-8"))["entities"]
        for key, e in ents.items():
            if key.startswith("author:") and _entity_ok(e):
                sur = re.escape(e["display"])
                pats.append((e["display"], re.compile(
                    rf"(?<![\wÄÖÜäöüß]){sur}(?:s|ens|'s)?\b")))
    return pats


_PATS: list | None = None


def question_persons(question: str) -> list[str]:
    """Person names a question explicitly names — the stand-in for the
    Orchestrator LLM's ``person_names`` (gazetteer persons + vetted corpus
    authors, matched on the question text)."""
    global _PATS
    if _PATS is None:
        _PATS = _person_patterns()
    out: list[str] = []
    for display, rx in _PATS:
        if rx.search(question) and display not in out:
            out.append(display)
    return out


def replay_item(snap, row: dict, names: list[str] | None = None) -> dict:
    q = row["question"]
    seeds = [s for s in row["gold_seed_concepts"].split("|") if s]
    children = [c for c in row["gold_child_concepts"].split("|") if c]
    dec = extract_decades(q)
    dl = (dec or {}).get("decades") or []
    names = question_persons(q) if names is None else names

    def dec_ok(cid):
        return _decades_intersect(snap.nodes.get(cid, {}).get("decades"), dl or None)

    # the pipeline drops the author gate when it matches nothing at all
    # (empty catalog → full catalog; post-walk gate that would zero every
    # mass → skipped): a name no node knows is recall-safe
    if names and not any(_family_author_match(snap, p, names)
                         for p in snap.parents):
        names_effective: list[str] = []
    else:
        names_effective = names
    seed_dec = {s: dec_ok(s) for s in seeds}
    child_dec = {c: dec_ok(c) for c in children}
    seed_auth = {s: (_family_author_match(snap, s, names_effective)
                     if names_effective else True)
                 for s in seeds}
    child_auth = {c: (_node_author_match(snap.nodes.get(c), names_effective)
                      if names_effective else True)
                  for c in children}
    # catalog gate: which parents pass both filters (empty → full catalog)
    passing = [p for p in snap.parents
               if _decades_intersect(snap.nodes[p].get("decades"), dl or None)
               and (not names_effective
                    or _family_author_match(snap, p, names_effective))]
    catalog_fallback = not passing
    years = [int(y) for y in row.get("context_years", "").split("|") if y]
    file_dec_hit = [((y // 10) * 10 in dl) if dl else None for y in years]
    seeds_ok = all(seed_dec[s] and seed_auth[s] for s in seeds) or catalog_fallback
    children_ok = all(child_dec[c] and child_auth[c] for c in children)
    return {
        "id": row["id"], "set": row["set"], "question_type": row["question_type"],
        "question": q, "decades": dl, "decade_source": (dec or {}).get("source"),
        "decade_raw": (dec or {}).get("raw"), "names": names,
        "author_gate_active": bool(names_effective),
        "context_years": years, "file_decade_in_filter": file_dec_hit,
        "seed_decade_ok": seed_dec, "child_decade_ok": child_dec,
        "seed_author_ok": seed_auth, "child_author_ok": child_auth,
        "catalog_parents": len(passing), "catalog_fallback": catalog_fallback,
        "gold_seeds_pass": seeds_ok, "gold_children_pass": children_ok,
    }


def summarize(res: list[dict]) -> dict:
    out = {}
    for name, rows in (("all", res),) + tuple(
            (s, [r for r in res if r["set"] == s]) for s in SETS):
        if not rows:
            continue
        timed = [r for r in rows if r["decades"]]
        named = [r for r in rows if r["names"]]
        out[name] = {
            "items": len(rows),
            "time_scoped": len(timed),
            "decade_gate_seeds_pass": sum(all(r["seed_decade_ok"].values()) for r in timed),
            "decade_gate_children_pass": sum(all(r["child_decade_ok"].values()) for r in timed),
            "gold_years_inside_filter": sum(all(x for x in r["file_decade_in_filter"] if x is not None)
                                            for r in timed),
            "person_named": len(named),
            "author_gate_seeds_pass": sum(all(r["seed_author_ok"].values()) for r in named),
            "author_gate_children_pass": sum(all(r["child_author_ok"].values()) for r in named),
            "both_gates_seeds_pass": sum(r["gold_seeds_pass"] for r in rows),
            "both_gates_children_pass": sum(r["gold_children_pass"] for r in rows),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nodes", default=str(NODES_JSON))
    ap.add_argument("--sets", nargs="+", default=list(SETS))
    ap.add_argument("--out", default=str(OUT_JSON))
    ap.add_argument("--names", default="",
                    help="JSON {item id: [person names]} overriding the rows")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    snap = load_snapshot(Path(a.nodes))
    names = {}
    if a.names and Path(a.names).exists():
        names = json.loads(Path(a.names).read_text(encoding="utf-8"))
    res = []
    for s in a.sets:
        for line in SETS[s].open(encoding="utf-8"):
            row = json.loads(line)
            nm = names.get(row["id"])
            if nm is None and "person_names" in row:
                nm = [x for x in row["person_names"].split("|") if x]
            res.append(replay_item(snap, row, nm))
    summ = summarize(res)
    Path(a.out).write_text(json.dumps({"nodes": a.nodes, "summary": summ,
                                       "items": res}, ensure_ascii=False, indent=1),
                           encoding="utf-8")
    print(json.dumps(summ, indent=1))
    if a.verbose:
        for r in res:
            bad = [k for k, v in {**r["seed_decade_ok"], **r["child_decade_ok"]}.items() if not v]
            bada = [k for k, v in {**r["seed_author_ok"], **r["child_author_ok"]}.items() if not v]
            if bad or bada:
                print(f"\n{r['id']} [{r['question_type']}] years={r['context_years']} "
                      f"dec={r['decades']} ({r['decade_raw']}) names={r['names']}")
                if bad:
                    print("  decade-fail:", bad)
                if bada:
                    print("  author-fail:", bada)


if __name__ == "__main__":
    main()

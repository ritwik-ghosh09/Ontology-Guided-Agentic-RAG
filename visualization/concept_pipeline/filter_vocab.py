"""Stage C10 (v3.4, 2026-10-15): author-gate vocabulary (``filter_vocab.py``).

The Graph_Retriever's S0b author gate reads ``top_authors`` (the top-10
authors of a node's member documents). A question naming a person therefore
only reaches families with documents BY that person, never documents ABOUT
him: a sermon of 1650 and a newspaper of 1850 that both discuss Luther are
cut off by a "Luther" query, and so is any member document whose author is
not among the node's ten most frequent ones (Evaluation.md §V6.14 — 27 of 45
person-named v6 main questions lost a gold seed at this gate).

This stage adds ``persons`` / ``person_counts`` to every node (parents and
children), computed without any LLM from the corpus entity index of the v6
dataset builder (``eval/_v6_corpus_index.json``; persons from
``eval/gazetteer_v6.py`` plus the vetted corpus-author surnames): every author
of a member document (the full list, not the top 10) plus every indexed person
mentioned in a member document (a mention only counts in a document written
after the person's 15th year), ordered by member-document count.

The gate matches ``top_authors`` first and ``persons`` second
(``_node_author_match`` in agents/graph_retriever_agent.py), so the alignment
only widens it: every node that passed before still passes.

The decade gate is left as is: it takes the union of every period a query
names, so documents any number of years apart all pass when the question
names their years (Evaluation.md §V6.14).

    python -m visualization.concept_pipeline.filter_vocab [--dry-run]

Input:  ``out/v3_nodes.json``, ``eval/_v6_corpus_index.json``
Output: ``out/v3_nodes.json`` (properties added in place)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter

from .common import OUT_DIR, REPO_ROOT

logger = logging.getLogger("filter_vocab")

INDEX_JSON = REPO_ROOT / "eval/_v6_corpus_index.json"
NODES_NAME = "v3_nodes.json"


def _entity_ok(e: dict) -> bool:
    sys.path.insert(0, str(REPO_ROOT / "eval"))
    from generate_dataset_v6 import _entity_ok as ok  # vetted surnames only
    return ok(e)


def _entity_min_year(e: dict) -> int | None:
    sys.path.insert(0, str(REPO_ROOT / "eval"))
    from generate_dataset_v6 import _entity_min_year as my
    return my(e)


def build(nodes: list[dict], index: dict) -> dict[str, dict]:
    docs = index["docs"]
    ents = index["entities"]
    persons = {k: e for k, e in ents.items()
               if e["kind"] == "person" and _entity_ok(e)}

    # file -> mentioned person displays
    file_persons: dict[str, set[str]] = {}
    for k, e in persons.items():
        my = _entity_min_year(e)
        for fp in e["docs"]:
            y = (docs.get(fp) or {}).get("year")
            if my is not None and isinstance(y, int) and y < my:
                continue   # a document cannot mention someone not yet active
            file_persons.setdefault(fp, set()).add(e["display"])

    out: dict[str, dict] = {}
    for n in nodes:
        pc: Counter = Counter()
        for fp in n.get("member_filepaths") or []:
            names = set(file_persons.get(fp, set()))
            author = ((docs.get(fp) or {}).get("author") or "").strip()
            if author:
                names.add(author)
            pc.update(names)
        p_sorted = sorted(pc.items(), key=lambda kv: (-kv[1], kv[0]))
        out[n["concept_id"]] = {
            "persons": [p for p, _ in p_sorted],
            "person_counts": [c for _, c in p_sorted],
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true",
                    help="report only; do not rewrite out/v3_nodes.json")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if not INDEX_JSON.exists():
        sys.exit(f"ERROR: entity index missing: {INDEX_JSON} "
                 "(build it with: python eval/generate_dataset_v6.py --index)")
    path = OUT_DIR / NODES_NAME
    payload = json.loads(path.read_text(encoding="utf-8"))
    index = json.loads(INDEX_JSON.read_text(encoding="utf-8"))
    vocab = build(payload["nodes"], index)

    for n in payload["nodes"]:
        n.update(vocab[n["concept_id"]])
    np_ = [len(vocab[n["concept_id"]]["persons"]) for n in payload["nodes"]]
    logger.info("persons per node: min %d, median %d, max %d",
                min(np_), sorted(np_)[len(np_) // 2], max(np_))
    # provenance is folded into every Neo4j node: primitives only
    prov = payload.setdefault("provenance", {})
    prov.pop("filter_vocab", None)
    prov["filter_vocab_stage"] = "C10 filter_vocab (v3.4)"
    prov["filter_vocab_index"] = str(INDEX_JSON.relative_to(REPO_ROOT))
    prov["filter_vocab_index_built"] = index.get("built")
    if a.dry_run:
        return
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    logger.info("wrote %s", path)


if __name__ == "__main__":
    main()

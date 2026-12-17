"""Stage C10: vocabulary for the author filter.

Adds persons / person_counts to every node: the authors of its
documents and the persons they mention, so a question about a
person also finds documents about that person. No LLM is used.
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

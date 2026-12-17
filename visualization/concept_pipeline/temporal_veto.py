"""Stage 12: temporal veto.

Drops a link A -> B when theme B appears earlier in the corpus
than theme A (year_min). Links with missing years are kept.
"""

from __future__ import annotations

import argparse
import logging
from collections import Counter
from datetime import datetime, timezone

from .common import OUT_DIR, read_json, write_json

logger = logging.getLogger("temporal_veto")

PIPELINE_VERSION = "2.0"


def _load_rearbitrated() -> list[dict]:
    """Stage 11b recovered links ([] if the file is missing)."""
    p = OUT_DIR / "rearbitration.json"
    if not p.exists():
        return []
    try:
        return read_json("rearbitration.json").get("recovered_edges", [])
    except SystemExit:
        raise


def temporal_check(y_src, y_tgt) -> str:
    """Veto when the effect theme appears before
    the cause theme; missing years are not vetoed."""
    if y_src is None or y_tgt is None:
        return "na"
    return "vetoed" if y_tgt < y_src else "passed"


def run() -> dict:
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    arb = read_json("arbitration_raw.json")
    nodes = {n["concept_id"]: n for n in read_json("meta_theme_nodes.json")["nodes"]}
    edges = list(arb.get("edges", []))

    # -- merge the Stage 11b links --
    existing = {(e["source"], e["target"]) for e in edges}
    rearb = [r for r in _load_rearbitrated()
             if (r["source"], r["target"]) not in existing]
    n_merged = len(rearb)
    if rearb:
        logger.info("merging %d Stage 11b rearbitrated edges", n_merged)
        edges.extend(rearb)

    out_edges: list[dict] = []
    vetoed: list[dict] = []
    outcomes = Counter()
    for e in edges:
        src, tgt = nodes.get(e["source"]), nodes.get(e["target"])
        y_src = src.get("year_min") if src else None
        y_tgt = tgt.get("year_min") if tgt else None
        check = temporal_check(y_src, y_tgt)
        outcomes[check] += 1
        rec = {**e, "temporal_check": check,
               "year_min_source": y_src, "year_min_target": y_tgt}
        if check == "vetoed":
            logger.info("temporal veto: %s (%s) -[%s]-> %s (%s)",
                        e["source"], y_src, e["relation"], e["target"], y_tgt)
            vetoed.append(rec)
        else:
            out_edges.append(rec)

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "pipeline_version": PIPELINE_VERSION,
        "params": {"rule": "veto when year_min(target) < year_min(source)",
                    "margin_years": 0,
                    "rearbitration_merge": True},
        "n_input": len(edges),
        "n_rearbitrated_merged": n_merged,
        "n_vetoed": len(vetoed),
        "n_kept": len(out_edges),
        "outcomes": dict(outcomes),
        "vetoed": vetoed,
        "edges": out_edges,
    }
    path = write_json("temporal_veto.json", payload)
    logger.info("Wrote %s (%d kept, %d vetoed, outcomes %s)",
                path, len(out_edges), len(vetoed), dict(outcomes))
    return payload


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()


if __name__ == "__main__":
    main()

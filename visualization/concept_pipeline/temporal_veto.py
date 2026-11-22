"""Stage 12: temporal-precedence veto (``temporal_veto.py``).

Using the structured ``year_min``/``year_max`` from Stage 9, veto an asserted
edge A -> B when ``year_min(B) < year_min(A)`` — the effect theme is attested
earlier than the cause theme. Missing years on either side give
``temporal_check = "na"`` (no veto). Vetoed edges are dropped before load; the
outcome is stored on every surviving edge.

Phase A amendment (2026-08-30): edges recovered by the Stage 11b
direction-dispute re-arbitration (``out/rearbitration.json``) are merged into
the edge set before the veto. The veto rule itself is UNCHANGED — strict
``year_min`` precedence, margin 0 (user decision 2026-08-30: the median-decade
outlier analysis of the 18 vetoed edges is recorded in Enhanced-Ontology.md
only, not acted on). Stage 11b pre-filters its recoveries with exactly this
rule, so every recovered edge passes by construction; the re-check here is a
belt-and-braces guard that also records the outcome on the edge.

Input:  ``out/arbitration_raw.json`` (Stage 11 edges), ``out/rearbitration.json``
        (optional, Stage 11b), ``out/meta_theme_nodes.json``
Output: ``out/temporal_veto.json``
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
    """Stage 11b recovered edges (empty list when the artifact is absent —
    the stage stays optional so the chain works pre-Phase A)."""
    p = OUT_DIR / "rearbitration.json"
    if not p.exists():
        return []
    try:
        return read_json("rearbitration.json").get("recovered_edges", [])
    except SystemExit:
        raise


def temporal_check(y_src, y_tgt) -> str:
    """Strict precedence rule (margin 0): veto when the effect theme is
    attested before the cause theme; missing years are not vetoed."""
    if y_src is None or y_tgt is None:
        return "na"
    return "vetoed" if y_tgt < y_src else "passed"


def run() -> dict:
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    arb = read_json("arbitration_raw.json")
    nodes = {n["concept_id"]: n for n in read_json("meta_theme_nodes.json")["nodes"]}
    edges = list(arb.get("edges", []))

    # -- Stage 11b merge (Phase A, 2026-08-30) -------------------------------- #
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

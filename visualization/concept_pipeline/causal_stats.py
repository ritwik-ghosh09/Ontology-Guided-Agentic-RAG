"""Stage 13: Granger corroboration on theme-prevalence time series
(``causal_stats.py``).

1. Per-node theme-prevalence series: member counts per decade from the
   structured Stage 9 years (``decades``/``decade_counts``), zero-filled on the
   common corpus decade grid, smoothed with a 2-decade moving average.
2. Granger causality (OLS, ``statsmodels``, lags 1–2 decades) for each
   surviving edge where both series have >= 3 active decades; ``granger_p`` is
   the minimum p over lags in the asserted direction.
3. Policy (documented): corroboration flag, **not** a hard veto — historical
   series are sparse and noisy. ``corroborated = granger_p < 0.05``. An edge
   is dropped only when it fails **both** the LLM agreement gate and Granger
   (p >= 0.10); every edge reaching this stage has already passed the
   agreement gate, so Granger alone never drops an edge here. Pairs with
   insufficient series get ``granger_p = null``.

Input:  ``out/temporal_veto.json`` (Stage 12), ``out/meta_theme_nodes.json``
Output: ``out/granger_report.json``
"""

from __future__ import annotations

import argparse
import logging
from collections import Counter
from datetime import datetime, timezone

import numpy as np

from .common import read_json, write_json

logger = logging.getLogger("causal_stats")

PIPELINE_VERSION = "2.0"
MAXLAG = 2
MIN_ACTIVE_DECADES = 3
P_CORROBORATED = 0.05
P_CONTRADICTORY = 0.10


def _build_series(nodes: list[dict]) -> tuple[dict[str, np.ndarray], list[int],
                                              dict[str, int]]:
    """Zero-filled smoothed decade series per concept on the common grid."""
    all_decades: set[int] = set()
    for n in nodes:
        all_decades.update(n.get("decades", []))
    if not all_decades:
        return {}, [], {}
    grid = list(range(min(all_decades), max(all_decades) + 1, 10))
    pos = {d: i for i, d in enumerate(grid)}

    series: dict[str, np.ndarray] = {}
    active: dict[str, int] = {}
    for n in nodes:
        raw = np.zeros(len(grid), dtype=np.float64)
        for d, c in zip(n.get("decades", []), n.get("decade_counts", [])):
            if d in pos:
                raw[pos[d]] = c
        active[n["concept_id"]] = int((raw > 0).sum())
        # 2-decade moving average: mean of current and previous decade.
        smoothed = raw.copy()
        smoothed[1:] = (raw[1:] + raw[:-1]) / 2.0
        series[n["concept_id"]] = smoothed
    return series, grid, active


def _granger_p(cause: np.ndarray, effect: np.ndarray) -> float | None:
    """Min p over lags 1..MAXLAG that the cause series Granger-causes the
    effect series; None when the fit is degenerate (sparse/constant series)."""
    from statsmodels.tsa.stattools import grangercausalitytests

    if len(effect) <= MAXLAG + 2:
        return None
    if np.ptp(effect) == 0.0 or np.ptp(cause) == 0.0:
        return None
    ps: list[float] = []
    try:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # singular-fit warnings on sparse series
            res = grangercausalitytests(np.column_stack([effect, cause]),
                                        maxlag=MAXLAG)
        for lag in range(1, MAXLAG + 1):
            p = res[lag][0]["ssr_ftest"][1]
            if p is not None and np.isfinite(p):
                ps.append(float(p))
    except Exception:  # noqa: BLE001 — singular fit on sparse series
        return None
    return min(ps) if ps else None


def run() -> dict:
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    veto = read_json("temporal_veto.json")
    edges = veto["edges"]
    nodes = read_json("meta_theme_nodes.json")["nodes"]

    series, grid, active = _build_series(nodes)
    logger.info("decade grid %s..%s (%d points); testing %d edges",
                grid[0] if grid else "-", grid[-1] if grid else "-",
                len(grid), len(edges))

    out_edges: list[dict] = []
    stats = Counter()
    series_meta: dict[str, dict] = {}
    for cid in {e["source"] for e in edges} | {e["target"] for e in edges}:
        series_meta[cid] = {"n_active_decades": active.get(cid, 0)}

    for e in edges:
        s_ok = active.get(e["source"], 0) >= MIN_ACTIVE_DECADES
        t_ok = active.get(e["target"], 0) >= MIN_ACTIVE_DECADES
        p = None
        if s_ok and t_ok and e["source"] in series and e["target"] in series:
            p = _granger_p(series[e["source"]], series[e["target"]])
        corroborated = bool(p is not None and p < P_CORROBORATED)
        if p is None:
            stats["insufficient_series"] += 1
        elif corroborated:
            stats["corroborated"] += 1
        elif p >= P_CONTRADICTORY:
            stats["uncorroborated_p_ge_0.10"] += 1
        else:
            stats["inconclusive"] += 1
        rec = {**e,
               "granger_p": round(p, 6) if p is not None else None,
               "corroborated": corroborated}
        out_edges.append(rec)
        if p is not None:
            logger.info("granger %s -> %s: p=%.4f%s", e["source"], e["target"],
                        p, " (corroborated)" if corroborated else "")

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "pipeline_version": PIPELINE_VERSION,
        "params": {
            "maxlag": MAXLAG,
            "min_active_decades": MIN_ACTIVE_DECADES,
            "smoothing": "2-decade moving average",
            "p_corroborated": P_CORROBORATED,
            "p_contradictory": P_CONTRADICTORY,
            "policy": ("corroboration flag, not a hard veto; an edge is dropped "
                       "only when it fails both the LLM agreement gate and "
                       "Granger (p >= 0.10). All edges here passed the "
                       "agreement gate, so none are dropped by Granger alone."),
        },
        "decade_grid": [grid[0], grid[-1]] if grid else [],
        "n_edges": len(out_edges),
        "stats": dict(stats),
        "series_meta": series_meta,
        "edges": out_edges,
    }
    path = write_json("granger_report.json", payload)
    logger.info("Wrote %s (%d edges; %s)", path, len(out_edges), dict(stats))
    return payload


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()


if __name__ == "__main__":
    main()

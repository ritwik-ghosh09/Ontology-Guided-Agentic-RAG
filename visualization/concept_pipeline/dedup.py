"""Stage 3: serial deduplication before clustering.

Consecutive issues of the same serial (56% of the corpus is newspaper; 62% of
files belong to series with >2 issues) carry near-identical summaries and would
otherwise dominate clusters. This stage:

1. Calibrates ``tau_dup`` from the cosine distribution of known same-series
   pairs (via ``series_id``) vs random pairs in the whitened space — threshold
   at the separation valley between the two modes. If no valley exists (the
   near-duplicate signal of this corpus lives largely inside the top-PC
   template subspace that whitening removes), falls back precision-first to
   ``max(same-series p90, random p99.9)``.
2. Greedy complete-link duplicate grouping at cosine >= ``tau_dup``, seeding
   in descending series-size order so serials collapse first (a point joins a
   group only if similar to *every* member — star grouping would chain
   unrelated documents through the seed). Per group the centroid-nearest
   member becomes the representative; ``weight`` = group size.
3. Writes ``out/dedup_manifest.json``. Stage 4 clusters representatives only;
   duplicate members later inherit their representative's cluster.

Run:
    python -m visualization.concept_pipeline.dedup
"""

from __future__ import annotations

import argparse
import logging
from collections import Counter

import numpy as np

from .common import apply_whitening, load_cache, write_json
from .embedding_space import RANDOM_SEED, random_pair_cosines

logger = logging.getLogger("dedup")

N_RANDOM_PAIRS = 10_000
MAX_PAIRS_PER_SERIES = 200   # cap per-series contribution to keep the mode balanced
HIST_BIN_WIDTH = 0.005
TAU_MAX = 0.995


# --------------------------------------------------------------------------- #
# tau_dup calibration
# --------------------------------------------------------------------------- #
def same_series_cosines(emb: np.ndarray, series: list[str], rng: np.random.Generator) -> np.ndarray:
    """Cosines of known same-series pairs (capped per series for balance)."""
    by_series: dict[str, list[int]] = {}
    for i, s in enumerate(series):
        by_series.setdefault(s, []).append(i)
    sims: list[np.ndarray] = []
    for s, idx in by_series.items():
        if len(idx) < 2:
            continue
        idx = np.asarray(idx)
        pairs = np.array([(a, b) for a in range(len(idx)) for b in range(a + 1, len(idx))])
        if len(pairs) > MAX_PAIRS_PER_SERIES:
            pick = rng.choice(len(pairs), size=MAX_PAIRS_PER_SERIES, replace=False)
            pairs = pairs[pick]
        sims.append(np.einsum("ij,ij->i", emb[idx[pairs[:, 0]]], emb[idx[pairs[:, 1]]]))
    return np.concatenate(sims) if sims else np.zeros(0)


def _hist(values: np.ndarray, grid: np.ndarray, bin_width: float) -> np.ndarray:
    counts, _ = np.histogram(values, bins=np.concatenate([grid, [grid[-1] + bin_width]]))
    total = counts.sum()
    return counts / total if total else counts.astype(np.float64)


def calibrate_tau(same: np.ndarray, random: np.ndarray) -> tuple[float, dict]:
    """Set tau at the separation valley between the random-pair mode and the
    same-series near-duplicate mode.

    The     same-series distribution is typically bimodal (distinct-content issues
    vs near-duplicate issues), so the duplicate mode is anchored at the densest
    same-series region *above* the random-pair p95; the valley is the minimum
    of the combined density between the two modes, searched on a data-adaptive
    grid. Degenerate overlap falls back precision-first to max(same-series p90,
    random p99.9).
    """
    lo = float(min(np.percentile(same, 1), np.percentile(random, 1)))
    hi = float(max(np.percentile(same, 99), np.percentile(random, 99)))
    grid = np.arange(lo, hi, HIST_BIN_WIDTH)
    dens_same = _hist(same, grid, HIST_BIN_WIDTH)
    dens_rand = _hist(random, grid, HIST_BIN_WIDTH)
    mode_rand = float(grid[int(np.argmax(dens_rand))])
    rand_p95 = float(np.percentile(random, 95))

    above = grid >= rand_p95
    if above.any() and dens_same[above].max() > 0:
        mode_same = float(grid[above][int(np.argmax(dens_same[above]))])
    else:
        mode_same = float(np.percentile(same, 75))

    combined = dens_same + dens_rand
    mask = (grid >= min(mode_rand, mode_same)) & (grid <= max(mode_rand, mode_same))
    valley_idx = int(np.argmin(combined[mask])) if mask.any() else -1
    valley_depth_ok = False
    if mask.sum() >= 2:
        valley_density = combined[mask][valley_idx]
        mode_density = min(dens_rand[int(np.argmax(dens_rand))], dens_same[above].max() if above.any() else np.inf)
        valley_depth_ok = valley_density <= 0.5 * mode_density
    separated = mode_same > rand_p95 and valley_depth_ok
    if separated:
        tau = float(grid[mask][valley_idx])
        method = "valley"
    else:
        # Precision-first fallback: keep only the top decile of known
        # same-series similarity (the true near-duplicate tail in whitened theme
        # space), floored at the random-pair p99.9 so random pairs almost
        # never qualify. False merges poison downstream membership; missed
        # merges are absorbed by Stage 4+ (distinct-content issues are not
        # duplicates and legitimately stay separate).
        tau = float(max(np.percentile(same, 90), np.percentile(random, 99.9)))
        method = "fallback(max(same-series p90, random p99.9))"
        logger.warning("No separation valley (same-series mode %.3f vs random p95 %.3f); "
                       "precision-first fallback tau=%.4f", mode_same, rand_p95, tau)
    tau = min(tau, TAU_MAX)
    diag = {
        "method": method,
        "n_same_series_pairs": int(same.size),
        "n_random_pairs": int(random.size),
        "same_series": {f"p{q}": float(np.percentile(same, q)) for q in (5, 25, 50, 75, 95)} | {"mode": mode_same},
        "random": {f"p{q}": float(np.percentile(random, q)) for q in (5, 25, 50, 75, 95)} | {"mode": mode_rand},
        "histogram_grid_start": float(grid[0]) if grid.size else None,
        "histogram_bin_width": HIST_BIN_WIDTH,
        "same_series_density": dens_same.tolist(),
        "random_density": dens_rand.tolist(),
    }
    return tau, diag


# --------------------------------------------------------------------------- #
# Greedy duplicate grouping
# --------------------------------------------------------------------------- #
def group_duplicates(emb_w: np.ndarray, series: list[str], tau: float) -> list[dict]:
    """Greedy complete-link grouping at cosine >= tau, seeded in descending
    series-size order.

    A point joins a group only if its cosine to *every* current member is
    >= tau (star grouping chains unrelated members through the seed — with
    membership inheritance downstream, such false merges poison clusters).
    """
    n = emb_w.shape[0]
    sim = emb_w @ emb_w.T                        # whitened rows are L2-normalized
    series_size = Counter(series)
    order = sorted(range(n), key=lambda i: (-series_size[series[i]], i))
    assigned = np.zeros(n, dtype=bool)
    groups: list[dict] = []
    for seed in order:
        if assigned[seed]:
            continue
        candidates = np.where((sim[seed] >= tau) & ~assigned)[0]
        candidates = candidates[np.argsort(-sim[seed][candidates])]
        members = [int(seed)]
        for c in candidates:
            if c == seed:
                continue
            if sim[c][members].min() >= tau:     # complete-link: similar to all
                members.append(int(c))
        members = np.asarray(members)
        assigned[members] = True
        vecs = emb_w[members]
        centroid = vecs.mean(axis=0)
        centroid = centroid / max(np.linalg.norm(centroid), 1e-12)
        rep_local = int(np.argmax(vecs @ centroid))
        groups.append({
            "seed_index": int(seed),
            "member_indices": members.tolist(),
            "representative_local": rep_local,
            "representative_index": int(members[rep_local]),
            "weight": int(members.size),
        })
    return groups


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def run(variant: str = "description_v2") -> dict:
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    cache = load_cache(variant)
    series = [r.get("series_id", "") for r in cache.rows]
    if not any(series):
        raise SystemExit("ERROR: cache rows carry no series_id; run visualization/description_embedder.py first.")
    emb_w = apply_whitening(cache.emb)
    logger.info("Loaded %d whitened vectors (%d distinct series)", emb_w.shape[0], len(set(series)))

    rng = np.random.default_rng(RANDOM_SEED)
    same = same_series_cosines(emb_w, series, rng)
    random = random_pair_cosines(emb_w, N_RANDOM_PAIRS, seed=RANDOM_SEED)
    tau, diag = calibrate_tau(same, random)
    logger.info("tau_dup=%.4f [%s] (same-series median=%.4f, random median=%.4f)",
                tau, diag["method"], diag["same_series"]["p50"], diag["random"]["p50"])

    groups = group_duplicates(emb_w, series, tau)
    point_ids = cache.point_ids
    series_of = {pid: series[i] for i, pid in enumerate(point_ids)}
    for g in groups:
        g["representative_point_id"] = point_ids[g["representative_index"]]
        g["member_point_ids"] = [point_ids[i] for i in g["member_indices"]]
        g["series_ids"] = sorted({series[i] for i in g["member_indices"]})
        del g["seed_index"], g["member_indices"], g["representative_local"], g["representative_index"]

    dup_groups = [g for g in groups if g["weight"] > 1]
    purity = [
        max(Counter(series_of[pid] for pid in g["member_point_ids"]).values()) / g["weight"]
        for g in dup_groups
    ] if dup_groups else []
    size_hist = Counter(g["weight"] for g in groups)
    payload = {
        "source": variant,
        "corpus_hash": cache.corpus_hash,
        "tau_dup": tau,
        "calibration": diag,
        "n_points": emb_w.shape[0],
        "n_groups": len(groups),
        "n_representatives": len(groups),
        "n_duplicate_groups": len(dup_groups),
        "n_collapsed_points": int(sum(g["weight"] for g in dup_groups)),
        "group_size_histogram": {str(k): v for k, v in sorted(size_hist.items())},
        "mean_series_purity_of_dup_groups": float(np.mean(purity)) if purity else None,
        "groups": sorted(groups, key=lambda g: -g["weight"]),
    }
    path = write_json("dedup_manifest.json", payload)
    logger.info("Groups: %d total (%d duplicate groups collapsing %d points); representatives=%d",
                len(groups), len(dup_groups), payload["n_collapsed_points"], len(groups))
    logger.info("Group size histogram: %s", dict(sorted(size_hist.items())))
    if purity:
        logger.info("Mean series purity of duplicate groups: %.3f", payload["mean_series_purity_of_dup_groups"])
    logger.info("Wrote %s", path)
    return payload


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()


if __name__ == "__main__":
    main()

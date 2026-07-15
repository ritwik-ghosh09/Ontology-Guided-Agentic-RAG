"""Step 1-2: cluster descriptions and gate on coherence.

Step 1 (cluster): reduce the (N, 1024) description embeddings to a dedicated
10-D UMAP clustering space (cosine), then run leaf-mode HDBSCAN. Sweep
``min_cluster_size`` x ``min_samples`` and pick the configuration maximizing
DBCV (``relative_validity_``) subject to a noise ceiling.

Step 2 (coherence gate): for each surviving cluster, compute a coherence score
in the ORIGINAL 1024-D cosine space (mean cosine of members to their L2-normalized
centroid) and keep only clusters above ``COHERENCE_MIN``. Emit, per accepted
cluster, the centroid, coherence stats, and the ``k`` most-central member
``point_id`` values (representatives) for downstream labeling.

Output: ``out/concepts.json`` — a list of concept *candidates* (unlabeled).

Reads ONLY the description cache. No network, no LLM.
"""

from __future__ import annotations

import argparse
import logging

import numpy as np

from .common import load_cache, write_json

logger = logging.getLogger("cluster_concepts")

# UMAP clustering space
UMAP_N_COMPONENTS = 10
UMAP_N_NEIGHBORS = 30
UMAP_MIN_DIST = 0.0
UMAP_METRIC = "cosine"
RANDOM_STATE = 42

# HDBSCAN sweep grid
MIN_CLUSTER_SIZES = (15, 20, 25, 30)
MIN_SAMPLES = (5, 10, 15)
NOISE_CEILING = 0.40         # reject configs leaving > 40% points as noise
REPRESENTATIVES_K = 8        # most-central members kept per cluster
COHERENCE_MIN = 0.35         # mean cosine-to-centroid gate (1024-D space)


def _reduce(emb: np.ndarray) -> np.ndarray:
    """UMAP 1024-D -> 10-D dedicated clustering space (cosine)."""
    import umap

    reducer = umap.UMAP(
        n_components=UMAP_N_COMPONENTS,
        n_neighbors=UMAP_N_NEIGHBORS,
        min_dist=UMAP_MIN_DIST,
        metric=UMAP_METRIC,
        random_state=RANDOM_STATE,
    )
    return reducer.fit_transform(emb).astype(np.float32)


def _best_clustering(reduced: np.ndarray):
    """Sweep HDBSCAN params; return (labels, params, dbcv) maximizing DBCV.

    Selection: highest ``relative_validity_`` among configs whose noise fraction
    is <= NOISE_CEILING and which yield >= 2 clusters. Falls back to the
    least-noisy config if none satisfy the ceiling.
    """
    import hdbscan

    n = reduced.shape[0]
    best = None            # (dbcv, labels, params)
    fallback = None        # (noise_frac, labels, params) — lowest noise seen
    for mcs in MIN_CLUSTER_SIZES:
        for ms in MIN_SAMPLES:
            clusterer = hdbscan.HDBSCAN(
                min_cluster_size=mcs,
                min_samples=ms,
                cluster_selection_method="leaf",
                metric="euclidean",
                prediction_data=True,
                gen_min_span_tree=True,
            )
            labels = clusterer.fit_predict(reduced)
            n_clusters = int(labels.max()) + 1
            noise_frac = float(np.mean(labels == -1))
            params = {"min_cluster_size": mcs, "min_samples": ms}
            logger.info(
                "mcs=%d ms=%d -> clusters=%d noise=%.3f dbcv=%.4f",
                mcs, ms, n_clusters, noise_frac, clusterer.relative_validity_,
            )
            if fallback is None or noise_frac < fallback[0]:
                fallback = (noise_frac, labels, params)
            if n_clusters < 2 or noise_frac > NOISE_CEILING:
                continue
            dbcv = float(clusterer.relative_validity_)
            if best is None or dbcv > best[0]:
                best = (dbcv, labels, params)
    if best is not None:
        return best[1], best[2], best[0]
    logger.warning("No config met noise ceiling %.2f; using least-noisy fallback", NOISE_CEILING)
    return fallback[1], fallback[2], float("nan")


def _cluster_candidates(emb: np.ndarray, labels: np.ndarray, rows: list[dict]) -> list[dict]:
    """Build coherence-gated concept candidates from cluster assignments.

    Coherence is computed in the original 1024-D cosine space. ``emb`` is assumed
    L2-normalized (it is, per the embedder), so cosine == dot product and the
    normalized mean vector is the cosine centroid.
    """
    candidates: list[dict] = []
    for label in range(int(labels.max()) + 1):
        idx = np.where(labels == label)[0]
        if idx.size == 0:
            continue
        members = emb[idx]                         # (m, 1024)
        centroid = members.mean(axis=0)
        norm = np.linalg.norm(centroid)
        if norm == 0.0:
            continue
        centroid = centroid / norm
        sims = members @ centroid                  # (m,) cosine to centroid
        coherence = float(sims.mean())
        if coherence < COHERENCE_MIN:
            logger.info("drop cluster %d (m=%d) coherence=%.3f < %.2f",
                        label, idx.size, coherence, COHERENCE_MIN)
            continue
        order = np.argsort(-sims)                   # most-central first
        rep_local = order[:REPRESENTATIVES_K]
        rep_rows = [rows[int(idx[j])] for j in rep_local]
        candidates.append({
            "cluster_id": int(label),
            "member_count": int(idx.size),
            "coherence_mean": coherence,
            "coherence_min": float(sims.min()),
            "centroid": centroid.astype(np.float32).tolist(),
            "member_point_ids": [rows[int(i)]["point_id"] for i in idx],
            "representative_point_ids": [r["point_id"] for r in rep_rows],
            "representative_snippets": [r["text"][:600] for r in rep_rows],
        })
    return candidates


def run() -> list[dict]:
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    cache = load_cache("description")
    logger.info("Loaded %d description embeddings %s", cache.emb.shape[0], cache.emb.shape)

    reduced = _reduce(cache.emb)
    labels, params, dbcv = _best_clustering(reduced)
    n_clusters = int(labels.max()) + 1
    noise_frac = float(np.mean(labels == -1))
    logger.info("Selected params=%s clusters=%d noise=%.3f dbcv=%.4f",
                params, n_clusters, noise_frac, dbcv)

    candidates = _cluster_candidates(cache.emb, labels, cache.rows)
    logger.info("Coherence-gated candidates: %d (of %d clusters)", len(candidates), n_clusters)

    payload = {
        "source": "description",
        "corpus_hash": cache.corpus_hash,
        "selection": {"params": params, "dbcv": dbcv,
                      "n_clusters": n_clusters, "noise_fraction": noise_frac},
        "concepts": candidates,
    }
    path = write_json("concepts.json", payload)
    logger.info("Wrote %s", path)
    return candidates


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()


if __name__ == "__main__":
    main()

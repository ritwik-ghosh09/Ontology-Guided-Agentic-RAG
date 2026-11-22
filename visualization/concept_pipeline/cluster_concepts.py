"""Stages 4-5: stratified clustering + baseline-relative coherence gate.

Stage 4 (clustering, on deduplicated representatives in whitened space):

* **Primary:** kNN graph (k=30, cosine) -> shared-neighbor Jaccard (SNN) edge
  weights -> Leiden (``RBConfigurationVertexPartition``) with a resolution
  sweep 0.4-2.0 (8 steps), **extended geometrically (x1.6, cap 64) while
  partitions are degenerate** (giant cluster >30% or <20 clusters) — the base
  range alone yields 6 coarse clusters on this dense SNN graph.
  Low-connectivity points (few/weak SNN edges) are excluded as noise.
* **Secondary/fallback:** leaf-HDBSCAN on a 10-D UMAP reduction (the
  UMAP-10D + leaf-HDBSCAN recipe), used automatically when Leiden degenerates
  at every resolution of the extended sweep.
* **Model selection by stability:** 5 bootstrap subsamples (80% of points,
  fixed seeds) per candidate config; partitions are compared to the full-data
  reference on the fixed SNN graph (adjusted Rand). The 0.85 gate is retained
  but **falsified on this corpus (observed ceiling ~0.71)** — when no config
  reaches it, the most stable *sane* config (>=2 clusters, noise <=0.40,
  largest cluster <=30%) is selected instead. Noise ceiling 0.40. All
  diagnostics are logged into the artifact.
* **Stratification repair:** per-parent coverage report; **any** parent with
  clustered coverage <65% gets its still-unassigned points re-clustered
  separately (same procedure, smaller min sizes) and the resulting clusters
  join the candidate pool. (The v2-plan dominance precondition never fired
  for under-covered parents and was dropped; dominance stays as a diagnostic.)

Stage 5 (coherence gate, same module): coherence = mean member cosine to the
L2-normalized centroid in whitened space, computed with all dedup-expanded
members. Bands are data-adaptive percentiles of the cluster coherence
distribution: ``coh >= P40`` accept; ``P15 <= coh < P40`` recursive
sub-clustering (max depth 2) then re-gate children; ``coh < P15`` drop to
noise. Accepted clusters keep k=8 representatives with description snippets.

Output: ``out/concepts.json`` (v2). Reads the v2 cache + dedup manifest +
space baseline. No network, no LLM.
"""

from __future__ import annotations

import argparse
import logging
from collections import Counter

import numpy as np

from .common import apply_whitening, load_cache, read_json, write_json

logger = logging.getLogger("cluster_concepts")

# --- kNN / SNN graph ------------------------------------------------------- #
KNN_K = 30
KNN_K_SMALL = 15           # repair / sub-cluster passes
SNN_MIN_WEIGHT = 0.05      # edge weight counted toward connectivity degree
MIN_SNN_DEGREE = 5         # fewer qualifying SNN edges -> noise

# --- Leiden ---------------------------------------------------------------- #
RESOLUTIONS = [round(r, 3) for r in np.linspace(0.4, 2.0, 8)]
RESOLUTION_EXTEND_FACTOR = 1.6
RESOLUTION_MAX = 64.0
MIN_EXPECTED_CLUSTERS = 20     # below this (or with a giant cluster) the sweep extends
GIANT_CLUSTER_SHARE = 0.30
LEIDEN_SEED = 42
MIN_CLUSTER_SIZE = 5       # communities smaller than this -> unassigned
MIN_CLUSTER_SIZE_SMALL = 3
# Subset passes (splits/repairs): wider relative range, smaller connectivity.
SUBSET_RESOLUTIONS = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]

# --- HDBSCAN fallback (UMAP-10D + leaf-HDBSCAN recipe) --------------------- #
UMAP_N_COMPONENTS = 10
UMAP_N_NEIGHBORS = 30
UMAP_MIN_DIST = 0.0
UMAP_METRIC = "cosine"
RANDOM_STATE = 42
MIN_CLUSTER_SIZES = (15, 20, 25, 30)
MIN_SAMPLES = (5, 10, 15)

# --- model selection -------------------------------------------------------- #
N_BOOTSTRAPS = 5
BOOTSTRAP_FRACTION = 0.80
STABILITY_ARI_MIN = 0.85
NOISE_CEILING = 0.40

# --- coherence gate (Stage 5) ----------------------------------------------- #
REPRESENTATIVES_K = 8
GATE_ACCEPT_PCT = 40
GATE_SPLIT_PCT = 15
MAX_SPLIT_DEPTH = 2

# --- stratification repair --------------------------------------------------- #
PARENT_DOMINANCE = 0.60
PARENT_COVERAGE_MIN = 0.65
MAX_REPAIR_ROUNDS = 2


# --------------------------------------------------------------------------- #
# Graph construction
# --------------------------------------------------------------------------- #
def _knn_neighbors(x: np.ndarray, k: int) -> np.ndarray:
    from sklearn.neighbors import NearestNeighbors

    k = min(k, len(x) - 1)
    nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine", n_jobs=-1).fit(x)
    _, idx = nn.kneighbors(x)
    return idx[:, 1:]


def _snn_graph(x: np.ndarray, k: int):
    """Shared-neighbor Jaccard graph. Returns (src, dst, weights, degree).

    Neighbor sets include the point itself, so every kNN edge carries at
    least one shared neighbor. Degree counts edges with weight >= SNN_MIN_WEIGHT.
    """
    n = len(x)
    nbrs = _knn_neighbors(x, k)
    sets = [set(row.tolist()) | {i} for i, row in enumerate(nbrs)]
    pairs: set[tuple[int, int]] = set()
    for i, s in enumerate(sets):
        for j in s:
            if j > i:
                pairs.add((i, j))
    src: list[int] = []
    dst: list[int] = []
    weights: list[float] = []
    degree = np.zeros(n, dtype=np.int32)
    for i, j in pairs:
        inter = len(sets[i] & sets[j])
        if inter == 0:
            continue
        w = inter / len(sets[i] | sets[j])
        src.append(i)
        dst.append(j)
        weights.append(w)
        if w >= SNN_MIN_WEIGHT:
            degree[i] += 1
            degree[j] += 1
    return src, dst, weights, degree


def _leiden_partition(n: int, edges: list[tuple[int, int]], weights: list[float],
                      resolution: float) -> tuple[np.ndarray, float]:
    import igraph as ig
    import leidenalg

    g = ig.Graph(n=n, edges=edges, directed=False)
    g.es["weight"] = weights
    part = leidenalg.find_partition(
        g, leidenalg.RBConfigurationVertexPartition,
        weights="weight", resolution_parameter=float(resolution), seed=LEIDEN_SEED)
    return np.asarray(part.membership, dtype=np.int64), float(part.quality())


def _relabel(labels: np.ndarray) -> np.ndarray:
    """Compact non-negative labels to 0..C-1, keeping -1 as noise."""
    out = np.full_like(labels, -1)
    for new, old in enumerate(sorted(set(labels[labels >= 0]))):
        out[labels == old] = new
    return out


def cluster_leiden(x: np.ndarray, resolution: float, k: int = KNN_K,
                   min_size: int = MIN_CLUSTER_SIZE,
                   min_degree: int = MIN_SNN_DEGREE) -> tuple[np.ndarray, dict]:
    """One Leiden configuration. Returns (labels with -1 noise, diagnostics)."""
    n = len(x)
    if n < 2 * min_size:
        return np.full(n, -1, dtype=np.int64), {"note": "subset too small", "resolution": resolution}
    src, dst, weights, degree = _snn_graph(x, k)
    keep = degree >= min_degree
    n_lowconn = int((~keep).sum())
    if int(keep.sum()) < 2 * min_size:
        return np.full(n, -1, dtype=np.int64), {
            "resolution": resolution, "n_lowconn_noise": n_lowconn,
            "note": "too few connected points"}
    remap = np.full(n, -1, dtype=np.int64)
    remap[keep] = np.arange(int(keep.sum()))
    edges, ew = [], []
    for a, b, w in zip(src, dst, weights):
        if keep[a] and keep[b]:
            edges.append((int(remap[a]), int(remap[b])))
            ew.append(w)
    membership, quality = _leiden_partition(int(keep.sum()), edges, ew, resolution)
    labels = np.full(n, -1, dtype=np.int64)
    labels[keep] = membership
    sizes = Counter(labels[labels >= 0].tolist())
    for c, s in sizes.items():
        if s < min_size:
            labels[labels == c] = -1
    labels = _relabel(labels)
    n_clusters = int(labels.max()) + 1 if labels.max() >= 0 else 0
    largest = max(Counter(labels[labels >= 0].tolist()).values(), default=0)
    return labels, {
        "resolution": resolution,
        "k": k,
        "min_size": min_size,
        "n_lowconn_noise": n_lowconn,
        "n_clusters": n_clusters,
        "largest_cluster_share": round(largest / n, 4),
        "noise_fraction": round(float((labels == -1).mean()), 4),
        "modularity": round(quality, 4),
    }


# --------------------------------------------------------------------------- #
# HDBSCAN fallback (UMAP-10D + leaf-HDBSCAN recipe)
# --------------------------------------------------------------------------- #
def _umap_reduce(x: np.ndarray, seed: int = RANDOM_STATE) -> np.ndarray:
    import umap

    reducer = umap.UMAP(
        n_components=UMAP_N_COMPONENTS,
        n_neighbors=min(UMAP_N_NEIGHBORS, len(x) - 1),
        min_dist=UMAP_MIN_DIST,
        metric=UMAP_METRIC,
        random_state=seed,
    )
    return reducer.fit_transform(x).astype(np.float32)


def cluster_hdbscan(reduced: np.ndarray, mcs: int, ms: int) -> tuple[np.ndarray, float]:
    import hdbscan

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=mcs, min_samples=ms,
        cluster_selection_method="leaf", metric="euclidean",
        prediction_data=True, gen_min_span_tree=True,
    )
    labels = clusterer.fit_predict(reduced).astype(np.int64)
    return labels, float(clusterer.relative_validity_)


# --------------------------------------------------------------------------- #
# Stability
# --------------------------------------------------------------------------- #
def _ref_bootstrap_ari(g_full, labels_full: np.ndarray, resolution: float,
                       seed: int = RANDOM_STATE) -> float:
    """Mean ARI of 5 bootstrap subsample partitions vs the full-data reference.

    The SNN graph is fitted once on the full data (like whitening); each
    bootstrap partitions the induced subgraph of an 80% point sample and is
    compared to the reference partition restricted to the same sample.
    """
    from sklearn.metrics import adjusted_rand_score

    n = g_full.vcount()
    size = int(n * BOOTSTRAP_FRACTION)
    if size < 20:
        return 1.0
    rng = np.random.default_rng(seed)
    aris = []
    for _ in range(N_BOOTSTRAPS):
        idx = np.sort(rng.choice(n, size=size, replace=False))
        sub = g_full.induced_subgraph(idx.tolist())
        part = leiden_find_partition(sub, resolution)
        aris.append(adjusted_rand_score(labels_full[idx], np.asarray(part)))
    return float(np.mean(aris))


def leiden_find_partition(g, resolution: float) -> np.ndarray:
    import leidenalg

    part = leidenalg.find_partition(
        g, leidenalg.RBConfigurationVertexPartition,
        weights="weight", resolution_parameter=float(resolution), seed=LEIDEN_SEED)
    return np.asarray(part.membership, dtype=np.int64)


def _bootstrap_ari(x: np.ndarray, cluster_fn, seed: int = RANDOM_STATE) -> float:
    """Mean pairwise ARI over N_BOOTSTRAPS subsamples (HDBSCAN fallback path)."""
    from sklearn.metrics import adjusted_rand_score

    n = len(x)
    size = int(n * BOOTSTRAP_FRACTION)
    if size < 20:
        return 1.0
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(N_BOOTSTRAPS):
        idx = np.sort(rng.choice(n, size=size, replace=False))
        samples.append((idx, cluster_fn(x[idx])))
    aris = []
    for a in range(N_BOOTSTRAPS):
        for b in range(a + 1, N_BOOTSTRAPS):
            ia, la = samples[a]
            ib, lb = samples[b]
            common = np.intersect1d(ia, ib)
            if len(common) < 10:
                continue
            ma = dict(zip(ia.tolist(), la.tolist()))
            mb = dict(zip(ib.tolist(), lb.tolist()))
            aris.append(adjusted_rand_score(
                [ma[p] for p in common], [mb[p] for p in common]))
    return float(np.mean(aris)) if aris else 0.0


# --------------------------------------------------------------------------- #
# Model selection
# --------------------------------------------------------------------------- #
def _sane(diag: dict) -> bool:
    return (diag.get("n_clusters", 0) >= 2
            and diag.get("noise_fraction", 1.0) <= NOISE_CEILING
            and diag.get("largest_cluster_share", 1.0) <= GIANT_CLUSTER_SHARE)


def select_clustering(x: np.ndarray) -> tuple[np.ndarray, dict]:
    """Adaptive Leiden sweep with stability selection; HDBSCAN fallback.

    Amendments (data-driven, see Enhanced-Ontology.md Stage 4):
    - the base 0.4-2.0 sweep is extended geometrically while partitions are
      degenerate (giant cluster > 30% or fewer than 20 clusters);
    - stability is reference-vs-subsample ARI on the fixed SNN graph; the
      0.85 gate is retained, but when no config reaches it (observed ceiling
      on this corpus ~0.71), the *most stable sane* config is selected.
    """
    import igraph as ig

    n = len(x)
    sweep: list[tuple[np.ndarray, dict]] = []
    resolutions = list(RESOLUTIONS)
    # Adaptive extension of the resolution range.
    while True:
        for res in resolutions:
            labels, diag = cluster_leiden(x, res)
            diag["stable_ari"] = None
            sweep.append((labels, diag))
        if any(_sane(d) for _, d in sweep) or resolutions[-1] >= RESOLUTION_MAX:
            break
        resolutions = [round(resolutions[-1] * RESOLUTION_EXTEND_FACTOR, 3)]
        logger.info("Sweep degenerate (giant cluster / too few clusters); extending to res=%s",
                    resolutions)

    # Fixed SNN graph for reference-vs-subsample stability.
    src, dst, weights, _ = _snn_graph(x, KNN_K)
    g_full = ig.Graph(n=n, edges=list(zip(src, dst)), directed=False)
    g_full.es["weight"] = weights

    candidates, fallback_pool = [], []
    for labels, diag in sweep:
        if not _sane(diag):
            continue
        ari = _ref_bootstrap_ari(g_full, labels, diag["resolution"])
        diag["stable_ari"] = round(ari, 4)
        fallback_pool.append((labels, diag))
        if ari >= STABILITY_ARI_MIN:
            candidates.append((labels, diag))

    method = "leiden"
    if candidates:
        labels, diag = max(candidates, key=lambda t: t[1]["modularity"])
        diag["selection"] = "stable-best-modularity"
    elif fallback_pool:
        labels, diag = max(fallback_pool, key=lambda t: t[1]["stable_ari"])
        diag["selection"] = (f"most-stable-sane(ARI {diag['stable_ari']:.3f} < "
                             f"{STABILITY_ARI_MIN} gate; 0.85 falsified on this corpus)")
        logger.warning("No config reached ARI %.2f (best %.3f); selecting most stable sane config",
                       STABILITY_ARI_MIN, diag["stable_ari"])
    elif any(d.get("n_clusters", 0) >= 2 for _, d in sweep):
        labels, diag = max(sweep, key=lambda t: t[1].get("modularity", -1))
        diag["selection"] = "unsane-best-modularity(warning)"
        logger.warning("No sane Leiden config; using best modularity regardless")
    else:
        logger.warning("Leiden degenerate at all resolutions; falling back to UMAP+HDBSCAN")
        labels, diag = _hdbscan_fallback(x)
        method = "hdbscan"
    return labels, {"method": method, "selected": diag,
                    "sweep": [d for _, d in sweep], "n_points": n}


def _hdbscan_fallback(x: np.ndarray) -> tuple[np.ndarray, dict]:
    """Leaf-HDBSCAN sweep on a single UMAP reduction.

    Bootstraps subsample the *reduced* matrix (UMAP fitted once) — documented
    approximation so the fallback stays CPU-affordable.
    """
    reduced = _umap_reduce(x)
    grid = []
    for mcs in MIN_CLUSTER_SIZES:
        for ms in MIN_SAMPLES:
            labels, validity = cluster_hdbscan(reduced, mcs, ms)
            n_clusters = int(labels.max()) + 1 if labels.max() >= 0 else 0
            noise_frac = float((labels == -1).mean())
            grid.append({
                "min_cluster_size": mcs, "min_samples": ms,
                "n_clusters": n_clusters, "noise_fraction": round(noise_frac, 4),
                "validity": round(validity, 4), "labels": labels,
            })
            logger.info("hdbscan mcs=%d ms=%d -> clusters=%d noise=%.3f validity=%.4f",
                        mcs, ms, n_clusters, noise_frac, validity)
    eligible = [g for g in grid if g["n_clusters"] >= 2
                and g["noise_fraction"] <= NOISE_CEILING]
    if not eligible:
        eligible = sorted(grid, key=lambda g: g["noise_fraction"])[:1]
    stable = []
    for g in eligible:
        ari = _bootstrap_ari(reduced, lambda sub, g=g: cluster_hdbscan(sub, g["min_cluster_size"], g["min_samples"])[0])
        g["stable_ari"] = round(ari, 4)
        if ari >= STABILITY_ARI_MIN:
            stable.append(g)
    pool = stable or eligible
    best = max(pool, key=lambda g: g["validity"])
    diag = {k: v for k, v in best.items() if k != "labels"}
    diag["selection"] = "stable-best-validity" if stable else "unstable-best-validity(warning)"
    diag["grid"] = [{k: v for k, v in g.items() if k != "labels"} for g in grid]
    return best["labels"], diag


# --------------------------------------------------------------------------- #
# Coherence gate (Stage 5)
# --------------------------------------------------------------------------- #
def _centroid(vecs: np.ndarray) -> np.ndarray:
    c = vecs.mean(axis=0)
    norm = np.linalg.norm(c)
    return c / norm if norm > 0 else c


def _coherence_stats(vecs: np.ndarray) -> dict:
    c = _centroid(vecs)
    sims = vecs @ c
    return {
        "coherence_mean": float(sims.mean()),
        "coherence_min": float(sims.min()),
        "coherence_max": float(sims.max()),
        "centroid": c,
    }


def _subset_leiden(x: np.ndarray, res_scale: float = 1.0) -> np.ndarray:
    """Small-subset Leiden pass for splits/repairs (no bootstrap; smaller k/min)."""
    best_labels, best_q = None, None
    for res in SUBSET_RESOLUTIONS:
        labels, diag = cluster_leiden(x, res * res_scale, k=KNN_K_SMALL,
                                      min_size=MIN_CLUSTER_SIZE_SMALL,
                                      min_degree=max(2, MIN_SNN_DEGREE // 2))
        if diag.get("n_clusters", 0) < 2:
            continue
        q = diag.get("modularity", -1)
        if best_q is None or q > best_q:
            best_labels, best_q = labels, q
    if best_labels is None or best_labels.max() < 1:
        return np.zeros(len(x), dtype=np.int64)  # unsplit
    return best_labels


def _gate(clusters: list[dict], emb_all: np.ndarray, rows: list[dict],
          bands: tuple[float, float], depth: int = 0) -> list[dict]:
    """Apply accept / split / drop bands; recurse on splits up to MAX_SPLIT_DEPTH."""
    accepted: list[dict] = []
    for cl in clusters:
        idx = np.asarray(cl["member_indices"])
        stats = _coherence_stats(emb_all[idx])
        cl.update({k: v for k, v in stats.items() if k != "centroid"})
        cl["_centroid"] = stats["centroid"]
        coh = cl["coherence_mean"]
        if coh >= bands[0]:
            cl["gate"] = "accepted"
            accepted.append(cl)
        elif coh >= bands[1] and depth < MAX_SPLIT_DEPTH:
            child_labels = _subset_leiden(emb_all[idx])
            if child_labels.max() < 1:
                cl["gate"] = "accepted(unsplit)"
                accepted.append(cl)
                continue
            children = []
            for lab in range(int(child_labels.max()) + 1):
                sub = idx[child_labels == lab]
                if sub.size >= MIN_CLUSTER_SIZE_SMALL:
                    children.append({"member_indices": sub.tolist(),
                                     "gate": "child", "split_depth": depth + 1,
                                     "repair": cl.get("repair", False)})
            logger.info("split cluster (m=%d, coh=%.3f, depth=%d) -> %d children",
                        idx.size, coh, depth, len(children))
            accepted.extend(_gate(children, emb_all, rows, bands, depth + 1))
        else:
            cl["gate"] = "dropped" if coh < bands[1] else "dropped(split-depth-exceeded)"
            logger.info("drop cluster (m=%d, coh=%.3f, gate=%s)", idx.size, coh, cl["gate"])
    return accepted


def _finalize(clusters: list[dict], emb_all: np.ndarray, rows: list[dict],
              parents: list[str]) -> list[dict]:
    """Attach centroids, representatives + snippets, parent shares."""
    out = []
    for cid, cl in enumerate(clusters):
        idx = np.asarray(cl["member_indices"])
        vecs = emb_all[idx]
        centroid = cl.pop("_centroid", _centroid(vecs))
        sims = vecs @ centroid
        order = np.argsort(-sims)
        rep_local = order[:REPRESENTATIVES_K]
        rep_rows = [rows[int(idx[j])] for j in rep_local]
        par = Counter(parents[int(i)] for i in idx)
        dom_parent, dom_share = par.most_common(1)[0]
        rec = {
            "cluster_id": cid,
            "member_count": int(idx.size),
            "member_point_ids": [rows[int(i)]["point_id"] for i in idx],
            "centroid": centroid.astype(np.float32).tolist(),
            "coherence_mean": cl["coherence_mean"],
            "coherence_min": cl["coherence_min"],
            "coherence_max": cl["coherence_max"],
            "gate": cl.get("gate", "accepted"),
            "split_depth": cl.get("split_depth", 0),
            "repair": cl.get("repair", False),
            "dominant_parent": dom_parent,
            "dominant_parent_share": round(dom_share / idx.size, 4),
            "representative_point_ids": [r["point_id"] for r in rep_rows],
            "representative_snippets": [r["description"][:600] for r in rep_rows],
        }
        out.append(rec)
    return out


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def run(variant: str = "description_v2") -> list[dict]:
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    cache = load_cache(variant)
    emb_all = apply_whitening(cache.emb)
    rows = cache.rows
    parents = [r["parent"] for r in rows]
    pid_to_idx = {r["point_id"]: i for i, r in enumerate(rows)}

    manifest = read_json("dedup_manifest.json")
    tau_dup = manifest["tau_dup"]
    groups = manifest["groups"]
    rep_pids = [g["representative_point_id"] for g in groups]
    rep_idx = np.array([pid_to_idx[p] for p in rep_pids])
    members_of_rep: dict[str, list[str]] = {g["representative_point_id"]: g["member_point_ids"]
                                            for g in groups}
    logger.info("Clustering %d representatives (tau_dup=%.4f, %d total points)",
                len(rep_idx), tau_dup, emb_all.shape[0])

    x = emb_all[rep_idx]
    rep_labels, selection = select_clustering(x)
    logger.info("Selected %s config: %s", selection["method"],
                {k: v for k, v in selection["selected"].items() if k != "grid"})

    # Expand membership: duplicate members inherit their representative's cluster.
    clusters: dict[int, list[int]] = {}
    for ri, lab in enumerate(rep_labels):
        if lab < 0:
            continue
        for pid in members_of_rep[rep_pids[ri]]:
            clusters.setdefault(int(lab), []).append(pid_to_idx[pid])
    cluster_list = [{"member_indices": v} for _, v in sorted(clusters.items())]
    logger.info("Dedup-expanded clusters: %d (before coherence gate)", len(cluster_list))

    # Coherence bands from the cluster coherence distribution (Stage 5).
    cohs = []
    for cl in cluster_list:
        vecs = emb_all[np.asarray(cl["member_indices"])]
        sims = vecs @ _centroid(vecs)
        cohs.append(float(sims.mean()))
    if not cohs:
        logger.warning("No clusters survived selection; writing empty concepts.json")
        payload = {"source": variant, "corpus_hash": cache.corpus_hash,
                   "tau_dup": tau_dup, "selection": selection,
                   "gate": {"note": "no clusters"}, "repair": [],
                   "coverage_by_parent": {}, "noise_fraction": 1.0, "concepts": []}
        write_json("concepts.json", payload)
        return []
    p_accept = float(np.percentile(cohs, GATE_ACCEPT_PCT))
    p_split = float(np.percentile(cohs, GATE_SPLIT_PCT))
    logger.info("Coherence bands: accept >= P%d = %.4f | split >= P%d = %.4f",
                GATE_ACCEPT_PCT, p_accept, GATE_SPLIT_PCT, p_split)

    accepted = _gate(cluster_list, emb_all, rows, (p_accept, p_split))

    # Stratification repair.
    repair_log = []
    for round_no in range(MAX_REPAIR_ROUNDS):
        finalized_tmp = _finalize(accepted, emb_all, rows, parents)
        assigned = {i for cl in accepted for i in cl["member_indices"]}
        coverage = {}
        for p in sorted(set(parents)):
            p_points = [i for i, pp in enumerate(parents) if pp == p]
            covered = sum(1 for i in p_points if i in assigned)
            coverage[p] = covered / len(p_points) if p_points else 1.0
        needs_repair = []
        for p, cov in coverage.items():
            if cov >= PARENT_COVERAGE_MIN:
                continue
            # Amended trigger: low coverage alone suffices. The original
            # dominance precondition (>60% cluster share) never fired for
            # parents whose points simply never formed dominant clusters —
            # which are exactly the parents needing repair. Dominance is
            # still recorded as a diagnostic below.
            dominant_swallow = any(c["dominant_parent"] == p
                                   and c["dominant_parent_share"] > PARENT_DOMINANCE
                                   for c in finalized_tmp)
            needs_repair.append((p, cov, dominant_swallow))
        if not needs_repair:
            break
        for p, cov, swallow in needs_repair:
            unassigned = [i for i, pp in enumerate(parents)
                          if pp == p and i not in assigned]
            if len(unassigned) < 2 * MIN_CLUSTER_SIZE_SMALL:
                repair_log.append({"parent": p, "coverage": round(cov, 4),
                                   "note": "too few unassigned points"})
                continue
            logger.info("Repair round %d: re-clustering %d unassigned '%s' points (coverage %.2f)",
                        round_no + 1, len(unassigned), p, cov)
            sub_labels = _subset_leiden(emb_all[np.asarray(unassigned)], res_scale=1.5)
            children = [{"member_indices": [unassigned[j] for j in np.where(sub_labels == lab)[0]],
                         "repair": True}
                        for lab in range(int(sub_labels.max()) + 1)
                        if (sub_labels == lab).sum() >= MIN_CLUSTER_SIZE_SMALL]
            gated = _gate(children, emb_all, rows, (p_accept, p_split))
            accepted.extend(gated)
            repair_log.append({"parent": p, "coverage_before": round(cov, 4),
                               "dominant_swallow": swallow,
                               "n_unassigned": len(unassigned),
                               "clusters_added": len(gated), "round": round_no + 1})

    finalized = _finalize(accepted, emb_all, rows, parents)

    # Per-parent coverage report (final).
    assigned_final = {i for cl in accepted for i in cl["member_indices"]}
    coverage_final = {}
    for p in sorted(set(parents)):
        p_points = [i for i, pp in enumerate(parents) if pp == p]
        coverage_final[p] = round(sum(1 for i in p_points if i in assigned_final) / len(p_points), 4)
    noise_final = 1.0 - len(assigned_final) / emb_all.shape[0]
    logger.info("Final: %d accepted clusters, %d/%d points covered (noise %.3f)",
                len(finalized), len(assigned_final), emb_all.shape[0], noise_final)
    for p, cov in coverage_final.items():
        logger.info("  coverage %-18s %.3f", p, cov)

    payload = {
        "source": variant,
        "corpus_hash": cache.corpus_hash,
        "tau_dup": tau_dup,
        "selection": {
            **{k: v for k, v in selection.items() if k != "sweep"},
            "sweep": selection["sweep"],
        },
        "gate": {
            "accept_threshold_P%d" % GATE_ACCEPT_PCT: p_accept,
            "split_threshold_P%d" % GATE_SPLIT_PCT: p_split,
            "n_clusters_pregate": len(cluster_list),
            "n_accepted": len(finalized),
        },
        "repair": repair_log,
        "coverage_by_parent": coverage_final,
        "noise_fraction": round(noise_final, 4),
        "concepts": finalized,
    }
    path = write_json("concepts.json", payload)
    logger.info("Wrote %s (%d concept candidates)", path, len(finalized))
    return finalized


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()


if __name__ == "__main__":
    main()

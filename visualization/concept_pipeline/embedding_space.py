"""Stage 2: isotropy correction (all-but-the-top whitening) + baseline statistics.

The raw jina-v3 space is strongly anisotropic (random unrelated description
pairs average cosine 0.722 — ``raw_space`` in ``out/space_baseline.json``), so
absolute coherence/subsumption thresholds would be vacuous. This stage:

1. Fits all-but-the-top whitening on the v2 corpus matrix: subtract the mean,
   project out the top-k principal components (k at the explained-variance
   elbow), re-normalize rows to unit length.
2. Persists ``out/whitening_params.npy`` (stacked ``[mu, W]``) and
   ``out/whitening_params.json`` (k, explained variance, fit corpus hash).
3. Samples 10k random-pair cosines in the whitened space and persists
   ``out/space_baseline.json`` ``{mean, p5, p50, p95}``. All downstream
   thresholds are baseline-relative — never absolute constants.

Consistency rule: ``common.embed_phrases()`` applies the *identical* transform
to concept phrases, so corpus/phrase vectors remain comparable.

Run:
    python -m visualization.concept_pipeline.embedding_space
"""

from __future__ import annotations

import argparse
import logging

import numpy as np

from .common import OUT_DIR, load_cache, write_json

logger = logging.getLogger("embedding_space")

RANDOM_SEED = 42
N_BASELINE_PAIRS = 10_000
ELBOW_MAX_COMPONENTS = 64


# --------------------------------------------------------------------------- #
# Whitening fit / transform
# --------------------------------------------------------------------------- #
def _elbow_k(explained_var: np.ndarray, max_k: int) -> int:
    """Pick k at the explained-variance elbow (kneedle on the cumulative curve).

    Returns the number of leading principal components to remove.
    """
    ev = explained_var[:max_k]
    cum = np.cumsum(ev)
    x = np.arange(len(cum), dtype=np.float64)
    # chord from first to last point of the cumulative curve
    p0, p1 = np.array([x[0], cum[0]]), np.array([x[-1], cum[-1]])
    line = p1 - p0
    line_len = np.linalg.norm(line)
    pts = np.column_stack([x, cum])
    cross2d = line[0] * (p0[1] - pts[:, 1]) - line[1] * (p0[0] - pts[:, 0])
    dists = np.abs(cross2d) / line_len
    return int(np.argmax(dists)) + 1


def fit_whitening(emb: np.ndarray, max_k: int = ELBOW_MAX_COMPONENTS) -> dict:
    """Fit all-but-the-top whitening: ``x -> normalize((x - mu) @ W)``.

    ``W = I - V_k V_k^T`` projects out the top-k principal components of the
    mean-centered corpus matrix.
    """
    mu = emb.mean(axis=0)
    centered = emb - mu
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    explained_var = (s**2) / float(np.sum(s**2))
    k = _elbow_k(explained_var, max_k)
    vk = vt[:k]                                  # (k, D)
    w = np.eye(emb.shape[1], dtype=np.float32) - (vk.T @ vk).astype(np.float32)
    return {
        "mu": mu.astype(np.float32),
        "w": w,
        "k": k,
        "explained_var": explained_var,
        "cum_var_at_k": float(explained_var[:k].sum()),
    }


def apply_whitening(emb: np.ndarray, mu: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Apply the fitted transform and re-normalize rows to unit length."""
    x = (emb - mu) @ w
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(norms, 1e-12)).astype(np.float32)


def save_params(fit: dict, source: str, corpus_hash: str, n_points: int) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mu, w = fit["mu"], fit["w"]
    np.save(OUT_DIR / "whitening_params.npy", np.vstack([mu[None, :], w]))
    payload = {
        "source": source,
        "fit_corpus_hash": corpus_hash,
        "n_points": n_points,
        "dim": int(mu.shape[0]),
        "k": fit["k"],
        "cum_explained_var_at_k": fit["cum_var_at_k"],
        "explained_var_first_64": [float(v) for v in fit["explained_var"][:ELBOW_MAX_COMPONENTS]],
        "layout": "whitening_params.npy = vstack([mu (1, D), W (D, D)]); x -> normalize((x - mu) @ W)",
    }
    write_json("whitening_params.json", payload)
    logger.info("Whitening params saved: k=%d (cum var %.3f removed)", fit["k"], fit["cum_var_at_k"])


# --------------------------------------------------------------------------- #
# Baseline statistics
# --------------------------------------------------------------------------- #
def random_pair_cosines(emb: np.ndarray, n_pairs: int, seed: int = RANDOM_SEED) -> np.ndarray:
    """Cosines of ``n_pairs`` uniformly sampled distinct row pairs (emb is L2-normalized)."""
    rng = np.random.default_rng(seed)
    n = emb.shape[0]
    i = rng.integers(0, n, size=n_pairs)
    j = rng.integers(0, n - 1, size=n_pairs)
    j += (j >= i).astype(j.dtype)  # ensure j != i
    return np.einsum("ij,ij->i", emb[i], emb[j])


def baseline_stats(cosines: np.ndarray) -> dict:
    return {
        "mean": float(np.mean(cosines)),
        "p5": float(np.percentile(cosines, 5)),
        "p50": float(np.percentile(cosines, 50)),
        "p90": float(np.percentile(cosines, 90)),
        "p95": float(np.percentile(cosines, 95)),
    }


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def run(variant: str = "description_v2") -> dict:
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    cache = load_cache(variant)
    logger.info("Loaded %d '%s' vectors %s", cache.emb.shape[0], variant, cache.emb.shape)

    raw_stats = baseline_stats(random_pair_cosines(cache.emb, N_BASELINE_PAIRS))
    logger.info("Raw space random-pair cosines: %s", raw_stats)

    fit = fit_whitening(cache.emb)
    save_params(fit, variant, cache.corpus_hash, cache.emb.shape[0])

    whitened = apply_whitening(cache.emb, fit["mu"], fit["w"])
    cosines = random_pair_cosines(whitened, N_BASELINE_PAIRS)
    stats = baseline_stats(cosines)
    payload = {
        **stats,
        "n_pairs": N_BASELINE_PAIRS,
        "seed": RANDOM_SEED,
        "source": variant,
        "corpus_hash": cache.corpus_hash,
        "whitening_k": fit["k"],
        "raw_space": raw_stats,
    }
    path = write_json("space_baseline.json", payload)
    logger.info("Whitened random-pair cosines: mean=%.4f p5=%.4f p50=%.4f p95=%.4f",
                stats["mean"], stats["p5"], stats["p50"], stats["p95"])
    logger.info("Isotropy gain: random-pair mean %.4f -> %.4f", raw_stats["mean"], stats["mean"])
    logger.info("Wrote %s", path)
    return payload


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()


if __name__ == "__main__":
    main()

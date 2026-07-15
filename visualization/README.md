# DTA Corpus Description / Topics Clustering

Interactive 3D visualization of the `dta_corpus` `## Description:` and `## Topics:`
metadata, embedded with **BGE-M3** (1024-dim), reduced to 3D with **UMAP**, clustered
with **HDBSCAN**, and rendered in a **Plotly Dash** app.

## Files

- `description_embedder.py` — parses `## Description:` / `## Topics:` from every `.md`
  under `dta_corpus`, embeds with BGE-M3 (`sentence-transformers`, `BAAI/bge-m3`),
  upserts into local Qdrant (`dta_descriptions`, `dta_topics`), and caches embeddings +
  metadata to `cache/`.
- `cluster_app.py` — Dash app: 3D scatter, category coloring, translucent cluster
  hulls, sidebar legend with hover-to-grey-out, and live UMAP/HDBSCAN sliders.
- `assets/cluster_app.css` — app styling (auto-loaded by Dash).
- `cache/` — generated embedding cache (`{description,topics}_embeddings.npy` + `_meta.json`).
- `Visualization.md` — the implementation plan.

## Setup

```bash
source .venv/bin/activate
pip install -r ../requirements.txt
# Qdrant (local, optional — only for storage; the app reads the disk cache):
docker compose -f ../docker-compose.yml up -d qdrant
```

## 1. Build embeddings + cache

```bash
python visualization/description_embedder.py            # first run downloads BGE-M3 (~2 GB)
python visualization/description_embedder.py --recreate # force re-embed + recreate collections
python visualization/description_embedder.py --skip-qdrant  # cache only, no Qdrant upsert
```

This writes `cache/description_embeddings.npy`, `cache/topics_embeddings.npy` and their
`_meta.json` sidecars, and (unless `--skip-qdrant`) upserts to Qdrant.

## 2. Launch the app

```bash
python visualization/cluster_app.py
# open http://127.0.0.1:8050
```

## Controls

- **Text source** — switch between Description and Topics embeddings.
- **UMAP n_neighbors / min_dist** — reshape the 3D projection.
- **HDBSCAN min_cluster_size / min_samples** — change cluster granularity
  (min_samples `0` = auto).
- **Recompute** — apply the current slider values.

## Interactions

- Rotate / drag / zoom the 3D scene (orbit drag, scroll-zoom).
- Points are colored by **category** (folder); same category = same color.
- Hover a point to read its Description / Topics text.
- Hover a category in the sidebar legend to grey out all other categories.
- Translucent hull meshes wrap each HDBSCAN cluster; noise points have no hull.

Embeddings are cached and reused, so changing sliders or source only recomputes
UMAP + HDBSCAN — never re-embeds.

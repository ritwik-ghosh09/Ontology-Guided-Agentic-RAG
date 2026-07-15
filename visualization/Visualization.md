# Visualization Plan: BGE-M3 Description/Topics Clustering + 3D Dash Viz

## Goal

Parse the `## Description:` (and, at user discretion, `## Topics:`) block from every
`.md` under `dta_corpus`, embed it with **BGE-M3** (Qdrant Cloud Inference, Ollama
`bge-m3` fallback), reduce the 1024-dim vectors to **3D via UMAP**, cluster via
**HDBSCAN**, and render an interactive **Plotly Dash** app: a rotatable/draggable 3D
scatter with points colored by **category** (folder), translucent hull "morph" meshes
per HDBSCAN cluster, a sidebar legend with hover-to-grey-out, per-point hover showing
the active source text, and sliders for live re-clustering.

## Decisions (from user)

- Embedder: BGE-M3 via FastEmbed (`BAAI/bge-m3`, local ONNX), 1024-dim.
- Store: local Qdrant (localhost:6333) collections `dta_descriptions` and `dta_topics`.
- Reducer/cluster: UMAP(n_neighbors, min_dist) -> 3D + HDBSCAN(min_cluster_size, min_samples).
- UI: Plotly Dash standalone app.
- Cache embeddings to disk; recompute only UMAP + HDBSCAN on parameter change.
- Cluster shapes = translucent 3D convex-hull "morph" meshes.
- Point COLOR = category (folder name); cluster morph = HDBSCAN label. Two separate encodings.
- SCOPE: read ONLY from `dta_corpus`. Ignore artifact JSON/txt files.
- TEXT SOURCE TOGGLE: user can pick `## Description:` OR `## Topics:` per visualization
  (UI radio/dropdown). Both parsed + embedded; embeddings cached per source. Hover shows
  whichever source is active.
- 3D scene must be rotatable + draggable (Plotly Scatter3d orbit drag; `dragmode='orbit'`,
  scene interaction enabled, not locked).

## Data facts

- Parents: Belletristik (8 cats), Gebrauchsliteratur (32), Wissenschaft (21), Zeitung (9).
- Files: `.md` only. ~1600+ total; Zeitung/politik ~1000+.
- Heading exact: `## Description:` inline paragraph, ends at next `###` heading or EOF.
- Topics: `## Topics:` comma-separated inline list ending at next heading.
- Skip artifacts: `category_mapping*.json`, `category_summary.txt`,
  `markdownify_checkpoint.json`, `segregate_log.json`, `rollback_segregate.py`.

## Steps

### Phase 1 - Extraction + Embedding (backend)

1. New `visualization/description_embedder.py`: walk `dta_corpus`, parse BOTH
   `## Description:` and `## Topics:` blocks per `.md`, collect
   `(parent, category, filepath, description, topics)`. Skip artifacts + empty.
2. Embed BOTH text sources with BGE-M3 via FastEmbed (`BAAI/bge-m3`). Batch + progress.
   Upsert to local Qdrant collections `dta_descriptions` and `dta_topics` with payload
   `{parent, category, filepath, text}`.
3. Cache to disk PER SOURCE: `visualization/cache/{description,topics}_embeddings.npy`
   + `{source}_meta.parquet`. Skip re-embed if cache present (hash of file list). Rows
   with an empty chosen source are excluded from that source's set only.

### Phase 2 - Dash app (frontend)

4. New `visualization/cluster_app.py` (Plotly Dash): load cached embeddings + meta for
   the selected text source.
5. Controls: TEXT SOURCE radio (Description | Topics); UMAP `n_neighbors`, `min_dist`
   sliders; HDBSCAN `min_cluster_size`, `min_samples` sliders; recompute button. Cache
   UMAP result keyed by `(source, params)`. Switching source reloads that source's
   cached embeddings + re-reduces.
6. 3D scatter (`go.Scatter3d`): color by category, `customdata` = active text,
   `hovertemplate` shows the active source text. Sidebar legend = categories with color
   swatches; hover a legend entry greys out all other categories (clientside callback).
   Scene: `dragmode='orbit'`, full rotate/drag/zoom enabled.
7. Translucent cluster morph: per HDBSCAN cluster build convex hull (scipy) -> `Mesh3d`
   with low opacity, colored per cluster; noise (-1) excluded.

### Phase 3 - Wiring + deps

8. Add deps to `requirements.txt`: fastembed, umap-learn, hdbscan, dash, plotly, scipy, pandas, pyarrow.
9. README section under `visualization/` for run steps.

## Verification

1. Run embedder; assert count of parsed Descriptions AND Topics > 0 per parent; print counts.
2. Confirm both Qdrant collections' point counts == parsed counts; spot-check payloads.
3. Launch Dash; verify 3D scatter renders, category colors in sidebar, hover shows active text.
4. Hover a legend category -> other categories grey out.
5. Toggle source Description <-> Topics -> scatter reloads with that source's embeddings/text.
6. Rotate + drag the 3D scene with mouse; confirm orbit + zoom work.
7. Move a slider -> clusters + translucent hulls re-render without re-embedding.

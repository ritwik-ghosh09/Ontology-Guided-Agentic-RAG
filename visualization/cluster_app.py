"""
Interactive 3D clustering visualization for the dta_corpus ``description_v2``
embeddings (fused Description + Topics text, jina-embeddings-v3,
Matryoshka-reduced — the ontology pipeline's Stage 1 cache).

Reads the on-disk cache produced by ``description_embedder.py``, reduces the
embeddings to 3D with UMAP, clusters with HDBSCAN, and renders a Plotly Dash app:

  * rotatable / draggable 3D scatter (orbit drag, zoom)
  * points colored by category (folder); same category => same color
  * translucent convex-hull "morph" meshes per HDBSCAN cluster
  * sidebar legend of categories; hovering a category greys out all others
  * per-point hover shows the member's fused Description + Topics text
  * live UMAP / HDBSCAN sliders

Run:
    python visualization/cluster_app.py
then open http://127.0.0.1:8050
"""

from __future__ import annotations

import colorsys
import json
import logging
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from dash import Dash, dcc, html, Input, Output, State

logger = logging.getLogger("cluster_app")

CACHE_DIR = Path(__file__).resolve().parent / "cache"
SOURCES = ["description_v2"]
SOURCE_LABELS = {"description_v2": "Description + Topics"}
NOISE_LABEL = -1

# In-memory caches so slider/source changes never re-embed and avoid recompute.
_DATA_CACHE: dict[str, dict] = {}      # source -> {emb, meta, categories}
_REDUCE_CACHE: dict[tuple, dict] = {}  # (source, umap/hdbscan params) -> result


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
def load_source(source: str) -> dict | None:
    """Load cached embeddings + metadata for a source. Returns None if missing."""
    if source in _DATA_CACHE:
        return _DATA_CACHE[source]
    emb_path = CACHE_DIR / f"{source}_embeddings.npy"
    meta_path = CACHE_DIR / f"{source}_meta.json"
    if not (emb_path.exists() and meta_path.exists()):
        return None
    emb = np.load(emb_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    rows = meta["rows"]
    categories = sorted({r["category"] for r in rows})
    data = {"emb": emb, "rows": rows, "categories": categories}
    _DATA_CACHE[source] = data
    return data


def available_sources() -> list[str]:
    out = []
    for s in SOURCES:
        if (CACHE_DIR / f"{s}_embeddings.npy").exists() and (CACHE_DIR / f"{s}_meta.json").exists():
            out.append(s)
    return out


# --------------------------------------------------------------------------- #
# Colors
# --------------------------------------------------------------------------- #
def build_color_map(categories: list[str]) -> dict[str, str]:
    """Deterministic, maximally-distinct color per category.

    Hues are spaced by the golden-ratio conjugate to avoid adjacent-category
    clashes, while saturation and value are cycled through several levels so
    that categories landing on nearby hues are still separated by brightness
    and vividness. This yields a much more diverse palette than a fixed S/V.
    """
    cmap: dict[str, str] = {}
    golden = 0.61803398875
    # Cycle S/V pairs so consecutive categories differ in brightness/vividness.
    sv_levels = [
        (0.85, 0.95),
        (0.55, 0.85),
        (0.95, 0.70),
        (0.70, 1.00),
        (0.45, 0.65),
        (1.00, 0.85),
    ]
    for i, cat in enumerate(categories):
        h = (i * golden) % 1.0
        s, v = sv_levels[i % len(sv_levels)]
        r, g, b = colorsys.hsv_to_rgb(h, s, v)
        cmap[cat] = f"#{int(r * 255):02x}{int(g * 255):02x}{int(b * 255):02x}"
    return cmap


def _wrap(text: str, width: int = 60, max_chars: int = 600) -> str:
    text = (text or "").strip()
    if len(text) > max_chars:
        text = text[:max_chars].rsplit(" ", 1)[0] + " …"
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        lines.append(cur)
    return "<br>".join(lines)


# --------------------------------------------------------------------------- #
# Reduce + cluster
# --------------------------------------------------------------------------- #
def reduce_and_cluster(source: str, n_neighbors: int, min_dist: float,
                       min_cluster_size: int, min_samples: int) -> dict:
    key = (source, n_neighbors, round(min_dist, 3), min_cluster_size, min_samples)
    if key in _REDUCE_CACHE:
        return _REDUCE_CACHE[key]

    import umap
    import hdbscan

    data = load_source(source)
    emb = data["emb"]

    reducer = umap.UMAP(
        n_components=3,
        n_neighbors=int(n_neighbors),
        min_dist=float(min_dist),
        metric="cosine",
        random_state=42,
    )
    coords = reducer.fit_transform(emb).astype(np.float32)

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=int(min_cluster_size),
        min_samples=int(min_samples) if int(min_samples) > 0 else None,
    )
    labels = clusterer.fit_predict(coords)

    result = {"coords": coords, "labels": labels}
    _REDUCE_CACHE[key] = result
    return result


# --------------------------------------------------------------------------- #
# Figure
# --------------------------------------------------------------------------- #
def build_figure(source: str, coords: np.ndarray, labels: np.ndarray,
                 show_hulls: bool = True) -> go.Figure:
    data = load_source(source)
    rows = data["rows"]
    categories = data["categories"]
    cmap = build_color_map(categories)

    fig = go.Figure()

    # Translucent convex-hull "morph" per HDBSCAN cluster (drawn first, behind points).
    # NOTE: translucent Mesh3d surfaces occlude scatter points during WebGL 3D
    # hover picking, which makes per-point hover slow/inconsistent. They are
    # therefore optional and disabled via the sidebar toggle for clean hovering.
    if show_hulls:
        try:
            from scipy.spatial import ConvexHull
            cluster_ids = sorted(set(labels.tolist()) - {NOISE_LABEL})
            n_cl = max(len(cluster_ids), 1)
            for idx, cid in enumerate(cluster_ids):
                pts = coords[labels == cid]
                if len(pts) < 4:
                    continue
                try:
                    hull = ConvexHull(pts)
                except Exception:  # noqa: BLE001 - degenerate/coplanar clusters
                    continue
                r, g, b = colorsys.hsv_to_rgb((idx / n_cl), 0.55, 0.95)
                fig.add_trace(go.Mesh3d(
                    x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
                    i=hull.simplices[:, 0], j=hull.simplices[:, 1], k=hull.simplices[:, 2],
                    color=f"rgb({int(r*255)},{int(g*255)},{int(b*255)})",
                    opacity=0.12,
                    hoverinfo="skip",
                    showlegend=False,
                    name=f"cluster {cid}",
                    meta={"kind": "hull"},
                ))
        except ImportError:
            logger.warning("scipy not available; skipping cluster hull meshes.")

    # One scatter trace per category so each has a single stable color / meta tag.
    coords_by_cat: dict[str, list] = {c: [] for c in categories}
    for i, row in enumerate(rows):
        coords_by_cat[row["category"]].append(i)

    for cat in categories:
        idxs = coords_by_cat[cat]
        if not idxs:
            continue
        pts = coords[idxs]
        custom = [[rows[i]["parent"], cat, _wrap(rows[i]["text"]), Path(rows[i]["filepath"]).name]
                  for i in idxs]
        fig.add_trace(go.Scatter3d(
            x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
            mode="markers",
            name=cat,
            marker=dict(size=3.2, color=cmap[cat], opacity=0.9,
                        line=dict(width=0)),
            customdata=custom,
            hovertemplate=(
                "<b>%{customdata[1]}</b> · %{customdata[0]}<br>"
                "<i>%{customdata[3]}</i><br><br>"
                "%{customdata[2]}<extra></extra>"
            ),
            showlegend=False,
            meta={"kind": "points", "category": cat},
        ))

    fig.update_layout(
        margin=dict(l=0, r=0, t=0, b=0),
        scene=dict(
            dragmode="orbit",
            xaxis=dict(title="", showbackground=False, showticklabels=False),
            yaxis=dict(title="", showbackground=False, showticklabels=False),
            zaxis=dict(title="", showbackground=False, showticklabels=False),
        ),
        paper_bgcolor="#0e1117",
        font=dict(color="#e6e6e6"),
        hoverlabel=dict(align="left", bgcolor="#1b1f2a", font_size=12),
        uirevision="keep",  # preserve camera on updates
    )
    return fig


# --------------------------------------------------------------------------- #
# Sidebar legend
# --------------------------------------------------------------------------- #
def build_legend(source: str) -> list:
    data = load_source(source)
    categories = data["categories"]
    cmap = build_color_map(categories)
    counts: dict[str, int] = {c: 0 for c in categories}
    for r in data["rows"]:
        counts[r["category"]] += 1
    items = []
    for cat in categories:
        items.append(html.Div(
            className="legend-item",
            **{"data-category": cat},
            children=[
                html.Span(className="swatch", style={"backgroundColor": cmap[cat]}),
                html.Span(cat, className="legend-label"),
                html.Span(str(counts[cat]), className="legend-count"),
            ],
        ))
    return items


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #
app = Dash(__name__, title="DTA Corpus Clusters")
server = app.server

_sources = available_sources()
_default_source = _sources[0] if _sources else SOURCES[0]

app.layout = html.Div(className="app", children=[
    html.Div(className="sidebar", children=[
        html.H2("DTA Corpus Clusters"),
        html.Div(className="control", children=[
            html.Label("Text source"),
            dcc.RadioItems(
                id="source",
                options=[{"label": SOURCE_LABELS[s], "value": s} for s in SOURCES],
                value=_default_source,
                inline=True,
            ),
        ]),
        html.Div(className="control", children=[
            html.Label(id="nn-label"),
            dcc.Slider(id="n-neighbors", min=5, max=100, step=5, value=15,
                       marks=None, tooltip={"placement": "bottom"}),
        ]),
        html.Div(className="control", children=[
            html.Label(id="md-label"),
            dcc.Slider(id="min-dist", min=0.0, max=0.99, step=0.05, value=0.1,
                       marks=None, tooltip={"placement": "bottom"}),
        ]),
        html.Div(className="control", children=[
            html.Label(id="mcs-label"),
            dcc.Slider(id="min-cluster-size", min=5, max=150, step=5, value=25,
                       marks=None, tooltip={"placement": "bottom"}),
        ]),
        html.Div(className="control", children=[
            html.Label(id="ms-label"),
            dcc.Slider(id="min-samples", min=0, max=50, step=1, value=0,
                       marks=None, tooltip={"placement": "bottom"}),
        ]),
        html.Button("Recompute", id="recompute", n_clicks=0, className="recompute"),
        html.Div(className="control", children=[
            dcc.Checklist(
                id="show-hulls",
                options=[{"label": " Show cluster hulls (may slow hover)", "value": "on"}],
                value=[],
                className="hull-toggle",
            ),
        ]),
        html.Div(id="status", className="status"),
        html.H3("Categories"),
        html.Div(id="legend", className="legend"),
    ]),
    html.Div(className="graph-wrap", children=[
        dcc.Loading(dcc.Graph(
            id="scatter3d",
            style={"height": "100vh"},
            config={"scrollZoom": True, "displaylogo": False},
        ), type="default"),
    ]),
    dcc.Store(id="hover-attach"),
])


@app.callback(
    Output("nn-label", "children"),
    Output("md-label", "children"),
    Output("mcs-label", "children"),
    Output("ms-label", "children"),
    Input("n-neighbors", "value"),
    Input("min-dist", "value"),
    Input("min-cluster-size", "value"),
    Input("min-samples", "value"),
)
def _labels(nn, md, mcs, ms):
    ms_txt = "auto" if int(ms) == 0 else str(int(ms))
    return (
        f"UMAP n_neighbors: {int(nn)}",
        f"UMAP min_dist: {float(md):.2f}",
        f"HDBSCAN min_cluster_size: {int(mcs)}",
        f"HDBSCAN min_samples: {ms_txt}",
    )


@app.callback(
    Output("scatter3d", "figure"),
    Output("legend", "children"),
    Output("status", "children"),
    Input("recompute", "n_clicks"),
    Input("source", "value"),
    Input("show-hulls", "value"),
    State("n-neighbors", "value"),
    State("min-dist", "value"),
    State("min-cluster-size", "value"),
    State("min-samples", "value"),
)
def _render(_n_clicks, source, show_hulls, nn, md, mcs, ms):
    if load_source(source) is None:
        msg = f"No cache for '{source}'. Run: python visualization/description_embedder.py"
        return go.Figure(), [], msg
    res = reduce_and_cluster(source, nn, md, mcs, ms)
    labels = res["labels"]
    n_clusters = len(set(labels.tolist()) - {NOISE_LABEL})
    n_noise = int((labels == NOISE_LABEL).sum())
    fig = build_figure(source, res["coords"], labels, show_hulls=bool(show_hulls))
    legend = build_legend(source)
    status = f"{len(labels)} points · {n_clusters} clusters · {n_noise} noise"
    return fig, legend, status


# Attach hover + click handlers to sidebar legend items.
#   * hover  -> temporary preview: highlight that category, dim the rest
#   * click  -> persistent isolate: add the category to the isolation set
#              (multiple categories stay highlighted together); click a
#              category again to remove just that one from the set.
# Uses ONE delegated listener bound to the document (survives figure/legend
# re-renders, which replace the .legend-item nodes each time).
app.clientside_callback(
    """
    function(fig, legendChildren) {
        function gdEl() {
            // In Dash, the element with the graph id is a wrapper; the actual
            // Plotly graph div (the one carrying `.data` and used by Plotly API)
            // is the inner `.js-plotly-plot` node.
            const wrap = document.getElementById('scatter3d');
            if (!wrap) { return null; }
            if (wrap.data) { return wrap; }
            return wrap.querySelector('.js-plotly-plot');
        }
        function pointTraces(gd) {
            const idx = [];
            gd.data.forEach((t, i) => {
                if (t.meta && t.meta.kind === 'points') idx.push(i);
            });
            return idx;
        }
        function catOf(gd, i) { return gd.data[i].meta ? gd.data[i].meta.category : null; }

        // `activeCats` is a Set of locked/isolated categories. `previewCat`
        // is an optional transient hover category shown when nothing is locked.
        function applyOpacity(activeCats, previewCat) {
            const gd = gdEl();
            if (!gd || !gd.data || !window.Plotly) { return; }
            const idx = pointTraces(gd);
            if (!idx.length) { return; }
            const hasLock = activeCats && activeCats.size > 0;
            const ops = idx.map(i => {
                const cat = catOf(gd, i);
                if (hasLock) {
                    return activeCats.has(cat) ? 0.95 : 0.03;
                }
                if (previewCat) {
                    return cat === previewCat ? 0.95 : 0.03;
                }
                return 0.9;
            });
            window.Plotly.restyle(gd, {'marker.opacity': ops}, idx);
        }

        function syncActiveClasses() {
            document.querySelectorAll('.legend-item').forEach(el => {
                el.classList.toggle('active',
                    window._isoSet.has(el.getAttribute('data-category')));
            });
        }

        if (window._isoSet === undefined) { window._isoSet = new Set(); }

        // Bind delegated listeners exactly once.
        if (!window._legendDelegated) {
            window._legendDelegated = true;

            document.addEventListener('mouseover', (e) => {
                const item = e.target.closest && e.target.closest('.legend-item');
                if (!item) { return; }
                if (window._isoSet.size === 0) {
                    applyOpacity(window._isoSet, item.getAttribute('data-category'));
                }
            });
            document.addEventListener('mouseout', (e) => {
                const item = e.target.closest && e.target.closest('.legend-item');
                if (!item) { return; }
                // Only reset when leaving the legend area entirely.
                const to = e.relatedTarget;
                if (to && to.closest && to.closest('.legend-item')) { return; }
                applyOpacity(window._isoSet, null);
            });
            document.addEventListener('click', (e) => {
                const item = e.target.closest && e.target.closest('.legend-item');
                if (!item) { return; }
                const cat = item.getAttribute('data-category');
                // Toggle this category in/out of the isolation set.
                if (window._isoSet.has(cat)) {
                    window._isoSet.delete(cat);
                } else {
                    window._isoSet.add(cat);
                }
                syncActiveClasses();
                applyOpacity(window._isoSet, null);
            });
        }

        // Re-apply lock after any figure/legend rebuild.
        syncActiveClasses();
        applyOpacity(window._isoSet, null);
        return '';
    }
    """,
    Output("hover-attach", "data"),
    Input("scatter3d", "figure"),
    Input("legend", "children"),
)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    if not _sources:
        logger.warning("No embedding cache found. Run description_embedder.py first.")
    app.run(debug=False, host="127.0.0.1", port=8050)

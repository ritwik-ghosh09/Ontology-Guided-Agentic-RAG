"""Dash GUI for the graph-only retrieval test harness.

Run from the repo root:

    python retrieval_test/app.py

then open http://127.0.0.1:8060
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dash import Dash, Input, Output, State, dash_table, dcc, html

from retrieval_test.graph_retriever import GraphRetriever

_STATE: dict = {}


def _retriever() -> GraphRetriever:
    if "r" not in _STATE:
        _STATE["r"] = GraphRetriever()
    return _STATE["r"]


COLUMNS = [
    {"name": "#", "id": "rank"},
    {"name": "Score", "id": "score"},
    {"name": "Title", "id": "title"},
    {"name": "Year", "id": "year"},
    {"name": "Category", "id": "category"},
    {"name": "Matched concepts", "id": "concepts"},
    {"name": "Path", "id": "path"},
]

app = Dash(__name__)

app.layout = html.Div(
    style={"maxWidth": 1250, "margin": "auto", "padding": 24,
           "fontFamily": "system-ui, sans-serif"},
    children=[
        html.H2("Graph-Only Retrieval Test", style={"marginBottom": 4}),
        html.P(
            "Neo4j :MetaTheme ontology as the sole retriever to test determinism ",
            style={"color": "#555", "marginTop": 0},
        ),
        html.Div([
            dcc.Input(
                id="query-input", type="text",
                placeholder="z. B. 'Industrialisierung und Urbanisierung' "
                            "oder 'what caused the rise of public health?'",
                style={"width": "72%", "padding": 8, "fontSize": 15}),
            html.Button("Search", id="search-btn", n_clicks=0,
                        style={"padding": "8px 22px", "fontSize": 15,
                               "marginLeft": 8, "cursor": "pointer"}),
        ], style={"marginBottom": 16}),
        html.Div(id="status", style={"color": "#555", "marginBottom": 8}),
        html.Div(id="seeds", style={"marginBottom": 16}),
        dash_table.DataTable(
            id="results",
            columns=COLUMNS,
            page_size=20,
            style_cell={"textAlign": "left", "padding": 6, "fontSize": 13,
                        "whiteSpace": "normal", "height": "auto"},
            style_header={"fontWeight": "bold", "backgroundColor": "#f4f4f4"},
            style_data_conditional=[
                {"if": {"column_id": "rank"}, "width": 40},
                {"if": {"column_id": "score"}, "width": 70},
                {"if": {"column_id": "year"}, "width": 60},
                {"if": {"column_id": "category"}, "width": 110},
                {"if": {"column_id": "path"}, "fontSize": 11, "color": "#777"},
            ],
        ),
    ],
)


@app.callback(
    Output("status", "children"),
    Output("seeds", "children"),
    Output("results", "data"),
    Input("search-btn", "n_clicks"),
    Input("query-input", "n_submit"),
    State("query-input", "value"),
    prevent_initial_call=True,
)
def search(n_clicks, n_submit, query):
    query = (query or "").strip()
    if not query:
        return "Enter a query.", [], []
    try:
        res = _retriever().retrieve(query)
    except Exception as exc:
        return f"Error: {exc}", [], []
    if not res["seeds"]:
        return ("No matching seed concepts found in the ontology for this "
                "query (lexical match only — no embedding fallback in this "
                "test harness)."), [], []
    status = (f"{len(res['seeds'])} seed concept(s), "
              f"{res['n_nodes_reached']} ontology nodes reached, "
              f"{res['n_files_scored']} files scored — "
              f"{res['elapsed_ms']} ms")
    seeds = html.Div([
        html.Span(f"{s['concept']}  ({s['score']})",
                  style={"display": "inline-block", "margin": "2px 6px 2px 0",
                         "padding": "3px 10px", "borderRadius": 12,
                         "backgroundColor": "#e8f0fe", "fontSize": 13})
        for s in res["seeds"]
    ])
    return status, seeds, res["files"]


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8060, debug=False)

"""
Visualize the DTA ontology as an interactive HTML graph using pyvis.

Nodes: categories (large), subcategories (medium), documents (small)
Edges: rdfs:subClassOf, belongsToSubcategory
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pyvis.network import Network
from ontology.query_helpers import OntologyManager

OUTPUT_HTML = Path(__file__).resolve().parent / "dta_ontology_graph.html"

# Colors per category
CATEGORY_COLORS = {
    "Belletristik": "#ec7411",
    "Gebrauchsliteratur": "#2471a3",
    "Wissenschaft": "#1e8449",
    "Zeitung": "#d4ac0d",
}


def build_graph(
    show_documents: bool = False,
    max_docs_per_subcat: int = 5,
    output_path: Path = OUTPUT_HTML,
):
    """
    Build a pyvis interactive graph from the DTA ontology.

    Args:
        show_documents: If True, include document nodes (can be very large)
        max_docs_per_subcat: Max document nodes per subcategory (if show_documents)
        output_path: Where to save the HTML file
    """
    mgr = OntologyManager()
    net = Network(
        height="1200px",
        width="100%",
        directed=True,
        bgcolor="#ffffff",
        font_color="#1a1a1a",
        notebook=False,
    )
    net.barnes_hut(gravity=-8000, central_gravity=0.3, spring_length=100)

    # Root node
    net.add_node(
        "DTA Corpus",
        label="DTA Corpus",
        color="#38033f",
        size=60,
        shape="diamond",
        font={"size": 32, "color": "#ffffff"},
    )

    categories = mgr.get_all_categories()

    for cat in categories:
        color = CATEGORY_COLORS.get(cat, "#95a5a6")
        cat_id = f"cat:{cat}"
        doc_count = mgr.get_document_count(category=cat)

        net.add_node(
            cat_id,
            label=f"{cat}\n({doc_count} docs)",
            color=color,
            size=65,
            shape="ellipse",
            font={"size": 28, "color": "#ffffff"},
        )
        net.add_edge("DTA Corpus", cat_id, color="#7f8c8d", width=2.5)

        subcats = mgr.get_subcategories(cat)
        for sub in subcats:
            sub_id = f"sub:{cat}/{sub}"
            sub_count = mgr.get_document_count(category=cat, subcategory=sub)

            net.add_node(
                sub_id,
                label=f"{sub}\n({sub_count})",
                color={"background": color, "border": "#2c3e50"},
                size=45,
                shape="box",
                font={"size": 22, "color": "#1a1a1a"},
                borderWidth=1,
            )
            net.add_edge(cat_id, sub_id, color=color, width=1.5)

            if show_documents:
                docs = mgr.get_documents_by_filter(category=cat, subcategory=sub)
                for doc in docs[:max_docs_per_subcat]:
                    doc_id = f"doc:{doc['document_id']}"
                    label = doc.get("filename_stem", doc["document_id"])
                    year = doc.get("year", "")
                    net.add_node(
                        doc_id,
                        label=f"{label}\n({year})" if year else label,
                        color=color,
                        size=18,
                        shape="dot",
                        font={"size": 14, "color": "#34495e"},
                    )
                    net.add_edge(sub_id, doc_id, color="#bdc3c7", width=0.5)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    net.save_graph(str(output_path))
    _inject_controls(output_path)
    print(f"Graph saved to {output_path}")
    print(f"  Categories: {len(categories)}")
    print(f"  Open in browser: file://{output_path.resolve()}")


SLIDER_HTML = """
<div id="controls" style="
    position: fixed; top: 18px; right: 18px; z-index: 999;
    background: #f8f9fa; border: 1.5px solid #ced4da;
    border-radius: 10px; padding: 16px 20px;
    font-family: Arial, sans-serif; font-size: 14px;
    box-shadow: 0 4px 16px rgba(0,0,0,0.13); min-width: 220px;">
  <strong style="font-size:15px;">Graph Controls</strong>
  <hr style="margin:10px 0; border:none; border-top:1px solid #dee2e6;">
  <label style="display:block; margin-bottom:6px;">
    Edge Length: <span id="edge-len-val">250</span>px
  </label>
  <input id="edge-len" type="range" min="50" max="800" value="250" step="10"
    style="width:100%; accent-color:#2471a3;"
    oninput="
      document.getElementById('edge-len-val').textContent = this.value;
      window._dtaNetwork && window._dtaNetwork.setOptions({physics:{barnesHut:{springLength: +this.value}}});
    ">
  <label style="display:block; margin-top:12px; margin-bottom:6px;">
    Gravity (child pull): <span id="grav-val">0.05</span>
  </label>
  <input id="grav" type="range" min="1" max="100" value="5" step="1"
    style="width:100%; accent-color:#c0392b;"
    oninput="
      var v = (+this.value / 100).toFixed(2);
      document.getElementById('grav-val').textContent = v;
      window._dtaNetwork && window._dtaNetwork.setOptions({physics:{barnesHut:{springConstant: +v}}});
    ">
  <button onclick="window._dtaNetwork && window._dtaNetwork.fit();"
    style="margin-top:14px; width:100%; padding:6px; border:1px solid #adb5bd;
           border-radius:6px; background:#fff; cursor:pointer; font-size:13px;">
    &#x27F3; Fit to Screen
  </button>
</div>
"""  # noqa: E501


def _inject_controls(html_path: Path) -> None:
    """Inject the floating controls panel and expose the vis network globally."""
    html = html_path.read_text(encoding="utf-8")

    # Expose pyvis's local `network` variable on window so the sliders can reach it.
    # pyvis assigns: `var network = new vis.Network(...)`
    html = html.replace(
        "var network = new vis.Network(",
        "window._dtaNetwork = new vis.Network(",
        1,
    )

    # Insert the control panel right after <body>
    html = html.replace("<body>", "<body>" + SLIDER_HTML, 1)
    html_path.write_text(html, encoding="utf-8")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Visualize DTA Ontology")
    parser.add_argument("--docs", action="store_true", help="Include document nodes")
    parser.add_argument("--max-docs", type=int, default=5, help="Max docs per subcategory")
    args = parser.parse_args()

    build_graph(show_documents=args.docs, max_docs_per_subcat=args.max_docs)

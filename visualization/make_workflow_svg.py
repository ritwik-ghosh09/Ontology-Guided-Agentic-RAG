"""Paper version of the 'Ontology-Guided Retrieval v4.3' workflow artifact:
white background, steps 5 (walk) + 6 (post-walk gates) merged, later steps
renumbered, inline presentation attributes (no CSS / web fonts)."""
from xml.sax.saxutils import escape

OUT = str(__import__("pathlib").Path(__file__).resolve().parent / "ontology_retrieval_workflow_v4.3.svg")

SHIFT = 56                      # height saved by merging steps 5 + 6
def sy(y): return y - SHIFT if y >= 700 else y

FONT = "Helvetica, Arial, 'Liberation Sans', sans-serif"
C = dict(bg="#ffffff", lane_a="#eef1f3", lane_b="#f6f8f9", ink="#16202a", ink2="#3b4855",
         muted="#5f6b77", line="#d2d9dd", strong="#a7b2bb", accent="#1c5a9c",
         accent_soft="#e2ecf7", band="#dfe8f1", head="#ffffff")
CHIP = {"AURA": ("#0d7062", 40), "DESC": ("#3c4ca3", 40), "CONC": ("#74479f", 40),
        "RAW": ("#9a5c0c", 34), "LLM": ("#a8324f", 32), "PROBE": (None, 44)}

W = 1320
LANE_BOTTOM = 1814 - SHIFT
o = []
def t(x, y, s, size=11.5, fill=C["ink2"], weight=None, anchor="start", italic=False, extra=""):
    a = f' font-weight="{weight}"' if weight else ""
    a += ' font-style="italic"' if italic else ""
    o.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" text-anchor="{anchor}"{a}{extra}>{s}</text>')

def chip(kind, x, y):
    col, w = CHIP[kind]
    if col:
        o.append(f'<rect x="{x}" y="{y}" width="{w}" height="15" rx="3" fill="{col}"/>')
        t(x + w / 2, y + 10.8, kind, size=9, fill="#ffffff", weight=600, anchor="middle", extra=' letter-spacing="0.5"')
    else:
        o.append(f'<rect x="{x}" y="{y}" width="{w}" height="15" rx="3" fill="none" stroke="{C["accent"]}" stroke-width="1"/>')
        t(x + w / 2, y + 10.8, kind, size=9, fill=C["accent"], weight=600, anchor="middle", extra=' letter-spacing="0.5"')
    return w

o.append(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} H" width="{W}" height="H" font-family="{FONT}">')
o.append('<title>Ontology-guided retrieval workflow (Ontology v4.3)</title>')
o.append('<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
         f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{C["ink2"]}"/></marker></defs>')
o.append(f'<rect x="0" y="0" width="{W}" height="H" fill="{C["bg"]}"/>')

# ---- swimlanes
lanes = [(16, 160, "Question &amp; answer", "chat UI · FastAPI · SSE"),
         (184, 196, "Orchestrator", "plans · fans out · triages"),
         (388, 248, "Graph_Retriever", "ontology lane"),
         (644, 212, "Reflector", "LLM judge"),
         (864, 236, "Vector_Retriever", "Layer 1 · fusion · Layer 2"),
         (1108, 196, "Generator", "grounded answer")]
for i, (x, w, title, sub) in enumerate(lanes):
    o.append(f'<rect x="{x}" y="56" width="{w}" height="{LANE_BOTTOM - 56}" rx="8" fill="{C["lane_a"] if i % 2 == 0 else C["lane_b"]}"/>')
    o.append(f'<rect x="{x}" y="8" width="{w}" height="42" rx="8" fill="{C["head"]}" stroke="{C["line"]}"/>')
    t(x + w / 2, 26, title, size=13, fill=C["ink"], weight=600, anchor="middle")
    t(x + w / 2, 41, sub, size=10.5, fill=C["muted"], anchor="middle")

# ---- phase bands
def band(y, h, label, cy=None):
    o.append(f'<rect x="16" y="{y}" width="1288" height="{h}" rx="10" fill="{C["band"]}" fill-opacity="0.55"/>')
    cy = cy if cy is not None else y + h / 2
    t(0, 0, label, size=10.5, fill=C["accent"], weight=600, anchor="middle",
      extra=f' letter-spacing="1.5" transform="translate(100,{cy}) rotate(-90)"')
band(184, 912 - SHIFT, "GRAPH PHASE · ALL TODOs BATCHED")
band(sy(1110), 410, "PER TODO · CONCURRENT")
band(sy(1540), 264, "GENERATION", cy=(sy(1540) + sy(1696)) / 2)

# ---- flows
def flow(pts, alt=False):
    d = " ".join(("M" if i == 0 else "L") + f"{x},{sy(y)}" for i, (x, y) in enumerate(pts))
    dash = ' stroke-dasharray="5 4"' if alt else ""
    o.append(f'<path d="{d}" fill="none" stroke="{C["ink2"]}" stroke-width="1.4"{dash} marker-end="url(#arr)"/>')
def flabel(x, y, s, anchor="middle"):
    t(x, sy(y), s, size=10.5, fill=C["muted"], anchor=anchor, italic=True)

flow([(166, 98), (194, 98)])
flow([(282, 172), (282, 230), (398, 230)])
flow([(512, 264), (512, 284)])
flow([(626, 346), (750, 346), (750, 384)])
flow([(750, 492), (750, 542), (626, 542)]); flabel(758, 528, "seeds", "start")
o.append(f'<path d="M512,688 L512,710" fill="none" stroke="{C["ink2"]}" stroke-width="1.4" marker-end="url(#arr)"/>')
flow([(626, 812), (654, 812)])
flow([(750, 858), (750, 924), (626, 924)])
flow([(512, 958), (512, 980)])
flow([(626, 1026), (654, 1026)])
flow([(750, 1088), (750, 1104), (282, 1104), (282, 1128)]); flabel(512, 1098, "graph picks per TODO")
flow([(370, 1170), (874, 1170)], alt=True); flabel(622, 1162, "alternate: lane off or no picks")
flow([(982, 1236), (982, 1268)], alt=True)
flow([(282, 1212), (282, 1330), (874, 1330)]); flabel(512, 1322, "prior")
flow([(982, 1392), (982, 1460), (846, 1460)]); flabel(990, 1452, "top 20 chunks", "start")
flow([(654, 1460), (370, 1460)]); flabel(512, 1452, "scored chunks")
flow([(282, 1522), (282, 1556)])
flow([(370, 1590), (1118, 1590)]); flabel(750, 1582, "best chunks")
flow([(1206, 1664), (1206, 1696)])
flow([(1118, 1742), (166, 1742)]); flabel(750, 1734, "streamed answer")

# ---- stages: (x, y, w, h, num, title, lines, chips, style)
stages = [
    (26, 64, 140, 68, None, "Question", ["chat UI · FastAPI", "session memory"], [], ""),
    (194, 64, 176, 108, "1", "Decompose", ["≤ 4 TODOs, one per event", "causal intent per TODO", "person names"], ["LLM"], ""),
    (398, 196, 228, 68, "2", "S0 filters", ["decade buckets (regex, no LLM)", "author names from step 1"], [], ""),
    (398, 284, 228, 124, "3", "Nominate parents", ["LLM catalog read · ≤ 10", "concept vectors · top 10",
        "chunk probe · top 20 raw chunks", "query–file cosines → weights"], ["LLM", "CONC", "RAW", "DESC", "AURA"], ""),
    (654, 384, 192, 108, "4", "Seed arbitration", ["≤ 3 parents, by definition", "+ vector score, probe hits",
        "low confidence → consensus"], ["LLM"], ""),
    (398, 498, 228, 190, "5", "Walk · Ontology v4.3 + gates", ["PPR · d = 0.85 · seeds start 0.15",
        "HAS_SUBTHEME ← sub-theme fit", "causal links follow the intent", "RELATES_TO forward: none, effects",
        "a link passes agreement × share", "the unused share dissipates", "post-walk: decade + author gates",
        "recall-safe skip"], ["AURA"], "accent"),
    (398, 766, 228, 92, "6", "Reflection pool", ["5 heaviest sub-themes", "+ 3 chunk-probe sub-themes"], ["PROBE"], ""),
    (654, 766, 192, 92, "7", "Child reflection", ["keeps ≤ 9 sub-themes", "+ walk mass, probe hits"], ["LLM"], ""),
    (398, 890, 228, 68, "8", "Boost + file scores", ["γ = 1 on kept sub-themes", "max(sub-theme, parent) × cos"], [], ""),
    (398, 980, 228, 92, "9", "Shortlists", ["per kept sub-theme: 5 by score", "+ 5 by chunk-probe hits"], ["PROBE"], ""),
    (654, 980, 192, 108, "10", "File selection", ["≤ 6 files per sub-theme", "Descriptions + walk score,",
        "probe hits per file"], ["LLM"], ""),
    (194, 1128, 176, 84, "11", "Prior", ["graph picks of step 10", "rank weights, no fusion", "no picks → Layer 1"], [], ""),
    (874, 1128, 216, 108, "11′", "Layer 1 · alternate", ["graph lane off or no picks", "cosine, 3,337 Descriptions",
        "S0 decade gate · top 40"], ["DESC"], "alt"),
    (874, 1268, 216, 124, "12", "Layer 2", ["raw chunks of prior files only", "Qwen3-4B MaxSim + BM25, RRF",
        "jina-reranker-v2, rank-fused", "+ prior boost → top 20"], ["RAW"], ""),
    (654, 1414, 192, 92, "13", "Tier-2 scoring", ["1–5 per chunk, raw text", "≤ 6 concurrent calls"], ["LLM"], ""),
    (194, 1414, 176, 108, "14", "Triage", ["keep chunks scored ≥ 3", "rescue ≤ 3: probe / BM25", "no re-retrieval"], ["PROBE"], ""),
    (194, 1556, 176, 68, "15", "Evidence set", ["20 chunks, round-robin", "across TODOs"], [], ""),
    (1118, 1556, 176, 108, "16", "Reasoning context", ["theme → sub-theme", "→ work → chunk", "+ ontology links"], ["AURA"], ""),
    (1118, 1696, 176, 92, "17", "Answer", ["strictly from the chunks", "[n] citations, streamed"], ["LLM"], ""),
    (26, 1696, 140, 68, None, "Answer", ["citations", "ontology path (SSE)"], [], ""),
]
for x, y, w, h, num, title, lines, chips, style in stages:
    y = sy(y)
    fill, stroke, sw, dash = C["head"], C["strong"], 1, ""
    if style == "accent":
        fill, stroke, sw = C["accent_soft"], C["accent"], 1.8
    if style == "alt":
        dash = ' stroke-dasharray="5 4"'
    o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{dash}/>')
    head = (f'<tspan fill="{C["accent"]}">{num}</tspan><tspan>  {escape(title)}</tspan>' if num else escape(title))
    o.append(f'<text x="{x + 10}" y="{y + 20}" font-size="13" font-weight="600" fill="{C["ink"]}" xml:space="preserve">{head}</text>')
    ly = y + 38
    for ln in lines:
        t(x + 10, ly, escape(ln)); ly += 16
    cx = x + 10
    for k in chips:
        cx += chip(k, cx, ly - 2) + 5

# ---- indexes & services
SY = 1850 - SHIFT
t(16, SY - 12, "INDEXES &amp; SERVICES", size=10.5, fill=C["accent"], weight=600, extra=' letter-spacing="1.5"')
stores = [("AURA", "Neo4j Aura · Ontology_v4", ["v4.3 · 66 parents, 191 sub-themes", "191 HAS_SUBTHEME, 39 links", "held in memory per process"]),
          ("DESC", "Qdrant Cloud · descriptions", ["3,337 work Descriptions", "jina-embeddings-v3, 1024-d", "steps 3 and 11′"]),
          ("CONC", "Qdrant · metatheme_concepts", ["243 theme vectors (v3.4)", "German + mixed jina-v3 vectors", "step 3"]),
          ("RAW", "Local Qdrant · chunks_raw", ["471,594 raw-text chunks", "Qwen3-Embedding-4B + BM25", "steps 3 and 12"]),
          ("LLM", "LLM gateway", ["one model for every agent", "selected: gpt-oss-120b (FAU)", "least-usage routing, failover"])]
for i, (k, title, lines) in enumerate(stores):
    x = 16 + i * 261
    o.append(f'<rect x="{x}" y="{SY}" width="244" height="104" rx="8" fill="{C["head"]}" stroke="{C["strong"]}"/>')
    chip(k, x + 12, SY + 12)
    t(x + 12, SY + 44, escape(title), size=13, fill=C["ink"], weight=600)
    for j, ln in enumerate(lines):
        t(x + 12, SY + 62 + 15 * j, escape(ln))

# ---- legend
LY = SY + 104 + 30
x = 16
def legend_text(s):
    global x
    t(x, LY + 11, s, size=11.5, fill=C["ink2"]); x += 7.2 * len(s) * 0.86 + 22
for k, label in [("AURA", "Ontology graph"), ("DESC", "Description vectors"), ("CONC", "Theme vectors"),
                 ("RAW", "Raw-chunk index"), ("LLM", "Language-model call"),
                 ("PROBE", "Reuses the chunk-probe hits of step 3")]:
    x += chip(k, x, LY) + 7
    legend_text(label)
x = 16; LY += 26
o.append(f'<rect x="{x}" y="{LY}" width="22" height="14" rx="3" fill="{C["accent_soft"]}" stroke="{C["accent"]}" stroke-width="1.8"/>')
x += 29; legend_text("Ontology v4.3 walk")
o.append(f'<rect x="{x}" y="{LY}" width="22" height="14" rx="3" fill="{C["band"]}"/>')
x += 29; legend_text("Phase")
o.append(f'<path d="M{x},{LY + 7} L{x + 26},{LY + 7}" stroke="{C["ink2"]}" stroke-width="1.4" stroke-dasharray="5 4" marker-end="url(#arr)"/>')
x += 33; legend_text("Alternate path")

H = LY + 30
o.append("</svg>")
svg = "\n".join(o).replace('height="H"', f'height="{H}"').replace("0 0 1320 H", f"0 0 1320 {H}")
open(OUT, "w", encoding="utf-8").write('<?xml version="1.0" encoding="UTF-8"?>\n' + svg + "\n")
print(OUT, "height", H, "legend ends at x", round(x))

"""Paper figure: the Ontology v2 snapshot — 66 parent concepts, 23 causal links.

v2 is the flat (childless) ontology kept as the ablation arm against v4.3
(Enhanced-Ontology.md §14). The figure is drawn at 1:1 for an A4 paper: 160 mm
wide (the text width; a two-column figure* fits as well), node labels 7 pt,
link scores 6.5 pt — included at width=160mm every label keeps its size.

Every parent has its own colour: its ``theme_color`` from the v4.3 node
artifact (the project's 66-colour family palette, as in the chat UI and the
Neo4j views; the parents are the same nodes). A fill below 4.5:1 contrast
with the label ink is lightened just enough and keeps its original colour as
the outline. A link shows its agreement_score — the walk passes d × score of
the link's share of the source's out-flow and dissipates the rest;
INFLUENCES solid, PRECONDITION_OF dashed, arrows from cause to effect.

Outputs (one geometry, three renderers):
  visualization/ontology_v2_snapshot.svg  inline attributes only, no CSS, no
      markers (arrowheads are polygons), so svg2tikz / Inkscape convert it
  visualization/ontology_v2_snapshot.tex  native TikZ twin: \\input it inside
      a figure (needs tikz + \\usetikzlibrary{arrows.meta})
  --preview PATH                          PNG rendered with matplotlib

Run:  .venv/bin/python visualization/make_v2_snapshot_figure.py
          [--preview /tmp/v2_snapshot.png]
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from xml.sax.saxutils import escape

REPO = Path(__file__).resolve().parent.parent
SNAPSHOT = REPO / "visualization/concept_pipeline/out/v2"
PALETTE = REPO / "visualization/concept_pipeline/out/v4_3/v4_nodes.json"
OUT_STEM = Path(__file__).resolve().parent / "ontology_v2_snapshot"

# ---- print geometry: 1 SVG user unit = 1 pt --------------------------------
PT_PER_MM = 72 / 25.4
PAGE_W_MM, MAX_H_MM = 160.0, 230.0
W = PAGE_W_MM * PT_PER_MM            # 453.54 pt
MARGIN = 2.0
FONT = "Helvetica, Arial, 'Liberation Sans', sans-serif"
LABEL_PT, LEADING = 7.0, 8.4
SCORE_PT, HEAD_PT, LEGEND_PT = 6.5, 7.5, 7.0
MIN_FONT_PT = 6.5
TEXT_MAX = 76.0                       # widest label line
MAX_LINES = 3
PAD_X, PAD_Y = 3.0, 2.6
NW = TEXT_MAX + 2 * PAD_X             # uniform node box width
VGAP = 8.0                            # between the nodes of one layer
COL_GAP, STACK_GAP, ROW_GAP = 10.0, 12.0, 16.0
GAP_WIDE, GAP_NARROW = 72.0, 36.0     # between layers (wide: many links)
GRID_COLS, GRID_VGAP = 5, 6.0
INK, MUTED, EDGE = "#16202a", "#3b4855", "#3b4855"
EDGE_W, OUTLINE_W, RX = 0.7, 0.6, 2.0
ARROW_L, ARROW_HW = 4.5, 1.8
DASH = (2.5, 1.5)
MIN_CONTRAST = 4.5
DAMPING = 0.85                        # agents/graph_walk.DAMPING
CAP = 0.358                           # cap-height / 2 (Helvetica-like), em
SCORE_T = (0.5, 0.62, 0.38, 0.72, 0.28, 0.8, 0.2, 0.86, 0.14)


# ---- text metrics (Liberation Sans = Helvetica/Arial metrics) -------------
_FP = None


def text_w(s: str, size: float) -> float:
    global _FP
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath

    if _FP is None:
        _FP = FontProperties(family="Liberation Sans")
    return TextPath((0, 0), s, size=size, prop=_FP).get_extents().width


def _tokens(label: str, hyphens: bool) -> list[str]:
    """Break points: spaces, and with ``hyphens`` also after a hyphen (a
    token ending in "-" joins the next one without a space)."""
    out = []
    for word in label.split():
        parts = word.split("-") if hyphens else [word]
        out += [p + "-" for p in parts[:-1]] + [parts[-1]]
    return [t for t in out if t]


def _join(tokens: list[str]) -> str:
    return "".join(t if t.endswith("-") else t + " " for t in tokens).strip()


def wrap(label: str, size: float = LABEL_PT, max_w: float | None = None
         ) -> list[str]:
    """Fewest lines (<= MAX_LINES) whose widest line fits ``max_w``; the
    most balanced split among those. Breaks at spaces; after a hyphen only
    when no space break fits."""
    max_w = TEXT_MAX if max_w is None else max_w
    for hyphens in (False, True):
        words = _tokens(label, hyphens)
        for n in range(1, min(MAX_LINES, len(words)) + 1):
            best = None
            for cuts in itertools.combinations(range(1, len(words)), n - 1):
                bounds = (0, *cuts, len(words))
                parts = [_join(words[a:b]) for a, b in zip(bounds, bounds[1:])]
                width = max(text_w(p, size) for p in parts)
                if width <= max_w and (best is None or width < best[0]):
                    best = (width, parts)
            if best:
                return best[1]
    raise ValueError(f"label does not fit {MAX_LINES} lines: {label!r}")


# ---- colour ----------------------------------------------------------------
def _rgb(h: str) -> tuple[float, float, float]:
    return tuple(int(h[i:i + 2], 16) / 255 for i in (1, 3, 5))


def _hex(rgb) -> str:
    return "#" + "".join(f"{round(min(max(c, 0), 1) * 255):02X}" for c in rgb)


def luminance(h: str) -> float:
    def lin(c):
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (lin(c) for c in _rgb(h))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a: str, b: str) -> float:
    la, lb = sorted((luminance(a), luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def mix(a: str, b: str, t: float) -> str:
    return _hex([x + (y - x) * t for x, y in zip(_rgb(a), _rgb(b))])


def node_colours(colour: str) -> tuple[str, str, bool]:
    """(fill, outline, lightened): the parent's colour as fill with a darker
    outline; a fill under MIN_CONTRAST is lightened toward white just enough
    and keeps the original colour as its outline."""
    if contrast(colour, INK) >= MIN_CONTRAST:
        return colour, mix(colour, "#000000", 0.25), False
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if contrast(mix(colour, "#FFFFFF", mid), INK) >= MIN_CONTRAST + 0.02:
            hi = mid
        else:
            lo = mid
    return mix(colour, "#FFFFFF", hi), colour, True


# ---- model -----------------------------------------------------------------
@dataclass
class Node:
    cid: str
    label: str
    lines: list[str]
    fill: str
    outline: str
    lightened: bool
    x: float = 0.0
    y: float = 0.0            # top-left of the box
    tex: str = ""             # TikZ colour key


@dataclass
class Edge:
    source: str
    target: str
    relation: str
    score: float
    p0: tuple = (0.0, 0.0)
    p1: tuple = (0.0, 0.0)
    t: float = 0.5
    label_box: tuple = (0.0, 0.0, 0.0, 0.0)


@dataclass
class Component:
    nodes: list[str]
    layers: list[list[str]] = field(default_factory=list)
    gap: float = GAP_NARROW
    pos: dict = field(default_factory=dict)     # cid -> (x, y) local
    w: float = 0.0
    h: float = 0.0


def load() -> tuple[dict[str, Node], list[Edge]]:
    manifest = json.loads((SNAPSHOT / "manifest.json").read_text())
    raw_nodes = json.loads(
        (SNAPSHOT / manifest["node_artifact"]).read_text())["nodes"]
    raw_edges = json.loads(
        (SNAPSHOT / manifest["edge_artifact"]).read_text())["edges"]
    palette = {n["concept_id"]: n.get("theme_color")
               for n in json.loads(PALETTE.read_text())["nodes"]}
    nodes = {}
    for n in raw_nodes:
        cid = n["concept_id"]
        colour = palette.get(cid)
        assert colour, f"no theme_color for {cid}"
        label = n["concept"].strip()
        label = label[0].upper() + label[1:]
        fill, outline, light = node_colours(colour)
        nodes[cid] = Node(cid, label, wrap(label), fill, outline, light)
    edges = [Edge(e["source"], e["target"], e["relation"],
                  float(e["agreement_score"])) for e in raw_edges]
    assert len(nodes) == manifest["n_nodes"] == 66, len(nodes)
    assert len(edges) == manifest["n_edges"] == 23, len(edges)
    assert len({palette[c] for c in nodes}) == len(nodes), "colours repeat"
    return nodes, edges


# ---- layout ----------------------------------------------------------------
def node_h(nodes: dict[str, Node]) -> float:
    return max(len(n.lines) for n in nodes.values()) * LEADING + 2 * PAD_Y


def components(nodes: dict[str, Node], edges: list[Edge]
               ) -> tuple[list[Component], list[str]]:
    parent = {c: c for c in nodes}

    def find(c):
        while parent[c] != c:
            parent[c] = parent[parent[c]]
            c = parent[c]
        return c

    for e in edges:
        parent[find(e.source)] = find(e.target)
    groups: dict[str, list[str]] = {}
    for c in nodes:
        groups.setdefault(find(c), []).append(c)
    linked = [Component(sorted(g)) for g in groups.values() if len(g) > 1]
    linked.sort(key=lambda k: (-len(k.nodes),
                               min(nodes[c].label.casefold() for c in k.nodes)))
    isolated = sorted((c for g in groups.values() if len(g) == 1 for c in g),
                      key=lambda c: nodes[c].label.casefold())
    return linked, isolated


def _crossings(order_a, order_b, pairs) -> int:
    pa = {c: i for i, c in enumerate(order_a)}
    pb = {c: i for i, c in enumerate(order_b)}
    es = [(pa[u], pb[v]) for u, v in pairs if u in pa and v in pb]
    return sum(1 for (a, b), (c, d) in itertools.combinations(es, 2)
               if (a - c) * (b - d) < 0)


def _span(order_a, order_b, pairs) -> float:
    pa = {c: i - (len(order_a) - 1) / 2 for i, c in enumerate(order_a)}
    pb = {c: i - (len(order_b) - 1) / 2 for i, c in enumerate(order_b)}
    return sum(abs(pa[u] - pb[v]) for u, v in pairs if u in pa and v in pb)


def layout_component(comp: Component, edges: list[Edge],
                     nodes: dict[str, Node], nh: float) -> None:
    members = set(comp.nodes)
    pairs = [(e.source, e.target) for e in edges if e.source in members]
    level = {c: 0 for c in comp.nodes}
    for _ in range(len(members)):                  # longest path from sources
        for u, v in pairs:
            level[v] = max(level[v], level[u] + 1)
    depth = max(level.values()) + 1
    def total_crossings(lays):
        return sum(_crossings(lays[i], lays[i + 1], pairs)
                   for i in range(depth - 1))

    # start from the best DFS order: a DFS along a caterpillar (a path with
    # leaves — the shape of the largest v2 component) that visits the leaves
    # first yields a crossing-free two-layer order, which the per-layer
    # exhaustive search below can only refine
    adj: dict[str, list[str]] = {c: [] for c in comp.nodes}
    for u, v in pairs:
        adj[u].append(v)
        adj[v].append(u)
    best = None
    for start in sorted(comp.nodes):
        seen, rank, stack = set(), {}, [start]
        while stack:
            c = stack.pop()
            if c in seen:
                continue
            seen.add(c)
            rank[c] = len(rank)
            # leaves first: push the highest-degree neighbours first
            stack.extend(sorted((n for n in adj[c] if n not in seen),
                                key=lambda n: (len(adj[n]), n), reverse=True))
        lays = [sorted((c for c in comp.nodes if level[c] == i),
                       key=lambda c: rank[c]) for i in range(depth)]
        key = (total_crossings(lays), start)
        if best is None or key < best[0]:
            best = (key, lays)
    layers = best[1]

    def cost(i, order):
        k = 0.0
        if i > 0:
            k += 1000 * _crossings(layers[i - 1], order, pairs) + _span(
                layers[i - 1], order, pairs)
        if i + 1 < depth:
            k += 1000 * _crossings(order, layers[i + 1], pairs) + _span(
                order, layers[i + 1], pairs)
        return k

    for _ in range(4):                             # exhaustive per layer
        for i in list(range(depth)) + list(range(depth - 2, -1, -1)):
            if len(layers[i]) <= 8:
                layers[i] = list(min(
                    itertools.permutations(layers[i]),
                    key=lambda o: (cost(i, o),
                                   [nodes[c].label.casefold() for c in o])))
    comp.layers = layers
    between = max(sum(1 for u, v in pairs if level[u] == i)
                  for i in range(depth - 1))
    comp.gap = GAP_WIDE if between >= 6 else GAP_NARROW

    # vertical: the largest layer on slots, the others at their neighbours'
    # mean height (then spaced), so a hub sits level with its links
    pitch = nh + VGAP
    ys: dict[str, float] = {}
    big = max(range(depth), key=lambda i: (len(layers[i]), -i))
    for k, c in enumerate(layers[big]):
        ys[c] = k * pitch
    order = sorted(range(depth), key=lambda i: abs(i - big))[1:]
    for i in order:
        if len(layers[i]) == len(layers[big]):     # same size: aligned slots
            for k, c in enumerate(layers[i]):
                ys[c] = k * pitch
            continue
        want = []
        for c in layers[i]:
            nb = [ys[v] for u, v in pairs if u == c and v in ys] + \
                 [ys[u] for u, v in pairs if v == c and u in ys]
            want.append(sum(nb) / len(nb) if nb else 0.0)
        y_prev = -math.inf
        placed = []
        for c, wy in zip(layers[i], want):
            y = max(wy, y_prev + pitch)
            placed.append(y)
            y_prev = y
        shift = max(0.0, (placed[-1] - want[-1]) / 2) if placed else 0.0
        shift = min(shift, placed[0]) if placed else 0.0
        for c, y in zip(layers[i], placed):
            ys[c] = y - shift
    top = min(ys.values())
    for i, layer in enumerate(layers):
        for c in layer:
            comp.pos[c] = (i * (NW + comp.gap), ys[c] - top)
    comp.w = depth * NW + (depth - 1) * comp.gap
    comp.h = max(y for _, y in comp.pos.values()) + nh


@dataclass
class Figure:
    nodes: dict[str, Node]
    edges: list[Edge]
    nh: float
    h: float = 0.0
    shapes: list = field(default_factory=list)   # display list
    headings: list = field(default_factory=list)  # (x, y, text)
    legend: list = field(default_factory=list)    # display items


def place(nodes: dict[str, Node], edges: list[Edge]) -> Figure:
    nh = node_h(nodes)
    fig = Figure(nodes, edges, nh)
    linked, isolated = components(nodes, edges)
    for comp in linked:
        layout_component(comp, edges, nodes, nh)
    n_linked = sum(len(c.nodes) for c in linked)
    rel_counts: dict[str, int] = {}
    for e in edges:
        rel_counts[e.relation] = rel_counts.get(e.relation, 0) + 1

    y = MARGIN + HEAD_PT
    fig.headings.append((MARGIN, y, (
        f"Parent concepts with a causal link ({n_linked} of {len(nodes)})"
        f" · {len(edges)} links, arrow = cause → effect")))
    y += 9.0
    usable = W - 2 * MARGIN

    def put(comp, ox, oy):
        for c, (x, yy) in comp.pos.items():
            nodes[c].x, nodes[c].y = ox + x, oy + yy

    # row A: the largest component, the others stacked beside it
    a_top, lead = y, linked[0]
    put(lead, MARGIN, a_top)
    rx = MARGIN + lead.w + COL_GAP
    stack, rest = [], []
    for comp in linked[1:]:
        fits_w = comp.w <= W - MARGIN - rx
        fits_h = sum(c.h for c in stack) + STACK_GAP * len(stack) + comp.h \
            <= lead.h
        (stack if fits_w and fits_h else rest).append(comp)
    if stack:
        free = lead.h - sum(c.h for c in stack)
        gap = free / (len(stack) - 1) if len(stack) > 1 else 0.0
        sy = a_top if len(stack) > 1 else a_top + free / 2
        for comp in stack:
            put(comp, rx, sy)
            sy += comp.h + gap
    y = a_top + lead.h + ROW_GAP

    # rows B: the remaining components left to right (a new row when one
    # does not fit), then the legend beside the last row or below it
    bx, b_bottom = MARGIN, y
    for comp in rest:
        if bx > MARGIN and bx + comp.w > W - MARGIN:
            bx, y = MARGIN, b_bottom + ROW_GAP
        put(comp, bx, y)
        bx += comp.w + COL_GAP
        b_bottom = max(b_bottom, y + comp.h)
    leg_x = bx + 4.0 if rest else MARGIN
    leg_w = W - MARGIN - leg_x
    if leg_w < 95:
        leg_x, leg_w, y = MARGIN, usable, b_bottom + ROW_GAP
    leg_bottom = build_legend(fig, leg_x, y, leg_w, rel_counts)
    y = max(b_bottom, leg_bottom) + ROW_GAP

    # band 2: parents without a link, alphabetical, row-major grid
    y += HEAD_PT
    fig.headings.append((MARGIN, y, (
        f"Parent concepts without a link ({len(isolated)} of {len(nodes)})")))
    y += 9.0
    cols = max(2, min(GRID_COLS, int((usable + 6.0) // (NW + 6.0))))
    pitch_x = (usable - NW) / (cols - 1)
    for k, c in enumerate(isolated):
        r, q = divmod(k, cols)
        nodes[c].x = MARGIN + q * pitch_x
        nodes[c].y = y + r * (nh + GRID_VGAP)
    rows = math.ceil(len(isolated) / cols)
    fig.h = y + rows * nh + (rows - 1) * GRID_VGAP + MARGIN
    route_edges(fig)
    return fig


def build_legend(fig: Figure, x: float, y: float, width: float,
                 rel_counts: dict[str, int]) -> float:
    """Line styles, the score sample and the dissipation note; returns the
    bottom y."""
    items = fig.legend
    sample = 16.0
    yy = y + LEGEND_PT
    for rel, dash in (("INFLUENCES", None), ("PRECONDITION_OF", DASH)):
        n = rel_counts.get(rel, 0)
        if not n:
            continue
        items.append(("line", x, yy - 2.4, x + sample - ARROW_L, yy - 2.4,
                      EDGE, EDGE_W, dash))
        items.append(("poly", arrow_pts((x, yy - 2.4), (x + sample, yy - 2.4)),
                      EDGE))
        items.append(("text", x + sample + 4, yy,
                      f"{rel} ({n} link{'s' if n != 1 else ''})",
                      LEGEND_PT, INK, None, "start"))
        yy += LEADING + 2.0
    s_w = text_w("0.67", SCORE_PT) + 2.4
    items.append(("rect", x + sample / 2 - s_w / 2, yy - SCORE_PT - 0.4,
                  s_w, SCORE_PT + 2.2, 0.0, "#FFFFFF", EDGE, 0.4))
    items.append(("text", x + sample / 2, yy, "0.67", SCORE_PT, INK, None,
                  "middle"))
    note = (f"agreement_score: the walk passes {DAMPING:g} × score of the "
            "link’s share; the rest dissipates")
    lines = wrap_free(note, LEGEND_PT, width - sample - 4)
    for k, line in enumerate(lines):
        items.append(("text", x + sample + 4, yy + k * LEADING, line,
                      LEGEND_PT, INK, None, "start"))
    yy += (len(lines) - 1) * LEADING + LEADING + 2.0
    lines = wrap_free("Colour = parent concept (66 colours)", LEGEND_PT,
                      width)
    for k, line in enumerate(lines):
        items.append(("text", x, yy + k * LEADING, line, LEGEND_PT, MUTED,
                      None, "start"))
    return yy + (len(lines) - 1) * LEADING + 2.0


def wrap_free(text: str, size: float, max_w: float) -> list[str]:
    lines, cur = [], ""
    for word in text.split():
        trial = f"{cur} {word}".strip()
        if cur and text_w(trial, size) > max_w:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    return lines + ([cur] if cur else [])


def arrow_pts(p0, p1) -> list[tuple[float, float]]:
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    n = math.hypot(dx, dy) or 1.0
    ux, uy = dx / n, dy / n
    bx, by = p1[0] - ux * ARROW_L, p1[1] - uy * ARROW_L
    return [p1, (bx - uy * ARROW_HW, by + ux * ARROW_HW),
            (bx + uy * ARROW_HW, by - ux * ARROW_HW)]


def box(n: Node, nh: float) -> tuple[float, float, float, float]:
    return n.x, n.y, n.x + NW, n.y + nh


def _overlap(a, b, pad=0.0) -> bool:
    return not (a[2] + pad <= b[0] or b[2] + pad <= a[0]
                or a[3] + pad <= b[1] or b[3] + pad <= a[1])


def _seg_hits_box(p, q, b) -> bool:
    """Segment p-q intersects the axis-aligned box b (Liang-Barsky)."""
    x0, y0 = p
    dx, dy = q[0] - x0, q[1] - y0
    t0, t1 = 0.0, 1.0
    for d, lo, hi, s in ((dx, b[0], b[2], x0), (dy, b[1], b[3], y0)):
        if abs(d) < 1e-12:
            if s < lo or s > hi:
                return False
            continue
        a, c = (lo - s) / d, (hi - s) / d
        t0, t1 = max(t0, min(a, c)), min(t1, max(a, c))
        if t0 > t1:
            return False
    return True


def route_edges(fig: Figure) -> None:
    """Ports spread along the box sides (ordered by the other end's height),
    straight links, score labels slid along the link to a free spot."""
    nodes, nh = fig.nodes, fig.nh

    def cy(c):
        return nodes[c].y + nh / 2

    def spread(k):
        step = min(4.0, (nh - 8.0) / (k - 1)) if k > 1 else 0.0
        return [(i - (k - 1) / 2) * step for i in range(k)]

    out_off, in_off = {}, {}
    for c in nodes:
        outs = sorted((e for e in fig.edges if e.source == c),
                      key=lambda e: (cy(e.target), nodes[e.target].x))
        for e, d in zip(outs, spread(len(outs))):
            out_off[id(e)] = d
        ins = sorted((e for e in fig.edges if e.target == c),
                     key=lambda e: (cy(e.source), nodes[e.source].x))
        for e, d in zip(ins, spread(len(ins))):
            in_off[id(e)] = d
    for e in fig.edges:
        s, t = nodes[e.source], nodes[e.target]
        assert t.x > s.x, f"link {e.source}->{e.target} runs backwards"
        e.p0 = (s.x + NW, cy(e.source) + out_off[id(e)])
        e.p1 = (t.x, cy(e.target) + in_off[id(e)])

    boxes = [box(n, nh) for n in nodes.values()]
    placed: list[tuple] = []
    order = sorted(fig.edges, key=lambda e: (nodes[e.source].x, e.p0[1],
                                             e.p1[1]))
    for e in order:
        txt = f"{e.score:.2f}"
        lw, lh = text_w(txt, SCORE_PT) + 2.4, SCORE_PT + 2.2
        best = None
        for t in SCORE_T:
            px = e.p0[0] + (e.p1[0] - e.p0[0]) * t
            py = e.p0[1] + (e.p1[1] - e.p0[1]) * t
            lb = (px - lw / 2, py - lh / 2, px + lw / 2, py + lh / 2)
            if any(_overlap(lb, b, 0.8) for b in boxes) or \
                    any(_overlap(lb, p, 0.8) for p in placed):
                continue
            hits = sum(1 for o in fig.edges if o is not e
                       and _seg_hits_box(o.p0, o.p1, lb))
            if best is None or hits < best[0]:
                best = (hits, t, lb)
            if hits == 0:
                break
        assert best, f"no free spot for the score of {e.source}->{e.target}"
        _, e.t, e.label_box = best
        placed.append(e.label_box)


# ---- display list → SVG / preview -----------------------------------------
def display_list(fig: Figure) -> list[tuple]:
    out: list[tuple] = []
    nh = fig.nh
    out.append(("rect", 0, 0, W, fig.h, 0, "#FFFFFF", None, 0))
    for x, y, s in fig.headings:
        out.append(("text", x, y, s, HEAD_PT, MUTED, 700, "start"))
    for e in fig.edges:
        tip = arrow_pts(e.p0, e.p1)
        base = ((tip[1][0] + tip[2][0]) / 2, (tip[1][1] + tip[2][1]) / 2)
        dash = DASH if e.relation == "PRECONDITION_OF" else None
        out.append(("line", *e.p0, *base, EDGE, EDGE_W, dash))
        out.append(("poly", tip, EDGE))
    for n in fig.nodes.values():
        out.append(("rect", n.x, n.y, NW, nh, RX, n.fill, n.outline,
                    OUTLINE_W))
        k = len(n.lines)
        for i, line in enumerate(n.lines):
            yb = n.y + nh / 2 + (i - (k - 1) / 2) * LEADING + CAP * LABEL_PT
            out.append(("text", n.x + NW / 2, yb, line, LABEL_PT, INK, None,
                        "middle"))
    for e in fig.edges:
        x0, y0, x1, y1 = e.label_box
        out.append(("rect", x0, y0, x1 - x0, y1 - y0, 0.0, "#FFFFFF", None, 0))
        out.append(("text", (x0 + x1) / 2, (y0 + y1) / 2 + CAP * SCORE_PT,
                    f"{e.score:.2f}", SCORE_PT, INK, None, "middle"))
    out.extend(fig.legend)
    return out


def _f(v: float) -> str:
    return f"{v:.2f}".rstrip("0").rstrip(".")


def to_svg(fig: Figure, items: list[tuple]) -> str:
    h_mm = fig.h / PT_PER_MM
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{PAGE_W_MM:g}mm" '
         f'height="{h_mm:.1f}mm" viewBox="0 0 {_f(W)} {_f(fig.h)}" '
         f'font-family="{FONT}">',
         "<title>Ontology v2 snapshot: 66 parent concepts, 23 causal links"
         "</title>",
         "<desc>Generated by visualization/make_v2_snapshot_figure.py from "
         "visualization/concept_pipeline/out/v2. Node "
         "colour = the parent's theme_color; link label = agreement_score."
         "</desc>"]
    for it in items:
        kind = it[0]
        if kind == "rect":
            _, x, y, w, h, rx, fill, stroke, sw = it
            a = f' rx="{_f(rx)}"' if rx else ""
            a += (f' stroke="{stroke}" stroke-width="{_f(sw)}"'
                  if stroke else "")
            o.append(f'<rect x="{_f(x)}" y="{_f(y)}" width="{_f(w)}" '
                     f'height="{_f(h)}"{a} fill="{fill}"/>')
        elif kind == "line":
            _, x1, y1, x2, y2, col, sw, dash = it
            d = (f' stroke-dasharray="{_f(dash[0])} {_f(dash[1])}"'
                 if dash else "")
            o.append(f'<line x1="{_f(x1)}" y1="{_f(y1)}" x2="{_f(x2)}" '
                     f'y2="{_f(y2)}" stroke="{col}" stroke-width="{_f(sw)}"'
                     f'{d}/>')
        elif kind == "poly":
            _, pts, col = it
            ps = " ".join(f"{_f(px)},{_f(py)}" for px, py in pts)
            o.append(f'<polygon points="{ps}" fill="{col}"/>')
        elif kind == "text":
            _, x, y, s, size, col, weight, anchor = it
            a = f' font-weight="{weight}"' if weight else ""
            a += f' text-anchor="{anchor}"' if anchor != "start" else ""
            o.append(f'<text x="{_f(x)}" y="{_f(y)}" font-size="{_f(size)}"'
                     f' fill="{col}"{a}>{escape(s)}</text>')
    o.append("</svg>")
    return "\n".join(o) + "\n"


def preview(fig: Figure, items: list[tuple], path: Path, dpi: int = 300):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle

    f = plt.figure(figsize=(W / 72, fig.h / 72), dpi=dpi)
    ax = f.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(fig.h, 0)
    ax.axis("off")
    for z, it in enumerate(items):          # draw in display-list order
        kind = it[0]
        zkw = {"zorder": z}
        if kind == "rect":
            _, x, y, w, h, rx, fill, stroke, sw = it
            kw = dict(facecolor=fill, edgecolor=stroke or "none",
                      linewidth=sw or 0, **zkw)
            if rx:
                ax.add_patch(FancyBboxPatch(
                    (x + rx, y + rx), w - 2 * rx, h - 2 * rx,
                    boxstyle=f"round,pad={rx}", **kw))
            else:
                ax.add_patch(Rectangle((x, y), w, h, **kw))
        elif kind == "line":
            _, x1, y1, x2, y2, col, sw, dash = it
            ax.plot([x1, x2], [y1, y2], color=col, linewidth=sw,
                    dashes=dash if dash else (None, None),
                    solid_capstyle="butt", **zkw)
        elif kind == "poly":
            ax.add_patch(Polygon(it[1], closed=True, facecolor=it[2],
                                 edgecolor="none", **zkw))
        elif kind == "text":
            _, x, y, s, size, col, weight, anchor = it
            ax.text(x, y, s, fontsize=size, color=col,
                    family="Liberation Sans",
                    weight="bold" if weight else "normal",
                    ha="center" if anchor == "middle" else "left",
                    va="baseline", **zkw)
    f.savefig(path, dpi=dpi, facecolor="white")
    plt.close(f)


# ---- TikZ twin ---------------------------------------------------------------
def _tex(s: str) -> str:
    rep = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
           "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
           "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
           # pdfLaTeX-safe forms of the SVG's typographic glyphs
           "\u00b7": r"$\cdot$", "\u2192": r"$\rightarrow$",
           "\u00d7": r"$\times$", "\u2019": "'"}
    return "".join(rep.get(ch, ch) for ch in s)


def to_tikz(fig: Figure) -> str:
    nh = fig.nh
    o = [
        "% Ontology v2 snapshot: 66 parent concepts, 23 causal links.",
        "% Generated by visualization/make_v2_snapshot_figure.py from",
        "% visualization/concept_pipeline/out/v2; same "
        "geometry as ontology_v2_snapshot.svg.",
        f"% Drawn at 1:1 for a {PAGE_W_MM:g} mm wide figure "
        f"({fig.h / PT_PER_MM:.0f} mm tall): labels {LABEL_PT:g} pt, scores "
        f"{SCORE_PT:g} pt.",
        "% Preamble: \\usepackage{tikz} \\usetikzlibrary{arrows.meta}",
        "% Use:      \\begin{figure}[p]\\centering"
        "\\input{ontology_v2_snapshot.tex}\\caption{...}\\end{figure}",
        "% Compile test (standalone):",
        "%   \\documentclass[tikz,border=2pt]{standalone}",
        "%   \\usetikzlibrary{arrows.meta}",
        "%   \\begin{document}\\input{ontology_v2_snapshot.tex}"
        "\\end{document}",
        f"\\definecolor{{vtwoink}}{{HTML}}{{{INK[1:].upper()}}}",
        f"\\definecolor{{vtwomuted}}{{HTML}}{{{MUTED[1:].upper()}}}",
        f"\\definecolor{{vtwoedge}}{{HTML}}{{{EDGE[1:].upper()}}}",
    ]
    for i, n in enumerate(sorted(fig.nodes.values(), key=lambda n: n.cid), 1):
        n.tex = f"{i:02d}"
        o.append(f"\\definecolor{{vtwof{n.tex}}}{{HTML}}{{{n.fill[1:].upper()}}}"
                 f"\\definecolor{{vtwoo{n.tex}}}{{HTML}}{{{n.outline[1:].upper()}}}"
                 f"% {n.cid}")
    o += [
        "\\begin{tikzpicture}[x=1pt, y=-1pt,",
        f"  vtwonode/.style={{rectangle, rounded corners={RX:g}pt, "
        f"line width={OUTLINE_W:g}pt, inner sep=0pt, outer sep=0pt,",
        f"    minimum width={NW:.1f}pt, minimum height={nh:.1f}pt, "
        f"align=center, text=vtwoink,",
        f"    font=\\sffamily\\fontsize{{{LABEL_PT:g}pt}}{{{LEADING:g}pt}}"
        "\\selectfont},",
        f"  vtwolink/.style={{draw=vtwoedge, line width={EDGE_W:g}pt, "
        f"-{{Stealth[length={ARROW_L:g}pt, width={2 * ARROW_HW:g}pt]}}}},",
        f"  vtwopre/.style={{dash pattern=on {DASH[0]:g}pt off {DASH[1]:g}pt}},",
        "  vtwoscore/.style={fill=white, inner sep=1.2pt, text=vtwoink,",
        f"    font=\\sffamily\\fontsize{{{SCORE_PT:g}pt}}{{{SCORE_PT * 1.2:g}pt}}"
        "\\selectfont},",
        f"  vtwotext/.style={{anchor=base west, inner sep=0pt, text=vtwoink,",
        f"    font=\\sffamily\\fontsize{{{LEGEND_PT:g}pt}}{{{LEADING:g}pt}}"
        "\\selectfont},",
        f"  vtwohead/.style={{anchor=base west, inner sep=0pt, "
        "text=vtwomuted,",
        f"    font=\\sffamily\\bfseries\\fontsize{{{HEAD_PT:g}pt}}"
        f"{{{HEAD_PT * 1.2:g}pt}}\\selectfont}}]",
    ]
    for x, y, s in fig.headings:
        o.append(f"\\node[vtwohead] at ({x:.2f},{y:.2f}) {{{_tex(s)}}};")
    for e in fig.edges:
        style = "vtwolink, vtwopre" if e.relation == "PRECONDITION_OF" \
            else "vtwolink"
        o.append(f"\\draw[{style}] ({e.p0[0]:.2f},{e.p0[1]:.2f}) -- "
                 f"({e.p1[0]:.2f},{e.p1[1]:.2f}) node[vtwoscore, "
                 f"pos={e.t:.2f}] {{{e.score:.2f}}};"
                 f"  % {e.source} -{e.relation}-> {e.target}")
    for n in sorted(fig.nodes.values(), key=lambda n: n.cid):
        text = "\\\\".join(_tex(line) for line in n.lines)
        o.append(f"\\node[vtwonode, draw=vtwoo{n.tex}, fill=vtwof{n.tex}] "
                 f"(vtwo{n.tex}) at ({n.x + NW / 2:.2f},{n.y + nh / 2:.2f}) "
                 f"{{{text}}};")
    for it in fig.legend:
        kind = it[0]
        if kind == "line":
            _, x1, y1, x2, y2, _col, _sw, dash = it
            style = "vtwolink, vtwopre" if dash else "vtwolink"
            o.append(f"\\draw[{style}] ({x1:.2f},{y1:.2f}) -- "
                     f"({x2 + ARROW_L:.2f},{y2:.2f});")
        elif kind == "text":
            _, x, y, s, _size, col, _w, anchor = it
            if anchor == "middle":
                o.append(f"\\node[vtwoscore, draw=vtwoedge, line width=0.4pt,"
                         f" anchor=base] at ({x:.2f},{y:.2f}) {{{_tex(s)}}};")
            else:
                colour = ", text=vtwomuted" if col == MUTED else ""
                o.append(f"\\node[vtwotext{colour}] at ({x:.2f},{y:.2f}) "
                         f"{{{_tex(s)}}};")
    o.append("\\end{tikzpicture}")
    return "\n".join(o) + "\n"


# ---- checks ------------------------------------------------------------------
def check(fig: Figure, items: list[tuple], svg: str, tikz: str) -> list[str]:
    nh, report = fig.nh, []
    boxes = {c: box(n, nh) for c, n in fig.nodes.items()}
    for (a, ba), (b, bb) in itertools.combinations(boxes.items(), 2):
        assert not _overlap(ba, bb, 2.0), f"nodes overlap: {a} / {b}"
    labels = [e.label_box for e in fig.edges]
    for e in fig.edges:
        for c, b in boxes.items():
            assert not _overlap(e.label_box, b), \
                f"score of {e.source}->{e.target} overlaps {c}"
            if c not in (e.source, e.target):
                assert not _seg_hits_box(e.p0, e.p1, b), \
                    f"link {e.source}->{e.target} crosses {c}"
    for a, b in itertools.combinations(labels, 2):
        assert not _overlap(a, b), "score labels overlap"
    legend_box = _bbox([it for it in fig.legend])
    for c, b in boxes.items():
        assert not _overlap(legend_box, b, 1.0), f"legend overlaps {c}"
    for it in items:
        if it[0] == "text":
            assert it[4] >= MIN_FONT_PT, f"font below {MIN_FONT_PT} pt"
    for n in fig.nodes.values():
        assert max(text_w(line, LABEL_PT) for line in n.lines) <= TEXT_MAX
        assert 0 <= n.x and n.x + NW <= W - MARGIN + 1e-6, n.cid
    assert fig.h <= MAX_H_MM * PT_PER_MM, f"{fig.h / PT_PER_MM:.0f} mm tall"
    root = ET.fromstring(svg)
    texts = [t.text for t in root.iter("{http://www.w3.org/2000/svg}text")]
    scores = [t for t in texts if t in ("0.67", "1.00")]
    assert len(scores) == len(fig.edges) + 1, len(scores)   # + legend sample
    assert tikz.count("\\node[vtwonode") == len(fig.nodes)
    assert tikz.count("\\draw[vtwolink") == len(fig.edges) + \
        sum(1 for it in fig.legend if it[0] == "line")
    depth = 0
    for ch in tikz.replace("\\{", "").replace("\\}", ""):
        depth += (ch == "{") - (ch == "}")
        assert depth >= 0, "unbalanced braces"
    assert depth == 0, "unbalanced braces"
    report.append(f"{len(fig.nodes)} nodes, {len(fig.edges)} links, "
                  f"{PAGE_W_MM:g} x {fig.h / PT_PER_MM:.1f} mm")
    lightened = [n.cid for n in fig.nodes.values() if n.lightened]
    report.append(f"fills lightened for contrast: {len(lightened)}")
    report.append(f"min contrast: {min(contrast(n.fill, INK) for n in fig.nodes.values()):.2f}:1")
    return report


def _bbox(items: list[tuple]) -> tuple[float, float, float, float]:
    xs, ys = [], []
    for it in items:
        if it[0] == "line":
            xs += [it[1], it[3]]
            ys += [it[2], it[4]]
        elif it[0] == "rect":
            xs += [it[1], it[1] + it[3]]
            ys += [it[2], it[2] + it[4]]
        elif it[0] == "poly":
            xs += [p[0] for p in it[1]]
            ys += [p[1] for p in it[1]]
        elif it[0] == "text":
            w = text_w(it[3], it[4])
            x0 = it[1] - (w / 2 if it[7] == "middle" else 0)
            xs += [x0, x0 + w]
            ys += [it[2] - it[4], it[2] + 0.25 * it[4]]
    return min(xs), min(ys), max(xs), max(ys)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--preview", type=Path,
                    help="also render a PNG preview (matplotlib)")
    args = ap.parse_args()
    nodes, edges = load()
    fig = place(nodes, edges)
    items = display_list(fig)
    svg = to_svg(fig, items)
    tikz = to_tikz(fig)
    report = check(fig, items, svg, tikz)
    stem = OUT_STEM
    stem.with_suffix(".svg").write_text(svg, encoding="utf-8")
    stem.with_suffix(".tex").write_text(tikz, encoding="utf-8")
    if args.preview:
        preview(fig, items, args.preview)
    print("\n".join(report))
    print(f"wrote {stem.with_suffix('.svg').relative_to(REPO)} and "
          f"{stem.with_suffix('.tex').relative_to(REPO)}")


if __name__ == "__main__":
    main()

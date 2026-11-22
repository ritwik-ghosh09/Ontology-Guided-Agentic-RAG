"""Thesis figures F4 and F5: the flat and the hierarchical ontology as radial
networks on one shared ring of the 66 themes.

Both figures place every theme at the same position on the ring, so the
reader sees what the construction added (THESIS-SKILL/references/
figure-briefs.md F4, F5; decisions 34, 40, 45, 46, 47):

  flat          visualization/concept_pipeline/out/v2: the 66 themes and their
                23 links, no sub-themes (F4, the starting point)
  hierarchical  out/v4_3: the 66 themes, their 191 sub-themes and the 39
                reviewed links, with the construction callouts 1-5 (F5)

Drawing: a theme is a dot on the ring in its family colour (``theme_color``
of the v4.3 node artifact, the 66-colour palette of the chat UI and the Neo4j
views), its label outside the ring (radial, 7 pt; every theme is labelled,
sub-themes never), its sub-themes as small dots of the same colour on grey
``HAS_SUBTHEME`` spokes inside the ring. A theme-to-theme link is a bracket
inside the ring: a radial stub at each theme, an arc on its own track
between them (nested links on deeper tracks), and an arrowhead pointing out
to the target theme. Links are coloured and sized by type only, never by
agreement score: ``RELATES_TO`` near black and ``INFLUENCES`` orange, both
1.1 pt, ``ENABLES`` / ``PRECONDITION_OF`` dark yellow and thinner; every
``HAS_SUBTHEME`` spoke has the same minimal width. Arrows point along the
link: cause -> effect (flat), earlier -> later theme (hierarchical; every
link is timeline-directed); the captions say so, the legend does not. The theme order minimizes the link spans of both
ontologies (deterministic annealing); the ring is then turned so that the
longest labels lie where the page has room. The legend sits in the centre;
F5's markers 1-5 carry only their labels below the ring (the 3.2.6 prose
explains each step).
Drawn at 1:1 for the 160 mm text width.

Outputs (one geometry, three renderers):
  visualization/ontology_<flat|hierarchical>_ring.svg  inline attributes only
  thesis-templates-master/figures/fig-ontology-<flat|hierarchical>.tex
      native TikZ twin; colours from figures/figure-style.tex when loaded
  --preview DIR   PNGs rendered with matplotlib

G1 uses the same artifact and family/link styles in an unlabelled,
force-directed layout. --graph-only writes only that Chapter 1 figure;
--graph-bloom writes it in the layout of the user's Neo4j Bloom export
(visualization/g1_bloom_layout.json -> figures/fig-ontology-bloom.tex).

Run:  .venv/bin/python visualization/make_ontology_figure.py [--preview DIR]
      .venv/bin/python visualization/make_ontology_figure.py --graph-only
      .venv/bin/python visualization/make_ontology_figure.py --graph-bloom
"""

from __future__ import annotations

import argparse
import collections
import functools
import json
import math
import random
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from xml.sax.saxutils import escape

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_v2_snapshot_figure as _base  # noqa: E402  (shared text metrics)
from make_v2_snapshot_figure import (  # noqa: E402
    CAP, FONT, INK, MUTED, _tex as _tex_base, mix, wrap_free)

text_w = functools.lru_cache(maxsize=None)(_base.text_w)
_base.text_w = text_w            # wrap_free measures through the cache too

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "visualization/concept_pipeline/out"
FLAT_DIR = OUT / "v2"
HIER_NODES = OUT / "v4_3/v4_nodes.json"
HIER_EDGES = OUT / "v4_3/causal_edges.json"
SVG_STEM = REPO / "visualization/ontology_{}_ring.svg"
TEX_STEM = REPO / "thesis-templates-master/figures/fig-ontology-{}.tex"
BLOOM_LAYOUT = REPO / "visualization/g1_bloom_layout.json"
BLOOM_TEX = REPO / "thesis-templates-master/figures/fig-ontology-bloom.tex"
BLOOM_SCALE = 0.065                    # pt per Bloom unit: about 10 cm tall

# ---- print geometry: 1 unit = 1 pt -----------------------------------------
PT_PER_MM = 72 / 25.4
W = 160.0 * PT_PER_MM                  # 453.54 pt, the figure width
MAX_H_MM = 196.0                       # leaves room for the caption
MARGIN = 2.0
LABEL_PT, LEADING = 7.0, 8.4
MIN_FONT_PT = 6.5
MIN_PITCH = 8.0                        # ring spacing at the label start
NODE_R, NODE_W = 2.7, 0.5              # theme dot
LABEL_GAP = 3.0                        # theme dot edge -> label start
DOT_R, DOT_W, DOT_DX = 1.4, 0.3, 3.2   # sub-theme dots, two per row
DOT_ROWS = (7.0, 11.0, 15.0, 19.0)     # their distance inside the ring
SPOKE_W = 0.4                          # every HAS_SUBTHEME spoke
LINK_IN = {"flat": NODE_R + 1.8,       # ring -> outer end of the link stubs
           "hierarchical": DOT_ROWS[-1] + DOT_R + 2.6}
FOOT0, TRACK_DX = 8.0, 4.2             # first track depth (> arrow), track spacing
END_DX = 2.4                           # lateral spread of link ends
MARK_R, MARK_PT = 4.6, 6.5             # callout markers
BAND_GAP, CELL_GAP, ROW_GAP = 8.0, 10.0, 6.0

# link style by type (decisions 46, 48): colour and width show the type,
# never the agreement score; colours = figure-style.tex (orange and dark
# yellow keep >= 3:1 contrast with white)
LINK_STYLE = {      # relation: (colour, width pt, TikZ colour, draw order)
    "RELATES_TO": ("#2B2B2B", 1.1, "linkRelates", 0),
    "INFLUENCES": ("#E66100", 1.1, "linkInfluences", 1),
    "ENABLES": ("#AD8F00", 0.75, "linkEnables", 2),
    "PRECONDITION_OF": ("#AD8F00", 0.75, "linkEnables", 2),
}
SPOKE = ("#B5B5B5", "edgeHierarchy")


def arrow_size(w: float) -> tuple[float, float]:
    return 3.2 + 1.6 * w, 1.2 + 0.7 * w      # length, half width


# F5's construction steps: only their labels in the figure; the 3.2.6 prose
# explains each one (user, 2026-11-02; figure-briefs.md F5)
CALLOUTS = ["Sub-themes", "Verification", "Link review", "Graded agreement",
            "Dissipation"]


# ---- model -----------------------------------------------------------------
@dataclass
class Theme:
    cid: str
    label: str
    colour: str
    status: str = ""
    n_sub: int = 0
    pos: int = 0
    phi: float = 0.0          # screen angle, degrees clockwise from +x
    tex: str = ""


@dataclass
class Link:
    source: str
    target: str
    relation: str
    strength: str = ""
    span: float = 0.0         # signed ring angle source -> target, degrees
    track: int = 0
    segs: list = field(default_factory=list)   # ("M"|"L", p) / ("C", a, b, c)
    arrow: list = field(default_factory=list)  # polygon
    r_track: float = 0.0
    mid_phi: float = 0.0


@dataclass
class Figure:
    kind: str
    themes: dict[str, Theme]
    links: list[Link]
    R: float = 0.0
    cy: float = 0.0
    h: float = 0.0
    r_free: float = 0.0       # radius of the empty centre
    legend_box: tuple = (0.0, 0.0, 0.0, 0.0)
    items: list = field(default_factory=list)    # display list


def _label(s: str) -> str:
    s = s.strip()
    return s[0].upper() + s[1:]


def load() -> tuple[dict[str, dict], dict[str, list[Link]]]:
    """Theme attributes (shared) and the link sets of both ontologies."""
    hier = json.loads(HIER_NODES.read_text())["nodes"]
    parents = [n for n in hier if n.get("granularity") != "child"]
    n_sub = collections.Counter(n["parent_concept"] for n in hier
                                if n.get("granularity") == "child")
    themes = {n["concept_id"]: dict(label=_label(n["concept"]),
                                    colour=n["theme_color"],
                                    status=n.get("status") or "",
                                    n_sub=n_sub.get(n["concept_id"], 0))
              for n in parents}
    manifest = json.loads((FLAT_DIR / "manifest.json").read_text())
    flat_nodes = json.loads(
        (FLAT_DIR / manifest["node_artifact"]).read_text())["nodes"]
    flat_raw = json.loads(
        (FLAT_DIR / manifest["edge_artifact"]).read_text())["edges"]
    hier_raw = json.loads(HIER_EDGES.read_text())["edges"]
    links = {
        "flat": [Link(e["source"], e["target"], e["relation"])
                 for e in flat_raw],
        "hierarchical": [Link(e["source"], e["target"], e["relation"],
                              e.get("edge_strength") or "")
                         for e in hier_raw],
    }
    assert len(themes) == 66 and sum(n_sub.values()) == 191
    assert {n["concept_id"] for n in flat_nodes} == set(themes)
    assert {_label(n["concept"]) for n in flat_nodes} == \
        {t["label"] for t in themes.values()}, "flat labels differ"
    assert len(links["flat"]) == 23 and len(links["hierarchical"]) == 39
    for ls in links.values():
        for e in ls:
            assert e.relation in LINK_STYLE, e.relation
            assert e.source in themes and e.target in themes
    assert sum(e.strength == "strong" for e in links["hierarchical"]) == 14
    return themes, links


# ---- ring order --------------------------------------------------------------
def ring_order(ids: list[str], links: dict[str, list[Link]],
               seed: int = 7) -> list[str]:
    """Simulated annealing over the ring order: minimize the summed ring
    distance of the hierarchical links (weight 1) and the flat ones
    (weight 0.6), deterministic for a fixed seed."""
    n = len(ids)
    idx = {c: i for i, c in enumerate(ids)}
    adj: list[list[tuple[int, float]]] = [[] for _ in ids]
    for kind, w in (("hierarchical", 1.0), ("flat", 0.6)):
        for e in links[kind]:
            a, b = idx[e.source], idx[e.target]
            adj[a].append((b, w))
            adj[b].append((a, w))
    rng = random.Random(seed)
    pos = list(range(n))                    # pos[node] = slot
    rng.shuffle(pos)

    def d(p, q):
        k = abs(p - q)
        return min(k, n - k)

    def node_cost(a, pa):
        return sum(w * d(pa, pos[b]) for b, w in adj[a])

    t, steps = 3.0, 150_000
    for s in range(steps):
        a, b = rng.randrange(n), rng.randrange(n)
        if a == b or (not adj[a] and not adj[b]):
            continue
        pa, pb = pos[a], pos[b]
        old = node_cost(a, pa) + node_cost(b, pb)
        pos[a], pos[b] = pb, pa
        new = node_cost(a, pb) + node_cost(b, pa)
        if new > old and rng.random() >= math.exp((old - new) / t):
            pos[a], pos[b] = pa, pb
        t = max(0.02, 3.0 * (1 - s / steps))
    order = [None] * n
    for i, p in enumerate(pos):
        order[p] = ids[i]
    return order


def _phi(k: int, n: int, turn: float) -> float:
    return -90.0 + 360.0 * k / n + turn


# Latin Modern Sans (the thesis font) sets these labels at 0.96-1.06 x the
# Liberation Sans width that text_w measures (TeX check, 2026-11-02)
TEX_WIDTH = 1.07


def label_w(label: str) -> float:
    return TEX_WIDTH * text_w(label, LABEL_PT)


def label_reach(L: float, R: float) -> float:
    return R + NODE_R + LABEL_GAP + L


def fit_ring(order: list[str], themes: dict[str, Theme]
             ) -> tuple[list[str], float, float]:
    """Choose the ring's turn (one of 2 x 66 positions, also mirrored) that
    allows the largest radius for the 160 mm width; returns (order, turn,
    R)."""
    n = len(order)
    half = W / 2 - MARGIN
    best = None
    for mirror in (False, True):
        seq = order[::-1] if mirror else order
        for shift in range(n):
            for turn in (0.0, 180.0 / n):
                R = math.inf
                for k in range(n):
                    c = seq[(k + shift) % n]
                    L = label_w(themes[c].label)
                    cos = abs(math.cos(math.radians(_phi(k, n, turn))))
                    if cos > 1e-6:
                        R = min(R, half / cos - (NODE_R + LABEL_GAP + L))
                key = (round(R, 3), -shift, mirror)
                if best is None or key > best[0]:
                    best = (key, [seq[(k + shift) % n] for k in range(n)],
                            turn, R)
    _, seq, turn, R = best
    return seq, turn, math.floor(R * 10) / 10


# ---- geometry ----------------------------------------------------------------
def _u(phi: float) -> tuple[float, float]:
    r = math.radians(phi)
    return math.cos(r), math.sin(r)


def _at(cx, cy, phi, radius, lateral=0.0):
    ux, uy = _u(phi)
    return cx + radius * ux - lateral * uy, cy + radius * uy + lateral * ux


def dot_offsets(k: int) -> list[tuple[float, float]]:
    """(distance inside the ring, lateral offset) of a theme's sub-themes:
    rows of two, centred."""
    out = []
    for i in range(k):
        row, col = divmod(i, 2)
        ncol = min(2, k - 2 * row)
        out.append((DOT_ROWS[row], (col - (ncol - 1) / 2) * DOT_DX))
    return out


def arc_segs(cx, cy, r, a0, a1) -> list[tuple]:
    """Cubic Bezier segments ("C", c1, c2, end) of the arc of radius r from
    screen angle a0 to a1 (degrees, either direction)."""
    n = max(1, math.ceil(abs(a1 - a0) / 45.0))
    out = []
    for i in range(n):
        s = math.radians(a0 + (a1 - a0) * i / n)
        e = math.radians(a0 + (a1 - a0) * (i + 1) / n)
        k = 4 / 3 * math.tan((e - s) / 4) * r
        p0 = (cx + r * math.cos(s), cy + r * math.sin(s))
        p3 = (cx + r * math.cos(e), cy + r * math.sin(e))
        c1 = (p0[0] - k * math.sin(s), p0[1] + k * math.cos(s))
        c2 = (p3[0] + k * math.sin(e), p3[1] - k * math.cos(e))
        out.append(("C", c1, c2, p3))
    return out


def _overlap(a: tuple[float, float], b: tuple[float, float],
             tol: float = 0.6) -> bool:
    for sh in (-360.0, 0.0, 360.0):
        if a[0] - tol <= b[1] + sh and b[0] + sh - tol <= a[1]:
            return True
    return False


def route_links(fig: Figure, cx: float, cy: float) -> None:
    """Stub -> arc on a track -> stub with arrowhead, for every link. A
    link's arc runs the shorter way round; shorter links take the outer
    tracks, and a link nests one track deeper than every link it overlaps.
    At a theme, the stubs are ordered so that nested links do not cross."""
    themes, R = fig.themes, fig.R
    r_in = R - LINK_IN[fig.kind]
    for e in fig.links:
        a, b = themes[e.source].phi, themes[e.target].phi
        e.span = (b - a + 180.0) % 360.0 - 180.0
    # tracks
    placed: list[tuple[tuple[float, float], int]] = []
    for e in sorted(fig.links, key=lambda e: (abs(e.span),
                                              themes[e.source].pos)):
        a = themes[e.source].phi
        iv = (min(a, a + e.span), max(a, a + e.span))
        e.track = 1 + max((t for jv, t in placed if _overlap(iv, jv)),
                          default=-1)
        placed.append((iv, e.track))
    # stub order at each theme: links leaving toward smaller angles first,
    # shortest outermost; then those toward larger angles, shortest last
    ends: dict[str, list[tuple[tuple, Link, str]]] = collections.defaultdict(list)
    for e in fig.links:
        for c, side, travel in ((e.source, "s", e.span), (e.target, "t",
                                                          -e.span)):
            key = (0, abs(travel)) if travel < 0 else (1, -abs(travel))
            ends[c].append((key, e, side))
    lateral: dict[tuple[int, str], float] = {}
    for c, lst in ends.items():
        lst.sort(key=lambda x: (x[0], x[1].track))
        m = len(lst)
        for j, (_, e, side) in enumerate(lst):
            lateral[(id(e), side)] = (j - (m - 1) / 2) * END_DX
    for e in fig.links:
        ta, tb = themes[e.source].phi, themes[e.target].phi
        fa = ta + math.degrees(lateral[(id(e), "s")] / r_in)
        fb = tb + math.degrees(lateral[(id(e), "t")] / r_in)
        fb = fa + ((fb - fa + 180.0) % 360.0 - 180.0)
        r_t = r_in - FOOT0 - e.track * TRACK_DX
        L, hw = arrow_size(LINK_STYLE[e.relation][1])
        ux, uy = _u(fb)
        tip = (cx + r_in * ux, cy + r_in * uy)
        base = (cx + (r_in - L) * ux, cy + (r_in - L) * uy)
        e.segs = [("M", (cx + r_in * math.cos(math.radians(fa)),
                         cy + r_in * math.sin(math.radians(fa)))),
                  ("L", (cx + r_t * math.cos(math.radians(fa)),
                         cy + r_t * math.sin(math.radians(fa))))]
        e.segs += arc_segs(cx, cy, r_t, fa, fb)
        e.segs.append(("L", base))
        e.arrow = [tip, (base[0] - uy * hw, base[1] + ux * hw),
                   (base[0] + uy * hw, base[1] - ux * hw)]
        e.r_track, e.mid_phi = r_t, (fa + fb) / 2
    deepest = min(e.r_track for e in fig.links)
    fig.r_free = deepest - 3.0


def samples(e: Link, k: int = 8) -> list[tuple[float, float]]:
    pts, cur = [], None
    for s in e.segs:
        if s[0] == "M":
            cur = s[1]
            pts.append(cur)
        elif s[0] == "L":
            for i in range(1, k + 1):
                pts.append((cur[0] + (s[1][0] - cur[0]) * i / k,
                            cur[1] + (s[1][1] - cur[1]) * i / k))
            cur = s[1]
        else:
            c1, c2, p3 = s[1:]
            for i in range(1, k + 1):
                t = i / k
                a, b, c, d = ((1 - t) ** 3, 3 * (1 - t) ** 2 * t,
                              3 * (1 - t) * t ** 2, t ** 3)
                pts.append((a * cur[0] + b * c1[0] + c * c2[0] + d * p3[0],
                            a * cur[1] + b * c1[1] + c * c2[1] + d * p3[1]))
            cur = p3
    return pts


def build(kind: str, themes: dict[str, Theme], links: list[Link],
          order: list[str], turn: float, R: float) -> Figure:
    fig = Figure(kind, themes, links, R=R)
    n = len(order)
    cx = W / 2
    # vertical extent of the ring block from the labels at the top/bottom
    up = down = R + NODE_R
    for k, c in enumerate(order):
        t = themes[c]
        t.pos, t.phi = k, _phi(k, n, turn)
        reach = label_reach(label_w(t.label), R)
        s = math.sin(math.radians(t.phi))
        up = max(up, -s * reach + LABEL_PT / 2)
        down = max(down, s * reach + LABEL_PT / 2)
    cy = MARGIN + up
    fig.cy = cy
    hier = kind == "hierarchical"
    route_links(fig, cx, cy)

    items = fig.items
    items.append(("rect", 0, 0, W, 0, "#FFFFFF"))          # height set later
    if hier:                                                # spokes, dots
        for c in order:
            t = themes[c]
            node = _at(cx, cy, t.phi, R)
            for rd, lat in dot_offsets(t.n_sub):
                p = _at(cx, cy, t.phi, R - rd, lat)
                items.append(("line", node, p, SPOKE[0], SPOKE_W, SPOKE[1]))
        for c in order:
            t = themes[c]
            for rd, lat in dot_offsets(t.n_sub):
                p = _at(cx, cy, t.phi, R - rd, lat)
                items.append(("circle", p, DOT_R, t.colour,
                              mix(t.colour, "#000000", 0.35), DOT_W, c))
    for e in sorted(links, key=lambda e: (LINK_STYLE[e.relation][3],
                                          -e.track)):
        col, w, texcol, _ = LINK_STYLE[e.relation]
        items.append(("path", e.segs, col, w, texcol, e))
        items.append(("poly", e.arrow, col, texcol))
    for c in order:                                         # theme dots
        t = themes[c]
        items.append(("circle", _at(cx, cy, t.phi, R), NODE_R, t.colour,
                      mix(t.colour, "#000000", 0.35), NODE_W, c))
    for c in order:                                         # labels
        t = themes[c]
        p = _at(cx, cy, t.phi, R + NODE_R + LABEL_GAP)
        right = math.cos(math.radians(t.phi)) > 1e-6 or \
            abs(t.phi % 360 - 270) < 1e-6
        rot = t.phi if right else t.phi + 180
        items.append(("label", p, t.label, rot, "start" if right else "end"))

    legend_centre(fig, cx, cy)
    if hier:
        place_marks(fig, order, cx, cy)
        y = band(fig, cy + down + BAND_GAP)
    else:
        y = cy + down
    fig.h = y + MARGIN
    items[0] = ("rect", 0, 0, W, fig.h, "#FFFFFF")
    return fig


def place_marks(fig: Figure, order: list[str], cx: float, cy: float) -> None:
    """Markers 1-5 of the construction steps: 1 and 2 at the inner tips of
    two large sub-theme fans (the sub-themes and their verification), 3-5
    just inside three link arcs (4 on a strongly supported link), each clear
    of the other drawing."""
    themes, R = fig.themes, fig.R
    pts = [(e, samples(e)) for e in fig.links]
    taken: list[tuple[float, float]] = []
    legend_box = fig.legend_box

    def clearance(p, skip=None):
        return min((math.hypot(p[0] - q[0], p[1] - q[1])
                    for e, qs in pts if e is not skip for q in qs),
                   default=99.0)

    def free(p):
        x0, y0, x1, y1 = legend_box
        in_legend = (x0 - MARK_R <= p[0] <= x1 + MARK_R and
                     y0 - MARK_R <= p[1] <= y1 + MARK_R)
        return not in_legend and all(
            math.hypot(p[0] - q[0], p[1] - q[1]) >= 3 * MARK_R for q in taken)

    marks: list[tuple[int, tuple[float, float]]] = []
    # 1 and 2: the inner tips of two large sub-theme fans (sub-themes and
    # their NLI verification, the two steps that act on the sub-themes),
    # each with no link end nearby and far from the other marker
    linked = {e.source for e in fig.links} | {e.target for e in fig.links}
    n = len(order)
    for num in (1, 2):
        for c in sorted(order, key=lambda c: (-themes[c].n_sub,
                                              themes[c].pos)):
            near = {order[(themes[c].pos + d) % n] for d in (-1, 0, 1)}
            if near & linked:
                continue
            rd = DOT_ROWS[(themes[c].n_sub - 1) // 2] + DOT_R + MARK_R + 1.5
            p = _at(cx, cy, themes[c].phi, R - rd)
            far = all(math.hypot(p[0] - q[0], p[1] - q[1]) >= R
                      for _, q in marks)
            if clearance(p) >= MARK_R + 1.2 and free(p) and far:
                marks.append((num, p))
                taken.append(p)
                break
    # 3-5: just inside a link's arc; 4 on a strongly supported link
    want = {3: lambda e: e.strength != "strong" and e.relation == "RELATES_TO",
            4: lambda e: e.strength == "strong",
            5: lambda e: e.relation != "RELATES_TO"}
    used: set[int] = set()
    for num in (3, 4, 5):
        best = None
        for e in fig.links:
            if id(e) in used or not want[num](e):
                continue
            p = _at(cx, cy, e.mid_phi, e.r_track - MARK_R - 1.2)
            if not free(p):
                continue
            gap = clearance(p, skip=e)
            if gap >= MARK_R + 1.0 and (best is None or gap > best[0]):
                best = (gap, e, p)
        assert best, f"no free spot for marker {num}"
        _, e, p = best
        used.add(id(e))
        marks.append((num, p))
        taken.append(p)
    assert sorted(m[0] for m in marks) == [1, 2, 3, 4, 5], marks
    for num, p in marks:
        fig.items.append(("mark", p, num))


def _legend_rows(kind: str, links: list[Link]) -> list[tuple]:
    cnt = collections.Counter(e.relation for e in links)
    rows = []                       # the counts stand in the caption
    for rel in ("RELATES_TO", "INFLUENCES", "ENABLES", "PRECONDITION_OF"):
        if cnt.get(rel):
            rows.append(("link", rel, f"{rel} ({cnt[rel]})"))
    if kind == "hierarchical":
        rows.append(("family", None, "theme, sub-themes"))
        rows.append(("text", None, "spokes: HAS_SUBTHEME"))
        rows.append(("text", None, "one colour per family"))
    else:
        rows.append(("theme", None, "theme (one colour each)"))
    return rows


def _row_w(kind: str, text: str) -> float:
    tt = 1.15 if any(r in text for r in LINK_STYLE) or "HAS_" in text else 1.0
    lead = 0.0 if kind in ("title", "text") else 22.0
    return lead + text_w(text, LABEL_PT) * tt


def legend_centre(fig: Figure, cx: float, cy: float) -> None:
    """The legend as a block in the empty centre of the ring."""
    rows = _legend_rows(fig.kind, fig.links)
    sample = 18.0
    step = LEADING + 0.4
    w = max(_row_w(k, t) for k, _, t in rows)
    h = len(rows) * step + 2.0
    x, y = cx - w / 2, cy - h / 2
    corner = math.hypot(w / 2, h / 2)
    assert corner <= fig.r_free, \
        f"legend ({w:.0f} x {h:.0f}) does not fit the centre ({fig.r_free:.0f})"
    fig.legend_box = (x, y, x + w, y + h)
    items = fig.items
    base = y + LABEL_PT
    for kind, rel, text in rows:
        yy = base - CAP * LABEL_PT
        tx = x + sample + 4
        if kind == "link":
            col, lw, texcol, _ = LINK_STYLE[rel]
            L, hw = arrow_size(lw)
            x1 = x + sample
            items.append(("path", [("M", (x, yy)), ("L", (x1 - L, yy))],
                          col, lw, texcol, None))
            items.append(("poly", [(x1, yy), (x1 - L, yy - hw),
                                   (x1 - L, yy + hw)], col, texcol))
        elif kind == "family":
            node = (x + 3.0, yy)
            dots = [(x + 11.0, yy - 1.8), (x + 15.0, yy + 1.8)]
            for p in dots:
                items.append(("line", node, p, SPOKE[0], SPOKE_W, SPOKE[1]))
            for p in dots:
                items.append(("circle", p, DOT_R, "#8F8F8F", "#555555",
                              DOT_W, None))
            items.append(("circle", node, NODE_R, "#8F8F8F", "#555555",
                          NODE_W, None))
        elif kind == "theme":
            items.append(("circle", (x + 3.0, yy), NODE_R, "#8F8F8F",
                          "#555555", NODE_W, None))
        if kind in ("title", "text"):
            tx = x
        items.append(("text", tx, base, text, LABEL_PT,
                      MUTED if kind == "text" else INK,
                      700 if kind == "title" else None, "start"))
        base += step


def band(fig: Figure, y0: float) -> float:
    """The labels of F5's markers 1-5 in one row below the ring; returns the
    bottom y."""
    items = fig.items
    cell = (W - 2 * MARGIN) / len(CALLOUTS)
    indent = 2 * MARK_R + 3.0
    base = y0 + LABEL_PT
    for j, title in enumerate(CALLOUTS):
        x = MARGIN + j * cell
        assert indent + 1.08 * text_w(title, LABEL_PT) <= cell - 4, title
        items.append(("mark", (x + MARK_R, base - CAP * LABEL_PT), j + 1))
        items.append(("text", x + indent, base, title, LABEL_PT, INK, 700,
                      "start"))
    return base + 2.0


# ---- renderers -----------------------------------------------------------------
def _f(v: float) -> str:
    return f"{v:.2f}".rstrip("0").rstrip(".")


def _svg_d(segs) -> str:
    out = []
    for s in segs:
        if s[0] in ("M", "L"):
            out.append(f"{s[0]}{_f(s[1][0])},{_f(s[1][1])}")
        else:
            out.append("C" + " ".join(f"{_f(p[0])},{_f(p[1])}" for p in s[1:]))
    return " ".join(out)


def to_svg(fig: Figure) -> str:
    title = {"flat": "The flat ontology: 66 themes and 23 links",
             "hierarchical": "The hierarchical ontology: 66 themes, 191 "
                             "sub-themes and 39 links"}[fig.kind]
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W / PT_PER_MM:g}mm" '
         f'height="{fig.h / PT_PER_MM:.1f}mm" viewBox="0 0 {_f(W)} {_f(fig.h)}" '
         f'font-family="{FONT}">',
         f"<title>{escape(title)}</title>",
         "<desc>Generated by visualization/make_ontology_figure.py. Theme "
         "colour = family; link colour and width = link type.</desc>"]
    for it in fig.items:
        k = it[0]
        if k == "rect":
            _, x, y, w, h, fill = it
            o.append(f'<rect x="{_f(x)}" y="{_f(y)}" width="{_f(w)}" '
                     f'height="{_f(h)}" fill="{fill}"/>')
        elif k == "line":
            _, p, q, col, sw, _t = it
            o.append(f'<line x1="{_f(p[0])}" y1="{_f(p[1])}" x2="{_f(q[0])}" '
                     f'y2="{_f(q[1])}" stroke="{col}" stroke-width="{_f(sw)}"/>')
        elif k == "path":
            _, segs, col, sw, _t, _e = it
            o.append(f'<path d="{_svg_d(segs)}" fill="none" stroke="{col}" '
                     f'stroke-width="{_f(sw)}" stroke-linejoin="round"/>')
        elif k == "poly":
            ps = " ".join(f"{_f(a)},{_f(b)}" for a, b in it[1])
            o.append(f'<polygon points="{ps}" fill="{it[2]}"/>')
        elif k == "circle":
            _, p, r, fill, stroke, sw, _c = it
            o.append(f'<circle cx="{_f(p[0])}" cy="{_f(p[1])}" r="{_f(r)}" '
                     f'fill="{fill}" stroke="{stroke}" stroke-width="{_f(sw)}"/>')
        elif k == "label":
            _, p, s, rot, anchor = it
            a = ' text-anchor="end"' if anchor == "end" else ""
            o.append(f'<text transform="translate({_f(p[0])},{_f(p[1])}) '
                     f'rotate({_f(rot)})" x="0" y="{_f(CAP * LABEL_PT)}" '
                     f'font-size="{_f(LABEL_PT)}" fill="{INK}"{a}>'
                     f'{escape(s)}</text>')
        elif k == "mark":
            _, p, num = it
            o.append(f'<circle cx="{_f(p[0])}" cy="{_f(p[1])}" '
                     f'r="{_f(MARK_R)}" fill="#FFFFFF" stroke="{INK}" '
                     f'stroke-width="0.7"/>')
            o.append(f'<text x="{_f(p[0])}" y="{_f(p[1] + CAP * MARK_PT)}" '
                     f'font-size="{_f(MARK_PT)}" font-weight="700" '
                     f'fill="{INK}" text-anchor="middle">{num}</text>')
        elif k == "text":
            _, x, y, s, size, col, weight, anchor = it
            a = f' font-weight="{weight}"' if weight else ""
            o.append(f'<text x="{_f(x)}" y="{_f(y)}" font-size="{_f(size)}" '
                     f'fill="{col}"{a}>{escape(s)}</text>')
    o.append("</svg>")
    return "\n".join(o) + "\n"


def _tex(s: str) -> str:
    s = _tex_base(s.replace("α · a", "\x01"))
    s = s.replace("\x01", r"$\alpha \cdot a$")
    for rel in ("HAS_SUBTHEME", "PRECONDITION_OF", "RELATES_TO",
                "INFLUENCES", "ENABLES"):
        s = s.replace(_tex_base(rel), f"\\texttt{{{_tex_base(rel)}}}")
    return s


def to_tikz(fig: Figure) -> str:
    what = {"flat": "F4  The flat ontology: 66 themes and 23 links (no "
                    "sub-themes).",
            "hierarchical": "F5  The hierarchical ontology: 66 themes, 191 "
                            "sub-themes, 39 links, callouts 1-5."}[fig.kind]
    o = [f"% {what}",
         "% Generated by visualization/make_ontology_figure.py (do not edit by "
         "hand); same geometry",
         f"% as visualization/ontology_{fig.kind}_ring.svg. Drawn at 1:1 for "
         f"the {W / PT_PER_MM:g} mm text width",
         f"% ({fig.h / PT_PER_MM:.0f} mm tall): labels {LABEL_PT:g} pt. "
         "Brief: THESIS-SKILL/references/figure-briefs.md.",
         "% Colours: figures/figure-style.tex (provided here when it is not "
         "loaded).",
         r"\providecolor{linkRelates}{HTML}{2B2B2B}",
         r"\providecolor{linkInfluences}{HTML}{E66100}",
         r"\providecolor{linkEnables}{HTML}{AD8F00}",
         r"\providecolor{edgeHierarchy}{HTML}{B5B5B5}",
         f"\\definecolor{{otink}}{{HTML}}{{{INK[1:].upper()}}}",
         f"\\definecolor{{otmuted}}{{HTML}}{{{MUTED[1:].upper()}}}",
         r"\definecolor{otkey}{HTML}{8F8F8F}\definecolor{otkeyo}{HTML}{555555}"]
    for i, t in enumerate(sorted(fig.themes.values(), key=lambda t: t.cid), 1):
        t.tex = f"{i:02d}"
        o.append(f"\\definecolor{{otf{t.tex}}}{{HTML}}{{{t.colour[1:].upper()}}}"
                 f"\\definecolor{{oto{t.tex}}}{{HTML}}"
                 f"{{{mix(t.colour, '#000000', 0.35)[1:].upper()}}}% {t.cid}")
    font = (f"\\sffamily\\fontsize{{{LABEL_PT:g}pt}}{{{LEADING:g}pt}}"
            "\\selectfont")
    o += [
        "\\begin{tikzpicture}[x=1pt, y=-1pt, line join=round,",
        f"  otlabel/.style={{inner sep=0pt, outer sep=0pt, text=otink, font={font}}},",
        f"  ottext/.style={{anchor=base west, inner sep=0pt, text=otink, font={font}}},",
        f"  otmark/.style={{circle, draw=otink, line width=0.7pt, fill=white, "
        f"inner sep=0pt, minimum size={2 * MARK_R:g}pt, text=otink,",
        f"    font=\\sffamily\\bfseries\\fontsize{{{MARK_PT:g}pt}}"
        f"{{{MARK_PT:g}pt}}\\selectfont}}]",
    ]

    def P(p):
        return f"({p[0]:.2f},{p[1]:.2f})"

    for it in fig.items:
        k = it[0]
        if k == "line":
            _, p, q, _c, sw, texcol = it
            o.append(f"\\draw[{texcol}, line width={sw:g}pt] {P(p)} -- {P(q)};")
        elif k == "path":
            _, segs, _c, sw, texcol, e = it
            d = []
            for s in segs:
                if s[0] == "M":
                    d.append(P(s[1]))
                elif s[0] == "L":
                    d.append("-- " + P(s[1]))
                else:
                    d.append(f".. controls {P(s[1])} and {P(s[2])} .. {P(s[3])}")
            note = f"  % {e.source} -{e.relation}-> {e.target}" if e else ""
            o.append(f"\\draw[{texcol}, line width={sw:g}pt] {' '.join(d)};{note}")
        elif k == "poly":
            o.append(f"\\fill[{it[3]}] " + " -- ".join(P(p) for p in it[1])
                     + " -- cycle;")
        elif k == "circle":
            _, p, r, _fill, _st, sw, c = it
            if c is None:
                fill, draw = "otkey", "otkeyo"
            else:
                tx = fig.themes[c].tex
                fill, draw = f"otf{tx}", f"oto{tx}"
            o.append(f"\\filldraw[fill={fill}, draw={draw}, line width={sw:g}pt] "
                     f"{P(p)} circle[radius={r:g}pt];")
        elif k == "label":
            _, p, s, rot, anchor = it
            a = "west" if anchor == "start" else "east"
            o.append(f"\\node[otlabel, anchor={a}, rotate={-rot:.2f}] at {P(p)} "
                     f"{{{_tex(s)}}};")
        elif k == "mark":
            _, p, num = it
            o.append(f"\\node[otmark] at {P(p)} {{{num}}};")
        elif k == "text":
            _, x, y, s, _size, col, weight, _a = it
            st = "ottext" + (", text=otmuted" if col == MUTED else "")
            s = _tex(s)
            if weight:
                s = f"\\textbf{{{s}}}"
            o.append(f"\\node[{st}] at ({x:.2f},{y:.2f}) {{{s}}};")
    o.append("\\end{tikzpicture}")
    return "\n".join(o) + "\n"


def preview(fig: Figure, path: Path, dpi: int = 300) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, PathPatch, Polygon, Rectangle
    from matplotlib.path import Path as MPath

    f = plt.figure(figsize=(W / 72, fig.h / 72), dpi=dpi)
    ax = f.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(fig.h, 0)
    ax.axis("off")
    for z, it in enumerate(fig.items):
        k, kw = it[0], {"zorder": z}
        if k == "rect":
            ax.add_patch(Rectangle((it[1], it[2]), it[3], it[4],
                                   facecolor=it[5], edgecolor="none", **kw))
        elif k == "line":
            _, p, q, col, sw, _t = it
            ax.plot([p[0], q[0]], [p[1], q[1]], color=col, linewidth=sw,
                    solid_capstyle="butt", **kw)
        elif k == "path":
            _, segs, col, sw, _t, _e = it
            verts, codes = [], []
            for s in segs:
                if s[0] == "M":
                    verts.append(s[1])
                    codes.append(MPath.MOVETO)
                elif s[0] == "L":
                    verts.append(s[1])
                    codes.append(MPath.LINETO)
                else:
                    verts += list(s[1:])
                    codes += [MPath.CURVE4] * 3
            ax.add_patch(PathPatch(MPath(verts, codes), facecolor="none",
                                   edgecolor=col, linewidth=sw,
                                   capstyle="butt", joinstyle="round", **kw))
        elif k == "poly":
            ax.add_patch(Polygon(it[1], closed=True, facecolor=it[2],
                                 edgecolor="none", **kw))
        elif k == "circle":
            _, p, r, fill, st, sw, _c = it
            ax.add_patch(Circle(p, r, facecolor=fill, edgecolor=st,
                                linewidth=sw, **kw))
        elif k == "label":
            _, p, s, rot, anchor = it
            ax.text(p[0], p[1], s, fontsize=LABEL_PT, color=INK,
                    family="Liberation Sans", rotation=-rot,
                    rotation_mode="anchor", va="center",
                    ha="left" if anchor == "start" else "right", **kw)
        elif k == "mark":
            _, p, num = it
            ax.add_patch(Circle(p, MARK_R, facecolor="white", edgecolor=INK,
                                linewidth=0.7, **kw))
            ax.text(p[0], p[1], str(num), fontsize=MARK_PT, color=INK,
                    weight="bold", family="Liberation Sans", ha="center",
                    va="center", zorder=z + 0.5)
        elif k == "text":
            _, x, y, s, size, col, weight, _a = it
            ax.text(x, y, s, fontsize=size, color=col,
                    family="Liberation Sans",
                    weight="bold" if weight else "normal", ha="left",
                    va="baseline", **kw)
    f.savefig(path, dpi=dpi, facecolor="white")
    plt.close(f)


# ---- checks ------------------------------------------------------------------
def check(fig: Figure, svg: str, tikz: str) -> list[str]:
    themes, R, n = fig.themes, fig.R, len(fig.themes)
    pitch = 2 * math.pi * (R + NODE_R + LABEL_GAP) / n
    assert pitch >= MIN_PITCH, f"labels too dense: {pitch:.2f} pt"
    cx = W / 2
    for t in themes.values():
        reach = label_reach(label_w(t.label), R)
        x = cx + reach * math.cos(math.radians(t.phi))
        assert MARGIN - 0.5 <= x <= W - MARGIN + 0.5, f"label off page: {t.cid}"
    dots = [(it[1], it[6]) for it in fig.items
            if it[0] == "circle" and it[2] == DOT_R and it[6]]
    for i, (p, a) in enumerate(dots):
        for q, b in dots[i + 1:]:
            if a != b:
                assert math.hypot(p[0] - q[0], p[1] - q[1]) >= 2 * DOT_R + 0.4, \
                    f"sub-theme dots of {a} / {b} touch"
    r_in = R - LINK_IN[fig.kind]
    for e in fig.links:                       # stub longer than its arrow
        L, _ = arrow_size(LINK_STYLE[e.relation][1])
        assert r_in - e.r_track >= L + 1.5, (e.source, e.target)
        assert e.r_track >= fig.r_free, e
    marks = [(it[1], it[2]) for it in fig.items if it[0] == "mark"]
    for i, (p, a) in enumerate(marks):
        for q, b in marks[i + 1:]:
            assert math.hypot(p[0] - q[0], p[1] - q[1]) >= 2 * MARK_R, (a, b)
    for it in fig.items:
        if it[0] == "text":
            assert it[4] >= MIN_FONT_PT
    assert fig.h <= MAX_H_MM * PT_PER_MM, f"{fig.h / PT_PER_MM:.0f} mm tall"
    ET.fromstring(svg)
    assert tikz.count("rotate=") == n
    assert sum(1 for it in fig.items if it[0] == "path" and it[5]) == \
        len(fig.links)
    depth = 0
    for ch in tikz.replace("\\{", "").replace("\\}", ""):
        depth += (ch == "{") - (ch == "}")
        assert depth >= 0, "unbalanced braces"
    assert depth == 0, "unbalanced braces"
    n_sub = sum(t.n_sub for t in themes.values()) if fig.kind == "hierarchical" \
        else 0
    tracks = max(e.track for e in fig.links) + 1
    return [f"{fig.kind}: {n} themes, {len(fig.links)} links on {tracks} "
            f"tracks, {n_sub} sub-themes; ring R = {R:.1f} pt, label pitch "
            f"{pitch:.2f} pt, free centre r = {fig.r_free:.0f} pt; "
            f"{W / PT_PER_MM:g} x {fig.h / PT_PER_MM:.1f} mm"]


def write_graph() -> None:
    """G1: the complete hierarchy, with geometric node/edge clearance checks.

    Layout is illustrative, never an embedding or a measure of link strength.
    The fixed seed and sorted records make the output reproducible. Routing
    uses straight visibility segments, with a grid detour where needed, so
    even a long link cannot pass through an unrelated node.
    """
    import heapq

    import networkx as nx
    import numpy as np

    nodes = sorted(json.loads(HIER_NODES.read_text())["nodes"],
                   key=lambda n: n["concept_id"])
    edges = json.loads(HIER_EDGES.read_text())["edges"]
    ids = [n["concept_id"] for n in nodes]
    ix = {cid: i for i, cid in enumerate(ids)}
    parents = [n for n in nodes if n.get("granularity") != "child"]
    children = [n for n in nodes if n.get("granularity") == "child"]
    assert (len(parents), len(children), len(edges)) == (66, 191, 39)
    graph = nx.Graph()
    graph.add_nodes_from(ids)
    for n in children:
        graph.add_edge(n["parent_concept"], n["concept_id"], weight=7.0)
    for e in sorted(edges, key=lambda e: (e["source"], e["target"])):
        graph.add_edge(e["source"], e["target"], weight=0.65)
    layout = nx.spring_layout(graph, seed=41, iterations=900, k=0.23)
    xy = np.array([layout[c] for c in ids])
    width, height = 160 * PT_PER_MM, 85 * PT_PER_MM
    margin = 7.0
    xy -= xy.min(axis=0)
    xy = xy / xy.max(axis=0) * np.array([width-2*margin, height-2*margin]) + margin
    radius = np.array([1.5 if n.get("granularity") == "child" else 3.3
                       for n in nodes])
    # Anisotropic page fitting can bring circles too close. Resolve overlaps
    # without changing family membership or using graph scores as distances.
    required = radius[:, None] + radius[None, :] + 4.5
    np.fill_diagonal(required, 0)
    for _ in range(1500):
        delta = xy[:, None, :] - xy[None, :, :]
        dist = np.linalg.norm(delta, axis=2)
        overlap = np.maximum(required-dist, 0)
        if overlap.max() < 1e-6:
            break
        move = (delta / np.maximum(dist[:, :, None], 1e-9)
                * overlap[:, :, None] * 0.52).sum(axis=1)
        xy += move
        xy = np.clip(xy, margin, [width-margin, height-margin])
    dist = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=2)
    assert np.all(dist + np.eye(len(ids))*1000 >= required-1e-4)

    def visible(a, b, skip):
        v = b-a
        t = np.clip(((xy-a) @ v) / max(float(v @ v), 1e-9), 0, 1)
        distance = np.linalg.norm(xy-(a+t[:, None]*v), axis=1)
        distance[list(skip)] = 1000
        return bool(np.all(distance > radius+1.0))

    def route(source, target):
        si, ti = ix[source], ix[target]
        a, b = xy[si], xy[ti]
        skip = (si, ti)
        if visible(a, b, skip):
            path = [a, b]
        else:
            step = 1.0
            nx_, ny_ = int(width/step)+1, int(height/step)+1
            gx, gy = np.meshgrid(np.arange(nx_)*step, np.arange(ny_)*step)
            blocked = np.zeros((ny_, nx_), dtype=bool)
            for i, (x, y) in enumerate(xy):
                if i not in skip:
                    blocked |= (gx-x)**2+(gy-y)**2 < (radius[i]+1.8)**2
            start, end = tuple(np.rint(a/step).astype(int)), tuple(np.rint(b/step).astype(int))
            blocked[start[1], start[0]] = blocked[end[1], end[0]] = False
            heap = [(0.0, start)]
            costs, prev = {start: 0.0}, {}
            directions = [(dx, dy) for dx in (-1, 0, 1)
                          for dy in (-1, 0, 1) if dx or dy]
            while heap:
                _, cell = heapq.heappop(heap)
                if cell == end:
                    break
                for dx, dy in directions:
                    nxt = (cell[0]+dx, cell[1]+dy)
                    if not (0 <= nxt[0] < nx_ and 0 <= nxt[1] < ny_):
                        continue
                    if blocked[nxt[1], nxt[0]]:
                        continue
                    cost = costs[cell]+math.hypot(dx, dy)
                    if cost < costs.get(nxt, float("inf")):
                        costs[nxt], prev[nxt] = cost, cell
                        heapq.heappush(heap, (cost+math.dist(nxt, end), nxt))
            assert end in costs, (source, target, "no clear route")
            cells = [end]
            while cells[-1] != start:
                cells.append(prev[cells[-1]])
            raw = [a]+[np.array(p, dtype=float)*step for p in reversed(cells)]+[b]
            path, cur = [a], 0
            while cur < len(raw)-1:
                following = next((j for j in range(len(raw)-1, cur, -1)
                                  if visible(raw[cur], raw[j], skip)), None)
                assert following is not None, (source, target, "routing clearance")
                path.append(raw[following])
                cur = following
        # Trim to the circle boundaries before drawing the small arrowhead.
        path[0] = a+(path[1]-a)/np.linalg.norm(path[1]-a)*(radius[si]+0.4)
        path[-1] = b+(path[-2]-b)/np.linalg.norm(path[-2]-b)*(radius[ti]+0.5)
        assert all(visible(p, q, skip) for p, q in zip(path, path[1:]))
        return path

    def point(p):
        return f"({p[0]:.3f},{p[1]:.3f})"

    family = {n["concept_id"]: i for i, n in enumerate(parents)}
    output = ["% G1: the complete hierarchical ontology in a Bloom-style layout.",
              "% Generated with --graph-only; fixed spring seed 41. No node labels.",
              "% src: out/v4_3/v4_nodes.json and causal_edges.json (2026-10-18).",
              "% Positions are illustrative; link width encodes type only."]
    for n in parents:
        i = family[n["concept_id"]]
        colour = n["theme_color"]
        output.append(f"\\definecolor{{gof{i}}}{{HTML}}{{{colour[1:]}}}")
        output.append(f"\\definecolor{{goo{i}}}{{HTML}}{{{mix(colour, '#000000', .35)[1:]}}}")
    output += [r"\begin{tikzpicture}[x=1pt,y=-1pt,line join=round,",
               r"  >={Stealth[length=3.4pt,width=2.6pt]}]",
               f"\\path[use as bounding box] (0,0) rectangle ({width:.3f},{height+20:.3f});"]
    # Hierarchy edges precede the stronger inter-theme links and all nodes.
    for n in children:
        path = route(n["parent_concept"], n["concept_id"])
        output.append(r"\draw[edgeHierarchy,line width=.4pt,rounded corners=.6pt] "
                      +" -- ".join(map(point, path))+";")
    for e in sorted(edges, key=lambda e: (LINK_STYLE[e["relation"]][3], e["source"], e["target"])):
        path = route(e["source"], e["target"])
        _, sw, col, _ = LINK_STYLE[e["relation"]]
        output.append(f"\\draw[->,{col},line width={sw:g}pt,rounded corners=.6pt] "
                      +" -- ".join(map(point, path))+";")
    for i, n in enumerate(nodes):
        fam = family[n["parent_concept"] if n.get("granularity") == "child" else n["concept_id"]]
        output.append(f"\\filldraw[fill=gof{fam},draw=goo{fam},line width=.4pt] "
                      f"{point(xy[i])} circle[radius={radius[i]:g}pt];")
    for x, rel in ((55, "RELATES_TO"), (195, "INFLUENCES"), (340, "ENABLES")):
        _, sw, col, _ = LINK_STYLE[rel]
        y = height+13
        output.append(f"\\draw[->,{col},line width={sw:g}pt] ({x-21},{y:.3f}) -- ({x-3},{y:.3f});")
        output.append(f"\\node[anchor=west,font=\\footnotesize,inner sep=1pt] at ({x},{y:.3f}) "
                      +r"{\texttt{"+rel.replace("_", r"\_")+"}};")
    output.append(r"\end{tikzpicture}")
    target = Path(str(TEX_STEM).format("graph"))
    target.write_text("\n".join(output)+"\n", encoding="utf-8")
    print(f"G1: 66 themes, 191 sub-themes, 191 hierarchy edges, 39 links; "
          f"node and route clearances passed; {width/PT_PER_MM:g} x "
          f"{(height+20)/PT_PER_MM:.1f} mm")
    print(f"wrote {target.relative_to(REPO)}")


def write_graph_bloom() -> None:
    """G1 in the Neo4j Bloom layout (user, 2026-11-19).

    Node positions come from the user's Bloom export (BLOOM_LAYOUT), mapped to
    the v4.3 artifact by Neo4j element id and checked against Bloom's
    captions. Everything else is G1's style: family colours and outlines as
    in write_graph(), HAS_SUBTHEME edges grey without arrowheads, links by
    type, no node labels, the link-type legend below. Bloom's straight edges
    are kept; a link that would touch an unrelated node is bent just enough
    to clear it.
    """
    import numpy as np

    layout = json.loads(BLOOM_LAYOUT.read_text())["nodes"]
    nodes = sorted(json.loads(HIER_NODES.read_text())["nodes"],
                   key=lambda n: n["concept_id"])
    edges = json.loads(HIER_EDGES.read_text())["edges"]
    parents = [n for n in nodes if n.get("granularity") != "child"]
    children = [n for n in nodes if n.get("granularity") == "child"]
    assert (len(parents), len(children), len(edges)) == (66, 191, 39)
    at = {r["concept_id"]: r for r in layout}
    assert set(at) == {n["concept_id"] for n in nodes}, "layout/artifact ids"
    for n in nodes:
        r = at[n["concept_id"]]
        kind = "sub-theme" if n.get("granularity") == "child" else "theme"
        assert r["kind"] == kind, n["concept_id"]
        assert "".join(n["concept"].split()).lower().startswith(
            "".join(r["caption"].split()).lower()), (n["concept_id"], r["caption"])

    ids = [n["concept_id"] for n in nodes]
    ix = {cid: i for i, cid in enumerate(ids)}
    radius = np.array([1.5 if n.get("granularity") == "child" else 3.3
                       for n in nodes])
    raw = np.array([(at[c]["x"], at[c]["y"]) for c in ids])
    margin = 1.0
    lo = (raw - radius[:, None] / BLOOM_SCALE).min(axis=0)
    xy = (raw - lo) * BLOOM_SCALE + margin
    width, height = (xy + radius[:, None]).max(axis=0) + margin
    gap = np.linalg.norm(xy[:, None] - xy[None], axis=2) \
        - radius[:, None] - radius[None]
    np.fill_diagonal(gap, np.inf)
    assert gap.min() >= 2.0, f"nodes closer than 2 pt ({gap.min():.2f})"

    def clearance(pts, skip):
        """Smallest distance from the polyline pts to an unrelated circle."""
        best = np.inf
        for p, q in zip(pts, pts[1:]):
            v = q - p
            t = np.clip(((xy - p) @ v) / max(float(v @ v), 1e-9), 0, 1)
            d = np.linalg.norm(xy - (p + t[:, None] * v), axis=1) - radius
            d[list(skip)] = np.inf
            best = min(best, float(d.min()))
        return best

    def path(source, target, line_w):
        """Straight edge, or a quadratic bend that clears unrelated nodes;
        both ends trimmed to the circle boundaries (target end touches the
        arrow tip). Returns TikZ path syntax and the clearance in pt."""
        si, ti = ix[source], ix[target]
        a, b = xy[si], xy[ti]
        need = line_w / 2 + 1.0
        v = b - a
        normal = np.array([-v[1], v[0]]) / np.linalg.norm(v)
        u = np.linspace(0, 1, 41)[:, None]
        for k in [0.0] + [s * f for f in np.arange(0.02, 0.41, 0.02)
                          for s in (1, -1)]:
            ctrl = (a + b) / 2 + normal * k * np.linalg.norm(v)
            curve = (1 - u) ** 2 * a + 2 * (1 - u) * u * ctrl + u ** 2 * b
            c = clearance(curve, (si, ti))
            if c >= need:
                break
        else:
            raise AssertionError((source, target, "no clear bend"))
        start = a + (ctrl - a) / np.linalg.norm(ctrl - a) * (radius[si] + 0.4)
        end = b + (ctrl - b) / np.linalg.norm(ctrl - b) * (radius[ti] + 0.5)
        if k == 0.0:
            return f"{point(start)} -- {point(end)}", c, False
        c1, c2 = start + (ctrl - start) * 2 / 3, end + (ctrl - end) * 2 / 3
        return (f"{point(start)} .. controls {point(c1)} and {point(c2)} .. "
                f"{point(end)}"), c, True

    def point(p):
        return f"({p[0]:.3f},{p[1]:.3f})"

    family = {n["concept_id"]: i for i, n in enumerate(parents)}
    output = ["% G1: the complete hierarchical ontology in the Neo4j Bloom layout.",
              "% Generated with --graph-bloom (user, 2026-11-19). No node labels.",
              "% Positions: visualization/g1_bloom_layout.json (Bloom export),",
              "% scaled uniformly; colours, widths and node sizes as in G1.",
              "% src: out/v4_3/v4_nodes.json and causal_edges.json (2026-10-18).",
              "% Positions are illustrative; link width encodes type only."]
    for n in parents:
        i = family[n["concept_id"]]
        colour = n["theme_color"]
        output.append(f"\\definecolor{{gof{i}}}{{HTML}}{{{colour[1:]}}}")
        output.append(f"\\definecolor{{goo{i}}}{{HTML}}{{{mix(colour, '#000000', .35)[1:]}}}")
    output += [r"\begin{tikzpicture}[x=1pt,y=-1pt,line join=round,",
               r"  >={Stealth[length=3.4pt,width=2.6pt]}]",
               f"\\path[use as bounding box] (0,0) rectangle ({width:.3f},{height+20:.3f});"]
    worst, bent = np.inf, 0
    for n in children:
        d, c, curved = path(n["parent_concept"], n["concept_id"], SPOKE_W)
        worst, bent = min(worst, c), bent + curved
        output.append(r"\draw[edgeHierarchy,line width=.4pt] " + d + ";")
    for e in sorted(edges, key=lambda e: (LINK_STYLE[e["relation"]][3],
                                          e["source"], e["target"])):
        _, sw, col, _ = LINK_STYLE[e["relation"]]
        d, c, curved = path(e["source"], e["target"], sw)
        worst, bent = min(worst, c), bent + curved
        output.append(f"\\draw[->,{col},line width={sw:g}pt] " + d + ";")
    for i, n in enumerate(nodes):
        fam = family[n["parent_concept"] if n.get("granularity") == "child"
                     else n["concept_id"]]
        output.append(f"\\filldraw[fill=gof{fam},draw=goo{fam},line width=.4pt] "
                      f"{point(xy[i])} circle[radius={radius[i]:g}pt];")
    # legend: the three link types, centred under the graph (\footnotesize
    # \texttt at 12 pt base: 10 pt, 0.525 em per character)
    cells = [(rel, 21 + 2 + 5.25 * len(rel))
             for rel in ("RELATES_TO", "INFLUENCES", "ENABLES")]
    x = (width - sum(w for _, w in cells) - 2 * 14) / 2
    y = height + 13
    for rel, w in cells:
        _, sw, col, _ = LINK_STYLE[rel]
        output.append(f"\\draw[->,{col},line width={sw:g}pt] ({x:.3f},{y:.3f}) -- ({x+18:.3f},{y:.3f});")
        output.append(f"\\node[anchor=west,font=\\footnotesize,inner sep=1pt] at ({x+21:.3f},{y:.3f}) "
                      + r"{\texttt{" + rel.replace("_", r"\_") + "}};")
        x += w + 14
    output.append(r"\end{tikzpicture}")
    BLOOM_TEX.write_text("\n".join(output) + "\n", encoding="utf-8")
    print(f"G1 (Bloom): 66 themes, 191 sub-themes, 191 hierarchy edges, "
          f"39 links; closest node gap {gap.min():.2f} pt, closest edge "
          f"clearance {worst:.2f} pt, {bent} bent; {width/PT_PER_MM:.1f} x "
          f"{(height+20)/PT_PER_MM:.1f} mm")
    print(f"wrote {BLOOM_TEX.relative_to(REPO)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--preview", type=Path, help="directory for PNG previews")
    ap.add_argument("--graph-only", action="store_true",
                    help="write only the unlabelled Chapter 1 ontology graph")
    ap.add_argument("--graph-bloom", action="store_true",
                    help="write the Chapter 1 graph in the Neo4j Bloom layout")
    args = ap.parse_args()
    if args.graph_only:
        write_graph()
        return
    if args.graph_bloom:
        write_graph_bloom()
        return
    attrs, links = load()
    ids = sorted(attrs)
    order = ring_order(ids, links)
    probe = {c: Theme(c, **attrs[c]) for c in ids}
    order, turn, R = fit_ring(order, probe)
    for kind in ("flat", "hierarchical"):
        themes = {c: Theme(c, **attrs[c]) for c in ids}
        fig = build(kind, themes, links[kind], order, turn, R)
        svg, tikz = to_svg(fig), to_tikz(fig)
        print("\n".join(check(fig, svg, tikz)))
        svg_path = Path(str(SVG_STEM).format(kind))
        tex_path = Path(str(TEX_STEM).format(kind))
        svg_path.write_text(svg, encoding="utf-8")
        tex_path.write_text(tikz, encoding="utf-8")
        print(f"wrote {svg_path.relative_to(REPO)} and "
              f"{tex_path.relative_to(REPO)}")
        if args.preview:
            args.preview.mkdir(parents=True, exist_ok=True)
            preview(fig, args.preview / f"ontology_{kind}.png")


if __name__ == "__main__":
    main()

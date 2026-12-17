"""Reasoning context for the Generator.

Each evidence chunk is traced to its work, sub-theme
and theme. The chunks are grouped by sub-question and
theme, and the links between those themes are listed.
"""

from __future__ import annotations

import json
import os
import textwrap
import threading
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
_PIPE_OUT = REPO_ROOT / "visualization/concept_pipeline/out"
# ontology graph: v4 (default), v3 or v2 (flat, parents only)
_GRAPH = os.getenv("ONTOLOGY_GRAPH", "v4").lower()
if _GRAPH == "v2":
    NODES_ARTIFACT = _PIPE_OUT / "v2/meta_theme_nodes.json"
elif _GRAPH == "v4" and (_PIPE_OUT / "v4_nodes.json").exists():
    NODES_ARTIFACT = _PIPE_OUT / "v4_nodes.json"
else:
    NODES_ARTIFACT = _PIPE_OUT / "v3_nodes.json"
# v4 link file with the rationales for the Generator (none for other graphs)
LINKS_ARTIFACT = _PIPE_OUT / "causal_edges.json" if _GRAPH == "v4" else None

# German names: the uncitable causal hint of the plain prompt
REL_DE = {
    "CAUSES": "verursacht",
    "ENABLES": "ermöglicht",
    "PRECONDITION_OF": "ist Voraussetzung für",
    "INFLUENCES": "beeinflusst",
    "RELATES_TO": "steht in thematischer Beziehung zu",
}
DIRECTION_DE = {
    "causes": "Ursachen",
    "preconditions": "Voraussetzungen",
    "effects": "Folgen / Wirkungen",
    "none": "keine kausale Frage",
}
# name, meaning and direction of each relation type for the Generator
REL_EN = {
    "CAUSES": "causes",
    "PRECONDITION_OF": "is a precondition for",
    "ENABLES": "enables",
    "INFLUENCES": "influences",
    "RELATES_TO": "is related to",
}
REL_MEANING = {
    "CAUSES": "A brought B about; A precedes B.",
    "PRECONDITION_OF": "A had to hold before B could emerge.",
    "ENABLES": ("A made B possible, as an infrastructure, a capability or an "
                "institution; A precedes B."),
    "INFLUENCES": "A shaped B without strictly causing it; A precedes B.",
    "RELATES_TO": ("A and B treat related subject matter, and neither causes "
                   "the other; A is the earlier of the two."),
}
DEPENDENCY_RULE = (
    "Dependent sub-questions: a sub-question marked \"Depends on "
    "sub-question k\" asks about a work, person, place or event that the "
    "question names only through sub-question k. Answer sub-question k "
    "first and name the entity its chunks identify; then answer the "
    "dependent sub-question about that entity, citing the chunks of both. "
    "If the chunks of sub-question k do not identify it, say so instead of "
    "guessing."
)
MAX_TOPICS = 8
MAX_AUTHORS = 3
DEFINITION_CHARS = 400

_PROPS: dict[str, dict] | None = None
_RATIONALES: dict[tuple[str, str, str], str] | None = None
_PROPS_LOCK = threading.Lock()


@dataclass
class ReasoningContext:
    # system prompt block: relation types and links
    relations: str
    # user prompt block: sub-questions with their grouped chunks
    text: str
    # display order: position n-1 holds the index of chunk [n]
    order: list[int] = field(default_factory=list)
    # one entry per chunk in display order
    anchors: list[dict] = field(default_factory=list)
    # system prompt block about TODOs that
    # need another answer first ("" if none)
    dependencies: str = ""


def decade_note(link: dict) -> str:
    """The two linked themes' shared timeline, in German."""
    co = sorted(link.get("co_peak_decades") or [])
    if co:
        return ("gemeinsam am stärksten belegt: "
                + ", ".join(f"{d}er" for d in co))
    ps, pt = link.get("source_peak_decade"), link.get("target_peak_decade")
    if ps and pt:
        return f"keine gemeinsamen Jahrzehnte (Schwerpunkte {ps}er / {pt}er)"
    return "Zeitraum unbekannt"


def node_properties() -> dict[str, dict]:
    """German definition and topics per concept from
    the ontology build files (cached, {} if missing)."""
    global _PROPS
    with _PROPS_LOCK:
        if _PROPS is None:
            try:
                nodes = json.loads(NODES_ARTIFACT.read_text())["nodes"]
                _PROPS = {n["concept_id"]: n for n in nodes}
            except (OSError, KeyError, ValueError):
                _PROPS = {}
    return _PROPS


def link_rationales() -> dict[tuple[str, str, str], str]:
    """(source, relation, target) -> one-sentence
    rationale of the link (cached, {} if missing)."""
    global _RATIONALES
    with _PROPS_LOCK:
        if _RATIONALES is None:
            _RATIONALES = {}
            try:
                edges = (json.loads(LINKS_ARTIFACT.read_text())["edges"]
                         if LINKS_ARTIFACT else [])
                for e in edges:
                    if e.get("generator_rationale"):
                        _RATIONALES[(e["source"], e["relation"],
                                     e["target"])] = e["generator_rationale"]
            except (OSError, KeyError, ValueError):
                pass
    return _RATIONALES


def _node(snap, cid: str) -> dict:
    return {**(snap.nodes.get(cid) or {}), **(node_properties().get(cid) or {})}


def _label(snap, cid: str) -> str:
    n = _node(snap, cid)
    return n.get("concept_de") or n.get("concept") or cid


def _is_child(snap, cid: str) -> bool:
    return (snap.nodes.get(cid) or {}).get("granularity") == "child"


def _clip(text: str, n: int) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def concept_properties(snap, cid: str) -> str:
    """Time period, main authors, genres and topics/events of a concept."""
    n = _node(snap, cid)
    parts = []
    y0, y1 = n.get("year_min"), n.get("year_max")
    if y0 or y1:
        parts.append(f"Time period {y0 or '?'}–{y1 or '?'}")
    authors = [a for a in (n.get("top_authors") or []) if a][:MAX_AUTHORS]
    if authors:
        parts.append("Authors: " + ", ".join(authors))
    cats = n.get("source_categories") or []
    if cats:
        parts.append("Genres: " + ", ".join(cats))
    topics = (n.get("topics_normalized") or [])[:MAX_TOPICS]
    if topics:
        parts.append("Topics/Events: " + ", ".join(topics))
    return "; ".join(parts)


def anchor_file(fp: str, snap, masses: dict[str, float] | None = None) -> dict:
    """Find the sub-theme and theme of a file (None if it has none)."""
    members = snap.file_to_nodes.get(fp, [])
    kids = sorted(c for c in members if _is_child(snap, c))
    if kids:
        child = kids[0]
        return {"child": child,
                "parent": (snap.nodes.get(child) or {}).get("parent_concept")}
    parents = sorted(members, key=lambda c: (-(masses or {}).get(c, 0.0), c))
    return {"child": None, "parent": parents[0] if parents else None}


def chunk_label(snap, anchor: dict) -> str:
    """Return the "meta-theme > concept" label of a chunk."""
    if not anchor.get("parent"):
        return "(no meta-theme)"
    label = f"«{_label(snap, anchor['parent'])}»"
    if anchor.get("child"):
        label += f" › «{_label(snap, anchor['child'])}»"
    return label


def build_reasoning_context(
    todo_results: list[dict], chunks: list[dict], snap, *, excerpt,
    file_card=None,
) -> ReasoningContext:
    """Build the grouped chunk text and the links between their meta-themes."""
    if file_card is None:
        from agents.graph_retriever_agent import GraphRetrieverAgent

        file_card = GraphRetrieverAgent.file_card
    graphs = [(tr.get("graph") or {}) for tr in todo_results]
    masses = [((g.get("walk") or {}).get("node_mass") or {}) for g in graphs]

    # ---- trace every chunk: chunk -> work -> concept -> meta-theme ----
    traced: list[dict] = []
    for c in chunks:
        ti = c.get("todo_index", 0)
        fp = c.get("id") or ""
        a = anchor_file(fp, snap, masses[ti] if ti < len(masses) else None)
        a.update(todo_index=ti, file=fp)
        traced.append(a)

    order: list[int] = []
    anchors: list[dict] = []
    lines: list[str] = []
    defined: set[str] = set()

    def work_block(fp: str, idx: list[int], indent: str) -> None:
        card = file_card(fp) or {}
        first = chunks[idx[0]]
        meta = ", ".join(x for x in (
            card.get("author") or first.get("author") or "",
            str(card.get("year") or first.get("year") or ""),
            card.get("category") or first.get("category") or "") if x)
        title = card.get("title") or first.get("title") or fp
        lines.append(f"{indent}- Work «{title}»"
                     + (f" ({meta})" if meta else ""))
        topics = [t for t in (first.get("topics") or []) if t][:MAX_TOPICS]
        if topics:
            lines.append(f"{indent}  Topics of the work: " + ", ".join(topics))
        for i in idx:
            order.append(i)
            a = traced[i]
            lines.append(f"{indent}  [{len(order)}] {chunk_label(snap, a)}")
            lines.append(textwrap.indent(excerpt(chunks[i]), indent + "  "))
            anchors.append({
                **a, "number": len(order),
                "label": (_label(snap, a["child"]) if a["child"] else
                          _label(snap, a["parent"]) if a["parent"] else None),
            })

    # ---- per sub-question: meta-theme -> concept -> work -> chunks ----
    n_sub = max([len(todo_results)] + [a["todo_index"] + 1 for a in traced])
    has_deps = False
    for ti in range(n_sub):
        todo = todo_results[ti].get("todo", "") if ti < len(todo_results) else ""
        lines.append(f"Sub-question {ti + 1}: {todo}")
        deps = (todo_results[ti].get("depends_on") or []) if ti < len(todo_results) else []
        for dep in deps:
            bridge = f" «{dep['bridge']}»" if dep.get("bridge") else ""
            lines.append(f"Depends on sub-question {dep['needs']}: its answer "
                         f"identifies{bridge or ' the subject of this one'}; "
                         f"answer sub-question {dep['needs']} first.")
        has_deps = has_deps or bool(deps)
        tree: dict = {}   # meta-theme -> concept -> work -> chunk indices
        for i, a in enumerate(traced):
            if a["todo_index"] == ti:
                tree.setdefault(a["parent"], {}).setdefault(a["child"], {}) \
                    .setdefault(a["file"], []).append(i)
        if not tree:
            lines += ["No evidence chunks were found for this sub-question.", ""]
            continue
        # first seen = best rank; chunks without a theme go last
        for p in sorted(tree, key=lambda p: p is None):
            if p is None:
                lines.append("Without a meta-theme:")
                for fp, idx in tree[None][None].items():
                    work_block(fp, idx, "  ")
                continue
            lines.append(f"Meta-theme: {_label(snap, p)}")
            for ch in sorted(tree[p], key=lambda c: c is None):
                if ch is None:
                    lines.append("  Works directly under the meta-theme:")
                elif ch in defined:
                    lines.append(f"  Concept: {_label(snap, ch)} (defined above)")
                else:
                    defined.add(ch)
                    lines.append(f"  Concept: {_label(snap, ch)}")
                    cn = _node(snap, ch)
                    definition = cn.get("definition_de") or cn.get("definition")
                    if definition:
                        lines.append("  Definition: "
                                     + _clip(definition, DEFINITION_CHARS))
                    props = concept_properties(snap, ch)
                    if props:
                        lines.append(f"  {props}")
                for fp, idx in tree[p][ch].items():
                    work_block(fp, idx, "    ")
        lines.append("")

    # ---- links between meta-themes that both hold chunks ----
    held: dict[str, list[int]] = {}
    for a in anchors:
        if a["parent"]:
            held.setdefault(a["parent"], []).append(a["number"])
    links = []
    for src in held:
        for tgt, rel, _w, e in snap.causal_out.get(src, []):
            if tgt in held and tgt != src:
                links.append((rel, src, tgt, e or {}))
        # RELATES_TO: once per pair, in its stored direction
        for tgt, _w, e in getattr(snap, "related", {}).get(src, []):
            if tgt in held and tgt != src and (e or {}).get("source") == src:
                links.append(("RELATES_TO", src, tgt, e or {}))
    links.sort(key=lambda l: list(REL_EN).index(l[0])
               if l[0] in REL_EN else len(REL_EN))

    def numbers(p: str) -> str:
        return ", ".join(f"[{n}]" for n in held[p])

    why = link_rationales()
    rel_lines = ["The meta-themes of the chunks are connected by these "
                 "relations:"]
    for rel in dict.fromkeys(l[0] for l in links):
        meaning = REL_MEANING.get(rel)
        rel_lines.append(f"- {REL_EN.get(rel, rel.lower())}"
                         + (f": {meaning}" if meaning else ""))
    for rel, src, tgt, e in links:
        line = (f"- «{_label(snap, src)}» {REL_EN.get(rel, rel.lower())} "
                f"«{_label(snap, tgt)}»")
        if rel == "RELATES_TO" and e.get("symmetric"):
            line += " (no time order)"
        line += f" — connects {numbers(src)} with {numbers(tgt)}."
        if why.get((src, rel, tgt)):
            line += f" Why: {why[(src, rel, tgt)]}"
        rel_lines.append(line)
    if not links:
        rel_lines.append("- none: the meta-themes of these chunks are not "
                         "connected.")

    return ReasoningContext(relations="\n".join(rel_lines),
                            text="\n".join(lines).rstrip(),
                            order=order, anchors=anchors,
                            dependencies=DEPENDENCY_RULE if has_deps else "")

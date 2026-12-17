"""
Graph traversal for the Graph_Retriever agent — Ingestion-and-Retrieval.md §B.5.

Implements the **single unified Personalized PageRank walk** over the v3 union
graph (66 parent :MetaTheme + 177 children, HAS_SUBTHEME + causal DAG), with
query-scoped edge weights (v3.3, 2026-10-09):

- causal edges      → a neutral unit (``CAUSAL_EDGE_UNIT``) in the per-node
  normalization, and ``agreement_score`` as the edge's DAMPING factor: mass
  passed = d × agreement × unit / total out-weight, so a less certain link
  loses mass instead of only losing share (the rest leaks). Crossed in the
  way the TODO's causal intent asks: forward (cause → effect) for effect
  and non-causal questions, backward for "what caused X", backward along
  PRECONDITION_OF / ENABLES only for "what were the preconditions of X"
- hierarchy edges   → the child's relevance to the query: mean of the top-3
  cos(query, member file Description) (``child_file_relevance``), used raw
  (default) so children compete with the parent's causal links — a parent
  whose children don't fit the query sends more mass along its links;
  ``sibling_relative`` keeps the children's neutral total (A/B)

The walk runs locally over the in-memory snapshot (2026-10-04). The graph is
tiny (243 nodes, acyclic), so the exact computation takes milliseconds. With
``CAUSAL_WEIGHT_MODE=share`` and ``HIERARCHY_WEIGHT_MODE=sibling_relative``
it reproduces Neo4j GDS ``gds.pageRank`` with ``sourceNodes`` (the pre-v3.3
walk); agreement-scaled damping has no GDS equivalent, so the default walk
no longer matches GDS — by design.

v4 (2026-10-18, Ontology_v4.md §9): parent-only ``RELATES_TO`` links are
walked for the causal intents none / effects and never for causes /
preconditions; their transmission is the link's ``agreement_score`` and
their normalization weight the target parent's query relevance
(``RELATED_WEIGHT_MODE``). v4.1 (Ontology_v4.md §16): every link points from
the parent with the earlier timeline to the later one and RELATES_TO is
walked along its direction only, so the union graph is acyclic again; a
v4.0 link stored with ``symmetric: true`` is still walked both ways (2-cycles
that the delta propagation damps). The walk reads the separate Aura
instance "Ontology_v4" (NEO4J_URI2) by default; ``ONTOLOGY_GRAPH=v3`` reads
DTA-Corpus (the v3.4 graph). v4.3 (Ontology_v4.md §18): the
agreement_score is graded by the link's evidence; the untransmitted share
of a link dissipates (``LINK_LOSS_MODE``; ``redistribute`` hands it to the
sending parent's own children — tied on v6, §18.5, so not the default).

v2 (2026-10-25, Enhanced-Ontology.md §14): ``ONTOLOGY_GRAPH=v2`` walks the
flat v2 snapshot (66 parents, 23 causal links, no children) with the same
code. Every causal link passes d × agreement_score of its share and
dissipates the rest (21 links at 0.667, 2 at 1.0); without children
``redistribute`` equals ``dissipate``.

The walk returns node masses; the analytic reflection boost (γ) and file
inheritance run afterwards — children are pure sinks, so no second walk is
needed (B.5 evidence). File inheritance (v3.3): score(f) = max(child mass,
parent mass) × cos(query, f's Description) (+ β·parent bonus).
"""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

# gds.pageRank defaults, reproduced by GraphWalker.ppr
DAMPING = 0.85
PPR_MAX_ITERATIONS = 20
PPR_TOLERANCE = 1e-7
PPR_MIN_SCORE = 1e-6      # masses at or below this are dropped

# HAS_SUBTHEME weights from the query-child relevances:
#   raw (default since v3.3, user decision 2026-10-09) — the relevances
#     themselves are the weights; they compete with the causal links' units
#     for the parent's outflow
#   sibling_relative — each parent's children keep the neutral total
#     weight (neutral × n_children), split among the siblings in proportion
#     to their relevances: they decide which sibling gets how much, never
#     how much a parent sends down vs along causal edges (pre-v3.3 default)
HIERARCHY_WEIGHT_MODE = os.getenv("HIERARCHY_WEIGHT_MODE", "raw").lower()

# Causal edges (v3.3, user decision 2026-10-09):
#   damping (default) — every causal link counts CAUSAL_EDGE_UNIT in the
#     per-node normalization and its agreement_score scales the damping:
#     mass passed = d × agreement × unit / W; (1 − agreement) of the link's
#     share leaks, so the score acts outside the normalization
#   share — agreement_score is the normalization weight (pre-v3.3; with
#     every out-edge of a node normalized, it only set relative shares)
CAUSAL_WEIGHT_MODE = os.getenv("CAUSAL_WEIGHT_MODE", "damping").lower()
CAUSAL_EDGE_UNIT = 1.0

# File inheritance weights (v3.3, user decision 2026-10-09):
#   query (default) — cos(query, file Description) from the stored jina-v3
#     ``descriptions`` vectors, so score(f) = max(child, parent mass) × cos
#   concept_align — cos(concept definition, file Description), the
#     query-independent member alignment (2026-09-11, kept for A/B)
FILE_WEIGHT_MODE = os.getenv("FILE_WEIGHT_MODE", "query").lower()
CHILD_RELEVANCE_TOPK = 3      # child relevance = mean of its top-3 file cosines
QUERY_COS_FLOOR = 0.01        # keeps every file / child weight positive

# Intent-directed causal walk (2026-10-04, user directive): the TODO's
# causal intent decides which way mass crosses the causal links. Causal
# links point cause -> effect, so a walk seeded at the event X itself can
# reach X's causes only against the link direction.
#   none / effects — forward, cause -> effect, every relation type (the
#                    pre-2026-10-04 behaviour)
#   causes         — backward, effect -> cause, every relation type
#   preconditions  — backward along PRECONDITION_OF and ENABLES only (the
#                    two types that name a condition the target needed)
# Hierarchy edges always run parent -> child. Reversing the causal DAG
# keeps the union graph acyclic.
CAUSAL_DIRECTIONS = ("none", "effects", "causes", "preconditions")

# v4 RELATES_TO (2026-10-18, Ontology_v4.md §9): an association, not a
# cause — walked only under these intents; along its direction (earlier ->
# later parent, v4.1), both ways only for a v4.0 link stored symmetric.
#   query (default) — normalization weight = the target parent's query
#     relevance (mean of its top-k member-file query cosines), so a related
#     parent competes with the seed's children on equal terms
#   unit — CAUSAL_EDGE_UNIT, like a causal link (A/B)
#   off  — RELATES_TO not walked (A/B, and the v3.3 formula checks)
RELATED_REL = "RELATES_TO"
RELATED_WALK_DIRECTIONS = frozenset({"none", "effects"})
RELATED_WEIGHT_MODE = os.getenv("RELATED_WEIGHT_MODE", "query").lower()

# v4.3 (2026-10-18, Ontology_v4.md §18.6): what happens to the share a link
# does not transmit — (1 − agreement_score) of the link's share of its
# source parent's out-flow:
#   dissipate (default) — it leaves the walk (the mass is lost)
#   redistribute — it goes to the source parent's own children, in
#     proportion to their HAS_SUBTHEME weights (their query relevance); a
#     parent without children still loses it
LINK_LOSS_MODE = os.getenv("LINK_LOSS_MODE", "dissipate").lower()

# Graph read by GraphStore: v4 (default since 2026-10-18, user directive) =
# NEO4J_URI2, the Ontology_v4 instance (v4.3); v3 = NEO4J_URI, DTA-Corpus
# (the v3.4 graph); v2 (2026-10-25, Enhanced-Ontology.md §14) = the flat
# ablation arm — the frozen snapshot out/v2 (66 parents, their 23 causal
# links, no children), read from the local files: v2 lives in no Aura
# instance
ONTOLOGY_GRAPH = os.getenv("ONTOLOGY_GRAPH", "v4").lower()
V2_SNAPSHOT_DIR = (Path(__file__).resolve().parent.parent
                   / "visualization/concept_pipeline/out/v2")
# v4 without a reachable Aura instance (the Ontology_v4 instance no longer
# resolves, 2026-11-22): out/v4_3/aura_export.json is the GraphStore
# snapshot every v7_ext run recorded from Aura
# (eval/test/results/*-eval_v7_ext.graph.json, 2026-11-10/11, identical in
# all eight runs) — the same node and edge rows, in Neo4j's order.
# ONTOLOGY_SOURCE: auto (default) = Neo4j, the export when NEO4J_URI2 is
# unset or Neo4j cannot be reached; neo4j = never the export; local =
# always the export
ONTOLOGY_SOURCE = os.getenv("ONTOLOGY_SOURCE", "auto").lower()
V4_EXPORT = (Path(__file__).resolve().parent.parent
             / "visualization/concept_pipeline/out/v4_3/aura_export.json")
_CAUSAL_WALK: dict[str, tuple[str, frozenset | None]] = {
    "none": ("forward", None),
    "effects": ("forward", None),
    "causes": ("backward", None),
    "preconditions": ("backward", frozenset({"PRECONDITION_OF", "ENABLES"})),
}


def causal_walk_spec(direction: str | None) -> tuple[str, frozenset | None]:
    """(way, relation types walked or None = all) for a causal intent."""
    return _CAUSAL_WALK.get((direction or "none").lower(), _CAUSAL_WALK["none"])

# --------------------------------------------------------------------------- #
# Member-alignment cache (2026-09-11): cosine(concept def, file description)
# from the ALREADY-STORED jina-v3 vectors — metatheme_concepts points (all
# 243 concept nodes, ingestion stage "concepts") × descriptions points (one
# per file). Computed locally (L2-normalized → dot == cosine); no
# re-embedding. Weights the per-file inheritance inside files_from_masses so
# the graph lane discriminates the concept's most-aligned members (the same
# signal the eval dataset's gold_files are drawn by — jina-v3 best-fit)
# instead of giving every member the same mass.
# --------------------------------------------------------------------------- #
_MEMBER_ALIGN: dict[tuple[str, str], float] | None = None
_MEMBER_ALIGN_LOCK = threading.Lock()
_MEMBER_ALIGN_STATS = {"concepts": 0, "files": 0, "pairs": 0, "missing": 0}


def _unit(vec: list[float]) -> "np.ndarray":
    import numpy as np

    v = np.asarray(vec, dtype=np.float32)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def _scroll_all(client, collection_name: str, max_points: int,
                vector_names: tuple[str, ...] = ("dense",)
                ) -> dict[str, list[float]]:
    """Scroll a collection's id -> dense vector map (paginated; Qdrant
    scroll caps at 1000 points per call). ``vector_names`` is a preference
    order: per point, the first named vector present wins (concepts:
    ``dense_de`` then the heterogeneous ``dense`` fallback)."""
    out: dict[str, list[float]] = {}
    offset = None
    while len(out) < max_points:
        pts, offset = client.scroll(
            collection_name=collection_name,
            with_vectors=list(vector_names), limit=1000, offset=offset,
        )
        for pt in pts:
            if isinstance(pt.vector, dict):
                vec = next((pt.vector[n] for n in vector_names
                            if pt.vector.get(n)), None)
            else:
                vec = pt.vector
            key = pt.payload.get("concept_id") or pt.payload.get("ID")
            if key and vec:
                out[key] = vec
        if not offset:
            break
    return out


def _load_member_alignment() -> dict[tuple[str, str], float]:
    """Populate the (concept_id, filepath) -> cosine cache from Qdrant.

    Recall-safe by design: any concept or description vector that is
    missing/unreadable simply contributes no cache entry — files_from_masses
    falls back to weight 1.0 for those members (the pre-W2 equal-mass
    behavior for that pair).
    """
    global _MEMBER_ALIGN
    with _MEMBER_ALIGN_LOCK:
        if _MEMBER_ALIGN is not None:
            return _MEMBER_ALIGN
        import os

        # eval/standalone callers may reach this before any dotenv load
        try:
            from dotenv import load_dotenv

            load_dotenv(Path(__file__).resolve().parent.parent / ".env")
        except Exception:  # noqa: BLE001
            pass

        # concept side follows CONCEPT_VECTOR_MODE: homogeneous German
        # ``dense_de`` (de / de_margin — no query here, so no margin gate)
        # or the heterogeneous ``dense`` baseline (hetero, A/B)
        hetero = os.getenv("CONCEPT_VECTOR_MODE", "de_margin").lower() == \
            "hetero"
        concept_vector_names = ("dense",) if hetero else ("dense_de", "dense")
        cache_path = Path(__file__).resolve().parent / (
            "_member_align_cache.json" if hetero
            else "_member_align_cache_de.json"
        )
        if cache_path.exists():
            import json

            try:
                _MEMBER_ALIGN = {
                    tuple(k.split("\x00")): float(v)
                    for k, v in json.loads(
                        cache_path.read_text(encoding="utf-8")
                    ).items()
                }
                _MEMBER_ALIGN_STATS["pairs"] = len(_MEMBER_ALIGN)
                logger.info(
                    "member alignment: %d cached pairs loaded from %s",
                    len(_MEMBER_ALIGN), cache_path,
                )
                return _MEMBER_ALIGN
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "member align cache unreadable (%s) — rebuilding", exc
                )
        # live build from the stored vectors
        from qdrant_client import QdrantClient

        client = QdrantClient(
            url=os.getenv("QDRANT_URL"),
            api_key=os.getenv("QDRANT_API_KEY") or None,
            timeout=120,
        )
        # concept side: homogeneous German ``dense_de`` (2026-10-02) — the
        # file Descriptions are German, so DE<->DE is the faithful
        # alignment; heterogeneous ``dense`` only where no DE vector exists
        concept_vecs = _scroll_all(
            client,
            os.getenv("QDRANT_METATHEME_COLLECTION", "metatheme_concepts"),
            max_points=1000,
            vector_names=concept_vector_names,
        )
        file_vecs = _scroll_all(
            client,
            os.getenv("QDRANT_DESCRIPTIONS_COLLECTION", "descriptions"),
            max_points=10000,
        )
        # member pair cosines (only (cid, fp) pairs in the ontology's
        # member lists — never the full 243 x 3337 cross product)
        snap = GraphStore().snapshot()
        align: dict[tuple[str, str], float] = {}
        missing = 0
        for cid, node in snap.nodes.items():
            raw_cv = concept_vecs.get(cid)
            if not raw_cv:
                continue
            cv = _unit(raw_cv)
            for fp in node.get("member_filepaths") or []:
                fv = file_vecs.get(fp)
                if not fv:
                    missing += 1
                    continue
                align[(cid, fp)] = float(cv @ _unit(fv))
        _MEMBER_ALIGN = align
        _MEMBER_ALIGN_STATS.update(
            {"concepts": len(concept_vecs), "files": len(file_vecs),
             "pairs": len(align), "missing": missing}
        )
        logger.info(
            "member alignment: %d concepts x %d files -> %d pair cosines "
            "(%d missing file vectors)",
            len(concept_vecs), len(file_vecs), len(align), missing,
        )
        if align:
            import json

            try:
                cache_path.write_text(json.dumps(
                    {"\x00".join(k): v for k, v in align.items()}
                ), encoding="utf-8")
            except OSError as exc:
                logger.warning("member align cache not written: %s", exc)
        return _MEMBER_ALIGN


def member_alignment() -> dict[tuple[str, str], float]:
    """Public accessor — returns {} when the cache cannot be built (e.g. no
    Qdrant env): files_from_masses then keeps equal masses (recall-safe)."""
    try:
        return _load_member_alignment() or {}
    except Exception as exc:  # noqa: BLE001
        logger.warning("member alignment unavailable: %s", exc)
        return {}


# --------------------------------------------------------------------------- #
# Query-driven weights (v3.3, 2026-10-09): cos(query, file Description) from
# the stored jina-v3 ``descriptions`` vectors (retrieval.passage — the same
# space Layer 1 searches), loaded ONCE per process (3,337 x 1024, ~14 MB) and
# compared with the sub-query's retrieval.query vector by one matrix-vector
# product. Drive both the file inheritance and the HAS_SUBTHEME weights.
# --------------------------------------------------------------------------- #
_DESC_MATRIX: tuple[list[str], "np.ndarray"] | None = None
_DESC_LOCK = threading.Lock()


def description_matrix() -> tuple[list[str], "np.ndarray"]:
    """(file ids, L2-normalized Description vectors) — cached per process."""
    global _DESC_MATRIX
    with _DESC_LOCK:
        if _DESC_MATRIX is not None:
            return _DESC_MATRIX
        import numpy as np

        try:
            from dotenv import load_dotenv

            load_dotenv(Path(__file__).resolve().parent.parent / ".env")
        except Exception:  # noqa: BLE001
            pass
        from qdrant_client import QdrantClient

        client = QdrantClient(
            url=os.getenv("QDRANT_URL"),
            api_key=os.getenv("QDRANT_API_KEY") or None,
            timeout=120,
        )
        vecs = _scroll_all(
            client,
            os.getenv("QDRANT_DESCRIPTIONS_COLLECTION", "descriptions"),
            max_points=10000,
        )
        ids = sorted(vecs)
        mat = np.asarray([vecs[i] for i in ids], dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        mat = mat / np.where(norms > 0, norms, 1.0)
        _DESC_MATRIX = (ids, mat)
        logger.info("description vectors: %d files cached", len(ids))
        return _DESC_MATRIX


def query_file_cosines(query_vec) -> dict[str, float]:
    """cos(query, file Description) for every file, floored at
    QUERY_COS_FLOOR; {} when the vectors are unavailable (callers then fall
    back to the concept alignment)."""
    if query_vec is None:
        return {}
    try:
        ids, mat = description_matrix()
    except Exception as exc:  # noqa: BLE001
        logger.warning("description vectors unavailable: %s", exc)
        return {}
    q = _unit(list(query_vec))
    cos = mat @ q
    return {fp: max(float(c), QUERY_COS_FLOOR) for fp, c in zip(ids, cos)}


def child_file_relevance(
    snap: "GraphSnapshot", query_cos: dict[str, float],
    topk: int = CHILD_RELEVANCE_TOPK,
) -> dict[str, float]:
    """Per child: mean of its top-k member-file query cosines — the
    HAS_SUBTHEME weight (a child with fewer files averages all of them;
    a child without any cached file gets no entry → neutral weight)."""
    if not query_cos:
        return {}
    out: dict[str, float] = {}
    for cid in snap.children:
        cs = sorted(
            (query_cos[fp] for fp in snap.node_to_files.get(cid, [])
             if fp in query_cos),
            reverse=True,
        )[:topk]
        if cs:
            out[cid] = max(sum(cs) / len(cs), QUERY_COS_FLOOR)
    return out


def parent_file_relevance(
    snap: "GraphSnapshot", query_cos: dict[str, float],
    topk: int = CHILD_RELEVANCE_TOPK,
) -> dict[str, float]:
    """Per parent on a RELATES_TO link (either end): mean of its top-k
    member-file query cosines — the normalization weight of a RELATES_TO link
    into it under RELATED_WEIGHT_MODE=query (the same measure as
    child_file_relevance)."""
    if not query_cos:
        return {}
    out: dict[str, float] = {}
    ends = set(snap.related) | {t for links in snap.related.values()
                                for t, *_ in links}
    for pid in sorted(ends):
        cs = sorted(
            (query_cos[fp] for fp in snap.node_to_files.get(pid, [])
             if fp in query_cos),
            reverse=True,
        )[:topk]
        if cs:
            out[pid] = max(sum(cs) / len(cs), QUERY_COS_FLOOR)
    return out


@dataclass
class GraphSnapshot:
    """All :MetaTheme nodes + edges loaded once into memory (per process)."""

    nodes: dict[str, dict]                      # concept_id -> props
    parents: list[str]                           # 66 parent concept_ids
    children: list[str]                          # 177 child concept_ids
    children_of: dict[str, list[str]]            # parent_id -> [child_id]
    parent_of: dict[str, str]                    # child_id -> parent_id
    causal_out: dict[str, list[tuple[str, str, float, dict]]]
    file_to_nodes: dict[str, list[str]]          # filepath -> [concept_ids]
    node_to_files: dict[str, list[str]]          # concept_id -> member_filepaths
    edges: list[dict] = field(default_factory=list)
    # v4 RELATES_TO out-adjacency: parent -> [(parent, agreement, edge)];
    # source -> target (v4.1 timeline-directed), plus the reverse for a v4.0
    # link stored with symmetric = true
    related: dict[str, list[tuple[str, float, dict]]] = field(
        default_factory=dict)


# Node / link properties GraphStore reads — one list for the Neo4j queries
# and the local v2 snapshot (a property a node or link lacks is None)
_NODE_PROPS = (
    "concept_id", "concept", "definition", "concept_de", "alternatives",
    "alternatives_de", "granularity", "parent_concept", "member_filepaths",
    "member_point_ids", "member_count", "nli_entailment_rate", "status",
    "theme_color", "theme_color_group", "representative_titles", "year_min",
    "year_max", "top_authors", "persons", "decades", "source_parents",
    "source_categories", "n_child_themes",
)
_EDGE_PROPS = (
    "agreement_score", "rationale", "confirmed_by", "judged_by", "symmetric",
    "temporal_check", "corroborated", "shared_decades", "decade_overlap",
    "co_peak_decades", "source_peak_decade", "target_peak_decade",
    "peak_lag_years",
)


class GraphStore:
    """Loads the :MetaTheme union graph once, in memory — from Neo4j Aura,
    for ONTOLOGY_GRAPH=v2 from the local snapshot ``out/v2``, and for v4
    from the Aura export ``out/v4_3/aura_export.json`` when Neo4j is unset
    or unreachable (``ONTOLOGY_SOURCE``)."""

    def __init__(self, driver=None, database: str | None = None):
        self._snapshot: GraphSnapshot | None = None
        self._lock = threading.Lock()
        self.driver, self.database = driver, database
        if ONTOLOGY_GRAPH == "v2":
            return              # local snapshot: v2 lives in no Aura instance
        import os

        from dotenv import load_dotenv
        from neo4j import GraphDatabase

        load_dotenv()
        # Neo4j emits advisory notifications (id() deprecation, gds.graph.drop
        # schema deprecation, etc.) on every query; they pollute the server
        # log without carrying action items. Keep the logger for real errors.
        logging.getLogger("neo4j.notifications").setLevel(logging.ERROR)
        if ONTOLOGY_GRAPH == "v4":
            # Ontology_v4 instance (Ontology_v4.md §10): its own credentials
            # and database (the instance id unless NEO4J_DATABASE2 is set)
            uri = os.getenv("NEO4J_URI2", "")
            user, password = os.getenv("NEO4J_USER2"), os.getenv("NEO4J_PASSWORD2")
            default_db = os.getenv("NEO4J_DATABASE2") or (
                uri.split("://", 1)[-1].split(".", 1)[0] if uri else "neo4j")
        else:
            uri = os.getenv("NEO4J_URI")
            user, password = os.getenv("NEO4J_USER"), os.getenv("NEO4J_PASSWORD")
            default_db = os.getenv("NEO4J_DATABASE", "neo4j")
        self.database = database or default_db
        # v4 without NEO4J_URI2 reads the local export (ONTOLOGY_SOURCE)
        if driver is None and not (ONTOLOGY_GRAPH == "v4" and not uri):
            driver = GraphDatabase.driver(uri, auth=(user, password))
        self.driver = driver

    def close(self) -> None:
        """Close the Neo4j driver (nothing to close for the local v2)."""
        if self.driver is not None:
            self.driver.close()

    def snapshot(self, refresh: bool = False) -> GraphSnapshot:
        with self._lock:
            if self._snapshot is None or refresh:
                self._snapshot = self._load()
            return self._snapshot

    @staticmethod
    def _rows_from_snapshot(d: Path) -> tuple[list[dict], list[dict]]:
        """Node and link rows of a snapshot directory, shaped like the
        Neo4j query rows (``relation`` becomes ``rel``)."""
        import json

        manifest = json.loads((d / "manifest.json").read_text())
        nodes = json.loads((d / manifest["node_artifact"]).read_text())["nodes"]
        links = json.loads((d / manifest["edge_artifact"]).read_text())["edges"]
        rows = [{p: n.get(p) for p in _NODE_PROPS} for n in nodes]
        edges = [{"source": e["source"], "target": e["target"],
                  "rel": e["relation"], **{p: e.get(p) for p in _EDGE_PROPS}}
                 for e in links]
        return rows, edges

    @staticmethod
    def _rows_from_export(path: Path) -> tuple[list[dict], list[dict]]:
        """Node and edge rows of a GraphStore export ({"nodes": {id: row}
        | [row], "edges": [row]}), exactly as the Neo4j queries return
        them."""
        import json

        data = json.loads(path.read_text(encoding="utf-8"))
        nodes = data["nodes"]
        rows = [dict(n) for n in (nodes.values() if isinstance(nodes, dict)
                                  else nodes)]
        return rows, [dict(e) for e in data["edges"]]

    def _rows_from_neo4j(self) -> tuple[list[dict], list[dict]]:
        q_nodes = "MATCH (m:MetaTheme) RETURN " + ", ".join(
            f"m.{p} AS {p}" for p in _NODE_PROPS)
        q_edges = (
            "MATCH (a:MetaTheme)-[r]->(b:MetaTheme) "
            "RETURN a.concept_id AS source, b.concept_id AS target, "
            "type(r) AS rel, " + ", ".join(
                f"r.{p} AS {p}" for p in _EDGE_PROPS))
        with self.driver.session(database=self.database) as s:
            rows = [dict(rec) for rec in s.run(q_nodes)]
            edges = [dict(r) for r in s.run(q_edges)]
        return rows, edges

    def _load(self) -> GraphSnapshot:
        export = f"local export out/v4_3/{V4_EXPORT.name}"
        if ONTOLOGY_GRAPH == "v2":
            rows, edges = self._rows_from_snapshot(V2_SNAPSHOT_DIR)
            source = f"local snapshot out/{V2_SNAPSHOT_DIR.name}"
        elif ONTOLOGY_GRAPH == "v4" and (
                ONTOLOGY_SOURCE == "local"
                or (ONTOLOGY_SOURCE == "auto" and self.driver is None)):
            rows, edges = self._rows_from_export(V4_EXPORT)
            source = export
        else:
            from neo4j.exceptions import DriverError, Neo4jError

            try:
                rows, edges = self._rows_from_neo4j()
                source = f"Neo4j {self.database}"
            except (DriverError, Neo4jError, OSError) as exc:
                if not (ONTOLOGY_GRAPH == "v4" and ONTOLOGY_SOURCE == "auto"):
                    raise
                logger.warning("Neo4j unreachable (%s: %s) — Ontology v4.3 "
                               "from the %s", type(exc).__name__, exc, export)
                rows, edges = self._rows_from_export(V4_EXPORT)
                source = export
        nodes: dict[str, dict] = {}
        parents, children = [], []
        children_of: dict[str, list[str]] = {}
        parent_of: dict[str, str] = {}
        node_to_files: dict[str, list[str]] = {}
        file_to_nodes: dict[str, list[str]] = {}
        for n in rows:
            cid = n["concept_id"]
            nodes[cid] = n
            if n.get("granularity") == "child":
                children.append(cid)
                p = n.get("parent_concept")
                parent_of[cid] = p
                children_of.setdefault(p, []).append(cid)
            else:
                parents.append(cid)
            fps = n.get("member_filepaths") or []
            node_to_files[cid] = fps
            for fp in fps:
                file_to_nodes.setdefault(fp, []).append(cid)

        causal_out: dict[str, list[tuple[str, str, float, dict]]] = {}
        related: dict[str, list[tuple[str, float, dict]]] = {}
        for e in edges:
            if e["rel"] == "HAS_SUBTHEME":
                continue
            w = float(e.get("agreement_score") or 0.6)
            if e["rel"] == RELATED_REL:
                related.setdefault(e["source"], []).append((e["target"], w, e))
                if e.get("symmetric"):
                    related.setdefault(e["target"], []).append(
                        (e["source"], w, e))
                continue
            causal_out.setdefault(e["source"], []).append(
                (e["target"], e["rel"], w, e)
            )

        snap = GraphSnapshot(
            nodes=nodes, parents=parents, children=children,
            children_of=children_of, parent_of=parent_of,
            causal_out=causal_out, file_to_nodes=file_to_nodes,
            node_to_files=node_to_files, edges=edges, related=related,
        )
        logger.info(
            "GraphStore (%s, %s): %d nodes (%d parents, %d children), %d "
            "edges (%d RELATES_TO), %d member files",
            ONTOLOGY_GRAPH, source, len(nodes), len(parents), len(children),
            len(edges), sum(1 for e in edges if e["rel"] == RELATED_REL),
            len(file_to_nodes),
        )
        return snap


@dataclass
class WalkResult:
    """Result of one unified PPR walk + reflection boost + file inheritance."""

    node_mass: dict[str, float]              # final (post-boost) node masses
    seed_ids: list[str]
    boosted_children: list[str]
    file_scores: dict[str, float]           # filepath -> graph score
    method: str                             # "local_ppr" | "no_seeds"
    elapsed_ms: float
    trajectory: list[dict]                  # per-edge traversal record for UI


class GraphWalker:
    """The single unified PPR walk, computed locally over the snapshot."""

    def __init__(self, store: GraphStore):
        self.store = store

    # ------------------------------------------------------------------ #
    # unified walk + analytic boost + file inheritance
    # ------------------------------------------------------------------ #
    def run(
        self,
        seed_ids: list[str],
        child_cosine: dict[str, float] | None = None,
        reflection_boost: float = 1.0,
        reflected_children: list[str] | None = None,
        hierarchy_neutral_weight: float = 1.0,
        beta: float = 0.05,
        child_bonus: bool = True,
        direction: str | None = None,
        file_weight: dict[str, float] | None = None,
    ) -> WalkResult:
        t0 = time.perf_counter()
        snap = self.store.snapshot()
        child_cosine = child_cosine or {}
        reflected_children = set(reflected_children or [])

        related_relevance = (
            parent_file_relevance(snap, file_weight)
            if file_weight and snap.related else {})
        masses = self.ppr(seed_ids, child_cosine, hierarchy_neutral_weight,
                          direction=direction,
                          related_relevance=related_relevance)

        # analytic reflection boost on chosen children (no second walk:
        # children are pure sinks — B.5 verified)
        boosted: list[str] = []
        for cid in reflected_children:
            if cid in masses:
                masses[cid] = masses[cid] * (1.0 + reflection_boost)
                boosted.append(cid)

        file_scores = self.files_from_masses(snap, masses, beta, child_bonus,
                                             file_weight=file_weight)

        trajectory = self._trajectory(snap, seed_ids, masses, direction)
        return WalkResult(
            node_mass=masses,
            seed_ids=seed_ids,
            boosted_children=boosted,
            file_scores=file_scores,
            method="local_ppr",
            elapsed_ms=round((time.perf_counter() - t0) * 1000, 1),
            trajectory=trajectory,
        )

    # ------------------------------------------------------------------ #
    # file inheritance — score(f) = max(child mass, parent mass) [+ β·parent]
    # (pure local computation; reusable after the analytic reflection boost)
    #
    # 2026-10-09 (v3.3, FILE_WEIGHT_MODE=query, default): each member
    # file's contribution is scaled by cos(query, file Description)
    # (``file_weight``). The weight is the same for every node holding the
    # file, so score(f) = max(child mass, parent mass) × cos(q, f). Without
    # a query weight map (or under concept_align) the member alignment
    # below applies.
    #
    # 2026-09-11 (member-alignment weighting): each member file's
    # contribution is scaled by its semantic alignment with the
    # contributing concept — cos(concept def, file description) from the
    # stored jina-v3 vectors (member_alignment() cache; weight 1.0 when
    # the pair has no cached cosine — recall-safe). This breaks the
    # equal-mass tie inside a concept's member set so the graph lane
    # prefers each concept's most-representative members, mirroring how
    # gold files are defined in the eval dataset (jina-v3 best-fit).
    # ------------------------------------------------------------------ #
    @staticmethod
    def files_from_masses(
        snap: "GraphSnapshot",
        masses: dict[str, float],
        beta: float = 0.05,
        child_bonus: bool = True,
        align: dict[tuple[str, str], float] | None = None,
        file_weight: dict[str, float] | None = None,
    ) -> dict[str, float]:
        use_query = bool(file_weight) and FILE_WEIGHT_MODE == "query"
        if use_query:
            align = {}
        elif align is None:
            try:
                align = member_alignment()
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "member alignment unavailable (equal masses kept): %s",
                    exc,
                )
                align = {}
        file_scores: dict[str, float] = {}
        # two passes so parent β-bonuses see child contributions first
        for cid, m in sorted(
            masses.items(),
            key=lambda kv: (
                0 if snap.nodes.get(kv[0], {}).get("granularity") == "child"
                else 1
            ),
        ):
            if m <= 0:
                continue
            node = snap.nodes.get(cid)
            if not node:
                continue
            is_child = node.get("granularity") == "child"
            # discount evidence quality: kept_flagged rank below verified
            rate = node.get("nli_entailment_rate")
            if node.get("status") == "kept_flagged" and rate is not None:
                m_eff = m * (0.5 + 0.5 * float(rate))
            else:
                m_eff = m
            for fp in node.get("member_filepaths") or []:
                w = (file_weight.get(fp, QUERY_COS_FLOOR) if use_query
                     else align.get((cid, fp), 1.0))
                cur = file_scores.get(fp)
                if is_child:
                    # tightest granular theme dominates; never double count
                    if cur is None or m_eff * w > cur:
                        file_scores[fp] = m_eff * w
                else:
                    if cur is None:
                        file_scores[fp] = m_eff * w
                    elif child_bonus and m_eff * w * beta > cur:
                        # a strong parent hit still lifts files only carried
                        # by weak child themes (max semantics with β bonus)
                        file_scores[fp] = max(cur, m_eff * w * beta)
                    elif m_eff * w > cur:
                        file_scores[fp] = m_eff * w
        return file_scores

    # ------------------------------------------------------------------ #
    # weighted Personalized PageRank (local, exact)
    # ------------------------------------------------------------------ #
    @staticmethod
    def _out_edges(
        snap: "GraphSnapshot",
        child_cosine: dict[str, float],
        hierarchy_neutral_weight: float,
        mode: str | None = None,
        direction: str | None = None,
        causal_mode: str | None = None,
        related_relevance: dict[str, float] | None = None,
        related_mode: str | None = None,
    ) -> dict[str, list[tuple[str, float, float]]]:
        """Query-scoped out-edges as (target, normalization weight,
        transmission factor). Causal links are crossed in the way the causal
        intent asks (``causal_walk_spec``): under CAUSAL_WEIGHT_MODE=damping
        they weigh CAUSAL_EDGE_UNIT and transmit agreement_score; under
        share they weigh agreement_score and transmit fully. HAS_SUBTHEME
        weights are max(child relevance, 0.01) per HIERARCHY_WEIGHT_MODE, or
        the neutral weight for a child without one; they transmit fully.
        RELATES_TO links (v4) are added along ``snap.related`` (their
        direction; both ways for a symmetric v4.0 link) under the intents in
        RELATED_WALK_DIRECTIONS, transmitting agreement_score; their weight
        is the target parent's query relevance under RELATED_WEIGHT_MODE=
        query (CAUSAL_EDGE_UNIT when no relevance is known) or the unit."""
        mode = (mode or HIERARCHY_WEIGHT_MODE).lower()
        damping = (causal_mode or CAUSAL_WEIGHT_MODE).lower() == "damping"
        way, types = causal_walk_spec(direction)
        out: dict[str, list[tuple[str, float, float]]] = {}
        for src, edges in snap.causal_out.items():
            for tgt, rel, w, _e in edges:
                if types is not None and rel not in types:
                    continue
                a, b = (src, tgt) if way == "forward" else (tgt, src)
                out.setdefault(a, []).append(
                    (b, CAUSAL_EDGE_UNIT, w) if damping else (b, w, 1.0)
                )
        rel_mode = (related_mode or RELATED_WEIGHT_MODE).lower()
        if (rel_mode != "off"
                and (direction or "none").lower() in RELATED_WALK_DIRECTIONS):
            by_query = rel_mode == "query"
            relevance = related_relevance or {}
            for src, links in snap.related.items():
                for tgt, w, _e in links:
                    weight = (relevance.get(tgt, CAUSAL_EDGE_UNIT)
                              if by_query and relevance else CAUSAL_EDGE_UNIT)
                    out.setdefault(src, []).append((tgt, weight, w))
        for parent, kids in snap.children_of.items():
            cos = {
                ch: max(float(child_cosine[ch]), 0.01)
                for ch in kids if ch in child_cosine
            }
            if mode == "sibling_relative" and cos:
                # siblings with a cosine share their neutral total in
                # proportion to their cosines (ratios between siblings
                # are exactly the cosine ratios)
                scale = hierarchy_neutral_weight * len(cos) / sum(cos.values())
                cos = {ch: c * scale for ch, c in cos.items()}
            for ch in kids:
                out.setdefault(parent, []).append(
                    (ch, cos.get(ch, hierarchy_neutral_weight), 1.0)
                )
        return out

    def ppr(
        self,
        seed_ids: list[str],
        child_cosine: dict[str, float] | None = None,
        hierarchy_neutral_weight: float = 1.0,
        direction: str | None = None,
        causal_mode: str | None = None,
        hierarchy_mode: str | None = None,
        related_relevance: dict[str, float] | None = None,
        related_mode: str | None = None,
        link_loss: str | None = None,
    ) -> dict[str, float]:
        """Weighted Personalized PageRank from the seeds -> {concept_id: mass}.

        ``causal_mode`` / ``hierarchy_mode`` override CAUSAL_WEIGHT_MODE /
        HIERARCHY_WEIGHT_MODE for one walk (A/B; ``share`` +
        ``sibling_relative`` is the pre-v3.3 GDS-equivalent walk).

        ``direction`` is the TODO's causal intent (``CAUSAL_DIRECTIONS``):
        it decides which way the causal links are crossed (None = forward).

        Delta propagation as in ``gds.pageRank`` with ``sourceNodes``:
        every seed starts with 1 − d; a node passes d × t × its newly
        received mass along each out-edge in proportion weight / total
        out-weight, where t is the edge's transmission factor (a causal
        link's agreement_score under CAUSAL_WEIGHT_MODE=damping, else 1);
        mass reaching a node without out-edges stays there. The
        untransmitted (1 − t) part of a link's share leaves the walk, or
        under ``link_loss`` / LINK_LOSS_MODE=redistribute goes to the
        sending parent's own children in proportion to their weights.
        Deltas ≤
        PPR_TOLERANCE stop propagating, at most PPR_MAX_ITERATIONS rounds,
        masses ≤ PPR_MIN_SCORE are dropped. With timeline-directed links
        (v4.1) the union graph is acyclic, so propagation ends after its
        longest path; symmetric v4.0 RELATES_TO links add 2-cycles, along
        which deltas shrink by ≤ d · t per hop until the tolerance or the
        round limit stops them.
        """
        snap = self.store.snapshot()
        out = self._out_edges(
            snap, child_cosine or {}, hierarchy_neutral_weight,
            mode=hierarchy_mode, direction=direction, causal_mode=causal_mode,
            related_relevance=related_relevance, related_mode=related_mode,
        )
        redistribute = (link_loss or LINK_LOSS_MODE).lower() == "redistribute"
        rank = {
            s: 1.0 - DAMPING for s in dict.fromkeys(seed_ids or [])
            if s in snap.nodes
        }
        delta = dict(rank)
        for step in range(PPR_MAX_ITERATIONS):
            received: dict[str, float] = {}
            for u, du in delta.items():
                if step > 0 and du <= PPR_TOLERANCE:
                    continue
                edges = out.get(u)
                if not edges:
                    continue
                total = sum(w for _, w, _t in edges)
                unused = 0.0
                for v, w, t in edges:
                    received[v] = received.get(v, 0.0) + du * t * w / total
                    unused += du * (1.0 - t) * w / total
                if redistribute and unused > 0:
                    kids = set(snap.children_of.get(u, ()))
                    kid_edges = [(v, w) for v, w, _t in edges if v in kids]
                    k_total = sum(w for _, w in kid_edges)
                    for v, w in kid_edges:
                        received[v] = received.get(v, 0.0) + unused * w / k_total
            if not received:
                break
            delta = {v: DAMPING * m for v, m in received.items()}
            for v, dv in delta.items():
                rank[v] = rank.get(v, 0.0) + dv
        return {cid: m for cid, m in rank.items() if m > PPR_MIN_SCORE}

    # ------------------------------------------------------------------ #
    def _trajectory(
        self, snap: GraphSnapshot, seed_ids: list[str],
        masses: dict[str, float], direction: str | None = None,
    ) -> list[dict]:
        """Edge-level trajectory records (UI ontology-path pane; the
        traversed causal links also feed the Generator's structuring hint).

        A causal link is recorded only when the walk crossed it: its type
        is walked under the TODO's causal intent, and the end the mass came
        from and the end it reached both hold mass. ``walked`` records the
        way it was crossed; source/target keep the link's own cause ->
        effect direction. A RELATES_TO link (v4) is recorded when its intent
        allows it and both ends hold mass: walked = "forward" (v4.1,
        earlier -> later parent) or "both" (a symmetric v4.0 link).
        """
        traj: list[dict] = []
        masses = masses or {}
        seed_set = set(seed_ids or [])
        way, types = causal_walk_spec(direction)
        for e in snap.edges:
            src, tgt = e["source"], e["target"]
            if e["rel"] == "HAS_SUBTHEME":
                walked = "forward"
                keep = src in seed_set or (src in masses and tgt in masses
                                           and masses.get(tgt, 0) > 0)
            elif e["rel"] == RELATED_REL:
                # v4: an association, walked under the intents that walk it
                # (forward along the timeline in v4.1, both ways when a v4.0
                # link is symmetric), recorded when both ends hold mass
                walked = "both" if e.get("symmetric") else "forward"
                keep = ((direction or "none").lower() in RELATED_WALK_DIRECTIONS
                        and masses.get(src, 0) > 0 and masses.get(tgt, 0) > 0)
            else:
                walked = way
                frm, to = (src, tgt) if way == "forward" else (tgt, src)
                keep = ((types is None or e["rel"] in types)
                        and masses.get(frm, 0) > 0 and masses.get(to, 0) > 0)
            if keep:
                traj.append(
                    {
                        "source": src,
                        "source_label": snap.nodes[src].get("concept"),
                        "source_label_de": snap.nodes[src].get("concept_de"),
                        "target": tgt,
                        "target_label": snap.nodes[tgt].get("concept"),
                        "target_label_de": snap.nodes[tgt].get("concept_de"),
                        "rel": e["rel"],
                        "walked": walked,
                        "agreement_score": e.get("agreement_score"),
                        "shared_decades": e.get("shared_decades"),
                        "decade_overlap": e.get("decade_overlap"),
                        "co_peak_decades": e.get("co_peak_decades"),
                        "source_peak_decade": e.get("source_peak_decade"),
                        "target_peak_decade": e.get("target_peak_decade"),
                        "rationale": e.get("rationale"),
                        "confirmed_by": e.get("confirmed_by"),
                        "temporal_check": e.get("temporal_check"),
                        "corroborated": e.get("corroborated"),
                        "source_color": snap.nodes[src].get("theme_color"),
                        "target_color": snap.nodes[tgt].get("theme_color"),
                    }
                )
        return traj

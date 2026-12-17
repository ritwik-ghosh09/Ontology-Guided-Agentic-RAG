"""Personalized PageRank walk over the ontology graph.

Mass starts at the seed themes and flows to their sub-themes and along the
theme links. Files are then scored from the masses of the nodes that hold them.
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

# Sub-theme edge weights: raw (default) = the child's query relevance,
# sibling_relative = a fixed total split among the siblings
HIERARCHY_WEIGHT_MODE = os.getenv("HIERARCHY_WEIGHT_MODE", "raw").lower()

# Causal edges: damping (default) = agreement_score scales the
# mass passed on, share = agreement_score is the edge weight
CAUSAL_WEIGHT_MODE = os.getenv("CAUSAL_WEIGHT_MODE", "damping").lower()
CAUSAL_EDGE_UNIT = 1.0

# File weights: query (default) = cos(query, file description),
# concept_align = cos(concept definition, file description)
FILE_WEIGHT_MODE = os.getenv("FILE_WEIGHT_MODE", "query").lower()
CHILD_RELEVANCE_TOPK = 3      # child relevance = mean of its top-3 file cosines
QUERY_COS_FLOOR = 0.01        # keeps every file / child weight positive

# The causal intent of a sub-question sets the walk direction: none
# and effects walk forward (cause -> effect), causes walks backward,
# preconditions walks backward on PRECONDITION_OF and ENABLES only
CAUSAL_DIRECTIONS = ("none", "effects", "causes", "preconditions")

# RELATES_TO links are walked only for these intents, along the link direction.
# Weight mode: query (default) = the target theme's
# relevance, unit = same as a causal link, off = not walked
RELATED_REL = "RELATES_TO"
RELATED_WALK_DIRECTIONS = frozenset({"none", "effects"})
RELATED_WEIGHT_MODE = os.getenv("RELATED_WEIGHT_MODE", "query").lower()

# What happens to the share a link does not pass on: dissipate (default)
# = it is lost, redistribute = it goes to the source theme's children
LINK_LOSS_MODE = os.getenv("LINK_LOSS_MODE", "dissipate").lower()

# Which graph to read: v4 (default, NEO4J_URI2), v3
# (NEO4J_URI) or v2 (flat graph from local files)
ONTOLOGY_GRAPH = os.getenv("ONTOLOGY_GRAPH", "v4").lower()
V2_SNAPSHOT_DIR = (Path(__file__).resolve().parent.parent
                   / "visualization/concept_pipeline/out/v2")
# Where v4 is read from: auto (default) = Neo4j, or the local export if Neo4j
# is not set or not reachable; neo4j = always Neo4j; local = always the export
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
# Member alignment cache: cos(concept definition, file description)
# from the stored vectors, used to weight the files inside a concept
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
    """Scroll a collection into {id: vector},
    using the first vector name a point has."""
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
    """Fill the (concept_id, filepath) -> cosine cache from Qdrant.

    Missing vectors are skipped, so those pairs fall back to weight 1.0.
    """
    global _MEMBER_ALIGN
    with _MEMBER_ALIGN_LOCK:
        if _MEMBER_ALIGN is not None:
            return _MEMBER_ALIGN
        import os

        # standalone callers may get here before .env is loaded
        try:
            from dotenv import load_dotenv

            load_dotenv(Path(__file__).resolve().parent.parent / ".env")
        except Exception:  # noqa: BLE001
            pass

        # concept vectors follow CONCEPT_VECTOR_MODE:
        # German dense_de, or dense for hetero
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
        # use the German dense_de vectors since
        # the descriptions are German, else dense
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
        # only score (concept, file) pairs from the member lists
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
    """Return the member alignment cache, or {} if it cannot be built."""
    try:
        return _load_member_alignment() or {}
    except Exception as exc:  # noqa: BLE001
        logger.warning("member alignment unavailable: %s", exc)
        return {}


# --------------------------------------------------------------------------- #
# Query weights: cos(query, file description). The
# description vectors are loaded once per process.
# --------------------------------------------------------------------------- #
_DESC_MATRIX: tuple[list[str], "np.ndarray"] | None = None
_DESC_LOCK = threading.Lock()


def description_matrix() -> tuple[list[str], "np.ndarray"]:
    """Return the file ids and the normalized description vectors (cached)."""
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
    """Return cos(query, description) for
    every file, or {} if vectors are missing."""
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
    """Score each child by the mean of its top-k file cosines."""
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
    """Score each linked parent by the mean of its top-k file cosines."""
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
    # RELATES_TO links per parent: parent -> [(target, agreement, edge)]
    related: dict[str, list[tuple[str, float, dict]]] = field(
        default_factory=dict)


# node and link properties read from Neo4j or the local snapshot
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
    """Loads the ontology graph once and keeps it in memory.

    Sources: Neo4j, the local v2 snapshot, or
    the v4 export when Neo4j is not reachable.
    """

    def __init__(self, driver=None, database: str | None = None):
        self._snapshot: GraphSnapshot | None = None
        self._lock = threading.Lock()
        self.driver, self.database = driver, database
        if ONTOLOGY_GRAPH == "v2":
            return              # v2 is only stored locally
        import os

        from dotenv import load_dotenv
        from neo4j import GraphDatabase

        load_dotenv()
        # hide Neo4j notifications, they only spam the log
        logging.getLogger("neo4j.notifications").setLevel(logging.ERROR)
        if ONTOLOGY_GRAPH == "v4":
            # the v4 graph has its own Neo4j instance and credentials
            uri = os.getenv("NEO4J_URI2", "")
            user, password = os.getenv("NEO4J_USER2"), os.getenv("NEO4J_PASSWORD2")
            default_db = os.getenv("NEO4J_DATABASE2") or (
                uri.split("://", 1)[-1].split(".", 1)[0] if uri else "neo4j")
        else:
            uri = os.getenv("NEO4J_URI")
            user, password = os.getenv("NEO4J_USER"), os.getenv("NEO4J_PASSWORD")
            default_db = os.getenv("NEO4J_DATABASE", "neo4j")
        self.database = database or default_db
        # without NEO4J_URI2, v4 is read from the local export
        if driver is None and not (ONTOLOGY_GRAPH == "v4" and not uri):
            driver = GraphDatabase.driver(uri, auth=(user, password))
        self.driver = driver

    def close(self) -> None:
        """Close the Neo4j driver if there is one."""
        if self.driver is not None:
            self.driver.close()

    def snapshot(self, refresh: bool = False) -> GraphSnapshot:
        with self._lock:
            if self._snapshot is None or refresh:
                self._snapshot = self._load()
            return self._snapshot

    @staticmethod
    def _rows_from_snapshot(d: Path) -> tuple[list[dict], list[dict]]:
        """Read node and link rows from a
        snapshot folder, in the Neo4j row format."""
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
        """Read node and edge rows from a GraphStore export file."""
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

        # boost the chosen children (no second walk needed)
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
    # File scores: score(f) = max(child mass, parent mass) * file weight.
    # The file weight is cos(query, file description), or
    # the member alignment when there is no query weight.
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
        # two passes so parent bonuses see the child scores first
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
                        # a strong parent can still lift files of weak children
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
        """Return the out-edges of a node as (target, weight, transmission).

        Causal links follow the causal intent, sub-theme edges use the child
        relevance, and RELATES_TO links are added for the allowed intents.
        """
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
                # siblings split their neutral total
                # in proportion to their cosines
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
        """Run the weighted Personalized PageRank from the seeds.

        Returns {concept_id: mass}. Each seed starts with 1 - d, and new mass
        is passed on along each edge, split by edge weight and scaled by d *
        t. Stops when the changes are tiny or after PPR_MAX_ITERATIONS rounds.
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
        """Build the edge records of the walk for the UI path view.

        A link is recorded only if the walk crossed it and both ends hold mass.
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
                # RELATES_TO: recorded when both ends hold mass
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

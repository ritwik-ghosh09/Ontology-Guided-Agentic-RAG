"""Stage 15: load the v2 meta-theme LPG into Neo4j AuraDB Free
(``load_neo4j.py``).

Unchanged architecture: ``.env`` config (``neo4j+s://``) via
``load_neo4j_config``, uniqueness constraint ``CREATE CONSTRAINT … IF NOT
EXISTS``, optional ``--wipe`` (``DETACH DELETE`` of ``:MetaTheme``), batched
``UNWIND … MERGE`` node upserts, **static per-type ``MERGE``** for the four
relation types (no APOC dependency), explicit transactions, final count
queries logged. **No alternative storage targets, no local graph fallback.**

v2 changes:
  * ``_SCALAR_KEYS`` / ``_LIST_KEYS`` cover all Stage 9 / Stage 11–13
    properties. Every whitelisted value is a primitive or primitive array —
    **nothing is dropped at load** (histograms are parallel ``*_counts``
    arrays, never maps).
  * The artifact-level PROV provenance block is folded into every node as
    scalar properties (PROV-style provenance on every node, §3 item 15).
  * Relationship ``SET`` carries the v2 edge property set (Stage 14):
    agreement_score, direction_stability, n_samples, confidence, rationale,
    asserted_by, confirmed_by, temporal_check, granger_p, corroborated,
    plus the Phase A (2026-08-30) additions edge_strength (tier label) and
    arbitration (dispute provenance flag on Stage 11b recoveries).

Version snapshots (2026-08-30, Enhanced-Ontology.md §13.5.6):
  * ``--from out/vN`` loads a snapshot directory instead of the live
    ``out/`` artifacts — full graph reconstruction for any versioned state
    (v2: 66 nodes / 23 edges with weights + full provenance). An edge
    property a snapshot lacks is simply absent on its relationships.
  * ``--snapshot vN`` persists the current live out/ state as
    ``out/vN/`` — load inputs + full stage lineage + a content-hashed
    ``manifest.json`` (SHA-256 per artifact, graph summary, reconstruction
    command). The snapshot IS that version's source of truth.

v4 (2026-10-18, Ontology_v4.md):
  * ``RELATES_TO`` joins the four causal types (Claude-judged, parent-only,
    stored once per unordered pair with ``symmetric: true``); the
    relationship ``SET`` is generated from ``_EDGE_KEYS`` and carries the v4
    review and HDBSCAN-evidence properties.
  * ``--target v4`` loads into the separate Aura instance "Ontology_v4"
    (``NEO4J_URI2``); ``common.load_neo4j_config`` refuses to resolve it to
    the DTA-Corpus instance. ``--replace-causal`` swaps causal and
    ``RELATES_TO`` links together.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter

from .common import load_neo4j_config, read_json

logger = logging.getLogger("load_neo4j")

# Static per-type relationship MERGE (Aura-portable; no APOC dependency).
_CAUSAL_RELS = ("CAUSES", "ENABLES", "PRECONDITION_OF", "INFLUENCES")
# v4 (2026-10-18): the parent-only association, stored once per unordered
# pair (source < target) with symmetric = true
RELATED_REL = "RELATES_TO"
_LINK_RELS = _CAUSAL_RELS + (RELATED_REL,)

# v3 hierarchy edge (2026-08-31, user decision): children are REAL nodes
# (always were) and the parent->child hierarchy is now a REAL
# :HAS_SUBTHEME relationship — traversable during retrieval, connectable
# with further relationship types, and rendered by Explore/Bloom directly
# (no virtual-edge query tricks). The property form (parent_concept /
# child_theme_ids) is kept in parallel as the lineage/audit source of truth.
_HIERARCHY_REL_CYPHER = """
    UNWIND $rows AS row
    MATCH (parent:MetaTheme {concept_id: row.source})
    MATCH (child:MetaTheme {concept_id: row.target})
    MERGE (parent)-[r:HAS_SUBTHEME]->(child)
    SET r.family = row.family,
        r.theme_color = row.theme_color,
        r.child_local_id = row.child_local_id,
        r.member_count = row.member_count,
        r.edge_strength = 'hierarchy'
"""

_NODE_CYPHER = """
    UNWIND $rows AS row
    MERGE (m:MetaTheme {concept_id: row.concept_id})
    SET m += row.props
"""

# Node property keys stored on :MetaTheme (everything except the merge key).
# All values are Aura-legal primitives or arrays of primitives — no maps.
_SCALAR_KEYS = (
    # identity / lineage
    "cluster_id", "concept", "definition", "concept_de", "parent_theme",
    "status",
    # v3 child-layer hierarchy properties (Ontology_v3.md — property-only,
    # no hierarchy edges)
    "granularity", "parent_concept", "n_child_themes", "parent_cluster_id",
    "child_local_id", "child_mesh_status",
    # v3 Stage C9 family color groups (same-parent children same color)
    "theme_color", "theme_color_group", "family_component_id",
    # cluster quality (baseline-relative space + NLI)
    "coherence", "coherence_min", "subsumption_mean", "subsumption_min",
    "nli_entailment_rate", "nli_min_prob",
    # membership
    "member_count", "cross_domain", "domain_entropy",
    # authors / series
    "distinct_authors", "n_series", "dominant_series", "dominant_series_share",
    # temporal
    "year_min", "year_max", "year_coverage",
    # PROV-style provenance (folded in from the artifact-level block)
    "corpus_hash", "embedding_variant", "embed_model", "cluster_method",
    "label_model", "nli_model", "pipeline_version", "generated_at",
    # German definitions (scripts/translate_definitions_de.py; until v4.2
    # they reached DTA-Corpus only by a live SET, never through a load)
    "definition_de", "definition_de_source",
    # v4.2 children of the formerly childless parents (complete_children)
    "split_basis", "review_rationale", "hdbscan_coassociation",
    "hdbscan_separation", "silhouette",
)
_LIST_KEYS = (
    "alternatives", "alternatives_de",
    "member_point_ids", "member_filepaths", "excluded_point_ids",
    "source_parents", "parent_counts",
    "source_categories", "category_counts",
    "top_authors", "top_author_counts",
    # v3.4 Stage C10 (filter_vocab): author-gate vocabulary
    "persons", "person_counts",
    "decades", "decade_counts",
    "top_keyphrases", "title_terms", "topics_normalized",
    "representative_titles", "representative_topics", "representative_snippets",
    "merged_cluster_ids",
    "centroid",  # only present when STORE_CENTROID is enabled upstream
    # v3 child-layer list properties
    "child_theme_ids", "merged_child_ids",
)

# Edge row keys (all primitives or primitive arrays; a null value clears
# the property, e.g. granger_p on a link without a Granger test).
_EDGE_KEYS = (
    "agreement_score", "direction_stability", "n_samples", "confidence",
    "rationale", "asserted_by", "confirmed_by", "temporal_check",
    "granger_p", "corroborated",
    # Phase A (2026-08-30): tier label + dispute provenance
    "arbitration", "edge_strength",
    # v3.1 (2026-10-04): direction support per presentation order
    "support_ab", "support_ba",
    # v3.2 (2026-10-04): two-judge consensus — per-judge score and type,
    # aligned with `judges`
    "judges", "judge_agreements", "judge_relations",
    # decade timeline of the two themes (shared decades, profile overlap,
    # peak decades and their lag)
    "shared_decades", "decade_overlap", "co_peak_decades", "source_peak_decade",
    "target_peak_decade", "peak_lag_years",
    # v4 (2026-10-18): Claude's review + HDBSCAN evidence + shared parent-
    # node properties (Ontology_v4.md §7); v3.3 score kept for audit
    "pair_id", "judged_by", "review_verdict", "basis", "symmetric",
    "hdbscan_runs", "hdbscan_co_members", "hdbscan_co_frac",
    "bridge_children", "bridge_files", "bridge_year_source",
    "bridge_year_target", "bridge_lag_years", "shared_series",
    "shared_authors", "shared_persons", "shared_topics", "shared_categories",
    "llm_agreement_score",
    # v4.1 (2026-10-18): timeline direction + strict node-property gates
    "timeline_directed", "timeline_source_year", "timeline_target_year",
    "timeline_lag_years", "category_overlap", "shared_specific_topics",
    "strict_verdict", "strict_rationale",
    # v4.3 (2026-10-18): agreement_score graded by the evidence inside the
    # tier's band (parent_links.graded_strength)
    "strength_evidence", "strength_evidence_basis", "evidence_geometry",
    "evidence_categories", "evidence_topics", "agreement_tier_top",
)

_REL_CYPHER = {
    rel: (
        "UNWIND $rows AS row "
        "MATCH (a:MetaTheme {concept_id: row.source}) "
        "MATCH (b:MetaTheme {concept_id: row.target}) "
        f"MERGE (a)-[r:{rel}]->(b) SET "
        + ", ".join(f"r.{k} = row.{k}" for k in _EDGE_KEYS)
    )
    for rel in _LINK_RELS
}


def _node_row(node: dict, provenance: dict) -> dict:
    """Split a node dict into merge key + a Neo4j-safe property map.

    Every whitelisted value is a primitive or primitive array, so nothing is
    dropped at load (histograms are stored as parallel arrays). The
    artifact-level provenance block is merged in as scalar node properties.
    """
    props: dict = {}
    for k in _SCALAR_KEYS:
        if k in node and node[k] is not None:
            props[k] = node[k]
    for k in _LIST_KEYS:
        if k in node and node[k] is not None:
            props[k] = node[k]
    for k, v in provenance.items():
        props.setdefault(k, v)
    return {"concept_id": node["concept_id"], "props": props}


def _edge_row(edge: dict) -> dict:
    row = {"source": edge["source"], "target": edge["target"]}
    for k in _EDGE_KEYS:
        row[k] = edge.get(k)
    return row


def _hierarchy_rows(nodes: list[dict]) -> list[dict]:
    """Real :HAS_SUBTHEME edge rows for the v3 hierarchy.

    Derived from the nodes payload itself (the lineage source of truth):
    every parent's ``child_theme_ids`` entry -> one row, enriched with the
    family color group and child metadata so the edges render themed in
    Explore/Bloom without any styling work.
    """
    child_by_id = {n["concept_id"]: n for n in nodes
                   if n.get("granularity") == "child"}
    rows = []
    for n in nodes:
        if n.get("granularity") == "child":
            continue
        for cid in n.get("child_theme_ids", []):
            c = child_by_id.get(cid)
            if c is None:
                raise ValueError(
                    f"parent {n['concept_id']} declares child {cid} "
                    "which does not exist in the payload")
            rows.append({
                "source": n["concept_id"],
                "target": cid,
                "family": n.get("theme_color_group", n["concept"]),
                "theme_color": n.get("theme_color", ""),
                "child_local_id": c.get("child_local_id"),
                "member_count": c.get("member_count"),
            })
    return rows


# --------------------------------------------------------------------------- #
# Version snapshots (graph reconstruction — Enhanced-Ontology.md §13.5.6)
# --------------------------------------------------------------------------- #
def snapshot_dir(version: str):
    from pathlib import Path

    from .common import OUT_DIR

    # Accept both "v2" and "out/v2" (the manifest's documented command form).
    rel = version.split("out/", 1)[-1] if version.startswith("out/") else version
    return Path(OUT_DIR) / rel


def _read_snapshot(version: str) -> tuple[dict, list[dict]]:
    """Load node/edge artifacts from ``out/<version>/`` (v2, v3, ...).

    Snapshot layout: ``meta_theme_nodes.json`` + ``causal_edges.json`` are the
    load inputs; every other file (manifest.json, lineage artifacts) is
    audit/provenance only. An edge key a snapshot lacks loads as an absent
    property.
    """
    d = snapshot_dir(version)
    if not d.is_dir():
        sys.exit(f"ERROR: snapshot directory not found: {d}")
    # v3+ snapshots carry their own nodes artifact (v3_nodes.json = parents
    # + granular children); the v2 snapshot keeps meta_theme_nodes.json. The
    # manifest names it (v4.0/v4.1 snapshots reuse v3_nodes.json, v4.2+ name
    # v4_nodes.json).
    manifest = d / "manifest.json"
    nodes_name = (json.loads(manifest.read_text(encoding="utf-8"))
                  .get("node_artifact") if manifest.exists() else None)
    if not nodes_name or not (d / nodes_name).exists():
        nodes_name = ("v3_nodes.json" if (d / "v3_nodes.json").exists()
                      else "meta_theme_nodes.json")
    nodes_artifact = json.loads((d / nodes_name).read_text(encoding="utf-8"))
    edges_payload = json.loads((d / "causal_edges.json").read_text(encoding="utf-8"))
    edges = edges_payload["edges"] if isinstance(edges_payload, dict) and "edges" in edges_payload else edges_payload
    logger.info("Loading %s snapshot: %d nodes / %d edges from %s (%s)",
                version, len(nodes_artifact["nodes"]), len(edges), d,
                nodes_name)
    return nodes_artifact, edges


def _write_snapshot(version: str, files: tuple[str, ...] = (
        "meta_theme_nodes.json", "causal_edges.json", "candidate_pairs.json",
        "arbitration_raw.json", "rearbitration.json", "temporal_veto.json",
        "granger_report.json", "concepts.json", "labeled_concepts.json",
        "merged_concepts.json", "nli_report.json",
        # Phase B (v3) lineage — present after refine_children stages
        "v3_nodes.json", "child_meshes.json", "child_themes.json",
        "child_report.json",
        # v4 (parent_links.py) evidence, review and report
        "parent_link_evidence.json", "parent_links_report.json",
        # v4.2 (complete_children.py) nodes artifact
        "v4_nodes.json"),
        nodes_name: str | None = None) -> None:
    """Persist the current live out/ state as a content-hashed snapshot.

    The snapshot convention: load inputs + full stage lineage +
    manifest.json (SHA-256 per artifact, reconstruction command, graph
    summary). The live artifacts are copied verbatim — the snapshot IS the
    reconstruction source of truth for that version.
    """
    import hashlib
    import shutil
    from datetime import datetime, timezone
    from pathlib import Path

    from .common import OUT_DIR

    d = snapshot_dir(version)
    d.mkdir(parents=True, exist_ok=True)

    # Copy artifacts FIRST (the v3 nodes artifact may just have been
    # produced by refine_children), then read the snapshot's own nodes
    # artifact for the manifest summary.
    def sha256(p: Path) -> str:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    # v3.2: each consensus judge's own Stage 11 run (out/judges/<tag>/);
    # v3.3: plus the per-slot judge choice (out/judges/selection.json)
    files = tuple(files) + tuple(
        str(p.relative_to(OUT_DIR))
        for p in sorted(Path(OUT_DIR).glob("judges/*/arbitration_raw.json"))
    ) + tuple(
        str(p.relative_to(OUT_DIR))
        for p in sorted(Path(OUT_DIR).glob("judges/selection.json"))
    ) + tuple(
        # v4: Claude's review packets, nominations and judgments; v4.2: the
        # child evidence, dossier, partitions and report
        str(p.relative_to(OUT_DIR))
        for d_ in ("v4_review", "v4_children")
        for p in sorted(Path(OUT_DIR).glob(f"{d_}/**/*")) if p.is_file())
    copied = []
    for name in files:
        src = Path(OUT_DIR) / name
        if src.exists():
            (d / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, d / name)
            copied.append(name)
        else:
            logger.warning("snapshot %s: %s missing on disk — skipped", version, name)

    # the version's node artifact: named by --nodes (v4.2+: v4_nodes.json),
    # else v3_nodes.json when present (v3 .. v4.1), else the v2 artifact
    nodes_name = nodes_name or ("v3_nodes.json"
                                if (d / "v3_nodes.json").exists()
                                else "meta_theme_nodes.json")
    nodes_artifact = json.loads((d / nodes_name).read_text(encoding="utf-8"))
    edges_payload = read_json("causal_edges.json")
    edges = edges_payload["edges"]
    touched = {e["source"] for e in edges} | {e["target"] for e in edges}

    provenance = {k: nodes_artifact.get("provenance", {}).get(k) for k in
                  ("corpus_hash", "embedding_variant", "embed_model",
                   "cluster_method", "label_model", "nli_model",
                   "pipeline_version", "generated_at")}
    manifest = {
        "graph_version": version,
        "description": (f"{version} meta-theme ontology snapshot — full "
                        "reconstruction source for Neo4j AuraDB (Stage 15 load)."),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "node_artifact": nodes_name,
        "edge_artifact": "causal_edges.json",
        "n_nodes": len(nodes_artifact["nodes"]),
        "n_edges": len(edges),
        # v3: real hierarchy edges derived from the nodes payload at load
        # (child_theme_ids -> HAS_SUBTHEME), so they are not part of
        # causal_edges.json — record the expected count for verification
        "n_hierarchy_edges": len(_hierarchy_rows(nodes_artifact["nodes"]))
                             if any(n.get("granularity") == "child"
                                    for n in nodes_artifact["nodes"]) else 0,
        "relation_histogram": dict(Counter(e["relation"] for e in edges)),
        "edge_strength_histogram": dict(Counter(e.get("edge_strength", "") for e in edges)),
        "edge_properties": sorted(edges[0].keys()) if edges else [],
        "n_edge_touched_nodes": len(touched),
        "provenance": provenance,
        "artifacts": {},
        "reconstruction": {
            "command": (f".venv/bin/python -m visualization.concept_pipeline"
                        f".load_neo4j --wipe --from out/{version}"
                        + (f" --nodes {nodes_name}"
                           if nodes_name != "meta_theme_nodes.json" else "")
                        + (" --target v4" if version.split("/")[-1]
                           .startswith("v4") else "")),
            "note": ("Loads the snapshot's nodes artifact (v3+: v3_nodes.json, "
                     "v4.2+: v4_nodes.json "
                     "= parents + granular children; v2: "
                     "meta_theme_nodes.json) + causal_edges.json; all other "
                     "files are audit/provenance only."),
        },
    }
    for name in sorted(str(p.relative_to(d)) for p in d.rglob("*")
                       if p.is_file() and p.name != "manifest.json"):
        manifest["artifacts"][name] = {"sha256": sha256(d / name),
                                       "bytes": (d / name).stat().st_size}
    (d / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest["artifacts"]["manifest.json"] = {
        "sha256": sha256(d / "manifest.json"),
        "bytes": (d / "manifest.json").stat().st_size}
    (d / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    logger.info("Wrote %s snapshot: %d nodes / %d edges, %d artifacts + manifest",
                d, len(nodes_artifact["nodes"]), len(edges),
                len(manifest["artifacts"]))


def run(wipe: bool = False, version: str | None = None,
        nodes_artifact: str = "meta_theme_nodes.json",
        target: str = "v3") -> None:
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    from neo4j import GraphDatabase

    cfg = load_neo4j_config(target)
    logger.info("Target %s: %s (database %s)", target, cfg.uri, cfg.database)
    if version:
        nodes_artifact, edges = _read_snapshot(version)
    else:
        nodes_artifact = read_json(nodes_artifact)
        edges = read_json("causal_edges.json")["edges"]
    nodes = nodes_artifact["nodes"]
    provenance = nodes_artifact.get("provenance", {})

    node_rows = [_node_row(n, provenance) for n in nodes]
    edges_by_rel: dict[str, list[dict]] = {rel: [] for rel in _REL_CYPHER}
    for e in edges:
        edges_by_rel.setdefault(e["relation"], []).append(_edge_row(e))
    # v3 real hierarchy edges (HAS_SUBTHEME) — derived from the nodes
    # payload; only children exist in it (the v2 payload -> 0 rows, skipped)
    hier_rows = ([_hierarchy_rows(nodes)]
                 if any(n.get("granularity") == "child" for n in nodes)
                 else [])
    if hier_rows:
        logger.info("Derived %d HAS_SUBTHEME hierarchy edges",
                    len(hier_rows[0]))

    driver = GraphDatabase.driver(cfg.uri, auth=(cfg.user, cfg.password))
    try:
        driver.verify_connectivity()
        with driver.session(database=cfg.database) as s:
            s.run(
                "CREATE CONSTRAINT meta_theme_id IF NOT EXISTS "
                "FOR (m:MetaTheme) REQUIRE m.concept_id IS UNIQUE"
            )
            if wipe:
                s.run("MATCH (m:MetaTheme) DETACH DELETE m")
                logger.info("Wiped existing :MetaTheme nodes")
            s.run(_NODE_CYPHER, rows=node_rows)
            logger.info("Upserted %d :MetaTheme nodes", len(node_rows))
            for rel, rows in edges_by_rel.items():
                if rows:
                    s.run(_REL_CYPHER[rel], rows=rows)
                    logger.info("Upserted %d :%s edges", len(rows), rel)
            if hier_rows:
                s.run(_HIERARCHY_REL_CYPHER, rows=hier_rows[0])
                logger.info("Upserted %d :HAS_SUBTHEME hierarchy edges",
                            len(hier_rows[0]))
            n = s.run("MATCH (m:MetaTheme) RETURN count(m) AS c").single()["c"]
            r = s.run("MATCH (:MetaTheme)-[x]->(:MetaTheme) RETURN count(x) AS c").single()["c"]
            types = [rec["t"] for rec in
                     s.run("MATCH ()-[x]->() RETURN DISTINCT type(x) AS t")]
            logger.info("Graph now has %d nodes and %d edges (types: %s)",
                        n, r, sorted(types))
    finally:
        driver.close()


def replace_causal(version: str | None = None, target: str = "v3") -> None:
    """Swap ONLY the causal relationships for the current causal_edges.json.

    v3.1 (2026-10-04): the causal-edge rebuild changes no node and no
    hierarchy edge, so instead of a ``--wipe`` reload every existing causal
    relationship between :MetaTheme nodes is deleted and the new set is
    MERGEd — nodes, their properties and the :HAS_SUBTHEME edges stay
    untouched. A plain (non-wipe) load would MERGE the new edges next to the
    stale ones. v4: RELATES_TO is swapped together with the causal types.
    """
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    from neo4j import GraphDatabase

    cfg = load_neo4j_config(target)
    logger.info("Target %s: %s (database %s)", target, cfg.uri, cfg.database)
    edges = (_read_snapshot(version)[1] if version
             else read_json("causal_edges.json")["edges"])
    edges_by_rel: dict[str, list[dict]] = {rel: [] for rel in _REL_CYPHER}
    for e in edges:
        edges_by_rel[e["relation"]].append(_edge_row(e))
    driver = GraphDatabase.driver(cfg.uri, auth=(cfg.user, cfg.password))
    try:
        driver.verify_connectivity()
        with driver.session(database=cfg.database) as s:
            missing = s.run(
                "UNWIND $ids AS id OPTIONAL MATCH (m:MetaTheme {concept_id: id}) "
                "WITH id, m WHERE m IS NULL RETURN collect(id) AS ids",
                ids=sorted({e["source"] for e in edges}
                           | {e["target"] for e in edges}),
            ).single()["ids"]
            if missing:
                sys.exit(f"ERROR: edge endpoints missing in the graph: {missing}")
            gone = s.run(
                "MATCH (:MetaTheme)-[r:" + "|".join(_LINK_RELS)
                + "]->(:MetaTheme) DELETE r RETURN count(r) AS c"
            ).single()["c"]
            logger.info("Deleted %d old causal / RELATES_TO relationships", gone)
            for rel, rows in edges_by_rel.items():
                if rows:
                    s.run(_REL_CYPHER[rel], rows=rows)
                    logger.info("Upserted %d :%s edges", len(rows), rel)
            counts = {rec["t"]: rec["c"] for rec in s.run(
                "MATCH (:MetaTheme)-[x]->(:MetaTheme) "
                "RETURN type(x) AS t, count(x) AS c")}
            n = s.run("MATCH (m:MetaTheme) RETURN count(m) AS c").single()["c"]
            logger.info("Graph now has %d nodes; edges by type %s", n, counts)
    finally:
        driver.close()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wipe", action="store_true",
                   help="delete existing :MetaTheme nodes first")
    p.add_argument("--nodes", default="meta_theme_nodes.json",
                   help="nodes artifact to load (relative to out/; default "
                        "the v2 artifact; v3 uses --nodes v3_nodes.json, v4.2 "
                        "--nodes v4_nodes.json); with --snapshot it names the "
                        "snapshot's node artifact")
    p.add_argument("--from", dest="version", metavar="DIR",
                   help="load a version snapshot instead of the live out/ "
                        "artifacts (e.g. out/v2, out/v4_3 — reconstruction "
                        "per Enhanced-Ontology.md §13.5.6)")
    p.add_argument("--replace-causal", action="store_true",
                   help="replace only the causal and RELATES_TO relationships "
                        "with causal_edges.json (nodes + HAS_SUBTHEME untouched)")
    p.add_argument("--target", choices=("v3", "v4"), default="v3",
                   help="Aura instance: v3 = NEO4J_URI (DTA-Corpus, default); "
                        "v4 = NEO4J_URI2 (Ontology_v4, Ontology_v4.md §10)")
    p.add_argument("--snapshot", metavar="VERSION",
                   help="persist the current live out/ state as a version "
                        "snapshot (out/<VERSION>/ with manifest.json) without "
                        "touching Neo4j; e.g. --snapshot v2")
    args = p.parse_args()
    if args.snapshot:
        _write_snapshot(args.snapshot,
                        nodes_name=(args.nodes if args.nodes
                                    != "meta_theme_nodes.json" else None))
        return
    if args.replace_causal:
        replace_causal(version=args.version, target=args.target)
        return
    run(wipe=args.wipe, version=args.version,
        nodes_artifact=args.nodes, target=args.target)


if __name__ == "__main__":
    main()

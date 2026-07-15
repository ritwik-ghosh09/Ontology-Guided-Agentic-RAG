"""Step 6: load the meta-theme LPG into Neo4j AuraDB.

Creates a uniqueness constraint on ``:MetaTheme(concept_id)``, upserts nodes with
``UNWIND ... MERGE``, and upserts causal relationships with static per-type
``MERGE`` (one fixed branch per relation type — portable, needs only APOC Core /
no APOC at all). Connection details come from ``.env`` via ``load_neo4j_config``.

Idempotent: re-running MERGEs the same graph. Use ``--wipe`` to clear prior
``:MetaTheme`` nodes first.
"""

from __future__ import annotations

import argparse
import logging

from .common import load_neo4j_config, read_json

logger = logging.getLogger("load_neo4j")

# Static per-type relationship MERGE (Aura-portable; no APOC dependency).
_REL_CYPHER = {
    rel: f"""
        UNWIND $rows AS row
        MATCH (a:MetaTheme {{concept_id: row.source}})
        MATCH (b:MetaTheme {{concept_id: row.target}})
        MERGE (a)-[r:{rel}]->(b)
        SET r.confidence = row.confidence,
            r.rationale = row.rationale,
            r.asserted_by = row.asserted_by
    """
    for rel in ("CAUSES", "ENABLES", "PRECONDITION_OF", "INFLUENCES")
}

_NODE_CYPHER = """
    UNWIND $rows AS row
    MERGE (m:MetaTheme {concept_id: row.concept_id})
    SET m += row.props
"""

# Property keys stored on the node (everything except the merge key).
_SCALAR_KEYS = (
    "cluster_id", "concept", "definition", "coherence", "subsumption_mean",
    "subsumption_min", "member_count", "cross_domain", "year_min", "year_max",
)
_LIST_KEYS = (
    "alternatives", "member_point_ids", "member_filepaths", "source_parents",
    "source_categories", "top_keyphrases", "title_terms", "representative_titles",
    "representative_snippets", "centroid",
)


def _node_row(node: dict) -> dict:
    """Split a node dict into merge key + a Neo4j-safe property map.

    Histograms are dicts (maps) which Neo4j cannot store as properties, so they
    are dropped here (their information is preserved in the *_KEYS lists).
    """
    props: dict = {}
    for k in _SCALAR_KEYS:
        if k in node and node[k] is not None:
            props[k] = node[k]
    for k in _LIST_KEYS:
        if k in node and node[k] is not None:
            props[k] = node[k]
    return {"concept_id": node["concept_id"], "props": props}


def run(wipe: bool = False) -> None:
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    from neo4j import GraphDatabase

    cfg = load_neo4j_config()
    nodes = read_json("meta_theme_nodes.json")["nodes"]
    edges = read_json("causal_edges.json")["edges"]

    node_rows = [_node_row(n) for n in nodes]
    edges_by_rel: dict[str, list[dict]] = {rel: [] for rel in _REL_CYPHER}
    for e in edges:
        edges_by_rel.setdefault(e["relation"], []).append(e)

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
            n = s.run("MATCH (m:MetaTheme) RETURN count(m) AS c").single()["c"]
            r = s.run("MATCH (:MetaTheme)-[x]->(:MetaTheme) RETURN count(x) AS c").single()["c"]
            logger.info("Graph now has %d nodes and %d causal edges", n, r)
    finally:
        driver.close()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wipe", action="store_true", help="delete existing :MetaTheme nodes first")
    args = p.parse_args()
    run(wipe=args.wipe)


if __name__ == "__main__":
    main()

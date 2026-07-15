"""Orchestrate the full concept-ontology pipeline end to end.

Runs the six steps in order, each consuming the previous step's artifact under
``out/``:

    1-2  cluster_concepts   -> concepts.json
    3    label_concepts     -> labeled_concepts.json
    4    aggregate_metadata -> meta_theme_nodes.json
    5    causal_edges       -> causal_edges.json
    6    load_neo4j         -> Neo4j AuraDB

Use ``--skip-load`` to build all artifacts without touching Neo4j, and
``--wipe`` to clear existing :MetaTheme nodes before loading.
"""

from __future__ import annotations

import argparse
import logging

from . import (
    aggregate_metadata,
    causal_edges,
    cluster_concepts,
    label_concepts,
    load_neo4j,
)

logger = logging.getLogger("run_pipeline")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--skip-load", action="store_true", help="build artifacts only, skip Neo4j")
    p.add_argument("--wipe", action="store_true", help="wipe :MetaTheme nodes before loading")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")

    logger.info("[1-2] clustering + coherence gate")
    cluster_concepts.run()
    logger.info("[3] concept labeling + subsumption")
    label_concepts.run()
    logger.info("[4] metadata aggregation")
    aggregate_metadata.run()
    logger.info("[5] causal edge arbitration")
    causal_edges.run()
    if args.skip_load:
        logger.info("--skip-load set; artifacts written under out/. Done.")
        return
    logger.info("[6] loading into Neo4j AuraDB")
    load_neo4j.run(wipe=args.wipe)
    logger.info("Pipeline complete.")


if __name__ == "__main__":
    main()

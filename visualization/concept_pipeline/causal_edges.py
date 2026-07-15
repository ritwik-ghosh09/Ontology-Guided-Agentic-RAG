"""Step 5: arbitrate causal/influential edges between meta-themes.

Only concrete causal or influential relationships are represented (no is-a /
containment / mere-similarity edges). To bound LLM calls, candidate ordered
pairs are prefiltered to each node's top-K nearest neighbors by centroid cosine
(thematically adjacent themes are the plausible causal candidates). For each
candidate pair the LLM decides direction, relation type, and confidence.

Kept edges: relation in {CAUSES, ENABLES, PRECONDITION_OF, INFLUENCES} with
``confidence >= CONFIDENCE_MIN``. A final pass removes edges that would create a
cycle (keeps higher-confidence edges first) so the causal graph stays a DAG.

Output: ``out/causal_edges.json``.
"""

from __future__ import annotations

import argparse
import logging

import numpy as np

from .common import llm_api, read_json, structured_response_base, write_json

logger = logging.getLogger("causal_edges")

TOP_NEIGHBORS = 6
CONFIDENCE_MIN = 0.6
RELATION_TYPES = {"CAUSES", "ENABLES", "PRECONDITION_OF", "INFLUENCES"}


def _causal_edge_model():
    Base = structured_response_base()

    class CausalEdge(Base):
        source: str          # concept_id of the cause/enabler
        target: str          # concept_id of the effect
        relation: str        # CAUSES|ENABLES|PRECONDITION_OF|INFLUENCES|NONE
        confidence: float
        rationale: str

    return CausalEdge


_SYSTEM = (
    "You are a historian of ideas building a CAUSAL knowledge graph over themes "
    "from a historical German corpus. Given two themes A and B, decide whether "
    "there is a concrete causal or influential relationship between theme A and theme B, if "
    "so, determine its DIRECTION. Allowed relations: CAUSES (A brings about B), ENABLES (A "
    "makes B possible), PRECONDITION_OF (A must hold before B), INFLUENCES (A "
    "shapes B without strict causation). Use NONE for mere similarity, "
    "co-occurrence, is-a/part-of, or when no defensible causal link exists. "
    "Set 'source' to the concept_id acting as cause/influence and 'target' to the "
    "affected concept_id. Give a calibrated confidence in [0,1] and a one-sentence "
    "rationale grounded in the definitions."
)


def _candidate_pairs(nodes: list[dict]) -> list[tuple[int, int]]:
    """Top-K centroid-neighbor ordered pairs (dedup as unordered for the LLM).

    Requires centroids; loaded from labeled_concepts.json and joined by cluster_id.
    """
    labeled = {c["cluster_id"]: c for c in read_json("labeled_concepts.json")["concepts"]}
    cents = np.array([labeled[n["cluster_id"]]["centroid"] for n in nodes], dtype=np.float32)
    sims = cents @ cents.T                                  # cosine (unit vecs)
    np.fill_diagonal(sims, -1.0)
    pairs: set[tuple[int, int]] = set()
    for i in range(len(nodes)):
        for j in np.argsort(-sims[i])[:TOP_NEIGHBORS]:
            a, b = sorted((i, int(j)))
            pairs.add((a, b))
    return sorted(pairs)


def _arbitrate(node_a: dict, node_b: dict):
    CausalEdge = _causal_edge_model()
    api = llm_api()
    user = (
        f"Theme A:\n  concept_id: {node_a['concept_id']}\n  concept: {node_a['concept']}\n"
        f"  definition: {node_a['definition']}\n\n"
        f"Theme B:\n  concept_id: {node_b['concept_id']}\n  concept: {node_b['concept']}\n"
        f"  definition: {node_b['definition']}\n\n"
        "Decide the causal relation (or NONE) and its direction."
    )
    return api.chat_completions_api(
        model=api.deepseekv4,
        system_prompt=_SYSTEM,
        user_prompt=user,
        temperature=0.1,
        response_model=CausalEdge,
    )


def _acyclic(edges: list[dict]) -> list[dict]:
    """Greedily keep edges (highest confidence first) that don't form a cycle."""
    kept: list[dict] = []
    adj: dict[str, set[str]] = {}

    def reaches(src: str, dst: str) -> bool:
        stack, seen = [src], set()
        while stack:
            cur = stack.pop()
            if cur == dst:
                return True
            if cur in seen:
                continue
            seen.add(cur)
            stack.extend(adj.get(cur, ()))
        return False

    for e in sorted(edges, key=lambda x: -x["confidence"]):
        s, t = e["source"], e["target"]
        if reaches(t, s):                # adding s->t would close a cycle
            logger.info("drop cyclic edge %s -[%s]-> %s", s, e["relation"], t)
            continue
        adj.setdefault(s, set()).add(t)
        kept.append(e)
    return kept


def run() -> list[dict]:
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    nodes = read_json("meta_theme_nodes.json")["nodes"]
    valid_ids = {n["concept_id"] for n in nodes}
    pairs = _candidate_pairs(nodes)
    logger.info("Arbitrating %d candidate pairs over %d nodes", len(pairs), len(nodes))

    raw: list[dict] = []
    for a, b in pairs:
        na, nb = nodes[a], nodes[b]
        try:
            res = _arbitrate(na, nb)
        except Exception as exc:  # noqa: BLE001 — a single pair failure must not abort
            logger.warning("arbitration failed for %s / %s: %s",
                           na["concept_id"], nb["concept_id"], exc)
            continue
        rel = res.relation.strip().upper()
        if rel not in RELATION_TYPES:
            continue
        if res.source not in valid_ids or res.target not in valid_ids:
            logger.warning("skip edge with unknown ids: %s -> %s", res.source, res.target)
            continue
        if res.source == res.target:
            continue
        if res.confidence < CONFIDENCE_MIN:
            continue
        raw.append({
            "source": res.source,
            "target": res.target,
            "relation": rel,
            "confidence": round(float(res.confidence), 3),
            "rationale": res.rationale.strip(),
            "asserted_by": api_model_name(),
        })
        logger.info("edge %s -[%s %.2f]-> %s",
                    res.source, rel, res.confidence, res.target)

    edges = _acyclic(raw)
    path = write_json("causal_edges.json", {"edges": edges})
    logger.info("Wrote %s (%d edges kept of %d raw)", path, len(edges), len(raw))
    return edges


def api_model_name() -> str:
    return llm_api().deepseekv4


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()


if __name__ == "__main__":
    main()

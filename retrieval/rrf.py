"""
Reciprocal Rank Fusion (RRF) implementation.

Combines multiple ranked result lists into a single fused ranking.
RRF_score(doc) = Σ 1/(k + rank_i(doc))  where k=60 (standard constant)
"""

from dataclasses import dataclass


RRF_K = 60  # Standard constant from the RRF paper


@dataclass
class RRFResult:
    doc_id: str
    score: float
    payload: dict


def reciprocal_rank_fusion(
    ranked_lists: list[list[dict]],
    id_key: str = "document_id",
    k: int = RRF_K,
    top_n: int = 10,
) -> list[RRFResult]:
    """
    Fuse multiple ranked lists using Reciprocal Rank Fusion.

    Args:
        ranked_lists: List of ranked result lists. Each result must be a dict
                      with at least an id_key field.
        id_key: Key to use as document identifier for matching across lists.
        k: RRF constant (default: 60).
        top_n: Number of top results to return.

    Returns:
        Sorted list of RRFResult objects (highest score first).
    """
    scores: dict[str, float] = {}
    payloads: dict[str, dict] = {}

    for ranked_list in ranked_lists:
        for rank, result in enumerate(ranked_list, start=1):
            doc_id = result.get(id_key, "")
            if not doc_id:
                continue
            rrf_score = 1.0 / (k + rank)
            scores[doc_id] = scores.get(doc_id, 0.0) + rrf_score

            # Keep the payload from the first occurrence
            if doc_id not in payloads:
                payloads[doc_id] = result

    # Sort by fused score descending
    sorted_docs = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    results = []
    for doc_id, score in sorted_docs[:top_n]:
        results.append(RRFResult(
            doc_id=doc_id,
            score=score,
            payload=payloads.get(doc_id, {}),
        ))

    return results

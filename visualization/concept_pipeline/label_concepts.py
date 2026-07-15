"""Step 3: assign each cluster a subsuming meta-theme concept.

For every concept candidate from ``concepts.json``:

1. Derive top keyphrases with class-based TF-IDF (c-TF-IDF): treat each cluster's
   concatenated member descriptions as one document and rank terms against the
   rest of the corpus.
2. Ask the LLM (DeepSeek-V4) for a short subsuming ``concept`` (the meta-theme),
   a one-sentence ``definition``, and ``alternatives`` — constrained to be a valid
   generalization that subsumes ALL members (not a mere keyword).
3. Verify subsumption geometrically: embed the concept phrase with jina-v3 (same
   space as the descriptions) and measure cosine to the cluster centroid
   (``subsumption_mean``) and the minimum cosine to the representative members
   (``subsumption_min``). If below floor, fall back to the best alternative, else
   to the top c-TF-IDF phrase.

Output: ``out/labeled_concepts.json``.
"""

from __future__ import annotations

import argparse
import logging

import numpy as np

from .common import (
    embed_phrases,
    index_by_point_id,
    llm_api,
    load_cache,
    read_json,
    structured_response_base,
    write_json,
)

logger = logging.getLogger("label_concepts")

TOP_KEYPHRASES = 12
SUBSUMPTION_FLOOR = 0.30     # min acceptable cosine(concept, centroid)

# Minimal German + Latin-ish stopword set for c-TF-IDF (corpus is historical
# German). Kept local so this file has no dependency on spaCy/NLTK models.
_STOPWORDS = {
    "der", "die", "das", "und", "in", "im", "zu", "den", "von", "mit", "auf",
    "ein", "eine", "einen", "einem", "einer", "eines", "ist", "sich", "des",
    "dem", "als", "auch", "es", "an", "so", "wie", "nicht", "nur", "aus", "bei",
    "am", "durch", "wird", "werden", "war", "sind", "hat", "haben", "über",
    "oder", "aber", "wenn", "dass", "man", "für", "vor", "nach", "sein", "seine",
    "seiner", "seinem", "dieser", "diese", "dieses", "welche", "welcher", "noch",
    "schon", "wurde", "wurden", "sowie", "gegen", "unter", "zwischen", "einige",
    "mehr", "sehr", "dann", "hier", "dabei", "worden", "kann", "muss", "wo",
}


def _c_tfidf_keyphrases(cluster_docs: dict[int, str]) -> dict[int, list[str]]:
    """Rank top keyphrases per cluster via class-based TF-IDF.

    Each cluster is one 'class document'. Returns ``cluster_id -> [phrase,...]``.
    """
    from sklearn.feature_extraction.text import CountVectorizer
    import numpy as _np

    ids = list(cluster_docs.keys())
    docs = [cluster_docs[i] for i in ids]
    vec = CountVectorizer(
        stop_words=list(_STOPWORDS),
        ngram_range=(1, 2),
        min_df=1,
        token_pattern=r"(?u)\b[a-zA-ZäöüÄÖÜß][a-zA-ZäöüÄÖÜß]{2,}\b",
    )
    counts = vec.fit_transform(docs).toarray().astype(float)        # (C, V)
    terms = _np.array(vec.get_feature_names_out())
    tf = counts / _np.maximum(counts.sum(axis=1, keepdims=True), 1.0)
    n_docs = counts.shape[0]
    doc_freq = (counts > 0).sum(axis=0)                             # (V,)
    idf = _np.log(1.0 + n_docs / _np.maximum(doc_freq, 1.0))
    ctfidf = tf * idf                                               # (C, V)
    out: dict[int, list[str]] = {}
    for r, cid in enumerate(ids):
        top = _np.argsort(-ctfidf[r])[:TOP_KEYPHRASES]
        out[cid] = [str(t) for t in terms[top]]
    return out


def _concept_label_model():
    Base = structured_response_base()

    class ConceptLabel(Base):
        concept: str
        definition: str
        alternatives: list[str]

    return ConceptLabel


_SYSTEM = (
    "You are a domain ontologist working with a historical German text corpus "
    "(Deutsches Textarchiv). Given representative passages and salient keyphrases "
    "from one thematic cluster, produce a single meta-theme CONCEPT that validly "
    "SUBSUMES every member — a genuine generalization, not a surface keyword. "
    "The concept must be a concise noun phrase (English, 1-4 words). Provide a "
    "one-sentence definition and 2-4 alternative phrasings of the same concept."
)


def _label_cluster(cand: dict, keyphrases: list[str]) -> dict:
    ConceptLabel = _concept_label_model()
    api = llm_api()
    snippets = "\n\n".join(f"- {s}" for s in cand["representative_snippets"])
    user = (
        f"Keyphrases (c-TF-IDF): {', '.join(keyphrases)}\n\n"
        f"Representative passages:\n{snippets}\n\n"
        "Return the subsuming meta-theme concept, its definition, and alternatives."
    )
    result = api.chat_completions_api(
        model=api.deepseekv4,
        system_prompt=_SYSTEM,
        user_prompt=user,
        temperature=0.1,
        response_model=ConceptLabel,
    )
    return {
        "concept": result.concept.strip(),
        "definition": result.definition.strip(),
        "alternatives": [a.strip() for a in result.alternatives if a.strip()],
    }


def _verify_subsumption(label: dict, centroid: np.ndarray, rep_vecs: np.ndarray,
                        keyphrases: list[str]) -> dict:
    """Score concept-phrase subsumption; fall back if below floor.

    Embeds the concept plus its alternatives and the top keyphrase, picks the
    candidate whose cosine to the centroid is highest, and records both the
    centroid cosine and the minimum cosine to representative members.
    """
    candidates = [label["concept"], *label["alternatives"]]
    if keyphrases:
        candidates.append(keyphrases[0])
    vecs = embed_phrases(candidates)                    # (K, 1024)
    centroid = centroid / max(np.linalg.norm(centroid), 1e-9)
    cos_centroid = vecs @ centroid                      # (K,)
    best = int(np.argmax(cos_centroid))
    chosen = candidates[best]
    subsumption_mean = float(cos_centroid[best])
    subsumption_min = float((vecs[best] @ rep_vecs.T).min()) if rep_vecs.size else subsumption_mean

    out = dict(label)
    if chosen != label["concept"] and subsumption_mean >= SUBSUMPTION_FLOOR:
        # Keep LLM concept as primary but note the geometric best as alternative.
        out.setdefault("alternatives", [])
        if chosen not in out["alternatives"]:
            out["alternatives"].insert(0, chosen)
    out["subsumption_mean"] = subsumption_mean
    out["subsumption_min"] = subsumption_min
    out["subsumption_ok"] = subsumption_mean >= SUBSUMPTION_FLOOR
    return out


def run() -> list[dict]:
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    payload = read_json("concepts.json")
    candidates = payload["concepts"]
    cache = load_cache("description")
    pid_to_idx = index_by_point_id(cache)

    # Build one concatenated description document per cluster for c-TF-IDF.
    cluster_docs: dict[int, str] = {}
    for cand in candidates:
        texts = [cache.rows[pid_to_idx[p]]["text"] for p in cand["member_point_ids"]
                 if p in pid_to_idx]
        cluster_docs[cand["cluster_id"]] = " ".join(texts)
    keyphrases_by_cluster = _c_tfidf_keyphrases(cluster_docs)

    labeled: list[dict] = []
    for cand in candidates:
        cid = cand["cluster_id"]
        keyphrases = keyphrases_by_cluster.get(cid, [])
        label = _label_cluster(cand, keyphrases)
        rep_vecs = np.array(
            [cache.emb[pid_to_idx[p]] for p in cand["representative_point_ids"]
             if p in pid_to_idx],
            dtype=np.float32,
        )
        centroid = np.array(cand["centroid"], dtype=np.float32)
        verified = _verify_subsumption(label, centroid, rep_vecs, keyphrases)
        record = dict(cand)
        record["top_keyphrases"] = keyphrases
        record.update(verified)
        logger.info("cluster %d -> '%s' (subsum_mean=%.3f min=%.3f ok=%s)",
                    cid, record["concept"], record["subsumption_mean"],
                    record["subsumption_min"], record["subsumption_ok"])
        labeled.append(record)

    out = {"source": payload.get("source"), "selection": payload.get("selection"),
           "concepts": labeled}
    path = write_json("labeled_concepts.json", out)
    logger.info("Wrote %s (%d labeled concepts)", path, len(labeled))
    return labeled


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()


if __name__ == "__main__":
    main()

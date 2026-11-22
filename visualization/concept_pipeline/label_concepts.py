"""Stage 6 (v2): self-consistent labeling with validation.

For every accepted cluster in ``concepts.json`` (v2):

1. c-TF-IDF keyphrases: concatenated member
   descriptions, German stoplist, uni+bigrams, top 12 — also reused as node
   keyphrases. Amended (data-driven): runs on template-stripped descriptions
   (see run()), else template openers dominate the keyphrases.
2. k=3 label samples from ``deepseekv4`` at temperature 0.5; the prompt
   (domain ontologist, genus-level concept subsuming every member) carries the
   c-TF-IDF keyphrases and the 8 representative passages. Samples run fully concurrent through the §9 LLM worker pool.
3. Validation per sample: StructuredResponse schema + English-dominance
   language check (ASCII ratio + function-word/suffix hits — catches German
   compounds such as ``Zeitungsthema``/``Zeitungsausgabe``); ≤2 retries per failed
   sample, inside the task.
4. Candidate pool: all validated sampled concepts + their alternatives +
   top-3 c-TF-IDF phrases → whitening-aware ``embed_phrases`` → select by
   cosine to the (whitened) cluster centroid. ``subsumption_mean`` /
   ``subsumption_min`` are recorded as secondary statistics in the
   baseline-relative (whitened, b₀ ≈ 0) space — never a gate here.
5. Output: ``out/labeled_concepts.json`` (v2), including all raw samples
   (auditability per §9.1).
"""

from __future__ import annotations

import argparse
import logging
import re
import time

import numpy as np

from .common import (
    LLM_WORKERS_DEFAULT,
    LlmTaskFailure,
    apply_whitening,
    configure_llm_pool,
    embed_phrases,
    index_by_point_id,
    llm_api,
    llm_pool,
    load_cache,
    read_json,
    structured_response_base,
    write_json,
)

logger = logging.getLogger("label_concepts")

TOP_KEYPHRASES = 12
K_SAMPLES = 3
LABEL_TEMPERATURE = 0.5
MAX_VALIDATION_RETRIES = 2
KEYPHRASE_CANDIDATES = 3
MAX_CONCEPT_WORDS = 8          # lenient bound for the 1-4-word instruction
TRANSPORT_ATTEMPTS = 4         # §9.1 max attempts per call (for budget guard)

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

# --------------------------------------------------------------------------- #
# English-dominance language check (Stage 6.3)
# --------------------------------------------------------------------------- #
_GERMAN_FUNCTION = {
    "der", "die", "das", "und", "von", "vom", "zur", "zum", "mit", "auf",
    "aus", "bei", "für", "ueber", "über", "ist", "sind", "war", "wird",
    "werden", "wurde", "wurden", "hat", "haben", "ein", "eine", "einen",
    "einem", "einer", "eines", "des", "dem", "den", "als", "auch", "nicht",
    "nur", "oder", "aber", "wenn", "dass", "nach", "vor", "unter", "zwischen",
    "dieser", "diese", "dieses", "welche", "welcher", "noch", "schon",
    "sowie", "gegen", "man", "sich", "seine", "seiner", "seinem", "ihre",
    "ihrer", "keine", "kein",
}
_ENGLISH_FUNCTION = {
    "the", "of", "and", "or", "in", "on", "at", "to", "for", "with", "by",
    "from", "as", "a", "an", "is", "are", "its", "their", "about", "into",
}
_GERMAN_SUFFIXES = ("heit", "keit", "schaft", "tum", "isch", "ische",
                    "ischen", "ischer", "isches", "ischem", "liche",
                    "lichem", "lichen", "licher", "liches", "lich",
                    "sch", "sche")
# English words that contain the German compound morpheme "ung" by accident.
_UNG_WHITELIST = {"young", "sung", "rung", "flung", "clung", "stung", "swung"}


def _language_check(text: str) -> tuple[bool, str]:
    """English-dominance heuristic: umlaut/ASCII ratio + function-word/suffix hits.

    German labels fail on umlauts/ß, German function words, or German
    derivational/inflectional suffixes — including the compound morpheme
    ``-ung-`` which catches pure-ASCII compounds such as ``Zeitungsthema`` /
    ``Zeitungsausgabe``.
    """
    if not text or not any(c.isalpha() for c in text):
        return False, "no letters"
    if any(c in "äöüÄÖÜß" for c in text):
        return False, "contains umlaut/ß"
    ascii_ratio = sum(1 for c in text if ord(c) < 128) / len(text)
    if ascii_ratio < 0.90:
        return False, f"ascii-ratio {ascii_ratio:.2f} < 0.90"
    tokens = re.findall(r"[a-zäöüß]+", text.lower())
    de = 0
    for t in tokens:
        if t in _GERMAN_FUNCTION or t.endswith(_GERMAN_SUFFIXES):
            de += 1
        elif "ung" in t and len(t) >= 5 and t not in _UNG_WHITELIST:
            de += 1
    en = sum(1 for t in tokens if t in _ENGLISH_FUNCTION)
    if de > en:
        return False, f"german markers {de} > english markers {en}"
    return True, "ok"


# --------------------------------------------------------------------------- #
# c-TF-IDF (input: template-stripped descriptions — see run())
# --------------------------------------------------------------------------- #
def _stripped_description(row: dict) -> str:
    """Recover Stage 1's template-stripped description from the fused v2 text.

    ``text`` is ``"<stripped description> | Themen: <topics>"`` (or, when the
    stripped description is empty, ``"Themen: <topics>"``).
    """
    t = row.get("text", "")
    if " | Themen: " in t:
        return t.split(" | Themen: ", 1)[0]
    if t.startswith("Themen: "):
        return ""
    return t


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


# --------------------------------------------------------------------------- #
# LLM labeling
# --------------------------------------------------------------------------- #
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


def _label_sample_task(pool, model: str, user_prompt: str, sample_index: int) -> dict:
    """One sample slot: LLM call + schema/language validation, ≤2 retries."""
    ConceptLabel = _concept_label_model()
    rec = {"sample_index": sample_index, "valid": False, "attempts": 0,
           "concept": None, "definition": None, "alternatives": [],
           "error": None}
    for attempt in range(1 + MAX_VALIDATION_RETRIES):
        call = pool.llm_call(
            model=model,
            system_prompt=_SYSTEM,
            user_prompt=user_prompt,
            temperature=LABEL_TEMPERATURE,
            response_model=ConceptLabel,
        )
        rec["attempts"] = attempt + 1
        if not call.ok:
            rec["error"] = call.error
            continue
        concept = call.value.concept.strip()
        definition = call.value.definition.strip()
        alternatives = [a.strip() for a in call.value.alternatives if a and a.strip()]
        ok, why = _language_check(concept)
        n_words = len(concept.split())
        if not ok:
            rec["error"] = f"concept language check: {why} ({concept!r})"
        elif not (1 <= n_words <= MAX_CONCEPT_WORDS):
            rec["error"] = f"concept word count {n_words} outside 1-{MAX_CONCEPT_WORDS}"
        else:
            ok_d, why_d = _language_check(definition)
            if not ok_d:
                rec["error"] = f"definition language check: {why_d}"
            else:
                kept = [a for a in alternatives
                        if _language_check(a)[0]
                        and 1 <= len(a.split()) <= MAX_CONCEPT_WORDS
                        and a.lower() != concept.lower()]
                rec.update(valid=True, concept=concept, definition=definition,
                           alternatives=kept, error=None)
                return rec
    return rec


# --------------------------------------------------------------------------- #
# Candidate-pool selection (Stage 6.4)
# --------------------------------------------------------------------------- #
def _select_label(cand: dict, samples: list[dict], keyphrases: list[str],
                  rep_vecs: np.ndarray) -> dict:
    """Embed the candidate pool, select by centroid cosine, bookkeep provenance.

    Amended (data-driven): the primary label is restricted to LLM-generated
    candidates (validated concepts + alternatives). Top-3 c-TF-IDF keyphrases
    are still embedded and logged (subsumption stats + auditability) and remain
    the fallback when a cluster has no valid LLM sample, but they may no longer
    win the selection: on this German corpus centroid cosine systematically
    prefers surface keyphrases, which promoted 13/70 keyphrases to concept —
    8 of them German (against the English-only label rule) and 5 bare
    proper nouns — contradicting the prompt's "genuine generalization, not a
    surface keyword" instruction. A valid English LLM generalization existed
    for every one of those clusters.
    """
    valid = [s for s in samples if s["valid"]]
    by_index = {s["sample_index"]: s for s in valid}
    llm_entries: list[tuple[str, dict]] = []
    seen: set[str] = set()

    def add(entries: list, phrase: str, origin: dict) -> None:
        key = phrase.strip().lower()
        if key and key not in seen:
            seen.add(key)
            entries.append((phrase.strip(), origin))

    for s in valid:
        add(llm_entries, s["concept"],
            {"kind": "sample_concept", "sample_index": s["sample_index"]})
    for s in valid:
        for a in s["alternatives"]:
            add(llm_entries, a,
                {"kind": "sample_alternative", "sample_index": s["sample_index"]})
    # Keyphrases: embedded for stats/audit and as zero-LLM fallback only.
    kp_entries: list[tuple[str, dict]] = []
    for kp in keyphrases[:KEYPHRASE_CANDIDATES]:
        add(kp_entries, kp, {"kind": "keyphrase"})

    centroid = np.asarray(cand["centroid"], dtype=np.float32)
    centroid = centroid / max(float(np.linalg.norm(centroid)), 1e-9)

    entries = llm_entries + kp_entries
    if not entries:
        kp = keyphrases[0] if keyphrases else f"cluster {cand['cluster_id']}"
        logger.warning("cluster %d: no label candidates at all — fallback '%s'",
                       cand["cluster_id"], kp)
        return {"concept": kp, "definition": "", "alternatives": keyphrases[1:4],
                "subsumption_mean": None, "subsumption_min": None,
                "label_source": "keyphrase_fallback", "label_candidates": []}

    vecs = embed_phrases([p for p, _ in entries])
    cos_centroid = vecs @ centroid
    if llm_entries:
        eligible = range(len(llm_entries))
    else:  # no valid LLM sample -> keyphrase fallback wins among keyphrases
        # (prefer English-passing keyphrases to keep the English-only invariant)
        logger.warning("cluster %d: no valid label sample — keyphrase fallback",
                       cand["cluster_id"])
        kp_range = list(range(len(llm_entries), len(entries)))
        kp_ok = [i for i in kp_range if _language_check(entries[i][0])[0]]
        eligible = kp_ok or kp_range
    best = max(eligible, key=lambda i: float(cos_centroid[i]))
    chosen, origin = entries[best]
    subsumption_mean = float(cos_centroid[best])
    if rep_vecs.size:
        subsumption_min = float((vecs[best] @ rep_vecs.T).min())
    else:
        subsumption_min = subsumption_mean

    definition = (by_index[origin["sample_index"]]["definition"]
                  if "sample_index" in origin else "")
    alternatives = [p for i, (p, _) in enumerate(entries)
                    if i != best and _language_check(p)[0]]
    candidates_log = [
        {"phrase": p, "origin": o["kind"],
         **({"sample_index": o["sample_index"]} if "sample_index" in o else {}),
         "cos_centroid": round(float(c), 4),
         "eligible": (i < len(llm_entries)) if llm_entries else True}
        for i, (p, o) in enumerate(entries) for c in [cos_centroid[i]]
    ]
    return {"concept": chosen, "definition": definition, "alternatives": alternatives,
            "subsumption_mean": subsumption_mean, "subsumption_min": subsumption_min,
            "label_source": origin["kind"], "label_candidates": candidates_log}


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def run(workers: int = LLM_WORKERS_DEFAULT) -> list[dict]:
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    t_start = time.time()
    configure_llm_pool(workers)
    payload = read_json("concepts.json")
    candidates = payload["concepts"]
    baseline = read_json("space_baseline.json")
    cache = load_cache("description_v2")
    pid_to_idx = index_by_point_id(cache)
    pool = llm_pool()
    model = llm_api().deepseekv4

    planned_calls = (len(candidates) * K_SAMPLES * (1 + MAX_VALIDATION_RETRIES)
                     * TRANSPORT_ATTEMPTS)
    pool.check_budget(planned_calls)
    logger.info("labeling %d clusters: k=%d samples, temp=%.1f, workers=%d, "
                "planned calls ≤ %d", len(candidates), K_SAMPLES,
                LABEL_TEMPERATURE, workers, planned_calls)

    # c-TF-IDF over concatenated member descriptions (dedup-expanded).
    # Amended (data-driven): template-stripped descriptions — with the raw
    # opener-bearing texts, 63/70 clusters carried template words ("werk",
    # "ausgabe", ...) in their top-12 keyphrases and 37/70 even in the top-3
    # that feed the candidate pool; stripping (Stage 1's fused-text head)
    # removes the template pathology from prompts and candidate pools.
    cluster_docs: dict[int, str] = {}
    for cand in candidates:
        texts = [_stripped_description(cache.rows[pid_to_idx[p]])
                 for p in cand["member_point_ids"] if p in pid_to_idx]
        cluster_docs[cand["cluster_id"]] = " ".join(t for t in texts if t)
    keyphrases_by_cluster = _c_tfidf_keyphrases(cluster_docs)

    # One task per (cluster, sample slot); order-independent collection.
    tasks, task_keys = [], []
    for cand in candidates:
        cid = cand["cluster_id"]
        kps = keyphrases_by_cluster.get(cid, [])
        snippets = "\n\n".join(f"- {s}" for s in cand["representative_snippets"])
        user = (
            f"Keyphrases (c-TF-IDF): {', '.join(kps)}\n\n"
            f"Representative passages:\n{snippets}\n\n"
            "Return the subsuming meta-theme concept, its definition, and alternatives."
        )
        for sidx in range(K_SAMPLES):
            task_keys.append((cid, sidx))
            tasks.append(lambda u=user, s=sidx: _label_sample_task(pool, model, u, s))
    results = pool.run_tasks(tasks, desc="labeling")

    samples_by_cluster: dict[int, list[dict]] = {
        cand["cluster_id"]: [None] * K_SAMPLES for cand in candidates}
    for (cid, sidx), res in zip(task_keys, results):
        if isinstance(res, LlmTaskFailure):
            res = {"sample_index": sidx, "valid": False, "attempts": 0,
                   "concept": None, "definition": None, "alternatives": [],
                   "error": res.error}
        samples_by_cluster[cid][sidx] = res

    labeled: list[dict] = []
    n_fallback = 0
    for cand in candidates:
        cid = cand["cluster_id"]
        kps = keyphrases_by_cluster.get(cid, [])
        rep_raw = np.array(
            [cache.emb[pid_to_idx[p]] for p in cand["representative_point_ids"]
             if p in pid_to_idx],
            dtype=np.float32,
        )
        rep_vecs = apply_whitening(rep_raw) if rep_raw.size else rep_raw
        selected = _select_label(cand, samples_by_cluster[cid], kps, rep_vecs)
        record = dict(cand)
        record["top_keyphrases"] = kps
        record.update(selected)
        record["label_samples"] = samples_by_cluster[cid]
        if selected["label_source"] in ("keyphrase", "keyphrase_fallback"):
            n_fallback += 1
        labeled.append(record)
        logger.info("cluster %3d -> '%s' [%s] (subsum_mean=%s min=%s, valid %d/%d)",
                    cid, record["concept"], selected["label_source"],
                    f"{selected['subsumption_mean']:.3f}"
                    if selected["subsumption_mean"] is not None else "n/a",
                    f"{selected['subsumption_min']:.3f}"
                    if selected["subsumption_min"] is not None else "n/a",
                    sum(1 for s in samples_by_cluster[cid] if s["valid"]), K_SAMPLES)

    samples_all = [s for cid in samples_by_cluster for s in samples_by_cluster[cid]]
    stats = pool.stats_snapshot()
    out = {
        "source": payload.get("source"),
        "corpus_hash": payload.get("corpus_hash"),
        "selection": payload.get("selection"),
        "gate": payload.get("gate"),
        "coverage_by_parent": payload.get("coverage_by_parent"),
        "noise_fraction": payload.get("noise_fraction"),
        "labeling": {
            "model": model,
            "temperature": LABEL_TEMPERATURE,
            "k_samples": K_SAMPLES,
            "max_validation_retries": MAX_VALIDATION_RETRIES,
            "keyphrase_candidates": KEYPHRASE_CANDIDATES,
            "language_check": "no umlaut/ß; ascii-ratio >= 0.90; german markers "
                              "(function words, derivational/inflectional "
                              "suffixes, 'ung' morpheme) <= english "
                              "function-word hits",
            "baseline_b0": baseline.get("mean"),
            "llm_workers": stats["configured_workers"],
            "planned_calls_max": planned_calls,
            "samples_valid": sum(1 for s in samples_all if s["valid"]),
            "samples_failed": sum(1 for s in samples_all if not s["valid"]),
            "clusters_with_fallback": n_fallback,
            "llm_calls": stats["calls"],
            "llm_call_failures": stats["failed_calls"],
            "transient_errors": stats["transient_errors"],
            "throttle_downs": stats["throttle_downs"],
            "recoveries": stats["recoveries"],
            "thread_local_fallback": stats["thread_local_fallback"],
            "wall_clock_s": round(time.time() - t_start, 1),
        },
        "concepts": labeled,
    }
    path = write_json("labeled_concepts.json", out)
    logger.info("Wrote %s (%d labeled concepts, %d fallbacks, %.1fs)",
                path, len(labeled), n_fallback, out["labeling"]["wall_clock_s"])
    return labeled


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--llm-workers", type=int, default=LLM_WORKERS_DEFAULT,
                    help="concurrent LLM calls (§9; default 200, cap 500)")
    args = ap.parse_args()
    run(workers=args.llm_workers)


if __name__ == "__main__":
    main()

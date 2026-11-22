"""Stage 6b (v2): German equivalents for the English meta-theme labels.

Bilingual amendment (user decision, 2026-08-27): retrieval queries are German,
so every English concept gets an idiomatic German equivalent used by the
German NLI hypothesis (Stage 7) and the ``metatheme_concepts`` retrieval
embedding (Ingestion-and-Retrieval.md §B.4). English stays the primary
ontology language; ``concept_id`` slugs remain English-based.

For every concept in ``labeled_concepts.json`` (v2):

1. One LLM call (``deepseekv4``, temp 0.2, k=1 — translation is
   near-deterministic): English concept + definition + alternatives + the
   cluster's German c-TF-IDF keyphrases + 2 representative snippets (domain
   anchors) → structured ``{concept_de, alternatives_de}``.
2. Validation per response: schema; non-empty; 1-8 words; must differ from
   the English concept (catches the dominant failure mode: echoing English).
   Umlauts allowed. A soft German-marker score is logged for audit, not gated
   (correct terms like *Turnkunst* carry no marker — hard gating would
   false-reject). ≤2 retries inside the task via the §9 pool.
3. Fallback on hard failure: ``concept_de = ""`` — downstream stages fall
   back to the English term.
4. In-place enrichment of ``out/labeled_concepts.json``: adds ``concept_de``,
   ``alternatives_de``, ``label_de_sample`` (raw audit) per concept and a
   top-level ``labeling_de`` provenance block. Enrichment, not regeneration —
   all existing fields are preserved verbatim.
"""

from __future__ import annotations

import argparse
import logging
import re
import time

from .common import (
    LLM_WORKERS_DEFAULT,
    LlmTaskFailure,
    configure_llm_pool,
    llm_api,
    llm_pool,
    read_json,
    structured_response_base,
    write_json,
)
from .label_concepts import (
    MAX_CONCEPT_WORDS,
    _ENGLISH_FUNCTION,
    _GERMAN_FUNCTION,
    _GERMAN_SUFFIXES,
    _UNG_WHITELIST,
)

logger = logging.getLogger("translate_labels")

TRANSLATE_TEMPERATURE = 0.2
MAX_VALIDATION_RETRIES = 2
MAX_ALTERNATIVES_DE = 3
N_SNIPPETS = 2
SNIPPET_CHARS = 400
TRANSPORT_ATTEMPTS = 4

_SYSTEM = (
    "You are a domain ontologist and professional translator working with a "
    "historical German text corpus (Deutsches Textarchiv). You translate the "
    "English meta-theme concept of a thematic cluster into idiomatic modern "
    "German. The German term must denote the SAME theme — a concise noun "
    "phrase (1-4 words) that a German scholar would use for this subject — "
    "not a literal word-for-word translation. Prefer established German "
    "domain terminology when the cluster's German keyphrases suggest it."
)


def _concept_label_de_model():
    Base = structured_response_base()

    class ConceptLabelDE(Base):
        concept_de: str
        alternatives_de: list[str]

    return ConceptLabelDE


def _german_marker_score(text: str) -> tuple[int, int, bool]:
    """Soft audit score: (german markers, english markers, has umlaut)."""
    tokens = re.findall(r"[a-zäöüß]+", text.lower())
    de = 0
    for t in tokens:
        if t in _GERMAN_FUNCTION or t.endswith(_GERMAN_SUFFIXES):
            de += 1
        elif "ung" in t and len(t) >= 5 and t not in _UNG_WHITELIST:
            de += 1
    en = sum(1 for t in tokens if t in _ENGLISH_FUNCTION)
    return de, en, any(c in "äöüÄÖÜß" for c in text)


def _validate_de(concept_en: str, concept_de: str) -> tuple[bool, str]:
    t = concept_de.strip()
    if not t:
        return False, "empty"
    n_words = len(t.split())
    if not (1 <= n_words <= MAX_CONCEPT_WORDS):
        return False, f"word count {n_words} outside 1-{MAX_CONCEPT_WORDS}"
    if t.lower() == concept_en.strip().lower():
        return False, "identical to the English concept"
    return True, "ok"


def _translate_task(pool, model: str, user_prompt: str, concept_en: str) -> dict:
    """One cluster: LLM translation + validation, ≤2 retries inside the task."""
    ConceptLabelDE = _concept_label_de_model()
    rec = {"valid": False, "attempts": 0, "concept_de": "",
           "alternatives_de": [], "error": None, "de_markers": 0,
           "en_markers": 0, "has_umlaut": False}
    for attempt in range(1 + MAX_VALIDATION_RETRIES):
        call = pool.llm_call(
            model=model,
            system_prompt=_SYSTEM,
            user_prompt=user_prompt,
            temperature=TRANSLATE_TEMPERATURE,
            response_model=ConceptLabelDE,
        )
        rec["attempts"] = attempt + 1
        if not call.ok:
            rec["error"] = call.error
            continue
        cde = call.value.concept_de.strip()
        alts = [a.strip() for a in call.value.alternatives_de if a and a.strip()]
        ok, why = _validate_de(concept_en, cde)
        if not ok:
            rec["error"] = f"validation: {why} ({cde!r})"
            continue
        de, en, uml = _german_marker_score(cde)
        kept = [a for a in alts
                if a.lower() != cde.lower()
                and a.lower() != concept_en.strip().lower()]
        rec.update(valid=True, concept_de=cde,
                   alternatives_de=kept[:MAX_ALTERNATIVES_DE], error=None,
                   de_markers=de, en_markers=en, has_umlaut=uml)
        return rec
    return rec


def run(workers: int = LLM_WORKERS_DEFAULT) -> dict:
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    t_start = time.time()
    configure_llm_pool(workers)
    payload = read_json("labeled_concepts.json")
    concepts = payload["concepts"]
    pool = llm_pool()
    model = llm_api().deepseekv4

    planned_calls = len(concepts) * (1 + MAX_VALIDATION_RETRIES) * TRANSPORT_ATTEMPTS
    pool.check_budget(planned_calls)
    logger.info("translating %d concepts: temp=%.1f, workers=%d, planned calls ≤ %d",
                len(concepts), TRANSLATE_TEMPERATURE, workers, planned_calls)

    tasks = []
    for cand in concepts:
        snippets = "\n\n".join(
            f"- {s[:SNIPPET_CHARS]}" for s in cand["representative_snippets"][:N_SNIPPETS])
        user = (
            f"English concept: {cand['concept']}\n"
            f"Definition: {cand['definition']}\n"
            f"English alternatives: {', '.join(cand['alternatives'][:6])}\n\n"
            f"German keyphrases of the cluster (c-TF-IDF): "
            f"{', '.join(cand['top_keyphrases'][:8])}\n\n"
            f"Representative passages (German):\n{snippets}\n\n"
            "Return the German equivalent of the concept (concept_de) and 1-3 "
            "German alternative phrasings (alternatives_de)."
        )
        tasks.append(lambda u=user, ce=cand["concept"]:
                     _translate_task(pool, model, u, ce))
    results = pool.run_tasks(tasks, desc="translate")

    n_ok = n_fail = 0
    for cand, res in zip(concepts, results):
        if isinstance(res, LlmTaskFailure):
            res = {"valid": False, "attempts": 0, "concept_de": "",
                   "alternatives_de": [], "error": res.error, "de_markers": 0,
                   "en_markers": 0, "has_umlaut": False}
        cand["concept_de"] = res["concept_de"]
        cand["alternatives_de"] = res["alternatives_de"]
        cand["label_de_sample"] = res
        if res["valid"]:
            n_ok += 1
            logger.info("cluster %3d: '%s' -> '%s' (de/en markers %d/%d%s, alts %d)",
                        cand["cluster_id"], cand["concept"], res["concept_de"],
                        res["de_markers"], res["en_markers"],
                        ", umlaut" if res["has_umlaut"] else "",
                        len(res["alternatives_de"]))
        else:
            n_fail += 1
            logger.warning("cluster %3d: '%s' -> FALLBACK (English kept): %s",
                           cand["cluster_id"], cand["concept"], res["error"])

    stats = pool.stats_snapshot()
    payload["labeling_de"] = {
        "model": model,
        "temperature": TRANSLATE_TEMPERATURE,
        "k_samples": 1,
        "max_validation_retries": MAX_VALIDATION_RETRIES,
        "validation": "schema; non-empty; 1-8 words; differs from English "
                      "concept; umlauts allowed; soft German-marker audit only",
        "purpose": "German NLI hypothesis (Stage 7) + metatheme_concepts "
                   "retrieval embedding (Ingestion-and-Retrieval.md §B.4)",
        "llm_workers": stats["configured_workers"],
        "planned_calls_max": planned_calls,
        "concepts_ok": n_ok,
        "concepts_failed": n_fail,
        "llm_calls": stats["calls"],
        "llm_call_failures": stats["failed_calls"],
        "transient_errors": stats["transient_errors"],
        "throttle_downs": stats["throttle_downs"],
        "wall_clock_s": round(time.time() - t_start, 1),
    }
    path = write_json("labeled_concepts.json", payload)
    logger.info("Wrote %s (%d translated, %d fallbacks, %.1fs)",
                path, n_ok, n_fail, payload["labeling_de"]["wall_clock_s"])
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--llm-workers", type=int, default=LLM_WORKERS_DEFAULT,
                    help="concurrent LLM calls (§9; default 200, cap 500)")
    args = ap.parse_args()
    run(workers=args.llm_workers)


if __name__ == "__main__":
    main()

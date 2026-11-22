"""Stage 7 (v2): NLI-based subsumption verification — the primary quality gate.

Zero-shot entailment with ``MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7``
(compatible with the pinned ``transformers==4.44.2``; one-time ~1.1 GB
download; CPU batch inference). The spec's originally named model
(``...-xnli-mnli-anli``) does not exist on the Hub; this is the same
mDeBERTa-v3-base multilingual NLI model trained on XNLI+MNLI+ANLI+LingNLI
(amendment recorded in Enhanced-Ontology.md). Per member: premise = member description
(German), hypothesis = ``"Dieser Text beschreibt ein Werk über <concept_de>."``
(Stage 6b German equivalent; English ``concept`` fallback when empty) → 3-way
softmax → ``p_ent``.

**Hypothesis amendment (2026-08-27):** member descriptions are all *descriptions
of works* ("Das Werk ist…/Der Bericht…"), so the is-about template
``"Dieser Text handelt von …"`` under-entails genre/document-type clusters.
``"Dieser Text beschreibt ein Werk über …"`` was A/B-tested: it lifts genre
clusters (e.g. 0.12→0.54) with **zero regressions** on 14 topical clusters
(several improve), mean rate 0.65 vs 0.51. Embedding ``alternatives_de`` in the
hypothesis did NOT help and was dropped.

Gate (spec): accept if ``nli_entailment_rate >= 0.80`` (share of members with
``p_ent > 0.5``).

- rate >= 0.80 → accept; failing minority (<=20%) excluded with provenance
  (``excluded_point_ids`` + reasons); stats recomputed.
- rate <  0.80 → **one relabel retry** (LLM, failing members shown as
  counter-examples, structured EN+DE label in one call) → re-test all members.
  Re-test >= 0.80 → ``accepted_relabel`` (a bad label was fixed, adopt it).

**Hybrid no-drop amendment (user decision, 2026-08-27):** a cluster still below
the gate after relabel (or whose relabel failed) is **kept, not dropped** —
status ``kept_flagged``. Coherence proved unable to distinguish bad clusters from
diverse-but-legitimate genre digests (several negative-``coherence_min`` clusters
pass NLI), so no coherence-based drop is applied. ``nli_entailment_rate`` is
retained as a quality property for downstream filtering/review.

Output: ``out/nli_report.json`` — the authoritative Stage 7 artifact. Join
contract for Stages 8–9: effective members = ``member_point_ids`` minus
``excluded_point_ids``; effective label = ``relabel`` block when
``status == "accepted_relabel"``; ``kept_flagged`` clusters are retained (all
members) and may be weighted/filtered by ``nli_entailment_rate`` downstream.
Cosine subsumption (Stage 6) is retained on the records as a secondary
statistic, never a gate.
"""

from __future__ import annotations

import argparse
import logging
import time
from functools import lru_cache

import numpy as np

from .common import (
    LLM_WORKERS_DEFAULT,
    LlmTaskFailure,
    configure_llm_pool,
    index_by_point_id,
    llm_api,
    llm_pool,
    load_cache,
    read_json,
    structured_response_base,
    write_json,
)
from .label_concepts import MAX_CONCEPT_WORDS, _language_check

logger = logging.getLogger("nli_verify")

NLI_MODEL = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
ENTAIL_CUTOFF = 0.5
ACCEPT_RATE = 0.80
BATCH_SIZE = 32
MAX_LEN = 512
HYPOTHESIS_TEMPLATE = "Dieser Text beschreibt ein Werk über {}."
MAX_COUNTER_EXAMPLES = 8
COUNTER_EXAMPLE_CHARS = 400
RELABEL_TEMPERATURE = 0.5
MAX_VALIDATION_RETRIES = 2
TRANSPORT_ATTEMPTS = 4


@lru_cache(maxsize=1)
def _nli_model():
    """Load tokenizer + model once, in-process (CPU, eval mode)."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    logger.info("loading NLI model %s (first run: ~1.1 GB download)", NLI_MODEL)
    tok = AutoTokenizer.from_pretrained(NLI_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL)
    model.eval()
    label2id = dict(model.config.label2id)
    logger.info("label2id: %s", label2id)
    return tok, model, label2id


def _p_entailment(premises: list[str], hypothesis: str) -> np.ndarray:
    """Batched 3-way softmax → p(entailment) per premise."""
    import torch

    tok, model, label2id = _nli_model()
    ent_idx = label2id["entailment"]
    out = np.zeros(len(premises), dtype=np.float32)
    for start in range(0, len(premises), BATCH_SIZE):
        batch = premises[start:start + BATCH_SIZE]
        enc = tok(batch, [hypothesis] * len(batch), padding=True,
                  truncation="longest_first", max_length=MAX_LEN,
                  return_tensors="pt")
        with torch.no_grad():
            logits = model(**enc).logits
        probs = torch.softmax(logits, dim=-1).numpy()
        out[start:start + len(batch)] = probs[:, ent_idx]
    return out


def _hypothesis(cand: dict) -> str:
    term = (cand.get("concept_de") or "").strip() or cand["concept"]
    return HYPOTHESIS_TEMPLATE.format(term)


# --------------------------------------------------------------------------- #
# Relabel retry (systematic failure)
# --------------------------------------------------------------------------- #
_RELABEL_SYSTEM = (
    "You are a domain ontologist working with a historical German text corpus "
    "(Deutsches Textarchiv). A thematic cluster's current concept label failed "
    "entailment verification for several members. Given the cluster's "
    "keyphrases, representative passages, and the FAILED member descriptions "
    "as counter-examples, produce a single better meta-theme CONCEPT that "
    "validly SUBSUMES every member including the counter-examples — a genuine "
    "generalization, not a surface keyword. The member descriptions each "
    "describe a work (book, periodical, report); your concept will be tested "
    "with the NLI hypothesis 'Dieser Text beschreibt ein Werk über <concept>', "
    "so choose a concept such that these descriptions genuinely entail it. The "
    "English concept must be a concise noun phrase (1-4 words); also give its "
    "idiomatic German equivalent (1-4 words) for downstream German-language "
    "verification."
)


def _relabel_model():
    Base = structured_response_base()

    class Relabel(Base):
        concept: str
        definition: str
        alternatives: list[str]
        concept_de: str
        alternatives_de: list[str]

    return Relabel


def _relabel_task(pool, model: str, cand: dict, counter_examples: list[str]) -> dict:
    """One relabel attempt: structured EN+DE label, Stage 6-style validation."""
    Relabel = _relabel_model()
    kps = ", ".join(cand["top_keyphrases"][:8])
    reps = "\n\n".join(f"- {s[:COUNTER_EXAMPLE_CHARS]}"
                       for s in cand["representative_snippets"][:4])
    cx = "\n\n".join(f"- {s[:COUNTER_EXAMPLE_CHARS]}" for s in counter_examples)
    user = (
        f"Current concept (failed verification): {cand['concept']} "
        f"(German: {cand.get('concept_de') or 'n/a'})\n\n"
        f"German keyphrases (c-TF-IDF): {kps}\n\n"
        f"Representative passages:\n{reps}\n\n"
        f"Counter-examples (members NOT subsumed by the current concept):\n{cx}\n\n"
        "Return the better subsuming concept (English + German equivalent), "
        "its definition, and alternatives."
    )
    rec = {"valid": False, "attempts": 0, "concept": None, "definition": None,
           "alternatives": [], "concept_de": None, "alternatives_de": [],
           "error": None}
    for attempt in range(1 + MAX_VALIDATION_RETRIES):
        call = pool.llm_call(model=model, system_prompt=_RELABEL_SYSTEM,
                             user_prompt=user, temperature=RELABEL_TEMPERATURE,
                             response_model=Relabel)
        rec["attempts"] = attempt + 1
        if not call.ok:
            rec["error"] = call.error
            continue
        v = call.value
        concept = v.concept.strip()
        concept_de = v.concept_de.strip()
        ok_en, why_en = _language_check(concept)
        n_words = len(concept.split())
        if not ok_en:
            rec["error"] = f"concept language check: {why_en} ({concept!r})"
        elif not (1 <= n_words <= MAX_CONCEPT_WORDS):
            rec["error"] = f"concept word count {n_words}"
        elif not concept_de or concept_de.lower() == concept.lower():
            rec["error"] = f"concept_de missing or identical to English ({concept_de!r})"
        else:
            rec.update(
                valid=True, concept=concept, definition=v.definition.strip(),
                alternatives=[a.strip() for a in v.alternatives
                              if a and a.strip() and _language_check(a.strip())[0]],
                concept_de=concept_de,
                alternatives_de=[a.strip() for a in v.alternatives_de
                                 if a and a.strip()][:3],
                error=None,
            )
            return rec
    return rec


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def run(workers: int = LLM_WORKERS_DEFAULT) -> dict:
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    t_start = time.time()
    configure_llm_pool(workers)
    payload = read_json("labeled_concepts.json")
    concepts = payload["concepts"]
    cache = load_cache("description_v2")
    pid_to_idx = index_by_point_id(cache)
    pool = llm_pool()
    model = llm_api().deepseekv4

    n_relabel_clusters = sum(1 for c in concepts)  # upper bound for budget
    planned_calls = (n_relabel_clusters * (1 + MAX_VALIDATION_RETRIES)
                     * TRANSPORT_ATTEMPTS)
    pool.check_budget(planned_calls)

    # ---- pass 1: batched NLI over all members of all clusters ------------- #
    t_nli = time.time()
    pids_all: list[str] = []
    for cand in concepts:
        pids_all.extend(p for p in cand["member_point_ids"] if p in pid_to_idx)
    premises = [cache.rows[pid_to_idx[p]]["description"] for p in pids_all]
    logger.info("NLI pass 1: %d member descriptions across %d clusters",
                len(premises), len(concepts))

    p_ent_by_pid: dict[str, float] = {}
    offset = 0
    for cand in concepts:
        members = [p for p in cand["member_point_ids"] if p in pid_to_idx]
        hyp = _hypothesis(cand)
        probs = _p_entailment(premises[offset:offset + len(members)], hyp)
        for p, pr in zip(members, probs):
            p_ent_by_pid[p] = float(pr)
        offset += len(members)
    nli_wall = round(time.time() - t_nli, 1)
    logger.info("NLI inference done in %.1fs (%.1f pairs/s)",
                nli_wall, len(premises) / max(nli_wall, 1e-9))

    # ---- gating ------------------------------------------------------------ #
    report_concepts = []
    n_accept = n_relabel = n_flagged = n_excluded = 0
    relabel_tasks, relabel_index = [], {}

    def _cluster_stats(members, pmap):
        ents = {p: pmap[p] for p in members}
        entailed = [p for p, v in ents.items() if v > ENTAIL_CUTOFF]
        failed = [p for p, v in ents.items() if v <= ENTAIL_CUTOFF]
        rate = len(entailed) / max(len(members), 1)
        return ents, entailed, failed, rate

    for cand in concepts:
        cid = cand["cluster_id"]
        members = [p for p in cand["member_point_ids"] if p in pid_to_idx]
        ents, entailed, failed, rate = _cluster_stats(members, p_ent_by_pid)
        rec = {
            "cluster_id": cid, "concept": cand["concept"],
            "concept_de": cand.get("concept_de", ""),
            "hypothesis": _hypothesis(cand),
            "n_members": len(members),
            "nli_entailment_rate": round(rate, 4),
            "nli_min_prob": round(min(ents.values()), 4) if ents else None,
            "coherence_min": cand.get("coherence_min"),
            "excluded_point_ids": [], "excluded_reasons": [],
            "relabel": None, "status": None,
            "member_p_ent": {p: round(v, 4) for p, v in ents.items()},
        }
        if rate >= ACCEPT_RATE:
            rec["status"] = "accepted"
            rec["excluded_point_ids"] = failed
            rec["excluded_reasons"] = [f"p_ent <= {ENTAIL_CUTOFF}"] * len(failed)
            n_accept += 1
            n_excluded += len(failed)
        else:
            relabel_index[cid] = len(relabel_tasks)
            counter = [cache.rows[pid_to_idx[p]]["description"][:COUNTER_EXAMPLE_CHARS]
                       for p in failed[:MAX_COUNTER_EXAMPLES]]
            relabel_tasks.append(lambda c=cand, cx=counter:
                                 _relabel_task(pool, model, c, cx))
            rec["status"] = "pending_relabel"
        report_concepts.append(rec)

    # ---- relabel retries (concurrent LLM) ---------------------------------- #
    if relabel_tasks:
        logger.info("%d clusters below the %.2f gate — relabel retry",
                    len(relabel_tasks), ACCEPT_RATE)
        results = pool.run_tasks(relabel_tasks, desc="relabel")
        for rec in report_concepts:
            cid = rec["cluster_id"]
            if cid not in relabel_index:
                continue
            res = results[relabel_index[cid]]
            if isinstance(res, LlmTaskFailure):
                res = {"valid": False, "error": res.error, "attempts": 0,
                       "concept": None, "definition": None, "alternatives": [],
                       "concept_de": None, "alternatives_de": []}
            cand = next(c for c in concepts if c["cluster_id"] == cid)
            members = [p for p in cand["member_point_ids"] if p in pid_to_idx]
            if not res.get("valid"):
                # relabel failed -> keep flagged (hybrid no-drop): a coherent
                # genre cluster must not be lost; NLI rate stays as quality signal
                rec["status"] = "kept_flagged"
                rec["relabel"] = {"attempted": True, "valid": False,
                                  "adopted": False, "error": res.get("error")}
                n_flagged += 1
                logger.warning("cluster %3d KEPT_FLAGGED (relabel failed): %s",
                               cid, res.get("error"))
                continue
            new_hyp = HYPOTHESIS_TEMPLATE.format(res["concept_de"])
            probs = _p_entailment(
                [cache.rows[pid_to_idx[p]]["description"] for p in members],
                new_hyp)
            pmap2 = dict(zip(members, (float(v) for v in probs)))
            ents2, entailed2, failed2, rate2 = _cluster_stats(members, pmap2)
            rate_before = rec["nli_entailment_rate"]
            rec["relabel"] = {
                "attempted": True, "valid": True,
                "original_concept": rec["concept"],
                "original_concept_de": rec["concept_de"],
                "concept": res["concept"],
                "definition": res["definition"],
                "alternatives": res["alternatives"],
                "concept_de": res["concept_de"],
                "alternatives_de": res["alternatives_de"],
                "attempts": res["attempts"],
                "nli_entailment_rate_before": rate_before,
            }
            if rate2 >= ACCEPT_RATE:
                # relabel fixed a bad label -> adopt it as the effective label
                rec["status"] = "accepted_relabel"
                rec["relabel"]["adopted"] = True
                rec["concept"] = res["concept"]
                rec["concept_de"] = res["concept_de"]
                rec["definition"] = res["definition"]
                rec["alternatives"] = res["alternatives"]
                rec["alternatives_de"] = res["alternatives_de"]
                rec["hypothesis"] = new_hyp
                rec["nli_entailment_rate"] = round(rate2, 4)
                rec["member_p_ent"] = {p: round(v, 4) for p, v in ents2.items()}
                rec["excluded_point_ids"] = failed2
                rec["excluded_reasons"] = [f"p_ent <= {ENTAIL_CUTOFF}"] * len(failed2)
                kept = [v for p, v in ents2.items() if p not in set(failed2)]
                rec["nli_min_prob"] = round(min(kept), 4) if kept else None
                n_accept += 1
                n_relabel += 1
                n_excluded += len(failed2)
                logger.info("cluster %3d ACCEPTED_RELABEL -> '%s' / '%s' (rate %.2f->%.2f)",
                            cid, res["concept"], res["concept_de"],
                            rate_before, rate2)
            else:
                # still below the gate -> keep flagged (hybrid no-drop). Adopt
                # the relabel label only if it actually raised the entailment
                # rate; otherwise keep the original (relabel often worsens
                # coherent genre clusters: 25/48 worse vs 19/48 better).
                rec["status"] = "kept_flagged"
                rec["relabel"]["nli_entailment_rate_after"] = round(rate2, 4)
                rec["relabel"]["member_p_ent_after"] = {
                    p: round(v, 4) for p, v in ents2.items()}
                if rate2 > rate_before:
                    rec["relabel"]["adopted"] = True
                    rec["concept"] = res["concept"]
                    rec["concept_de"] = res["concept_de"]
                    rec["definition"] = res["definition"]
                    rec["alternatives"] = res["alternatives"]
                    rec["alternatives_de"] = res["alternatives_de"]
                    rec["hypothesis"] = new_hyp
                    rec["nli_entailment_rate"] = round(rate2, 4)
                    rec["member_p_ent"] = {p: round(v, 4) for p, v in ents2.items()}
                    rec["nli_min_prob"] = round(min(ents2.values()), 4) if ents2 else None
                    n_flagged += 1
                    logger.info("cluster %3d KEPT_FLAGGED (adopted better relabel %.2f->%.2f): '%s' / '%s'",
                                cid, rate_before, rate2, res["concept"], res["concept_de"])
                else:
                    rec["relabel"]["adopted"] = False
                    n_flagged += 1
                    logger.info("cluster %3d KEPT_FLAGGED (kept original, relabel %.2f <= %.2f): '%s' / '%s'",
                                cid, rate2, rate_before, rec["concept"], rec["concept_de"])

    # ---- finalize accepted-cluster stats ------------------------------------ #
    for rec in report_concepts:
        if rec["status"] not in ("accepted", "accepted_relabel"):
            continue
        kept = [v for p, v in rec["member_p_ent"].items()
                if p not in set(rec["excluded_point_ids"])]
        rec["n_members_retained"] = len(kept)
        rec["nli_min_prob"] = round(min(kept), 4) if kept else rec["nli_min_prob"]

    stats = pool.stats_snapshot()
    out = {
        "nli": {
            "model": NLI_MODEL,
            "entail_cutoff": ENTAIL_CUTOFF,
            "accept_rate": ACCEPT_RATE,
            "hypothesis_template": HYPOTHESIS_TEMPLATE,
            "hypothesis_language": "de (concept_de, English fallback)",
            "batch_size": BATCH_SIZE,
            "max_length": MAX_LEN,
            "n_members_tested": len(premises),
            "nli_inference_wall_s": nli_wall,
            "clusters_accepted": n_accept,
            "clusters_accepted_relabel": n_relabel,
            "clusters_kept_flagged": n_flagged,
            "clusters_dropped": 0,
            "members_excluded": n_excluded,
            "relabel_model": model if relabel_tasks else None,
            "relabel_temperature": RELABEL_TEMPERATURE,
            "llm_calls": stats["calls"],
            "llm_call_failures": stats["failed_calls"],
            "transient_errors": stats["transient_errors"],
            "throttle_downs": stats["throttle_downs"],
            "wall_clock_s": round(time.time() - t_start, 1),
            "join_contract": "effective members = member_point_ids minus "
                             "excluded_point_ids; effective label = relabel "
                             "block when status=='accepted_relabel' (relabel "
                             "adopted); 'kept_flagged' clusters are retained "
                             "with all members and may be weighted/filtered by "
                             "nli_entailment_rate downstream; no clusters are "
                             "dropped (hybrid no-drop amendment)",
        },
        "source": payload.get("source"),
        "corpus_hash": payload.get("corpus_hash"),
        "concepts": report_concepts,
    }
    path = write_json("nli_report.json", out)
    logger.info("Wrote %s (accepted %d [relabel %d], kept_flagged %d, dropped 0, "
                "excluded %d members, %.1fs total)", path, n_accept, n_relabel,
                n_flagged, n_excluded, out["nli"]["wall_clock_s"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--llm-workers", type=int, default=LLM_WORKERS_DEFAULT,
                    help="concurrent LLM calls for relabel retries (§9)")
    args = ap.parse_args()
    run(workers=args.llm_workers)


if __name__ == "__main__":
    main()

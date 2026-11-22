"""Retrieval + answer metrics for the GraphRAG evaluation dataset (v2).

Consumed by eval/test/run_retrieval_eval.py (stage-wise S0–S6 scoring),
eval/test/run_generation_eval.py (answer/citation scoring) and
eval/test/bench_metrics.py — pure functions over ranked lists, no pipeline
imports, fully testable offline:
  hit_rate@k, recall@k, precision@k, MRR@k, nDCG@k (graded by gold-file rank
  position), ROUGE-L (answer vs gold answer + evidence), citation hit-rate.
"""

from __future__ import annotations

import math
import re
from collections import Counter


def hit_rate_at_k(ranked: list[str], gold: list[str], k: int) -> float:
    """1.0 iff any gold item appears in the top-k of the ranked list."""
    if not gold:
        return 0.0
    top = set(ranked[:k])
    return 1.0 if top & set(gold) else 0.0


def recall_at_k(ranked: list[str], gold: list[str], k: int) -> float:
    """|gold ∩ top-k| / |gold| — file-level coverage."""
    if not gold:
        return 0.0
    top = set(ranked[:k])
    return len(top & set(gold)) / len(set(gold))


def precision_at_k(ranked: list[str], gold: list[str], k: int) -> float:
    if k <= 0:
        return 0.0
    top = set(ranked[:k])
    return len(top & set(gold)) / k


def mrr_at_k(ranked: list[str], gold: list[str], k: int) -> float:
    """1/rank of the FIRST gold hit inside the top-k (0 if none)."""
    gold_set = set(gold)
    for i, item in enumerate(ranked[:k], start=1):
        if item in gold_set:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: list[str], gold: list[str], k: int) -> float:
    """nDCG with graded gains: earlier gold files (author intent) count more.

    Gain for the j-th gold file = 1/log2(j+2) (position-graded like nDCG's
    discount), ideal DCG = the same gains sorted best-first.
    """
    if not gold:
        return 0.0
    gains = {g: 1.0 / math.log2(j + 2) for j, g in enumerate(gold)}
    dcg = 0.0
    for i, item in enumerate(ranked[:k], start=1):
        if item in gains:
            dcg += gains[item] / math.log2(i + 1)
    ideal = sum(sorted(gains.values(), reverse=True)[:k]) / 1.0
    # ideal DCG: each gain placed at its own best rank
    idcg = 0.0
    for i, g in enumerate(sorted(gains.values(), reverse=True)[:k], start=1):
        idcg += g / math.log2(i + 1)
    return dcg / idcg if idcg > 0 else 0.0


# --------------------------------------------------------------------------
# ROUGE-L (answer-level, GraphRAG-Bench's generation metric)
# --------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[\wäöüßÄÖÜ]+")


def _tokens(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text or "")]


def _lcs_len(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, start=1):
            cur[j] = prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1]


def rouge_l(pred: str, refs: list[str], beta: float = 1.2) -> float:
    """F-measure over LCS with the best reference (gold answer OR evidence)."""
    pred_t = _tokens(pred)
    if not pred_t:
        return 0.0
    best = 0.0
    for ref in refs:
        ref_t = _tokens(ref)
        if not ref_t:
            continue
        lcs = _lcs_len(pred_t, ref_t)
        if lcs == 0:
            continue
        p = lcs / len(pred_t)
        r = lcs / len(ref_t)
        f = ((1 + beta**2) * p * r) / (p * beta**2 + r) if (p + r) else 0.0
        best = max(best, f)
    return best


def citation_hit_rate(cited_files: list[str], gold_files: list[str]) -> float:
    """Share of citations resolving to gold files (generation groundedness)."""
    if not cited_files:
        return 0.0
    gold = set(gold_files)
    return len(set(cited_files) & gold) / len(set(cited_files))


def boolean_polarity(text: str) -> bool | None:
    """Explicit German/English yes/no polarity of a text, or None."""
    def bool_of(t: str) -> bool | None:
        de = re.search(r"\b(ja|nein)\b", t)
        en = re.search(r"\b(yes|no)\b", t)
        if de:
            return de.group(1) == "ja"
        if en:
            return en.group(1) == "yes"
        return None
    return bool_of((text or "").lower())


def boolean_accuracy(pred_answer: str, gold_answer: str) -> float:
    """Exact yes/no agreement for Boolesche-Logik samples (de + en).

    Returns 0.0 when the prediction carries no explicit polarity token —
    callers (run_eval) fall back to SEMANTIC judge classification for
    those (user directive 2026-09-12: form-free verdict scoring).
    """
    a, b = boolean_polarity(pred_answer), boolean_polarity(gold_answer)
    if a is None or b is None:
        return 0.0
    return 1.0 if a == b else 0.0


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def macro(rows: dict[str, list[float]]) -> dict[str, float]:
    return {k: mean(v) for k, v in rows.items()}


# --------------------------------------------------------------------------
# v6: abstention (Unbeantwortbar) and year citation (Zeitlicher Vergleich)
# --------------------------------------------------------------------------

_ABSTAIN_RE = re.compile(
    r"nicht beantwortbar|nicht zu beantworten|lässt sich (?:nicht|aus den \w+ nicht)"
    r"|(?:keine|nichts?) (?:angaben|informationen|belege|hinweise|erwähnung|"
    r"aussagen|nachweise)\b"
    r"|(?:wird|werden|ist|sind) (?:dort |darin |in den \w+ )?(?:nicht|nirgends) "
    r"(?:erwähnt|belegt|genannt|bezeugt|überliefert|nachweisbar)"
    r"|(?:enthalten|nennen|erwähnen|belegen|liefern) (?:die \w+ )?(?:keine|nichts)"
    r"|kein(?:e|en)? (?:solche[sn]?|derartige[sn]?) (?:schrift|werk|ereignis|"
    r"begegnung|titel)"
    r"|not answerable|no information|not mentioned",
    re.I)


def _opening(text: str, max_chars: int = 350) -> str:
    """The first two sentences (at most ``max_chars``): where an answer
    states whether it answers at all."""
    t = " ".join((text or "").replace("*", " ").split())
    parts = re.split(r"(?<=[.!?])\s+", t)
    return " ".join(parts[:2])[:max_chars]


def abstains(answer: str) -> bool:
    """Does the answer decline the question as a whole (the sources do not
    support its premise)? Deterministic German/English phrase check on the
    opening only — a long answer that compares what it can and notes a gap
    further down is not an abstention; callers may add a judge call for
    paraphrases the patterns miss."""
    return bool(_ABSTAIN_RE.search(_opening(answer)))


def years_cited(answer: str, years: list[int]) -> float | None:
    """Share of the evidence documents' years the answer names (Zeitlicher
    Vergleich: the comparison is anchored in both time points)."""
    ys = sorted({int(y) for y in years or []})
    if not ys:
        return None
    return sum(1 for y in ys if str(y) in (answer or "")) / len(ys)

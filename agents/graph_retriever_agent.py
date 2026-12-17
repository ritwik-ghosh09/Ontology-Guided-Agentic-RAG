"""
Graph_Retriever agent — Ingestion-and-Retrieval.md §B.4/B.5 + Agentic_Pipeline.md.

Flow per (sub-)query:
0. **Deterministic decade filter (B.4 step 0)** — the query's time period
   (explicit years, ranges, "1840er", named periods like *Vormärz*) is
   parsed by pure string math (``extract_decades``, no LLM) and applied to
   the ``decades`` node property BEFORE the LLM nominates parents: the
   66-parent catalog shown to the LLM and the vector-nomination candidates
   contain only period-matching parents, and after the walk every
   non-matching node's mass is zeroed — the graph traversal is gated by
   the query's time period deterministically, everything downstream
   proceeds as-is. A query without an explicit period applies no filter
   (recall-safe).
0b. **Author filter (additional Tier-1 filter, 2026-09-05)** — person
   names mentioned in the original query (extracted SOLELY by the
   Orchestrator's LLM — never a regex; deterministic fallback mode
   extracts nothing and applies no filter) gate the traversal on the
   ``top_authors`` node property, mirroring the decade filter end-to-end:
   the parent catalog and both nomination paths contain only parents
   whose ``top_authors`` mention a query name, and after the walk every
   non-matching node's mass is zeroed. A query naming no person applies
   no filter (recall-safe). Fuzzy token matching (last-name core ≥ 4
   chars) absorbs historic orthography variants and title prefixes
   ("Herrn von Hoffmannswaldau" → "Hoffmannswaldau"). Since ontology
   v3.4 (2026-10-15) a node also matches on its ``persons`` property —
   every member document's author plus the persons its documents
   mention — so a named person reaches documents about him as well as
   his own (Stage C10 filter_vocab; only widens the gate).
1. **Parent nomination** — LLM reads a compact catalog of the 66 parent
   concepts (concept/definition + German equivalents ONLY — no children, no
   histograms) and returns candidate parent concept_ids; optional parallel
   jina-v3 vector nomination against the 66 parent points of
   ``metatheme_concepts`` (user preference, default ON when the collection
   is populated).
2. The **Reflector** arbitrates the top-10 of the three nominators into < 4
   faithful parent seeds (handled by the Reflector agent module); since
   2026-10-18 (user directive) each candidate shows its concept-vector
   score and its chunk-probe hits (there is no walk mass before the walk).
3. **Child cosine precompute** — the query vector is matched against the
   child points of ``metatheme_concepts`` → cos(q, child text) per child,
   which becomes the HAS_SUBTHEME edge weight of the unified PPR walk.
4. **Single unified PPR walk** (agents.graph_walk.GraphWalker) + Reflector
   child reflection with analytic γ boost + file inheritance
   (max(child, parent)). The Reflector sees the 8 heaviest children by walk
   mass plus the 5 children the chunk probe hit most among the rest
   (2026-10-10; 5 + 3 until 2026-11-04), with their definitions and — since
   2026-10-18 (user directive) — each child's walk mass and chunk-probe
   hits, listed by concept_id, and keeps at most 9 of them.
5. **Reflector file selection (Stage 5, 2026-10-10)** — for each FINALLY
   selected (reflected) child, the member files are shortlisted (the top 5
   by walk score + the top 5 other files by chunk-probe hits), and ONE
   Reflector call sees that shortlist (title, author, year, corpus
   ``## Description``, and since 2026-10-18 each file's walk score and
   chunk-probe hits; path order) and picks at most ``FILE_SELECT_MAX`` = 6
   (2 until 2026-10-18) by relevance and facet coverage; the children's
   calls run concurrently, never one call per file. The graph lane's files
   are exactly those picks, ordered by walk score (shortlisted files that
   were not picked are dropped). Fallback per child (call failed): its 6
   shortlisted files with the highest walk score. Scope: only the finally
   ranked child nodes' files — never every initially traversed node's.

Everything degrades to deterministic fallbacks: vector nomination's top < 4
parents seed the walk when the LLM/Reflector are unavailable; child
reflection falls back to top-k children by walk mass.
"""

from __future__ import annotations

import logging
import math
import os
import re
import time
from dataclasses import dataclass, field
from typing import Optional

from pydantic import BaseModel, Field

from agents.graph_walk import (
    CAUSAL_DIRECTIONS, GraphStore, GraphWalker, WalkResult,
    child_file_relevance, parent_file_relevance, query_file_cosines,
)
from agents.llm import get_llm
from agents.reflector_agent import FILE_SELECT_MAX

logger = logging.getLogger(__name__)

MAX_SEEDS = 3          # hard "< 4" parent-seed cap (schema-enforced)
MAX_REFLECT = 10       # hard "< 10" child-reflection cap
VECTOR_NOMINATION_K = 10

# HAS_SUBTHEME weight source (v3.3, user decision 2026-10-09):
#   files (default) — the child's member files: mean of the top-3
#     cos(query, file Description) (graph_walk.child_file_relevance)
#   definition — cos(query, child concept text) from metatheme_concepts
#     (concept_scores, pre-v3.3; kept for A/B)
CHILD_WEIGHT_SOURCE = os.getenv("CHILD_WEIGHT_SOURCE", "files").lower()

# --------------------------------------------------------------------------- #
# Concept-vector space selection (2026-10-02): ``metatheme_concepts`` carries
# two named jina-v3 vectors — ``dense_de`` (homogeneous German:
# concept_de + definition_de + alternatives_de) and ``dense`` (heterogeneous
# EN+DE concept text). Queries are German, so concepts are scored against
# ``dense_de``; the heterogeneous vector wins for ONE concept only when it is
# measurably more relevant: its z-score (within its own space, over the full
# filtered candidate set) beats the DE z-score by CONCEPT_EN_MARGIN sigma.
# Raw cosines across the two spaces are NOT comparable (different text
# lengths/languages), hence the z-normalization; the final score is mapped
# back onto the DE cosine scale (mu_de + sigma_de * z) so PPR hierarchy
# weights stay positive and on the familiar cosine range.
#   CONCEPT_VECTOR_MODE = de_margin (default) | de | hetero   (A/B switch)
#   CONCEPT_EN_MARGIN   = 0.5                                 (delta, sigma)
# --------------------------------------------------------------------------- #
CONCEPT_VECTOR_MODE = os.getenv("CONCEPT_VECTOR_MODE", "de_margin").lower()
CONCEPT_EN_MARGIN = float(os.getenv("CONCEPT_EN_MARGIN", "0.5"))
_CONCEPT_SET_SIZE = {"parent": 66, "child": 177}


class ConceptScores(dict):
    """{concept_id: score} plus the per-concept ``vector_used`` audit map."""

    def __init__(self, scores=None, vector_used=None):
        super().__init__(scores or {})
        self.vector_used: dict[str, str] = dict(vector_used or {})


def _zstats(vals: list[float]) -> tuple[float, float]:
    mu = sum(vals) / len(vals)
    var = sum((v - mu) ** 2 for v in vals) / len(vals)
    return mu, (math.sqrt(var) or 1e-6)


def concept_scores(query_vec, granularity: str,
                   mode: str | None = None,
                   margin: float | None = None) -> ConceptScores:
    """Margin-gated DE/heterogeneous similarity of a query vs concept points.

    One ``query_batch_points`` round trip (``dense_de`` + ``dense``) over the
    WHOLE filtered set (66 parents / 177 children) so the z-statistics see
    every candidate. A concept absent from the ``dense_de`` results (no
    German vector) falls back to its heterogeneous score.
    """
    from qdrant_client import QdrantClient
    from qdrant_client.models import (
        FieldCondition, Filter, MatchValue, QueryRequest,
    )

    mode = (mode or CONCEPT_VECTOR_MODE).lower()
    margin = CONCEPT_EN_MARGIN if margin is None else margin
    client = QdrantClient(
        url=os.getenv("QDRANT_URL"),
        api_key=os.getenv("QDRANT_API_KEY") or None,
        timeout=60,
    )
    coll = os.getenv("QDRANT_METATHEME_COLLECTION", "metatheme_concepts")
    flt = Filter(must=[FieldCondition(
        key="granularity", match=MatchValue(value=granularity)
    )])
    limit = _CONCEPT_SET_SIZE.get(granularity, 256)
    spaces = ["dense"] if mode == "hetero" else ["dense_de", "dense"]
    try:
        responses = client.query_batch_points(
            collection_name=coll,
            requests=[
                QueryRequest(query=query_vec, using=u, filter=flt,
                             limit=limit, with_payload=["concept_id"])
                for u in spaces
            ],
        )
    except Exception as exc:  # noqa: BLE001 — dense_de not provisioned
        if mode == "hetero":
            raise
        logger.warning("dense_de query failed (%s) — heterogeneous only", exc)
        return concept_scores(query_vec, granularity, mode="hetero")

    by_space = [
        {p.payload.get("concept_id"): float(p.score) for p in r.points}
        for r in responses
    ]
    if mode == "hetero":
        het = by_space[0]
        return ConceptScores(het, {c: "dense" for c in het})
    de, het = by_space
    if not de:
        return ConceptScores(het, {c: "dense" for c in het})
    if mode == "de" or not het:
        out = ConceptScores(de, {c: "dense_de" for c in de})
        for c, v in het.items():   # concepts without a German vector
            if c not in out:
                out[c], out.vector_used[c] = v, "dense"
        return out

    mu_de, sd_de = _zstats(list(de.values()))
    mu_h, sd_h = _zstats(list(het.values()))
    out = ConceptScores()
    for cid in set(de) | set(het):
        z_h = (het[cid] - mu_h) / sd_h if cid in het else None
        if cid not in de:
            z, used = z_h, "dense"
        else:
            z_d = (de[cid] - mu_de) / sd_de
            if z_h is not None and z_h - z_d > margin:
                z, used = z_h, "dense"
            else:
                z, used = z_d, "dense_de"
        out[cid] = max(mu_de + sd_de * z, 1e-3)
        out.vector_used[cid] = used
    return out
# Reflection pool (2026-10-10): the heaviest children by walk mass plus the
# children the chunk probe hit most among the rest. 2026-11-04 (user
# directive): 8 + 5 (was 5 + 3), so the pool of up to 13 can exceed the
# child-reflection cap of 9 (reflector_agent.MAX_CHILDREN) and the cap acts
# as a filter (offline on the stored v7 runs: the same gold sub-themes in
# the pool; the walk reaches ~3 sub-themes, so a pool above 9 is rare)
CHILD_REFLECT_POOL = 8   # heaviest children by walk mass
CHUNK_PROBE_K = 20      # chunk-probe nominator: top chunks probed per TODO
CHUNK_PROBE_ENABLED = True  # module-level default (eval A/B can disable)
PROBE_CHILD_POOL = 5     # + most chunk-probe-hit children beyond those
# Stage-5 shortlist per kept child (2026-10-10): the top files by walk score
# plus the top other files by chunk-probe hits (up to 10 in all)
FILE_SCORE_SLOTS = 5
FILE_PROBE_SLOTS = 5
# Probe pins (2026-11-09, user directive): the sub-themes holding the chunk
# probe's top PROBE_PIN_TOP chunks are kept without child reflection, and
# those chunks' files are picked without Stage-5 judgment; the Reflector
# then judges only the CHILD_REFLECT_POOL heaviest sub-themes (the probe
# children leave its pool). Offline on the v7_ext session run at 3: child
# P 0.508 → 0.568, R 0.750 → 0.942, 5 of 10 missed gold files back.
# 0 = the former pool (8 heaviest + 5 probe children, all reflected).
# Default 3 since 2026-11-09 (user: defaults on for the v7_ext rounds).
PROBE_PIN_TOP = int(os.getenv("PROBE_PIN_TOP", "3"))
# Author filter (2026-11-09, user directive): only names that some node
# matches POSITIVELY (non-empty top_authors / persons) filter. A node
# without authorship metadata passes any name (recall-safe), so a name no
# node knows — a fictional character, a person the ontology never records —
# left only the author-less newspaper families in every nominator's
# catalog. 0 = every extracted name filters (the former behaviour).
# Default on since 2026-11-09.
AUTHOR_FILTER_POSITIVE = os.getenv("AUTHOR_FILTER_POSITIVE", "1").strip() \
    .lower() in ("1", "true", "on", "yes")

# ---------------------------------------------------------------------------
# Deterministic decade filter (B.4 step 0) — the query's time period gates
# the whole graph traversal BEFORE any LLM runs. Pure regex/keyword parsing,
# German + numeric; no LLM, no embedding — the filter must be reproducible.
# ---------------------------------------------------------------------------
_YEAR_RE = re.compile(r"\b(1[0-9]{3}|20[0-9]{2})\b")
_DECADE_RE = re.compile(r"\b(1[0-9]{3}|20[0-9]{2})er\b")
_GERMAN_PERIODS: dict[str, tuple[int, int]] = {
    "frühaufklärung": (1690, 1740),
    "aufklärung": (1690, 1800),
    "spätaufklärung": (1770, 1800),
    "empfindsamkeit": (1750, 1780),
    "sturm und drang": (1760, 1790),
    "weimarer klassik": (1786, 1832),
    "klassik": (1786, 1832),
    "romantik": (1795, 1848),
    "vormärz": (1815, 1848),
    "biedermeier": (1815, 1848),
    "märzrevolution": (1848, 1849),
    "revolutionsjahr": (1848, 1849),
    "revolution 1848": (1848, 1849),
    "märzrevolution 1848": (1848, 1849),
    "restauration": (1815, 1848),
    "junges deutschland": (1830, 1850),
    "vormärzperiode": (1815, 1848),
    "realismus": (1848, 1890),
    "bürgerlicher realismus": (1848, 1890),
    "naturalismus": (1880, 1900),
    "wilhelminisch": (1888, 1918),
    "wilhelminismus": (1888, 1918),
    "kaiserreich": (1871, 1918),
    "gründerzeit": (1871, 1900),
    "fin de siècle": (1890, 1910),
    "jahrhundertwende": (1890, 1910),
    "weltkrieg": (1914, 1918),
    "erster weltkrieg": (1914, 1918),
    "kriegszeit": (1914, 1918),
    "nachkriegszeit": (1918, 1930),
    "weimarer republik": (1919, 1933),
    "20er jahre": (1920, 1929),
    "20er": (1920, 1929),
}
_NUM_WORD_DECADES: dict[str, int] = {
    "zwanziger": 1920,
    "zwanzigsten": 1920,
    "neunzehner": 1900,
    "achtziger": 1880,
    "achtziger jahre": 1880,
    "siebziger": 1870,
    "sechziger": 1860,
    "fünfziger": 1850,
    "vierziger": 1840,
    "dreißiger": 1830,
    "zwanziger jahre": 1920,
}


# open ranges (2026-10-11): "bis / vor <year>" runs back to the corpus start
# (v3_nodes.json's first decade bucket is the 1520s: "bis 1900" →
# 1520..1900); "seit / ab / frühestens / nach <year>" looks only
# AFTER_YEAR_WINDOW years ahead (user: 5–8 years; 8 = the upper end, so a
# year late in a decade still reaches the next one: "seit 1850" →
# 1850..1858, "nach 1847" → 1848..1855)
CORPUS_FIRST_YEAR = 1520
AFTER_YEAR_WINDOW = 8
_CENTURY_WORDS = {
    "fünfzehnten": 15, "sechzehnten": 16, "siebzehnten": 17,
    "achtzehnten": 18, "neunzehnten": 19, "zwanzigsten": 20,
}


def _period_alt() -> str:
    return "|".join(re.escape(p) for p in
                    sorted(_GERMAN_PERIODS, key=lambda k: -len(k)))


def _endpoint(tag: str) -> str:
    """A range endpoint: a year ("1848", "dem Jahr 1848") or a named period
    ("der Romantik", "zum Ersten Weltkrieg")."""
    return (r"(?:(?:zum|zur|dem|der|den|die|das)\s+)?"
            r"(?:(?:jahre?s?\s+)?\b(?P<y" + tag + r">1[0-9]{3}|20[0-9]{2})\b"
            r"|(?:[a-zäöüß]+\s+)?(?<!\w)(?P<p" + tag + r">" + _period_alt()
            + r"))")


_RANGE_RES = [  # closed ranges, most specific first
    ("between", re.compile(r"\bzwischen\s+" + _endpoint("a") + r"\s+und\s+"
                           + _endpoint("b"))),
    ("range", re.compile(r"(?:\bvon\s+)?" + _endpoint("a")
                         + r"\s*(?:-|bis)\s*" + _endpoint("b"))),
    ("tail", re.compile(r"\b(?P<ya>1[0-9]{3})\s*[-/]\s*(?P<tail>[0-9]{2})\b")),
]
_OPEN_RES = [  # open ranges: (kind, regex)
    ("upto", re.compile(r"\b(?:bis|spätestens)\s+" + _endpoint("a"))),
    ("before", re.compile(r"\bvor\s+" + _endpoint("a"))),
    ("from", re.compile(r"\b(?:seit|ab|frühestens)\s+" + _endpoint("a"))),
    ("after", re.compile(r"\bnach\s+" + _endpoint("a"))),
]
_CENTURY_RE = re.compile(
    r"(?:\b(?P<q>anfang|beginn|mitte|ende|früh\w*|spät\w*|erst\w*\s+hälfte|"
    r"zweit\w*\s+hälfte)\s+(?:(?:des|der|dem|im)\s+)?)?"
    r"(?:\b(?P<n>1[5-9]|20)\.\s*|(?P<w>" + "|".join(_CENTURY_WORDS)
    + r")\s+)(?:jahrhunderts?|jhd?t?s?\.?)(?!\w)"
)


def _century_span(m) -> tuple[int, int]:
    n = int(m.group("n")) if m.group("n") else _CENTURY_WORDS[m.group("w")]
    c0, q = (n - 1) * 100, (m.group("q") or "")
    if q.startswith(("anfang", "beginn", "früh")):
        return c0, c0 + 32
    if q.startswith("mitte"):
        return c0 + 33, c0 + 66
    if q.startswith(("ende", "spät")):
        return c0 + 67, c0 + 99
    if "hälfte" in q:
        return (c0, c0 + 49) if q.startswith("erst") else (c0 + 50, c0 + 99)
    return c0, c0 + 99


def extract_decades(query: str) -> dict | None:
    """Deterministically parse the query's time period into decade buckets.

    Returns ``None`` when the query carries NO explicit period (→ no
    filtering — recall-safe). Otherwise ``{"decades": [...], "source":
    "...", "raw": "..."}`` — the DECADE BUCKETS the query touches. Every
    period expression in the query is read and the union is taken
    (2026-10-11; before, the first named period won and hid any years):

    - closed ranges — "1848-1850", "von 1848 bis 1850", "zwischen 1789 und
      1815", "1840-70", "1848/49"; an endpoint may be a named period
      ("von 1800 bis zum Ersten Weltkrieg": a period gives its start on
      the left, its end on the right);
    - open ranges — "bis 1900" / "spätestens" (→ CORPUS_FIRST_YEAR..1900),
      "vor 1800" (..1799); "after" phrasings look only AFTER_YEAR_WINDOW
      (8) years ahead: "seit / ab / frühestens 1850" → 1850..1858, "nach
      1850" → 1851..1858 (a period endpoint: "seit der Romantik" → the
      whole period + 8 years, "nach der Romantik" → its end + 1..+8);
    - centuries — "19. Jahrhundert" / "19. Jh." / "neunzehnten
      Jahrhundert" (1800–1899), narrowed by Anfang / Beginn / früh (first
      third), Mitte (middle third), Ende / spät (last third), erste /
      zweite Hälfte;
    - named literary-historical periods (whole words only: "1820er" is no
      "20er");
    - single years, "um 1848" (±5 years);
    - decade suffixes ("1840er") and number-word decades only when nothing
      else matched.

    Pure string math: no LLM, no vector — the traversal filter must be
    deterministic and reproducible.
    """
    q = (query or "").lower()
    for dash in ("‑", "–", "—"):
        q = q.replace(dash, "-")
    w = q            # working copy: consumed spans are blanked out

    def decade_of(year: int) -> int:
        return (year // 10) * 10

    years: set[int] = set()
    kinds: list[str] = []
    raws: list[str] = []

    def take(m, kind: str, y0: int, y1: int) -> None:
        nonlocal w
        if y0 <= y1:
            years.update(range(y0, y1 + 1))
            kinds.append(kind)
            raws.append(m.group(0).strip())
        w = w[:m.start()] + " " * (m.end() - m.start()) + w[m.end():]

    def ep(m, tag: str, side: str) -> int:
        if m.group("y" + tag):
            return int(m.group("y" + tag))
        y0, y1 = _GERMAN_PERIODS[m.group("p" + tag)]
        return y0 if side == "start" else y1

    # -- closed ranges -- #
    for kind, rx in _RANGE_RES:
        for m in list(rx.finditer(w)):
            if kind == "tail":
                # "1840-70", "1848/49": the tail continues the base year
                base = int(m.group("ya"))
                end = int(str(base)[:2] + m.group("tail"))
                if end > base:
                    take(m, "range", base, end)
            else:
                take(m, "range", ep(m, "a", "start"), ep(m, "b", "end"))

    # -- open ranges, bounded by the corpus span -- #
    for kind, rx in _OPEN_RES:
        for m in list(rx.finditer(w)):
            if kind == "upto":
                y0, y1 = CORPUS_FIRST_YEAR, ep(m, "a", "end")
            elif kind == "before":
                y0, y1 = CORPUS_FIRST_YEAR, ep(m, "a", "start") - 1
            elif kind == "from":
                # the year (a period: the whole period) plus the window
                y0 = ep(m, "a", "start")
                y1 = ep(m, "a", "end") + AFTER_YEAR_WINDOW
            else:  # after: the window right after the year / period
                y0 = ep(m, "a", "end") + 1
                y1 = ep(m, "a", "end") + AFTER_YEAR_WINDOW
            take(m, "open_range", y0, y1)

    # -- centuries -- #
    for m in list(_CENTURY_RE.finditer(w)):
        take(m, "century", *_century_span(m))

    # -- named literary-historical periods (whole words, longest first) -- #
    for name, (y0, y1) in sorted(
        _GERMAN_PERIODS.items(), key=lambda kv: -len(kv[0])
    ):
        for m in list(re.finditer(r"(?<!\w)" + re.escape(name), w)):
            take(m, "period_word", y0, y1)

    # -- single years; "um <year>" widens to ±5 years -- #
    for m in list(re.finditer(
            r"\bum\s+(?:das\s+jahr\s+)?(?P<y>1[0-9]{3}|20[0-9]{2})\b", w)):
        y = int(m.group("y"))
        take(m, "explicit_years", y - 5, y + 5)
    for m in list(_YEAR_RE.finditer(w)):
        y = int(m.group(1))
        take(m, "explicit_years", y, y)

    buckets = {decade_of(y) for y in years}
    source = "+".join(dict.fromkeys(kinds)) if kinds else None
    raw = " | ".join(raws) if raws else None

    # -- decade suffix ("1840er", "in den 1840ern") -- #
    if not buckets:
        dm = _DECADE_RE.findall(q)
        if dm:
            buckets = {int(d) for d in dm}
            source, raw = "decade_suffix", " ".join(dm)

    # -- German number-word decades ("in den Zwanzigern") -- #
    if not buckets:
        for word, dec in _NUM_WORD_DECADES.items():
            if word in q:
                buckets = {dec}
                source, raw = "period_word", word
                break

    if not buckets:
        return None
    return {"decades": sorted(buckets), "source": source, "raw": raw}


def _decades_intersect(node_decades, query_decades: list[int]) -> bool:
    """True when the node's `decades` property overlaps the query's buckets."""
    if not query_decades:
        return True   # no filter → everything matches
    if not node_decades:
        return False  # a node without temporal coverage never matches
    nd = {int(d) for d in node_decades}
    return any(d in nd for d in query_decades)


# ---------------------------------------------------------------------------
# Author filter (additional Tier-1 filter, 2026-09-05) — person names
# mentioned in the original query gate the traversal on the `top_authors`
# node property. The names are extracted SOLELY by the Orchestrator's LLM
# (user directive — never a regex); this module only MATCHES them against
# the graph, deterministically and reproducibly (same role as
# extract_decades for the time filter: pure string math downstream of the
# LLM-only extraction).
# ---------------------------------------------------------------------------
_AUTHOR_NAME_MIN = 4  # last-name cores shorter than this are too ambiguous


def _author_tokens(author: str) -> set[str]:
    """Normalized tokens of one `top_authors` entry.

    Strips nobility/clerical prefixes ("von", "Freiherr", "Freiin",
    "Graf", "Dr.", "Herr", …) so "Herrn von Hoffmannswaldau" ≈
    "Hoffmannswaldau". Umlauts fold to their base letters ("Hölderlin"
    ≈ "Hoelderlin" — the DTA file ids use the folded spelling); hyphens
    split ("Droste-Hülshof" → "droste", "huelshof").
    """
    _PREFIXES = {
        "von", "v", "de", "der", "den", "dem", "und", "freiherr",
        "freiherrn", "freifrau", "freiin", "graf", "gräfin", "grafen",
        "baron", "herr", "herrn", "frau", "fräulein", "dr", "d", "prof",
    }
    author = (author or "").lower()
    author = author.replace("ö", "oe").replace("ü", "ue").replace(
        "ä", "ae").replace("ß", "ss")
    toks = re.findall(r"[a-z]+", author)
    return {t for t in toks if t not in _PREFIXES}


def _name_core(name: str) -> str:
    """The matching core of an orchestrator-extracted person name: the
    LAST token (the surname position in Western naming), umlaut-folded,
    with a length floor — first names ("Heinrich") are common words in
    German queries, so the surname ("Heine") carries the identity. A too-
    short last name falls back to the longest usable token; an all-short
    name yields "" (no match — recall-safe)."""
    name = (name or "").lower()
    name = name.replace("ö", "oe").replace("ü", "ue").replace(
        "ä", "ae").replace("ß", "ss")
    toks = re.findall(r"[a-z]+", name)
    if not toks:
        return ""
    last = toks[-1]
    if len(last) >= _AUTHOR_NAME_MIN:
        return last
    usable = [t for t in toks if len(t) >= _AUTHOR_NAME_MIN]
    return max(usable, key=len) if usable else ""


def _node_author_match(node: dict | None, query_names: list[str]) -> bool:
    """Node-level author gate: ``top_authors`` (the top-10 member authors)
    first, then ``persons`` (ontology v3.4, Stage C10 filter_vocab: every
    member document's author plus the persons the member documents
    mention) — a query naming Luther reaches documents ABOUT Luther, not
    only his own. ``persons`` only widens the gate: a node that passed on
    ``top_authors`` alone still passes."""
    node = node or {}
    if _author_matches(node.get("top_authors"), query_names):
        return True
    persons = node.get("persons")
    return bool(persons) and _author_matches(persons, query_names)


def _family_author_match(snap, parent_cid: str, query_names: list[str]) -> bool:
    """Parent-level author match for the catalog gate: a parent family
    covers an author when the parent's own ``top_authors`` / ``persons``
    OR any of its children's mention him (the parent's top-10 is sparse;
    children hold the tight author→file sets — e.g. Körner lives in
    patriotic-poetry's list, not the parent's top-10)."""
    if _node_author_match(snap.nodes.get(parent_cid), query_names):
        return True
    for cid, node in snap.nodes.items():
        if node.get("parent_concept") == parent_cid and _node_author_match(
            node, query_names
        ):
            return True
    return False


def _author_matches(node_top_authors, query_names: list[str]) -> bool:
    """True when any `top_authors` entry mentions any query person name.

    Token match is prefix-tolerant in BOTH directions (``t.startswith(c)
    or c.startswith(t)``) so spelling variants still meet ("Hoffmann" ≈
    "Hoffmannswaldau" family, "Droste-Hülshoff" ≈ "Droste-Hülshof") —
    erring toward recall on the gate.

    A node without `top_authors` (or with an empty list) still matches —
    authorship is sparse top-K metadata; excluding such nodes would
    silently drop half the ontology for author-questions (recall-safe)."""
    if not query_names:
        return True   # no filter → everything matches
    cores = {c for c in (_name_core(n) for n in query_names) if c}
    if not cores:
        return True   # nothing usable extracted → recall-safe
    if not node_top_authors:
        return True   # sparse metadata → recall-safe
    for author in node_top_authors:
        for t in _author_tokens(author):
            if len(t) < _AUTHOR_NAME_MIN:
                continue
            for c in cores:
                if t.startswith(c) or c.startswith(t):
                    return True
    return False


def _positive_author_names(snap, query_names: list[str]) -> list[str]:
    """The query names that some node matches POSITIVELY — through a
    non-empty ``top_authors`` or ``persons`` list (2026-11-09).

    ``_author_matches`` lets a node without authorship metadata pass any
    name (recall-safe), so a name no node knows would gate every catalog
    down to the author-less families (the newspapers): measured on the
    v7_ext session run, 'Guieysse' / 'Dupuy de Lome' left 18 newspaper
    parents and dropped both gold works. Such a name is no filter; a name
    without a usable core never was one."""
    out = []
    for name in query_names or []:
        if not _name_core(name):
            continue
        if any((n.get("top_authors")
                and _author_matches(n["top_authors"], [name]))
               or (n.get("persons") and _author_matches(n["persons"], [name]))
               for n in snap.nodes.values()):
            out.append(name)
    return out


class ParentNominations(BaseModel):
    """Structured LLM nomination of parent concepts."""
    concept_ids: list[str] = Field(
        default_factory=list,
        description="Candidate parent concept_ids, best first, max 10",
    )
    reasoning: str = Field("", description="Short rationale")


@dataclass
class GraphRetrievalResult:
    """Full Graph_Retriever output (files + trajectory + provenance)."""
    sub_query: str
    seeds: list[dict]                     # Reflector-arbitrated parent seeds
    seed_nominations: list[dict]          # llm + vector nominations (audit)
    walk: WalkResult
    reflected_children: list[dict]        # Reflector picks w/ mass + boost
    ranked_files: list[dict]              # filepath, score, contributing nodes
    elapsed_ms: float
    entangled: bool = False               # cross-domain entanglement flag
    # Stage-5 description-level analysis: filepath -> {relevance, reason}
    file_analysis: dict[str, dict] = field(default_factory=dict)
    # Step-0 deterministic decade filter (audit): {"decades": [...],
    # "source": "...", "raw": "..."} or None when no period was expressed
    decade_filter: dict | None = None
    # Author filter (audit): the orchestrator-extracted person names that
    # gated this TODO's traversal on `top_authors` ([] = no filter)
    author_filter: list[str] = field(default_factory=list)
    # latency trace of this TODO's chain: {"phase1_ms", "walk_ms",
    # "phase3_ms", "reflect_ms", "stage5_ms"}
    phase_ms: dict = field(default_factory=dict)
    # the TODO's causal intent (graph_walk.CAUSAL_DIRECTIONS) — decides
    # which way the walk crossed the causal links
    causal_direction: str = "none"
    # the chunk probe's chunks for this TODO: "<ID>#<chunk_index>" → rank
    # (1 = best) — Tier-2 C-RAG rescues low-scored chunks by it
    probe_chunks: dict[str, int] = field(default_factory=dict)
    # HAS_SUBTHEME edge weights the walk used (child → query relevance) —
    # the Generator's reasoning context shows them (2026-10-11)
    child_weights: dict[str, float] = field(default_factory=dict)
    # probe pins (PROBE_PIN_TOP, 2026-11-09): the sub-themes kept without
    # reflection because they hold one of the probe's top chunks
    probe_pins: list[str] = field(default_factory=list)


@dataclass
class GraphBatch:
    """One question's shared Graph_Retriever setup (``prepare_batch``):
    every TODO's chain (``retrieve_todo``) reads it, none writes it."""
    snap: object
    sub_queries: list[str]
    decade_filters: list[dict | None]
    author_filter: list[str]
    directions: list[str]
    top_k_files: int = 30
    beta: float = 0.05
    gamma: float = 1.0
    llm_nomination: bool = True
    chunk_probe: bool = True
    probe_children: bool = True
    seed_trim: bool = True


class GraphRetrieverAgent:
    def __init__(
        self,
        store: GraphStore,
        walker: GraphWalker | None = None,
        vector_nomination: bool = True,
        reflector=None,   # agents.reflector.ReflectorAgent (lazy import cycle)
    ):
        self.store = store
        self.walker = walker or GraphWalker(store)
        self.vector_nomination = vector_nomination
        self.reflector = reflector
        self._catalog: Optional[list[dict]] = None
        self._catalog_lock = __import__("threading").Lock()

    # ------------------------------------------------------------------ #
    # 66-parent catalog (definitions + German equivalents only)
    # ------------------------------------------------------------------ #
    def catalog(
        self, decade_filter: list[int] | None = None,
        author_filter: list[str] | None = None,
    ) -> list[dict]:
        """The 66-parent prompt catalog — restricted to the query's decades
        (deterministic time filter) AND to parents whose ``top_authors``
        mention an orchestrator-extracted person name (author filter);
        unfiltered when either filter is empty."""
        key = tuple(decade_filter or []) + ("#",) + tuple(author_filter or [])
        with self._catalog_lock:
            if self._catalog is None:
                snap = self.store.snapshot()
                cats = []
                for cid in snap.parents:
                    n = snap.nodes[cid]
                    cats.append(
                        {
                            "concept_id": cid,
                            "concept": n.get("concept"),
                            "definition": n.get("definition"),
                            "concept_de": n.get("concept_de"),
                            "alternatives_de": (n.get("alternatives_de") or [])[:3],
                        }
                    )
                self._catalog = cats
            if not (decade_filter or author_filter):
                return self._catalog
            snap = self.store.snapshot()
            if not author_filter:
                return [
                    c for c in self._catalog
                    if _decades_intersect(
                        snap.nodes[c["concept_id"]].get("decades"),
                        list(decade_filter or []) or None,
                    )
                ]
            return [
                c for c in self._catalog
                if _decades_intersect(
                    snap.nodes[c["concept_id"]].get("decades"),
                    list(decade_filter or []) or None,
                )
                and _family_author_match(
                    snap, c["concept_id"], list(author_filter)
                )
            ]

    # ------------------------------------------------------------------ #
    # Stage 0 — deterministic decade extraction (no LLM)
    # ------------------------------------------------------------------ #
    @staticmethod
    def extract_decade_filter(sub_query: str) -> list[int] | None:
        """Query time period → decade buckets (None = no explicit period)."""
        parsed = extract_decades(sub_query)
        return parsed["decades"] if parsed else None

    # ------------------------------------------------------------------ #
    # Stage 1.1 — LLM nomination
    # ------------------------------------------------------------------ #
    def nominate_parents_llm(
        self, sub_query: str, decade_filter: list[int] | None = None,
        author_filter: list[str] | None = None,
    ) -> list[dict]:
        llm = get_llm()
        catalog = self.catalog(decade_filter, author_filter)
        if not catalog:
            # time/author filter excludes every parent → unfiltered recall
            catalog = self.catalog()
        catalog_txt = "\n".join(
            f"- {c['concept_id']} | {c['concept']} | {c['concept_de']} | "
            f"{c['definition']}"
            for c in catalog
        )
        system = (
            "You are the Graph_Retriever agent for a corpus of historic German "
            "(DTA) texts. A causal ontology of 66 parent concepts indexes the "
            "corpus. Given a (German) retrieval TODO, nominate the parent "
            "concepts whose files best answer it. Resolve paraphrase, historic "
            "orthography, and CAUSAL intent: for 'what led to X' or 'what "
            "were the preconditions of X' ALWAYS include the concept of X "
            "itself (the graph walk follows its causal links backwards to "
            "the linked causes / preconditions; for 'what did X lead to' it "
            "follows them forwards), and add the cause-concepts the catalog "
            "clearly offers. Compound questions "
            "may need several disjoint parents. Return ONLY concept_ids from "
            "the catalog, best first, at most 10."
        )
        user = f"Catalog (concept_id | concept | German | definition):\n{catalog_txt}\n\nTODO: {sub_query}"
        res = llm.structured(
            llm.strong, system, user, ParentNominations, temperature=0.1
        )
        valid = {c["concept_id"] for c in catalog}
        if res and res.concept_ids:
            picks = [c for c in res.concept_ids if c in valid][:10]
            if picks:
                return [
                    {"concept_id": c, "nominator": "llm", "rank": i}
                    for i, c in enumerate(picks)
                ]
        return []

    # ------------------------------------------------------------------ #
    # Stage 1.2 — vector nomination (66 parent points)
    # ------------------------------------------------------------------ #
    def nominate_parents_vector(
        self, sub_query: str, query_vec=None,
        decade_filter: list[int] | None = None,
        author_filter: list[str] | None = None,
    ):
        if not self.vector_nomination:
            return None, None, {}
        from agents.llm import get_dense_embedder

        if query_vec is None:
            query_vec = get_dense_embedder().embed_query(sub_query)
        # parents only (granularity "parent"); margin-gated dense_de /
        # heterogeneous scoring over all 66 parents, best first
        scores = concept_scores(query_vec, "parent")
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        snap = self.store.snapshot()
        out = []
        for cid, score in ranked:
            if decade_filter and not _decades_intersect(
                snap.nodes.get(cid, {}).get("decades"), decade_filter
            ):
                continue
            if author_filter and not _family_author_match(
                snap, cid, author_filter
            ):
                continue
            out.append(
                {
                    "concept_id": cid,
                    "nominator": "vector",
                    "score": score,
                    "vector_used": scores.vector_used.get(cid, "dense"),
                    "rank": len(out),
                }
            )
            if len(out) >= VECTOR_NOMINATION_K:
                break
        # every parent's score too: the Reflector sees it for each seed
        # candidate, whichever nominator proposed it (2026-10-18)
        return out, query_vec, dict(scores)

    # ------------------------------------------------------------------ #
    # Stage 1.3b — child cosine precompute (hierarchy edge weights)
    # ------------------------------------------------------------------ #
    def child_weights(
        self, sub_query: str, query_vec, query_cos: dict[str, float]
    ) -> dict[str, float]:
        """HAS_SUBTHEME weights for one sub-query: the children's member-file
        relevance (CHILD_WEIGHT_SOURCE=files, default) or the query-child
        definition cosines (definition, or when no file cosines exist)."""
        if CHILD_WEIGHT_SOURCE == "files" and query_cos:
            return child_file_relevance(self.store.snapshot(), query_cos)
        if query_vec is None:
            return {}
        return self.child_cosines(sub_query, query_vec)

    def child_cosines(self, sub_query: str, query_vec) -> dict[str, float]:
        """cos(q, child text) per child — the HAS_SUBTHEME PPR weights.

        Margin-gated dense_de / heterogeneous (see concept_scores); the
        returned ConceptScores is a plain {cid: weight} dict to callers and
        carries ``vector_used`` for the audit trail.
        """
        scores = concept_scores(query_vec, "child")
        n_het = sum(1 for v in scores.vector_used.values() if v == "dense")
        if n_het:
            logger.info("child cosines: %d/%d children scored on the "
                        "heterogeneous vector (EN more relevant)",
                        n_het, len(scores))
        return scores

    # ------------------------------------------------------------------ #
    # Member-alignment accessor (2026-09-11, W2) — the (cid, fp) -> cosine
    # cache from graph_walk.member_alignment(); shared per-process, built
    # lazily from the stored Qdrant vectors the first time a walk needs
    # file scores. Returns {} when unavailable → equal masses (recall-safe).
    # ------------------------------------------------------------------ #
    @staticmethod
    def _member_align() -> dict[tuple[str, str], float]:
        from agents.graph_walk import member_alignment

        return member_alignment()

    # ------------------------------------------------------------------ #
    # Stage 1.4 — chunk-probe nomination (2026-09-11, W4)
    #
    # A THIRD, deterministic nominator for entity-heavy TODOs: one hybrid
    # (raw-text dense + BM25 RRF, 2026-10-18; before: dense+BM42 over the
    # chunk summaries) query against the Layer-2 chunk index, decade- and
    # author-gated, then the top chunks' files are mapped back through the
    # ontology (file → child
    # concepts → parent concepts). Rationale (verified on the v5 eval
    # Faktentreue rows): fact questions name entities (persons, places,
    # honors) that appear in NO concept definition and NO file Description
    # — only in raw chunk text — so the LLM/vector catalog nominators
    # pick plausible-but-wrong thematic parents. The probe gives the
    # Reflector's seed arbitration the parents that actually index the
    # entity-bearing documents.
    # ------------------------------------------------------------------ #
    def nominate_parents_chunk_probe(
        self, sub_query: str, top_k: int = CHUNK_PROBE_K,
        decade_filter: list[int] | None = None,
        author_filter: list[str] | None = None,
    ) -> tuple[list[dict], dict[str, int], dict[str, int], dict[str, int]]:
        """Hybrid chunks-collection probe → (parent nominations, child hits,
        file hits, chunk ranks).

        2026-10-18: the probe matches the RAW chunk text (Layer-2 raw lanes:
        Qwen3 dense over windows + BM25) and is gated like the other two
        nominators — S0: only chunks whose work's ``Year`` falls in the
        TODO's decade buckets are probed, and a nominated parent / hit child
        must itself cover those decades; S0b: it must pass the author gate
        (``_family_author_match`` for parents, ``_node_author_match`` for
        children). Recall-safe like the walk's author filter: when the
        author gate would leave no parent, the probe keeps its decade-gated
        nominations. (Traced on v6: an ungated probe nominee without a
        1900s decade became the only seed of a 1903 TODO and the decade
        filter then zeroed the whole walk.)

        Returns:
          parents: [{concept_id, nominator, score, rank}] — frequency-
            ranked parents of the children indexing the probe's files
            (unchanged external behavior for the seed arbitration).
          children: {child_cid: n_probe_files} — the granular children
            whose MEMBER FILES the probe actually hit. Fix 2 (2026-09-12)
            feeds these into the child-reflection pool: evidence-based
            recall repair for entity-heavy TODOs whose gold children never
            receive walk mass (measured: 34/78 gold children had no
            seeded parent at all).
          files: {filepath: n_probe_chunks} — how many probe chunks each
            file contributed; ranks a kept child's files for the Stage-5
            shortlist (2026-10-10).
          chunks: {"<ID>#<chunk_index>": rank} — the probe's own chunks,
            1 = best; Tier-2 C-RAG rescues low-scored Layer-2 chunks by it
            (2026-10-11).
        """
        try:
            import os

            from agents.llm import get_raw_dense_embedder, get_raw_sparse_embedder
            from retrieval.layer2_retriever import Layer2Retriever, decade_filter as year_filter

            # shared process-wide embedders: a private Layer2Retriever()
            # would build its own per call — under the parallel TODO
            # fan-out that is one model copy per thread (OOM-killed at
            # ~28 GB RSS, measured 2026-10-02)
            retriever = Layer2Retriever(
                dense=get_raw_dense_embedder(), sparse=get_raw_sparse_embedder()
            )
            hits = retriever.retrieve(
                sub_query, top_k=top_k, rerank=False,
                query_filter=year_filter(decade_filter),
            )
            if not hits:
                return [], {}, {}, {}
        except Exception as exc:  # noqa: BLE001
            logger.warning("chunk probe failed: %s", exc)
            return [], {}, {}, {}
        snap = self.store.snapshot()

        def decade_ok(cid: str) -> bool:
            return not decade_filter or _decades_intersect(
                (snap.nodes.get(cid) or {}).get("decades"), decade_filter)

        # chunk file -> child concepts -> parents (frequency-ranked)
        parent_hits: dict[str, float] = {}
        child_hits: dict[str, int] = {}
        file_hits: dict[str, int] = {}
        chunk_ranks: dict[str, int] = {}
        for rank, h in enumerate(hits, 1):
            chunk_ranks.setdefault(f"{h.id}#{h.chunk_index}", rank)
            fps = [h.id] if h.id else []
            for fp in fps:
                file_hits[fp] = file_hits.get(fp, 0) + 1
                # children indexing this file, then their parents
                for cid in snap.file_to_nodes.get(fp, []):
                    node = snap.nodes.get(cid) or {}
                    if node.get("granularity") == "child":
                        if decade_ok(cid):
                            child_hits[cid] = child_hits.get(cid, 0) + 1
                        pid = node.get("parent_concept")
                        if pid and pid in snap.nodes and decade_ok(pid):
                            parent_hits[pid] = parent_hits.get(pid, 0.0) + 1.0
                    elif decade_ok(cid):
                        parent_hits[cid] = parent_hits.get(cid, 0.0) + 1.0
        if author_filter:
            gated_p = {c: v for c, v in parent_hits.items()
                       if _family_author_match(snap, c, author_filter)}
            if gated_p:
                parent_hits = gated_p
                child_hits = {
                    c: v for c, v in child_hits.items()
                    if _node_author_match(snap.nodes.get(c), author_filter)
                }
            else:
                logger.info("chunk probe: author gate %s leaves no parent — "
                            "kept decade-gated nominations (recall-safe)",
                            author_filter)
        ranked = sorted(parent_hits.items(), key=lambda kv: (-kv[1], kv[0]))
        nominations = [
            {
                "concept_id": cid,
                "nominator": "chunk_probe",
                "score": float(freq),
                "rank": i,
            }
            for i, (cid, freq) in enumerate(ranked[:VECTOR_NOMINATION_K])
        ]
        return nominations, child_hits, file_hits, chunk_ranks

    @staticmethod
    def _seed_scores(snap, vector_scores: dict[str, float] | None,
                     probe_file_hits: dict[str, int] | None
                     ) -> dict[str, dict]:
        """Per parent, what the Reflector sees at seed arbitration
        (2026-10-18, user directive): the concept-vector score and the
        probe hits — how many of the chunk probe's top chunks lie in the
        parent's member works. There is no walk mass yet: the seeds start
        the walk."""
        hits = probe_file_hits or {}
        return {
            pid: {"vector_score": (vector_scores or {}).get(pid),
                  "probe_hits": sum(hits.get(fp, 0) for fp in
                                    snap.node_to_files.get(pid, []))}
            for pid in snap.parents
        }

    # ------------------------------------------------------------------ #
    # Child-reflection pool (2026-10-10)
    # ------------------------------------------------------------------ #
    @staticmethod
    def _reflection_pool(
        snap, masses: dict[str, float],
        probe_child_hits: dict[str, int] | None = None,
        add_probe_children: bool = True,
    ) -> list[dict]:
        """The children shown to the Reflector, heaviest first.

        The ``CHILD_REFLECT_POOL`` heaviest children by walk mass (their
        mass is the parent's damped mass split by the children's query
        relevance), then — with ``add_probe_children`` — the
        ``PROBE_CHILD_POOL`` children with the most chunk-probe hits among
        the rest (Fix 2, 2026-09-12: evidence-based recall repair for
        children the walk misses). The order is the fallback when
        reflection fails; an un-walked probe child gets a floor ``mass``
        for that order (the smallest heaviest-child mass). Every entry
        carries its true ``walk_mass`` and its ``probe_hits`` (probe chunks
        in its member works), which the Reflector sees (2026-10-18, user
        directive).
        """
        hits_of = probe_child_hits or {}

        def entry(cid: str, mass: float, source: str, hits: int = 0) -> dict:
            node = snap.nodes.get(cid) or {}
            return {
                "concept_id": cid,
                "concept": node.get("concept"),
                "definition": node.get("definition"),
                "concept_de": node.get("concept_de"),
                "parent_concept": node.get("parent_concept"),
                "mass": mass,
                "titles": (node.get("representative_titles") or [])[:3],
                "nli_entailment_rate": node.get("nli_entailment_rate"),
                "source": source,
                "walk_mass": float(masses.get(cid, 0.0)),
                "probe_hits": int(hits_of.get(cid, hits)),
            }

        def is_child(cid: str) -> bool:
            return (snap.nodes.get(cid) or {}).get("granularity") == "child"

        heaviest = sorted(
            ((cid, m) for cid, m in masses.items() if m > 0 and is_child(cid)),
            key=lambda kv: (-kv[1], kv[0]),
        )[:CHILD_REFLECT_POOL]
        pool = [entry(cid, m, "walk") for cid, m in heaviest]
        floor = min((c["mass"] for c in pool), default=0.0)
        in_pool = {c["concept_id"] for c in pool}
        for cid, n_hits in sorted(
            (hits_of if add_probe_children else {}).items(),
            key=lambda kv: (-kv[1], kv[0])
        ):
            if len(pool) >= len(heaviest) + PROBE_CHILD_POOL:
                break
            if cid not in in_pool and is_child(cid):
                pool.append(entry(cid, floor, "chunk_probe", int(n_hits)))
                in_pool.add(cid)
        return pool

    @staticmethod
    def _probe_pins(
        snap, probe_chunks: dict[str, int] | None,
        probe_child_hits: dict[str, int] | None, top: int,
    ) -> tuple[list[str], set[str]]:
        """The sub-themes and files of the chunk probe's top ``top`` chunks
        (``PROBE_PIN_TOP``, 2026-11-09): the sub-themes are kept without
        child reflection, the files picked without Stage-5 judgment. Only
        sub-themes that passed the probe's decade and author gates
        (``probe_child_hits``) pin, so a pinned file always belongs to a
        kept sub-theme. Sub-themes in probe-rank order."""
        children: list[str] = []
        files: set[str] = set()
        gated = probe_child_hits or {}
        for chunk_id, rank in sorted((probe_chunks or {}).items(),
                                     key=lambda kv: kv[1]):
            if rank > top:
                break
            fp = chunk_id.rsplit("#", 1)[0]
            hit = [c for c in snap.file_to_nodes.get(fp, []) if c in gated]
            if hit:
                files.add(fp)
            children += [c for c in hit if c not in children]
        return children, files

    # ------------------------------------------------------------------ #
    # Stage 5 — the Reflector selects the finally selected children's
    # files by their Descriptions, one call per child (B.4 step 5)
    # ------------------------------------------------------------------ #
    _CARD_CACHE: dict[str, dict] = {}
    _CARD_CACHE_LOCK = __import__("threading").Lock()

    @staticmethod
    def file_card(filepath: str) -> dict:
        """Header of a corpus markdown (cached): filepath, title, author,
        year, category and the '## Description:' text — what an LLM judge
        needs to assess a file instead of its bare path."""
        import re
        from pathlib import Path

        with GraphRetrieverAgent._CARD_CACHE_LOCK:
            hit = GraphRetrieverAgent._CARD_CACHE.get(filepath)
        if hit is not None:
            return hit
        card = {"filepath": filepath, "title": "", "author": "",
                "year": "", "category": "", "description": ""}
        try:
            root = Path(__file__).resolve().parent.parent
            text = (root / filepath).read_text(errors="replace")
            m = re.search(
                r"^## Description:\s*(.+?)(?=^### |\Z)",
                text,
                flags=re.S | re.M,
            )
            if m:
                card["description"] = " ".join(m.group(1).split())
            header = text.split("\n### ", 1)[0]
            for key, pat in (
                ("title", r"^# Title:[ \t]*(.*)$"),
                ("author", r"^## Author_Name:[ \t]*(.*)$"),
                ("year", r"^## Year:[ \t]*(.*)$"),
                ("category", r"^## Category:[ \t]*(.*)$"),
            ):
                hm = re.search(pat, header, flags=re.M)
                if hm:
                    card[key] = hm.group(1).strip()
        except OSError:
            pass
        with GraphRetrieverAgent._CARD_CACHE_LOCK:
            GraphRetrieverAgent._CARD_CACHE[filepath] = card
        return card

    @staticmethod
    def _read_description(filepath: str) -> str:
        """'## Description:' section of a corpus markdown (cached)."""
        return GraphRetrieverAgent.file_card(filepath)["description"]

    @staticmethod
    def _file_shortlist(
        fps: list[str],
        file_scores: dict[str, float],
        probe_file_hits: dict[str, int] | None = None,
    ) -> list[str]:
        """A kept child's files shown to the Reflector (2026-10-10).

        The ``FILE_SCORE_SLOTS`` member files with the highest walk score,
        max(child, parent mass) × cos(q, Description), plus up to
        ``FILE_PROBE_SLOTS`` OTHER member files the chunk probe hit (most
        hit chunks first) — at most 10. Slots the probe cannot fill stay
        empty.
        """
        hits = probe_file_hits or {}
        score = lambda fp: (-file_scores.get(fp, 0.0), fp)  # noqa: E731
        short = sorted(fps, key=score)[:FILE_SCORE_SLOTS]
        probed = sorted(
            (fp for fp in fps if hits.get(fp) and fp not in short),
            key=lambda fp: (-hits[fp], *score(fp)),
        )
        return short + probed[:FILE_PROBE_SLOTS]

    def select_files(
        self,
        sub_query: str,
        children: list[str],
        snap,
        file_scores: dict[str, float],
        probe_file_hits: dict[str, int] | None = None,
        pinned_files: set[str] | None = None,
    ) -> tuple[dict[str, dict], str]:
        """Stage 5 (2026-10-10): the Reflector picks each kept child's files.

        For every finally selected (reflected) child, the member files are
        shortlisted (``_file_shortlist``: top 5 by walk score + top 5 other
        files by chunk-probe hits) and ONE Reflector call sees the shortlist — title, author,
        year, the corpus ``## Description``, and since 2026-10-18 (user
        directive) each file's walk score and chunk-probe hits, listed in
        path order — and picks at most ``FILE_SELECT_MAX`` (6) files by
        relevance and facet coverage. The calls for the children run
        concurrently; there is never one call per file.

        Fallback for a child whose call failed (or with no Reflector): the
        ``FILE_SELECT_MAX`` shortlisted files with the highest walk score.

        ``pinned_files`` (probe pins, 2026-11-09): a kept child's member
        files among them join its shortlist and are picked after the
        Reflector's (or the fallback's) picks, source ``probe_pin`` — they
        hold one of the chunk probe's top chunks.

        Returns ({filepath: {selected, child, reason, rank, source}} over
        every shortlisted file, method).
        """
        import concurrent.futures as cf

        pinned = pinned_files or set()
        short = {}
        for cid in dict.fromkeys(children):
            fps = sorted(set((snap.nodes.get(cid) or {}).get(
                "member_filepaths") or []))
            if fps:
                short[cid] = self._file_shortlist(
                    fps, file_scores, probe_file_hits)
                short[cid] += [fp for fp in fps
                               if fp in pinned and fp not in short[cid]]
        if not short:
            return {}, "skipped"
        all_fps = sorted({fp for fps in short.values() for fp in fps})
        with cf.ThreadPoolExecutor(max_workers=8) as ex:
            cards = dict(zip(all_fps, ex.map(self.file_card, all_fps)))

        def _fallback(fps: list[str]) -> list[dict]:
            top = sorted(fps, key=lambda fp: (-file_scores.get(fp, 0.0), fp))
            return [
                {"filepath": fp, "rank": r + 1,
                 "reason": f"walk_score={file_scores.get(fp, 0.0):.4f}"}
                for r, fp in enumerate(top[:FILE_SELECT_MAX])
            ]

        def _judge(cid: str) -> tuple[str, list[dict], str]:
            picks = None
            if self.reflector is not None:
                try:
                    # path order; every file shows its walk score and its
                    # chunk-probe hits (2026-10-18, user directive)
                    picks = self.reflector.select_child_files(
                        sub_query, snap.nodes.get(cid) or {},
                        [dict(cards[fp],
                              walk_score=file_scores.get(fp, 0.0),
                              probe_hits=(probe_file_hits or {}).get(fp, 0))
                         for fp in sorted(short[cid])],
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("file selection for %s failed: %s",
                                   cid, exc)
            src = "reflector"
            if picks is None:
                picks, src = _fallback(short[cid]), "walk_score"
            got = {p["filepath"] for p in picks}
            picks = picks + [
                {"filepath": fp, "rank": len(picks) + n + 1,
                 "reason": "chunk-probe top chunk", "source": "probe_pin"}
                for n, fp in enumerate(fp for fp in short[cid]
                                       if fp in pinned and fp not in got)]
            return cid, picks, src

        out: dict[str, dict] = {}
        methods: set[str] = set()
        with cf.ThreadPoolExecutor(max_workers=len(short)) as ex:
            # children in reflection order (best first): a file picked by
            # two children keeps the first child's pick
            for cid, picks, src in ex.map(_judge, list(short)):
                methods.add(src)
                chosen = {p["filepath"]: p for p in picks}
                for fp in short[cid]:
                    prev = out.get(fp)
                    if fp in chosen and not (prev and prev["selected"]):
                        out[fp] = {"selected": True, "child": cid,
                                   "reason": chosen[fp]["reason"],
                                   "rank": chosen[fp]["rank"],
                                   "source": chosen[fp].get("source", src)}
                    elif prev is None:
                        out[fp] = {"selected": False, "child": cid,
                                   "reason": "", "rank": None, "source": src}
        return out, "+".join(sorted(methods))

    # ------------------------------------------------------------------ #
    # Step-0 helper — apply the decade filter to walk masses (post-walk
    # traversal gate: non-matching nodes lose ALL their mass, so they can
    # neither be reflected nor inherit files). Seeds are already filtered
    # pre-nomination; this catches causal-neighbor expansion.
    # ------------------------------------------------------------------ #
    @staticmethod
    def _filter_masses_by_decades(
        snap, masses: dict[str, float], decade_filter: list[int] | None
    ) -> int:
        if not decade_filter:
            return 0
        zeroed = 0
        for cid in list(masses.keys()):
            node = snap.nodes.get(cid)
            if node is None:
                continue
            if not _decades_intersect(node.get("decades"), decade_filter):
                masses[cid] = 0.0
                zeroed += 1
        return zeroed

    @classmethod
    def _decade_gate_masses(
        cls, snap, masses: dict[str, float], decade_filter: list[int] | None,
        sub_query: str,
    ) -> int:
        """The decade filter on walk masses with the author filter's
        recall-safety (2026-10-18): if it would zero EVERY positive mass it
        is skipped for this TODO — a seed that slipped past the gates must
        not wipe out the walk (traced on v6: one off-decade seed, whole
        walk zeroed, no graph files for the TODO)."""
        if not decade_filter:
            return 0
        trial = dict(masses)
        zeroed = cls._filter_masses_by_decades(snap, trial, decade_filter)
        before = sum(1 for m in masses.values() if m > 0)
        if before and not any(m > 0 for m in trial.values()):
            logger.warning(
                "TODO %r decade filter %s would zero all %d positive "
                "masses — filter skipped (recall-safe)",
                sub_query, decade_filter, before,
            )
            return 0
        masses.clear()
        masses.update(trial)
        logger.info("TODO %r decade filter %s → %d nodes zeroed",
                    sub_query, decade_filter, zeroed)
        return zeroed

    # ------------------------------------------------------------------ #
    # Step-0 helper — apply the author filter to walk masses (post-walk
    # traversal gate: non-matching nodes lose ALL their mass, so they can
    # neither be reflected nor inherit files). Seeds are already filtered
    # pre-nomination; this catches causal-neighbor expansion.
    # ------------------------------------------------------------------ #
    @staticmethod
    def _filter_masses_by_authors(
        snap, masses: dict[str, float], author_filter: list[str] | None
    ) -> int:
        if not author_filter:
            return 0
        zeroed = 0
        for cid in list(masses.keys()):
            node = snap.nodes.get(cid)
            if node is None:
                continue
            # node-level match for children; FAMILY-aware match for
            # parents (a parent family covers an author through any of
            # its children's top_authors — mirrors the catalog gate)
            if node.get("granularity") == "child":
                ok = _node_author_match(node, author_filter)
            else:
                ok = _family_author_match(snap, cid, author_filter)
            if not ok:
                masses[cid] = 0.0
                zeroed += 1
        return zeroed

    # ------------------------------------------------------------------ #
    # Batched multi-TODO retrieval
    # ------------------------------------------------------------------ #
    def prepare_batch(
        self,
        sub_queries: list[str],
        top_k_files: int = 30,
        beta: float = 0.05,
        gamma: float = 1.0,
        llm_nomination: bool = True,
        person_names: list[str] | None = None,
        chunk_probe: bool = True,
        probe_children: bool = True,
        seed_trim: bool = True,
        causal_directions: list[str] | None = None,
    ) -> "GraphBatch":
        """Shared setup of one question's TODOs for ``retrieve_todo``: the
        graph snapshot, Phase 0 (deterministic decade extraction per TODO,
        no LLM), the query-level author filter and each TODO's causal
        walk direction. Nothing here waits on an LLM.

        ``person_names`` (query-level, applied to EVERY TODO): the
        Orchestrator's LLM-extracted person names — the SOLE extraction
        authority (user directive 2026-09-05; deterministic fallback
        passes None/[] and no author filter is applied). Names come from
        the ORIGINAL query, not the TODOs — a TODO rephrases the artifact
        and may drop the name's surface form.

        ``causal_directions`` — one causal intent per TODO (``none`` |
        ``effects`` | ``causes`` | ``preconditions``, from the
        Orchestrator): the walk crosses the causal links forwards for
        effects / non-causal TODOs and backwards for causes /
        preconditions. None = every TODO walks forwards.

        With ``AUTHOR_FILTER_POSITIVE`` (2026-11-09) only the names some
        node matches positively filter (``_positive_author_names``).
        """
        n = len(sub_queries)
        snap = self.store.snapshot()
        names = list(person_names or [])
        if AUTHOR_FILTER_POSITIVE and names:
            known = _positive_author_names(snap, names)
            if known != names:
                logger.info("author filter: %s match no node's authors or "
                            "persons — not filtering on them",
                            [x for x in names if x not in known])
            names = known
        return GraphBatch(
            snap=snap,
            sub_queries=list(sub_queries),
            decade_filters=[extract_decades(q) for q in sub_queries],
            author_filter=names,
            directions=[
                (d if d in CAUSAL_DIRECTIONS else "none")
                for d in (list(causal_directions or []) + ["none"] * n)[:n]
            ],
            top_k_files=top_k_files, beta=beta, gamma=gamma,
            llm_nomination=llm_nomination, chunk_probe=chunk_probe,
            probe_children=probe_children, seed_trim=seed_trim,
        )

    def retrieve_todo(self, batch: "GraphBatch", i: int
                      ) -> GraphRetrievalResult:
        """The whole Graph_Retriever chain of TODO ``i`` — it waits on no
        other TODO, so the Orchestrator starts the TODO's Layer 2 as soon
        as its picks are ready (2026-10-19, user directive: the TODOs'
        chains overlap; the only join is the Generator's evidence set).

        Phase 1 — LLM nomination + vector nomination + chunk-probe
        nomination (2026-09-11: deterministic chunks-collection probe for
        entity-heavy TODOs) + child-cosine precompute + Reflector seed
        arbitration, all gated by the TODO's decade + author filters
        (B.4 step 0).
        Phase 2 — one local unified PPR walk (milliseconds; the TODO's
        child cosines weight its hierarchy edges).
        Phase 3 — decade/author filter on walk masses + Reflector child
        reflection + the analytic γ boost + local file inheritance
        (children are sinks — no second walk, B.5) + Stage-5
        description-level file analysis.

        Recall-safety (2026-09-11): if the author filter would zero EVERY
        positive mass (or every seed), it is skipped for this TODO — an
        extraction mistake must not wipe out the walk.

        ``phase_ms`` holds this TODO's own phase times (before 2026-10-19
        phase1_ms / phase3_ms were the batch-wide wall times).
        """
        import concurrent.futures as cf

        snap = batch.snap
        sub_query = batch.sub_queries[i]
        dec = batch.decade_filters[i]
        decades = dec["decades"] if dec else None
        author_filter = batch.author_filter
        gamma = batch.gamma
        t0 = time.perf_counter()

        # ---------- Phase 1: nominations + arbitration ---------- #
        llm_noms: list[dict] = []
        vec_noms: list[dict] | None = None
        probe_noms: list[dict] = []
        probe_child: dict[str, int] = {}
        probe_file: dict[str, int] = {}
        probe_chunk: dict[str, int] = {}
        # cos(query, file Description) (v3.3): file inheritance +
        # HAS_SUBTHEME weights
        query_cos: dict[str, float] = {}
        child_cos: dict[str, float] = {}
        seeds: list[str] = []
        try:
            with cf.ThreadPoolExecutor(max_workers=3) as ex:
                f_vec = ex.submit(
                    self.nominate_parents_vector, sub_query,
                    decade_filter=decades,
                    author_filter=author_filter or None,
                )
                f_llm = (
                    ex.submit(
                        self.nominate_parents_llm, sub_query,
                        decade_filter=decades,
                        author_filter=author_filter or None,
                    )
                    if batch.llm_nomination
                    else None
                )
                # chunk-probe nominator (W4, 2026-09-11): entity-heavy
                # TODOs name entities that live only in chunk text —
                # deterministic chunks-collection probe feeds the
                # arbitration with the parents actually indexing them
                f_probe = (
                    ex.submit(
                        self.nominate_parents_chunk_probe, sub_query,
                        decade_filter=decades,
                        author_filter=author_filter or None,
                    )
                    if batch.chunk_probe
                    else None
                )
                vec_noms, query_vec, vec_scores = f_vec.result()
                llm_noms = f_llm.result() if f_llm else []
                if f_probe:
                    probe_noms, probe_child, probe_file, probe_chunk = \
                        f_probe.result()
            if query_vec is not None:
                query_cos = query_file_cosines(query_vec)
                child_cos = self.child_weights(sub_query, query_vec,
                                               query_cos)
            arbitrated = None
            if self.reflector is not None:
                try:
                    arbitrated = self.reflector.arbitrate_seeds(
                        sub_query, llm_noms, vec_noms,
                        probe_nominations=probe_noms,
                        trim_low_confidence=batch.seed_trim,
                        concepts=snap.nodes,
                        candidate_scores=self._seed_scores(
                            snap, vec_scores, probe_file),
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("arbitration failed: %s", exc)
            if not arbitrated:
                seen, merged = set(), []
                for nom in llm_noms + (vec_noms or []) + (probe_noms or []):
                    cid = nom["concept_id"]
                    if cid not in seen:
                        seen.add(cid)
                        merged.append(cid)
                    if len(merged) >= MAX_SEEDS:
                        break
                if batch.seed_trim:
                    merged = merged[:2]
                arbitrated = merged
            seeds = list(arbitrated or [])
        except Exception as exc:  # noqa: BLE001
            logger.warning("phase1 TODO %d failed: %s", i, exc)
        phase1_ms = round((time.perf_counter() - t0) * 1000, 1)

        # ---------- Phase 2: the TODO's local PPR walk ---------- #
        # (its own query-child cosines weight its hierarchy edges, its
        # parents' query relevance its RELATES_TO links)
        t_walk = time.perf_counter()
        seed_ids = [c for c in seeds if c in snap.nodes]
        direction = batch.directions[i]
        walk = WalkResult(
            node_mass=self._walk_masses(snap, seed_ids, child_cos,
                                        query_cos, direction),
            seed_ids=seed_ids,
            boosted_children=[],
            file_scores={},
            method="local_ppr",
            elapsed_ms=0.0,
            trajectory=[],
        )
        walk_ms = round((time.perf_counter() - t_walk) * 1000, 1)

        # ---------- Phase 3: decade filter + child reflection + boost ---- #
        t_reflect = time.perf_counter()
        masses = walk.node_mass
        if dec:
            self._decade_gate_masses(snap, masses, dec["decades"], sub_query)
        if author_filter:
            positive_before = sum(1 for m in masses.values() if m > 0)
            snapshot_masses = dict(masses)
            zeroed_a = self._filter_masses_by_authors(
                snap, snapshot_masses, author_filter
            )
            positive_after = sum(
                1 for m in snapshot_masses.values() if m > 0
            )
            # Recall-safety (2026-09-11): an extraction mistake must not
            # wipe out the walk — if the author filter would zero EVERY
            # positive mass (or every seed), skip it for this TODO
            # (mirrors the catalog's empty-filter fallback).
            if positive_after == 0 and positive_before > 0:
                logger.warning(
                    "TODO %r author filter %s would zero all %d "
                    "positive masses — filter skipped (recall-safe)",
                    sub_query, author_filter, positive_before,
                )
            else:
                masses.clear()
                masses.update(snapshot_masses)
                logger.info(
                    "TODO %r author filter %s → %d nodes zeroed",
                    sub_query, author_filter, zeroed_a,
                )
        reflected: list[dict] = []
        # probe pins (PROBE_PIN_TOP, 2026-11-09): the top probe chunks'
        # sub-themes are kept unreflected and the Reflector judges only the
        # heaviest sub-themes
        pins, pin_files = ([], set())
        if PROBE_PIN_TOP > 0 and batch.chunk_probe:
            pins, pin_files = self._probe_pins(
                snap, probe_chunk, probe_child, PROBE_PIN_TOP)
        pool = self._reflection_pool(
            snap, masses, probe_child,
            add_probe_children=batch.probe_children and PROBE_PIN_TOP <= 0,
        )
        chosen = []
        if self.reflector is not None and pool:
            try:
                chosen = self.reflector.reflect_children(
                    sub_query, pool, concepts=snap.nodes
                ) or []
            except Exception as exc:  # noqa: BLE001
                logger.warning("child reflection failed: %s", exc)
        if not chosen:
            chosen = [c["concept_id"] for c in pool[:5]]
        extra = [c for c in pins if c not in chosen][: MAX_REFLECT - 1]
        chosen = chosen[: MAX_REFLECT - 1 - len(extra)] + extra
        # epsilon mass floor for chosen probe children with no walk mass:
        # 1/4 of the min positive mass — enough for the γ boost + aligned
        # file inheritance to surface them, never enough to outweigh
        # walked children
        pool_floor = min(
            (c["mass"] for c in pool if c["mass"] > 0), default=0.0
        )
        for cid in chosen:
            if cid in masses and masses[cid] > 0:
                masses[cid] *= (1.0 + gamma)
            elif (batch.probe_children or cid in pins) and cid in probe_child:
                masses[cid] = max(
                    masses.get(cid, 0.0), 0.25 * (pool_floor or 1e-6)
                )
                masses[cid] *= (1.0 + gamma)
            walk.boosted_children.append(cid)
            reflected.append(
                {
                    "concept_id": cid,
                    "concept": snap.nodes[cid].get("concept"),
                    "concept_de": snap.nodes[cid].get("concept_de"),
                    "parent_concept": snap.nodes[cid].get("parent_concept"),
                    "mass": masses[cid],
                    "theme_color": snap.nodes[cid].get("theme_color"),
                }
            )
        walk.file_scores = self.walker.files_from_masses(
            snap, masses, batch.beta,
            align=None if query_cos else self._member_align(),
            file_weight=query_cos,
        )
        walk.trajectory = self.walker._trajectory(
            snap, walk.seed_ids, masses, direction=direction
        )
        reflect_ms = round((time.perf_counter() - t_reflect) * 1000, 1)

        # ---- Stage 5: Reflector file selection ---- #
        # one call per finally selected (reflected) child over its
        # shortlisted member files — not every traversed node's set
        t_stage5 = time.perf_counter()
        reflected_ids = [r["concept_id"] for r in reflected]
        analysis, method = self.select_files(
            sub_query, reflected_ids, snap, walk.file_scores,
            probe_file if batch.chunk_probe else None,
            pinned_files=pin_files,
        )
        stage5_ms = round((time.perf_counter() - t_stage5) * 1000, 1)
        ranked = self._selected_ranking(walk, analysis, batch.top_k_files)
        logger.info(
            "TODO %r stage-5 (%s): %d of %d member files selected over "
            "%d children", sub_query, method, len(ranked),
            len(analysis), len(reflected_ids),
        )
        return GraphRetrievalResult(
            sub_query=sub_query,
            seeds=[
                {
                    "concept_id": cid,
                    "concept": snap.nodes[cid].get("concept"),
                    "concept_de": snap.nodes[cid].get("concept_de"),
                    "theme_color": snap.nodes[cid].get("theme_color"),
                }
                for cid in walk.seed_ids
            ],
            seed_nominations=llm_noms + (vec_noms or []) + (probe_noms or []),
            walk=walk,
            reflected_children=reflected,
            ranked_files=ranked,
            elapsed_ms=round((time.perf_counter() - t0) * 1000, 1),
            entangled=len(walk.seed_ids) > 1,
            file_analysis=analysis,
            decade_filter=dec,
            author_filter=list(author_filter),
            causal_direction=direction,
            probe_chunks=dict(probe_chunk),
            child_weights={c: round(float(w), 4) for c, w in
                           (child_cos or {}).items()},
            probe_pins=list(pins),
            phase_ms={
                "phase1_ms": phase1_ms,          # nominations + arbitration
                "walk_ms": walk_ms,               # local PPR
                "phase3_ms": round(reflect_ms + stage5_ms, 1),
                "reflect_ms": reflect_ms,
                "stage5_ms": stage5_ms,
            },
        )

    def retrieve_batch(
        self,
        sub_queries: list[str],
        top_k_files: int = 30,
        beta: float = 0.05,
        gamma: float = 1.0,
        llm_nomination: bool = True,
        person_names: list[str] | None = None,
        chunk_probe: bool = True,
        probe_children: bool = True,
        seed_trim: bool = True,
        causal_directions: list[str] | None = None,
    ) -> list[GraphRetrievalResult]:
        """Graph_Retriever results for all Orchestrator TODOs: each TODO's
        ``retrieve_todo`` chain in its own thread (no barrier between the
        TODOs' phases). The Orchestrator itself chains each TODO straight
        into its Layer 2 (``prepare_batch`` + ``retrieve_todo``); this
        wrapper serves callers that want the graph results alone."""
        import concurrent.futures as cf

        batch = self.prepare_batch(
            sub_queries, top_k_files=top_k_files, beta=beta, gamma=gamma,
            llm_nomination=llm_nomination, person_names=person_names,
            chunk_probe=chunk_probe, probe_children=probe_children,
            seed_trim=seed_trim, causal_directions=causal_directions,
        )
        n = len(sub_queries)
        if not n:
            return []
        with cf.ThreadPoolExecutor(max_workers=n) as ex:
            return list(ex.map(lambda i: self.retrieve_todo(batch, i),
                               range(n)))

    def _walk_masses(self, snap, seed_ids: list[str],
                     child_cos: dict[str, float],
                     query_cos: dict[str, float], direction: str
                     ) -> dict[str, float]:
        """Phase-2 walk of one TODO with the weights of ``GraphWalker.run``:
        HAS_SUBTHEME by the sub-themes' query relevance, RELATES_TO (v4) by
        the target parent's query relevance — the mean of its top member-file
        cosines (RELATED_WEIGHT_MODE=query). Before 2026-10-18 the batched
        path passed no parent relevance, so RELATES_TO fell back to the unit
        weight (Ontology_v4.md §18.7)."""
        related_relevance = (parent_file_relevance(snap, query_cos)
                             if query_cos and snap.related else None)
        return self.walker.ppr(seed_ids, child_cos, direction=direction,
                               related_relevance=related_relevance)

    # ------------------------------------------------------------------ #
    # Full retrieval flow (per sub-query)
    # ------------------------------------------------------------------ #
    def retrieve(
        self,
        sub_query: str,
        reflect_seeds: bool = True,
        reflect_children: bool = True,
        top_k_files: int = 30,
        beta: float = 0.05,
        gamma: float = 1.0,
        llm_nomination: bool = True,
        chunk_probe: bool = True,
        probe_children: bool = True,
        seed_trim: bool = True,
        causal_direction: str | None = None,
    ) -> GraphRetrievalResult:
        t0 = time.perf_counter()
        snap = self.store.snapshot()

        # -- Step 0: deterministic decade filter (no LLM) -- #
        dec = extract_decades(sub_query)
        decade_list = dec["decades"] if dec else None
        if dec:
            logger.info(
                "TODO %r time period → decades %s (%s: %r)",
                sub_query, dec["decades"], dec["source"], dec["raw"],
            )

        # -- nominations (LLM + vector + chunk-probe in parallel threads) -- #
        query_vec = None
        vec_noms: list[dict] | None = None
        import concurrent.futures as cf

        with cf.ThreadPoolExecutor(max_workers=3) as ex:
            f_vec = ex.submit(
                self.nominate_parents_vector, sub_query,
                decade_filter=decade_list,
            )
            f_llm = (
                ex.submit(
                    self.nominate_parents_llm, sub_query,
                    decade_filter=decade_list,
                )
                if llm_nomination
                else None
            )
            f_probe = (
                ex.submit(self.nominate_parents_chunk_probe, sub_query,
                          decade_filter=decade_list)
                if chunk_probe
                else None
            )
            vec_noms, query_vec, vec_scores = f_vec.result()
            llm_noms = f_llm.result() if f_llm else []
            probe_child_hits: dict[str, int] = {}
            probe_file_hits: dict[str, int] = {}
            probe_chunk_ranks: dict[str, int] = {}
            if f_probe:
                (probe_noms, probe_child_hits, probe_file_hits,
                 probe_chunk_ranks) = f_probe.result()
            else:
                probe_noms = []

        all_noms = llm_noms + (vec_noms or []) + (probe_noms or [])

        # -- Reflector arbitration into < 4 parent seeds -- #
        seeds = None
        try:
            if reflect_seeds and self.reflector is not None:
                seeds = self.reflector.arbitrate_seeds(
                    sub_query, llm_noms, vec_noms,
                    probe_nominations=probe_noms,
                    trim_low_confidence=seed_trim,
                    concepts=snap.nodes,
                    candidate_scores=self._seed_scores(
                        snap, vec_scores, probe_file_hits),
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning("seed arbitration failed: %s", exc)
        if not seeds:
            # deterministic fallback: consensus-first, then union, cap 3
            # (cap 2 when seed-trim is on — diluted seeds beat no seeds,
            # but low-confidence floods dilute the walk)
            order = self.reflector._consensus_order(
                [n["concept_id"] for n in llm_noms],
                [n["concept_id"] for n in (vec_noms or [])],
                [n["concept_id"] for n in (probe_noms or [])],
            ) if self.reflector else []
            cap = 2 if seed_trim else MAX_SEEDS
            seeds = (order or [
                n["concept_id"]
                for n in llm_noms + (vec_noms or []) + (probe_noms or [])
            ])[:cap]
        if not seeds and vec_noms:
            seeds = [v["concept_id"] for v in vec_noms[:MAX_SEEDS]]
        if not seeds:
            # nothing nominated: fall back to top-specificity parents? No —
            # return empty result; the Orchestrator notes the miss.
            return GraphRetrievalResult(
                sub_query=sub_query, seeds=[], seed_nominations=all_noms,
                walk=WalkResult({}, [], [], {}, "no_seeds", 0.0, []),
                reflected_children=[], ranked_files=[],
                elapsed_ms=round((time.perf_counter() - t0) * 1000, 1),
            )

        # -- query-driven weights (needs the query vector): file cosines
        #    for the inheritance, child relevance for HAS_SUBTHEME -- #
        query_cos: dict[str, float] = {}
        child_cos: dict[str, float] = {}
        try:
            if query_vec is not None:
                query_cos = query_file_cosines(query_vec)
                child_cos = self.child_weights(sub_query, query_vec, query_cos)
        except Exception as exc:  # noqa: BLE001
            logger.warning("child weight precompute failed: %s", exc)

        # -- single unified PPR walk -- #
        walk = self.walker.run(
            seed_ids=seeds,
            child_cosine=child_cos,
            reflection_boost=gamma,
            reflected_children=None,   # reflection happens after the walk
            beta=beta,
            direction=causal_direction,
            file_weight=query_cos,
        )

        # -- deterministic decade gate on the traversal (Step 0, post-walk):
        #    non-matching nodes lose ALL mass → cannot be reflected, cannot
        #    inherit files. Seeds were already gated pre-nomination; this
        #    catches causal-neighbor expansion. -- #
        if decade_list:
            self._decade_gate_masses(snap, walk.node_mass, decade_list,
                                     sub_query)

        # -- Reflector child reflection (< 10) + ANALYTIC boost -- #
        # (children are pure sinks — the γ boost is O(k) arithmetic on the
        #  walk masses; NO second walk, per B.5's verified evidence)
        reflected: list[dict] = []
        if reflect_children:
            pool = self._reflection_pool(
                snap, walk.node_mass, probe_child_hits,
                add_probe_children=probe_children,
            )
            chosen = None
            if self.reflector is not None and pool:
                chosen = self.reflector.reflect_children(
                    sub_query, pool, concepts=snap.nodes
                )
            if not chosen:
                chosen = [c["concept_id"] for c in pool[:5]]
            chosen = chosen[: MAX_REFLECT - 1]
            pool_floor = min(
                (c["mass"] for c in pool if c["mass"] > 0), default=0.0
            )
            for cid in chosen:
                if cid in walk.node_mass and walk.node_mass[cid] > 0:
                    walk.node_mass[cid] *= (1.0 + gamma)
                elif probe_children and cid in probe_child_hits:
                    walk.node_mass[cid] = max(
                        walk.node_mass.get(cid, 0.0),
                        0.25 * (pool_floor or 1e-6),
                    )
                    walk.node_mass[cid] *= (1.0 + gamma)
                walk.boosted_children.append(cid)
                reflected.append(
                    {
                        "concept_id": cid,
                        "concept": snap.nodes[cid].get("concept"),
                        "concept_de": snap.nodes[cid].get("concept_de"),
                        "parent_concept": snap.nodes[cid].get("parent_concept"),
                        "mass": walk.node_mass.get(cid, 0.0),
                        "theme_color": snap.nodes[cid].get("theme_color"),
                    }
                )
            # recompute file scores with the boosted masses (cheap, local)
            walk.file_scores = self.walker.files_from_masses(
                snap, walk.node_mass, beta,
                align=None if query_cos else self._member_align(),
                file_weight=query_cos,
            )

        # -- Stage 5: the Reflector selects the FINALLY SELECTED (reflected)
        #    children's shortlisted files, one call per child — not every
        #    traversed node's member set -- #
        reflected_ids = [r["concept_id"] for r in reflected]
        analysis, _method = self.select_files(
            sub_query, reflected_ids, snap, walk.file_scores,
            probe_file_hits if chunk_probe else None,
        )
        ranked = self._selected_ranking(walk, analysis, top_k_files)

        # -- file ranking w/ provenance -- #
        entangled = len(seeds) > 1 or any(
            len(walk.node_mass) > len(seeds) + 6 for _ in [0]
        )

        return GraphRetrievalResult(
            sub_query=sub_query,
            seeds=[
                {
                    "concept_id": cid,
                    "concept": snap.nodes[cid].get("concept"),
                    "concept_de": snap.nodes[cid].get("concept_de"),
                    "theme_color": snap.nodes[cid].get("theme_color"),
                }
                for cid in seeds
            ],
            seed_nominations=all_noms,
            walk=walk,
            reflected_children=reflected,
            ranked_files=ranked,
            elapsed_ms=round((time.perf_counter() - t0) * 1000, 1),
            entangled=entangled,
            file_analysis=analysis,
            decade_filter=dec,
            causal_direction=causal_direction or "none",
            probe_chunks=dict(probe_chunk_ranks),
            child_weights={c: round(float(w), 4) for c, w in
                           (child_cos or {}).items()},
        )

    # ------------------------------------------------------------------ #
    def _file_entry(self, snap, walk: WalkResult, fp: str) -> dict:
        """One ranked file with its walk score and dominant node."""
        # dominant contributing node = the one with the most walk mass
        best_node, best_m = None, -1.0
        for cid in snap.file_to_nodes.get(fp, []):
            m = walk.node_mass.get(cid, 0.0)
            if m > best_m:
                best_m, best_node = m, cid
        node = snap.nodes.get(best_node) or {}
        return {
            "filepath": fp,
            "graph_score": walk.file_scores.get(fp, 0.0),
            "dominant_concept": node.get("concept"),
            "dominant_concept_id": best_node,
            "theme_color": node.get("theme_color"),
            "year_min": node.get("year_min"),
            "year_max": node.get("year_max"),
            "nli_entailment_rate": node.get("nli_entailment_rate"),
        }

    def _rank_files(self, walk: WalkResult, top_k: int) -> list[dict]:
        snap = self.store.snapshot()
        ranked = sorted(
            walk.file_scores.items(), key=lambda kv: (-kv[1], kv[0])
        )[:top_k]
        return [self._file_entry(snap, walk, fp) for fp, _ in ranked]

    # ------------------------------------------------------------------ #
    # Stage-5 application (2026-10-10): the graph lane's files ARE the
    # Reflector's picks, ordered by walk score (mass × cos(q, f)); judged
    # files it did not pick are dropped. Only when no child was judged
    # (no reflected children) does the walk's own top-k stand.
    # ------------------------------------------------------------------ #
    @staticmethod
    def _order_selected(
        selection: dict[str, dict], file_scores: dict[str, float]
    ) -> list[str]:
        chosen = [fp for fp, s in selection.items() if s.get("selected")]
        return sorted(chosen, key=lambda fp: (-file_scores.get(fp, 0.0), fp))

    def _selected_ranking(
        self, walk: WalkResult, selection: dict[str, dict], top_k: int
    ) -> list[dict]:
        if not selection:
            return self._rank_files(walk, top_k)
        snap = self.store.snapshot()
        out = []
        for fp in self._order_selected(selection, walk.file_scores):
            s = selection[fp]
            e = self._file_entry(snap, walk, fp)
            e.update(selected=True, selected_by=s["child"],
                     selection_rank=s["rank"],
                     relevance_reason=s["reason"],
                     analysis_source=s["source"])
            out.append(e)
        return out

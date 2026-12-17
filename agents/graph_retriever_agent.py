"""Graph Retriever agent.

For each sub-question it filters the themes by time and author, nominates
seed themes (LLM, vectors and a chunk probe), walks the ontology graph, lets
the Reflector pick sub-themes and files, and returns the candidate files.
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

# Sub-theme edge weights: files (default) = relevance of the
# child's files, definition = cos(query, child definition)
CHILD_WEIGHT_SOURCE = os.getenv("CHILD_WEIGHT_SOURCE", "files").lower()

# --------------------------------------------------------------------------- #
# Concept vectors: the German dense_de vector by default. The mixed dense
# vector is only used for a concept if it scores clearly better (margin).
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
    """Score all concepts of one level against the query vector."""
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
# Reflection pool: the heaviest children by walk
# mass plus the children the chunk probe hit most
CHILD_REFLECT_POOL = 8   # heaviest children by walk mass
CHUNK_PROBE_K = 20      # chunk-probe nominator: top chunks probed per TODO
CHUNK_PROBE_ENABLED = True  # eval scripts can turn this off
PROBE_CHILD_POOL = 5     # + most chunk-probe-hit children beyond those
# files shown per kept child: top files by
# walk score plus top files by probe hits
FILE_SCORE_SLOTS = 5
FILE_PROBE_SLOTS = 5
# Probe pins: sub-themes that hold the probe's top chunks are kept without
# reflection and their files are picked directly. 0 turns this off.
PROBE_PIN_TOP = int(os.getenv("PROBE_PIN_TOP", "3"))
# Only names that match the author or person list of some
# node are used as filters. 0 = every extracted name filters.
AUTHOR_FILTER_POSITIVE = os.getenv("AUTHOR_FILTER_POSITIVE", "1").strip() \
    .lower() in ("1", "true", "on", "yes")

# ---------------------------------------------------------------------------
# Decade filter: read the time period of the query
# with regex (no LLM) and use it to filter the graph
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


# open ranges: "bis/vor <year>" goes back to the corpus start,
# "seit/ab/nach <year>" only looks AFTER_YEAR_WINDOW years ahead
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
    """Regex for a range endpoint: a year or a named period."""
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
    """Parse the time period of a query into decade buckets.

    Returns None if the query has no time period, else
    {"decades": [...], "source": ..., "raw": ...}.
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

    # named periods (whole words, longest first)
    for name, (y0, y1) in sorted(
        _GERMAN_PERIODS.items(), key=lambda kv: -len(kv[0])
    ):
        for m in list(re.finditer(r"(?<!\w)" + re.escape(name), w)):
            take(m, "period_word", y0, y1)

    # single years, "um <year>" means +/- 5 years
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
        return True   # no filter, everything matches
    if not node_decades:
        return False  # a node without temporal coverage never matches
    nd = {int(d) for d in node_decades}
    return any(d in nd for d in query_decades)


# ---------------------------------------------------------------------------
# Author filter: person names from the query (found by the
# Orchestrator's LLM) are matched against the authors of each node
# ---------------------------------------------------------------------------
_AUTHOR_NAME_MIN = 4  # last-name cores shorter than this are too ambiguous


def _author_tokens(author: str) -> set[str]:
    """Split one author entry into normalized tokens.

    Drops prefixes like "von" or "Graf", folds umlauts and splits hyphens.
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
    """Return the matching core of a name: the
    last name, or the longest usable token."""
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
    """Check the top_authors and persons of a node against the query names."""
    node = node or {}
    if _author_matches(node.get("top_authors"), query_names):
        return True
    persons = node.get("persons")
    return bool(persons) and _author_matches(persons, query_names)


def _family_author_match(snap, parent_cid: str, query_names: list[str]) -> bool:
    """True if a parent or any of its
    children mentions one of the query names."""
    if _node_author_match(snap.nodes.get(parent_cid), query_names):
        return True
    for cid, node in snap.nodes.items():
        if node.get("parent_concept") == parent_cid and _node_author_match(
            node, query_names
        ):
            return True
    return False


def _author_matches(node_top_authors, query_names: list[str]) -> bool:
    """True if any author entry matches any query name.

    Matching is prefix based in both directions.
    Nodes without authors always match.
    """
    if not query_names:
        return True   # no filter, everything matches
    cores = {c for c in (_name_core(n) for n in query_names) if c}
    if not cores:
        return True   # no usable name, keep everything
    if not node_top_authors:
        return True   # no author data, keep the node
    for author in node_top_authors:
        for t in _author_tokens(author):
            if len(t) < _AUTHOR_NAME_MIN:
                continue
            for c in cores:
                if t.startswith(c) or c.startswith(t):
                    return True
    return False


def _positive_author_names(snap, query_names: list[str]) -> list[str]:
    """Return the query names that match at least one node with author data.

    A name that no node knows would otherwise filter out almost everything.
    """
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
    # Stage 5 results: filepath -> {relevance, reason}
    file_analysis: dict[str, dict] = field(default_factory=dict)
    # decade filter used for this TODO, or None
    decade_filter: dict | None = None
    # person names used as a filter ([] = none)
    author_filter: list[str] = field(default_factory=list)
    # time spent in each phase (ms)
    phase_ms: dict = field(default_factory=dict)
    # causal intent of the TODO, sets the walk direction
    causal_direction: str = "none"
    # chunk probe hits: "<ID>#<chunk_index>" -> rank (1 = best)
    probe_chunks: dict[str, int] = field(default_factory=dict)
    # sub-theme edge weights used by the walk
    child_weights: dict[str, float] = field(default_factory=dict)
    # sub-themes kept because they hold a top probe chunk
    probe_pins: list[str] = field(default_factory=list)


@dataclass
class GraphBatch:
    """Shared setup for all TODOs of one question (read only)."""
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
        """The parent catalog for the prompt, filtered by
        the decade and author filters if they are set."""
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
    # Stage 0: decade filter (no LLM)
    # ------------------------------------------------------------------ #
    @staticmethod
    def extract_decade_filter(sub_query: str) -> list[int] | None:
        """Query time period -> decade buckets (None = no period)."""
        parsed = extract_decades(sub_query)
        return parsed["decades"] if parsed else None

    # ------------------------------------------------------------------ #
    # Stage 1.1: LLM nomination
    # ------------------------------------------------------------------ #
    def nominate_parents_llm(
        self, sub_query: str, decade_filter: list[int] | None = None,
        author_filter: list[str] | None = None,
    ) -> list[dict]:
        llm = get_llm()
        catalog = self.catalog(decade_filter, author_filter)
        if not catalog:
            # if the filters remove every parent, use the full catalog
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
    # Stage 1.2: vector nomination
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
        # score all 66 parents, best first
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
        # also return every parent's score for the Reflector
        return out, query_vec, dict(scores)

    # ------------------------------------------------------------------ #
    # Stage 1.3b: child weights for the walk
    # ------------------------------------------------------------------ #
    def child_weights(
        self, sub_query: str, query_vec, query_cos: dict[str, float]
    ) -> dict[str, float]:
        """Sub-theme edge weights for one sub-query
        (file relevance or definition cosine)."""
        if CHILD_WEIGHT_SOURCE == "files" and query_cos:
            return child_file_relevance(self.store.snapshot(), query_cos)
        if query_vec is None:
            return {}
        return self.child_cosines(sub_query, query_vec)

    def child_cosines(self, sub_query: str, query_vec) -> dict[str, float]:
        """Return cos(query, child text) for every child."""
        scores = concept_scores(query_vec, "child")
        n_het = sum(1 for v in scores.vector_used.values() if v == "dense")
        if n_het:
            logger.info("child cosines: %d/%d children scored on the "
                        "heterogeneous vector (EN more relevant)",
                        n_het, len(scores))
        return scores

    # ------------------------------------------------------------------ #
    # Member alignment cache (see graph_walk.member_alignment)
    # ------------------------------------------------------------------ #
    @staticmethod
    def _member_align() -> dict[tuple[str, str], float]:
        from agents.graph_walk import member_alignment

        return member_alignment()

    # ------------------------------------------------------------------ #
    # Stage 1.4: chunk probe nomination.
    # Search the Layer-2 chunks and map the files of the
    # top chunks back to their themes. This helps for
    # questions about names, places and other details.
    # ------------------------------------------------------------------ #
    def nominate_parents_chunk_probe(
        self, sub_query: str, top_k: int = CHUNK_PROBE_K,
        decade_filter: list[int] | None = None,
        author_filter: list[str] | None = None,
    ) -> tuple[list[dict], dict[str, int], dict[str, int], dict[str, int]]:
        """Search the chunks and return (parent
        nominations, child hits, file hits, chunk ranks).

        Uses the same decade and author filters as the other nominators.
        """
        try:
            import os

            from agents.llm import get_raw_dense_embedder, get_raw_sparse_embedder
            from retrieval.layer2_retriever import Layer2Retriever, decade_filter as year_filter

            # use the shared embedders, one copy
            # per thread would run out of memory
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
        """Per parent: the vector score and the
        number of top probe chunks in its works."""
        hits = probe_file_hits or {}
        return {
            pid: {"vector_score": (vector_scores or {}).get(pid),
                  "probe_hits": sum(hits.get(fp, 0) for fp in
                                    snap.node_to_files.get(pid, []))}
            for pid in snap.parents
        }

    # ------------------------------------------------------------------ #
    # Child reflection pool
    # ------------------------------------------------------------------ #
    @staticmethod
    def _reflection_pool(
        snap, masses: dict[str, float],
        probe_child_hits: dict[str, int] | None = None,
        add_probe_children: bool = True,
    ) -> list[dict]:
        """Return the children shown to the Reflector, heaviest first.

        The heaviest children by walk mass, plus
        the children with the most probe hits.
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
        """Return the sub-themes and files of the probe's top chunks.

        These sub-themes are kept without reflection
        and their files are picked directly.
        """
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
    # Stage 5: the Reflector picks the files of each kept child
    # ------------------------------------------------------------------ #
    _CARD_CACHE: dict[str, dict] = {}
    _CARD_CACHE_LOCK = __import__("threading").Lock()

    @staticmethod
    def file_card(filepath: str) -> dict:
        """Read the header of a corpus file (cached):
        title, author, year, category and description."""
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
        """Return the files of a kept child that the Reflector sees.

        Top files by walk score plus other files hit by the probe, at most 10.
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
        """Stage 5: the Reflector picks the files of each kept child.

        One call per child with its shortlist. At
        most FILE_SELECT_MAX files are picked.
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
                    # files in path order, each with
                    # its walk score and probe hits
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
            # children in reflection order; if two
            # children pick a file, the first one wins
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
    # Step 0 helper: remove the walk mass of nodes outside the decade filter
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
        """Apply the decade filter to the walk masses.

        Skipped if it would remove every mass.
        """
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
    # Step 0 helper: remove the walk mass of nodes that fail the author filter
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
            # children match on their own authors,
            # parents also through their children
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
        """Shared setup for all TODOs of a question.

        Loads the graph and finds the decades of each TODO, the
        author filter and the causal direction. No LLM calls.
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
        """Run the whole Graph Retriever chain for TODO i.

        Phase 1: nominate seed themes. Phase 2: walk the graph. Phase 3:
        filter, reflect on children and boost. Stage 5: pick the files.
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
        # cos(query, file description): file weights and sub-theme weights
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
                # chunk probe nominator, helps for
                # TODOs that name people or places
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

        # ---------- Phase 2: graph walk ----------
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

        # ---------- Phase 3: filters, child reflection and boost ----------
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
            # if the author filter would remove
            # every mass, skip it for this TODO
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
        # probe pins: keep the top probe
        # sub-themes, the Reflector judges the rest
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
        # small mass floor for probe children that the walk did not reach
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

        # ---------- Stage 5: the Reflector picks the files ----------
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
        """Run retrieve_todo for every TODO, each in its own thread."""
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
        """Run the Phase 2 walk for one TODO with query based edge weights."""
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

        # nominations: LLM, vector and chunk probe in parallel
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
            # fallback: consensus first, then the
            # rest, at most 3 seeds (2 with seed trim)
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
            # nothing nominated: return an empty result
            return GraphRetrievalResult(
                sub_query=sub_query, seeds=[], seed_nominations=all_noms,
                walk=WalkResult({}, [], [], {}, "no_seeds", 0.0, []),
                reflected_children=[], ranked_files=[],
                elapsed_ms=round((time.perf_counter() - t0) * 1000, 1),
            )

        # query weights: file cosines and child relevance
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

        # decade filter after the walk: nodes
        # outside the decades lose their mass
        if decade_list:
            self._decade_gate_masses(snap, walk.node_mass, decade_list,
                                     sub_query)

        # child reflection, then boost the chosen children (no second walk)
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

        # Stage 5: the Reflector picks the files of the reflected children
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
    # Stage 5 result: the graph files are the
    # Reflector's picks, sorted by walk score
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

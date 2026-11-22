"""Stage 9: metadata aggregation (``aggregate_metadata.py`` rewrite).

Joins the v2 description meta by ``point_id`` and folds every cluster's member
evidence into a single :MetaTheme node property bag. **Every value is an
Aura-legal primitive or array of primitives — no maps survive** (histograms are
stored as parallel ``*_counts`` arrays, not dicts).

Design points:
  * parent/category histograms are parallel arrays (``source_parents`` +
    ``parent_counts``), not maps (Aura-legal);
  * years come from the **structured** ``year`` field (header-parsed at
    ingestion), not a prose regex;
  * ``representative_titles`` are the **real** ``title`` values of the k
    representative members;
  * adds German labels, ``parent_theme``, Stage 7 NLI quality scores, author and
    series rollups, decade histograms, and a PROV-style provenance block.

Input:  ``out/merged_concepts.json`` (Stage 8), ``cache/description_v2``
Output: ``out/meta_theme_nodes.json``
"""

from __future__ import annotations

import argparse
import logging
import math
import re
from collections import Counter
from datetime import datetime, timezone

from .common import EMBED_MODEL, index_by_point_id, load_cache, read_json, write_json

logger = logging.getLogger("aggregate_metadata")

STORE_CENTROID = False          # 1024 floats/node — off by default (Aura Free)
REP_K = 8
TITLE_TERMS_K = 20
TOPICS_NORMALIZED_K = 40
TOP_AUTHORS_K = 10
LABEL_MODEL = "deepseek-ai/DeepSeek-V4-Flash-0731"
NLI_MODEL = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
CLUSTER_METHOD = "whitened_cosine_agglomerative+split"
PIPELINE_VERSION = "2.0"
_YEAR_FALLBACK_RE = re.compile(r"\b(1[4-9]\d{2}|20\d{2})\b")
_STOP = {"und", "der", "die", "das", "von", "des", "im", "in", "zu", "mit",
         "für", "auf", "den", "dem", "eine", "einer", "sowie", "auch"}


def _slug(text: str) -> str:
    s = text.lower()
    s = s.replace("ä", "ae").replace("ö", "oe").replace("ü", "ue").replace("ß", "ss")
    s = re.sub(r"[^a-z0-9]+", "-", s).strip("-")
    return s or "concept"


def _parallel(counter: Counter, top: int | None = None):
    """Deterministic parallel arrays: count desc, then key asc."""
    items = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))
    if top is not None:
        items = items[:top]
    return [k for k, _ in items], [c for _, c in items]


def _entropy(counter: Counter) -> float:
    total = sum(counter.values())
    if total == 0 or len(counter) <= 1:
        return 0.0
    h = -sum((c / total) * math.log2(c / total) for c in counter.values() if c > 0)
    return round(h, 4)


def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[A-Za-zÄÖÜäöüß]{4,}", text.lower())
            if t not in _STOP]


def _title_terms(titles: list[str], topics: list[str]) -> list[str]:
    counter: Counter[str] = Counter()
    for t in titles:
        counter.update(_tokens(t))
    for tp in topics:
        counter.update(_tokens(tp))
    return [w for w, _ in counter.most_common(TITLE_TERMS_K)]


def _topics_normalized(topics: list[str]) -> list[str]:
    counter: Counter[str] = Counter()
    for tp in topics:
        for part in tp.split(","):
            part = part.strip().casefold()
            if part:
                counter[part] += 1
    return [k for k, _ in counter.most_common(TOPICS_NORMALIZED_K)]


def _year(row: dict) -> int | None:
    y = row.get("year")
    if isinstance(y, int):
        return y
    if isinstance(y, str) and y.strip().isdigit():
        return int(y.strip())
    m = _YEAR_FALLBACK_RE.search(row.get("filepath", ""))
    return int(m.group(1)) if m else None


def run() -> list[dict]:
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    merged = read_json("merged_concepts.json")
    concepts = merged["concepts"]
    desc = load_cache("description_v2")
    d_idx = index_by_point_id(desc)

    seen_slugs: set[str] = set()
    nodes: list[dict] = []
    for cand in concepts:
        pids = cand["member_point_ids"]
        rows = [desc.rows[d_idx[p]] for p in pids if p in d_idx]

        parents = Counter(r["parent"] for r in rows)
        categories = Counter(r["category"] for r in rows)
        authors = Counter(r["author"] for r in rows if r.get("author"))
        series = Counter(r["series_id"] for r in rows if r.get("series_id"))
        filepaths = [r["filepath"] for r in rows]
        titles = [r["title"] for r in rows if r.get("title")]
        topics = [r["topics"] for r in rows if r.get("topics")]
        years = [y for y in (_year(r) for r in rows) if y is not None]
        decades = Counter((y // 10) * 10 for y in years)

        rep_pids = cand.get("representative_point_ids", [])[:REP_K]
        rep_rows = [desc.rows[d_idx[p]] for p in rep_pids if p in d_idx]
        rep_titles = [r["title"] for r in rep_rows if r.get("title")]
        rep_topics = [r["topics"] for r in rep_rows if r.get("topics")]
        rep_snippets = [(r.get("description") or r.get("text") or "")[:300]
                        for r in rep_rows]

        dom_series, dom_share = "", 0.0
        if series:
            name, cnt = series.most_common(1)[0]
            dom_series, dom_share = name, round(cnt / len(rows), 4) if rows else 0.0

        slug = _slug(cand["concept"])
        concept_id = slug if slug not in seen_slugs else f"{slug}-{cand['cluster_id']}"
        seen_slugs.add(concept_id)

        parent_keys, parent_counts = _parallel(parents)
        cat_keys, cat_counts = _parallel(categories)
        author_keys, author_counts = _parallel(authors, TOP_AUTHORS_K)
        decade_keys, decade_counts = _parallel(decades)

        node = {
            "concept_id": concept_id,
            "cluster_id": cand["cluster_id"],
            "concept": cand["concept"],
            "definition": cand.get("definition", ""),
            "alternatives": cand.get("alternatives", []),
            "concept_de": cand.get("concept_de", ""),
            "alternatives_de": cand.get("alternatives_de", []),
            "parent_theme": cand.get("parent_theme", ""),
            "status": cand.get("status", ""),
            "coherence": round(cand.get("coherence_mean", 0.0), 4),
            "coherence_min": round(cand.get("coherence_min", 0.0), 4),
            "subsumption_mean": round(cand.get("subsumption_mean", 0.0), 4),
            "subsumption_min": round(cand.get("subsumption_min", 0.0), 4),
            "nli_entailment_rate": round(cand.get("nli_entailment_rate", 0.0), 4),
            "nli_min_prob": round(cand.get("nli_min_prob", 0.0), 4),
            "member_count": cand.get("member_count", len(pids)),
            "member_point_ids": pids,
            "member_filepaths": filepaths,
            "excluded_point_ids": cand.get("excluded_point_ids", []),
            "source_parents": parent_keys,
            "parent_counts": parent_counts,
            "source_categories": cat_keys,
            "category_counts": cat_counts,
            "cross_domain": len(parents) > 1 or len(categories) > 1,
            "domain_entropy": _entropy(parents),
            "top_authors": author_keys,
            "top_author_counts": author_counts,
            "distinct_authors": len(authors),
            "n_series": len(series),
            "dominant_series": dom_series,
            "dominant_series_share": dom_share,
            "year_coverage": round(len(years) / len(rows), 4) if rows else 0.0,
            "decades": decade_keys,
            "decade_counts": decade_counts,
            "top_keyphrases": cand.get("top_keyphrases", []),
            "title_terms": _title_terms(titles, topics),
            "topics_normalized": _topics_normalized(topics),
            "representative_titles": rep_titles[:REP_K],
            "representative_topics": rep_topics[:REP_K],
            "representative_snippets": rep_snippets[:REP_K],
            "merged_cluster_ids": cand.get("merged_cluster_ids", [cand["cluster_id"]]),
        }
        if years:
            node["year_min"] = min(years)
            node["year_max"] = max(years)
        if STORE_CENTROID and cand.get("centroid") is not None:
            node["centroid"] = cand["centroid"]
        nodes.append(node)

    provenance = {
        "corpus_hash": merged.get("corpus_hash", ""),
        "embedding_variant": "description_v2",
        "embed_model": EMBED_MODEL,
        "cluster_method": CLUSTER_METHOD,
        "label_model": LABEL_MODEL,
        "nli_model": NLI_MODEL,
        "pipeline_version": PIPELINE_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    payload = {"provenance": provenance, "nodes": nodes}
    path = write_json("meta_theme_nodes.json", payload)
    logger.info("Wrote %s (%d nodes)", path, len(nodes))
    return nodes


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()


if __name__ == "__main__":
    main()

"""Step 4: aggregate member metadata into :MetaTheme node property bags.

Joins the description and topics caches by ``point_id`` and rolls each cluster's
members up into a single property bag for the meta-theme node: provenance
(categories, parents, cross-domain flag), title/keyword terms from the topics
cache, representative titles/snippets, and the subsumption/coherence stats.

Assigns a stable ``concept_id`` (slug of the concept, disambiguated by cluster
id on collision) used as the node MERGE key.

Output: ``out/meta_theme_nodes.json``.
"""

from __future__ import annotations

import argparse
import logging
import re
from collections import Counter

from .common import index_by_point_id, load_cache, read_json, write_json

logger = logging.getLogger("aggregate_metadata")

STORE_CENTROID = False       # 1024 floats/node — off by default (Aura Free)
REP_TITLES_K = 8
TITLE_TERMS_K = 15
_YEAR_RE = re.compile(r"\b(1[4-9]\d{2}|20\d{2})\b")
_STOP = {"und", "der", "die", "das", "von", "des", "im", "in", "zu", "mit"}


def _slug(text: str) -> str:
    s = text.lower()
    s = s.replace("ä", "ae").replace("ö", "oe").replace("ü", "ue").replace("ß", "ss")
    s = re.sub(r"[^a-z0-9]+", "-", s).strip("-")
    return s or "concept"


def _title_terms(titles: list[str]) -> list[str]:
    counter: Counter[str] = Counter()
    for t in titles:
        for tok in re.findall(r"[A-Za-zÄÖÜäöüß]{4,}", t.lower()):
            if tok not in _STOP:
                counter[tok] += 1
    return [w for w, _ in counter.most_common(TITLE_TERMS_K)]


def _years(texts: list[str]) -> list[int]:
    out: list[int] = []
    for t in texts:
        out.extend(int(y) for y in _YEAR_RE.findall(t))
    return out


def run() -> list[dict]:
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    labeled = read_json("labeled_concepts.json")["concepts"]
    desc = load_cache("description")
    topics = load_cache("topics")
    d_idx = index_by_point_id(desc)
    t_idx = index_by_point_id(topics)

    seen_slugs: set[str] = set()
    nodes: list[dict] = []
    for cand in labeled:
        pids = cand["member_point_ids"]
        d_rows = [desc.rows[d_idx[p]] for p in pids if p in d_idx]
        t_rows = [topics.rows[t_idx[p]] for p in pids if p in t_idx]

        parents = Counter(r["parent"] for r in d_rows)
        categories = Counter(r["category"] for r in d_rows)
        filepaths = [r["filepath"] for r in d_rows]

        # Representative titles come from the topics cache for the representative
        # members (falls back to any topics text if a rep lacks topics).
        rep_pids = cand["representative_point_ids"]
        rep_titles = [topics.rows[t_idx[p]]["text"][:200] for p in rep_pids if p in t_idx]
        all_titles = [r["text"] for r in t_rows]
        years = _years([r["text"] for r in d_rows] + all_titles)

        slug = _slug(cand["concept"])
        concept_id = slug if slug not in seen_slugs else f"{slug}-{cand['cluster_id']}"
        seen_slugs.add(concept_id)

        node = {
            "concept_id": concept_id,
            "cluster_id": cand["cluster_id"],
            "concept": cand["concept"],
            "definition": cand.get("definition", ""),
            "alternatives": cand.get("alternatives", []),
            "coherence": round(cand["coherence_mean"], 4),
            "subsumption_mean": round(cand.get("subsumption_mean", 0.0), 4),
            "subsumption_min": round(cand.get("subsumption_min", 0.0), 4),
            "member_count": cand["member_count"],
            "member_point_ids": pids,
            "member_filepaths": filepaths,
            "source_parents": sorted(parents),
            "source_categories": sorted(categories),
            "parent_histogram": dict(parents),
            "category_histogram": dict(categories),
            "cross_domain": len(parents) > 1,
            "top_keyphrases": cand.get("top_keyphrases", []),
            "title_terms": _title_terms(all_titles),
            "representative_titles": rep_titles[:REP_TITLES_K],
            "representative_snippets": cand.get("representative_snippets", [])[:REP_TITLES_K],
        }
        if years:
            node["year_min"] = min(years)
            node["year_max"] = max(years)
        if STORE_CENTROID:
            node["centroid"] = cand["centroid"]
        nodes.append(node)
        logger.info("node %s: members=%d parents=%s cross_domain=%s",
                    concept_id, node["member_count"], node["source_parents"],
                    node["cross_domain"])

    path = write_json("meta_theme_nodes.json", {"nodes": nodes})
    logger.info("Wrote %s (%d nodes)", path, len(nodes))
    return nodes


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()


if __name__ == "__main__":
    main()

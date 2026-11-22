"""Graph-only retriever: Neo4j ``:MetaTheme`` ontology as the sole retrieval
signal (temporary test case for Ingestion-and-Retrieval.md Part B, with every
agentic step replaced by its deterministic fallback).

Pipeline (all deterministic, no LLM, no Qdrant):

  1. Seeding — lexical token/phrase matching of the query against the node
     text facets (``concept``, ``alternatives``, ``concept_de``,
     ``alternatives_de``, ``top_keyphrases``, ``title_terms``,
     ``topics_normalized``, ``definition``). Stand-in for B.4 seeding.
  2. Traversal — spreading activation over the causal DAG (<= 2 hops, edge
     weight = ``agreement_score``, per-hop decay): the B.5 "weighted
     concept-overlap (no GDS)" fallback.
  3. File ranking — every reached node distributes its mass to its
     ``member_filepaths`` (each file inherits its cluster's mass).

Stops at the ranked file list; no chunk retrieval and no answer generation.
"""

from __future__ import annotations

import math
import re
import sys
import time
from functools import lru_cache
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

MAX_HOPS = 2
DECAY = 0.5
SEED_TOP_K = 5
SEED_MIN_SCORE = 0.2

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)
_HDR_RE = re.compile(r"^##?\s*(Title|Author_Name|Year|Category|Topics):\s*(.*)$")

_STOPWORDS = {
    "the", "a", "an", "of", "and", "or", "in", "on", "at", "to", "for",
    "with", "by", "from", "is", "are", "was", "were", "be", "been", "how",
    "what", "which", "who", "when", "where", "why", "did", "do", "does",
    "have", "has", "had", "will", "would", "can", "could", "should", "this",
    "that", "these", "those", "it", "its", "as", "but", "not", "no", "than",
    "then", "more", "most", "some", "any", "all", "into", "about", "between",
    "during", "their", "there", "here", "they", "them", "he", "she", "his",
    "her", "him", "we", "you", "your", "our", "me", "my", "us",
    "der", "die", "das", "und", "oder", "in", "von", "zu", "mit", "auf",
    "für", "fuer", "ist", "sind", "war", "waren", "wie", "was", "welche",
    "welcher", "welches", "den", "dem", "des", "ein", "eine", "einer",
    "einem", "einen", "sich", "auch", "als", "aber", "bei", "aus", "nach",
    "über", "ueber", "unter", "vor", "durch", "um", "im", "am", "zum",
    "zur", "hat", "hatte", "hatten", "wurde", "wurden", "wird", "werden",
    "kann", "können", "koennen", "soll", "sollte", "will", "wollte", "wenn",
    "dass", "daß", "nicht", "kein", "keine", "mehr", "sehr", "nur", "dann",
    "noch", "schon", "hier", "dort", "heute", "damals", "es", "er", "sie",
    "ihr", "ihre", "sein", "seine", "wir", "man", "alle", "alles", "etwas",
    "andere", "anderen", "bis", "gegen", "ohne", "zwischen", "während",
    "waehrend", "weil", "obwohl", "sondern", "nämlich", "naemlich", "welchen",
    "welchem", "dieser", "diese", "dieses", "jenen", "jede", "jeder", "jedes",
    "rolle", "spielen", "spielt", "thema", "bezug", "hin", "blick", "sowie",
    "zurück", "zurueck", "worden", "sein", "beim", "vom", "ins", "ans",
}


def _tokens(text: str) -> set[str]:
    if not text:
        return set()
    return {t for t in _TOKEN_RE.findall(text.lower())
            if len(t) > 1 and t not in _STOPWORDS}


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


@lru_cache(maxsize=8192)
def file_header(rel_path: str) -> dict:
    meta = {"title": Path(rel_path).stem, "author": "", "year": "",
            "category": "", "topics": ""}
    path = REPO_ROOT / rel_path
    try:
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("### "):
                    break
                m = _HDR_RE.match(line.strip())
                if not m:
                    continue
                key = m.group(1).lower()
                if key == "author_name":
                    key = "author"
                meta[key] = m.group(2).strip()
    except OSError:
        pass
    return meta


class GraphRetriever:
    """Loads the :MetaTheme ontology from Neo4j Aura once, then answers
    queries fully in memory."""

    def __init__(self) -> None:
        from neo4j import GraphDatabase

        from visualization.concept_pipeline.common import load_neo4j_config

        cfg = load_neo4j_config()
        driver = GraphDatabase.driver(cfg.uri, auth=(cfg.user, cfg.password))
        try:
            with driver.session(database=cfg.database) as s:
                nodes = [dict(r["m"]) for r in s.run("MATCH (m:MetaTheme) RETURN m")]
                edges = [dict(r) for r in s.run(
                    "MATCH (a:MetaTheme)-[r]->(b:MetaTheme) "
                    "RETURN a.concept_id AS source, b.concept_id AS target, "
                    "type(r) AS relation, r.agreement_score AS weight")]
        finally:
            driver.close()

        self.nodes: dict[str, dict] = {n["concept_id"]: n for n in nodes}
        self.edges = edges
        self.adjacency: dict[str, list[tuple[str, str, float]]] = {}
        for e in edges:
            w = float(e.get("weight") or 0.6)
            self.adjacency.setdefault(e["source"], []).append(
                (e["target"], e["relation"], w))
            self.adjacency.setdefault(e["target"], []).append(
                (e["source"], e["relation"], w))

        self._label_text: dict[str, str] = {}
        self._label_tokens: dict[str, set[str]] = {}
        self._def_tokens: dict[str, set[str]] = {}
        for cid, n in self.nodes.items():
            parts = [n.get("concept") or "", n.get("concept_de") or ""]
            for key in ("alternatives", "alternatives_de", "top_keyphrases",
                        "title_terms", "topics_normalized"):
                parts.extend(n.get(key) or [])
            label_text = " | ".join(p for p in parts if p)
            self._label_text[cid] = _norm(label_text)
            self._label_tokens[cid] = _tokens(label_text)
            self._def_tokens[cid] = _tokens(n.get("definition") or "")

        all_files: set[str] = set()
        for n in nodes:
            all_files.update(n.get("member_filepaths") or [])
        self._total_files = max(len(all_files), 1)

    def _specificity(self, cid: str) -> float:
        member_count = max(int(self.nodes[cid].get("member_count") or 1), 1)
        return math.log(1.0 + self._total_files / member_count)

    def seed(self, query: str, top_k: int = SEED_TOP_K) -> list[dict]:
        q_tokens = _tokens(query)
        q_norm = _norm(query)
        if not q_tokens and not q_norm:
            return []
        denom = max(len(q_tokens), 1)
        scored: list[tuple[float, str]] = []
        for cid in self.nodes:
            label_tokens = self._label_tokens[cid]
            def_tokens = self._def_tokens[cid]
            exact = q_tokens & label_tokens
            score = float(len(exact))
            for t in q_tokens - exact:
                if len(t) >= 5 and any(
                        len(u) >= 5 and (u.startswith(t) or t.startswith(u))
                        for u in label_tokens):
                    score += 0.5
                elif t in def_tokens:
                    score += 0.25
            score /= denom
            if q_norm and len(q_norm) >= 4 and q_norm in self._label_text[cid]:
                score += 1.0
            if score >= SEED_MIN_SCORE:
                scored.append((score, cid))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [{"concept_id": cid,
                 "concept": self.nodes[cid].get("concept") or cid,
                 "score": round(s, 3)} for s, cid in scored[:top_k]]

    def retrieve(self, query: str, top_k_files: int = 20,
                 seed_top_k: int = SEED_TOP_K) -> dict:
        t0 = time.perf_counter()
        seeds = self.seed(query, top_k=seed_top_k)
        mass: dict[str, float] = {}
        for s in seeds:
            mass[s["concept_id"]] = s["score"] * self._specificity(s["concept_id"])
        frontier = dict(mass)
        for _ in range(MAX_HOPS):
            nxt: dict[str, float] = {}
            for cid, m in frontier.items():
                for nbr, _rel, w in self.adjacency.get(cid, []):
                    nxt[nbr] = nxt.get(nbr, 0.0) + m * w * DECAY
            if not nxt:
                break
            for cid, m in nxt.items():
                mass[cid] = mass.get(cid, 0.0) + m
            frontier = nxt

        file_scores: dict[str, float] = {}
        file_contribs: dict[str, list[tuple[str, float]]] = {}
        for cid, m in mass.items():
            node = self.nodes[cid]
            label = node.get("concept") or cid
            for fp in node.get("member_filepaths") or []:
                file_scores[fp] = file_scores.get(fp, 0.0) + m
                file_contribs.setdefault(fp, []).append((label, m))

        ranked = sorted(file_scores.items(),
                        key=lambda kv: (-kv[1], kv[0]))[:top_k_files]
        files = []
        for i, (fp, sc) in enumerate(ranked, 1):
            hdr = file_header(fp)
            contribs = sorted(file_contribs[fp], key=lambda x: -x[1])[:3]
            files.append({
                "rank": i,
                "score": round(sc, 3),
                "title": hdr["title"],
                "author": hdr["author"],
                "year": hdr["year"],
                "category": hdr["category"],
                "concepts": ", ".join(c for c, _ in contribs),
                "path": fp,
            })
        node_mass = sorted(((self.nodes[c].get("concept") or c, round(m, 3))
                            for c, m in mass.items()), key=lambda x: -x[1])
        return {
            "query": query,
            "seeds": seeds,
            "node_mass": node_mass,
            "files": files,
            "n_nodes_reached": len(mass),
            "n_files_scored": len(file_scores),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
        }


if __name__ == "__main__":
    import argparse
    import json

    p = argparse.ArgumentParser(description="graph-only retrieval smoke test")
    p.add_argument("query", nargs="+")
    p.add_argument("--top", type=int, default=10)
    args = p.parse_args()
    result = GraphRetriever().retrieve(" ".join(args.query), top_k_files=args.top)
    print(json.dumps(result, ensure_ascii=False, indent=2))

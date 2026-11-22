"""Set-based F1 metrics for the four retrieved-vs-gold pairs + the
Evaluation.md §Test (T.1–T.9) traversed-evidence reconstruction.

- seed F1   : retrieved_seed_concepts vs gold_seed_concepts (set P/R/F1)
- child F1  : retrieved_child_concepts vs gold_child_concepts
- evidence-relation F1 : reconstructed traversed edges (T.3 rules) vs
              gold_evidence_relations triples (T.4 exact directional match)
- file F1 / hit-rate / MRR : retrieved L1-fusion files vs gold_files with
              REGEX matching (basename / issue-number tolerant) — a
              meaningful file metric beyond raw hit rate.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

# --------------------------------------------------------------------------- #
# Generic set precision / recall / F1
# --------------------------------------------------------------------------- #


def prf(retrieved: list[str], gold: list[str]) -> dict:
    """Set-based precision/recall/F1 over deduplicated lists."""
    r = [x for x in dict.fromkeys(retrieved or []) if x]
    g = [x for x in dict.fromkeys(gold or []) if x]
    if not r and not g:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "hits": 0, "n_ret": 0, "n_gold": 0}
    if not r or not g:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "hits": 0, "n_ret": len(r), "n_gold": len(g)}
    gs = set(g)
    hits = sum(1 for x in r if x in gs)
    precision = hits / len(r)
    recall = hits / len(g)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "hits": hits,
            "n_ret": len(r), "n_gold": len(g)}


# --------------------------------------------------------------------------- #
# gold_evidence_relations parsing (T.2): "A-REL->B" directional triples
# --------------------------------------------------------------------------- #

_REL_RE = re.compile(r"^(.+?)-(INFLUENCES|PRECONDITION_OF|CAUSES|ENABLES|RELATES_TO|HAS_SUBTHEME)->(.+)$")


def parse_gold_relations(rel_str: str) -> list[tuple[str, str, str]]:
    triples = []
    for part in (rel_str or "").split("|"):
        m = _REL_RE.match(part.strip())
        if m:
            triples.append((m.group(1).strip(), m.group(2), m.group(3).strip()))
    return triples


# --------------------------------------------------------------------------- #
# Traversed-evidence reconstruction (T.3) + coverage (T.4) + F1
# --------------------------------------------------------------------------- #


def reconstruct_traversed(
    todos: list[dict],
    parent_of: dict[str, str],
    causal_dag: set[tuple[str, str, str]],
    easy_mode: bool = False,
) -> list[tuple[str, str, str]]:
    """Union T = ∪_t T_t per Evaluation.md T.3.

    todos: [{seeds: [cid...], children: [cid... (ordered)]}, ...]
    HAS_SUBTHEME hop: (p, HAS_SUBTHEME, c) iff p ∈ S_t ∧ c ∈ C_t ∧ parent(c) = p
    Causal hop:       (u, R, v) iff u ∈ S_t ∧ v ∈ S_t ∧ (u,R,v) ∈ DAG
                      (v4: the DAG may carry RELATES_TO links too)

    v5 Easy policy (T.4): with easy_mode=True the sample is scored
    parent-only — the pipeline's unconditional child reflection is NOT
    reconstructed (its gold children are empty by definition), so T
    contains causal co-nomination edges only.
    """
    union: set[tuple[str, str, str]] = set()
    for t in todos or []:
        s_t = {c for c in (t.get("seeds") or []) if c}
        c_t = [c for c in (t.get("children") or []) if c]
        if not easy_mode:
            for c in c_t:
                p = parent_of.get(c)
                if p and p in s_t:
                    union.add((p, "HAS_SUBTHEME", c))
        if len(s_t) >= 2:
            for u in s_t:
                for v in s_t:
                    if u == v:
                        continue
                    for rel in ("INFLUENCES", "PRECONDITION_OF", "CAUSES", "ENABLES",
                                "RELATES_TO"):
                        if (u, rel, v) in causal_dag:
                            union.add((u, rel, v))
    return sorted(union)


def covered_gold(
    gold: list[tuple[str, str, str]],
    todos: list[dict],
    parent_of: dict[str, str],
    causal_dag: set[tuple[str, str, str]],
) -> set[tuple[str, str, str]]:
    """T.4: a gold edge is covered iff its per-type condition holds in at
    least one TODO (same-TODO for causal co-nomination; pair rule for hops)."""
    covered: set[tuple[str, str, str]] = set()
    for g in gold:
        u, rel, v = g
        if rel == "HAS_SUBTHEME":
            for t in todos or []:
                if u in (t.get("seeds") or []) and v in (t.get("children") or []):
                    covered.add(g)
                    break
        else:
            for t in todos or []:
                s_t = t.get("seeds") or []
                if u in s_t and v in s_t:
                    covered.add(g)
                    break
    return covered


def evidence_relation_scores(
    todos: list[dict],
    gold_rel_str: str,
    parent_of: dict[str, str],
    causal_dag: set[tuple[str, str, str]],
    easy_mode: bool = False,
) -> dict:
    """ER (edge recall, primary), EP (edge precision), F1, ER_single, DC,
    CC per Evaluation.md §Test T.5 — plus the set-F1 of T vs G.

    v5 (T.4): easy_mode=True reconstructs parent-only (no HAS_SUBTHEME hops),
    matching Easy gold whose relations are the single causal edge."""
    gold = parse_gold_relations(gold_rel_str)
    if not gold:
        return {}
    t_union = reconstruct_traversed(todos, parent_of, causal_dag,
                                   easy_mode=easy_mode)
    cov = covered_gold(gold, todos, parent_of, causal_dag)

    er = len(cov) / len(gold)
    # per-TODO single-walk recall (ER_single diagnostic)
    er_single = 0.0
    for t in todos or []:
        t_t = reconstruct_traversed([t], parent_of, causal_dag,
                                    easy_mode=easy_mode)
        er_single = max(er_single, len([g for g in gold if g in t_t]) / len(gold))
    # decomposition coverage (DC) on causal edges
    causal_gold = [g for g in gold if g[1] != "HAS_SUBTHEME"]
    if causal_gold:
        all_seeds: set[str] = set()
        for t in todos or []:
            all_seeds.update(t.get("seeds") or [])
        dc = sum(
            1 for g in causal_gold if g[0] in all_seeds and g[2] in all_seeds
        ) / len(causal_gold)
    else:
        dc = None

    # set-based P/R/F1 of T vs G (precision = share of the walk on-gold)
    gset = set(gold)
    inter = gset & set(t_union)
    precision = len(inter) / len(t_union) if t_union else 0.0
    recall = len(inter) / len(gset)
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )
    return {
        "edge_recall": er,
        "edge_precision": precision,
        "f1": f1,
        "er_single": er_single,
        "dc": dc,
        "chain_complete": 1.0 if er == 1.0 else 0.0,
        "n_traversed": len(t_union),
        "n_gold": len(gset),
        "covered": [f"{u}-{rel}->{v}" for (u, rel, v) in sorted(cov)],
    }


# --------------------------------------------------------------------------- #
# File matching with regex (basename / issue-number tolerant)
# --------------------------------------------------------------------------- #

_STEM_RE = re.compile(r"^[a-z0-9]+")


def _file_key(path: str) -> str:
    """Basename without extension, lowercased."""
    return Path(path).stem.lower() if path else ""


def _issue_token(path: str) -> str:
    """Trailing issue number(s) of a corpus stem, e.g. 'nn_nrhz223b_1849'
    -> ['nrhz223b'] (letters+digits tail before the year)."""
    stem = _file_key(path)
    toks = []
    for m in re.finditer(r"([a-z]+[0-9]+[a-z]*)", stem):
        toks.append(m.group(1))
    return toks[-1] if toks else stem


def file_regex_match(retrieved_fp: str, gold_fp: str) -> bool:
    """Meaningful fuzzy file match:

    1. exact path equality;
    2. equal basename stems;
    3. regex containment: one stem matches the other with optional
       issue-number difference ONLY in the trailing issue token
       (e.g. nn_nrhz223b_1849 ~ nn_nrhz223_1849? -> stem body before the
       issue token + year must agree);
    4. same author-prefixed family AND same year AND same issue-number
       core digits (letters ignorable).
    """
    if not retrieved_fp or not gold_fp:
        return False
    if retrieved_fp == gold_fp:
        return True
    rs, gs = _file_key(retrieved_fp), _file_key(gold_fp)
    if not rs or not gs:
        return False
    if rs == gs:
        return True
    # split corpus stems: author_issue_year
    def split_stem(stem: str):
        m = re.match(r"^(.*?)_?(\d{3,4}[a-z]?)_(\d{4})$", stem)
        if m:
            return m.group(1), m.group(2), m.group(3)
        m = re.match(r"^(.*?)_(\d{4})$", stem)
        if m:
            return m.group(1), None, m.group(2)
        return stem, None, None

    ra, ri, ry = split_stem(rs)
    ga, gi, gy = split_stem(gs)
    if ra and ga:
        if ra == ga and ry == gy and ri and gi:
            # same author+year: compare issue numbers numerically
            rnum = re.sub(r"\D", "", ri)
            gnum = re.sub(r"\D", "", gi)
            return rnum == gnum and bool(rnum)
    return False


def file_match_scores(
    retrieved: list[str], gold: list[str], k: int = 10
) -> dict:
    """File metrics with regex matching:

    - hit_rate@k  : binary — 1.0 iff any gold file is matched within the
                    top-k retrieved ranks (metrics.hit_rate_at_k semantics);
    - precision / recall / F1 : matched set overlap (regex-matched);
    - MRR         : 1 / rank of the first matched retrieved file.
    """
    r = [x for x in dict.fromkeys(retrieved or []) if x]
    g = [x for x in dict.fromkeys(gold or []) if x]
    if not g:
        return {}
    matched_gold = {gf: None for gf in g}
    first_rank = None
    n_ret_matched = 0
    for idx, rf in enumerate(r, 1):
        for gf in g:
            if matched_gold[gf] is None and file_regex_match(rf, gf):
                matched_gold[gf] = idx
                n_ret_matched += 1
                if first_rank is None:
                    first_rank = idx
    hits = sum(1 for v in matched_gold.values() if v is not None)
    recall = hits / len(g)
    precision = n_ret_matched / len(r) if r else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )
    # binary hit-rate@k (metrics.hit_rate_at_k semantics, regex-tolerant):
    # 1.0 iff ANY gold file is matched within the top-k retrieved ranks
    hit_at_k = 1.0 if any(
        v is not None and v <= k for v in matched_gold.values()
    ) else 0.0
    return {
        "hit_rate_at_k": hit_at_k,
        "k": k,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mrr": (1.0 / first_rank) if first_rank else 0.0,
        "hits": hits,
        "n_ret": len(r),
        "n_gold": len(g),
        "matched_gold": {
            gf: v for gf, v in matched_gold.items() if v is not None
        },
    }


# --------------------------------------------------------------------------- #
# v6: chunk-level retrieval (graded) and per-hop support (Evaluation.md V6.10)
# --------------------------------------------------------------------------- #


def chunk_match_scores(
    retrieved: list[str], gold: list[str], context: list[str] | None = None,
    k: int = 10,
) -> dict:
    """Chunk ids ``<filepath>#<chunk_index>`` — the pipeline's join key.

    gold    : the quoted evidence chunks (grade 2, must-find);
    context : the other topic chunks of the gold documents the writer saw
              (grade 1, relevant but not quoted).

    recall / precision / F1 / hit@k / MRR count gold chunks only;
    ``precision_graded`` counts any graded chunk; nDCG@k uses gains
    2^grade − 1 (3 for gold, 1 for topic chunks).
    """
    r = [x for x in dict.fromkeys(retrieved or []) if x]
    g = [x for x in dict.fromkeys(gold or []) if x]
    if not g:
        return {}
    grade = {c: 1 for c in (context or []) if c}
    grade.update({c: 2 for c in g})
    gs = set(g)
    hits = [c for c in r if c in gs]
    recall = len(hits) / len(g)
    precision = len(hits) / len(r) if r else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    first = next((i for i, c in enumerate(r, 1) if c in gs), None)
    dcg = sum((2 ** grade.get(c, 0) - 1) / math.log2(i + 1)
              for i, c in enumerate(r[:k], 1))
    ideal = sorted((2 ** v - 1 for v in grade.values()), reverse=True)[:k]
    idcg = sum(gain / math.log2(i + 1) for i, gain in enumerate(ideal, 1))
    return {
        "recall": recall, "precision": precision, "f1": f1,
        "precision_graded": (sum(1 for c in r if c in grade) / len(r)) if r else 0.0,
        f"recall_at_{k}": len([c for c in r[:k] if c in gs]) / len(g),
        "hit_rate_at_k": 1.0 if first is not None and first <= k else 0.0,
        "mrr": 1.0 / first if first else 0.0,
        "ndcg_at_k": dcg / idcg if idcg else 0.0,
        "k": k, "hits": len(hits), "n_ret": len(r), "n_gold": len(g),
        "matched": hits,
    }


def hop_support_scores(
    decomposition: list[dict], retrieved_chunks: list[str],
    retrieved_files: list[str],
) -> dict:
    """MuSiQue-style supporting-facts check per reasoning step: a step that
    reads a document is *supported* when the retrieval returned one of the
    chunks its evidence quotes (chunk level) or its document (file level).
    ``chain_*`` = every step supported (the whole chain is answerable from
    what was retrieved); ``bridge_hop`` = step 1, the hop a bridge question
    hides from the question text."""
    steps = [s for s in decomposition or [] if s.get("doc") and
             (s.get("chunk_ids") or s.get("file"))]
    if not steps:
        return {}
    rc = set(retrieved_chunks or [])
    rf = list(dict.fromkeys(retrieved_files or []))
    chunk_ok = [any(c in rc for c in s.get("chunk_ids") or []) for s in steps]
    file_ok = [any(file_regex_match(f, s.get("file") or "") for f in rf)
               for s in steps]
    return {
        "hop_recall_chunk": sum(chunk_ok) / len(steps),
        "hop_recall_file": sum(file_ok) / len(steps),
        "chain_complete_chunk": 1.0 if all(chunk_ok) else 0.0,
        "chain_complete_file": 1.0 if all(file_ok) else 0.0,
        "bridge_hop_chunk": 1.0 if chunk_ok[0] else 0.0,
        "n_steps": len(steps),
        "supported_steps": [s.get("step") for s, ok in zip(steps, chunk_ok) if ok],
    }

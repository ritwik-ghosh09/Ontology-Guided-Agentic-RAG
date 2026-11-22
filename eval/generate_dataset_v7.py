"""Build the v7 evaluation set (Evaluation.md, Part V7): graph traversal of
ontology v4.3 instead of a separate diagnostic set.

Two traversal modes over ``visualization/concept_pipeline/out/v4_3/``
(66 parents, 191 children, 39 parent links: 33 RELATES_TO, 3 INFLUENCES,
3 ENABLES):

* **Single-hop** — one parent P with several children: a sibling pair
  (c₁, c₂) whose definitions point at a common ground and whose node
  properties share it — ``representative_topics`` / ``topics_normalized``
  (synonyms by jina-v3 text-matching cosine), ``persons`` (IDF-weighted:
  Cicero and Luther sit in half the graph), ``decades``. Gold path
  ``P -HAS_SUBTHEME-> c₁``, ``P -HAS_SUBTHEME-> c₂``.
* **Multi-hop** — two parents A, B joined by a RELATES_TO / causal link
  that share topics, persons or a timeline; across the two families the most
  similar child pair (cA, cB). Gold path ``A -HAS_SUBTHEME-> cA``,
  ``A -REL-> B``, ``B -HAS_SUBTHEME-> cB``.

Each chosen pair is grounded in raw chunks: member documents of each child
that carry the shared anchor (person / topic terms in the chunk text, the
anchor query's jina-v3 neighbours in Qdrant ``chunks``). Claude reads the
node definitions, the shared properties and the chunk packets, and writes
the question, the elaborate gold answer and the MuSiQue / 2WikiMultiHopQA
decomposition by itself (no other model drafts or reviews). Every chosen
chunk must be quoted as evidence, so the question needs all of them.

The emitted rows keep the v6 layout (``generate_dataset_v6.FIELDS``) and
pass the same deterministic checks (``check_draft``: type form, verbatim
quotes, decomposition, the S0 / S0b hard filters replayed on v4.3).

Usage (repo root):
  .venv/bin/python eval/generate_dataset_v7.py --mine     # candidate child pairs → eval/_v7_review/candidates.md
  .venv/bin/python eval/generate_dataset_v7.py --ground   # chunks for the slots in eval/_v7_slots.json → packets
  .venv/bin/python eval/generate_dataset_v7.py --check    # validate eval/_v7_items.json
  .venv/bin/python eval/generate_dataset_v7.py --emit     # eval/eval_v7.csv + .jsonl + report
"""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import itertools
import json
import math
import os
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(EVAL_DIR))

import generate_dataset_v6 as v6  # noqa: E402
from generate_dataset_v6 import (  # noqa: E402
    B, F, FIELDS, K, T, TYPE_CODE, U, Z, _fold, _norm_q, _read_json,
    _write_json, _ws, check_draft, normalize_draft,
)

V4_DIR = REPO_ROOT / "visualization/concept_pipeline/out/v4_3"
NODES_JSON = V4_DIR / "v4_nodes.json"
EDGES_JSON = V4_DIR / "causal_edges.json"

REVIEW_DIR = EVAL_DIR / "_v7_review"
CANDIDATES_JSON = EVAL_DIR / "_v7_candidates.json"
TOPIC_VEC_CACHE = EVAL_DIR / "_v7_topic_vectors.npz"
SLOTS_JSON = EVAL_DIR / "_v7_slots.json"           # Claude's slot choices
CONTEXTS_JSON = EVAL_DIR / "_v7_contexts.json"     # grounded chunks per slot
ITEMS_JSON = Path(os.environ.get("V7_ITEMS") or EVAL_DIR / "_v7_items.json")  # Claude's items
OUT_CSV, OUT_JSONL = EVAL_DIR / "eval_v7.csv", EVAL_DIR / "eval_v7.jsonl"
REPORT_JSON = EVAL_DIR / "_v7_build_report.json"

SYN_COS = 0.86          # jina-v3 text-matching cosine: two topics are synonyms
PERSON_DF_MAX = 0.25    # persons in > 25 % of the children carry no signal
CHUNK_MIN_CHARS = 300
CTX_CHARS = 1800        # chunk window shown in the packets / stored as context


# --------------------------------------------------------------------------- #
# Ontology v4.3
# --------------------------------------------------------------------------- #
class Onto4(v6.Onto):
    """``generate_dataset_v6.Onto`` on the v4.3 snapshot: the same file →
    parent / child maps, links and gate view, so the v6 checks run on v4.3."""

    def __init__(self) -> None:  # noqa: D401 — replaces the v3.3 loader
        d = json.loads(NODES_JSON.read_text(encoding="utf-8"))
        self.version = "v4_3"
        self.by_id = {n["concept_id"]: n for n in d["nodes"]}
        self.parents = {k: n for k, n in self.by_id.items()
                        if n.get("granularity") != "child"}
        self.children = {k: n for k, n in self.by_id.items()
                         if n.get("granularity") == "child"}
        self.causal = json.loads(EDGES_JSON.read_text(encoding="utf-8"))["edges"]
        self.file_parent, self.file_child = {}, {}
        for cid, n in self.parents.items():
            for fp in n.get("member_filepaths") or []:
                self.file_parent[fp] = cid
        for cid, n in self.children.items():
            for fp in n.get("member_filepaths") or []:
                self.file_child[fp] = cid
        self.links = {(e["source"], e["target"]): e for e in self.causal}
        self.align = {}

    def kids(self, pid: str) -> list[str]:
        return [c for c in self.parents[pid].get("child_theme_ids") or []
                if c in self.children]


def _topic_norm(t: str) -> str:
    return " ".join(_fold(t).replace("_", " ").replace("‑", "-").split())


def _topics(n: dict) -> list[str]:
    """The node's topics: ``topics_normalized`` plus the comma-split
    ``representative_topics`` (the latter carry the member documents' own
    wording)."""
    out = []
    for t in (n.get("topics_normalized") or []):
        out.append(_topic_norm(t))
    for line in n.get("representative_topics") or []:
        for t in re.split(r"[,;]", line):
            t = _topic_norm(t)
            if 3 <= len(t) <= 60:
                out.append(t)
    return list(dict.fromkeys(out))


# --------------------------------------------------------------------------- #
# Stage 1 — candidate child pairs (--mine)
# --------------------------------------------------------------------------- #
def _embedder():
    from retrieval.embeddings import DenseEmbedder
    return DenseEmbedder()


def _topic_vectors(onto: Onto4) -> tuple[dict[str, int], "object", "object"]:
    """jina-v3 ``text-matching`` vectors of every child topic and child
    definition (cached in ``eval/_v7_topic_vectors.npz``)."""
    import numpy as np

    topics = sorted({t for c in onto.children.values() for t in _topics(c)})
    defs = sorted(onto.children)
    if TOPIC_VEC_CACHE.exists():
        z = np.load(TOPIC_VEC_CACHE, allow_pickle=True)
        if list(z["topics"]) == topics and list(z["defs"]) == defs:
            return {t: i for i, t in enumerate(topics)}, z["tv"], z["dv"]
    emb = _embedder()
    emb._embed_local(["x"], "text-matching")          # load the model once
    st = emb._st_model
    tv = st.encode(topics, task="text-matching", prompt_name="text-matching",
                   normalize_embeddings=True, batch_size=64, show_progress_bar=True)
    dv = st.encode([onto.children[c].get("definition_de")
                    or onto.children[c]["definition"] for c in defs],
                   task="text-matching", prompt_name="text-matching",
                   normalize_embeddings=True, batch_size=32)
    np.savez(TOPIC_VEC_CACHE, topics=np.array(topics, dtype=object),
             defs=np.array(defs, dtype=object), tv=tv, dv=dv)
    return {t: i for i, t in enumerate(topics)}, tv, dv


def _person_idf(onto: Onto4) -> dict[str, float]:
    df = collections.Counter()
    for c in onto.children.values():
        for p in set(c.get("persons") or []):
            df[p] += 1
    n = len(onto.children)
    return {p: (math.log(n / k) if k / n <= PERSON_DF_MAX else 0.0)
            for p, k in df.items()}


def _shared(onto: Onto4, a: str, b: str, tix, tv, dv, didx, idf) -> dict:
    """Shared ground of two children: synonym-matched topics, persons both
    member sets mention (IDF-weighted), common decades, definition cosine."""
    import numpy as np

    na, nb = onto.children[a], onto.children[b]
    ta, tb = _topics(na), _topics(nb)
    pairs = []
    if ta and tb:
        A = tv[[tix[t] for t in ta]]
        Bm = tv[[tix[t] for t in tb]]
        S = A @ Bm.T
        used_b = set()
        for i in np.argsort(-S.max(axis=1)):
            j = int(S[i].argmax())
            if S[i, j] < SYN_COS or j in used_b:
                continue
            used_b.add(j)
            pairs.append((ta[i], tb[j], round(float(S[i, j]), 3)))
    pa = dict(zip(na.get("persons") or [], na.get("person_counts") or []))
    pb = dict(zip(nb.get("persons") or [], nb.get("person_counts") or []))
    persons = sorted(((p, pa[p], pb[p], round(idf.get(p, 0.0), 2))
                      for p in set(pa) & set(pb) if idf.get(p, 0.0) > 0),
                     key=lambda r: -(r[3] * min(r[1], r[2])))
    dec = sorted(set(na.get("decades") or []) & set(nb.get("decades") or []))
    dcos = float(dv[didx[a]] @ dv[didx[b]])
    score = (1.5 * dcos
             + 0.25 * sum(s for *_, s in pairs[:6])
             + 0.12 * sum(w * min(1, min(x, y)) for _, x, y, w in persons[:6])
             + 0.3 * (len(dec) > 0))
    return {"topics": pairs[:12], "persons": persons[:10], "decades": dec,
            "def_cos": round(dcos, 3), "score": round(score, 3)}


def mine() -> None:
    onto = Onto4()
    tix, tv, dv = _topic_vectors(onto)
    didx = {c: i for i, c in enumerate(sorted(onto.children))}
    idf = _person_idf(onto)
    single, multi = [], []
    for pid in onto.parents:
        for a, b in itertools.combinations(onto.kids(pid), 2):
            s = _shared(onto, a, b, tix, tv, dv, didx, idf)
            single.append({"mode": "single-hop", "parents": [pid],
                           "children": [a, b], **s})
    for e in onto.causal:
        A, Bp = e["source"], e["target"]
        rows = [{"mode": "multi-hop", "parents": [A, Bp], "relation": e["relation"],
                 "edge_strength": e.get("edge_strength"),
                 "edge_shared_persons": e.get("shared_persons") or [],
                 "edge_shared_topics": e.get("shared_specific_topics") or [],
                 "bridge_children": e.get("bridge_children") or [],
                 "children": [a, b],
                 **_shared(onto, a, b, tix, tv, dv, didx, idf)}
                for a in onto.kids(A) for b in onto.kids(Bp)]
        for r in rows:
            r["score"] += 0.2 * (r["children"][0] in r["bridge_children"]) \
                + 0.2 * (r["children"][1] in r["bridge_children"])
        rows.sort(key=lambda r: -r["score"])
        multi += rows[:4]
    single.sort(key=lambda r: -r["score"])
    multi.sort(key=lambda r: -r["score"])
    _write_json(CANDIDATES_JSON, {"single": single, "multi": multi})
    REVIEW_DIR.mkdir(exist_ok=True)
    (REVIEW_DIR / "candidates.md").write_text(
        _candidates_md(onto, single[:60], multi), encoding="utf-8")
    print(f"single-hop pairs {len(single)}, multi-hop pairs {len(multi)} "
          f"→ {REVIEW_DIR / 'candidates.md'}")


def _node_line(onto: Onto4, cid: str) -> str:
    n = onto.by_id[cid]
    return (f"`{cid}` — {n.get('concept_de')} ({n.get('member_count')} docs, "
            f"{n.get('year_min')}–{n.get('year_max')}): {n.get('definition_de')}")


def _candidates_md(onto: Onto4, single: list, multi: list) -> str:
    out = ["# v7 candidate child pairs (ontology v4.3)\n"]
    for title, rows in (("Single-hop (siblings)", single),
                        ("Multi-hop (across a parent link)", multi)):
        out.append(f"\n## {title}\n")
        for i, r in enumerate(rows, 1):
            head = " / ".join(r["parents"])
            if r["mode"] == "multi-hop":
                head = f"{r['parents'][0]} -{r['relation']}-> {r['parents'][1]}"
            out.append(f"\n### {r['mode'][0].upper()}{i:02d} score {r['score']} · {head}")
            for p in r["parents"]:
                out.append(f"- P {_node_line(onto, p)}")
            for c in r["children"]:
                out.append(f"- C {_node_line(onto, c)}")
            out.append(f"- def cos {r['def_cos']} · decades {r['decades']}")
            out.append("- topics: " + "; ".join(
                f"{x} ≈ {y} ({s})" for x, y, s in r["topics"]))
            out.append("- persons: " + "; ".join(
                f"{p} ({x}/{y}, idf {w})" for p, x, y, w in r["persons"]))
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------- #
# Stage 2 — grounding in raw chunks (--ground)
# --------------------------------------------------------------------------- #
_DOCS: dict[str, object] = {}


def _doc(fp: str):
    from ingestion.run_ingestion import parse_markdown

    if fp not in _DOCS:
        _DOCS[fp] = parse_markdown(str(REPO_ROOT / fp))
    return _DOCS[fp]


def _year(fp: str) -> int | None:
    y = getattr(_doc(fp), "year", None)
    try:
        return int(y)
    except (TypeError, ValueError):
        m = re.search(r"_(\d{4})", fp)
        return int(m.group(1)) if m else None


def _term_rx(terms: list[str]) -> re.Pattern:
    alts = []
    for t in terms:
        t = t.strip()
        if not t:
            continue
        # historical spellings: ſ, ue/ü, inflected endings
        p = re.escape(t).replace("ü", "(?:ü|ue|u)").replace("ö", "(?:ö|oe|o)") \
            .replace("ä", "(?:ä|ae|a)").replace("s", "[sſ]")
        alts.append(p)
    return re.compile(r"(?<![\wÄÖÜäöüß])(?:" + "|".join(alts) + r")\w*", re.I)


def _chunk_hits(fp: str, rx: re.Pattern) -> list[tuple[int, int, str, str]]:
    """(chunk index, hits, summary, text) of the chunks of fp that match rx."""
    out = []
    for ch in _doc(fp).chunks:
        if len(ch.text) < CHUNK_MIN_CHARS:
            continue
        h = len(rx.findall(ch.text))
        if h:
            out.append((ch.index, h, ch.summary, ch.text))
    out.sort(key=lambda r: -r[1])
    return out


def _window(text: str, rx: re.Pattern) -> str:
    m = rx.search(text)
    return v6._window(text, m.start() if m else None, CTX_CHARS)


def ground() -> None:
    """For every slot in ``eval/_v7_slots.json`` list the member documents of
    each child whose chunks carry the slot's anchor terms (lexical, with
    historical spellings), best chunks first, and write one packet per slot
    with the full chunk windows. Claude then picks the evidence chunks
    (``chunks`` per child in the slot file) and ``--ground`` stores them as
    the slot's contexts."""
    onto = Onto4()
    slots = _read_json(SLOTS_JSON, [])
    store = _read_json(CONTEXTS_JSON, {})
    for s in slots:
        sid = s["slot_id"]
        rx = _term_rx(s["anchor_terms"])
        lines = [f"# {sid} — {s['mode']} · {s['question_type']}",
                 f"anchor terms: {s['anchor_terms']}"]
        for p in s["parents"]:
            lines.append(f"- P {_node_line(onto, p)}")
        ctxs = []
        for k, c in enumerate(s["children"]):
            doc_tag = f"K{k + 1}"
            lines.append(f"\n## {doc_tag} child {_node_line(onto, c)}")
            picks = (s.get("chunks") or {}).get(c) or []
            # once the evidence is picked, the packet only shows the picks
            files = [] if picks else onto.children[c].get("member_filepaths") or []
            for fp in files:
                hits = _chunk_hits(fp, rx)
                if not hits:
                    continue
                d = _doc(fp)
                lines.append(f"\n### {fp} · {d.title} · {d.author} · {_year(fp)} "
                             f"· {len(hits)} chunks hit")
                for idx, h, summ, text in hits[:s.get("max_chunks", 4)]:
                    cid = f"{fp}#{idx}"
                    lines.append(f"\n#### `{cid}` ({h} hits) — {summ}\n\n"
                                 f"{_window(text, rx)}")
            for j, cid in enumerate(picks):
                fp, _, idx = cid.partition("#")
                ch = next(x for x in _doc(fp).chunks if x.index == int(idx))
                d = _doc(fp)
                top, sub = v6._top_sub(fp)
                ctxs.append({
                    "cid": f"{doc_tag}{chr(97 + j)}", "doc": doc_tag,
                    "chunk_id": cid, "file": fp, "title": d.title,
                    "author": d.author, "year": _year(fp),
                    "category": f"{top}/{sub}", "role": "evidence",
                    "node": c, "chunk_summary": ch.summary,
                    "text": _ws(ch.text)})
                lines.append(f"\n#### {doc_tag}{chr(97 + j)} `{cid}` · {d.title} · "
                             f"{_year(fp)} — {ch.summary}\n\n{_window(ch.text, rx)}")
        if ctxs:
            store[sid] = ctxs
        (REVIEW_DIR / f"packet_{sid}.md").write_text("\n".join(lines) + "\n",
                                                    encoding="utf-8")
    _write_json(CONTEXTS_JSON, store)
    print(f"{len(slots)} packets → {REVIEW_DIR}; contexts for {len(store)} slots")


# --------------------------------------------------------------------------- #
# Stage 3 — checks and emission (--check / --emit)
# --------------------------------------------------------------------------- #
REASONING = {F: "compositional", B: "comparison", K: "inference",
             Z: "fan-in", T: "comparison"}


def _slot_view(s: dict, ctxs: list[dict], item: dict) -> dict:
    """The slot shape ``check_draft`` expects (set ≠ main: gold concepts
    are the slot's path)."""
    return {"slot_id": s["slot_id"], "set": "v7",
            "question_type": s["question_type"],
            "shapes": [{"compositional": "bruecke", "comparison": "vergleich",
                        "inference": "schluss", "fan-in": "synthese"}[
                item.get("reasoning_type") or REASONING[s["question_type"]]]],
            "boolean_negative": s.get("boolean_negative", False),
            "contexts": ctxs, "seeds": list(s["parents"]),
            "children": list(s["children"]), "topic": item.get("common_topic")}


def _relations(onto: Onto4, s: dict) -> list[str]:
    if s["mode"] == "single-hop":
        p = s["parents"][0]
        return [f"{p}-HAS_SUBTHEME->{c}" for c in s["children"]]
    A, Bp = s["parents"]
    cA, cB = s["children"]
    e = onto.link_between(A, Bp)
    src, tgt = (e["source"], e["target"])
    return [f"{A}-HAS_SUBTHEME->{cA}", f"{src}-{e['relation']}->{tgt}",
            f"{Bp}-HAS_SUBTHEME->{cB}"]


def item_problems(onto: Onto4, s: dict, ctxs: list[dict], item: dict) -> list[str]:
    d = normalize_draft(json.loads(json.dumps(item)))
    slot = _slot_view(s, ctxs, item)
    v6._slot_reasoning = lambda sl: (item.get("reasoning_type")      # noqa: E731
                                     or REASONING[sl["question_type"]])
    names = item.get("person_names") or []
    _fp = v6.filter_problems
    v6.filter_problems = lambda sl, dd, o, names_=None: _fp(sl, dd, o, names)  # noqa: E731
    try:
        errs = check_draft(slot, d, onto)
    finally:
        v6.filter_problems = _fp
    # every chosen chunk is evidence: the question needs all of them
    quoted = {e["ctx"] for e in d["evidence"]}
    miss = [c["cid"] for c in ctxs if c["cid"] not in quoted]
    if miss:
        errs.append(f"chunks not quoted: {miss}")
    # no concept label of the gold path in the question
    qn = _norm_q(d["question"])
    for cid in s["parents"] + s["children"]:
        for lab in onto.labels(cid):
            ln = _norm_q(lab)
            if len(ln) >= 4 and ln in qn:
                errs.append(f"concept label in the question: {lab}")
    # the two children must be what the evidence files belong to
    for c in ctxs:
        if onto.file_child.get(c["file"]) != c["node"]:
            errs.append(f"{c['chunk_id']} is not a member of {c['node']}")
    return errs


def _row(onto: Onto4, s: dict, ctxs: list[dict], item: dict) -> dict:
    from agents.graph_retriever_agent import extract_decades
    from filter_replay_v6 import replay_item

    d = normalize_draft(json.loads(json.dumps(item)))
    by_cid = {c["cid"]: c for c in ctxs}
    used = list({e["ctx"]: by_cid[e["ctx"]] for e in d["evidence"]}.values())
    files = list(dict.fromkeys(c["file"] for c in used))
    by_doc = {}
    for c in used:
        by_doc.setdefault(c["doc"], c)
    qt = s["question_type"]
    rt = item.get("reasoning_type") or REASONING[qt]
    seeds, children = list(s["parents"]), list(s["children"])
    rels = _relations(onto, s)
    names = item.get("person_names") or []
    dec = extract_decades(d["question"])
    dec_list = (dec or {}).get("decades") or []
    years = [str(c["year"]) for c in by_doc.values()]
    rp = replay_item(onto.snap(), {
        "id": "", "set": "v7", "question_type": qt, "question": d["question"],
        "gold_seed_concepts": "|".join(seeds),
        "gold_child_concepts": "|".join(children),
        "context_years": "|".join(years)}, names)
    dec_surv = (all(rp["seed_decade_ok"].values())
                and all(rp["child_decade_ok"].values())) if dec_list else None
    auth_surv = (all(rp["seed_author_ok"].values())
                 and all(rp["child_author_ok"].values())) if names else None
    files_by_doc = {c["doc"]: c["file"] for c in ctxs}
    decomp = []
    for i, st in enumerate(d["steps"], 1):
        ev = [e for e in st.get("evidence") or [] if e.get("ctx") in by_cid]
        decomp.append({
            "step": i, "question": st["question"].strip(), "answer": st.get("answer"),
            "doc": st.get("doc"), "file": files_by_doc.get(st.get("doc")),
            "chunk_ids": list(dict.fromkeys(by_cid[e["ctx"]]["chunk_id"] for e in ev)),
            "evidence": [_ws(e["quote"]) for e in ev]})
    if s["mode"] == "single-hop":
        kind, difficulty = "same-family", "Medium"
    else:
        rel = onto.link_between(*s["parents"])["relation"]
        kind = "causal-link" if rel in ("INFLUENCES", "ENABLES") else "relates-to"
        difficulty = "Hard"
    qid = f"v7-{TYPE_CODE[qt]}-" + hashlib.md5(d["question"].encode()).hexdigest()[:8]
    return {
        "id": qid, "set": "v7", "source": "ontology-v4.3:" + "+".join(children),
        "difficulty": difficulty, "question_type": qt,
        "gold_evidence_relations": "|".join(rels),
        "question": d["question"].strip(), "gold_answer": d["answer"].strip(),
        "gold_seed_concepts": "|".join(seeds),
        "gold_child_concepts": "|".join(children),
        "gold_files": "|".join(files),
        "evidence": " || ".join(_ws(e["quote"]) for e in d["evidence"]),
        "decade_filter_expected": ",".join(str(x) for x in dec_list),
        "query_language": "de",
        "authoring_rationale": item.get("rationale", "").strip(),
        "gold_chunk_ids": "|".join(c["chunk_id"] for c in used),
        "answerable": "true", "reasoning_type": rt, "hops": len(decomp),
        "common_topic": item.get("common_topic", "").strip(),
        "bridge": (item.get("bridge") or "").strip() if rt == "compositional" else "",
        "decomposition": json.dumps(decomp, ensure_ascii=False),
        "context_chunk_ids": "|".join(c["chunk_id"] for c in ctxs),
        "linking_entity": s.get("linking_entity", ""),
        "linking_entity_kind": s.get("linking_entity_kind", "ontology-path"),
        "context_years": "|".join(years),
        "context_categories": "|".join(c["category"] for c in by_doc.values()),
        "ontology_path_kind": kind, "person_names": "|".join(names),
        "author_filter_survives": "" if auth_surv is None else str(auth_surv).lower(),
        "decade_filter_survives": "" if dec_surv is None else str(dec_surv).lower(),
        # no author / draft-lane fields: the dataset carries no authoring model
        "verification": (f"checks=deterministic;"
                         f"traversal={s['mode']};ontology=v4_3"),
        "_slot_id": s["slot_id"], "_decomposition": decomp, "_contexts": ctxs,
        "_mode": s["mode"], "_shared": s.get("shared", {}),
    }


def _load() -> tuple[Onto4, dict, dict, dict]:
    onto = Onto4()
    slots = {s["slot_id"]: s for s in _read_json(SLOTS_JSON, [])}
    ctxs = _read_json(CONTEXTS_JSON, {})
    items = {it["slot_id"]: it for it in _read_json(ITEMS_JSON, [])}
    return onto, slots, ctxs, items


def check() -> bool:
    onto, slots, ctxs, items = _load()
    ok = True
    for sid, it in items.items():
        errs = item_problems(onto, slots[sid], ctxs[sid], it)
        print(f"{sid}: {'ok' if not errs else 'FAIL'}")
        for e in errs:
            print("   -", e)
        ok &= not errs
    return ok


def emit() -> None:
    onto, slots, ctxs, items = _load()
    rows = []
    for sid, it in items.items():
        errs = item_problems(onto, slots[sid], ctxs[sid], it)
        if errs:
            raise SystemExit(f"{sid} fails its checks: {errs}")
        rows.append(_row(onto, slots[sid], ctxs[sid], it))
    rows.sort(key=lambda r: (r["difficulty"], r["question_type"], r["id"]))
    with OUT_CSV.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, quoting=csv.QUOTE_ALL)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in FIELDS})
    with OUT_JSONL.open("w", encoding="utf-8") as fh:
        for r in rows:
            j = {k: r[k] for k in FIELDS}
            j["decomposition"] = r["_decomposition"]
            j["slot_id"] = r["_slot_id"]
            j["contexts"] = r["_contexts"]
            j["absent_terms"] = []
            j["traversal_mode"] = r["_mode"]
            j["shared_properties"] = r["_shared"]
            fh.write(json.dumps(j, ensure_ascii=False) + "\n")
    rep = {
        "items": len(rows),
        "by_mode": collections.Counter(r["_mode"] for r in rows),
        "by_type": collections.Counter(r["question_type"] for r in rows),
        "by_reasoning": collections.Counter(r["reasoning_type"] for r in rows),
        "by_path_kind": collections.Counter(r["ontology_path_kind"] for r in rows),
        "hops": collections.Counter(r["hops"] for r in rows),
        "gold_chunks": sum(len(r["gold_chunk_ids"].split("|")) for r in rows),
        "decade_filter_survives": collections.Counter(r["decade_filter_survives"] for r in rows),
        "author_filter_survives": collections.Counter(r["author_filter_survives"] for r in rows),
    }
    _write_json(REPORT_JSON, rep)
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    print(f"→ {OUT_CSV}, {OUT_JSONL}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mine", action="store_true")
    ap.add_argument("--ground", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--emit", action="store_true")
    a = ap.parse_args()
    if a.mine:
        mine()
    if a.ground:
        ground()
    if a.check:
        sys.exit(0 if check() else 1)
    if a.emit:
        emit()


if __name__ == "__main__":
    main()

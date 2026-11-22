"""Extend the v7 graph-traversal set: ``eval/eval_v7_ext`` (Evaluation.md,
Part V7, user directives of 2026-11-07).

The v4.3 loader, packets and deterministic checks of
``generate_dataset_v7.py`` are reused; this module adds:

1. **Event anchors.** A slot names one event (or concept) and several anchor
   term groups that belong to it. Every evidence chunk carries at least
   ``CHUNK_ANCHORS`` groups, each document's evidence at least
   ``DOC_ANCHORS``, and the two documents share at least ``SHARED_ANCHORS``
   of them, so the event connects the passages (rules 1 and 6 together,
   user 2026-11-08: a link is crossed only between documents that carry
   three anchors of one event). No gold chunk reaches ``MAX_CHUNK_CHARS``.
2. **Volume-specific evidence.** Every step lists the constraint term groups
   the question states (events, actors, places, objects, never bare years).
   The step's gold chunks carry them; no other chunk of the corpus, the other
   volumes of the same work included, carries them all.
3. **Gold answers under the Generator's own prompt.** ``--prompt`` renders
   per item the Generator's system and user prompt over the gold chunks
   (reasoning context; sub-questions = the decomposition steps) plus the test
   runs' 4–8-sentence instruction (``run_v7.CONCISE_INSTRUCTION``). The
   author answers under it with [n] citations and lists 3–6 key points.
4. **Uniqueness.** Part of 2: a competitor anywhere in the corpus fails the
   item.
5. **Reachability.** The live v4.3 walk replayed offline from the step
   document's parent puts its sub-theme into the Reflector's pool
   (``CHILD_REFLECT_POOL``) and the document into the sub-theme's Stage-5
   shortlist (``FILE_SCORE_SLOTS``). The sub-theme's definition must fit the
   step question: rank among all sub-themes and among its siblings.
6. **Link traversal.** Cross-link items use only strong parent links
   (agreement in the strong band, not two clusters of one newspaper). The
   first step reads the link's source side, the second its later target
   side. The question names the source side's work or event and reaches the
   target side only through the event (it names neither the target work's
   title nor its author), and a walk seeded at the source ALONE, walked in
   the link's direction, must carry the target's sub-theme into the pool
   and the target document into its shortlist.

Sibling items (``mode: "single-hop"``, user 2026-11-08: the 17 link items
that passed are complemented by single-hop items) join two sub-themes of
ONE parent under rules 1–5: one event anchors both documents (two
different works; newspaper issues count as different), and the walk seeded
at the parent must reach both sub-themes and both documents.

``--events`` lists, per strong link, chunk pairs (source side → later target
side, both under ``MAX_CHUNK_CHARS``) that share at least ``DOC_ANCHORS``
rare proper-noun terms: the candidate events; ``--sibling-events`` does the
same per parent for pairs from two of its sub-themes.

State: one folder per slot, ``eval/_v7ext_parts/<slot_id>/`` with
``slot.json`` (written by the author), ``contexts.json`` (--ground),
``item.json`` (author), ``prompt.json`` (--prompt) and ``check.json``
(--check; --emit refuses an item changed since its last check).

Usage (repo root):
  .venv/bin/python eval/generate_dataset_v7_ext.py --mine     # strong links + pairs → eval/_v7ext_review/candidates.md
  .venv/bin/python eval/generate_dataset_v7_ext.py --events   # candidate events per strong link → eval/_v7ext_review/events_*.md
  .venv/bin/python eval/generate_dataset_v7_ext.py --sibling-events  # ... per parent's sibling pairs → events_sib_*.md
  .venv/bin/python eval/generate_dataset_v7_ext.py --ground [--only <slot> …]  # multi-anchor packets
  .venv/bin/python eval/generate_dataset_v7_ext.py --prompt [--only …]  # Generator prompts over the gold chunks
  .venv/bin/python eval/generate_dataset_v7_ext.py --check [--only …]   # all checks
  .venv/bin/python eval/generate_dataset_v7_ext.py --emit     # eval/eval_v7_ext.csv + .jsonl + report
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import csv
import hashlib
import itertools
import json
import re
import sys
from functools import lru_cache
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(EVAL_DIR))
sys.path.insert(0, str(EVAL_DIR / "test"))

import generate_dataset_v6 as v6  # noqa: E402
import generate_dataset_v7 as v7  # noqa: E402
from generate_dataset_v6 import (  # noqa: E402
    FIELDS, TYPE_CODE, _fold, _read_json, _write_json, _ws, normalize_draft,
    quote_found,
)
from generate_dataset_v7 import Onto4, _doc, _node_line, _term_rx, _year  # noqa: E402

REVIEW_DIR = EVAL_DIR / "_v7ext_review"
CANDIDATES_JSON = EVAL_DIR / "_v7ext_candidates.json"
# one folder per slot (slot / contexts / item / prompt / check .json), so
# slots can be authored in parallel without sharing a state file
PARTS_DIR = EVAL_DIR / "_v7ext_parts"
OUT_CSV, OUT_JSONL = EVAL_DIR / "eval_v7_ext.csv", EVAL_DIR / "eval_v7_ext.jsonl"
REPORT_JSON = EVAL_DIR / "_v7ext_build_report.json"
ENTITY_INDEX = EVAL_DIR / "_v6_corpus_index.json"
CORPUS_DIR = REPO_ROOT / "dta_corpus"

CHUNK_ANCHORS = 2        # anchor groups every evidence chunk carries
DOC_ANCHORS = 3          # ... each document's evidence carries
SHARED_ANCHORS = 3       # ... both documents' evidence carries
MAX_CHUNK_CHARS = 18000  # no gold chunk this long (user, 2026-11-08)
MIN_CONSTRAINTS = 2      # constraint groups per step
COOCCUR_CHARS = 2000     # a competitor carries all constraint groups within this span
DEF_RANK_MAX = 25        # step question vs all 191 sub-theme definitions
SIB_RANK_MAX = 2         # ... and vs the sibling sub-themes
VEC_RANK_MAX = 10        # anchor side: the parent's vector-nomination rank (VECTOR_NOMINATION_K)
SENTENCES = (4, 8)       # run_v7.CONCISE_INSTRUCTION
KEY_POINTS = (3, 6)
KEY_POINT_CHARS = 220
# a live run fills the Generator's 20 slots: the gold chunks share its
# evidence budget with chunks of the median run length (gpt-oss v7 runs:
# 47,088 chars over 20 chunks)
GEN_FILL_CHARS = 2350
EVENT_DF_MAX = 120       # --events: a term in more corpus files is no anchor
EVENT_CHUNK_DF = 50      # --events: ... or in more of the link's chunks (mastheads, formulas)
EVENT_PAIRS = 60         # --events: chunk pairs listed per link
TERM_DF_JSON = EVAL_DIR / "_v7ext_term_df.json"
CHECK_SLOTS = 3          # concurrent --check runs machine-wide (each ~6 GB: jina-v3)
CHUNK_MIN_CHARS = v7.CHUNK_MIN_CHARS
# the v6 layout without draft_lane (no authoring lane in the data, as in v7)
FIELDS_EXT = [f for f in FIELDS if f != "draft_lane"] + [
    "gold_answer_cited", "gold_key_points", "anchor_event", "anchor_terms",
    "traversal_link"]


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #
def _sids(only: list[str] | None = None, need: str = "slot") -> list[str]:
    """Slot ids with a ``<need>.json`` part (``only`` restricts them)."""
    ids = sorted(p.name for p in PARTS_DIR.glob("*") if (p / f"{need}.json").exists())
    return [i for i in ids if not only or i in only]


def _get(sid: str, name: str, default=None):
    return _read_json(PARTS_DIR / sid / f"{name}.json", default)


def _put(sid: str, name: str, obj) -> None:
    (PARTS_DIR / sid).mkdir(parents=True, exist_ok=True)
    _write_json(PARTS_DIR / sid / f"{name}.json", obj)


def _fingerprint(sid: str) -> str:
    """What --check saw: slot, contexts, item and prompt; --emit refuses an
    item edited after its last check."""
    blob = json.dumps([_get(sid, n) for n in ("slot", "contexts", "item", "prompt")],
                      ensure_ascii=False, sort_keys=True)
    return hashlib.md5(blob.encode()).hexdigest()


def _groups(terms: list) -> list[list[str]]:
    """Anchor / constraint groups: a string is a group of one; a list holds
    alternatives (spellings, synonyms) of one group."""
    return [[t] if isinstance(t, str) else [x for x in t if x] for t in terms or []]


def _group_rxs(groups: list[list[str]]) -> list[re.Pattern]:
    return [_term_rx(g) for g in groups]


def _hit_groups(text: str, rxs: list[re.Pattern]) -> list[int]:
    return [i for i, rx in enumerate(rxs) if rx.search(text)]


def _fold_text(s: str) -> str:
    """``_fold`` plus long s; lower() first and str.replace instead of
    translate (30× faster on the 1.9 GB corpus scan, same result)."""
    s = s or ""
    if "ẞ" in s:
        return _fold(s).replace("ſ", "s")
    return (s.lower().replace("ä", "ae").replace("ö", "oe").replace("ü", "ue")
            .replace("ß", "ss").replace("ſ", "s"))


def _variants(term: str) -> set[str]:
    """Folded substrings a file must contain if ``_term_rx`` matches the term
    in it (umlauts as 'ae' or bare vowel): the corpus scan's prefilter."""
    f = _fold_text(term.strip())
    return {f, f.replace("ae", "a").replace("oe", "o").replace("ue", "u")}


@lru_cache(maxsize=None)
def _corpus_files() -> tuple[str, ...]:
    return tuple(sorted(str(p.relative_to(REPO_ROOT))
                        for p in CORPUS_DIR.glob("*/*/*.md")))


@lru_cache(maxsize=None)
def _series_files(fp: str) -> tuple[str, ...]:
    """The other volumes / issues of fp's work (``v6._series`` key)."""
    key = v6._series(fp)
    top_sub = fp.split("/")[1:3]
    return tuple(f for f in _corpus_files()
                 if f != fp and v6._series(f) == key and f.split("/")[1:3] == top_sub)


def _chunk(cid: str):
    fp, _, idx = cid.partition("#")
    return next(x for x in _doc(fp).chunks if x.index == int(idx))


def _same_source(e: dict) -> bool:
    """A link between two clusters of one newspaper (its rationale says so),
    not a link between two subjects."""
    return bool(re.search(r"\bsame\b.*\bnewspaper\b",
                          e.get("generator_rationale") or "", re.I))


def _strong_band(onto: Onto4) -> float:
    p = json.loads(v7.EDGES_JSON.read_text(encoding="utf-8"))["params"]
    return float(p["agreement_grading"]["bands"]["strong"][0])


def _walk_direction(e: dict) -> str:
    """The intent under which the live walk crosses the link forward:
    RELATES_TO only under none / effects, causal links forward for effects."""
    return "none" if e["relation"] == "RELATES_TO" else "effects"


# --------------------------------------------------------------------------- #
# Stage 1 — candidates (--mine)
# --------------------------------------------------------------------------- #
def _entity_bridges(idx: dict, files_a: list[str], files_b: list[str],
                    k: int = 10) -> list[dict]:
    """Gazetteer entities (events, works, persons) mentioned in member
    documents of both sub-themes: candidate events for item 1."""
    fa, fb = set(files_a), set(files_b)
    out = []
    for key, e in idx["entities"].items():
        docs = e.get("docs") or {}
        da = [f for f in docs if f in fa]
        db = [f for f in docs if f in fb]
        if da and db:
            out.append({"entity": key, "display": e.get("display"),
                        "kind": e.get("kind"), "df": len(docs),
                        "docs_a": da[:4], "docs_b": db[:4]})
    rank = {"event": 0, "work": 1, "person": 2}
    out.sort(key=lambda r: (rank.get(r["kind"], 3), r["df"]))
    return out[:k]


def mine() -> None:
    onto = Onto4()
    tix, tv, dv = v7._topic_vectors(onto)
    didx = {c: i for i, c in enumerate(sorted(onto.children))}
    idf = v7._person_idf(onto)
    idx = json.loads(ENTITY_INDEX.read_text(encoding="utf-8"))
    band = _strong_band(onto)
    members = lambda c: onto.children[c].get("member_filepaths") or []  # noqa: E731

    links = []
    for e in sorted(onto.causal, key=lambda e: -e["agreement_score"]):
        pairs = []
        for a in onto.kids(e["source"]):
            for b in onto.kids(e["target"]):
                s = v7._shared(onto, a, b, tix, tv, dv, didx, idf)
                s["score"] += 0.2 * (a in (e.get("bridge_children") or [])) \
                    + 0.2 * (b in (e.get("bridge_children") or []))
                pairs.append({"children": [a, b], **s,
                              "bridges": _entity_bridges(idx, members(a), members(b))})
        pairs.sort(key=lambda r: -r["score"])
        links.append({
            "source": e["source"], "target": e["target"],
            "relation": e["relation"], "agreement": e["agreement_score"],
            "strength": e["edge_strength"], "walk_direction": _walk_direction(e),
            "same_source": _same_source(e),
            "qualifies": e["agreement_score"] >= band and not _same_source(e),
            "rationale": e.get("generator_rationale"),
            "shared_topics": e.get("shared_specific_topics") or [],
            "shared_persons": (e.get("shared_persons") or [])[:10],
            "pairs": pairs[:5]})
    single = []
    for pid in onto.parents:
        for a, b in itertools.combinations(onto.kids(pid), 2):
            s = v7._shared(onto, a, b, tix, tv, dv, didx, idf)
            single.append({"parents": [pid], "children": [a, b], **s,
                           "bridges": _entity_bridges(idx, members(a), members(b))})
    single.sort(key=lambda r: -r["score"])
    _write_json(CANDIDATES_JSON, {"strong_band": band, "links": links,
                                  "single": single[:60]})
    REVIEW_DIR.mkdir(exist_ok=True)
    (REVIEW_DIR / "candidates.md").write_text(
        _candidates_md(onto, band, links, single[:40]), encoding="utf-8")
    q = sum(lnk["qualifies"] for lnk in links)
    print(f"{q}/{len(links)} links qualify (agreement ≥ {band:.3f}, not one "
          f"newspaper); {len(single)} sibling pairs → {REVIEW_DIR / 'candidates.md'}")


def _bridge_line(b: dict) -> str:
    return (f"{b['kind']} {b['display']} (in {b['df']} docs): "
            f"{', '.join(Path(f).stem for f in b['docs_a'])} | "
            f"{', '.join(Path(f).stem for f in b['docs_b'])}")


def _candidates_md(onto: Onto4, band: float, links: list, single: list) -> str:
    out = ["# v7_ext candidates (ontology v4.3)\n",
           f"Strong band: agreement ≥ {band:.3f}. Links between two clusters "
           "of one newspaper do not qualify.\n"]
    out.append("\n## Cross-link pairs (source → target, walked forward)\n")
    for lnk in links:
        flag = "QUALIFIES" if lnk["qualifies"] else (
            "one newspaper" if lnk["same_source"] else "below strong band")
        out.append(f"\n### {lnk['source']} -{lnk['relation']}-> {lnk['target']} "
                   f"· agreement {lnk['agreement']:.2f} ({lnk['strength']}) · "
                   f"walk '{lnk['walk_direction']}' · {flag}")
        out.append(f"- Why: {lnk['rationale']}")
        out.append(f"- shared topics: {lnk['shared_topics']} · persons: "
                   f"{lnk['shared_persons']}")
        if not lnk["qualifies"]:
            continue
        for r in lnk["pairs"]:
            a, b = r["children"]
            out.append(f"- pair score {r['score']} · def cos {r['def_cos']} · "
                       f"decades {r['decades']}")
            out.append(f"  - S {_node_line(onto, a)}")
            out.append(f"  - T {_node_line(onto, b)}")
            out.append("  - topics: " + "; ".join(
                f"{x} ≈ {y}" for x, y, _ in r["topics"][:6]))
            for br in r["bridges"][:6]:
                out.append(f"  - bridge {_bridge_line(br)}")
    out.append("\n## Sibling pairs (single-hop)\n")
    for i, r in enumerate(single, 1):
        a, b = r["children"]
        out.append(f"\n### S{i:02d} score {r['score']} · {r['parents'][0]}")
        out.append(f"- C {_node_line(onto, a)}")
        out.append(f"- C {_node_line(onto, b)}")
        for br in r["bridges"][:6]:
            out.append(f"- bridge {_bridge_line(br)}")
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------- #
# Stage 1b — candidate events per strong link (--events)
# --------------------------------------------------------------------------- #
_NAME_RX = re.compile(r"(?<![\wÄÖÜäöüß])[A-ZÄÖÜ][\wäöüßſ]{3,}")


def _names(text: str) -> dict[str, str]:
    """Folded capitalised words (proper nouns and nouns) of a text → the
    first spelling met."""
    out: dict[str, str] = {}
    for m in _NAME_RX.finditer(text):
        out.setdefault(_fold_text(m.group(0)), m.group(0))
    return out


def _term_df() -> dict[str, int]:
    """Corpus files per folded capitalised word (cached)."""
    if TERM_DF_JSON.exists():
        return json.loads(TERM_DF_JSON.read_text(encoding="utf-8"))
    df: collections.Counter = collections.Counter()
    for fp in _corpus_files():
        df.update(_names((REPO_ROOT / fp).read_text(errors="replace")).keys())
    out = {t: n for t, n in df.items() if n <= EVENT_DF_MAX}
    _write_json(TERM_DF_JSON, out)
    return out


def _side_chunks(onto: Onto4, parent: str, df: dict[str, int], n_files: int):
    """Usable chunks of a parent's sub-theme documents: (chunk id, child,
    year, {rare term: idf}, spellings)."""
    from math import log
    from topics_v6 import listlike

    out = []
    for c in onto.kids(parent):
        for fp in onto.children[c].get("member_filepaths") or []:
            yr = _year(fp)
            for ch in _doc(fp).chunks:
                if not CHUNK_MIN_CHARS <= len(ch.text) < MAX_CHUNK_CHARS \
                        or listlike(ch.summary, ch.text):
                    continue
                names = {t: w for t, w in _names(ch.text).items() if t in df}
                if len(names) >= DOC_ANCHORS:
                    out.append((f"{fp}#{ch.index}", c, yr,
                                {t: log(n_files / df[t]) for t in names}, names))
    return out


def _other_work(fa: str, fb: str) -> bool:
    """Two documents of different works; issues of one newspaper count as
    different (each reports its own day), volumes of one book do not."""
    return v6._series(fa) != v6._series(fb) or all(
        f.split("/")[1] == "Zeitung" for f in (fa, fb))


def _event_pairs(src: list, tgt: list, sibling: bool = False):
    """(score, i, j) chunk pairs src[i] × tgt[j] of other works (newspaper
    issues count as other works) that share ≥ DOC_ANCHORS rare words,
    best first, plus the words' chunk counts. Link pairs keep the target's
    year ≥ the source's; sibling pairs (src is tgt) join two different
    sub-themes, each pair once."""
    cdf = collections.Counter(t for side in ((src,) if sibling else (src, tgt))
                              for x in side for t in x[3])
    inv: dict[str, list[int]] = collections.defaultdict(list)
    for j, (_, _, _, w, _) in enumerate(tgt):
        for t in w:
            if cdf[t] <= EVENT_CHUNK_DF:
                inv[t].append(j)
    pairs = []
    for i, (cid, child, yr, w, _) in enumerate(src):
        score: dict[int, float] = collections.defaultdict(float)
        count: collections.Counter = collections.Counter()
        for t, x in w.items():
            for j in inv.get(t, ()):
                score[j] += x
                count[j] += 1
        for j, n in count.items():
            tcid, tchild, tyr = tgt[j][:3]
            fa, fb = cid.partition("#")[0], tcid.partition("#")[0]
            if sibling:
                ok = j > i and tchild != child
            else:
                ok = yr is None or tyr is None or tyr >= yr
            if ok and n >= DOC_ANCHORS and fa != fb and _other_work(fa, fb):
                pairs.append((round(score[j], 1), i, j))
    pairs.sort(reverse=True)
    return pairs, cdf


def _events_md(head: list[str], src: list, tgt: list, pairs: list, cdf,
               tags: tuple[str, str]) -> tuple[list[str], int]:
    """The listing: at most two pairs per document pair, EVENT_PAIRS in all."""
    per_docs: collections.Counter = collections.Counter()
    lines, shown = list(head), 0
    for sc, i, j in pairs:
        a, b = src[i], tgt[j]
        key = (a[0].partition("#")[0], b[0].partition("#")[0])
        if per_docs[key] >= 2:
            continue
        per_docs[key] += 1
        shared = sorted((t for t in set(a[3]) & set(b[3]) if cdf[t] <= EVENT_CHUNK_DF),
                        key=lambda t: -a[3][t])
        rx = _term_rx([a[4][t] for t in shared[:6]])
        lines.append(f"\n## E{shown + 1:02d} score {sc} · shared: "
                     + ", ".join(a[4][t] for t in shared[:12]))
        for tag, (cid, child, yr, _, _) in zip(tags, (a, b)):
            ch = _chunk(cid)
            lines.append(f"- {tag} `{cid}` · {yr} · {child} · {len(ch.text)} chars — "
                         f"{ch.summary}")
            lines.append("  > " + " ".join(v7._window(ch.text, rx).split())[:700])
        shown += 1
        if shown >= EVENT_PAIRS:
            break
    return lines, shown


def events() -> None:
    """Per strong link: chunk pairs (source side → target side of the same
    or a later year, other works or newspaper issues, both under
    MAX_CHUNK_CHARS) that share at least DOC_ANCHORS rare capitalised words
    (in at most EVENT_DF_MAX corpus files and EVENT_CHUNK_DF of the link's
    chunks), ranked by the summed idf of the shared words; at most two pairs
    per document pair. The author reads them for events that connect the
    passages and turns the shared words into anchor groups."""
    onto = Onto4()
    band = _strong_band(onto)
    df = _term_df()
    n_files = len(_corpus_files())
    REVIEW_DIR.mkdir(exist_ok=True)
    for e in sorted(onto.causal, key=lambda e: -e["agreement_score"]):
        if e["agreement_score"] < band or _same_source(e):
            continue
        src = _side_chunks(onto, e["source"], df, n_files)
        tgt = _side_chunks(onto, e["target"], df, n_files)
        pairs, cdf = _event_pairs(src, tgt)
        lines, shown = _events_md(
            [f"# Candidate events — {e['source']} -{e['relation']}-> {e['target']}",
             f"agreement {e['agreement_score']:.2f} · walk '{_walk_direction(e)}' · "
             f"{len(src)} source / {len(tgt)} target chunks · {len(pairs)} pairs "
             f"with ≥ {DOC_ANCHORS} shared rare words",
             f"Why: {e.get('generator_rationale')}"], src, tgt, pairs, cdf, ("S", "T"))
        out = REVIEW_DIR / f"events_{e['source']}__{e['target']}.md"
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"{e['source']} → {e['target']}: {len(pairs)} pairs, {shown} listed → {out.name}")


def sibling_events() -> None:
    """Single-hop candidates (user, 2026-11-08: part of the set joins two
    sibling sub-themes of one parent): per parent with ≥ 2 sub-themes, chunk
    pairs from two different sub-themes under the --events rules (no year
    order). Writes events_sib_<parent>.md and the per-parent counts to
    events_sib_index.md."""
    onto = Onto4()
    df = _term_df()
    n_files = len(_corpus_files())
    REVIEW_DIR.mkdir(exist_ok=True)
    index = []
    for pid in sorted(onto.parents):
        if len(onto.kids(pid)) < 2:
            continue
        side = _side_chunks(onto, pid, df, n_files)
        pairs, cdf = _event_pairs(side, side, sibling=True)
        if not pairs:
            index.append((0, 0, pid))
            continue
        lines, shown = _events_md(
            [f"# Candidate sibling events — {pid}",
             f"{len(onto.kids(pid))} sub-themes · {len(side)} chunks · {len(pairs)} "
             f"pairs with ≥ {DOC_ANCHORS} shared rare words"]
            + [f"- {_node_line(onto, c)}" for c in onto.kids(pid)],
            side, side, pairs, cdf, ("A", "B"))
        (REVIEW_DIR / f"events_sib_{pid}.md").write_text("\n".join(lines) + "\n",
                                                        encoding="utf-8")
        index.append((len(pairs), shown, pid))
    index.sort(reverse=True)
    (REVIEW_DIR / "events_sib_index.md").write_text(
        "# Sibling candidate events per parent\n\n| Parent | Pairs | Listed |\n|---|---|---|\n"
        + "".join(f"| {p} | {n} | {k} |\n" for n, k, p in index), encoding="utf-8")
    print(f"{sum(1 for n, *_ in index if n)} parents with sibling pairs → "
          f"{REVIEW_DIR / 'events_sib_index.md'}")


# --------------------------------------------------------------------------- #
# Stage 2 — multi-anchor grounding (--ground)
# --------------------------------------------------------------------------- #
def _anchor_chunks(fp: str, rxs: list[re.Pattern], min_a: int
                   ) -> list[tuple[int, list[int], str, str]]:
    """(chunk index, anchor groups hit, summary, text) of fp's chunks under
    ``MAX_CHUNK_CHARS`` that carry at least ``min_a`` groups, most groups
    first."""
    out = []
    for ch in _doc(fp).chunks:
        if not CHUNK_MIN_CHARS <= len(ch.text) < MAX_CHUNK_CHARS:
            continue
        g = _hit_groups(ch.text, rxs)
        if len(g) >= min_a:
            out.append((ch.index, g, ch.summary, ch.text))
    out.sort(key=lambda r: (-len(r[1]), r[0]))
    return out


def _volume_lines(fp: str, rxs: list[re.Pattern], min_a: int) -> list[str]:
    """How the event's anchors spread over the work's other volumes."""
    lines = []
    for sib in _series_files(fp)[:40]:
        hits = _anchor_chunks(sib, rxs, min_a)
        if hits:
            best = ", ".join(f"#{i} ({len(g)})" for i, g, *_ in hits[:5])
            lines.append(f"  - other volume `{sib}`: {len(hits)} chunks with ≥ "
                         f"{min_a} anchors — {best}")
    return lines or ["  - no other volume carries the anchors"]


def ground(only: list[str] | None = None) -> None:
    """Per slot (``<parts>/<slot>/slot.json``): the member documents' chunks
    under MAX_CHUNK_CHARS that carry at least CHUNK_ANCHORS of the event's
    anchor groups (most groups first; documents whose chunks carry fewer
    than DOC_ANCHORS groups are left out) and the spread over the other volumes; once the slot lists
    its ``chunks``, the packet shows the picks and ``--ground`` stores them
    as the slot's contexts (v7 layout)."""
    onto = Onto4()
    sids = _sids(only)
    REVIEW_DIR.mkdir(exist_ok=True)
    for sid in sids:
        s = _get(sid, "slot")
        groups = _groups(s["anchor_terms"])
        rxs = _group_rxs(groups)
        win_rx = _term_rx([t for g in groups for t in g])
        min_a = CHUNK_ANCHORS
        lines = [f"# {sid} — {s['mode']} · {s['question_type']}",
                 f"event: {s.get('event')}",
                 f"anchor groups: {groups} (≥ {min_a} per chunk, ≥ {DOC_ANCHORS} "
                 f"per document, ≥ {SHARED_ANCHORS} shared; chunks < "
                 f"{MAX_CHUNK_CHARS} chars)"]
        if s["mode"] == "link":
            e = onto.link_between(*s["parents"])
            lines.append(f"link: {e['source']} -{e['relation']}-> {e['target']} "
                         f"· agreement {e['agreement_score']:.2f} · walk "
                         f"'{_walk_direction(e)}' — {e.get('generator_rationale')}")
        for p in s["parents"]:
            lines.append(f"- P {_node_line(onto, p)}")
        ctxs = []
        for k, c in enumerate(s["children"]):
            doc_tag = f"K{k + 1}"
            role = ("source" if k == 0 else "target") if s["mode"] == "link" else "sibling"
            lines.append(f"\n## {doc_tag} ({role}) child {_node_line(onto, c)}")
            picks = (s.get("chunks") or {}).get(c) or []
            files = [] if picks else ((s.get("docs") or {}).get(c)
                                      or onto.children[c].get("member_filepaths") or [])
            for fp in files:
                hits = _anchor_chunks(fp, rxs, min_a)
                if len(set().union(*(g for _, g, *_ in hits))) < DOC_ANCHORS:
                    continue
                d = _doc(fp)
                lines.append(f"\n### {fp} · {d.title} · {d.author} · {_year(fp)} "
                             f"· {len(hits)} chunks with ≥ {min_a} anchors")
                lines += _volume_lines(fp, rxs, min_a)
                for idx_, g, summ, text in hits[:s.get("max_chunks", 4)]:
                    lines.append(f"\n#### `{fp}#{idx_}` (groups {g}) — {summ}\n\n"
                                 f"{v7._window(text, win_rx)}")
            for j, cid in enumerate(picks):
                fp = cid.partition("#")[0]
                ch = _chunk(cid)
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
                             f"{_year(fp)} (groups {_hit_groups(ch.text, rxs)}) — "
                             f"{ch.summary}\n\n{v7._window(ch.text, win_rx)}")
            if picks:
                lines += _volume_lines(picks[0].partition("#")[0], rxs, min_a)
        if ctxs:
            _put(sid, "contexts", ctxs)
        (REVIEW_DIR / f"packet_{sid}.md").write_text("\n".join(lines) + "\n",
                                                    encoding="utf-8")
    print(f"{len(sids)} packets → {REVIEW_DIR}/packet_*.md")


# --------------------------------------------------------------------------- #
# Stage 3 — the Generator's prompt over the gold chunks (--prompt)
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=None)
def _snapshot():
    """The v4.3 graph as the live GraphStore holds it, from the build
    artifacts (nodes, causal links, RELATES_TO)."""
    from agents.graph_walk import RELATED_REL, GraphSnapshot

    nodes = {}
    for n in json.loads(v7.NODES_JSON.read_text(encoding="utf-8"))["nodes"]:
        n = dict(n)
        n["granularity"] = "child" if n.get("granularity") == "child" else None
        nodes[n["concept_id"]] = n
    parents = [c for c, n in nodes.items() if not n["granularity"]]
    children_of = {p: [c for c in nodes[p].get("child_theme_ids") or [] if c in nodes]
                   for p in parents}
    for p, ks in children_of.items():
        for c in ks:
            nodes[c]["parent_concept"] = p
    node_to_files = {c: list(n.get("member_filepaths") or []) for c, n in nodes.items()}
    file_to_nodes: dict[str, list[str]] = {}
    for c, fs in node_to_files.items():
        for f in fs:
            file_to_nodes.setdefault(f, []).append(c)
    co, rel = {}, {}
    for e in json.loads(v7.EDGES_JSON.read_text(encoding="utf-8"))["edges"]:
        w = float(e["agreement_score"])
        if e["relation"] == RELATED_REL:
            rel.setdefault(e["source"], []).append((e["target"], w, e))
        else:
            co.setdefault(e["source"], []).append((e["target"], e["relation"], w, e))
    return GraphSnapshot(
        nodes=nodes, parents=parents, children=[c for c in nodes if c not in parents],
        children_of=children_of,
        parent_of={c: p for p, ks in children_of.items() for c in ks},
        causal_out=co, file_to_nodes=file_to_nodes, node_to_files=node_to_files,
        edges=[], related=rel)


@lru_cache(maxsize=None)
def _generator():
    """The pipeline's Generator methods (prompt assembly, excerpts) without
    building the pipeline."""
    from agents.orchestrator import AgenticPipeline

    class _Gen(AgenticPipeline):
        def __init__(self):  # noqa: D401 — no retrievers, no LLM
            pass

    return _Gen()


def _topics_of(fp: str) -> list[str]:
    head = (REPO_ROOT / fp).read_text(errors="replace").split("\n### ", 1)[0]
    m = re.search(r"^## Topics:[ \t]*(.*)$", head, flags=re.M)
    return [t.strip() for t in m.group(1).split(",") if t.strip()] if m else []


def render_prompt(item: dict, ctxs: list[dict]) -> dict:
    """The Generator's system + user prompt over the item's gold chunks, as
    the test runs build it (graph context on, ``CONCISE_INSTRUCTION``
    appended). Sub-questions = the steps that read a document; a chunk
    belongs to the first step that quotes it."""
    from agents.graph_retriever_agent import GraphRetrieverAgent
    from agents.reasoning_context import build_reasoning_context
    from run_v7 import CONCISE_INSTRUCTION

    d = normalize_draft(json.loads(json.dumps(item)))
    by_cid = {c["cid"]: c for c in ctxs}
    todos, chunks, seen = [], [], set()
    for st in d["steps"]:
        cids = [e["ctx"] for e in st.get("evidence") or [] if e.get("ctx") in by_cid]
        if not cids:
            continue
        ti = len(todos)
        todos.append({"todo": st["question"].strip(), "graph": {}})
        for cid in dict.fromkeys(cids):
            if cid in seen:
                continue
            seen.add(cid)
            c = by_cid[cid]
            card = GraphRetrieverAgent.file_card(c["file"])
            chunks.append({
                "id": c["file"], "chunk_index": int(c["chunk_id"].rpartition("#")[2]),
                "text_chunk": _chunk(c["chunk_id"]).text,
                "title": card.get("title") or c["title"],
                "author": card.get("author") or c["author"],
                "year": card.get("year") or c["year"],
                "category": card.get("category") or "",
                "topics": _topics_of(c["file"]), "todo_index": ti, "_cid": cid})
    gen = _generator()
    query = d["question"].strip()
    # a live run fills the Generator's slots with other chunks too: the gold
    # chunks share the evidence budget with filler of the median run length
    filler = [{"text_chunk": "x" * GEN_FILL_CHARS}] * max(
        0, gen._BEST_CHUNKS_K - len(chunks))
    shown = dict(zip((c["_cid"] for c in chunks),
                     gen._excerpts(chunks + filler, query)))
    rc = build_reasoning_context(todos, chunks, _snapshot(),
                                 excerpt=lambda c: shown[c["_cid"]])
    best = [chunks[i] for i in rc.order]
    system, user = gen._generation_prompts(query, best, None, None, rc)
    return {"query": query, "system": system + CONCISE_INSTRUCTION, "user": user,
            "order": [c["_cid"] for c in best],
            "chunk_ids": [by_cid[c["_cid"]]["chunk_id"] for c in best],
            "excerpts": {c["_cid"]: shown[c["_cid"]] for c in best}}


def prompt(only: list[str] | None = None) -> None:
    _, _, ctxs, items = _load(only)
    REVIEW_DIR.mkdir(exist_ok=True)
    for sid, it in items.items():
        p = render_prompt(it, ctxs[sid])
        _put(sid, "prompt", p)
        numbering = "\n".join(f"[{n}] = {cid} · `{ch}`" for n, (cid, ch)
                              in enumerate(zip(p["order"], p["chunk_ids"]), 1))
        (REVIEW_DIR / f"genprompt_{sid}.md").write_text(
            f"# Generator prompt — {sid}\n\n## [n] numbering\n{numbering}\n\n"
            f"## SYSTEM\n\n{p['system']}\n\n## USER\n\n{p['user']}\n",
            encoding="utf-8")
    print(f"{len(items)} Generator prompts → {REVIEW_DIR}/genprompt_*.md")


# --------------------------------------------------------------------------- #
# Stage 4 — checks (--check)
# --------------------------------------------------------------------------- #
CITE_RX = re.compile(r"\[(\d+)\]")
_ABBREV = re.compile(r"(?:\b(?:z|d|u|v|bzw|ca|Dr|S|Nr|vgl|St|Bd|Jh|Chr|geb|gest|"
                     r"Hr|Hn|Fr|ff|f|Kap|Abs|Art|Anm|Prof|sog|usw|etc|[A-ZÄÖÜ])\.|\d\.)$")


def strip_cites(a: str) -> str:
    a = re.sub(r"\s*(?:\[\d+\]\s*)+", " ", a)
    return re.sub(r"\s+([.,;:!?])", r"\1", " ".join(a.split())).strip()


def sentences(a: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-ZÄÖÜ„\"])", " ".join(a.split()))
    out: list[str] = []
    for p in parts:
        if out and _ABBREV.search(out[-1]):
            out[-1] += " " + p
        else:
            out.append(p)
    return [s for s in out if s.strip()]


def answer_problems(item: dict, prompt_rec: dict | None) -> list[str]:
    """Item 3: the gold answer follows the Generator prompt — 4–8 sentences,
    [n] citations into the prompt's numbering on (nearly) every sentence,
    every gold chunk cited, 3–6 short key points with citations; every quote
    lies in the excerpt the Generator sees."""
    errs = []
    if not prompt_rec:
        return ["no Generator prompt rendered (run --prompt)"]
    n = len(prompt_rec["order"])
    a = item.get("answer") or ""
    sents = sentences(a)
    lo, hi = SENTENCES
    if not lo <= len(sents) <= hi:
        errs.append(f"answer has {len(sents)} sentences (needs {lo}–{hi})")
    uncited = [s[:60] for s in sents if not CITE_RX.search(s)]
    if len(uncited) > 1:
        errs.append(f"{len(uncited)} sentences without [n]: {uncited}")
    cited = {int(x) for x in CITE_RX.findall(a)}
    if bad := sorted(c for c in cited if not 1 <= c <= n):
        errs.append(f"citations outside [1]–[{n}]: {bad}")
    if miss := sorted(set(range(1, n + 1)) - cited):
        errs.append(f"gold chunks never cited: {miss}")
    kps = item.get("key_points") or []
    if not KEY_POINTS[0] <= len(kps) <= KEY_POINTS[1]:
        errs.append(f"{len(kps)} key points (needs {KEY_POINTS[0]}–{KEY_POINTS[1]})")
    for kp in kps:
        if len(kp.get("point", "")) > KEY_POINT_CHARS:
            errs.append(f"key point too long: {kp.get('point', '')[:60]}…")
        cs = kp.get("cites") or []
        if not cs or any(not 1 <= c <= n for c in cs):
            errs.append(f"key point without valid cites: {kp.get('point', '')[:60]}…")
    d = normalize_draft(json.loads(json.dumps(item)))
    for e in d.get("evidence") or []:
        ex = prompt_rec["excerpts"].get(e["ctx"])
        if ex is not None and not quote_found(e["quote"], ex):
            errs.append(f"quote outside the Generator's excerpt of {e['ctx']}: "
                        f"„{e['quote'][:60]}…“")
    return errs


def anchor_problems(s: dict, ctxs: list[dict]) -> list[str]:
    """Items 1 + 6: every evidence chunk stays under MAX_CHUNK_CHARS and
    carries ≥ CHUNK_ANCHORS groups, each document's evidence ≥ DOC_ANCHORS,
    and the two documents' evidence shares ≥ SHARED_ANCHORS groups."""
    groups = _groups(s["anchor_terms"])
    rxs = _group_rxs(groups)
    errs, per_doc = [], collections.defaultdict(set)
    if len(groups) < SHARED_ANCHORS:
        errs.append(f"only {len(groups)} anchor groups (needs ≥ {SHARED_ANCHORS})")
    for c in ctxs:
        text = _chunk(c["chunk_id"]).text
        if len(text) >= MAX_CHUNK_CHARS:
            errs.append(f"{c['cid']} has {len(text)} chars (gold chunks < "
                        f"{MAX_CHUNK_CHARS}); pick another passage")
        g = _hit_groups(text, rxs)
        per_doc[c["doc"]].update(g)
        if len(g) < CHUNK_ANCHORS:
            errs.append(f"{c['cid']} carries {len(g)} anchor groups (needs {CHUNK_ANCHORS})")
    for doc, g in sorted(per_doc.items()):
        if len(g) < DOC_ANCHORS:
            errs.append(f"{doc}'s evidence carries {len(g)} anchor groups "
                        f"(needs {DOC_ANCHORS})")
    docs = list(per_doc.values())
    if len(docs) >= 2:
        shared = set.intersection(*docs)
        if len(shared) < SHARED_ANCHORS:
            errs.append(f"the documents share {len(shared)} anchor groups "
                        f"(needs {SHARED_ANCHORS}): {[groups[i] for i in shared]}")
    return errs


def _step_constraints(item: dict) -> list[tuple[int, list[list[str]]]]:
    d = normalize_draft(json.loads(json.dumps(item)))
    return [(i, _groups(st.get("constraints") or []))
            for i, st in enumerate(d["steps"]) if st.get("doc")]


def constraint_problems(item: dict, ctxs: list[dict]) -> list[str]:
    """Item 2 (form): ≥ 2 constraint groups per document step, no bare
    years, each stated in the question (a hidden bridge excepted) and found
    in the step's gold chunks."""
    errs = []
    d = normalize_draft(json.loads(json.dumps(item)))
    qf = _fold_text(d["question"])
    bridge = _fold_text(item.get("bridge") or "")
    by_cid = {c["cid"]: c for c in ctxs}
    for i, groups in _step_constraints(item):
        st = d["steps"][i]
        if len(groups) < MIN_CONSTRAINTS:
            errs.append(f"step {i + 1}: {len(groups)} constraint groups "
                        f"(needs {MIN_CONSTRAINTS})")
        texts = [_chunk(by_cid[e["ctx"]]["chunk_id"]).text
                 for e in st.get("evidence") or [] if e.get("ctx") in by_cid]
        for g in groups:
            if all(re.fullmatch(r"[\d\s./–-]+", t) for t in g):
                errs.append(f"step {i + 1}: constraint {g} is a bare date")
            if not any(v in qf or (bridge and v in bridge)
                       for t in g for v in _variants(t)):
                errs.append(f"step {i + 1}: constraint {g} is not stated in the question")
            rx = _term_rx(g)
            if not any(rx.search(t) for t in texts):
                errs.append(f"step {i + 1}: constraint {g} is not in its gold chunks")
    return errs


def _cooccur(text: str, rxs: list[re.Pattern], span: int = COOCCUR_CHARS) -> bool:
    """All groups match within one window of ``span`` characters (a chunk
    of 100k+ characters carries unrelated terms far apart)."""
    hits = [[m.start() for m in rx.finditer(text)] for rx in rxs]
    if not all(hits):
        return False
    anchor = min(hits, key=len)
    return any(all(any(abs(p - q) <= span for q in h) for h in hits) for p in anchor)


def uniqueness_scan(items: dict, ctxs: dict) -> dict[tuple[str, int], list[str]]:
    """Items 2 + 4: for every document step, the chunks of the WHOLE corpus
    (other volumes and issues included) that carry all its constraint groups
    within ``COOCCUR_CHARS`` (tables of contents and registers do not count)
    and are not the step's own gold chunks. One pass over the corpus: a
    folded-substring prefilter per file, then the exact term patterns per
    chunk."""
    jobs = []
    for sid, it in items.items():
        d = normalize_draft(json.loads(json.dumps(it)))
        by_cid = {c["cid"]: c for c in ctxs.get(sid, [])}
        for i, groups in _step_constraints(it):
            if not groups:
                continue
            own = {by_cid[e["ctx"]]["chunk_id"] for e in d["steps"][i].get("evidence") or []
                   if e.get("ctx") in by_cid}
            jobs.append(((sid, i), [set().union(*(_variants(t) for t in g)) for g in groups],
                         _group_rxs(groups), own))
    from topics_v6 import listlike   # contents, registers: terms without the content

    out = {key: [] for key, *_ in jobs}
    for fp in _corpus_files():
        folded = _fold_text((REPO_ROOT / fp).read_text(errors="replace"))
        live = [j for j in jobs if all(any(v in folded for v in vs) for vs in j[1])]
        if not live:
            continue
        for ch in _doc(fp).chunks:
            cid = f"{fp}#{ch.index}"
            for key, _, rxs, own in live:
                if cid not in own and _cooccur(ch.text, rxs) \
                        and not listlike(ch.summary, ch.text):
                    out[key].append(cid)
    return out


@lru_cache(maxsize=None)
def _child_def_vectors():
    onto = Onto4()
    _, _, dv = v7._topic_vectors(onto)
    return {c: dv[i] for i, c in enumerate(sorted(onto.children))}


def _text_matching(texts: list[str]):
    from agents.llm import get_dense_embedder

    emb = get_dense_embedder()
    emb._embed_local(["x"], "text-matching")
    return emb._st_model.encode(texts, task="text-matching", prompt_name="text-matching",
                                normalize_embeddings=True, batch_size=32)


def _replay(question: str, seeds: list[str], direction: str):
    """The live v4.3 walk for one sub-question, offline: (node masses,
    cos(question, file Description) per file, parent vector scores)."""
    from agents.graph_retriever_agent import concept_scores
    from agents.graph_walk import (GraphWalker, child_file_relevance,
                                   parent_file_relevance, query_file_cosines)
    from agents.llm import get_dense_embedder

    snap = _snapshot()
    qv = get_dense_embedder().embed_query(question)
    qcos = query_file_cosines(qv)
    walker = GraphWalker(type("S", (), {"snapshot": lambda self, refresh=False: snap})())
    m = walker.ppr(seeds, child_file_relevance(snap, qcos), direction=direction,
                   related_relevance=parent_file_relevance(snap, qcos),
                   related_mode="query")
    return m, qcos, dict(concept_scores(qv, "parent"))


def _rank(scores: dict[str, float], key: str, pool) -> int | None:
    xs = sorted((x for x in pool if scores.get(x, 0) > 0), key=lambda x: -scores[x])
    return xs.index(key) + 1 if key in xs else None


def reach_diagnostics(onto: Onto4, s: dict, item: dict, ctxs: list[dict]) -> tuple[list[str], list[dict]]:
    """Items 5 + 6, per document step: the sub-theme's definition rank (all
    sub-themes, siblings), the walk replay from the step's seed (its own
    parent; for a link's target step the link's SOURCE alone): the
    sub-theme's mass rank among all sub-themes (pool = CHILD_REFLECT_POOL)
    and the document's rank in its sub-theme by cos(question, Description)
    (shortlist = FILE_SCORE_SLOTS); the parent's vector-nomination rank."""
    from agents.graph_retriever_agent import CHILD_REFLECT_POOL, FILE_SCORE_SLOTS

    d = normalize_draft(json.loads(json.dumps(item)))
    by_doc = {c["doc"]: c for c in ctxs}
    steps = [(i, st) for i, st in enumerate(d["steps"]) if st.get("doc") in by_doc]
    defs = _child_def_vectors()
    qvecs = _text_matching([st["question"] for _, st in steps])
    errs, diag = [], []
    link = onto.link_between(*s["parents"]) if s["mode"] == "link" else None
    snap = _snapshot()
    for (i, st), qv in zip(steps, qvecs):
        c = by_doc[st["doc"]]
        child, fp = c["node"], c["file"]
        parent = snap.parent_of[child]
        sib = onto.kids(parent)
        cos = {k: float(defs[k] @ qv) for k in defs}
        def_rank = _rank(cos, child, list(defs))
        sib_rank = _rank(cos, child, sib)
        target_side = bool(link) and parent == link["target"]
        seeds = [link["source"]] if target_side else [parent]
        direction = _walk_direction(link) if target_side else "none"
        m, qcos, vscores = _replay(st["question"], seeds, direction)
        pool_rank = _rank(m, child, snap.children)
        members = onto.children[child].get("member_filepaths") or []
        file_rank = _rank({f: qcos.get(f, 0.0) for f in members}, fp, members)
        vec_rank = _rank(vscores, parent, snap.parents)
        rec = {"step": i + 1, "doc": st["doc"], "child": child,
               "side": "target" if target_side else ("source" if link else "sibling"),
               "seeds": seeds, "direction": direction,
               "def_rank": def_rank, "sib_rank": sib_rank, "n_sib": len(sib),
               "pool_rank": pool_rank, "file_rank": file_rank, "n_files": len(members),
               "parent_mass": round(m.get(parent, 0.0), 4), "vec_rank": vec_rank}
        diag.append(rec)
        tag = f"step {i + 1} ({rec['side']})"
        if def_rank is None or def_rank > DEF_RANK_MAX:
            errs.append(f"{tag}: sub-theme definition rank {def_rank}/191 (> {DEF_RANK_MAX})")
        if len(sib) > 1 and (sib_rank is None or sib_rank > SIB_RANK_MAX):
            errs.append(f"{tag}: sub-theme rank {sib_rank}/{len(sib)} among its siblings")
        if pool_rank is None or pool_rank > CHILD_REFLECT_POOL:
            errs.append(f"{tag}: walk from {seeds} puts the sub-theme at {pool_rank} "
                        f"(pool {CHILD_REFLECT_POOL})")
        if file_rank is None or file_rank > FILE_SCORE_SLOTS:
            errs.append(f"{tag}: document rank {file_rank}/{len(members)} in its "
                        f"sub-theme (shortlist {FILE_SCORE_SLOTS})")
        if not target_side and (vec_rank is None or vec_rank > VEC_RANK_MAX):
            errs.append(f"{tag}: parent vector rank {vec_rank} (> {VEC_RANK_MAX})")
    if link:
        sides = [r["side"] for r in diag]
        if sides[:2] != ["source", "target"]:
            errs.append(f"link item: steps must read source then target, got {sides}")
        yrs = {r["side"]: by_doc[r["doc"]]["year"] for r in diag}
        if yrs.get("source") and yrs.get("target") and yrs["target"] < yrs["source"]:
            errs.append(f"link item: the target-side work ({yrs['target']}) is older "
                        f"than the source-side work ({yrs['source']})")
    return errs, diag


def _named_target(question: str, ctx: dict) -> list[str]:
    """Item 6: the target side is reached through the event, so the question
    names neither the target work's title (its main part) nor its author."""
    errs = []
    short = re.split(r"\s+[–—-]\s+|:\s|\.\s|,\s|\s\(", ctx["title"] or "")[0]
    if len(short) >= 6 and _fold_text(short) in _fold_text(question):
        errs.append(f"the question names the target-side work «{short}»; "
                    "reach it through the event")
    if v6._named_ctx_authors(question, [ctx]):
        errs.append(f"the question names the target-side author {ctx['author']}")
    return errs


def item_problems(onto: Onto4, s: dict, ctxs: list[dict], item: dict,
                  prompt_rec: dict | None) -> tuple[list[str], dict]:
    """All checks of one item (the uniqueness scan runs corpus-wide in
    ``check``)."""
    base = dict(item, answer=strip_cites(item.get("answer") or ""))
    errs = [e for e in v7.item_problems(onto, s, ctxs, base)
            if not e.startswith("Antwort zu lang")]      # 4–8 sentences rule instead
    if s["mode"] == "link":
        e = onto.link_between(*s["parents"])
        if e is None or e["source"] != s["parents"][0]:
            errs.append("link slot: parents must be [source, target] of a v4.3 link")
        elif e["agreement_score"] < _strong_band(onto) or _same_source(e):
            errs.append("link slot: the link is not strong (or joins one newspaper)")
        target = next((c for c in ctxs if c["doc"] == "K2"), None)
        if target:
            errs += _named_target(item["question"], target)
    elif s["mode"] == "single-hop":
        kids = onto.kids(s["parents"][0]) if len(s["parents"]) == 1 else []
        if len(s["children"]) != 2 or len(set(s["children"])) != 2 \
                or any(c not in kids for c in s["children"]):
            errs.append("sibling slot: one parent and two of its sub-themes")
        files = {c["doc"]: c["file"] for c in ctxs}
        if len(files) == 2 and not _other_work(*files.values()):
            errs.append("sibling slot: the two documents are volumes of one work")
    else:
        errs.append(f"mode {s['mode']!r}: use 'link' or 'single-hop'")
    errs += anchor_problems(s, ctxs)
    errs += constraint_problems(item, ctxs)
    if prompt_rec and render_prompt(item, ctxs)["user"] != prompt_rec.get("user"):
        errs.append("the Generator prompt is stale (question, steps or chunks "
                    "changed): run --prompt and re-check the answer's [n]")
    errs += answer_problems(item, prompt_rec)
    reach_errs, diag = reach_diagnostics(onto, s, item, ctxs)
    return errs + reach_errs, {"reach": diag}


def _load(only: list[str] | None = None) -> tuple[Onto4, dict, dict, dict]:
    """(ontology, slots, contexts, items) of the slots that have an item."""
    onto = Onto4()
    sids = _sids(only, need="item")
    return (onto, {s: _get(s, "slot") for s in sids},
            {s: _get(s, "contexts", []) for s in sids},
            {s: _get(s, "item") for s in sids})


@contextlib.contextmanager
def _check_slot():
    """One of CHECK_SLOTS machine-wide slots: the checks of parallel authors
    queue instead of exhausting the memory."""
    import fcntl
    import time

    PARTS_DIR.mkdir(exist_ok=True)
    fhs = [open(PARTS_DIR / f".check{i}.lock", "w") for i in range(CHECK_SLOTS)]
    try:
        while True:
            for fh in fhs:
                try:
                    fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                yield
                return
            time.sleep(2)
    finally:
        for fh in fhs:
            fh.close()


def check(only: list[str] | None = None) -> bool:
    with _check_slot():
        return _check(only)


def _check(only: list[str] | None = None) -> bool:
    onto, slots, ctxs, items = _load(only)
    competitors = uniqueness_scan(items, ctxs)
    ok = True
    for sid, it in items.items():
        errs, diag = item_problems(onto, slots[sid], ctxs[sid], it, _get(sid, "prompt"))
        for (s_id, i), comp in competitors.items():
            if s_id == sid and comp:
                errs.append(f"step {i + 1}: {len(comp)} other chunks carry all its "
                            f"constraints: {comp[:5]}")
        diag["competitors"] = {str(i + 1): comp for (s_id, i), comp in competitors.items()
                               if s_id == sid}
        diag["problems"] = errs
        diag["fingerprint"] = _fingerprint(sid)
        _put(sid, "check", diag)
        print(f"{sid}: {'ok' if not errs else 'FAIL'}")
        for e in errs:
            print("   -", e)
        for r in diag["reach"]:
            print(f"   · step {r['step']} {r['side']}: def {r['def_rank']}/191, sib "
                  f"{r['sib_rank']}/{r['n_sib']}, walk {r['seeds']} → pool rank "
                  f"{r['pool_rank']}, doc {r['file_rank']}/{r['n_files']}, parent "
                  f"vector rank {r['vec_rank']}")
        ok &= not errs
    return ok


# --------------------------------------------------------------------------- #
# Stage 5 — emission (--emit)
# --------------------------------------------------------------------------- #
def emit() -> None:
    onto, slots, ctxs, items = _load()
    rows = []
    for sid, it in items.items():
        chk = _get(sid, "check") or {}
        if chk.get("problems") != [] or chk.get("fingerprint") != _fingerprint(sid):
            raise SystemExit(f"{sid} has not passed --check in its current state")
        s, p = slots[sid], _get(sid, "prompt")
        base = dict(it, answer=strip_cites(it["answer"]))
        r = v7._row(onto, s, ctxs[sid], base)
        r["id"] = "v7x-" + r["id"].split("-", 1)[1]
        r["set"] = "v7_ext"
        r["source"] = r["source"].replace("ontology-v4.3:", "ontology-v4.3-ext:")
        num = dict(enumerate(p["chunk_ids"], 1))
        r["gold_answer_cited"] = it["answer"].strip()
        r["gold_key_points"] = json.dumps(
            [{"point": kp["point"], "chunk_ids": [num[c] for c in kp["cites"]]}
             for kp in it["key_points"]], ensure_ascii=False)
        r["anchor_event"] = s.get("event", "")
        r["anchor_terms"] = json.dumps(_groups(s["anchor_terms"]), ensure_ascii=False)
        link = onto.link_between(*s["parents"]) if s["mode"] == "link" else None
        r["traversal_link"] = (f"{link['source']}-{link['relation']}->{link['target']}"
                               if link else "")
        r["linking_entity_kind"] = s.get("linking_entity_kind", "event")
        r["verification"] = ("checks=deterministic;traversal="
                             + ("link-forward" if link else "single-hop")
                             + ";ontology=v4_3;unique=corpus;reach=walk-replay;"
                             "answer=generator-prompt-concise")
        r["_reach"] = chk["reach"]
        r["_numbering"] = p["chunk_ids"]
        rows.append(r)
    rows.sort(key=lambda r: (r["difficulty"], r["question_type"], r["id"]))
    with OUT_CSV.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS_EXT, quoting=csv.QUOTE_ALL)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in FIELDS_EXT})
    with OUT_JSONL.open("w", encoding="utf-8") as fh:
        for r in rows:
            j = {k: r[k] for k in FIELDS_EXT}
            j["decomposition"] = r["_decomposition"]
            j["slot_id"] = r["_slot_id"]
            j["contexts"] = r["_contexts"]
            j["absent_terms"] = []
            j["traversal_mode"] = r["_mode"]
            j["shared_properties"] = r["_shared"]
            j["gold_key_points"] = json.loads(r["gold_key_points"])
            j["citation_numbering"] = r["_numbering"]
            j["reach"] = r["_reach"]
            fh.write(json.dumps(j, ensure_ascii=False) + "\n")
    rep = {
        "items": len(rows),
        "by_mode": collections.Counter(r["_mode"] for r in rows),
        "by_type": collections.Counter(r["question_type"] for r in rows),
        "by_path_kind": collections.Counter(r["ontology_path_kind"] for r in rows),
        "links": collections.Counter(r["traversal_link"] for r in rows if r["traversal_link"]),
        "gold_chunks": sum(len(r["gold_chunk_ids"].split("|")) for r in rows),
        "answer_sentences": collections.Counter(
            len(sentences(r["gold_answer"])) for r in rows),
    }
    _write_json(REPORT_JSON, rep)
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    print(f"→ {OUT_CSV}, {OUT_JSONL}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mine", action="store_true")
    ap.add_argument("--events", action="store_true")
    ap.add_argument("--sibling-events", action="store_true")
    ap.add_argument("--ground", action="store_true")
    ap.add_argument("--prompt", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--emit", action="store_true")
    ap.add_argument("--only", nargs="*", help="these slot ids only (--ground / --prompt / --check)")
    a = ap.parse_args()
    if a.mine:
        mine()
    if a.events:
        events()
    if a.sibling_events:
        sibling_events()
    if a.ground:
        ground(a.only)
    if a.prompt:
        prompt(a.only)
    if a.check:
        sys.exit(0 if check(a.only) else 1)
    if a.emit:
        emit()


if __name__ == "__main__":
    main()

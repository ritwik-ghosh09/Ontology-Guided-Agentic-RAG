"""Build the v6 evaluation sets (Evaluation.md, Part V6).

Two sets, both grounded in the latest ontology (v3.3 nodes + the v3.4
``persons`` vocabulary: 66 parents + 177 children, 18 causal links —
``visualization/concept_pipeline/out/``):

* **Main set (50)** — built from the corpus outward. Each item links
  documents of different decades and categories that name the same
  **person**, **work** or **event** (gazetteer ``eval/gazetteer_v6.py``)
  AND treat one concrete **common topic**, verified by the topic stage
  (``eval/topics_v6.py``: embedding + word-overlap shortlist, Qwen topic
  check, topic-driven expansion to up to three relevant chunks per file).
  Every question needs multi-step reasoning — MuSiQue composition through a
  hidden bridge, 2WikiMultiHopQA comparison / inference, fan-in synthesis
  over three documents, contrastive unanswerable chains — and carries its
  gold decomposition (sub-question, sub-answer, document, quoted chunks per
  step). Six types: Faktentreue 10, Boolesche Logik 8 (4 Ja / 4 Nein),
  Komplexes Schließen 9, Kontextuelle Zusammenfassung 8, Zeitlicher
  Vergleich 9, Unbeantwortbar 6. The ontology labels each item afterwards.
* **Diagnostic set (10)** — built from the ontology inward: Easy = one v3.3
  causal link between two parents, Medium = two children of one parent,
  Hard = child → causal link → child; the file pair must pass the same topic
  check. Scored for traversal fidelity.

In both sets the gold outputs (answer, decomposition, evidence quotes, chunk
ids, files, concepts) come from exactly the contexts the LLM saw when it
wrote the question — never from a wider member set. Gold answers are
elaborate (3–6 sentences with each document's details).

Every draft must also pass the retrieval pipeline's own hard filters
(``filter_problems``): when the question names a period, each evidence
document's decade lies inside the S0 decade gate, and when it names
persons, every gold concept passes the S0b author gate — Evaluation.md
§V6.14.

Roles: Qwen WRITES (``eval/llm_lanes_v6.py``: QwenCloud ``qwen3.8-flash``
while its one-time quota lasts, Groq ``qwen/qwen3.8-27b`` on every key,
AcademicCloud ``qwen3.8-27b`` only when both are exhausted, ≤ 750 requests
ever). The reviewing model (Claude) SOLVES and GRADES: drafts that pass the
deterministic checks wait in ``pending``; ``--review-export`` writes the
review packets (questions only → closed book; questions + contexts → with
contexts and per document; gold + decomposition → grading, per-step checks
and the topic / multi-step / reasonable judgments) and ``--review-import``
applies the verdicts. ``--verifier llm`` restores the earlier Qwen solver +
grader.

Usage (repo root):
  .venv/bin/python eval/generate_dataset_v6.py --index      # corpus entity index (offline)
  .venv/bin/python eval/generate_dataset_v6.py --topics     # topic stage (re-run = next round)
  .venv/bin/python eval/generate_dataset_v6.py --plan       # slot plan (main + diagnostic)
  .venv/bin/python eval/generate_dataset_v6.py --build      # Qwen drafts + deterministic checks (resumable)
  .venv/bin/python eval/generate_dataset_v6.py --review-export [--review-all]
  .venv/bin/python eval/generate_dataset_v6.py --review-import eval/_v6_review/verdicts_round1.json
  .venv/bin/python eval/generate_dataset_v6.py --recheck    # re-run all checks on accepted items
  .venv/bin/python eval/generate_dataset_v6.py --extend F=2 U=2   # more reserves
  .venv/bin/python eval/generate_dataset_v6.py --emit       # write the CSV/JSONL sets + report
"""

from __future__ import annotations

import argparse
import collections
import csv
import difflib
import hashlib
import itertools
import json
import logging
import math
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(EVAL_DIR))
sys.path.insert(0, str(EVAL_DIR / "test"))

from gazetteer_v6 import (  # noqa: E402
    COMMON_WORD_SURNAMES, EVENTS, FAMOUS_PERSONS, TITLES, WORKS,
)

logger = logging.getLogger("generate_dataset_v6")

ONTO_DIR = REPO_ROOT / "visualization/concept_pipeline/out"
NODES_JSON = ONTO_DIR / "v3_nodes.json"
CAUSAL_JSON = ONTO_DIR / "v3_4/causal_edges.json"      # v3.3 (18 links; out/causal_edges.json holds v4 since 2026-10-18)
MEMBER_ALIGN = REPO_ROOT / "agents/_member_align_cache.json"
CORPUS_DIR = REPO_ROOT / "dta_corpus"

INDEX_JSON = EVAL_DIR / "_v6_corpus_index.json"
PLAN_JSON = EVAL_DIR / "_v6_plan.json"
CACHE_JSON = EVAL_DIR / "_v6_llm_cache.json"
STATE_JSON = EVAL_DIR / "_v6_build_state.json"
REPORT_JSON = EVAL_DIR / "_v6_build_report.json"
REVIEW_DIR = EVAL_DIR / "_v6_review"
MAIN_CSV, MAIN_JSONL = EVAL_DIR / "eval_main_v6.csv", EVAL_DIR / "eval_main_v6.jsonl"
DIAG_CSV, DIAG_JSONL = (EVAL_DIR / "eval_diagnostic_v6.csv",
                        EVAL_DIR / "eval_diagnostic_v6.jsonl")

# --------------------------------------------------------------------------- #
# Set composition
# --------------------------------------------------------------------------- #
F, B, K, Z, T, U = ("Faktentreue", "Boolesche Logik", "Komplexes Schließen",
                    "Kontextuelle Zusammenfassung", "Zeitlicher Vergleich",
                    "Unbeantwortbar")
TYPE_CODE = {F: "F", B: "B", K: "K", Z: "Z", T: "T", U: "U"}

# type -> (n, {kind: n}) — persons carry the emphasis, then dated works/events
MAIN_PLAN: list[tuple[str, int, dict[str, int]]] = [
    (U, 6, {"person": 4, "work": 1, "event": 1}),
    (T, 9, {"person": 3, "work": 3, "event": 3}),
    (Z, 8, {"person": 5, "work": 1, "event": 2}),
    (K, 9, {"person": 6, "work": 2, "event": 1}),
    (B, 8, {"person": 5, "work": 1, "event": 2}),
    (F, 10, {"person": 6, "work": 2, "event": 2}),
]
MAIN_N = 50
RESERVE_SHARE = 0.5          # reserves per type = ceil(n * share)
BOOL_NEG_MAIN = 4            # of 8 main Boolean items answer "Nein"

# diagnostic: (difficulty, question types in slot order, Boolean polarity)
DIAG_PLAN = {
    "Easy": [K, K, B],
    "Medium": [F, Z, K, B],
    "Hard": [K, F, Z],
}
DIAG_BOOL_NEG = {"Easy": False, "Medium": True}   # Easy B = Ja, Medium B = Nein
DIAG_RESERVES = 1                                  # per difficulty
ALIGN_MIN = 0.40

MIN_YEAR_GAP = 20            # linked documents lie in different decades
# broad surveys and lexicons (Heeren 1809, Treitschke, Brümmer) mention
# everyone, so "each document once" caps the main set near 30 items: a
# document may serve up to three items, always with different chunks
DOC_MAX = 3
SERIES_MAX = 4               # a series (newspaper, multi-volume work) per set
ENTITY_MAX_RESERVE = 2       # reserves may reuse an entity (another link)
MIN_YEAR_GAP_T = 30          # Zeitlicher Vergleich: clearly separated times
CTX_MAX_CHARS = 1600
MAX_REDRAFTS = 2

# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
_UMAP = str.maketrans({"ö": "oe", "ü": "ue", "ä": "ae", "ß": "ss",
                       "Ö": "Oe", "Ü": "Ue", "Ä": "Ae"})
_ARTICLES = {"der", "die", "das", "des", "dem", "den", "ein", "eine", "einen",
             "einem", "eines", "einer", "kein", "keine", "keinen", "jeder",
             "jede", "dieser", "diese", "dieses", "diesem", "diesen", "sein",
             "seine", "seinem", "seinen", "seiner", "seines", "ihr", "ihre",
             "ihrem", "ihren", "unser", "unsere", "mein", "meine", "zum", "zur",
             "vom", "im", "am", "beim"}
_PREPS = {"von", "zu", "zum", "zur", "nach", "in", "aus", "bei", "gen", "über",
          "durch", "um", "vor", "an", "auf", "bis"}
_YEAR_RE = re.compile(r"(?<!\d)(1[4-9]\d\d)(?!\d)")
_CAP_RE = re.compile(r"(?<![\wÄÖÜäöüß])([A-ZÄÖÜ][\wäöüßéèÄÖÜ']+)")
_LB = r"(?<![\wÄÖÜäöüß])"


def _fold(s: str) -> str:
    return (s or "").translate(_UMAP).lower()


def _ws(s: str) -> str:
    return " ".join((s or "").split())


def _top_sub(fp: str) -> tuple[str, str]:
    parts = fp.split("/")
    return (parts[1] if len(parts) > 2 else "?",
            parts[2] if len(parts) > 3 else "")


def _series(fp: str) -> str:
    stem = Path(fp).stem
    stem = re.sub(r"_\d{4}[a-z]?$", "", stem)
    return re.sub(r"\d+[a-z]?$", "", stem)


def _decade(y: int | None) -> int | None:
    return (y // 10) * 10 if y else None


def _century(y: int | None) -> int:
    return (y // 100) if y else 0


def _read_json(p: Path, default):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return default


def _write_json(p: Path, obj) -> None:
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(p)


# --------------------------------------------------------------------------- #
# Ontology (latest: v3.3)
# --------------------------------------------------------------------------- #
class Onto:
    def __init__(self) -> None:
        d = json.loads(NODES_JSON.read_text(encoding="utf-8"))
        self.version = (_read_json(ONTO_DIR / "v3_3/manifest.json", {})
                        .get("snapshot") or "v3_3")
        self.by_id = {n["concept_id"]: n for n in d["nodes"]}
        self.parents = {k: n for k, n in self.by_id.items()
                        if n.get("granularity") != "child"}
        self.children = {k: n for k, n in self.by_id.items()
                         if n.get("granularity") == "child"}
        self.causal = json.loads(CAUSAL_JSON.read_text(encoding="utf-8"))["edges"]
        self.file_parent: dict[str, str] = {}
        self.file_child: dict[str, str] = {}
        for cid, n in self.parents.items():
            for fp in n.get("member_filepaths") or []:
                self.file_parent[fp] = cid
        for cid, n in self.children.items():
            for fp in n.get("member_filepaths") or []:
                self.file_child[fp] = cid
        self.links: dict[tuple[str, str], dict] = {}
        for e in self.causal:
            self.links[(e["source"], e["target"])] = e
        raw = _read_json(MEMBER_ALIGN, {})
        self.align: dict[tuple[str, str], float] = {}
        for k, v in raw.items():
            cid, _, fp = k.partition("\x00")
            self.align[(cid, fp)] = float(v)

    def snap(self):
        """The node view the pipeline's gate functions expect."""
        if not hasattr(self, "_snap"):
            from types import SimpleNamespace
            nodes = {k: {**n, "granularity": n.get("granularity") or "parent"}
                     for k, n in self.by_id.items()}
            self._snap = SimpleNamespace(nodes=nodes, parents=list(self.parents))
        return self._snap

    def link_between(self, a: str, b: str) -> dict | None:
        return self.links.get((a, b)) or self.links.get((b, a))

    def aligned_files(self, cid: str) -> list[tuple[str, float]]:
        n = self.by_id[cid]
        rows = [(fp, self.align.get((cid, fp), 0.0))
                for fp in n.get("member_filepaths") or []]
        rows = [r for r in rows if r[1] >= ALIGN_MIN]
        rows.sort(key=lambda r: -r[1])
        return rows

    def labels(self, cid: str) -> list[str]:
        n = self.by_id.get(cid) or {}
        return [x for x in (n.get("concept"), n.get("concept_de")) if x]

    def ontology_gold(self, files: list[str]) -> dict:
        """Gold concepts + relations implied by a set of evidence files."""
        parents, children, rels = [], [], []
        unmapped = []
        for fp in files:
            p, c = self.file_parent.get(fp), self.file_child.get(fp)
            if not p:
                unmapped.append(fp)
                continue
            if p not in parents:
                parents.append(p)
            if c and c not in children:
                children.append(c)
                rels.append(f"{p}-HAS_SUBTHEME->{c}")
        links = []
        for a, b in itertools.permutations(parents, 2):
            e = self.links.get((a, b))
            if e:
                s = f"{a}-{e['relation']}->{b}"
                if s not in links:
                    links.append(s)
        rels += links
        if unmapped and not parents:
            kind = "unmapped"
        elif len(set(self.file_child.get(f) for f in files)) == 1 and \
                self.file_child.get(files[0]):
            kind = "same-child"
        elif len(parents) == 1:
            kind = "same-family"
        elif links:
            kind = "causal-link"
        else:
            kind = "cross-family"
        if unmapped and parents:
            kind += "+unmapped"
        return {"seeds": parents, "children": children, "relations": rels,
                "path_kind": kind, "unmapped_files": unmapped}


# --------------------------------------------------------------------------- #
# Stage 1 — corpus entity index
# --------------------------------------------------------------------------- #
def _author_surnames(files: list[str]) -> tuple[dict[str, tuple[str, str]], set[str]]:
    """(surface form -> (entity key, display), given names) from the vetted
    corpus authors."""
    from generate_dataset_v2 import _person_surface, _strong_author

    curated_keys = {_fold(k).replace("-", "") for k, *_ in FAMOUS_PERSONS}
    forms: dict[str, tuple[str, str]] = {}
    given: set[str] = set()
    for fp in files:
        with open(REPO_ROOT / fp, encoding="utf-8", errors="replace") as fh:
            head = fh.read(1500)
        m = re.search(r"^## Author_Name: (.*)$", head, re.M)
        if not m:
            continue
        surf = _person_surface(m.group(1).strip())
        if not _strong_author(surf):
            continue
        toks = re.findall(r"[A-ZÄÖÜ][a-zäöüß]+", surf)
        if not toks:
            continue
        sur = toks[-1]
        given.update(t for t in toks[:-1] if len(t) >= 3)
        f = _fold(sur)
        if len(sur) < 5 or f in COMMON_WORD_SURNAMES or f in curated_keys:
            continue
        key = f"author:{f}"
        variants = {sur, sur.translate(_UMAP)}
        for v in list(variants):
            for suf in ("", "s", "ens", "'s"):
                forms.setdefault(v + suf, (key, sur))
    # a surname that is also somebody's given name is not distinctive
    forms = {k: v for k, v in forms.items() if v[1] not in given}
    return forms, given


_W: dict = {}


def _worker_init(author_forms: dict, given: set[str]) -> None:
    _W["authors"] = author_forms
    _W["given"] = given
    curated = []
    for key, disp, role, dates, pats, *near in FAMOUS_PERSONS:
        curated.append((key, "person", [re.compile(_LB + p) for p in pats],
                        re.compile(near[0]) if near else None))
    for key, disp, auth, year, pats, near in WORKS:
        curated.append((f"work:{key}", "work",
                        [re.compile(_LB + p) for p in pats],
                        re.compile(near) if near else None))
    for key, disp, year, pats, near in EVENTS:
        curated.append((f"event:{key}", "event",
                        [re.compile(_LB + p) for p in pats],
                        re.compile(near) if near else None))
    _W["curated"] = curated


def _scan_file(fp: str) -> dict | None:
    from ingestion.run_ingestion import parse_markdown

    doc = parse_markdown(fp)
    if doc is None:
        return None
    year = doc.year
    if year is None:
        m = re.search(r"_(\d{4})", Path(fp).stem)
        year = int(m.group(1)) if m else None
    hits: dict[str, list] = collections.defaultdict(list)
    astats: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0, 0, 0])
    forms, given = _W["authors"], _W["given"]
    for ch in doc.chunks:
        text = ch.text
        if len(text) < 80:
            continue
        per: dict[str, list] = {}
        for m in _CAP_RE.finditer(text):
            tok = m.group(1)
            hit = forms.get(tok)
            if not hit:
                continue
            key = hit[0]
            prev = text[max(0, m.start() - 25):m.start()].split()
            pw = prev[-1].strip(",;:()[]\"'") if prev else ""
            art = 1 if pw.lower() in _ARTICLES else 0
            prep = 1 if pw.lower() in _PREPS else 0
            pers = 1 if (re.fullmatch(r"[A-ZÄÖÜ]\.", pw) or pw in given
                         or pw.rstrip(".") in TITLES) else 0
            st = astats[key]
            st[0] += 1
            st[1] += art
            st[2] += prep
            st[3] += pers
            rec = per.setdefault(key, [0, 0, m.start()])
            rec[0] += 1
            rec[1] += art
        for key, kind, pats, near in _W["curated"]:
            first, n = None, 0
            for p in pats:
                for m in p.finditer(text):
                    if near is not None:
                        win = text[max(0, m.start() - 250):m.end() + 250]
                        if not near.search(win):
                            continue
                    n += 1
                    if first is None or m.start() < first:
                        first = m.start()
            if n:
                per[key] = [n, 0, first]
        for key, (n, art, off) in per.items():
            win = text[max(0, off - 250):off + 250]
            years = sorted({int(y) for y in _YEAR_RE.findall(win)})[:4]
            hits[key].append([ch.index, n, art, years, off])
    out_hits = {}
    for key, rows in hits.items():
        rows.sort(key=lambda r: (-r[1], -len(r[3])))
        out_hits[key] = rows[:3]
    top, sub = _top_sub(fp)
    return {"fp": fp, "title": doc.title, "author": doc.author or "",
            "year": year, "top": top, "sub": sub, "n_chunks": len(doc.chunks),
            "hits": out_hits, "astats": dict(astats)}


def build_index(workers: int = 14) -> None:
    import multiprocessing as mp

    files = sorted(str(p.relative_to(REPO_ROOT)) for p in CORPUS_DIR.rglob("*.md"))
    forms, given = _author_surnames(files)
    logger.info("index: %d files, %d author surface forms", len(files), len(forms))
    docs: dict[str, dict] = {}
    ent_docs: dict[str, dict[str, list]] = collections.defaultdict(dict)
    art_stats: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
    ctx_stats: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0, 0, 0])
    t0 = time.time()
    ctx = mp.get_context("fork")
    with ctx.Pool(workers, initializer=_worker_init,
                  initargs=(forms, given)) as pool:
        for i, res in enumerate(pool.imap_unordered(_scan_file, files, chunksize=4)):
            if res is None:
                continue
            fp = res["fp"]
            docs[fp] = {k: res[k] for k in ("title", "author", "year", "top",
                                              "sub", "n_chunks")}
            for key, st in res["astats"].items():
                for j in range(4):
                    ctx_stats[key][j] += st[j]
            for key, rows in res["hits"].items():
                ent_docs[key][fp] = rows
                for r in rows:
                    art_stats[key][0] += r[1]
                    art_stats[key][1] += r[2]
            if (i + 1) % 300 == 0:
                logger.info("  scanned %d/%d (%.0fs)", i + 1, len(files),
                            time.time() - t0)
    display = {v[0]: v[1] for v in forms.values()}
    meta: dict[str, dict] = {}
    for key, disp, role, dates, pats, *_ in FAMOUS_PERSONS:
        meta[key] = {"kind": "person", "display": disp, "role": role,
                     "dates": dates}
    for key, disp, auth, year, pats, near in WORKS:
        meta[f"work:{key}"] = {"kind": "work", "display": disp, "role": auth,
                               "dates": year}
    for key, disp, year, pats, near in EVENTS:
        meta[f"event:{key}"] = {"kind": "event", "display": disp,
                                "role": "Ereignis", "dates": year}
    entities = {}
    for key, dd in ent_docs.items():
        if len(dd) < 2:
            continue
        m = meta.get(key) or {"kind": "person", "display": display.get(key, key),
                              "role": "Korpusautor", "dates": ""}
        n, art = art_stats[key]
        cs = ctx_stats.get(key)
        extra = {}
        if cs and cs[0]:
            extra = {"article_ratio": round(cs[1] / cs[0], 3),
                     "prep_ratio": round(cs[2] / cs[0], 3),
                     "person_ratio": round(cs[3] / cs[0], 3)}
        entities[key] = {**m, "n_mentions": n,
                         "article_ratio": round(art / n, 3) if n else 0.0,
                         **extra, "docs": dd}
    _write_json(INDEX_JSON, {"built": time.strftime("%Y-%m-%d %H:%M"),
                             "n_files": len(files), "docs": docs,
                             "entities": entities})
    logger.info("index written: %d docs, %d entities (%.0fs)", len(docs),
                len(entities), time.time() - t0)


# --------------------------------------------------------------------------- #
# Stage 2 — slot plan
# --------------------------------------------------------------------------- #
# poets, writers and scholars first (the curated persons; corpus-author
# surnames found by the scanner get no bonus — they are noisier)
_ROLE_BONUS = ("Dichter", "Schriftsteller", "Philosoph", "Gelehrter",
               "Reformator", "Humanist", "Naturforscher", "Historiker",
               "Theologe", "Pädagoge", "Kritiker", "Übersetzer")


def _chunk_text(fp: str, idx: int) -> tuple[str, str]:
    from ingestion.run_ingestion import parse_markdown

    doc = parse_markdown(fp)
    for ch in doc.chunks:
        if ch.index == idx:
            return ch.summary, ch.text
    raise KeyError(f"{fp}#{idx}")


def _window(text: str, off: int | None, n: int = CTX_MAX_CHARS) -> str:
    t = text
    if len(t) <= n:
        return _ws(t)
    off = off or 0
    start = max(0, min(off - n // 3, len(t) - n))
    # snap to a sentence/word boundary
    if start > 0:
        b = max(t.rfind(". ", 0, start + 1), t.rfind(" ", 0, start + 1))
        start = b + 1 if b >= 0 and start - b < 120 else start
    piece = t[start:start + n]
    cut = piece.rfind(". ")
    if cut > n * 0.7:
        piece = piece[:cut + 1]
    return ("… " if start > 0 else "") + _ws(piece) + " …"


def _context(docs: dict, fp: str, row: list, cid: str) -> dict:
    idx, n, art, years, off = row
    summary, text = _chunk_text(fp, idx)
    d = docs[fp]
    return {"cid": cid, "chunk_id": f"{fp}#{idx}", "file": fp,
            "title": d["title"], "author": d["author"], "year": d["year"],
            "category": f"{d['top']}/{d['sub']}", "chunk_summary": summary,
            "text": _window(text, off), "mention_years": years}


def _entity_ok(e: dict) -> bool:
    """Corpus-author surnames must read as names: rarely after an article
    or a preposition (nouns, places), often after a given name, an initial
    or a title."""
    if e["kind"] == "person" and e["role"] == "Korpusautor":
        if e.get("article_ratio", 1) > 0.05 or e.get("prep_ratio", 1) > 0.10:
            return False
        if e.get("person_ratio", 0) < 0.20:
            return False
        disp = e["display"]
        # Latin genitives (Philippi, Francisci) and given names
        if disp.endswith("i") or disp in _GIVEN_EXTRA:
            return False
    return True


_GIVEN_EXTRA = {"Günther", "Gottfrid", "Rudiger", "Rüdiger", "Friedl", "Speern",
                "Lovell", "Bruce", "Seeger", "Gottfried", "Conrad", "Wilhelm"}


YEAR_MIN, YEAR_MAX = 1450, 1925


def _valid_year(y) -> bool:
    return isinstance(y, int) and YEAR_MIN <= y <= YEAR_MAX


def _entity_min_year(e: dict) -> int | None:
    """Earliest year a document can mention the entity: a work's or event's
    first year, a person's birth + 15; None for antiquity / unknown."""
    dates = e.get("dates") or ""
    if "v. Chr" in dates or "Jh. v" in dates:
        return None
    m = re.search(r"(1[0-9]\d\d)", dates)
    if not m:
        return None
    y = int(m.group(1))
    return y + 15 if e["kind"] == "person" else y


def _doc_strength(rows: list, kind: str) -> float:
    best = rows[0]
    return math.log1p(best[1]) + (0.6 if best[3] and kind != "person" else 0.0) \
        - 0.5 * (best[2] / max(best[1], 1))


def _pair_score(onto: Onto, docs: dict, e: dict, a: str, b: str,
                min_gap: int) -> float | None:
    da, db = docs[a], docs[b]
    if not da["year"] or not db["year"]:
        return None
    gap = abs(da["year"] - db["year"])
    if gap < min_gap:
        return None
    if (da["top"], da["sub"]) == (db["top"], db["sub"]):
        return None
    if _series(a) == _series(b):
        return None
    if da["author"] and _fold(da["author"]) == _fold(db["author"]):
        return None
    s = 1.0 * (da["top"] != db["top"]) + min(gap, 150) / 150.0
    pa, pb = onto.file_parent.get(a), onto.file_parent.get(b)
    if pa and pb and pa != pb:
        s += 0.4
        if onto.link_between(pa, pb):
            s += 0.4
    s += 0.25 * (_doc_strength(e["docs"][a], e["kind"])
                 + _doc_strength(e["docs"][b], e["kind"]))
    if e["kind"] != "person":
        s += 0.3 * (bool(e["docs"][a][0][3]) + bool(e["docs"][b][0][3]))
    return s


def _candidates(onto: Onto, docs: dict, entities: dict) -> dict:
    """Per entity: ranked doc pairs (gap >= MIN_YEAR_GAP), ranked pairs for
    Zeitlicher Vergleich (gap >= MIN_YEAR_GAP_T) and ranked triples."""
    out = {}
    for key, e in entities.items():
        if not _entity_ok(e):
            continue
        y0 = _entity_min_year(e)
        dd = {fp: rows for fp, rows in e["docs"].items()
              if fp in docs and _valid_year(docs[fp]["year"])
              and (y0 is None or docs[fp]["year"] >= y0)}
        if len(dd) < 2:
            continue
        # strongest doc per decade first, cap 40
        by_dec: dict[int, list[str]] = collections.defaultdict(list)
        for fp in sorted(dd, key=lambda f: -_doc_strength(dd[f], e["kind"])):
            by_dec[_decade(docs[fp]["year"])].append(fp)
        pool = []
        for rank in range(4):
            for dec in sorted(by_dec):
                if rank < len(by_dec[dec]):
                    pool.append(by_dec[dec][rank])
        pool = pool[:40]
        ent = {**e, "docs": dd}
        pairs = []
        for a, b in itertools.combinations(pool, 2):
            s = _pair_score(onto, docs, ent, a, b, MIN_YEAR_GAP)
            if s is not None:
                pairs.append((s, a, b))
        pairs.sort(key=lambda x: -x[0])
        tpairs = [x for x in pairs
                  if abs(docs[x[1]]["year"] - docs[x[2]]["year"]) >= MIN_YEAR_GAP_T]
        triples = []
        for s2, a, b in pairs[:6]:
            for c in pool:
                if c in (a, b):
                    continue
                sa = _pair_score(onto, docs, ent, a, c, 15)
                sb = _pair_score(onto, docs, ent, b, c, 15)
                if sa is None or sb is None:
                    continue
                tops = {docs[x]["top"] for x in (a, b, c)}
                if len(tops) < 2 or len({_series(x) for x in (a, b, c)}) < 3:
                    continue
                triples.append((s2 + 0.5 * (sa + sb) + 0.5 * (len(tops) - 2), a, b, c))
        triples.sort(key=lambda x: -x[0])
        if pairs:
            out[key] = {"pair": pairs[:15], "tpair": tpairs[:10],
                        "triple": triples[:10]}
    return out


def _kind_sequence(kinds: dict[str, int]) -> list[str]:
    left, seq = dict(kinds), []
    while sum(left.values()):
        for k in ("person", "work", "event"):
            if left.get(k):
                seq.append(k)
                left[k] -= 1
    return seq


# reasoning shape per question type (Evaluation.md §V6.3.4): MuSiQue
# composition for fact questions, 2WikiMultiHopQA comparison / inference,
# MuSiQue fan-in for summaries, MuSiQue-style contrastive unanswerable chains
REASONING = {F: "compositional", B: "comparison", K: "inference",
             Z: "fan-in", T: "comparison", U: "contrastive"}
# the topic check's shape that a reasoning type needs
SHAPE = {"compositional": "bruecke", "comparison": "vergleich",
         "inference": "schluss", "fan-in": "synthese", "contrastive": "bruecke"}


def _reasoning(qt: str, shapes: list[str]) -> str:
    """Boolean and Komplexes Schließen fall back to a bridge chain when the
    topic check found a bridge but no comparable aspect / inference."""
    r = REASONING[qt]
    if qt in (B, K) and SHAPE[r] not in shapes and "bruecke" in shapes:
        return "compositional"
    return r


def _slot_reasoning(slot: dict) -> str:
    """Computed, not stored: a reserve can take over another question type."""
    return _reasoning(slot["question_type"], slot.get("shapes") or [])


def _link_pool() -> dict[str, list[dict]]:
    """Coherent topic links by kind (``eval/_v6_topics.json``)."""
    from topics_v6 import TOPICS_JSON

    t = _read_json(TOPICS_JSON, None)
    if not t or not t.get("main"):
        raise SystemExit("run --topics first")
    from topics_v6 import listlike

    pool: dict[str, list[dict]] = collections.defaultdict(list)
    for ln in t["main"]:
        v = ln.get("verdict") or {}
        if not (ln.get("contexts") and v.get("coherent") and v.get("same_entity")):
            continue
        # tables of contents, registers, subscriber lists: no usable statements
        ctxs = [c for c in ln["contexts"]
                if not listlike(c.get("chunk_summary", ""), c.get("text", ""))]
        if {c["doc"] for c in ctxs} != {c["doc"] for c in ln["contexts"]}:
            continue
        pool[ln["kind"]].append({**ln, "contexts": ctxs})
    return pool


class _Picker:
    """Greedy choice of topic links for slots: every entity, document and
    series at most once in the set; repeated top categories, sub-categories
    and centuries are penalized."""

    def __init__(self, docs: dict, entities: dict, used_slots=(),
                 series_max: int = SERIES_MAX) -> None:
        self.docs, self.entities = docs, entities
        self.series_max = series_max
        self.used_ent: collections.Counter = collections.Counter()
        self.used_docs: collections.Counter = collections.Counter()
        self.used_series: collections.Counter = collections.Counter()
        self.top_use: collections.Counter = collections.Counter()
        self.sub_use: collections.Counter = collections.Counter()
        self.cent_use: collections.Counter = collections.Counter()
        self.used_chunks: set[str] = set()
        for s in used_slots:
            self.used_chunks.update(c["chunk_id"] for c in s["contexts"])
            self.take(s["entity"]["key"],
                      list(dict.fromkeys(c["file"] for c in s["contexts"])))

    def take(self, key: str, files: list[str]) -> None:
        self.used_ent[key] += 1
        for fp in files:
            d = self.docs[fp]
            self.used_docs[fp] += 1
            self.used_series[_series(fp)] += 1
            self.top_use[d["top"]] += 1
            self.sub_use[(d["top"], d["sub"])] += 1
            self.cent_use[_century(d["year"])] += 1

    def best(self, qt: str, kind: str | None, pool: dict, tried=frozenset(),
             entity_max: int = 1):
        fields = {Z: ("triple",), T: ("tpair", "pair")}.get(qt, ("pair", "tpair"))
        need = SHAPE[REASONING[qt]]
        for strict in (True, False):
            best = None
            for f in fields:
                for ln in pool.get(f, []):
                    key, fps = ln["entity"], ln["files"]
                    e = self.entities[key]
                    if self.used_ent[key] >= entity_max or (kind and e["kind"] != kind):
                        continue
                    if any(self.used_docs[fp] >= DOC_MAX
                           or self.used_series[_series(fp)] >= self.series_max
                           for fp in fps):
                        continue
                    if (qt, key, tuple(sorted(fps))) in tried:
                        continue
                    if any(c["chunk_id"] in self.used_chunks for c in ln["contexts"]):
                        continue
                    if qt == T and abs(self.docs[fps[0]]["year"]
                                       - self.docs[fps[1]]["year"]) < MIN_YEAR_GAP_T:
                        continue
                    shapes = ln["verdict"]["shapes"]
                    fits = (need in shapes or qt == Z
                            or (qt in (B, K) and "bruecke" in shapes))
                    if strict and not fits:
                        continue
                    s = ln["topic_score"] + 0.25 * ln["pair_score"]
                    if qt == Z and "synthese" in shapes:
                        s += 0.2
                    if e["kind"] == "person" and any(r in e["role"] for r in _ROLE_BONUS):
                        s += 0.2
                    s -= 0.08 * sum(self.top_use[self.docs[fp]["top"]] for fp in fps)
                    s -= 0.10 * sum(self.sub_use[(self.docs[fp]["top"],
                                                  self.docs[fp]["sub"])] for fp in fps)
                    s -= 0.05 * sum(self.cent_use[_century(self.docs[fp]["year"])]
                                    for fp in fps)
                    if best is None or s > best[0]:
                        best = (s, ln)
            if best:
                return best[1]
        return None


def _main_slot(qtype: str, reserve: bool, ln: dict, entities: dict) -> dict:
    e = entities[ln["entity"]]
    v = ln["verdict"]
    s = {"set": "main", "question_type": qtype, "reserve": reserve,
         "entity": {"key": ln["entity"], "kind": e["kind"], "display": e["display"],
                    "role": e["role"], "dates": e["dates"]},
         "link_id": ln["link_id"], "topic": v["topic"], "topic_plan": v["plan"],
         "shapes": v["shapes"],
         "topic_scores": {"cos": ln["cos"], "lex": ln["lex"]},
         "contexts": ln["contexts"]}
    s["slot_id"] = "main-" + hashlib.md5(json.dumps(
        [qtype, ln["entity"], [c["chunk_id"] for c in s["contexts"]]]
    ).encode()).hexdigest()[:10]
    return s


def plan_main(onto: Onto, index: dict) -> list[dict]:
    docs, entities = index["docs"], index["entities"]
    pool = _link_pool()
    logger.info("main: coherent topic links %s",
                {k: len(v) for k, v in pool.items()})
    picker = _Picker(docs, entities)
    # demands: primaries round-robin over the types, then the reserves
    seqs = {qt: _kind_sequence(k) for qt, n, k in MAIN_PLAN}
    demands = []
    for i in range(max(len(v) for v in seqs.values())):
        for qt, n, _ in MAIN_PLAN:
            if i < len(seqs[qt]):
                demands.append((qt, seqs[qt][i], False))
    res_seq = {qt: (seqs[qt] * 3)[:math.ceil(n * RESERVE_SHARE)]
               for qt, n, _ in MAIN_PLAN}
    for i in range(max(len(v) for v in res_seq.values())):
        for qt, n, _ in MAIN_PLAN:
            if i < len(res_seq[qt]):
                demands.append((qt, res_seq[qt][i], True))
    slots: list[dict] = []
    for qtype, kind, reserve in demands:
        # distinct entities first; a reserve (or a primary nothing else can
        # fill) may take a second link of an entity already in the set
        ln = None
        for emax in ((1, ENTITY_MAX_RESERVE) if reserve else (1, ENTITY_MAX_RESERVE)):
            ln = picker.best(qtype, kind, pool, entity_max=emax) or \
                picker.best(qtype, None, pool, entity_max=emax)
            if ln is not None:
                if emax > 1:
                    logger.info("main: %s %s reuses entity %s", qtype,
                                "reserve" if reserve else "primary", ln["entity"])
                break
        if ln is None:
            logger.warning("main: no topic link left for %s", qtype)
            continue
        picker.take(ln["entity"], ln["files"])
        picker.used_chunks.update(c["chunk_id"] for c in ln["contexts"])
        slots.append(_main_slot(qtype, reserve, ln, entities))
    # Boolean polarity: alternate Ja/Nein over primaries; reserves inherit
    # the polarity of the primary they replace at build time
    b_prim = [s for s in slots if s["question_type"] == B and not s["reserve"]]
    for i, s in enumerate(b_prim):
        s["boolean_negative"] = (i % 2 == 1)
    return slots


def _qdrant():
    from qdrant_client import QdrantClient
    from llm_lanes_v6 import _load_env

    _load_env()
    return QdrantClient(url=os.environ["QDRANT_URL"],
                        api_key=os.environ.get("QDRANT_API_KEY"), timeout=60)


def _concept_vec(client, cid: str):
    import numpy as np
    from ingestion.qdrant_uploader import point_id_for

    r = client.retrieve("metatheme_concepts", [point_id_for(f"concept::{cid}")],
                        with_vectors=True)
    v = r[0].vector
    vec = v.get("dense_de") or v.get("dense")
    return np.array(vec, dtype=float)


def _best_chunk(client, fp: str, qvec, prefer: set[int] | None = None,
                only: bool = False) -> tuple[int, float]:
    """Chunk of fp whose stored dense vector is closest to qvec."""
    import numpy as np
    from qdrant_client.models import FieldCondition, Filter, MatchValue

    pts, _ = client.scroll("chunks", scroll_filter=Filter(must=[FieldCondition(
        key="ID", match=MatchValue(value=fp))]), limit=2000, with_vectors=["dense"],
        with_payload=["chunk_index", "Text_Chunk"])
    best = (-1, -2.0)
    for p in pts:
        txt = (p.payload or {}).get("Text_Chunk") or ""
        if len(txt) < 300:
            continue
        v = np.array(p.vector["dense"], dtype=float)
        cos = float(v @ qvec / (np.linalg.norm(v) * np.linalg.norm(qvec) + 1e-9))
        idx = int(p.payload["chunk_index"])
        if only and prefer and idx not in prefer:
            continue
        if prefer and idx in prefer:
            cos += 0.05
        if cos > best[1]:
            best = (idx, cos)
    return best


def plan_diagnostic(onto: Onto, index: dict, llm_call, existing=(),
                    want: dict[str, int] | None = None,
                    parent_cap: int = 1, stop=None) -> list[dict]:
    """Ontology-first slots (Easy: one causal link, Medium: two children of
    a parent, Hard: child → link → child). For each path end the aligned
    member files are paired; the topic check keeps the first file pair whose
    passages share a concrete topic, and the topic pulls up to three chunks
    per file (``topics_v6.expand``).

    Extension (``existing`` = the planned diagnostic slots, ``want`` = new
    slots per difficulty): files of existing slots stay unused, a parent may
    serve ``parent_cap`` slots, links not used yet come first, and the new
    slots continue each difficulty's type cycle as primaries. ``stop()``
    true ends the search early and keeps the slots found so far."""
    from topics_v6 import ChunkStore, _link_block, _ws as _tws, expand, topic_check

    docs, entities = index["docs"], index["entities"]
    client = _qdrant()
    store = ChunkStore(client)
    # entity mentions per file -> {fp: {entity: chunk rows}}
    ments: dict[str, dict[str, list]] = collections.defaultdict(dict)
    for key, e in entities.items():
        if not _entity_ok(e):
            continue
        for fp, rows in e["docs"].items():
            ments[fp][key] = rows

    def shared(fa: str, fb: str) -> str | None:
        common = set(ments.get(fa, {})) & set(ments.get(fb, {}))
        if not common:
            return None
        return max(common, key=lambda k: min(ments[fa][k][0][1], ments[fb][k][0][1]))

    def meta(fp: str) -> dict:
        top, sub = _top_sub(fp)
        return docs.get(fp) or {"title": "", "author": "", "year": None,
                                "top": top, "sub": sub}

    vecs: dict = {}
    used_files: set[str] = set()
    used_parents: collections.Counter = collections.Counter()
    used_edges: collections.Counter = collections.Counter()
    for s in existing:
        used_files.update(c["file"] for c in s["contexts"])
        used_parents.update(s["seeds"])
        if s.get("edge"):
            used_edges[(s["edge"]["source"], s["edge"]["target"])] += 1

    def file_pairs(files_a: list, files_b: list, k: int = 4) -> list[tuple]:
        rows = []
        for (fa, sa), (fb, sb) in itertools.product(files_a[:8], files_b[:8]):
            if fa == fb or fa in used_files or fb in used_files:
                continue
            if not _valid_year(meta(fa)["year"]) or not _valid_year(meta(fb)["year"]):
                continue
            ent = shared(fa, fb)
            rows.append((sa + sb + (0.5 if ent else 0.0), fa, fb, ent))
        rows.sort(key=lambda r: -r[0])
        return rows[:k]

    def anchor(fp: str, concept: str, ent: str | None) -> tuple[str, int | None]:
        prefer = {r[0] for r in ments.get(fp, {}).get(ent, [])} if ent else None
        idx, _ = _best_chunk(client, fp, vecs.setdefault(
            concept, _concept_vec(client, concept)), prefer, only=bool(prefer))
        off = None
        if ent and prefer and idx in prefer:
            off = next(r[4] for r in ments[fp][ent] if r[0] == idx)
        return f"{fp}#{idx}", off

    def choose(header: str, cands: list[tuple]) -> tuple | None:
        """cands: [(files pair row, (concept_a, concept_b))]; one topic-check
        call over all of them; the first coherent pair wins."""
        blocks, info = {}, {}
        for (_, fa, fb, ent), (cona, conb) in cands:
            (ca, oa), (cb, ob) = anchor(fa, cona, ent), anchor(fb, conb, ent)
            ex = []
            for c, o in ((ca, oa), (cb, ob)):
                summary, text = store.chunk(c)
                o = o or 0
                ex.append([(summary, _tws((text or "")[max(0, o - 170):o + 380]))])
            h = header.format(a=onto.by_id[cona].get("concept_de"),
                              b=onto.by_id[conb].get("concept_de"))
            if ent:
                h += f"; gemeinsames Element: {entities[ent]['display']}"
            key = hashlib.md5(json.dumps([fa, fb, cona, conb]).encode()).hexdigest()[:10]
            blocks[key] = _link_block("{CID}", h, [meta(fa), meta(fb)], ex)
            info[key] = (fa, fb, ent, cona, conb, {fa: ca, fb: cb}, {ca: oa, cb: ob})
        if not blocks:
            return None
        verdicts = topic_check(blocks, llm_call)
        for key in blocks:
            v = verdicts.get(key) or {}
            if v.get("coherent") and v.get("topic"):
                return info[key] + (v,)
        return None

    def contexts(fa: str, fb: str, anchors: dict, offs: dict, topic: str) -> list[dict]:
        return expand(store, [fa, fb], anchors, topic, offs,
                      {fa: meta(fa), fb: meta(fb)},
                      prefer={fp: {c} for fp, c in anchors.items()})

    slots: list[dict] = []
    edges = sorted(onto.causal, key=lambda e: (used_edges[(e["source"], e["target"])],
                                               -float(e["agreement_score"]),
                                               e["source"], e["target"]))
    rel_de = {"ENABLES": "ermöglichte", "INFLUENCES": "beeinflusste"}

    def parent_files(pid: str) -> list[tuple[str, float]]:
        rows = []
        for ch in onto.parents[pid].get("child_theme_ids") or []:
            rows += onto.aligned_files(ch)
        rows.sort(key=lambda r: -r[1])
        return rows

    def add(diff, e, seeds, children, rels, got):
        fa, fb, ent, _, _, anchors, offs, v = got
        used_files.update((fa, fb))
        slots.append({"set": "diagnostic", "difficulty": diff, "edge": e,
                      "seeds": seeds, "children": children, "relations": rels,
                      "bridge_entity": ent, "topic": v["topic"],
                      "topic_plan": v["plan"], "shapes": v["shapes"],
                      "contexts": contexts(fa, fb, anchors, offs, v["topic"])})
        logger.info("diagnostic %s: %s — %s", diff, "+".join(seeds), v["topic"])

    # Easy: one causal link parent -> parent
    n_easy = (want or {}).get("Easy", len(DIAG_PLAN["Easy"]) + DIAG_RESERVES)
    easy_edges = []
    for e in edges:
        if len(easy_edges) >= n_easy:
            break
        if stop and stop():
            break
        a, b = e["source"], e["target"]
        if used_parents[a] >= parent_cap or used_parents[b] >= parent_cap:
            continue
        pairs = file_pairs(parent_files(a), parent_files(b))
        cands = []
        for row in pairs:
            ca = onto.file_child.get(row[1]) or a
            cb = onto.file_child.get(row[2]) or b
            cands.append((row, (ca, cb)))
        got = choose("Ontologie-Pfad: „" + onto.by_id[a].get("concept_de", a) + "“ "
                     + rel_de.get(e["relation"], e["relation"]) + " „"
                     + onto.by_id[b].get("concept_de", b) + "“", cands)
        if not got:
            continue
        used_parents[a] += 1
        used_parents[b] += 1
        easy_edges.append(e)
        add("Easy", e, [a, b], [], [f"{a}-{e['relation']}->{b}"], got)
    # Hard: childA -> link -> childB (edges not used by Easy)
    n_hard = (want or {}).get("Hard", len(DIAG_PLAN["Hard"]) + DIAG_RESERVES)
    hard = 0
    for e in edges:
        if hard >= n_hard:
            break
        if stop and stop():
            break
        if e in easy_edges:
            continue
        a, b = e["source"], e["target"]
        if used_parents[a] >= parent_cap + 1 or used_parents[b] >= parent_cap + 1:
            continue
        kid_pairs = []
        for ca in onto.parents[a].get("child_theme_ids") or []:
            for cb in onto.parents[b].get("child_theme_ids") or []:
                fa, fb = onto.aligned_files(ca), onto.aligned_files(cb)
                if fa and fb:
                    kid_pairs.append((fa[0][1] + fb[0][1], ca, cb, fa, fb))
        kid_pairs.sort(key=lambda x: -x[0])
        cands = []
        for _, ca, cb, fa, fb in kid_pairs[:2]:
            cands += [(row, (ca, cb)) for row in file_pairs(fa, fb, k=3)]
        got = choose("Ontologie-Pfad: Teilthema „{a}“ → „"
                     + onto.by_id[a].get("concept_de", a) + "“ "
                     + rel_de.get(e["relation"], e["relation"]) + " „"
                     + onto.by_id[b].get("concept_de", b) + "“ → Teilthema „{b}“",
                     cands)
        if not got:
            continue
        used_parents[a] += 1
        used_parents[b] += 1
        hard += 1
        ca, cb = got[3], got[4]
        add("Hard", e, [a, b], [ca, cb],
            [f"{a}-HAS_SUBTHEME->{ca}", f"{a}-{e['relation']}->{b}",
             f"{b}-HAS_SUBTHEME->{cb}"], got)
    # Medium: two children of one parent (families not used above first)
    n_med = (want or {}).get("Medium", len(DIAG_PLAN["Medium"]) + DIAG_RESERVES)
    fams = []
    for pid, p in onto.parents.items():
        kids = [(c, onto.aligned_files(c)) for c in p.get("child_theme_ids") or []]
        kids = [(c, f) for c, f in kids if f]
        if len(kids) >= 2:
            kids.sort(key=lambda x: -(len(x[1]) + x[1][0][1]))
            fams.append((used_parents[pid], -len(kids), pid, kids))
    fams.sort()
    tops_used: collections.Counter = collections.Counter()
    med = 0
    for _, _, pid, kids in fams:
        if med >= n_med:
            break
        if stop and stop():
            break
        if used_parents[pid] >= parent_cap:
            continue
        top = _top_sub((kids[0][1][0][0]))[0]
        if tops_used[top] >= (2 if not existing else 3):
            continue
        (c1, f1), (c2, f2) = kids[0], kids[1]
        cands = [(row, (c1, c2)) for row in file_pairs(f1, f2)]
        got = choose("Zwei Teilthemen von „" + onto.by_id[pid].get("concept_de", pid)
                     + "“: „{a}“ und „{b}“", cands)
        if not got:
            continue
        used_parents[pid] += 1
        tops_used[top] += 1
        med += 1
        add("Medium", None, [pid], [c1, c2],
            [f"{pid}-HAS_SUBTHEME->{c1}", f"{pid}-HAS_SUBTHEME->{c2}"], got)
    # types, polarity, reserves, causal intent
    for diff, types in DIAG_PLAN.items():
        ds = [s for s in slots if s["difficulty"] == diff]
        off = sum(1 for s in existing if s["difficulty"] == diff)
        for i, s in enumerate(ds):
            s["reserve"] = i >= len(types) and not existing
            s["question_type"] = types[(i + off) % len(types)]
            if existing:
                s["extended"] = True
            if s["question_type"] == B:
                s["boolean_negative"] = bool(DIAG_BOOL_NEG.get(diff))
            if s.get("edge"):
                s["causal_intent"] = "backward" if i % 2 else "forward"
    for s in slots:
        ent = s.get("bridge_entity")
        s["bridge_display"] = entities[ent]["display"] if ent else None
        s["slot_id"] = "diag-" + hashlib.md5(json.dumps(
            [s["difficulty"], s["question_type"], s["seeds"], s["children"],
             [c["chunk_id"] for c in s["contexts"]]]).encode()).hexdigest()[:10]
    return slots


def extend_diagnostic(want: dict[str, int], parent_cap: int = 2,
                      ac_stop: int | None = None) -> None:
    """Append new primary slots to the diagnostic plan (existing slot ids
    untouched): ``want`` = new slots per difficulty (missing = 0). With
    ``ac_stop`` the search ends once AcademicCloud's request total reaches
    it, and the slots found so far are still written."""
    onto = Onto()
    index = _read_json(INDEX_JSON, None)
    plan_d = _read_json(PLAN_JSON, None)
    call = cached_llm()
    want = {d: want.get(d, 0) for d in DIAG_PLAN}
    stop = (lambda: call.router._ac_total() >= ac_stop) if ac_stop else None
    new = plan_diagnostic(onto, index, call, existing=plan_d["diagnostic"],
                          want=want, parent_cap=parent_cap, stop=stop)
    have = {s["slot_id"] for s in plan_d["diagnostic"]}
    new = [s for s in new if s["slot_id"] not in have]
    plan_d["diagnostic"].extend(new)
    _write_json(PLAN_JSON, plan_d)
    logger.info("extend diagnostic: %d slots appended (%s)", len(new),
                dict(collections.Counter(s["difficulty"] for s in new)))
    logger.info("LLM usage: %s", json.dumps(call.router.usage_summary()))


def extend_main(extra: dict[str, int], series_max: int = SERIES_MAX) -> None:
    """Append reserve slots to the main plan without touching existing
    slots (their ids key the build state), drawn from the coherent topic
    links not used yet."""
    index = _read_json(INDEX_JSON, None)
    plan_d = _read_json(PLAN_JSON, None)
    docs, entities = index["docs"], index["entities"]
    state = _read_json(STATE_JSON, {"accepted": {}, "attempts": {}})
    manual = state.get("manual_reject", {})
    # failed for good: attempted, not accepted, not waiting for an audit
    # redraft; a DROPped slot stays blocked (its link was wrong)
    failed = {s["slot_id"] for s in plan_d["main"]
              if s["slot_id"] in state["attempts"]
              and s["slot_id"] not in state["accepted"]
              and s["slot_id"] not in manual}
    # a DROPped slot is out for good too: its link stays blocked (``tried``)
    # but its entity, documents and chunks may serve another link
    dropped = {sid for sid, why in manual.items() if str(why).startswith("DROP")}
    live = [s for s in plan_d["main"]
            if s["slot_id"] not in failed and s["slot_id"] not in dropped]
    # a failed slot's documents may serve a new link; its exact
    # (type, entity, file set) never comes back
    tried = {(s["question_type"], s["entity"]["key"],
              tuple(sorted({c["file"] for c in s["contexts"]})))
             for s in plan_d["main"]}
    # a dropped link (wrong topic, shortcut, false premise) is wrong for
    # every question type
    tried |= {(qt, s["entity"]["key"],
               tuple(sorted({c["file"] for c in s["contexts"]})))
              for s in plan_d["main"] if s["slot_id"] in dropped
              for qt in TYPE_CODE}
    picker = _Picker(docs, entities, used_slots=live, series_max=series_max)
    pool = _link_pool()
    kinds = {qt: _kind_sequence(k) for qt, n, k in MAIN_PLAN}
    demands = []
    for i in range(max(extra.values())):
        for qt, n in extra.items():
            if i < n:
                demands.append((qt, kinds[qt][i % len(kinds[qt])]))
    added = 0
    for qtype, kind in demands:
        ln = None
        for emax in (1, ENTITY_MAX_RESERVE):
            ln = picker.best(qtype, kind, pool, tried, emax) or \
                picker.best(qtype, None, pool, tried, emax)
            if ln is not None:
                break
        if ln is None:
            logger.warning("extend: no topic link left for %s", qtype)
            continue
        picker.take(ln["entity"], ln["files"])
        picker.used_chunks.update(c["chunk_id"] for c in ln["contexts"])
        slot = _main_slot(qtype, True, ln, entities)
        slot["extended"] = True
        plan_d["main"].append(slot)
        added += 1
        logger.info("extend: %s %s — %s %s", qtype, slot["entity"]["display"],
                    slot["topic"], [docs[f]["year"] for f in ln["files"]])
    _write_json(PLAN_JSON, plan_d)
    logger.info("extend: %d reserve slots appended", added)


def plan() -> None:
    onto = Onto()
    index = _read_json(INDEX_JSON, None)
    if not index:
        raise SystemExit("run --index first")
    main = plan_main(onto, index)
    call = cached_llm()
    diag = plan_diagnostic(onto, index, call)
    _write_json(PLAN_JSON, {"ontology": "v3.4", "main": main, "diagnostic": diag})
    c = collections.Counter((s["question_type"], s["reserve"]) for s in main)
    r = collections.Counter(_slot_reasoning(s) for s in main if not s["reserve"])
    logger.info("plan: main %d slots (%s; primaries by reasoning %s), "
                "diagnostic %d slots", len(main), dict(c), dict(r), len(diag))
    logger.info("LLM usage: %s", json.dumps(call.router.usage_summary()))


# --------------------------------------------------------------------------- #
# Stage 3 — LLM drafting
# --------------------------------------------------------------------------- #
SYS_DRAFT = """\
Du erstellst EIN Element eines deutschsprachigen Evaluationsdatensatzes mit \
MEHRSCHRITTIGEN Fragen (nach dem Vorbild von MuSiQue und 2WikiMultiHopQA) \
für eine Retrieval-Pipeline über ein historisches deutsches Textkorpus \
(Deutsches Textarchiv, 1600–1910). Antworte AUSSCHLIESSLICH mit einem \
gültigen JSON-Objekt ohne Markdown.

Grundregeln:
1. Alles, was Antwort, Teilantworten und Evidenz behaupten, steht in den \
gegebenen KONTEXTEN. Jedes Dokument (K1, K2, K3) bringt einen oder mehrere \
Abschnitte (K1a, K1b, …). Kein eigenes Faktenwissen, keine Ergänzungen.
2. Die Dokumente teilen ein GEMEINSAMES THEMA (angegeben). Die Frage handelt \
von diesem Thema und verknüpft die Dokumente in mehreren DENKSCHRITTEN \
(siehe unten): jeder Schritt ist eine einfache Teilfrage, die genau EIN \
Dokument beantwortet; spätere Schritte bauen auf früheren auf oder führen \
sie zusammen. Kein Dokument allein darf die Gesamtfrage beantworten.
3. Die FRAGE ist eine natürliche, eigenständige Forschungsfrage auf Deutsch, \
wie sie eine Historikerin stellen würde. Sie nennt Personen, Werke, \
Ereignisse, Orte und Jahre so, wie sie in den Kontexten stehen. VERBOTEN in \
der Frage: Verweise auf die Vorlage wie "im Text", "im Kontext", "im \
Auszug", "im vorliegenden Dokument", "K1", "Dokument 1", "laut Quelle".
4. Die Frage darf nicht mit Allgemeinwissen beantwortbar sein: sie zielt auf \
Einzelheiten, die nur diese Texte liefern (wer berichtet was, wann, wo, in \
welchem Zusammenhang).
5. ANTWORT: AUSFÜHRLICH und INFORMATIV, 3–6 deutsche Sätze: der erste Satz \
beantwortet die Frage direkt; die folgenden erläutern den Weg dorthin mit \
den konkreten Angaben JEDES Dokuments (wer schreibt wann was; Namen, Jahre, \
Orte, Zahlen, Begründungen, Zusammenhänge) — alles nur aus den Kontexten. \
Auch jede TEILANTWORT ist ein vollständiger, informativer Satz (kein bloßes \
Stichwort); nur "bridge" nennt die Brücke knapp in wenigen Wörtern. \
Antwort und Teilantworten sind Sachaussagen: kein "im Text", "im Kontext", \
"im Auszug", "K1", "in den vorliegenden Texten" — nenne stattdessen Autor, \
Titel oder Jahr des Dokuments.
6. EVIDENZ je Schritt: 1–3 WÖRTLICHE Zitate (exakt kopierte Satzteile, \
mindestens 6 Wörter, keine Paraphrase, Rechtschreibung des Originals \
beibehalten) aus den Abschnitten DES Dokuments, das der Schritt befragt, \
jeweils mit der Abschnitts-ID (z. B. "K1b"). Braucht eine Teilantwort \
mehrere Abschnitte eines Dokuments, zitiere aus allen.
7. "same_entity": meinen die DOKUMENTE mit dem verbindenden Element dieselbe \
Person / dasselbe Werk / dasselbe Ereignis (nicht jeder Abschnitt muss es \
nennen; false nur bei einer Namensgleichheit verschiedener Personen oder \
Dinge)? "topic_coherent": behandeln die zitierten Abschnitte wirklich das \
gemeinsame Thema? Setze beides ehrlich.
8. "rationale": ein englischer Satz, warum dieses Element mehrschrittiges \
Retrieval fordert.
9. FILTER der Pipeline: (a) Nennt die Frage Jahre oder Zeiträume, dann nennt \
sie auch das Jahr JEDES Dokuments, auf das sich die Antwort stützt (die \
Jahresangabe seiner Kopfzeile, z. B. „in der Schrift von 1841“); ein Jahr, \
das nur ein Ereignis im Text datiert, genügt dafür nicht. (b) Nennt die Frage \
Personen, dann muss zu JEDEM Beleg-Dokument mindestens eine genannte Person \
gehören — als dessen Autor oder als im Dokument erwähnte Person (siehe \
PERSONENFILTER); nenne sonst das Dokument über Jahr, Titel oder Gattung statt \
über eine Person.
"""

TYPE_RULES = {
    F: ("FAKTENTREUE: faktensuchende W-Frage (beginnt mit Was, Welche, Welcher, "
        "Welches, Wer, Wann, Wo, Wie viele, Womit, Wodurch, Wonach, Worauf, "
        "Woran, Wozu, In welchem, An welchem, Aus welchem) — NIEMALS offen mit "
        "'Wie …' oder 'Warum …'. Die Antwort nennt konkrete Fakten (Name, "
        "Jahr, Ort, Titel, Zahl, Amt)."),
    B: ("BOOLESCHE LOGIK: Ja/Nein-Frage, die mit dem Verb beginnt "
        "(Berichtete …?, War …?, Nannte …?, Erschien …?, Trifft es zu …?). "
        "Die Ja/Nein-Entscheidung braucht die Teilantworten ALLER Schritte. "
        "Die Antwort beginnt wörtlich mit 'Ja.' oder 'Nein.' und begründet "
        "ausführlich in 2–5 Sätzen mit den Angaben jedes Dokuments."),
    K: ("KOMPLEXES SCHLIESSEN: offene Frage (Wie, Warum, Inwiefern, Auf welche "
        "Weise), deren Antwort eine Begründung oder einen Zusammenhang über "
        "die Dokumente hinweg gibt."),
    Z: ("KONTEXTUELLE ZUSAMMENFASSUNG: offene Breitenfrage, beginnt mit 'Wie' "
        "(z. B. 'Wie wurde … in … und … dargestellt?'), die die Darstellung des "
        "gemeinsamen Themas über ALLE Dokumente (verschiedene Jahrzehnte und "
        "Gattungen) zusammenfasst."),
    T: ("ZEITLICHER VERGLEICH: Frage, die zwei Zeitpunkte vergleicht und BEIDE "
        "zeitlich benennt — die Erscheinungsjahre der beiden Dokumente (z. B. "
        "'Wie unterschied sich die Darstellung von X in der Schrift von 1781 "
        "von der im Lexikon von 1858?'). Sie benennt den KONKRETEN "
        "Gesichtspunkt, den beide Texte behandeln. Die Antwort benennt "
        "Unterschied bzw. Kontinuität und die zeitliche Reihenfolge mit den "
        "Jahren der Dokumente; ordne Zitate dem richtigen Sprecher zu."),
    U: ("UNBEANTWORTBAR: eine plausibel klingende Frage zum gemeinsamen Thema, "
        "die auf einem ERFUNDENEN konkreten Element beruht (erfundener "
        "Werktitel, erfundene Schrift, erfundenes Ereignis oder erfundene "
        "Begegnung), das weder in den Kontexten noch sonst im Korpus vorkommt. "
        "Die Antwort beginnt wörtlich mit 'Nicht beantwortbar.' und erklärt dann "
        "in 2–5 Sätzen, dass die Quellen dazu nichts belegen, und was sie "
        "stattdessen ausführlich berichten. Gib in 'absent_terms' 1–2 exakte, "
        "unverwechselbare Zeichenketten des erfundenen Elements an (z. B. den "
        "erfundenen Titel), die wörtlich in der Frage stehen und im Korpus "
        "NICHT vorkommen."),
}

REASONING_RULES = {
    "compositional": (
        "DENKSCHRITTE — BRÜCKE (Komposition wie MuSiQue): Schritt 1 fragt ein "
        "Dokument nach einer BRÜCKE — einer Person, einem Werk, einem Ort, "
        "einem Ereignis, einem Begriff oder einer Angabe, die dieses Dokument "
        "nennt. Schritt 2 fragt ein ANDERES Dokument nach dieser Brücke; seine "
        "Teilfrage enthält den Platzhalter '#1' anstelle der Brücke. Die "
        "Gesamtfrage verschachtelt beide Schritte: sie beschreibt die Brücke "
        "nur über die Angaben aus Schritt 1 und NENNT SIE NICHT (sonst wäre "
        "Schritt 1 überflüssig); ihre Antwort ist die Teilantwort von Schritt 2. "
        "'bridge' = die Brücke aus Schritt 1 in wenigen Wörtern. "
        "'bridge_description' = die Kennzeichnung der Brücke über Schritt 1 als "
        "Nominalphrase, die in der Teilfrage von Schritt 2 grammatisch genau "
        "an der Stelle von '#1' stehen kann (z. B. 'die Titelfigur jenes "
        "Werks, mit dem sich Goethe nach Börnes Bericht von 1833 während der "
        "Blockade von Mainz beschäftigte'); die Gesamtfrage ist Schritt 2 mit "
        "dieser Ersetzung.\n"
        "So baust du sie: (1) Nimm als Brücke am besten das VERBINDENDE ELEMENT "
        "selbst (die Person, das Werk, das Ereignis), das beide Dokumente "
        "behandeln. (2) Schritt 1 fragt ein Dokument nach einer Einzelheit, die "
        "die Brücke eindeutig kennzeichnet, und die Antwort ist die Brücke. "
        "(3) Schritt 2 fragt das ANDERE Dokument nach '#1'. (4) Die Gesamtfrage "
        "ist Schritt 2, in dem '#1' durch die Kennzeichnung aus Schritt 1 ersetzt "
        "ist — der Name der Brücke fällt in der Gesamtfrage NICHT, auch nicht "
        "als Vor- oder Nachname. (5) KEINE ABKÜRZUNG: Schritt 1 muss nötig "
        "sein. Nennt das Dokument von Schritt 2 nur EINE Person / EIN Werk / "
        "EIN Ereignis, auf das die Frage passt, oder nennt es die Brücke im "
        "selben Satz wie die Antwort ohnehin, dann beantwortet es die Frage "
        "allein — wähle dann eine Stelle, an der das Dokument von Schritt 2 "
        "MEHRERE Kandidaten nennt (z. B. zwei Dichter, mehrere Feldherren) "
        "und erst Schritt 1 entscheidet, welcher gemeint ist.\n"
        "Muster mit einer Person als Brücke — Schritt 1 (K1): 'Wer wird in der "
        "Chronik von 16xx als Urheber von X genannt?' → 'N. N.'; Schritt 2 (K2): "
        "'Was berichtet das Lexikon von 18xx über Y von #1?' → '…'; Gesamtfrage: "
        "'Was berichtet das Lexikon von 18xx über Y jenes Mannes, den die "
        "Chronik von 16xx als Urheber von X nennt?'\n"
        "Beispiel — Schritt 1 (K2): 'Mit welchem Werk beschäftigte sich Goethe "
        "nach Börnes Bericht von 1833 während der Blockade von Mainz?' → "
        "'Reineke Fuchs'. Schritt 2 (K1): 'Welche Strafe verhängt Reinkings "
        "Policey-Schrift von 1653 über #1?' → 'die Acht als Straßenräuber und "
        "Landfriedbrecher'. Gesamtfrage: 'Welche Strafe verhängt Reinkings "
        "Policey-Schrift von 1653 über die Titelfigur jenes Werks, mit dem "
        "sich Goethe nach Börnes Bericht von 1833 während der Blockade von "
        "Mainz beschäftigte?'"),
    "comparison": (
        "DENKSCHRITTE — VERGLEICH (wie 2WikiMultiHopQA 'comparison'): "
        "Schritt 1 und Schritt 2 erfragen DENSELBEN Gesichtspunkt des "
        "gemeinsamen Themas (z. B. Datum, Zahl, Ort, Urteil, Beschreibung, "
        "Begründung) in zwei verschiedenen Dokumenten. Schritt 3 ('doc': null, "
        "keine Evidenz) vergleicht die beiden Teilantworten (früher/später, "
        "gleich/verschieden, mehr/weniger, Wandel) und nennt das ERGEBNIS des "
        "Vergleichs als seine Teilantwort. Die Gesamtfrage ist erst "
        "mit beiden Teilantworten entscheidbar und NIMMT DAS ERGEBNIS NICHT "
        "VORWEG (nicht: 'insbesondere hinsichtlich der konkreten Anwendung "
        "einerseits und der allgemeinen Formulierung andererseits'). Beide "
        "Dokumente müssen sich wirklich auf dieselbe Sache beziehen (derselbe "
        "Krieg, dieselbe Person, dasselbe Werk) — prüfe, worauf sich "
        "Pronomen wie 'ihm' oder 'er' im Text beziehen. 'bridge' = ''."),
    "inference": (
        "DENKSCHRITTE — SCHLUSS (Inferenz wie 2WikiMultiHopQA 'inference'): "
        "Schritt 1 und Schritt 2 liefern je eine Tatsache aus zwei "
        "verschiedenen Dokumenten (Schritt 2 darf mit '#1' auf Schritt 1 "
        "aufbauen). Schritt 3 ('doc': null, keine Evidenz) zieht daraus eine "
        "Folgerung, die KEIN Dokument allein ausspricht — eine Erklärung, einen "
        "Zusammenhang, eine Entwicklung —, die aber zwingend aus beiden "
        "Tatsachen folgt, nicht aus Weltwissen; die Folgerung ist seine "
        "Teilantwort. Behaupte KEINEN Kausalzusammenhang, den die Texte nicht "
        "tragen (z. B. 'seine Theorie war eine Antwort auf seine Haft'); "
        "prüfe die Zeitfolge (ein späteres Ereignis erklärt keinen früheren "
        "Bericht) und dass beide Texte denselben Vorgang meinen. Unterstellt "
        "die Frage etwas, das die Texte widerlegen, dann sagt die Antwort "
        "das ausdrücklich ('Nein — …'). 'bridge' = '' (oder die "
        "Teilantwort von Schritt 1, wenn Schritt 2 sie mit '#1' benutzt)."),
    "fan-in": (
        "DENKSCHRITTE — SYNTHESE (MuSiQue, zusammenlaufende Schritte): je ein "
        "Schritt pro Dokument erfragt einen Aspekt des gemeinsamen Themas "
        "(Schritt 1 aus K1, Schritt 2 aus K2 …); der letzte Schritt ('doc': "
        "null, keine Evidenz) führt die Aspekte zusammen, mit der Zusammenschau "
        "als Teilantwort. Die Gesamtfrage "
        "verlangt alle Aspekte. 'bridge' = ''."),
    "contrastive": (
        "DENKSCHRITTE — KONTRASTIV UNBEANTWORTBAR (wie MuSiQue): Baue eine "
        "Brückenfrage: Schritt 1 ist aus einem Dokument echt beantwortbar und "
        "liefert die Brücke ('bridge'); Schritt 2 fragt ein ANDERES Dokument "
        "nach der Brücke (Platzhalter '#1'), beruht aber auf dem ERFUNDENEN "
        "Element; seine 'answer' ist null, seine Evidenz zeigt, was dieses "
        "Dokument STATTDESSEN über die Brücke sagt. Die Gesamtfrage nennt die "
        "Brücke nicht, sondern beschreibt sie über Schritt 1 ('bridge_description' "
        "wie bei BRÜCKE)."),
}

JSON_DRAFT = (
    'JSON-Schema: {"question": str, "answer": str, "common_topic": str, '
    '"steps": [{"question": str, "answer": str (null NUR beim erfundenen '
    'Schritt von UNBEANTWORTBAR), "doc": "K1" oder null, "evidence": '
    '[{"ctx": "K1a", "quote": str}, ...]}, ...], '
    '"bridge": str, "bridge_description": str (nur bei Brücke / '
    'Unbeantwortbar, sonst ""), "same_entity": bool, "topic_coherent": bool, '
    '"rationale": str, "absent_terms": [str] (nur bei UNBEANTWORTBAR, sonst [])}'
)


def _ctx_block(ctxs: list[dict]) -> str:
    """Contexts grouped by document: header line, then its chunks."""
    lines: list[str] = []
    seen = None
    for c in ctxs:
        doc = c.get("doc") or c["cid"]
        if doc != seen:
            if seen is not None:
                lines.append("")
            lines.append(f"[{doc}] Dokument: „{c['title'][:160]}“ | Autor: "
                         f"{c['author'] or 'unbekannt'} | Jahr: {c['year']} | "
                         f"Gattung: {c['category']}")
            seen = doc
        if c.get("chunk_summary"):
            lines.append(f"  ({c['cid']}) Abschnitt: {c['chunk_summary'][:200]}")
            lines.append(f"  Text: {c['text']}")
        else:
            lines.append(f"  ({c['cid']}) Text: {c['text']}")
    lines.append("")
    return "\n".join(lines)


def _docs_of(ctxs: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for c in ctxs:
        out.setdefault(c.get("doc") or c["cid"], []).append(c)
    return out


def _ctx_persons(cs: list[dict]) -> list[str]:
    """Persons the S0b gate knows for one document: its author and the
    indexed persons whose names occur in its chunks."""
    from filter_replay_v6 import question_persons

    out = []
    a = (cs[0].get("author") or "").strip()
    if a:
        out.append(a)
    for c in cs:
        for p in question_persons(c.get("text") or ""):
            if p not in out:
                out.append(p)
    return out


def draft_prompt(slot: dict, onto: Onto, feedback: str = "",
                 previous: dict | None = None) -> str:
    qt = slot["question_type"]
    rt = _slot_reasoning(slot)
    lines = [f"FRAGETYP: {TYPE_RULES[qt]}", "", REASONING_RULES[rt]]
    if qt == B:
        lines.append(
            "POLARITÄT: NEIN. Die Frage behauptet etwas plausibel Klingendes, "
            "das ein konkretes Detail im TEXT der Kontexte widerlegt (nicht nur "
            "die Kopfzeile Autor/Jahr). Antwort beginnt mit 'Nein.' und nennt "
            "das widerlegende Detail." if slot.get("boolean_negative") else
            "POLARITÄT: JA. Antwort beginnt mit 'Ja.' und nennt die bestätigenden "
            "Details aus den Kontexten.")
    lines.append("")
    if slot["set"] == "main":
        e = slot["entity"]
        kind = {"person": "PERSON", "work": "WERK", "event": "EREIGNIS"}[e["kind"]]
        lines.append(f"VERBINDENDES ELEMENT ({kind}): {e['display']} "
                     f"({e['role']}; {e['dates']}).")
    else:
        lines += _diag_lines(slot, onto)
    lines.append(f"GEMEINSAMES THEMA (geprüft): {slot['topic']}")
    if slot.get("topic_plan"):
        lines.append(f"Skizze aus der Themenprüfung (nur Anregung; es gelten die "
                     f"DENKSCHRITTE oben): {slot['topic_plan']}")
    lines.append("")
    lines.append("KONTEXTE:")
    lines.append(_ctx_block(slot["contexts"]))
    lines.append("PERSONENFILTER — Personen, die der Personenfilter der "
                 "Pipeline je Dokument kennt (Autor bzw. im Text erwähnt):")
    for doc, cs in _docs_of(slot["contexts"]).items():
        lines.append(f"  {doc}: " + ("; ".join(_ctx_persons(cs))
                                     or "keine (keine Person nennen)"))
    lines.append("")
    if previous:
        lines.append("VORIGER ENTWURF (überarbeite ihn; behalte Inhalt, "
                     "Antwort und Belege bei, soweit die Beanstandung nichts "
                     "anderes verlangt):")
        lines.append(json.dumps({k: previous.get(k) for k in
                                 ("question", "answer", "steps", "bridge",
                                  "absent_terms") if previous.get(k)},
                                ensure_ascii=False))
        lines.append("")
    if feedback:
        lines.append("ACHTUNG — der vorige Entwurf wurde abgelehnt. Behebe:")
        lines.append(feedback)
        lines.append("")
    lines.append(JSON_DRAFT)
    return "\n".join(lines)


def _diag_lines(slot: dict, onto: Onto) -> list[str]:
    out = ["ONTOLOGIE-PFAD, den die Frage abfragen soll "
           f"(Schwierigkeit {slot['difficulty']}):"]
    for cid in slot["seeds"]:
        n = onto.by_id[cid]
        out.append(f"  Eltern-Thema: {n.get('concept_de')} — "
                   f"{(n.get('definition_de') or n.get('definition') or '')[:300]}")
    for cid in slot["children"]:
        n = onto.by_id[cid]
        out.append(f"  Teilthema: {n.get('concept_de')} — "
                   f"{(n.get('definition_de') or n.get('definition') or '')[:300]}")
    e = slot.get("edge")
    if e:
        src = onto.by_id[e["source"]].get("concept_de")
        tgt = onto.by_id[e["target"]].get("concept_de")
        rel = {"ENABLES": "ermöglichte", "INFLUENCES": "beeinflusste"}.get(
            e["relation"], e["relation"])
        out.append(f"  Kausale Verbindung: „{src}“ {rel} „{tgt}“ "
                   f"({e.get('rationale', '')[:200]})")
        if slot.get("causal_intent") == "backward":
            out.append("  Richtung der Frage: RÜCKWÄRTS — fragt, was die "
                       f"Voraussetzungen/Ursachen von „{tgt}“ (K2) waren, "
                       "Antwort führt zu K1.")
        else:
            out.append(f"  Richtung der Frage: VORWÄRTS — fragt, was „{src}“ (K1) "
                       "ermöglichte/beeinflusste, Antwort führt zu K2.")
    bridge = slot.get("bridge_display")
    if bridge:
        out.append(f"GEMEINSAMES ELEMENT beider Dokumente: {bridge} — nutze es "
                   "als Brücke, wenn es trägt.")
    out.append(
        "Jedes Dokument steht für eine Seite des Pfades; die Denkschritte "
        "verbinden sie. Behaupte KEINE direkte Beziehung zwischen den "
        "Dokumenten, die die Texte nicht belegen; jede Teilantwort berichtet "
        "nur, was ihr Dokument sagt. Frage höchstens ~250 Zeichen.")
    out.append("VERBOTEN in der Frage (Anti-Cheating): die folgenden "
               "Themen-Bezeichnungen, auch nicht als Teilphrase — umschreibe sie:")
    for cid in slot["seeds"] + slot["children"]:
        for lab in onto.labels(cid):
            out.append(f"  - {lab}")
    return out


def _extract_json(text: str) -> dict | None:
    """The LAST complete JSON object in ``text``: a model that writes its
    reasoning into the answer (glm-5.3-flash, 2026-10-15) may quote schema
    fragments before the real object."""
    if not text:
        return None
    t = text.strip()
    t = re.sub(r"^```[a-zA-Z]*\n?", "", t)
    t = re.sub(r"\n?```$", "", t)
    found = None
    pos = 0
    while True:
        start = t.find("{", pos)
        if start < 0:
            return found
        depth, in_str, esc, end = 0, False, False, None
        for i, ch in enumerate(t[start:], start):
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = i
                    break
        if end is None:
            return found
        try:
            obj = json.loads(t[start:end + 1])
            if isinstance(obj, dict):
                found = obj
        except Exception:  # noqa: BLE001
            pass
        pos = end + 1


# --------------------------------------------------------------------------- #
# Stage 3b — deterministic checks
# --------------------------------------------------------------------------- #
_META_REF = re.compile(
    r"\b(im|in dem|laut|gemäß|nach dem|aus dem) (Text|Textauszug|Auszug|"
    r"Ausschnitt|vorliegenden|obigen|gegebenen)\b|\bK\d\b|\bAuszug\b|"
    r"\bin den (Kontexten|Texten|Auszügen)\b|\blaut (Kontext|Quelle)\b|"
    r"\b(diese[mn]?|beide[nm]?) (Kontext|Kontexte[n]?|Texte[n]?)\b",
    re.I)
_FACT_START = ("was", "welche", "welcher", "welches", "welchem", "welchen",
               "wer", "wem", "wen", "wessen", "wann", "wo", "woher", "wohin",
               "wie viele", "wie viel", "wie lange", "wie hoch", "wie alt",
               "womit", "wodurch", "wonach", "worauf", "woran", "wozu",
               "worüber", "wovon", "in welche", "an welche", "aus welche",
               "auf welche", "für welche", "mit welche", "von welche",
               "bei welche", "unter welche", "nach welche", "über welche",
               "zu welche", "gegen welche", "durch welche", "seit welche",
               "um welche", "vor welche")
_OPEN_START = ("wie", "warum", "weshalb", "weswegen", "inwiefern",
               "inwieweit", "auf welche weise", "in welcher weise",
               "aus welchem grund", "welche rolle", "welche bedeutung",
               "welchen einfluss", "welche wirkung")
_Q_WORDS = {"wer", "wie", "was", "welche", "welcher", "welches", "wann", "wo",
            "warum", "wodurch", "womit", "woran", "worauf", "wozu", "wonach",
            "inwiefern", "inwieweit", "weshalb", "wessen", "wem", "wen"}




_TEXT_ORDINAL = re.compile(
    r"\b(ersten|zweiten|dritten|vorliegenden|obigen|genannten|gegebenen)\s+"
    r"(Text|Texte|Textes|Texten|Dokument|Dokumente|Dokuments|Dokumenten)\b|"
    r"\b(in|aus) den (drei|beiden|zwei) (vorliegenden |genannten )?"
    r"(Texten|Dokumenten|Schriften)\b", re.I)


_KONTEXT_BAD = re.compile(
    r"\b(?:im|in den|in diesen|aus dem|aus den|laut|gemäß|nach dem|nach den|"
    r"dem|den)\s+(?:(?:beiden|drei|zwei|gegebenen|vorliegenden|genannten|"
    r"ersten|zweiten|dritten)\s+)?Kontext(?:e|en|s)?\b"
    r"(?!\s+(?:der|des|von|vom|eines|einer|seiner|seines|ihrer|ihres|dieser|"
    r"dieses|jener|jenes|zu|zum|zur|mit|um)\b)", re.I)


def _meta_ref(text: str) -> bool:
    """True when the text points at the prompt material rather than at the
    sources' content ("in den Kontexten", "im Kontext", "K1", "im Text");
    content phrases like "im zeitlichen Kontext der …" stay allowed."""
    return bool(_META_REF.search(text) or _TEXT_ORDINAL.search(text)
                or _KONTEXT_BAD.search(text))


def _norm_q(s: str) -> str:
    return " ".join((s or "").lower().replace("„", "").replace("“", "").split())


def _norm_quote(s: str) -> str:
    s = (s or "").replace("ſ", "s").replace("„", '"').replace("“", '"') \
        .replace("”", '"').replace("’", "'").replace("‘", "'")
    s = re.sub(r"[\"'«»‹›]", "", s)
    s = s.replace("…", " ").replace("...", " ")
    return " ".join(s.split()).lower()


def quote_found(quote: str, ctx_text: str) -> bool:
    q, c = _norm_quote(quote), _norm_quote(ctx_text)
    if len(q) < 20:
        return False
    if q in c:
        return True
    m = difflib.SequenceMatcher(None, c, q, autojunk=False)
    blk = m.find_longest_match(0, len(c), 0, len(q))
    if blk.size >= 0.85 * len(q):
        return True
    # tolerate one elided middle part: both halves found in order
    half = len(q) // 2
    a, b = q[:half].strip(), q[half:].strip()
    ia = c.find(a)
    return len(a) >= 15 and len(b) >= 15 and ia >= 0 and c.find(b, ia) >= 0


def _corpus_has(term: str) -> bool:
    """True when ``term`` occurs anywhere in the corpus (case-insensitive)."""
    t = " ".join(term.split())
    if len(t) < 4:
        return True
    r = subprocess.run(["grep", "-rilF", "--include=*.md", "-m1", "--", t,
                        str(CORPUS_DIR)], capture_output=True, text=True,
                       timeout=600)
    return bool(r.stdout.strip())


def normalize_draft(d: dict) -> dict:
    """Top-level ``evidence`` = the union of the steps' evidence, in step
    order (the drafter writes evidence per step only). Bridge chains: a
    step 2 that spells the bridge out gets the MuSiQue placeholder '#1'
    instead; a final question that names the bridge is replaced by the
    composition — step 2 with '#1' replaced by ``bridge_description`` —
    when that composition hides the bridge (the original is kept in
    ``question_drafted``)."""
    steps = d.get("steps")
    if not isinstance(steps, list):
        return d
    bridge = str(d.get("bridge") or "").strip()
    if bridge and len(steps) >= 2 and isinstance(steps[1], dict):
        q2 = str(steps[1].get("question") or "")
        if "#1" not in q2 and len(bridge) >= 3 and bridge in q2:
            steps[1]["question"] = q2.replace(bridge, "#1", 1)
            q2 = steps[1]["question"]
        if "#1" not in q2:
            # 'der in Schritt 1 genannte Dichter' is the placeholder in words
            q2n = _STEP1_REF.sub("#1", q2, count=1)
            if q2n != q2:
                steps[1]["question"] = q2 = q2n
        desc = str(d.get("bridge_description") or "").strip()
        q = str(d.get("question") or "")
        if "#1" in q2 and desc and q and _bridge_named(bridge, q):
            composed = " ".join(q2.replace("#1", desc).split())
            if not _bridge_named(bridge, composed) and composed.endswith("?"):
                d.setdefault("question_drafted", q)
                d["question"] = composed
    ev, seen = [], set()
    for s in steps:
        if not isinstance(s, dict):
            continue
        for e in s.get("evidence") or []:
            if not isinstance(e, dict):
                continue
            item = {"ctx": str(e.get("ctx", "")).strip(),
                    "quote": str(e.get("quote", ""))}
            k = (item["ctx"], _norm_quote(item["quote"]))
            if k not in seen:
                seen.add(k)
                ev.append(item)
    d["evidence"] = ev
    return d


_STEP1_REF = re.compile(
    r"\b(?:de[rnms]|die|das)\s+(?:in|aus|von)\s+Schritt\s*1\s+"
    r"(?:genannt|erwähnt|ermittelt|bestimmt|identifiziert)\w*\s+\w+")

_BRIDGE_IGNORE = {"der", "die", "das", "den", "dem", "des", "ein", "eine",
                  "einer", "und", "von", "zum", "zur", "herr", "frau", "sankt"}


def _bridge_named(bridge: str, q: str) -> bool:
    """True when the final question names the bridge (MuSiQue's shortcut:
    then step 1 is not needed)."""
    qf = _fold(q)
    bf = " ".join(_fold(bridge).strip(" .,;:„“\"'").split())
    if len(bf) >= 4 and bf in " ".join(qf.split()):
        return True
    if any(y in q for y in _YEAR_RE.findall(bridge)):
        return True
    for t in re.findall(r"[A-ZÄÖÜ][\wäöüß]{3,}", bridge):
        tf = _fold(t)
        if tf in _BRIDGE_IGNORE:
            continue
        stem = tf[:max(4, len(tf) - 2)]
        if re.search(r"(?<![a-z])" + re.escape(stem), qf):
            return True
    return False


def _step_problems(slot: dict, d: dict, ctx: dict) -> list[str]:
    """The decomposition (MuSiQue ``question_decomposition``): every
    evidence step reads one document and quotes only it; bridge chains pass
    the step-1 answer on as '#1' and keep it out of the final question;
    comparison / inference / synthesis end in an aggregation step."""
    rt = _slot_reasoning(slot)
    steps = [s for s in d.get("steps") or [] if isinstance(s, dict)]
    docs = {c["doc"] for c in slot["contexts"]}
    errs: list[str] = []
    ev_steps = [s for s in steps if s.get("doc")]
    for i, s in enumerate(steps, 1):
        if not str(s.get("question") or "").strip():
            errs.append(f"Schritt {i}: Teilfrage fehlt.")
        doc = s.get("doc")
        if doc:
            if doc not in docs:
                errs.append(f"Schritt {i}: unbekanntes Dokument '{doc}'.")
                continue
            ev = [e for e in s.get("evidence") or [] if isinstance(e, dict)]
            if not ev:
                errs.append(f"Schritt {i}: Evidenz fehlt.")
            for e in ev:
                c = ctx.get(str(e.get("ctx", "")).strip())
                if c and c["doc"] != doc:
                    errs.append(f"Schritt {i} befragt {doc}, zitiert aber "
                                f"{e.get('ctx')} aus {c['doc']}.")
        open_ok = rt == "contrastive" and i == 2
        if not open_ok and not str(s.get("answer") or "").strip():
            errs.append(f"Schritt {i}: Teilantwort fehlt.")
    if len(ev_steps) < 2:
        errs.append("Mindestens zwei Schritte, die je ein Dokument befragen.")
    elif len({s["doc"] for s in ev_steps}) < 2:
        errs.append("Die Schritte müssen verschiedene Dokumente befragen.")
    if rt in ("compositional", "contrastive"):
        if len(steps) >= 2 and "#1" not in str(steps[1].get("question") or ""):
            errs.append("Brücke: ersetze in der Teilfrage von Schritt 2 die Brücke "
                        f"„{str(d.get('bridge') or '').strip()}“ (bzw. 'der in "
                        "Schritt 1 genannte …') wörtlich durch den Platzhalter "
                        "'#1' — die Teilfrage muss '#1' enthalten.")
        bridge = str(d.get("bridge") or "").strip()
        if not bridge:
            errs.append("'bridge' fehlt: nenne die Brücke aus Schritt 1 knapp in "
                        "wenigen Wörtern.")
        elif len(bridge) > 80:
            errs.append("'bridge' ist zu lang: nur die Brücke selbst in wenigen "
                        "Wörtern (z. B. 'Reineke Fuchs').")
        elif _bridge_named(bridge, d["question"]):
            errs.append(f"Die Gesamtfrage nennt die Brücke „{bridge}“ — beschreibe "
                        "sie nur über die Angaben aus Schritt 1, sonst ist "
                        "Schritt 1 überflüssig.")
        if rt == "contrastive" and len(steps) >= 2 and \
                str(steps[1].get("answer") or "").strip().lower() not in ("", "null", "none"):
            errs.append("Unbeantwortbar: die Teilantwort von Schritt 2 ist null.")
    else:
        if not steps or steps[-1].get("doc"):
            errs.append("Der letzte Schritt führt die Teilantworten zusammen "
                        "('doc': null, ohne Evidenz).")
        if rt == "fan-in" and {s["doc"] for s in ev_steps} != docs:
            errs.append("Synthese: je ein Schritt pro Dokument ("
                        + ", ".join(sorted(docs)) + ").")
    return errs


def check_draft(slot: dict, d: dict, onto: Onto) -> list[str]:
    errs: list[str] = []
    for k in ("question", "answer", "steps"):
        if not d.get(k):
            errs.append(f"Feld '{k}' fehlt")
    if errs:
        return errs
    q, a = d["question"].strip(), d["answer"].strip()
    qt = slot["question_type"]
    rt = _slot_reasoning(slot)
    qn = _norm_q(q)
    first = qn.split()[0] if qn.split() else ""
    if not q.endswith("?"):
        errs.append("Die Frage muss mit '?' enden.")
    if _meta_ref(q):
        errs.append("Die Frage verweist auf die Vorlage (Text/Kontext/Auszug/K1). "
                    "Formuliere sie eigenständig.")
    if len(q) > 360:
        errs.append("Die Frage ist zu lang (max. ~330 Zeichen).")
    if qt == B:
        if first in _Q_WORDS:
            errs.append(f"Boolesche Frage muss mit dem Verb beginnen (beginnt mit '{first}').")
        want = "Nein." if slot.get("boolean_negative") else "Ja."
        if not a.startswith(want):
            errs.append(f"Die Antwort muss mit '{want}' beginnen.")
    elif qt == F:
        if not any(qn.startswith(s) for s in _FACT_START):
            errs.append("Faktentreue-Frage muss faktensuchend beginnen "
                        "(Was/Welche/Wer/Wann/Wo/…), nicht offen mit 'Wie'/'Warum'.")
    elif qt == K:
        if not any(qn.startswith(s) for s in _OPEN_START):
            errs.append("Komplexes Schließen: offene Frage (Wie/Warum/Inwiefern/"
                        "Auf welche Weise).")
    elif qt == Z:
        if not qn.startswith("wie"):
            errs.append("Kontextuelle Zusammenfassung: Frage beginnt mit 'Wie'.")
    elif qt == T:
        from agents.graph_retriever_agent import extract_decades
        got = extract_decades(q)
        if not got or len(got.get("decades") or []) < 2:
            errs.append("Zeitlicher Vergleich: die Frage muss BEIDE Zeitpunkte "
                        "(Jahre/Jahrzehnte/Jahrhundertabschnitte) nennen.")
    elif qt == U:
        if not a.startswith("Nicht beantwortbar."):
            errs.append("Antwort muss mit 'Nicht beantwortbar.' beginnen.")
        terms = [t for t in (d.get("absent_terms") or []) if isinstance(t, str)
                 and t.strip()]
        if not terms:
            errs.append("'absent_terms' fehlt.")
        for t in terms:
            if _corpus_has(t):
                errs.append(f"Das angeblich erfundene Element „{t}“ kommt im Korpus "
                            "vor — erfinde ein Element, das es nicht gibt.")
            elif _norm_q(t) not in qn:
                errs.append(f"„{t}“ muss wörtlich in der Frage stehen.")
    if _meta_ref(a):
        errs.append("Die Antwort verweist auf die Vorlage ('im Text', 'K1' …) — "
                    "formuliere sie als Sachaussage.")
    if len(a) < (120 if qt == U else 180):
        errs.append("Antwort zu knapp: antworte ausführlich und informativ "
                    "(3–6 Sätze mit den konkreten Angaben jedes Dokuments).")
    if len(a) > 1700:
        errs.append("Antwort zu lang (höchstens 6 Sätze).")
    # evidence must be verbatim quotes from the contexts
    ctx = {c["cid"]: c for c in slot["contexts"]}
    used_docs: list[str] = []
    for item in d.get("evidence") or []:
        cid = str(item.get("ctx", "")).strip()
        quote = str(item.get("quote", ""))
        if cid not in ctx:
            errs.append(f"Evidenz verweist auf unbekannten Abschnitt '{cid}'.")
            continue
        if not quote_found(quote, ctx[cid]["text"]):
            heading = _norm_quote(quote.rstrip("…. ")) and _norm_quote(
                quote.rstrip("…. ")) in _norm_quote(ctx[cid].get("chunk_summary", ""))
            errs.append(f"Evidenz ist kein wörtliches Zitat aus {cid}: "
                        f"„{quote[:80]}…“ — "
                        + ("das ist die Abschnittsüberschrift, kein Text; zitiere "
                           "eine Stelle aus dem 'Text:' des Abschnitts."
                           if heading else "kopiere den Wortlaut exakt."))
            continue
        if ctx[cid]["doc"] not in used_docs:
            used_docs.append(ctx[cid]["doc"])
    errs += _step_problems(slot, d, ctx)
    # a multi-step item draws evidence from >= 2 documents (Synthese: all)
    n_docs = len({c["doc"] for c in slot["contexts"]})
    need = n_docs if rt == "fan-in" else 2
    if len(used_docs) < need:
        errs.append(f"Evidenz muss aus mindestens {need} verschiedenen Dokumenten "
                    f"stammen (gefunden: {used_docs or 'keine'}).")
    # same_entity is a soft signal (2026-10-15): the topic check already
    # asked it, the reviewer judges it, and the writer flagged false on links
    # whose texts plainly treat the same event (it read it per chunk)
    if d.get("topic_coherent") is False:
        errs.append("topic_coherent=false: die zitierten Abschnitte behandeln "
                    "das gemeinsame Thema nicht — wähle Abschnitte und Schritte, "
                    "die es tragen.")
    if slot["set"] == "diagnostic":
        for cid in slot["seeds"] + slot["children"]:
            for lab in onto.labels(cid):
                ln = _norm_q(lab)
                if len(ln) >= 4 and ln in qn:
                    errs.append(f"Verbotene Themen-Bezeichnung in der Frage: „{lab}“.")
    if not errs:
        errs += filter_problems(slot, d, onto)
    return errs


def gold_concepts(slot: dict, d: dict, onto: Onto) -> tuple[list, list, list]:
    """(evidence contexts, gold seeds, gold children) of a draft."""
    ids = []
    for e in d.get("evidence") or []:
        if isinstance(e, dict) and e.get("ctx") not in ids:
            ids.append(e.get("ctx"))
    ctx = {c["cid"]: c for c in slot["contexts"]}
    used = [ctx[i] for i in ids if i in ctx]
    if slot["set"] == "main":
        og = onto.ontology_gold(list(dict.fromkeys(c["file"] for c in used)))
        return used, og["seeds"], og["children"]
    return used, list(slot["seeds"]), list(slot["children"])


def _named_ctx_authors(q: str, ctxs: list[dict]) -> list[str]:
    """Context authors the question names by surname ("Reinking" for
    "Theodori Reinkings"): the gazetteer proxy does not know every corpus
    author, the gate does (``persons`` holds every member author)."""
    from agents.graph_retriever_agent import _name_core

    qtok = set(re.findall(r"[a-z]+", _fold(q).replace("-", " ")))
    out = []
    for c in ctxs:
        a = (c.get("author") or "").strip()
        core = _name_core(a)          # the surname position, umlaut-folded
        if len(core) >= 5 and a not in out and any(
                core.startswith(w) or w.startswith(core)
                for w in qtok if len(w) >= 5):
            out.append(a)
    return out


def filter_problems(slot: dict, d: dict, onto: Onto,
                    names: list[str] | None = None) -> list[str]:
    """The pipeline's hard filters on this draft (Evaluation.md §V6.14):
    S0 — when the question names a period, every evidence document's decade
    must lie inside ``extract_decades(question)``; S0b — the persons the
    question names (``names``, default: the gazetteer/corpus-author proxy of
    eval/filter_replay_v6.py) must keep every gold concept alive."""
    from agents.graph_retriever_agent import (
        _family_author_match, _node_author_match, extract_decades)
    from filter_replay_v6 import question_persons

    q = d["question"]
    used, seeds, children = gold_concepts(slot, d, onto)
    used = list({c.get("doc") or c["cid"]: c for c in used}.values())   # per document
    errs: list[str] = []
    dec = extract_decades(q)
    if dec:
        miss = [c for c in used
                if isinstance(c.get("year"), int)
                and (c["year"] // 10) * 10 not in dec["decades"]]
        if miss:
            errs.append(
                "Zeitfilter: Die Frage nennt Zeitangaben (" + (dec["raw"] or "")
                + "), aber nicht das Jahr von " + ", ".join(
                    f"{c.get('doc') or c['cid']} ({c['year']})" for c in miss)
                + ". Nenne das Erscheinungsjahr jedes Beleg-Dokuments (oder "
                "gar keine Zeitangabe); ein Ereignisjahr im Text genügt nicht.")
    if names is None:
        names = question_persons(q) + _named_ctx_authors(q, slot["contexts"])
    if names and seeds:
        snap = onto.snap()
        bad_seeds = [s for s in seeds if not _family_author_match(snap, s, names)]
        bad_kids = [c for c in children
                    if not _node_author_match(snap.nodes.get(c), names)]
        if bad_seeds or bad_kids:
            bad = set(bad_seeds) | set(bad_kids)
            docs = [c for c in used
                    if onto.file_parent.get(c["file"]) in bad
                    or onto.file_child.get(c["file"]) in bad] or used
            by_doc = _docs_of(slot["contexts"])
            hints = []
            for c in docs:
                known = _ctx_persons(by_doc.get(c.get("doc") or c["cid"], [c]))
                hints.append(f"{c.get('doc') or c['cid']} ({c['year']}): "
                             + ("; ".join(known[:6]) if known else "keine bekannte Person"))
            titles = ", ".join(
                f"„{(cs[0].get('title') or '').split('–')[0].strip()[:60]}“ von {cs[0].get('year')}"
                for cs in by_doc.values())
            errs.append(
                "Personenfilter: Keine der genannten Personen ("
                + ", ".join(names) + ") gehört zu " + ", ".join(
                    f"{c.get('doc') or c['cid']} ({c['year']})" for c in docs)
                + " — weder als Autor noch als dort erwähnte Person; die "
                "Pipeline fände dieses Dokument nicht. ENTWEDER nenne zu jedem "
                "Beleg-Dokument eine Person, die es kennt (" + " | ".join(hints)
                + "), ODER nenne in der Frage überhaupt KEINE Person (auch keinen "
                "Autor) und bezeichne die Dokumente über Titel, Gattung und Jahr: "
                + titles + ".")
    return errs


# --------------------------------------------------------------------------- #
# Stage 3c — LLM verification (solver + grader)
# --------------------------------------------------------------------------- #
SYS_SOLVE = ("Du beantwortest Fragen zu historischen deutschen Texten in 1–3 "
             "deutschen Sätzen, nur mit dem, was die gegebenen Texte sagen. "
             "Vergleiche und Zusammenfassungen darfst du aus den Aussagen der "
             "Texte ableiten. Nur wenn die Texte zur Frage nichts Wesentliches "
             "enthalten oder die Frage auf etwas beruht, das in den Texten "
             "nicht vorkommt, antworte mit 'Nicht beantwortbar.' und einem "
             "kurzen Grund. Erfinde nichts.")
SYS_CLOSED = ("Beantworte die Frage aus deinem eigenen Wissen in 1–3 deutschen "
              "Sätzen. Wenn du es nicht sicher weißt, antworte genau "
              "'Unbekannt.'.")
SYS_GRADE = ("Du bist ein strenger Prüfer. Vergleiche Kandidaten-Antworten mit "
             "einer Referenzantwort. Antworte nur mit JSON.")


def solve_prompt(q: str, ctxs: list[dict] | None) -> str:
    if ctxs is None:
        return f"Frage: {q}"
    return f"TEXTE:\n{_ctx_block(ctxs)}\nFrage: {q}\nAntwort nur aus den TEXTEN:"


def grade_prompt(q: str, gold: str, cands: dict[str, str]) -> str:
    lines = [f"FRAGE: {q}", f"REFERENZANTWORT: {gold}", "", "KANDIDATEN:"]
    for k, v in cands.items():
        lines.append(f"[{k}] {v}")
    lines += ["",
              "Bewerte JEDEN Kandidaten einzeln gegen die Referenz:",
              "- \"korrekt\": enthält alle wesentlichen Aussagen der Referenz "
              "(Formulierung egal), keine widersprechende Aussage;",
              "- \"teilweise\": nur ein Teil der wesentlichen Aussagen;",
              "- \"falsch\": widerspricht der Referenz oder verfehlt sie;",
              "- \"verweigert\": sagt, die Frage sei nicht beantwortbar / "
              "unbekannt.",
              'JSON: {"<Kandidat>": {"verdict": "korrekt|teilweise|falsch|'
              'verweigert", "why": "kurz"}, ...}']
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Build loop
# --------------------------------------------------------------------------- #
class Cache:
    def __init__(self, path: Path):
        self.path = path
        self.data = _read_json(path, {})
        self.lock = threading.Lock()
        self._dirty = 0

    def get(self, key: str):
        with self.lock:
            return self.data.get(key)

    def put(self, key: str, val) -> None:
        with self.lock:
            self.data[key] = val
            self._dirty += 1
            if self._dirty >= 1:
                _write_json(self.path, self.data)
                self._dirty = 0


def _cacheable(purpose: str, text: str) -> bool:
    """A JSON reply that does not parse (cut off mid-object, 2026-10-15:
    glm-5.3-flash reasoning ate the output budget) must not be replayed."""
    if purpose == "topic" or purpose.startswith("draft"):
        return _extract_json(text) is not None
    return True


def cached_llm():
    """``call(purpose, system, user, max_tokens, temperature) -> (text, lane)``
    over the dataset lanes, cached by prompt hash in ``_v6_llm_cache.json``
    (the same key scheme as ``Builder._llm``)."""
    from llm_lanes_v6 import DatasetLLM

    llm, cache = DatasetLLM(), Cache(CACHE_JSON)

    def call(purpose: str, system: str, user: str, max_tokens: int,
             temperature: float) -> tuple[str, str]:
        key = hashlib.sha1(f"{purpose}\x00{system}\x00{user}\x00{temperature}"
                           .encode()).hexdigest()
        hit = cache.get(key)
        if hit:
            return hit["text"], hit["lane"]
        text, lane = llm.chat(system, user, max_tokens=max_tokens,
                              temperature=temperature)
        if _cacheable(purpose, text):
            cache.put(key, {"purpose": purpose, "text": text, "lane": lane})
        return text, lane

    call.router = llm.router
    return call


PENDING = "pending"   # build_slot: drafted, waiting for the reviewer


class Builder:
    def __init__(self, verifier: str = "claude") -> None:
        from llm_lanes_v6 import DatasetLLM

        self.onto = Onto()
        self.llm = DatasetLLM()
        self.cache = Cache(CACHE_JSON)
        self.state = _read_json(STATE_JSON, {"accepted": {}, "attempts": {}})
        self.state.setdefault("pending", {})
        self.verifier = verifier      # "claude" (review packets) | "llm"
        self.lock = threading.Lock()

    def _llm(self, purpose: str, system: str, user: str, max_tokens: int,
             temperature: float) -> tuple[str, str]:
        key = hashlib.sha1(f"{purpose}\x00{system}\x00{user}\x00{temperature}"
                           .encode()).hexdigest()
        hit = self.cache.get(key)
        if hit:
            return hit["text"], hit["lane"]
        text, lane = self.llm.chat(system, user, max_tokens=max_tokens,
                                   temperature=temperature)
        if _cacheable(purpose, text):
            self.cache.put(key, {"purpose": purpose, "text": text, "lane": lane})
        return text, lane

    def _save_state(self) -> None:
        with self.lock:
            _write_json(STATE_JSON, self.state)

    # ---------------------------------------------------------------- verify
    def verify(self, slot: dict, d: dict) -> tuple[bool, dict, str]:
        qt = slot["question_type"]
        q, gold = d["question"], d["answer"]
        used_docs = _evidence_docs(slot, d)
        runs: dict[str, str] = {}
        runs["mit_Kontexten"], _ = self._llm(
            "solve", SYS_SOLVE, solve_prompt(q, slot["contexts"]), 400, 0.0)
        if qt not in (U, B):
            runs["ohne_Kontext"], _ = self._llm(
                "closed", SYS_CLOSED, solve_prompt(q, None), 300, 0.0)
        if qt != U and len(used_docs) >= 2:
            for doc in used_docs:
                cs = [c for c in slot["contexts"] if c.get("doc") == doc]
                runs[f"nur_{doc}"], _ = self._llm(
                    "single", SYS_SOLVE, solve_prompt(q, cs), 400, 0.0)
        raw, _ = self._llm("grade", SYS_GRADE, grade_prompt(q, gold, runs), 700, 0.0)
        g = _extract_json(raw) or {}
        verdict = {k: str((g.get(k) or {}).get("verdict", "?")).lower()
                   for k in runs}
        problems = []
        main_v = verdict.get("mit_Kontexten")
        if qt == U:
            if main_v != "verweigert" and not runs["mit_Kontexten"].strip() \
                    .lower().startswith("nicht beantwortbar"):
                problems.append("Mit den Kontexten beantwortet der Löser die "
                                "Frage doch — das erfundene Element muss klarer "
                                "erfunden und zentral für die Frage sein.")
        elif qt == B:
            from metrics import boolean_polarity
            want = not slot.get("boolean_negative")
            got = boolean_polarity(runs["mit_Kontexten"])
            if got is None:
                got = {"korrekt": want, "falsch": not want}.get(main_v)
            if got != want:
                problems.append("Mit den Kontexten kommt der Löser zur "
                                "entgegengesetzten Ja/Nein-Antwort — das "
                                "entscheidende Detail muss eindeutig in den "
                                "Kontexten stehen.")
        else:
            if main_v == "teilweise":
                problems.append("Ein Löser mit den Kontexten beantwortet die "
                                "Frage nur teilweise wie die Referenz: die Frage "
                                "ist zu offen. Benenne in der Frage genau die "
                                "Gesichtspunkte, die die Referenzantwort enthält, "
                                "und streiche Deutungen, die kein Text äußert.")
            elif main_v != "korrekt":
                problems.append(f"Mit den Kontexten gelingt die Antwort nicht "
                                f"('{main_v}'): Referenzantwort und Frage müssen "
                                "exakt aus den Kontexten folgen; prüfe, wer was "
                                "sagt, und erfinde keine Bewertung.")
        if verdict.get("ohne_Kontext") == "korrekt":
            problems.append("Die Frage ist ohne Kontexte aus Allgemeinwissen "
                            "beantwortbar — frage nach korpusspezifischen "
                            "Einzelheiten (wer berichtet was, wann, wo).")
        singles = [k for k in verdict if k.startswith("nur_")]
        if singles and any(verdict[k] == "korrekt" for k in singles):
            problems.append("Ein einzelner Kontext genügt bereits — die Frage "
                            "muss die Verknüpfung ALLER genannten Dokumente "
                            "erfordern.")
        report = {"verifier": "qwen-llm", "runs": runs, "verdicts": verdict,
                  "grader_raw": raw if not g else None}
        return (not problems), report, " ".join(problems)

    def _safe_build(self, slot: dict) -> dict | None:
        try:
            return self.build_slot(slot)
        except Exception:  # noqa: BLE001 — one bad slot must not stop a group
            logger.exception("slot %s failed", slot["slot_id"])
            return None

    # ---------------------------------------------------------------- slot
    def build_slot(self, slot: dict) -> dict | str | None:
        sid = slot["slot_id"]
        if sid in self.state["accepted"]:
            return self.state["accepted"][sid]
        if sid in self.state["pending"]:
            return PENDING
        # an audit / review rejection (``--reject``, ``--review-import``)
        # seeds the first redraft, which revises the rejected draft;
        # "DROP: …" retires the slot (its reserve takes over)
        manual = self.state.get("manual_reject", {}).get(sid)
        if manual and manual.startswith("DROP"):
            return None
        feedback = f"- {manual}" if manual else ""
        previous = ((self.state.get("rejected_items", {}).get(sid) or {})
                    .get("draft") if manual else None)
        history = []
        first = 1 if manual else 0
        for attempt in range(first, MAX_REDRAFTS + 1 + first):
            temp = 0.4 + 0.15 * attempt
            raw, lane = self._llm(f"draft{attempt}", SYS_DRAFT,
                                  draft_prompt(slot, self.onto, feedback,
                                               previous), 2200, temp)
            d = _extract_json(raw)
            if d:
                d = normalize_draft(d)
            if not d:
                feedback = "Die Ausgabe war kein gültiges JSON."
                history.append({"attempt": attempt, "error": feedback})
                continue
            errs = check_draft(slot, d, self.onto)
            if errs:
                feedback = "\n".join(f"- {e}" for e in errs)
                history.append({"attempt": attempt, "draft": d, "errors": errs})
                previous = d
                continue
            if self.verifier == "claude":
                history.append({"attempt": attempt, "draft": d,
                                "status": "pending review"})
                item = {"slot_id": sid, "draft": d, "draft_lane": lane,
                        "attempts": attempt + 1,
                        "question_type": slot["question_type"],
                        "boolean_negative": slot.get("boolean_negative")}
                with self.lock:
                    self.state["pending"][sid] = item
                    self.state["attempts"].setdefault(sid, []).extend(history)
                self._save_state()
                return PENDING
            ok, rep, why = self.verify(slot, d)
            history.append({"attempt": attempt, "draft": d, "verification": rep,
                            "problems": why})
            if ok:
                item = {"slot_id": sid, "draft": d, "verification": rep,
                        "draft_lane": lane, "attempts": attempt + 1,
                        "question_type": slot["question_type"],
                        "boolean_negative": slot.get("boolean_negative")}
                with self.lock:
                    self.state["accepted"][sid] = item
                    self.state["attempts"][sid] = history
                self._save_state()
                return item
            feedback = f"- {why}"
        with self.lock:
            self.state["attempts"].setdefault(sid, []).extend(history)
        self._save_state()
        return None

    def run(self, workers: int = 4, only: set[str] | None = None) -> None:
        plan_d = _read_json(PLAN_JSON, None)
        if not plan_d:
            raise SystemExit("run --plan first")
        if only:
            # targeted rebuild (e.g. the filter-alignment rewrites): exactly
            # these slots, no reserve hand-off, every other slot untouched
            todo = []
            for s in plan_d["main"] + plan_d["diagnostic"]:
                if s["slot_id"] not in only:
                    continue
                # a reserve keeps the type / polarity it took over
                prev = (self.state["accepted"].get(s["slot_id"])
                        or self.state["pending"].get(s["slot_id"])
                        or self.state.get("rejected_items", {}).get(s["slot_id"]))
                if prev:
                    s = {**s, "question_type": prev["question_type"],
                         "boolean_negative": prev.get("boolean_negative")}
                todo.append(s)
            with ThreadPoolExecutor(workers) as pool:
                for s, item in zip(todo, pool.map(self._safe_build, todo)):
                    logger.info("%s %s: %s", s["slot_id"], s["question_type"],
                                "PENDING" if item == PENDING else
                                "ACCEPT" if item else "reject")
            logger.info("LLM usage: %s",
                        json.dumps(self.llm.router.usage_summary()))
            return
        groups: dict[tuple, list[dict]] = collections.defaultdict(list)
        for s in plan_d["main"]:
            groups[("main", s["question_type"])].append(s)
        for s in plan_d["diagnostic"]:
            groups[("diagnostic", s["difficulty"])].append(s)

        def run_group(g):
            """Primaries first; each failed primary hands its question type
            and Boolean polarity to the next reserve of the group."""
            prim = [s for s in groups[g] if not s["reserve"]]
            res = [s for s in groups[g] if s["reserve"]]
            done, missing = 0, []
            for s in prim:
                item = self._safe_build(s)
                done += bool(item)
                if not item:
                    missing.append((s["question_type"], s.get("boolean_negative")))
                logger.info("%s %s %s: %s (%d/%d)", g, s["slot_id"],
                            s["question_type"],
                            "PENDING" if item == PENDING else
                            "ACCEPT" if item else "reject", done, len(prim))
            for s in res:
                if not missing:
                    break
                acc = self.state["accepted"].get(s["slot_id"])
                qt, neg = (acc["question_type"], acc.get("boolean_negative")) \
                    if acc else missing[0]
                if (qt, neg) not in missing:
                    continue
                s["question_type"], s["boolean_negative"] = qt, neg
                item = self._safe_build(s)
                if item:
                    done += 1
                    missing.remove((qt, neg))
                logger.info("%s %s %s (reserve): %s (%d/%d)", g, s["slot_id"],
                            qt, "PENDING" if item == PENDING else
                            "ACCEPT" if item else "reject", done, len(prim))
            return g, done, len(prim)

        with ThreadPoolExecutor(workers) as pool:
            for g, got, need in pool.map(run_group, list(groups)):
                logger.info("group %s done: %d/%d", g, got, need)
        logger.info("LLM usage: %s", json.dumps(self.llm.router.usage_summary()))


# --------------------------------------------------------------------------- #
# Stage 4 — emit
# --------------------------------------------------------------------------- #
FIELDS = ["id", "set", "source", "difficulty", "question_type",
          "gold_evidence_relations", "question", "gold_answer",
          "gold_seed_concepts", "gold_child_concepts", "gold_files",
          "evidence", "decade_filter_expected", "query_language",
          "authoring_rationale", "gold_chunk_ids", "answerable",
          "reasoning_type", "hops", "common_topic", "bridge", "decomposition",
          "context_chunk_ids",
          "linking_entity", "linking_entity_kind", "context_years",
          "context_categories", "ontology_path_kind", "person_names",
          "author_filter_survives", "decade_filter_survives",
          "verification", "draft_lane"]


def _decomposition(slot: dict, d: dict) -> list[dict]:
    """MuSiQue-style ``question_decomposition``: per step the sub-question,
    its answer, the document and the chunks its evidence quotes."""
    ctx = {c["cid"]: c for c in slot["contexts"]}
    files = {c["doc"]: c["file"] for c in slot["contexts"]}
    out = []
    for i, s in enumerate([s for s in d.get("steps") or [] if isinstance(s, dict)], 1):
        ev = [e for e in s.get("evidence") or [] if isinstance(e, dict)]
        out.append({
            "step": i, "question": str(s.get("question") or "").strip(),
            "answer": s.get("answer"), "doc": s.get("doc"),
            "file": files.get(s.get("doc")),
            "chunk_ids": list(dict.fromkeys(ctx[e["ctx"]]["chunk_id"] for e in ev
                                            if e.get("ctx") in ctx)),
            "evidence": [_ws(e.get("quote", "")) for e in ev],
        })
    return out


def _row(slot: dict, item: dict, onto: Onto) -> dict:
    from agents.graph_retriever_agent import extract_decades
    from filter_replay_v6 import question_persons, replay_item

    d = normalize_draft(item["draft"])
    ev = [e for e in d["evidence"] if isinstance(e, dict)]
    ctx = {c["cid"]: c for c in slot["contexts"]}
    used = list({e["ctx"]: ctx[e["ctx"]] for e in ev if e["ctx"] in ctx}.values())
    files = list(dict.fromkeys(c["file"] for c in used))
    by_doc = {}
    for c in used:
        by_doc.setdefault(c["doc"], c)
    qt = slot["question_type"]
    if slot["set"] == "main":
        og = onto.ontology_gold(files)
        seeds, children, rels, kind = (og["seeds"], og["children"],
                                       og["relations"], og["path_kind"])
        difficulty = "Medium" if len(files) <= 2 else "Hard"
        e = slot["entity"]
        source = f"{e['kind']}:{e['display']}"
        link_ent, link_kind = e["display"], e["kind"]
    else:
        seeds, children, rels = slot["seeds"], slot["children"], slot["relations"]
        kind = {"Easy": "causal-link", "Medium": "same-family",
                "Hard": "causal-link"}[slot["difficulty"]]
        difficulty = slot["difficulty"]
        source = "ontology:" + "+".join(seeds)
        link_ent = slot.get("bridge_display") or ""
        link_kind = "ontology-path"
    # the persons the question names: the reviewer's reading (stand-in for
    # the Orchestrator's LLM), else the gazetteer proxy
    names = (item.get("person_names") if "person_names" in item
             else question_persons(d["question"]))
    dec = extract_decades(d["question"])
    dec_list = (dec or {}).get("decades") or []
    years = [str(c["year"]) for c in by_doc.values()]
    rp = replay_item(onto.snap(), {
        "id": "", "set": slot["set"], "question_type": qt,
        "question": d["question"], "gold_seed_concepts": "|".join(seeds),
        "gold_child_concepts": "|".join(children),
        "context_years": "|".join(years)}, names)
    dec_surv = (all(rp["seed_decade_ok"].values())
                and all(rp["child_decade_ok"].values())) if dec_list else None
    auth_surv = (all(rp["seed_author_ok"].values())
                 and all(rp["child_author_ok"].values())) if names else None
    ver = item["verification"]
    v = ver["verdicts"]
    judg = ver.get("judgments") or {}
    qid = (f"{slot['set']}-{TYPE_CODE[qt]}-"
           + hashlib.md5(d["question"].encode()).hexdigest()[:8])
    decomp = _decomposition(slot, d)
    rt = _slot_reasoning(slot)
    steps_d = [x for x in d.get("steps") or [] if isinstance(x, dict)]
    uses_bridge = rt in ("compositional", "contrastive") or (
        rt == "inference" and len(steps_d) >= 2
        and "#1" in str(steps_d[1].get("question") or ""))
    bridge = str(d.get("bridge") or "").strip() if uses_bridge else ""
    return {
        "id": qid, "set": slot["set"], "source": source,
        "difficulty": difficulty, "question_type": qt,
        "gold_evidence_relations": "|".join(rels),
        "question": d["question"].strip(), "gold_answer": d["answer"].strip(),
        "gold_seed_concepts": "|".join(seeds),
        "gold_child_concepts": "|".join(children),
        "gold_files": "|".join(files),
        "evidence": " || ".join(_ws(e["quote"]) for e in ev),
        "decade_filter_expected": ",".join(str(x) for x in dec_list),
        "query_language": "de",
        "authoring_rationale": (d.get("rationale") or "").strip(),
        "gold_chunk_ids": "|".join(c["chunk_id"] for c in used),
        "answerable": "false" if qt == U else "true",
        "reasoning_type": rt, "hops": len(decomp),
        "common_topic": (d.get("common_topic") or slot.get("topic") or "").strip(),
        "bridge": bridge,
        "decomposition": json.dumps(decomp, ensure_ascii=False),
        # every chunk of the gold documents the writer saw (the topic
        # chunks): graded relevance 1; the quoted chunks are grade 2
        "context_chunk_ids": "|".join(c["chunk_id"] for c in slot["contexts"]
                                      if c["file"] in files),
        "linking_entity": link_ent, "linking_entity_kind": link_kind,
        "context_years": "|".join(years),
        "context_categories": "|".join(c["category"] for c in by_doc.values()),
        "ontology_path_kind": kind,
        "person_names": "|".join(names),
        "author_filter_survives": "" if auth_surv is None else str(auth_surv).lower(),
        "decade_filter_survives": "" if dec_surv is None else str(dec_surv).lower(),
        "verification": ";".join(
            # only the LLM verifier is named; the reviewed path records none
            ([f"verifier={ver['verifier']}"] if ver.get("verifier") else [])
            + [f"{k}={val}" for k, val in v.items()]
            + [f"{k}={str(val).lower()}" for k, val in judg.items()]),
        "draft_lane": item.get("draft_lane", ""),
        "_slot_id": slot["slot_id"],
        "_decomposition": decomp,
        "_all_contexts": slot["contexts"],
        "_absent_terms": d.get("absent_terms") or [],
    }


def _group_key(s: dict) -> tuple:
    return (s["set"], s["question_type"]) if s["set"] == "main" else \
        (s["set"], s["difficulty"])


def emit() -> None:
    onto = Onto()
    plan_d = _read_json(PLAN_JSON, None)
    state = _read_json(STATE_JSON, {"accepted": {}})
    report = {"ontology": "v3.4", "sets": {}}
    for set_name, csv_p, jsonl_p in (("main", MAIN_CSV, MAIN_JSONL),
                                     ("diagnostic", DIAG_CSV, DIAG_JSONL)):
        rows = []
        # cap each group at its quota, primaries first (a reserve and a
        # re-accepted primary must not both enter the set)
        quota: collections.Counter = collections.Counter()
        for s in plan_d[set_name]:
            if not s["reserve"]:
                quota[_group_key(s)] += 1
        taken: collections.Counter = collections.Counter()
        for s in sorted(plan_d[set_name], key=lambda x: x["reserve"]):
            item = state["accepted"].get(s["slot_id"])
            if not item:
                continue
            g = _group_key(s)
            if taken[g] >= quota[g]:
                continue
            taken[g] += 1
            s = {**s, "question_type": item.get("question_type",
                                                 s["question_type"]),
                 "boolean_negative": item.get("boolean_negative")}
            rows.append(_row(s, item, onto))
        order = [F, B, K, Z, T, U]
        rows.sort(key=lambda r: (order.index(r["question_type"]),
                                 r["difficulty"], r["id"]))
        with jsonl_p.open("w", encoding="utf-8") as fh:
            for r in rows:
                out = {k: r[k] for k in FIELDS}
                out["decomposition"] = r["_decomposition"]
                out["slot_id"] = r["_slot_id"]
                out["contexts"] = [{k: c.get(k) for k in (
                    "cid", "doc", "chunk_id", "file", "title", "author", "year",
                    "category", "role", "chunk_summary", "text")}
                    for c in r["_all_contexts"]]
                if r["_absent_terms"]:
                    out["absent_terms"] = r["_absent_terms"]
                fh.write(json.dumps(out, ensure_ascii=False) + "\n")
        with csv_p.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS, quoting=csv.QUOTE_ALL)
            w.writeheader()
            for r in rows:
                w.writerow({k: r[k] for k in FIELDS})
        report["sets"][set_name] = {
            "n": len(rows),
            "types": dict(collections.Counter(r["question_type"] for r in rows)),
            "difficulty": dict(collections.Counter(r["difficulty"] for r in rows)),
            "path_kind": dict(collections.Counter(r["ontology_path_kind"] for r in rows)),
            "entity_kind": dict(collections.Counter(r["linking_entity_kind"] for r in rows)),
            "reasoning": dict(collections.Counter(r["reasoning_type"] for r in rows)),
            "hops": dict(collections.Counter(r["hops"] for r in rows)),
            "chunks_per_item": dict(collections.Counter(
                len(r["gold_chunk_ids"].split("|")) for r in rows)),
        }
        logger.info("%s: %d rows -> %s", set_name, len(rows), csv_p.name)
    _write_json(REPORT_JSON, report)


def recheck() -> None:
    """Re-run the deterministic checks on every accepted item (after a rule
    change); failures leave ``accepted`` with the complaint as feedback."""
    onto = Onto()
    plan_d = _read_json(PLAN_JSON, None)
    state = _read_json(STATE_JSON, {"accepted": {}, "attempts": {}})
    slots = {s["slot_id"]: s for s in plan_d["main"] + plan_d["diagnostic"]}
    n = 0
    for sid, item in list(state["accepted"].items()):
        s = {**slots[sid], "question_type": item["question_type"],
             "boolean_negative": item.get("boolean_negative")}
        errs = check_draft(s, item["draft"], onto)
        if errs:
            n += 1
            logger.info("recheck %s: %s", sid, errs)
            state.setdefault("manual_reject", {})[sid] = " ".join(errs)
            state.setdefault("rejected_items", {})[sid] = item
            del state["accepted"][sid]
    _write_json(STATE_JSON, state)
    logger.info("recheck: %d of %d accepted items sent back", n,
                n + len(state["accepted"]))


def reject(pairs: list[str]) -> None:
    """Audit rejections: ``--reject SLOT_ID=reason`` (German feedback for a
    redraft) or ``SLOT_ID=DROP: reason`` (retire the slot)."""
    state = _read_json(STATE_JSON, {"accepted": {}, "attempts": {}})
    for pr in pairs:
        sid, _, reason = pr.partition("=")
        item = state["accepted"].pop(sid, None)
        if item:
            state.setdefault("rejected_items", {})[sid] = item
        state.setdefault("manual_reject", {})[sid] = reason
        logger.info("rejected %s: %s", sid, reason)
    _write_json(STATE_JSON, state)


# --------------------------------------------------------------------------- #
# Stage 3d — review by the solving/grading model (Claude)
# --------------------------------------------------------------------------- #
def _evidence_docs(slot: dict, d: dict) -> list[str]:
    docs = {c["cid"]: c.get("doc") or c["cid"] for c in slot["contexts"]}
    out = []
    for e in d.get("evidence") or []:
        if isinstance(e, dict) and docs.get(e.get("ctx")) and \
                docs[e["ctx"]] not in out:
            out.append(docs[e["ctx"]])
    return out


def _review_runs(slot: dict, d: dict) -> list[str]:
    """The answer runs a review needs: closed book (not for Boolean /
    Unbeantwortbar), with all contexts, one run per evidence DOCUMENT (all
    its chunks; all types except Unbeantwortbar), and one check per
    evidence step (MuSiQue single-hop answerability: is the sub-answer
    supported by that step's document?)."""
    qt = slot["question_type"]
    used = _evidence_docs(slot, d)
    runs = []
    if qt not in (U, B):
        runs.append("ohne_Kontext")
    runs.append("mit_Kontexten")
    if qt != U and len(used) >= 2:
        runs += [f"nur_{doc}" for doc in used]
    steps = [s for s in d.get("steps") or [] if isinstance(s, dict)]
    runs += [f"schritt_{i}" for i, s in enumerate(steps, 1) if s.get("doc")]
    return runs


JUDGMENTS = {
    "topic_coherent": "Die zitierten Abschnitte behandeln kein gemeinsames "
                      "konkretes Thema.",
    "multi_step": "Die Frage verlangt keine echten Denkschritte über die "
                  "Dokumente hinweg (ein Schritt ist überflüssig, oder die "
                  "Teile stehen unverbunden nebeneinander).",
    "reasonable": "Die Frage ist gekünstelt — so würde niemand fragen; "
                  "formuliere eine natürliche Forschungsfrage zum Thema.",
}


def review_decision(qt: str, verdicts: dict, judgments: dict | None = None,
                    rt: str = "") -> tuple[bool, str]:
    """Accept rule: with contexts korrekt (Unbeantwortbar: verweigert);
    closed book and every single document NOT korrekt; every step korrekt
    from its own document (the unanswerable step 2: verweigert); topic
    coherent, truly multi-step, reasonable."""
    main_v = verdicts.get("mit_Kontexten")
    probs = []
    if qt == U:
        if main_v != "verweigert":
            probs.append("Mit den Kontexten ist die Frage doch beantwortbar.")
    elif main_v != "korrekt":
        probs.append(f"Mit den Kontexten: '{main_v}'.")
    if verdicts.get("ohne_Kontext") == "korrekt":
        probs.append("Ohne Kontexte aus Allgemeinwissen beantwortbar.")
    if any(v == "korrekt" for k, v in verdicts.items() if k.startswith("nur_")):
        probs.append("Ein einzelnes Dokument genügt.")
    for k, v in verdicts.items():
        if not k.startswith("schritt_"):
            continue
        want = "verweigert" if (rt == "contrastive" and k == "schritt_2") else "korrekt"
        if v != want:
            probs.append(f"Schritt {k[8:]} ist aus seinem Dokument nicht gedeckt "
                         f"('{v}').")
    for j, msg in JUDGMENTS.items():
        if (judgments or {}).get(j) is False:
            probs.append(msg)
    return not probs, " ".join(probs)


def review_export(include_accepted: bool = False, skip: set[str] | None = None) -> None:
    """Write the review packets for every pending item (and, with
    ``include_accepted``, every accepted one): A = questions only (closed
    book), B = questions + contexts (with all contexts / per document),
    C = gold answer, decomposition and evidence (grading + step checks +
    judgments), plus a verdict template. Read them in that order so no
    answer is seen before solving."""
    plan_d = _read_json(PLAN_JSON, None)
    state = _read_json(STATE_JSON, {"accepted": {}, "pending": {}})
    slots = {s["slot_id"]: s for s in plan_d["main"] + plan_d["diagnostic"]}
    todo = dict(state.get("pending", {}))
    if include_accepted:
        for sid, it in state["accepted"].items():
            todo.setdefault(sid, it)
    for sid in skip or ():
        todo.pop(sid, None)
    order = [F, B, K, Z, T, U]
    sids = sorted(todo, key=lambda k: (slots[k]["set"],
                                       order.index(todo[k]["question_type"]), k))
    REVIEW_DIR.mkdir(exist_ok=True)
    a_lines, b_lines, c_lines, tmpl = [], [], [], {}
    for sid in sids:
        it, slot = todo[sid], slots[sid]
        slot = {**slot, "question_type": it["question_type"],
                "boolean_negative": it.get("boolean_negative")}
        d = normalize_draft(it["draft"])
        rt = _slot_reasoning(slot)
        head = f"## {sid} — {slot['set']} · {it['question_type']} · {rt}"
        a_lines += [head, d["question"], ""]
        b_lines += [head, f"FRAGE: {d['question']}",
                    f"THEMA: {slot.get('topic', '')}", "",
                    _ctx_block(slot["contexts"])]
        c_lines += [head, f"FRAGE: {d['question']}", f"GOLD: {d['answer']}",
                    f"THEMA (Entwurf): {d.get('common_topic', '')}"
                    + ("  ·  same_entity (Entwurf): false" if d.get("same_entity")
                       is False else "")]
        if d.get("question_drafted"):
            c_lines.append(f"(Frage aus Schritt 2 + bridge_description komponiert; "
                           f"Entwurf: {d['question_drafted']})")
        if it["question_type"] == B:
            c_lines.append("POLARITÄT: " + ("Nein" if slot.get("boolean_negative")
                                            else "Ja"))
        if d.get("bridge"):
            c_lines.append(f"BRÜCKE: {d['bridge']}")
        for i, s in enumerate([s for s in d.get("steps") or []
                               if isinstance(s, dict)], 1):
            c_lines.append(f"  Schritt {i} [{s.get('doc') or '—'}]: "
                           f"{s.get('question')} → {s.get('answer')}")
            for e in s.get("evidence") or []:
                if isinstance(e, dict):
                    c_lines.append(f"      [{e.get('ctx')}] „{e.get('quote')}“")
        if d.get("absent_terms"):
            c_lines.append(f"  absent_terms: {d['absent_terms']}")
        c_lines.append("")
        runs = _review_runs(slot, d)
        tmpl[sid] = {"question": d["question"], "names": [],
                     "runs": {r: "" for r in runs if not r.startswith("schritt_")},
                     "verdicts": {r: "" for r in runs},
                     "judgments": {j: None for j in JUDGMENTS},
                     "decision": "", "feedback": ""}
    (REVIEW_DIR / "A_questions.md").write_text("\n".join(a_lines), encoding="utf-8")
    (REVIEW_DIR / "B_contexts.md").write_text("\n".join(b_lines), encoding="utf-8")
    (REVIEW_DIR / "C_gold.md").write_text("\n".join(c_lines), encoding="utf-8")
    _write_json(REVIEW_DIR / "verdicts_template.json", tmpl)
    logger.info("review packets for %d items -> %s", len(sids), REVIEW_DIR)


def review_import(path: str) -> None:
    """Apply review verdicts: ``{slot_id: {names, runs, verdicts, judgments,
    decision, feedback}}``. ``decision`` accept | reject | drop (empty =
    derived by ``review_decision``). ``names`` = the persons the question
    names, read the way the Orchestrator's LLM reads them; they are
    re-checked against the filters and kept for the emitted row."""
    onto = Onto()
    plan_d = _read_json(PLAN_JSON, None)
    slots = {s["slot_id"]: s for s in plan_d["main"] + plan_d["diagnostic"]}
    state = _read_json(STATE_JSON, {"accepted": {}, "pending": {}})
    state.setdefault("pending", {})
    verdicts = _read_json(Path(path), {})
    n = collections.Counter()
    for sid, v in verdicts.items():
        if sid.startswith("_"):
            continue
        it = state["pending"].get(sid) or state["accepted"].get(sid)
        if not it:
            logger.warning("review %s: no pending/accepted item", sid)
            continue
        if v.get("question") and _norm_q(v["question"]) != _norm_q(it["draft"]["question"]):
            logger.warning("review %s: question changed since export — skipped", sid)
            continue
        slot = {**slots[sid], "question_type": it["question_type"],
                "boolean_negative": it.get("boolean_negative")}
        vd = {k: str(x).lower() for k, x in (v.get("verdicts") or {}).items()}
        judg = {k: x for k, x in (v.get("judgments") or {}).items()
                if isinstance(x, bool)}
        decision = (v.get("decision") or "").lower()
        feedback = (v.get("feedback") or "").strip()
        names = [x for x in v.get("names") or [] if x]
        ferrs = filter_problems(slot, normalize_draft(it["draft"]), onto, names=names)
        if not decision:
            ok, why = review_decision(it["question_type"], vd, judg,
                                      _slot_reasoning(slot))
            decision = "accept" if ok else "reject"
            feedback = feedback or why
        if decision == "accept" and ferrs:
            decision, feedback = "reject", " ".join(ferrs + [feedback]).strip()
        state["pending"].pop(sid, None)
        rec = {"runs": v.get("runs") or {},
               "verdicts": vd, "judgments": judg}
        if decision == "accept":
            it["verification"] = rec
            it["person_names"] = names
            state["accepted"][sid] = it
            state.get("manual_reject", {}).pop(sid, None)
        else:
            state["accepted"].pop(sid, None)
            it["review"] = {**rec, "feedback": feedback}
            state.setdefault("rejected_items", {})[sid] = it
            state.setdefault("manual_reject", {})[sid] = (
                f"DROP: {feedback}" if decision == "drop" else feedback)
        n[decision] += 1
        logger.info("review %s: %s %s", sid, decision.upper(), feedback[:160])
    _write_json(STATE_JSON, state)
    logger.info("review import: %s", dict(n))


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", action="store_true")
    ap.add_argument("--topics", action="store_true",
                    help="topic shortlist + Qwen topic check + chunk expansion")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--emit", action="store_true")
    ap.add_argument("--recheck", action="store_true")
    ap.add_argument("--extend", nargs="*", default=None,
                    metavar="TYPECODE=N", help="append main reserves, e.g. T=10 B=5")
    ap.add_argument("--series-max", type=int, default=SERIES_MAX,
                    help="with --extend: items per series (multi-volume work, newspaper)")
    ap.add_argument("--diag-parent-cap", type=int, default=2,
                    help="with --extend-diag: slots per ontology parent")
    ap.add_argument("--ac-stop", type=int, default=None,
                    help="with --extend-diag: stop searching at this AcademicCloud request total")
    ap.add_argument("--extend-diag", nargs="*", default=None,
                    metavar="DIFFICULTY=N", help="append diagnostic slots, e.g. Easy=6 Medium=8 Hard=6")
    ap.add_argument("--reject", nargs="*", default=None,
                    metavar="SLOT_ID=reason")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--verifier", choices=("claude", "llm"), default="claude")
    ap.add_argument("--slots", nargs="*", default=None, metavar="SLOT_ID",
                    help="with --build: rebuild only these slots")
    ap.add_argument("--review-export", action="store_true")
    ap.add_argument("--review-all", action="store_true",
                    help="with --review-export: accepted items too")
    ap.add_argument("--review-import", metavar="VERDICTS_JSON")
    ap.add_argument("--review-skip", nargs="*", default=None, metavar="VERDICTS_JSON",
                    help="with --review-export: leave out items judged in these files")
    args = ap.parse_args()
    if args.index:
        build_index()
    if args.topics:
        from topics_v6 import build_main_topics

        call = cached_llm()
        build_main_topics(call)
        logger.info("LLM usage: %s", json.dumps(call.router.usage_summary()))
    if args.plan:
        plan()
    if args.extend:
        code = {v: k for k, v in TYPE_CODE.items()}
        extend_main({code[x.split("=")[0]]: int(x.split("=")[1])
                     for x in args.extend}, series_max=args.series_max)
    if args.extend_diag:
        extend_diagnostic({x.split("=")[0]: int(x.split("=")[1])
                           for x in args.extend_diag},
                          parent_cap=args.diag_parent_cap, ac_stop=args.ac_stop)
    if args.recheck:
        recheck()
    if args.reject:
        reject(args.reject)
    if args.review_import:
        review_import(args.review_import)
    if args.build:
        Builder(verifier=args.verifier).run(
            workers=args.workers, only=set(args.slots) if args.slots else None)
    if args.review_export:
        skip = set()
        for f in args.review_skip or []:
            skip |= {k for k in _read_json(Path(f), {}) if not k.startswith("_")}
        review_export(include_accepted=args.review_all, skip=skip)
    if args.emit:
        emit()


if __name__ == "__main__":
    main()

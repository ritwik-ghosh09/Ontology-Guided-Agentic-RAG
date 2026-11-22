"""Topic stage of the v6 sets (Evaluation.md §V6.3.2).

A shared name is not a shared topic. On the stored jina-v3 chunk-summary
vectors (Qdrant ``chunks``), the best of the 3×3 mention-chunk pairs of two
documents that name the same entity reaches a median cosine of 0.50, while
the best of 3×3 random chunk pairs from different files reaches 0.57
(calibration 2026-10-15): an entity link alone says little about whether
two passages talk about the same thing. This stage turns entity links into
topic links in three steps:

1. **Shortlist.** The entity pairs / temporal pairs / triples of
   ``generate_dataset_v6._candidates`` are ranked by a topic score: the best
   cross-document cosine of the mention chunks' summary vectors plus the
   IDF-weighted overlap of their distinctive words (the entity's own name
   left out).
2. **Topic check.** Qwen reads every shortlisted link (chunk summaries and a
   passage around the mention, in batches) and states whether the documents
   treat one concrete common topic, names that topic, and lists the
   multi-step shapes the material supports: Brücke (MuSiQue composition),
   Vergleich and Schluss (2WikiMultiHopQA comparison / inference), Synthese
   (fan-in over three documents).
3. **Context expansion.** The named topic, embedded as a jina-v3 query, pulls
   the most relevant chunks of every linked file from Qdrant — the
   pipeline's own Layer-2 space: the anchor chunk plus up to two further
   topic chunks per file.

The same three steps serve the diagnostic set, whose links are ontology
paths instead of entities (``generate_dataset_v6.plan_diagnostic``).

Output: ``eval/_v6_topics.json`` (resumable; LLM replies are cached in
``eval/_v6_llm_cache.json``).

    .venv/bin/python eval/generate_dataset_v6.py --topics
"""

from __future__ import annotations

import collections
import hashlib
import json
import logging
import math
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

logger = logging.getLogger("topics_v6")

EVAL_DIR = Path(__file__).resolve().parent
TOPICS_JSON = EVAL_DIR / "_v6_topics.json"

# shortlist: per entity, the best candidates of each kind by pair score
PER_ENTITY = {"pair": 6, "tpair": 4, "triple": 3}
# how many of each kind go to the topic check (best topic score first)
CHECK_N = {"pair": 120, "tpair": 50, "triple": 45}
# later rounds: only entities without a coherent link yet, one link per kind
EXTRA_N = {"pair": 110, "tpair": 45, "triple": 40}
HUB_DF = 4                  # a document in this many coherent links is a hub
COS_FLOOR = 0.50            # below this the mention chunks share no topic
LEX_WEIGHT = 1.5            # lexical overlap is ~0–0.3; cosine ~0.45–0.8
BATCH = 6                   # links per topic-check call (at most)
BATCH_CHARS = 11000         # and at most this much link text per call

# context expansion
CHUNKS_PER_DOC = {2: 3, 3: 2}   # by number of documents in the link
CHUNK_CHARS = 1200
TOPIC_SLACK = 0.06          # extra chunks score within this of the anchor
MIN_CHUNK_CHARS = 300

_UMAP = str.maketrans({"ö": "oe", "ü": "ue", "ä": "ae", "ß": "ss", "ſ": "s",
                       "Ö": "oe", "Ü": "ue", "Ä": "ae"})
_STOP = set("""
aber alle allem allen aller alles allein also andere anderen anderer anderes
anders auch auf aus bald beide beiden beim bereits besonders bisher bloss
damals damit danach daher darauf darin darum darueber davon dazu dennoch
derselbe derselben dessen deren dieser dieses diesem diesen diese doch
dorten drey durch eben ebenso eigentlich einem einen einer eines einige
einigen einmal endlich erste ersten erstes etwas ganze ganzen ganzer gegen
gewesen gleich grosse grossen grosser haben habe hatte hatten hernach heute
hier hierauf hingegen immer indem indessen jedoch jeder jedes jener jenes
jetzt kaum keine keinen keiner koennen koennte konnte lassen machen macht
mehr mehrere meine meinen meiner muessen musste nachdem naemlich nichts
niemals noch nunmehr oder ohne schon sehen sehr seine seinem seinen seiner
seines selbst sich sind solche solchen solcher sollen sollte sondern sowie
sowohl ueber ueberhaupt unter unsere unserer viel viele vielen vielmehr
vorher waere waren weder wegen weil welche welchem welchen welcher welches
wenig wenige werde werden wieder wird wohl worden wuerde wurde wurden zwar
zwey zwischen seyn seyen ihren ihrem ihrer ihres derer allda dieselbe
dieselben derjenigen diejenigen dasjenige demnach daselbst nebst sodann
""".split())
_TOK = re.compile(r"[A-Za-zÄÖÜäöüßſ]{5,}")


def _fold(s: str) -> str:
    return (s or "").translate(_UMAP).lower()


def _terms(text: str, exclude: set[str]) -> set[str]:
    out = set()
    for t in _TOK.findall(text or ""):
        f = _fold(t)
        if f in _STOP or f in exclude or any(f.startswith(x) for x in exclude):
            continue
        out.add(f)
    return out


def _name_tokens(e: dict) -> set[str]:
    toks = set()
    for s in (e.get("display") or "", e.get("key") or ""):
        for t in re.findall(r"[A-Za-zÄÖÜäöüß]{3,}", s.replace("-", " ")):
            f = _fold(t)
            if f not in {"work", "event", "der", "die", "das", "von", "und"}:
                toks.add(f[:6])          # prefix: covers genitive / inflection
    return toks


def _ws(s: str) -> str:
    return " ".join((s or "").split())


_LIST_RE = re.compile(
    r"verzeichnis|register\b|inhaltsübersicht|inhaltsangabe|titelblatt|titelei|"
    r"druckfehler|subskribenten|pränumeranten|praenumeranten|"
    r"bibliographi|werkverzeichnis|bücheranzeige|anzeigen\b", re.I)


def listlike(summary: str, text: str) -> bool:
    """Tables of contents, registers, subscriber and book lists: no
    statements a reasoning step could use."""
    if _LIST_RE.search(summary or ""):
        return True
    t = text or ""
    if len(t) < 200:
        return False
    digits = sum(ch.isdigit() for ch in t)
    return digits / len(t) > 0.08


def _window(text: str, off: int | None, n: int = CHUNK_CHARS) -> str:
    t = text or ""
    if len(t) <= n:
        return _ws(t)
    off = off or 0
    start = max(0, min(off - n // 3, len(t) - n))
    if start > 0:
        b = max(t.rfind(". ", 0, start + 1), t.rfind(" ", 0, start + 1))
        start = b + 1 if b >= 0 and start - b < 120 else start
    piece = t[start:start + n]
    cut = piece.rfind(". ")
    if cut > n * 0.7:
        piece = piece[:cut + 1]
    return ("… " if start > 0 else "") + _ws(piece) + " …"


# --------------------------------------------------------------------------- #
# Vectors and chunk text
# --------------------------------------------------------------------------- #
class ChunkStore:
    """Stored chunk vectors (Qdrant) and parsed chunk text (corpus)."""

    def __init__(self, client) -> None:
        self.client = client
        self.vec: dict[str, np.ndarray] = {}
        self._docs: dict[str, dict] = {}
        self._embedder = None

    def vectors(self, chunk_ids: list[str]) -> dict[str, np.ndarray]:
        from ingestion.qdrant_uploader import point_id_for

        need = [c for c in dict.fromkeys(chunk_ids) if c not in self.vec]
        for i in range(0, len(need), 200):
            ids = [point_id_for(c) for c in need[i:i + 200]]
            for p in self.client.retrieve("chunks", ids, with_vectors=["dense"],
                                          with_payload=["ID", "chunk_index"]):
                v = np.asarray(p.vector["dense"], dtype=float)
                cid = f"{p.payload['ID']}#{p.payload['chunk_index']}"
                self.vec[cid] = v / (np.linalg.norm(v) + 1e-9)
        return {c: self.vec[c] for c in chunk_ids if c in self.vec}

    def doc(self, fp: str) -> dict:
        if fp not in self._docs:
            from ingestion.run_ingestion import parse_markdown

            d = parse_markdown(fp)
            self._docs[fp] = {ch.index: (ch.summary, ch.text) for ch in d.chunks} \
                if d else {}
        return self._docs[fp]

    def chunk(self, cid: str) -> tuple[str, str]:
        fp, _, idx = cid.rpartition("#")
        return self.doc(fp).get(int(idx), ("", ""))

    def embed_query(self, text: str) -> np.ndarray:
        if self._embedder is None:
            from retrieval.embeddings import DenseEmbedder

            self._embedder = DenseEmbedder()
        v = np.asarray(self._embedder.embed_query(text), dtype=float)
        return v / (np.linalg.norm(v) + 1e-9)

    def top_chunks(self, fp: str, qvec: np.ndarray, limit: int = 8) -> list[str]:
        from qdrant_client.models import FieldCondition, Filter, MatchValue

        res = self.client.query_points(
            collection_name="chunks", query=qvec.tolist(), using="dense",
            query_filter=Filter(must=[FieldCondition(key="ID",
                                                     match=MatchValue(value=fp))]),
            limit=limit, with_payload=["chunk_index"])
        return [f"{fp}#{p.payload['chunk_index']}" for p in res.points]


# --------------------------------------------------------------------------- #
# 1 — Shortlist
# --------------------------------------------------------------------------- #
def _mention_window(store: ChunkStore, fp: str, row: list) -> str:
    summary, text = store.chunk(f"{fp}#{row[0]}")
    off = row[4] or 0
    return summary + " " + (text or "")[max(0, off - 600):off + 600]


def shortlist(index: dict, cands: dict, store: ChunkStore) -> list[dict]:
    """Rank the entity links of every curated entity by topic evidence."""
    docs, entities = index["docs"], index["entities"]
    links = []
    for key, c in cands.items():
        e = entities[key]
        if e.get("role") == "Korpusautor":
            continue
        for kind, field in (("pair", "pair"), ("tpair", "tpair"),
                            ("triple", "triple")):
            for cand in c.get(field, [])[:PER_ENTITY[kind]]:
                files = list(cand[1:])
                links.append({"kind": kind, "entity": key,
                              "files": files, "pair_score": round(cand[0], 3)})
    # vectors + windows of every mention chunk in the pool
    cids = [f"{fp}#{r[0]}" for ln in links for fp in ln["files"]
            for r in entities[ln["entity"]]["docs"][fp]]
    logger.info("shortlist: %d links, %d mention chunks", len(links), len(set(cids)))
    store.vectors(cids)
    win: dict[str, set[str]] = {}
    df: collections.Counter = collections.Counter()
    for ln in links:
        e = {**entities[ln["entity"]], "key": ln["entity"]}
        excl = _name_tokens(e)
        for fp in ln["files"]:
            for r in e["docs"][fp]:
                cid = f"{fp}#{r[0]}"
                if cid not in win:
                    win[cid] = _terms(_mention_window(store, fp, r), excl)
                    df.update(win[cid])
    lists = {cid for cid in win if listlike(*store.chunk(cid))}
    n = max(len(win), 1)
    idf = {t: math.log((n + 1) / (k + 1)) + 1.0 for t, k in df.items()}

    def lex(a: set[str], b: set[str]) -> float:
        if not a or not b:
            return 0.0
        inter = sum(idf[t] for t in a & b)
        return inter / min(sum(idf[t] for t in a), sum(idf[t] for t in b))

    def pair_topic(e: dict, fa: str, fb: str) -> tuple[float, float, str, str]:
        best = (-1.0, 0.0, "", "")
        for ra in e["docs"][fa]:
            for rb in e["docs"][fb]:
                ca, cb = f"{fa}#{ra[0]}", f"{fb}#{rb[0]}"
                if ca in lists or cb in lists:
                    continue
                va, vb = store.vec.get(ca), store.vec.get(cb)
                if va is None or vb is None:
                    continue
                cs, lx = float(va @ vb), lex(win.get(ca, set()), win.get(cb, set()))
                if cs + LEX_WEIGHT * lx > best[0] + LEX_WEIGHT * best[1]:
                    best = (cs, lx, ca, cb)
        return best

    out = []
    for ln in links:
        e = entities[ln["entity"]]
        fs = ln["files"]
        scores = [pair_topic(e, a, b) for i, a in enumerate(fs) for b in fs[i + 1:]]
        if not scores or min(s[0] for s in scores) < COS_FLOOR:
            continue
        cos = min(s[0] for s in scores)          # every pair must relate
        lx = min(s[1] for s in scores)
        anchors: dict[str, str] = {}
        for s in scores:                          # strongest mention chunk per doc
            for cid in s[2:]:
                anchors.setdefault(cid.rpartition("#")[0], cid)
        ln.update({"cos": round(cos, 3), "lex": round(lx, 3),
                   "topic_score": round(cos + LEX_WEIGHT * lx, 3),
                   "anchors": anchors})
        ln["link_id"] = hashlib.md5(json.dumps(
            [ln["kind"], ln["entity"], fs]).encode()).hexdigest()[:10]
        out.append(ln)
    out.sort(key=lambda x: -x["topic_score"])
    logger.info("shortlist: %d links above the cosine floor %.2f", len(out), COS_FLOOR)
    return out


# --------------------------------------------------------------------------- #
# 2 — Topic check (Qwen, batched)
# --------------------------------------------------------------------------- #
SYS_TOPIC = """\
Du prüfst Kandidaten für einen Evaluationsdatensatz mit MEHRSCHRITTIGEN \
Fragen (wie MuSiQue und 2WikiMultiHopQA) über ein historisches deutsches \
Textkorpus (1600–1910). Jeder Kandidat verbindet 2–3 Dokumente \
verschiedener Jahrzehnte über ein gemeinsames Element. Antworte \
AUSSCHLIESSLICH mit einem JSON-Objekt ohne Markdown."""

TOPIC_RULES = """\
Entscheide je Kandidat:
- "same_entity": meinen alle Dokumente dieselbe Person / dasselbe Werk / \
dasselbe Ereignis (nicht nur denselben Namen)?
- "coherent": behandeln die Auszüge ein GEMEINSAMES KONKRETES THEMA — mehr \
als die bloße Nennung des Namens —, sodass eine Frage natürlich ist, die \
Angaben aus ALLEN Dokumenten in mehreren Schritten verknüpft? NEIN, wenn ein \
Dokument den Namen nur in einer Aufzählung, als Vergleich oder beiläufig \
nennt, oder wenn die Auszüge verschiedene Dinge behandeln.
- "topic": das gemeinsame Thema in höchstens 12 deutschen Wörtern, konkret \
(z. B. „Goethes Beschäftigung mit dem Reineke-Fuchs-Stoff“, nicht „Literatur“).
- "shapes": welche Mehrschritt-Formen das Material trägt: "bruecke" (aus \
einem Dokument ergibt sich eine Brückenangabe, nach der man im anderen \
fragt), "vergleich" (derselbe Gesichtspunkt steht in beiden und ist \
vergleichbar: Datum, Zahl, Urteil, Beschreibung), "schluss" (aus Tatsachen \
beider Dokumente folgt etwas, das keines allein sagt), "synthese" (bei drei \
Dokumenten: jedes trägt einen Aspekt bei).
- "plan": ein deutscher Satz, wie die mehrschrittige Frage aussähe (welcher \
Schritt aus welchem Dokument).
JSON: {"C1": {"same_entity": bool, "coherent": bool, "topic": str, \
"shapes": [str], "plan": str}, ...}"""


def _link_block(cid: str, header: str, docs_meta: list[dict],
                excerpts: list[list[tuple[str, str]]]) -> str:
    lines = [f"### {cid} — {header}"]
    for i, (m, ex) in enumerate(zip(docs_meta, excerpts), 1):
        lines.append(f"[D{i}] „{(m.get('title') or '')[:110]}“ | "
                     f"{m.get('author') or 'unbekannt'} | {m.get('year')} | "
                     f"{m.get('top')}/{m.get('sub')}")
        for summary, snippet in ex:
            lines.append(f"  Abschnitt: {summary[:160]}")
            if snippet:
                lines.append(f"  Auszug: „{snippet}“")
    return "\n".join(lines)


def _entity_header(e: dict) -> str:
    kind = {"person": "Person", "work": "Werk", "event": "Ereignis"}[e["kind"]]
    return f"verbindendes Element ({kind}): {e['display']} ({e['role']}; {e['dates']})"


def _excerpts_main(store: ChunkStore, e: dict, ln: dict) -> list[list[tuple[str, str]]]:
    out = []
    for fp in ln["files"]:
        rows = e["docs"][fp]
        anchor = ln["anchors"].get(fp)
        k = 2 if len(ln["files"]) == 2 else 1      # keep triples' prompts short
        rows = sorted(rows, key=lambda r: f"{fp}#{r[0]}" != anchor)[:k]
        ex = []
        for r in rows:
            summary, text = store.chunk(f"{fp}#{r[0]}")
            off = r[4] or 0
            snip = _ws((text or "")[max(0, off - 170):off + 210])
            ex.append((summary, snip))
        out.append(ex)
    return out


def topic_check(blocks: dict[str, str], llm_call, workers: int = 6) -> dict[str, dict]:
    """``blocks``: {link_id: rendered block whose heading carries the
    placeholder ``{CID}``, replaced by the batch alias C1, C2 …}. Returns
    {link_id: verdict}. ``llm_call(purpose, system, user, max_tokens, temp)``
    must cache (generate_dataset_v6.Builder-style)."""
    batches, cur, size = [], [], 0
    for lid, b in blocks.items():
        if cur and (len(cur) >= BATCH or size + len(b) > BATCH_CHARS):
            batches.append(cur)
            cur, size = [], 0
        cur.append(lid)
        size += len(b)
    if cur:
        batches.append(cur)
    from generate_dataset_v6 import _extract_json

    def run(batch: list[str]) -> dict[str, dict]:
        alias = {f"C{i + 1}": lid for i, lid in enumerate(batch)}
        user = "\n\n".join(blocks[lid].replace("{CID}", a)
                           for a, lid in alias.items())
        user += "\n\n" + TOPIC_RULES
        raw, lane = llm_call("topic", SYS_TOPIC, user, 220 * len(batch) + 200, 0.0)
        got = _extract_json(raw) or {}
        out = {}
        for a, lid in alias.items():
            v = got.get(a)
            if isinstance(v, dict):
                out[lid] = {"same_entity": bool(v.get("same_entity")),
                            "coherent": bool(v.get("coherent")),
                            "topic": str(v.get("topic") or "").strip(),
                            "shapes": [str(s).lower() for s in v.get("shapes") or []],
                            "plan": str(v.get("plan") or "").strip(),
                            "lane": lane}
        return out

    verdicts: dict[str, dict] = {}
    with ThreadPoolExecutor(workers) as pool:
        for res in pool.map(run, batches):
            verdicts.update(res)
    return verdicts


# --------------------------------------------------------------------------- #
# 3 — Context expansion
# --------------------------------------------------------------------------- #
def _topic_offset(text: str, topic: str, fallback: int | None) -> int | None:
    if fallback is not None:
        return fallback
    terms = sorted(_terms(topic, set()), key=len, reverse=True)
    low = _fold(text or "")
    for t in terms:
        i = low.find(t[:7])
        if i >= 0:
            return i
    return None


def expand(store: ChunkStore, files: list[str], anchors: dict[str, str],
           topic_query: str, offsets: dict[str, int | None],
           docs_meta: dict[str, dict], prefer: dict[str, set[str]] | None = None
           ) -> list[dict]:
    """The topic-relevant chunks of every file: the anchor (the mention or
    concept chunk closest to the topic) plus up to N-1 further chunks whose
    stored vector lies within TOPIC_SLACK of the anchor's topic score.
    Returns context dicts labelled K1a, K1b, K2a … in file order."""
    qv = store.embed_query(topic_query)
    cap = CHUNKS_PER_DOC.get(len(files), 2)
    ctxs = []
    for d, fp in enumerate(files, 1):
        pool = store.top_chunks(fp, qv, limit=8)
        cand_anchor = list(prefer.get(fp, set())) if prefer else []
        cand_anchor = [c for c in cand_anchor if not listlike(*store.chunk(c))] \
            or cand_anchor or [anchors[fp]]
        vec = store.vectors(pool + cand_anchor)
        scored = {c: float(vec[c] @ qv) for c in vec}
        anchor = max(cand_anchor, key=lambda c: scored.get(c, -1.0))
        a_score = scored.get(anchor, 0.0)
        chosen = [anchor]
        for c in sorted(pool, key=lambda c: -scored.get(c, -1.0)):
            if len(chosen) >= cap:
                break
            if c in chosen or scored.get(c, -1.0) < a_score - TOPIC_SLACK:
                continue
            if len(store.chunk(c)[1] or "") < MIN_CHUNK_CHARS or \
                    listlike(*store.chunk(c)):
                continue
            chosen.append(c)
        chosen.sort(key=lambda c: int(c.rpartition("#")[2]))
        m = docs_meta[fp]
        for j, c in enumerate(chosen):
            summary, text = store.chunk(c)
            off = offsets.get(c) if c in offsets else None
            off = _topic_offset(text, topic_query, off)
            ctxs.append({
                "cid": f"K{d}{chr(ord('a') + j)}", "doc": f"K{d}",
                "chunk_id": c, "file": fp, "title": m.get("title", ""),
                "author": m.get("author", ""), "year": m.get("year"),
                "category": f"{m.get('top')}/{m.get('sub')}",
                "chunk_summary": summary, "text": _window(text, off),
                "role": "anchor" if c == anchor else "topic",
                "topic_cos": round(scored.get(c, 0.0), 3)})
    return ctxs


# --------------------------------------------------------------------------- #
# Driver for the main set
# --------------------------------------------------------------------------- #
def build_main_topics(llm_call) -> None:
    from generate_dataset_v6 import (INDEX_JSON, Onto, _candidates, _entity_ok,
                                     _qdrant, _read_json, _write_json)

    onto = Onto()
    index = _read_json(INDEX_JSON, None)
    if not index:
        raise SystemExit("run --index first")
    ents = {k: e for k, e in index["entities"].items()
            if _entity_ok(e) and e.get("role") != "Korpusautor"}
    cands = _candidates(onto, index["docs"], ents)
    store = ChunkStore(_qdrant())
    state = _read_json(TOPICS_JSON, {}) or {}
    links = shortlist(index, cands, store)
    for ln in links:
        ln["verdict_key"] = hashlib.md5(json.dumps(
            [ln["entity"], sorted(ln["files"])]).encode()).hexdigest()[:10]
    prev = state.get("main") or []
    if not prev:
        by_kind = collections.defaultdict(list)
        for ln in links:
            by_kind[ln["kind"]].append(ln)
        check = [ln for k, n in CHECK_N.items() for ln in by_kind[k][:n]]
        quota = CHECK_N
    else:
        # a later round: entities without a coherent link, or whose coherent
        # links all run through hub documents (broad surveys and lexicons
        # that mention everyone; each document serves at most two items),
        # get their best unchecked link of each kind — links through hubs last
        good = [ln for ln in prev if ln.get("contexts")]
        df = collections.Counter(f for ln in good for f in set(ln["files"]))
        hub = {f for f, n in df.items() if n >= HUB_DF}
        covered = {ln["entity"] for ln in good
                   if not any(f in hub for f in ln["files"])}
        seen = {ln["verdict_key"] for ln in prev}
        taken: collections.Counter = collections.Counter()
        per: set = set()
        check = []
        for ln in sorted(links, key=lambda x: (any(f in hub for f in x["files"]),
                                               -x["topic_score"])):
            k = ln["kind"]
            if ln["entity"] in covered or ln["verdict_key"] in seen or \
                    (ln["entity"], k) in per or taken[k] >= EXTRA_N[k]:
                continue
            per.add((ln["entity"], k))
            taken[k] += 1
            check.append(ln)
        quota = EXTRA_N
    by_kind = collections.Counter(ln["kind"] for ln in check)
    entities = index["entities"]
    docs = index["docs"]
    blocks = {}
    for ln in check:
        e = entities[ln["entity"]]
        if ln["verdict_key"] in blocks:
            continue
        blocks[ln["verdict_key"]] = _link_block(
            "{CID}", _entity_header(e), [docs[f] for f in ln["files"]],
            _excerpts_main(store, e, ln))
    logger.info("topic check (round %d): %d distinct links (%s, quota %s)",
                1 + bool(prev), len(blocks), dict(by_kind), quota)
    verdicts = topic_check(blocks, llm_call)
    ok = 0
    for ln in check:
        v = verdicts.get(ln["verdict_key"])
        ln["verdict"] = v
        if not v or not (v["coherent"] and v["same_entity"] and v["topic"]):
            continue
        e = entities[ln["entity"]]
        offs = {f"{fp}#{r[0]}": r[4] for fp in ln["files"] for r in e["docs"][fp]}
        prefer = {fp: {f"{fp}#{r[0]}" for r in e["docs"][fp]} for fp in ln["files"]}
        ln["contexts"] = expand(store, ln["files"], ln["anchors"],
                                f"{e['display']}: {v['topic']}", offs,
                                {fp: docs[fp] for fp in ln["files"]}, prefer)
        ok += 1
    state["main"] = prev + check
    rounds = state.setdefault("rounds", [])
    rounds.append({"checked": len(check), "coherent": ok})
    state["calibration"] = {"cos_floor": COS_FLOOR, "lex_weight": LEX_WEIGHT,
                            "shortlisted": len(links),
                            "checked": len(state["main"]),
                            "coherent": sum(1 for ln in state["main"]
                                            if ln.get("contexts"))}
    _write_json(TOPICS_JSON, state)
    logger.info("topics: %d of %d checked links are coherent → %s", ok,
                len(check), TOPICS_JSON.name)

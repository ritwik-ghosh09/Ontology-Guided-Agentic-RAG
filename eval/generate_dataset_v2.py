"""Generate the v2 evaluation set: 60 samples drafted by an LLM.

Slots are planned from the ontology (Easy: a causal link, Medium: two
children of one parent, Hard: child -> link -> child). The LLM drafts
each sample, and rule checks plus a repair loop fix the drafts.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
import time
import unicodedata
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

NODES_JSON = REPO_ROOT / "visualization/concept_pipeline/out/v3_nodes.json"
CAUSAL_JSON = REPO_ROOT / "visualization/concept_pipeline/out/causal_edges.json"
ALIGN_CACHE = Path(__file__).resolve().parent / "_align_cache.json"

# raw view of the alignment cache for the chunk
# selection (keys "def|cid", "de|cid", "desc|filepath")
_ALIGN_CACHE_RAW: dict | None = None


def _align_cache_raw() -> dict:
    global _ALIGN_CACHE_RAW
    if _ALIGN_CACHE_RAW is None:
        _ALIGN_CACHE_RAW = json.loads(ALIGN_CACHE.read_text(encoding="utf-8"))
    return _ALIGN_CACHE_RAW
DRAFT_CACHE = Path(__file__).resolve().parent / "_draft_cache_v5.json"

MODEL = "glm-5.3:free"
MODEL_FALLBACK = "glm-5.3-thinking:free"   # streams over SSE; slower lane
PROVIDER = "unorouter"

# matrix: (type, difficulty) -> count
MATRIX = {
    ("Faktentreue", "Easy"): 4, ("Faktentreue", "Medium"): 10, ("Faktentreue", "Hard"): 7,
    ("Boolesche Logik", "Easy"): 2, ("Boolesche Logik", "Medium"): 2, ("Boolesche Logik", "Hard"): 5,
    ("Komplexes Schließen", "Easy"): 11, ("Komplexes Schließen", "Medium"): 5, ("Komplexes Schließen", "Hard"): 1,
    ("Kontextuelle Zusammenfassung", "Easy"): 4, ("Kontextuelle Zusammenfassung", "Medium"): 5, ("Kontextuelle Zusammenfassung", "Hard"): 4,
}
DIFF_QUOTA = {"Easy": 21, "Medium": 22, "Hard": 17}
AUTHOR_SLOTS = {"Easy": 5, "Medium": 5}   # 10 author-centric samples
# 4 negative Boolean traps: 1 Easy, 1 Medium, 2 Hard
BOOLEAN_NEGATIVE_PLAN = {"Easy": 1, "Medium": 1, "Hard": 2}
ALIGN_THRESHOLD = 0.40


# --------------------------------------------------------------------------- #
# Graph model and alignment
# --------------------------------------------------------------------------- #
def _load():
    import numpy as np

    d = json.loads(NODES_JSON.read_text(encoding="utf-8"))
    by_id = {n["concept_id"]: n for n in d["nodes"]}
    parents = {n["concept_id"]: n for n in d["nodes"] if n.get("granularity") != "child"}
    children = {n["concept_id"]: n for n in d["nodes"] if n.get("granularity") == "child"}
    causal = json.loads(CAUSAL_JSON.read_text(encoding="utf-8"))["edges"]
    cache = json.loads(ALIGN_CACHE.read_text(encoding="utf-8"))

    def align(cid: str, fp: str) -> float | None:
        v = cache.get(f"desc|{fp}")
        if v is None:
            return None
        v = np.array(v)
        best = 0.0
        for k in ("def", "de"):
            w = np.array(cache.get(f"{k}|{cid}"))
            if w is not None and len(w) == len(v):
                best = max(best, float(np.dot(v, w) / (np.linalg.norm(v) * np.linalg.norm(w))))
        return best

    # aligned members of each child, best first
    child_files: dict[str, list[tuple[str, float]]] = {}
    for cid, c in children.items():
        rows = [(fp, a) for fp in c.get("member_filepaths", [])
                if (a := align(cid, fp)) is not None and a >= ALIGN_THRESHOLD]
        rows.sort(key=lambda x: -x[1])
        child_files[cid] = rows
    return by_id, parents, children, causal, child_files


def _read_meta(fp: str) -> dict:
    import re
    txt = (REPO_ROOT / fp).read_text(encoding="utf-8", errors="replace")

    def g(pat):
        m = re.search(pat, txt, re.M)
        return m.group(1).strip() if m else ""

    m = re.search(r"^## Description: ?(.*?)(?=^### |\Z)", txt, re.M | re.S)
    return {
        "title": g(r"^# Title: (.*)$"),
        "author": g(r"^## Author_Name: (.*)$"),
        "year": g(r"^## Year: (.*)$"),
        "desc": " ".join(m.group(1).split()) if m else "",
        "chunks": _l2_chunks(txt),
    }


def _l2_chunks(txt: str, max_chars: int = 1400) -> list[dict]:
    """Split a corpus file into its ### section
    bodies, like the L2 chunks of the pipeline."""
    import re
    out = []
    parts = re.split(r"^### (.*)$", txt, flags=re.M)
    # parts: [pre, header1, body1, header2, body2, ...]
    for i in range(1, len(parts) - 1, 2):
        header = " ".join(parts[i].split())
        body = " ".join(parts[i + 1].split())
        if len(body) < 40:
            continue
        out.append({"header": header, "text": body[:max_chars]})
    return out[:6]


def _select_l2_chunks(slot: dict, by_id, align) -> list[dict]:
    """Pick the best 1-2 raw chunks per gold file by
    cosine against the slot's concept definitions."""
    import numpy as np

    def _cos(a, b):
        a, b = np.array(a), np.array(b)
        n = np.linalg.norm(a) * np.linalg.norm(b)
        return float(np.dot(a, b) / n) if n else 0.0

    cache = _align_cache_raw()
    query_vecs = []
    for cid in list(slot["seeds"]) + list(slot.get("children", [])):
        for k in ("def", "de"):
            v = cache.get(f"{k}|{cid}")
            if v is not None:
                query_vecs.append(v)
    scored: list[tuple[float, str, dict]] = []
    for fp in slot["files"]:
        meta = _read_meta(fp)
        for ch in meta["chunks"]:
            dv = cache.get(f"desc|{fp}")
            # score the chunk against the definition vectors;
            # fall back to word overlap with the concept labels
            best = 0.0
            if query_vecs and dv is not None:
                for qv in query_vecs:
                    best = max(best, _cos(dv, qv))
            if best == 0.0:
                # word-overlap fallback with the
                # concepts' EN/DE labels and definitions
                import re
                ct = set(re.findall(r"[a-zäöüß]{5,}", (ch["header"] + " " + ch["text"]).lower()))
                for cid in list(slot["seeds"]) + list(slot.get("children", [])):
                    n = by_id.get(cid) or {}
                    for label in (n.get("concept", ""), n.get("concept_de", ""),
                                  n.get("definition", "")[:400]):
                        lt = set(re.findall(r"[a-zäöüß]{5,}", (label or "").lower()))
                        if lt:
                            best = max(best, len(ct & lt) / len(lt))
            scored.append((best, fp, ch))
    scored.sort(key=lambda x: -x[0])
    out: list[dict] = []
    per_file: dict[str, int] = {}
    for score, fp, ch in scored:
        if per_file.get(fp, 0) >= 2 or len(out) >= 6:
            continue
        out.append({"file": fp, "score": round(score, 3), **ch})
        per_file[fp] = per_file.get(fp, 0) + 1
    return out


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "").lower()
    return " ".join(s.replace("-", " ").replace("_", " ").split())


def _dominant_group(node: dict) -> str:
    """Coarse corpus group of a parent (Zeitung,
    Wissenschaft, Belletristik or Gebrauchsliteratur)."""
    cats = node.get("category_counts")
    if isinstance(cats, dict) and cats:
        top = max(cats.items(), key=lambda kv: kv[1])[0]
        return top.split("/")[0]
    # category_counts may be a list of "cat count" strings (older nodes)
    if isinstance(cats, list) and cats:
        counts: dict[str, int] = {}
        for row in cats:
            parts = str(row).rsplit(" ", 1)
            if len(parts) == 2 and parts[1].isdigit():
                counts[parts[0]] = int(parts[1])
        if counts:
            top = max(counts.items(), key=lambda kv: kv[1])[0]
            return top.split("/")[0]
    sc = node.get("source_categories") or []
    return (sc[0].split("/")[0] if sc else "?")


# --------------------------------------------------------------------------- #
# Author filter check, same rules as in graph_retriever_agent
# (prefix match, empty metadata passes)
# --------------------------------------------------------------------------- #
_AUTHOR_PREFIXES = {
    "von", "v", "de", "der", "den", "dem", "und", "freiherr", "freiherrn",
    "freifrau", "freiin", "graf", "gräfin", "grafen", "baron", "herr",
    "herrn", "frau", "fräulein", "dr", "d", "prof", "the", "of", "and",
}

_UMAP = str.maketrans({"ö": "oe", "ü": "ue", "ä": "ae", "ß": "ss"})


def _fold(s: str) -> str:
    return (s or "").lower().translate(_UMAP)


def _name_core(n: str) -> str:
    import re
    toks = re.findall(r"[a-z]+", _fold(n))
    if not toks:
        return ""
    last = toks[-1]
    if len(last) >= 4:
        return last
    usable = [t for t in toks if len(t) >= 4]
    return max(usable, key=len) if usable else ""


def _author_tokens(author: str) -> set[str]:
    import re
    toks = re.findall(r"[a-z]+", _fold(author))
    return {t for t in toks if t not in _AUTHOR_PREFIXES}


def _author_matches(top_authors, names: list[str]) -> bool:
    if not names:
        return True
    cores = {c for c in (_name_core(n) for n in names) if c}
    if not cores:
        return True
    if not top_authors:
        return True   # no author data -> keep (same as the pipeline)
    for a in top_authors:
        for t in _author_tokens(a):
            if len(t) >= 4 and any(t.startswith(c) or c.startswith(t) for c in cores):
                return True
    return False


def family_author_survives(by_id: dict, parent_cid: str, names: list[str]) -> bool:
    if _author_matches(by_id.get(parent_cid, {}).get("top_authors"), names):
        return True
    for node in by_id.values():
        if node.get("parent_concept") == parent_cid and _author_matches(
            node.get("top_authors"), names
        ):
            return True
    return False


def child_author_survives(by_id: dict, child_cid: str, names: list[str]) -> bool:
    return _author_matches(by_id.get(child_cid, {}).get("top_authors"), names)


# --------------------------------------------------------------------------- #
# v1 fingerprints: data from the old
# hand-made v1 set, so new samples stay fresh
# --------------------------------------------------------------------------- #
V1_FINGERPRINTS = Path(__file__).resolve().parent / "_v1_fingerprints.json"


def _v1_signatures() -> tuple[set, set, dict]:
    data = json.loads(V1_FINGERPRINTS.read_text(encoding="utf-8"))
    sigs = {(d, tuple(seeds), tuple(kids))
            for d, seeds, kids in data["signatures"]}
    questions = set(data["questions_norm"])
    files_used = dict(data["files_used"])
    return sigs, questions, files_used


def _person_surface(name: str) -> str:
    """Question form of an author name: strip job
    titles, genitive s, punctuation and prefixes."""
    import re
    n = (name or "").strip()
    # cut institutional tails after the surname
    for marker in ("und Berichterstatter", " Schreiber", " und Mitarbeiter",
                   " Prediger", " Herausgeber", " Redakteur"):
        if marker.lower() in n.lower():
            n = n.split(marker)[0].rstrip(" ,;").strip()
    # genitive s: "Laukhards" stays (could be plural),
    # but the Latin "Gryphii" loses the trailing i
    n = re.sub(r"[\.,;]+$", "", n).strip()
    return n


def _strong_author(name: str) -> bool:
    """True if the name is a real personal name (not
    anonymous, an institution or a periodical)."""
    import re
    if not name:
        return False
    n = _fold(name)
    bad = ("anonym", "unbekannt", "diverse", "versch", "hrsg", "herausgeber",
           "verlag", "et al", "schriftsteller", "veral", "chronicle",
           "korrespondent", "herald", "geranten", "direktion", "sozietät",
           "redaktion", "bureau", "zeitung", "journal", "blatt", "madrider",
           "prediger", "augustiner", "baarfüsser", "kaiserlicher", "münchener",
           "parte", "gesellsch", "commission", "expedition", "druck",
           "amtl", "königl", "redact", "unternehmen", "institut",
           "schreiber", "berichterstatter", "redakteur", "mitarbeiter")
    if any(b in n for b in bad):
        return False
    if len(_name_core(name)) < 5:
        return False
    toks = re.findall(r"[a-z]+", n)
    if not (2 <= len(toks) <= 5):
        return False
    articles = {"der", "die", "das", "den", "dem", "des", "ein", "eine"}
    if toks[0] in articles:
        return False
    # initials are fine, but a single short name plus an
    # initial is a pseudonym: need one token of 6+ chars
    longs = [t for t in toks if len(t) >= 6 and t not in _AUTHOR_PREFIXES]
    if not longs:
        return False
    # reject genitive or Latin forms of the
    # surname (e.g. 'Laukhards', 'Gryphii')
    core = _name_core(name)
    if core.endswith("ii"):
        return False
    if core.endswith("s") and len(core) >= 7 and not core.endswith("ss"):
        return False
    return True


# --------------------------------------------------------------------------- #
# Slot planning: deterministic, balanced over domains, no overlap with v1
# --------------------------------------------------------------------------- #
def plan_slots(by_id, parents, children, causal, child_files) -> list[dict]:
    v1_sigs, _v1_q, _v1_files = _v1_signatures()

    def sig(diff, seeds, kids):
        return (diff, tuple(sorted(seeds)), tuple(sorted(kids)))

    def fresh_files(cands: list[tuple[str, float]], want: int) -> list[str]:
        """Best-fit ranking: take the most representative
        members (highest cosine); want <= 0 takes all."""
        rows = sorted(cands, key=lambda x: -x[1])
        if want and want > 0:
            rows = rows[:want]
        return [fp for fp, _a in rows]

    def decade_unsafe(seed_cids: list[str], files: list[str]) -> bool:
        """True if a gold file's decade is not covered by every
        gold seed (then the question must not name years)."""
        for fp in files:
            y = _read_meta(fp)["year"]
            digits = "".join(ch for ch in (y or "") if ch.isdigit())
            if len(digits) < 4:
                continue
            if not decade_survives(seed_cids, [int(digits[:4]) // 10 * 10]):
                return True
        return False

    def decade_survives(seed_cids: list[str], decades_expected: list[int]) -> bool:
        """True if every gold seed passes the
        decade gate (no decades data also passes)."""
        if not decades_expected:
            return True
        for cid in seed_cids:
            nd = {int(d) for d in (by_id.get(cid) or {}).get("decades", [])}
            if nd and not (nd & set(decades_expected)):
                return False
        return True

    def _year_buckets(files: list[str]) -> set[int]:
        """Decade buckets of the gold files' own years."""
        out = set()
        for fp in files:
            y = _read_meta(fp)["year"]
            digits = "".join(ch for ch in (y or "") if ch.isdigit())
            if len(digits) >= 4:
                out.add(int(digits[:4]) // 10 * 10)
        return out

    def dedupe_cap(files: list[str], cap: int) -> list[str]:
        seen, uq = set(), []
        for f in files:
            if f not in seen:
                seen.add(f)
                uq.append(f)
        return uq[:cap]

    kids_of = lambda pid: [cid for cid in children
                           if children[cid].get("parent_concept") == pid]

    # ---------------- Easy candidates: causal link questions ----------------
    # Easy: 2 seeds = the ends of a link, gold
    # files = aligned members of their children
    easy_cands: list[dict] = []
    for e in sorted(causal, key=lambda e: (-e["agreement_score"], e["source"])):
        a, b, rel = e["source"], e["target"], e["relation"]
        fa = [r for cid in kids_of(a) if child_files[cid] for r in child_files[cid]]
        fb = [r for cid in kids_of(b) if child_files[cid] for r in child_files[cid]]
        if not fa or not fb:
            continue
        # full aligned set per end (best first),
        # max 4, only decade-compatible files
        files = dedupe_cap(fresh_files(fa, 0) + fresh_files(fb, 0), 4)
        easy_cands.append({
            "difficulty": "Easy", "seeds": [a, b], "children": [],
            "files": files, "relations": [f"{a}-{rel}->{b}"],
            "decades": "", "authors": [], "edge": e,
            "decade_unsafe": decade_unsafe([a, b], files),
            "domain": _dominant_group(parents.get(a) or by_id[a]),
        })

    # author-centric Easy candidates: each
    # side gives a file with a strong author
    easy_auth_pool: list[dict] = []
    for e in sorted(causal, key=lambda e: (-e["agreement_score"], e["source"])):
        a, b, rel = e["source"], e["target"], e["relation"]
        fa = [r for cid in kids_of(a) if child_files[cid] for r in child_files[cid]]
        fb = [r for cid in kids_of(b) if child_files[cid] for r in child_files[cid]]
        if not fa or not fb:
            continue
        best = None
        for fpa, aa in sorted(fa, key=lambda x: -x[1]):
            ma = _read_meta(fpa)
            for fpb, ab in sorted(fb, key=lambda x: -x[1]):
                mb = _read_meta(fpb)
                n1, n2 = _person_surface(ma["author"]), _person_surface(mb["author"])
                if _strong_author(n1) and _strong_author(n2) and n1 != n2:
                    best = ([fpa, fpb], [n1, n2])
                    break
            if best:
                break
        if not best:
            continue
        files, names = best
        # both gold families must survive the top_authors gate
        if not (family_author_survives(by_id, a, names)
                and family_author_survives(by_id, b, names)):
            continue
        # author names must not be concept labels of the gold concepts
        labels = []
        for cid in (a, b):
            n = by_id[cid]
            labels += [n.get("concept", ""), n.get("concept_de", "")]
        if any(l and any(_norm(l) and _norm(l) in _norm(n)
                         for n in names) for l in labels):
            continue
        easy_auth_pool.append({
            "difficulty": "Easy", "seeds": [a, b], "children": [],
            "files": dedupe_cap(files, 2),
            "relations": [f"{a}-{rel}->{b}"],
            "decades": "", "authors": names, "edge": e,
            "decade_unsafe": decade_unsafe([a, b], files),
            "domain": _dominant_group(parents.get(a) or by_id[a]),
        })

    # ---------------- Medium candidates: per
    # family, a fresh child pair ----------------
    med_cands: list[dict] = []
    fams = [(pid, [cid for cid in kids_of(pid) if child_files[cid]])
            for pid in parents]
    fams = [(pid, good) for pid, good in fams if len(good) >= 2]
    for pid, good in fams:
        v1_pairs = {s[2] for s in v1_sigs
                    if s[0] == "Medium" and s[1][0] == pid}
        good_sorted = sorted(good, key=lambda c: -len(child_files[c]))
        pair = None
        for i in range(len(good_sorted)):
            for j in range(i + 1, len(good_sorted)):
                cand = tuple(sorted([good_sorted[i], good_sorted[j]]))
                if cand not in v1_pairs:
                    pair = cand
                    break
            if pair:
                break
        if not pair:
            continue
        c1, c2 = pair
        # full aligned set per chosen child,
        # max 4, only decade-compatible files
        files = dedupe_cap(
            fresh_files(child_files[c1], 0) + fresh_files(child_files[c2], 0), 4)
        med_cands.append({
            "difficulty": "Medium", "seeds": [pid], "children": [c1, c2],
            "files": files,
            "relations": [f"{pid}-HAS_SUBTHEME->{c1}",
                          f"{pid}-HAS_SUBTHEME->{c2}"],
            "decades": "", "authors": [],
            "decade_unsafe": decade_unsafe([pid], files),
            "domain": _dominant_group(parents.get(pid) or by_id[pid]),
        })

    # author-centric Medium candidates: 2 gold
    # children with a strong author file each
    med_auth_pool: list[dict] = []
    for pid, good in fams:
        best = None
        for i in range(len(good)):
            for j in range(i + 1, len(good)):
                c1, c2 = good[i], good[j]
                rows1 = child_files[c1]
                rows2 = child_files[c2]
                if not rows1 or not rows2:
                    continue
                for fp1, _ in rows1:
                    n1 = _person_surface(_read_meta(fp1)["author"])
                    if not _strong_author(n1):
                        continue
                    for fp2, _ in rows2:
                        n2 = _person_surface(_read_meta(fp2)["author"])
                        if not _strong_author(n2) or n1 == n2:
                            continue
                        names = [n1, n2]
                        if not (family_author_survives(by_id, pid, names)
                                and child_author_survives(by_id, c1, names)
                                and child_author_survives(by_id, c2, names)):
                            continue
                        labels = []
                        for cid in (pid, c1, c2):
                            n = by_id[cid]
                            labels += [n.get("concept", ""),
                                       n.get("concept_de", "")]
                        if any(l and any(_norm(l) and _norm(l) in _norm(nn)
                                         for nn in names) for l in labels):
                            continue
                        if sig("Medium", [pid], [c1, c2]) in v1_sigs:
                            continue
                        best = ([fp1, fp2], names, [c1, c2])
                        break
                    if best:
                        break
                if best:
                    break
            if best:
                break
        if best:
            files, names, pair = best
            med_auth_pool.append({
                "difficulty": "Medium", "seeds": [pid], "children": pair,
                "files": dedupe_cap(files, 2),
                "relations": [f"{pid}-HAS_SUBTHEME->{pair[0]}",
                              f"{pid}-HAS_SUBTHEME->{pair[1]}"],
                "decades": "", "authors": names,
                "decade_unsafe": decade_unsafe([pid], files),
                "domain": _dominant_group(parents.get(pid) or by_id[pid]),
            })

    # ---------------- Hard candidates: per
    # link, a fresh child pair ----------------
    hard_cands: list[dict] = []
    for e in sorted(causal, key=lambda e: (-e["agreement_score"], e["source"])):
        a, b, rel = e["source"], e["target"], e["relation"]
        ca = [cid for cid in kids_of(a) if child_files[cid]]
        cb = [cid for cid in kids_of(b) if child_files[cid]]
        if not ca or not cb:
            continue
        pair = None
        for x in sorted(ca, key=lambda c: -len(child_files[c])):
            for y in sorted(cb, key=lambda c: -len(child_files[c])):
                if sig("Hard", [a, b], [x, y]) not in v1_sigs:
                    pair = (x, y)
                    break
            if pair:
                break
        if not pair:
            continue
        x, y = pair
        # full aligned set per child, max 4, only decade-compatible files
        files = dedupe_cap(
            fresh_files(child_files[x], 0) + fresh_files(child_files[y], 0), 4)
        hard_cands.append({
            "difficulty": "Hard", "seeds": [a, b], "children": [x, y],
            "files": files,
            "relations": [f"{a}-HAS_SUBTHEME->{x}", f"{a}-{rel}->{b}",
                          f"{b}-HAS_SUBTHEME->{y}"],
            "decades": "", "authors": [], "edge": e,
            "decade_unsafe": decade_unsafe([a, b], files),
            "domain": _dominant_group(parents.get(a) or by_id[a]),
        })

    # ---------------- domain-balanced selection ----------------
    domain_used: collections.Counter = collections.Counter()

    def pick(pool: list[dict], want: int) -> list[dict]:
        out: list[dict] = []
        remaining = list(pool)
        while len(out) < want and remaining:
            # least used domain first, then bigger gold sets, then stable order
            remaining.sort(key=lambda s: (domain_used[s["domain"]],
                                          -len(s["files"]),
                                          s["seeds"][0]))
            nxt = remaining.pop(0)
            out.append(nxt)
            domain_used[nxt["domain"]] += 1
        return out

    # author slots first (they are rare): 5 Easy + 5 Medium, different families
    auth_out: list[dict] = []
    used_fams: set[str] = set()
    for cand in sorted(easy_auth_pool,
                       key=lambda s: (s["seeds"][0] in {x for p in v1_sigs if p[0]=="Easy" for x in p[1]}, s["seeds"][0])):
        if len(auth_out) >= AUTHOR_SLOTS["Easy"]:
            break
        if cand["seeds"][0] in used_fams:
            continue
        auth_out.append(cand)
        used_fams.add(cand["seeds"][0])
        domain_used[cand["domain"]] += 1
    for cand in med_auth_pool:
        if sum(1 for s in auth_out if s["difficulty"] == "Medium") >= \
                AUTHOR_SLOTS["Medium"]:
            break
        if cand["seeds"][0] in used_fams:
            continue
        auth_out.append(cand)
        used_fams.add(cand["seeds"][0])
        domain_used[cand["domain"]] += 1

    easy_need = DIFF_QUOTA["Easy"] - sum(1 for s in auth_out if s["difficulty"] == "Easy")
    med_need = DIFF_QUOTA["Medium"] - sum(1 for s in auth_out if s["difficulty"] == "Medium")

    easy_out = pick([s for s in easy_cands
                     if s["seeds"] not in [x["seeds"] for x in auth_out]],
                    easy_need)
    med_out = pick([s for s in med_cands
                    if s["seeds"] not in [x["seeds"] for x in auth_out]],
                   med_need)
    hard_out = pick(hard_cands, DIFF_QUOTA["Hard"])

    slots = easy_out + med_out + hard_out + [
        s for s in auth_out
        if s["difficulty"] == "Easy" and s not in easy_out
    ] + [
        s for s in auth_out
        if s["difficulty"] == "Medium" and s not in med_out
    ]
    # stable order
    slots.sort(key=lambda s: (s["difficulty"], s["seeds"][0],
                              tuple(s.get("children", []))))
    return slots


# --------------------------------------------------------------------------- #
# Type assignment: match the matrix exactly; author slots only get F/K/Z
# --------------------------------------------------------------------------- #
def assign_types(slots: list[dict]) -> list[dict]:
    needs = dict(MATRIX)
    for s in slots:
        s.pop("question_type", None)

    def take(diff: str, qtype: str, pred=None):
        for s in slots:
            if s["difficulty"] != diff or s.get("question_type"):
                continue
            if needs.get((qtype, diff), 0) <= 0:
                continue
            if pred and not pred(s):
                continue
            s["question_type"] = qtype
            needs[(qtype, diff)] -= 1
            return True
        return False

    no_bool = lambda s: not s.get("authors")
    is_auth = lambda s: bool(s.get("authors"))

    # Boolesche (non-author only): Easy 2 / Medium 2 / Hard 5
    for _ in range(2):
        take("Easy", "Boolesche Logik", no_bool)
    for _ in range(2):
        take("Medium", "Boolesche Logik", no_bool)
    for _ in range(5):
        take("Hard", "Boolesche Logik", no_bool)
    # Komplexes Schliessen: Easy 11, Medium 5, Hard 1
    for _ in range(11):
        take("Easy", "Komplexes Schließen")
    for _ in range(5):
        take("Medium", "Komplexes Schließen")
    take("Hard", "Komplexes Schließen")
    # Faktentreue: Easy 4 / Medium 10 / Hard 7
    for _ in range(4):
        take("Easy", "Faktentreue")
    for _ in range(10):
        take("Medium", "Faktentreue")
    for _ in range(7):
        take("Hard", "Faktentreue")
    # Kontextuelle Zusammenfassung fills the rest
    for s in slots:
        if not s.get("question_type"):
            qtype = "Kontextuelle Zusammenfassung"
            if needs.get((qtype, s["difficulty"]), 0) > 0:
                s["question_type"] = qtype
                needs[(qtype, s["difficulty"])] -= 1
    typed = [s for s in slots if s.get("question_type")]
    plan_boolean_polarity(typed)
    return typed


def plan_boolean_polarity(typed: list[dict]) -> None:
    """4 Nein traps: 1 Easy, 1 Medium, 2 Hard."""
    for diff, n_neg in BOOLEAN_NEGATIVE_PLAN.items():
        booles = [s for s in typed
                  if s["question_type"] == "Boolesche Logik"
                  and s["difficulty"] == diff]
        for i, s in enumerate(booles):
            s["boolean_negative"] = i < n_neg


# --------------------------------------------------------------------------- #
# LLM drafting through UNOROUTER (with failover), resumable
# --------------------------------------------------------------------------- #
def _load_draft_cache() -> dict:
    if DRAFT_CACHE.exists():
        return json.loads(DRAFT_CACHE.read_text(encoding="utf-8"))
    return {}


def _save_draft_cache(cache: dict) -> None:
    DRAFT_CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=1),
                           encoding="utf-8")


def _llm_api():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "fau_llm_api_mod", REPO_ROOT / "fau-llm-api.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.FauLlmApi()


_TYPE_RULES = {
    "Faktentreue": (
        "FRAGEFORM: faktensuchender Fragesatz — beginnt mit exakt einem von "
        "'Was', 'Welche', 'Welcher', 'Worauf', 'Wozu', 'An welchen', 'Wann', "
        "'Wer', 'Wonach', 'Wodurch', 'Womit'. NIEMALS mit 'Wie', 'Auf welche "
        "Weise', 'Inwiefern' oder einem Verb an erster Stelle beginnen. "
        "ANTWORTFORM: states the fact — 1–3 knappe deutsche Sätze."
    ),
    "Boolesche Logik": (
        "FRAGEFORM: verb-first Ja/Nein-Frage (Subjekt-Prädikat invertiert: "
        "'Lieferten …?', 'Behandelte …?', 'Stützte sich …?', 'Stammt …?', "
        "'Verbanden …?', 'Gebrauchte …?') — NIEMALS mit Wer/Was/Wie/Welche "
        "beginnen. ANTWORTFORM: beginnt wörtlich mit 'Ja.' oder 'Nein.' — "
        "danach 1–2 Sätze Begründung aus den Dateien."
    ),
    "Komplexes Schließen": (
        "FRAGEFORM: offene Wie/Warum-Frage — beginnt mit 'Wie', 'Auf welche "
        "Weise', 'Inwiefern', 'Warum'. NIEMALS Ja/Nein-förmig, niemals mit "
        "Wer/Was/Welche/Wann beginnen. ANTWORTFORM: begründete, mehrschichtige "
        "Erklärung (1–3 deutsche Sätze)."
    ),
    "Kontextuelle Zusammenfassung": (
        "FRAGEFORM: offene Breitenfrage über den Themenbestand — beginnt mit "
        "'Wie' (z.B. 'Wie stellte … dar?', 'Wie sammelten …?', 'Wie "
        "verarbeiteten …?'). NIEMALS Ja/Nein-förmig. ANTWORTFORM: thematische "
        "Zusammenfassung (1–3 deutsche Sätze)."
    ),
}

SYS_PROMPT = """\
Du bist der Autor eines deutschsprachigen Evaluationsdatasets (Gold-Standard) \
für eine historische Korpus-Retrieval-Pipeline (DTA, 1600–1910). Du erzeugst \
GENAU EINE Frage-Antwort-Evidenz-Einheit nach strengen Regeln. Antworte NUR \
mit einem einzigen gültigen JSON-Objekt ohne Markdown-Fences.

Pflichtregeln:
1. Die FRAGE muss das gegebene Thema (Seeds/Teilthemen/Beziehungen) exakt \
treffen und sich NUR mit dem Inhalt der gegebenen Dateien beantworten lassen.
2. VERBOTEN (Anti-Cheating): die Frage darf keines der gelieferten \
KONZEPTLABELS (deutsch oder englisch, exakt oder als Teilphrase) enthalten — \
benutze Synonyme/Umschreibungen. Autorennamen sind erlaubt und erwünscht, \
wenn AUTOREN genannt sind.
3. Die ANTWORT (1–3 deutsche Sätze) darf NUR Behauptungen enthalten, die \
wörtlich oder sinngemäß in den ROH-TEXTEN (L2-Chunks) stehen — \
nichts erfinden, kein eigenes Faktenwissen. Titel/Autor/Jahr-Metadaten \
dürfen für Detail-Fragen (z.B. Datums-Fallen) genutzt werden.
4. EVIDENZ: 1–4 Sätze, wörtlich oder stark kondensiert aus den ROH-TEXTEN \
(deutsch). Keine erfundenen Sätze, jede Evidenz aus mindestens einer der \
Gold-Dateien.
5. Einhaltung der FRAGEFORM/ANTWORTFORM für den Fragetyp (siehe unten).
6. Natürlich-forschende deutsche Forschungsfragen; variierter Satzbau.
7. RATIONALE: ein englischer Satz, warum die Probe die Pipeline-Stufen \
(S0-Dekadenfilter, S0b-Autorenfilter, S1-Nomination, S2-PPR-Walk, \
S3-Kind-Reflexion, S5-Fusion, S6-Hybrid) fordert.
"""

JSON_SPEC = (
    'Antworte mit JSON: {"question": str, "answer": str, "evidence": '
    '[str, ...] (1–4 Sätze), "rationale": str (1 englischer Satz), '
    '"source_label": str (kurzer Domain-Name_mit_Unterstrichen, ASCII, '
    "max 3 Wörter, z.B. 'Zeitung_und_Revolution')}"
)


def _slot_user_prompt(slot: dict, by_id, feedback: str = "") -> str:
    qtype = slot["question_type"]
    seeds = [by_id[c] for c in slot["seeds"] if c in by_id]
    kids = [by_id[c] for c in slot.get("children", []) if c in by_id]

    lines = [f"FRAGETYP: {qtype}", _TYPE_RULES[qtype]]
    if qtype == "Boolesche Logik":
        if slot.get("boolean_negative"):
            lines.append(
                "POLARITÄT: NEIN-Falle (Detail-Falle). Behauupe in der Frage "
                "etwas plausibel Klingendes, das von einem exakten Detail der "
                "Dateien WIDERLEGT wird (Datum, Gattung, Methode, Rubrik, "
                "Quellentyp, Autor). Die Antwort MUSS mit 'Nein.' beginnen "
                "und das widerlegende Detail nennen."
            )
        else:
            lines.append(
                "POLARITÄT: bejahend. Die Antwort MUSS mit 'Ja.' beginnen "
                "und die bestätigenden Details nennen."
            )
    if slot.get("authors"):
        lines.append(
            "AUTOREN-ZENTRIERT (S0b): die Frage nennt die Autoren namentlich "
            "und fragt trivial-konkret nach deren Werk(en). Autorennamen: "
            + "; ".join(slot["authors"])
        )
    if slot.get("decade_unsafe"):
        # the question must not name a year if a
        # gold file's decade could drop a gold seed
        lines.append(
            "ZEIT-VERBOT: Die Frage darf KEINE Jahre, Jahrzehnte, Epochen "
            "oder Zeitangaben enthalten (keine 'im 17. Jahrhundert', keine "
            "'um 1700', keine Jahreszahlen) — formuliere sie rein "
            "inhaltlich, ohne Zeitbezug."
        )
    lines.append(f"SCHWIERIGKEIT: {slot['difficulty']}")
    lines.append("SEED-KONZEPTE (Eltern):")
    for s in seeds:
        lines.append(f"  - id={s['concept_id']} | EN: {s['concept']} | "
                     f"DE: {s.get('concept_de','')} | def: "
                     f"{s.get('definition','')[:400]}")
    if kids:
        lines.append("TEILTHEMEN (Kinder, die der Multi-Hop überbrückt):")
        for k in kids:
            lines.append(f"  - id={k['concept_id']} | EN: {k['concept']} | "
                         f"DE: {k.get('concept_de','')} | def: "
                         f"{k.get('definition','')[:400]}")
    edge = slot.get("edge") or {}
    if edge:
        lines.append(
            f"KAUSALKANTE: {edge.get('source')} -{edge.get('relation')}-> "
            f"{edge.get('target')} (agreement "
            f"{edge.get('agreement_score', 0):.2f}); Begründung: "
            f"{edge.get('rationale', '')[:300]}"
        )
    lines.append("VERBOTENE LABELS (dürfen NICHT in der Frage vorkommen):")
    for n in seeds + kids:
        for label in (n.get("concept", ""), n.get("concept_de", "")):
            if label:
                lines.append(f"  - {label}")
    lines.append("GOLD-DATEIEN (einzige Quelle für Antwort + Evidenz):")
    for fp in slot["files"]:
        meta = _read_meta(fp)
        lines.append(f"  - {fp}")
        lines.append(f"    Titel: {meta['title']} | Autor: {meta['author']} | "
                     f"Jahr: {meta['year']}")
    lines.append(
        "ROH-TEXTE (L2-Chunks — die Textauszüge, die die Pipeline tatsächlich "
        "abruft; NUR aus diesen Sätzen dürfen Antwort + Evidenz stammen):"
    )
    for ch in _select_l2_chunks(slot, by_id, None):
        lines.append(f"  - [{ch['file'].split('/')[-1]} | {ch['header']}]")
        lines.append(f"    {ch['text']}")
    if feedback:
        lines.append("")
        lines.append(
            "ACHTUNG — ein früherer Entwurf wurde ABGELEHNT. Behebe ALLE "
            "genannten Fehler und erzeuge einen korrigierten Entwurf:"
        )
        lines.append(feedback)
    lines.append("")
    lines.append(JSON_SPEC)
    return "\n".join(lines)


def _cache_key(slot: dict) -> str:
    return "|".join([
        slot["difficulty"], slot["question_type"],
        ",".join(slot["seeds"]), ",".join(slot.get("children", [])),
        ",".join(slot["files"]),
        "neg" if slot.get("boolean_negative") else "pos",
        ";".join(slot.get("authors", [])),
        "dunsafe" if slot.get("decade_unsafe") else "dok",
    ])


def _extract_json(text: str) -> dict | None:
    import re
    if not text:
        return None
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-z]*\n?", "", t)
        t = re.sub(r"\n?```$", "", t)
    start = t.find("{")
    if start == -1:
        return None
    depth = 0
    for i, ch in enumerate(t[start:], start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(t[start:i + 1])
                except Exception:  # noqa: BLE001
                    return None
    return None


def _call_llm(api, slot: dict, by_id, feedback: str = "",
              model: str = MODEL, temperature: float = 0.4) -> dict:
    """Draft one slot with the main model, retry once on the fallback model."""
    try:
        out = api.chat_completions_api(
            model=model,
            system_prompt=SYS_PROMPT,
            user_prompt=_slot_user_prompt(slot, by_id, feedback),
            temperature=temperature,
            timeout=180.0,
        )
    except Exception:  # noqa: BLE001
        if model == MODEL_FALLBACK:
            raise
        out = api.chat_completions_api(
            model=MODEL_FALLBACK,
            system_prompt=SYS_PROMPT,
            user_prompt=_slot_user_prompt(slot, by_id, feedback),
            temperature=temperature,
            timeout=300.0,
        )
    parsed = _extract_json(out) if isinstance(out, str) else out
    if not parsed or "question" not in parsed:
        raise ValueError(f"bad JSON: {(out or '')[:120]}")
    return parsed


def draft_all(typed: list[dict], by_id, limit: int | None = None,
              model: str = MODEL) -> None:
    cache = _load_draft_cache()
    api = None
    targets = typed[:limit] if limit else typed
    n_new = 0
    for i, slot in enumerate(targets):
        key = _cache_key(slot)
        if key in cache:
            slot["draft"] = cache[key]
            continue
        if api is None:
            api = _llm_api()
        for attempt in range(5):
            try:
                parsed = _call_llm(api, slot, by_id, model=model)
                cache[key] = parsed
                slot["draft"] = parsed
                n_new += 1
                _save_draft_cache(cache)
                print(f"[{i+1}/{len(targets)}] drafted {slot['difficulty'][:1]}/"
                      f"{slot['question_type'][:4]} seeds={slot['seeds']}",
                      flush=True)
                break
            except Exception as exc:  # noqa: BLE001
                wait = 5 * (attempt + 1)
                print(f"[{i+1}/{len(targets)}] attempt {attempt+1} failed: "
                      f"{str(exc)[:120]} — retry in {wait}s", flush=True)
                time.sleep(wait)
        else:
            print(f"[{i+1}/{len(targets)}] GIVING UP on {slot['seeds']}",
                  flush=True)
    if n_new:
        _save_draft_cache(cache)


# --------------------------------------------------------------------------- #
# Form and surface checks (drive the repair loop)
# --------------------------------------------------------------------------- #
_Q_WORDS = {"wer", "wie", "was", "welche", "welcher", "welches", "wann",
            "wo", "warum", "wodurch", "womit", "woran", "worauf", "wozu",
            "wonach", "inwiefern", "auf"}

_FACT_STARTS = ("was", "welche", "welcher", "welches", "worauf", "wozu",
                "an welchen", "wann", "wer", "wonach", "wodurch", "womit",
                "woran")
_OPEN_STARTS = ("wie", "auf welche weise", "inwiefern", "warum")


def _form_errors(sample: dict) -> list[str]:
    errs = []
    q = (sample["question"] or "").strip()
    a = (sample["answer"] or "").strip()
    ql = _norm(q)
    first = ql.split()[0] if ql.split() else ""
    t = sample["question_type"]
    if t == "Boolesche Logik":
        if first in _Q_WORDS:
            errs.append(
                f"Boolesche-Frage muss verb-first sein (startet mit '{first}'"
                " — einer Fragewort-Form)")
        if not (a.startswith("Ja.") or a.startswith("Nein.")):
            errs.append("Boolesche-Antwort muss mit 'Ja.' oder 'Nein.' beginnen")
        if q and not q.endswith("?"):
            errs.append("Frage muss mit '?' enden")
    elif t == "Faktentreue":
        if not any(ql.startswith(s) for s in _FACT_STARTS):
            errs.append("Faktentreue-Frage muss faktensuchend beginnen "
                        f"(Was/Welche/Worauf/...) — beginnt mit '{first}'")
    elif t == "Komplexes Schließen":
        if not any(ql.startswith(s) for s in _OPEN_STARTS):
            errs.append("Komplexes-Schließen-Frage muss offen beginnen "
                        f"(Wie/Auf welche Weise/Inwiefern/Warum) — '{first}'")
    elif t == "Kontextuelle Zusammenfassung":
        if not ql.startswith("wie"):
            errs.append("Zusammenfassungs-Frage muss mit 'Wie' beginnen")
    return errs


def _surface_errors(sample: dict, by_id) -> list[str]:
    import re
    errs = []
    qn = _norm(sample["question"])
    for cid in set(sample["gold_seed_concepts"]) | set(sample["gold_child_concepts"]):
        node = by_id.get(cid) or {}
        for label in (node.get("concept", ""), node.get("concept_de", "")):
            ln = _norm(label)
            if len(ln) >= 4 and ln in qn:
                errs.append(f"Label-Leak: '{label}' (Konzept {cid}) in Frage")
    # no year in the question if the slot is decade-unsafe
    years = re.findall(r"\b(1[5-9]\d{2}|20[0-2]\d)\b", sample["question"])
    if years and sample.get("decade_filter_expected", "") == "" and \
            sample.get("_decade_unsafe"):
        errs.append(
            f"Zeit-Verbot verletzt: Frage enthält Jahre {years}, aber ein "
            "Gold-Seed überlebt den S0-Dekadenfilter nicht für diese "
            "Buckets — ohne Zeitbezug formulieren")
    if not sample["evidence"]:
        errs.append("Evidenz fehlt")
    if not sample["authoring_rationale"]:
        errs.append("Rationale fehlt")
    for e in sample["evidence"]:
        if len(e.strip()) < 20:
            errs.append("Evidenz-Satz zu kurz (<20 Zeichen)")
    if len(sample["answer"]) < 40:
        errs.append("Antwort zu kurz")
    return errs


# --------------------------------------------------------------------------- #
# Sample assembly + decades
# --------------------------------------------------------------------------- #
import hashlib  # noqa: E402


def build_v2_samples(typed: list[dict]) -> list[dict]:
    from agents.graph_retriever_agent import extract_decades

    samples = []
    for slot in typed:
        draft = slot.get("draft") or {}
        q = (draft.get("question") or "").strip()
        a = (draft.get("answer") or "").strip()
        ev = [e.strip() for e in (draft.get("evidence") or [])
              if e and e.strip()]
        rat = (draft.get("rationale") or "").strip()
        if slot.get("authors"):
            rat = ("AUTHOR-CENTRIC (§3.5): names=["
                   + "; ".join(slot["authors"])
                   + "]. " + rat).strip()
        src = (draft.get("source_label") or "").strip()
        src = "".join(ch if (ch.isalnum() or ch == "_") else "_"
                      for ch in src.replace(" ", "_"))[:48]
        if not src:
            src = slot["seeds"][0].replace("-", "_")
        parsed = extract_decades(q)
        decades = ",".join(str(d) for d in parsed["decades"]) if parsed else ""
        samples.append({
            "id": f"{src}-{hashlib.md5(q.encode('utf-8')).hexdigest()[:8]}",
            "source": src,
            "question": q,
            "answer": a,
            "question_type": slot["question_type"],
            "difficulty": slot["difficulty"],
            "gold_seed_concepts": slot["seeds"],
            "gold_child_concepts": slot.get("children", []),
            "gold_files": slot["files"],
            "evidence": ev,
            "evidence_relations": slot["relations"],
            "decade_filter_expected": decades,
            "query_language": "de",
            "authoring_rationale": rat,
            "_decade_unsafe": bool(slot.get("decade_unsafe")),
        })
    return samples


# --------------------------------------------------------------------------- #
# Validation: concepts exist, difficulty rules, gold files are
# aligned members, no label leaks, valid evidence relations
# --------------------------------------------------------------------------- #
def _validator_data():
    d = json.loads(NODES_JSON.read_text(encoding="utf-8"))
    by_id = {n["concept_id"]: n for n in d["nodes"]}
    parents = {n["concept_id"]: n for n in d["nodes"]
               if n.get("granularity") != "child"}
    children = {n["concept_id"]: n for n in d["nodes"]
                if n.get("granularity") == "child"}
    causal = json.loads(CAUSAL_JSON.read_text(encoding="utf-8"))["edges"]
    cache = (json.loads(ALIGN_CACHE.read_text(encoding="utf-8"))
             if ALIGN_CACHE.exists() else {})
    return by_id, parents, children, causal, cache


def _align_score(cache: dict, child: dict, fp: str) -> float | None:
    import numpy as np
    kd = f"def|{child['concept_id']}"
    ks = f"de|{child['concept_id']}"
    kdp = f"desc|{fp}"
    if kd not in cache or kdp not in cache:
        return None
    v = np.array(cache[kdp])
    best = 0.0
    for k in (kd, ks):
        if k in cache:
            w = np.array(cache[k])
            best = max(best, float(np.dot(v, w)
                        / (np.linalg.norm(v) * np.linalg.norm(w))))
    return best


def validate_v2(samples: list[dict]) -> list[str]:
    by_id, parents, children, causal, cache = _validator_data()

    from agents.graph_retriever_agent import extract_decades

    errors: list[str] = []
    if len(samples) != 60:
        errors.append(f"sample count must be exactly 60, got {len(samples)}")

    seen_ids: set[str] = set()
    seen_questions: set[str] = set()
    type_counts: dict[str, int] = {}
    diff_counts: dict[str, int] = {}

    for s in samples:
        sid = s["id"]
        diff = s["difficulty"]
        if sid in seen_ids:
            errors.append(f"{sid}: duplicate id")
        seen_ids.add(sid)
        if s["question"] in seen_questions:
            errors.append(f"{sid}: duplicate question text")
        seen_questions.add(s["question"])

        seeds = s["gold_seed_concepts"]
        kids = s["gold_child_concepts"]

        # --- concepts exist ---
        for cid in seeds:
            if cid not in parents:
                errors.append(f"{sid}: seed '{cid}' is not a parent concept")
        for cid in kids:
            if cid not in children:
                errors.append(f"{sid}: child '{cid}' is not a child concept")

        # --- difficulty rules ---
        if diff not in ("Easy", "Medium", "Hard"):
            errors.append(f"{sid}: difficulty must be Easy/Medium/Hard, got {diff!r}")
        if diff == "Easy":
            if len(seeds) != 2:
                errors.append(f"{sid}: Easy must have exactly 2 seeds (edge endpoints), got {len(seeds)}")
            if kids:
                errors.append(f"{sid}: Easy must be parent-level (no gold children)")
            edge = [e for e in causal
                    if {e["source"], e["target"]} == set(seeds)]
            if not edge:
                errors.append(f"{sid}: Easy seeds {seeds} are not connected by a causal edge")
        elif diff == "Medium":
            if len(seeds) != 1:
                errors.append(f"{sid}: Medium must have exactly 1 seed (the family parent), got {len(seeds)}")
            if len(kids) < 2:
                errors.append(f"{sid}: Medium must bridge >= 2 intra-dependent children, got {len(kids)}")
            for cid in kids:
                if cid in children and children[cid].get("parent_concept") not in seeds:
                    errors.append(f"{sid}: Medium child '{cid}' not a child of seed parent '{seeds[0]}'")
        elif diff == "Hard":
            if len(seeds) != 2:
                errors.append(f"{sid}: Hard must have exactly 2 seeds (causal edge endpoints), got {len(seeds)}")
            if len(kids) < 2:
                errors.append(f"{sid}: Hard must bridge >= 2 inter-dependent children, got {len(kids)}")
            edge = [e for e in causal
                    if {e["source"], e["target"]} == set(seeds)]
            if not edge:
                errors.append(f"{sid}: Hard seeds {seeds} are not connected by a causal edge")
            fams = {children[c].get("parent_concept") for c in kids if c in children}
            if not fams <= set(seeds):
                errors.append(f"{sid}: Hard children must come from the seed families only, got {fams}")

        if not (1 <= len(seeds) <= 3):
            errors.append(f"{sid}: seeds must be 1..3, got {len(seeds)}")
        if kids and not (1 <= len(kids) <= 10):
            errors.append(f"{sid}: children must be 1..10, got {len(kids)}")

        # --- gold files: on disk, members of a
        # gold child, aligned to the child ---
        allowed: dict[str, dict] = {}  # fp -> owning child (for alignment)
        for cid in kids:
            for fp in children[cid].get("member_filepaths", []):
                allowed[fp] = children[cid]
        if diff == "Easy":
            for pid in seeds:
                for cid, c in children.items():
                    if c.get("parent_concept") == pid:
                        for fp in c.get("member_filepaths", []):
                            allowed.setdefault(fp, c)
                for fp in parents[pid].get("member_filepaths", []):
                    allowed.setdefault(fp, None)  # parent-only files: no alignment check
        for fp in s["gold_files"]:
            if not (REPO_ROOT / fp).exists():
                errors.append(f"{sid}: gold file missing on disk: {fp}")
                continue
            if fp not in allowed:
                errors.append(f"{sid}: gold file not a member of any allowed concept: {fp}")
                continue
            owner = allowed[fp]
            if owner is not None:
                a = _align_score(cache, owner, fp)
                if a is None:
                    errors.append(f"{sid}: no alignment cache for {fp} (child {owner['concept_id']})")
                elif a < ALIGN_THRESHOLD:
                    errors.append(f"{sid}: gold file alignment {a:.2f} < {ALIGN_THRESHOLD}: {fp}")

        # --- no exact concept labels in the question ---
        qn = _norm(s["question"])
        for cid in set(seeds) | set(kids):
            n = by_id.get(cid)
            if not n:
                continue
            for label in (n.get("concept", ""), n.get("concept_de", "")):
                ln = _norm(label)
                if len(ln) >= 4 and ln in qn:
                    errors.append(f"{sid}: label leakage — '{label}' (concept {cid}) appears in question")

        # --- evidence_relations: required and valid ---
        rels = s["evidence_relations"]
        if not rels:
            errors.append(f"{sid}: evidence_relations must be tracked for every sample")
        for rel in rels:
            try:
                left, tgt = rel.split("->", 1)
                src, rel_name = left.rsplit("-", 1)
            except ValueError:
                errors.append(f"{sid}: malformed relation {rel!r}")
                continue
            if src not in by_id or tgt not in by_id:
                errors.append(f"{sid}: relation endpoints not concepts: {rel!r}")
                continue
            if rel_name in ("INFLUENCES", "PRECONDITION_OF", "CAUSES", "ENABLES"):
                if not any(e["source"] == src and e["target"] == tgt
                           and e["relation"] == rel_name for e in causal):
                    errors.append(f"{sid}: causal relation not in DAG: {rel!r}")
            elif rel_name == "HAS_SUBTHEME":
                if not (tgt in children and children[tgt].get("parent_concept") == src):
                    errors.append(f"{sid}: HAS_SUBTHEME relation invalid: {rel!r}")
            else:
                errors.append(f"{sid}: unknown relation type in {rel!r}")
        # difficulty-specific relation shape
        if diff == "Easy" and not any("HAS_SUBTHEME" not in r for r in rels):
            errors.append(f"{sid}: Easy must record the causal edge")
        if diff == "Medium" and not any("HAS_SUBTHEME" in r for r in rels):
            errors.append(f"{sid}: Medium must record the HAS_SUBTHEME hops")
        if diff == "Hard":
            if not (any("HAS_SUBTHEME" in r for r in rels)
                    and any("HAS_SUBTHEME" not in r for r in rels)):
                errors.append(f"{sid}: Hard must record full chain (HAS_SUBTHEME + causal)")

        # --- decade filter ---
        exp = s["decade_filter_expected"]
        got = extract_decades(s["question"])
        if exp:
            got_dec = ",".join(str(d) for d in got["decades"]) if got else ""
            if got_dec != exp:
                errors.append(f"{sid}: decade_filter_expected={exp!r} but extract_decades -> {got_dec!r}")
            # every gold seed must pass the decade gate
            exp_buckets = {int(x) for x in exp.split(",") if x.strip()}
            for cid in seeds:
                nd = {int(d) for d in by_id.get(cid, {}).get("decades", [])}
                if nd and not (nd & exp_buckets):
                    errors.append(
                        f"{sid}: gold seed '{cid}' cannot survive the S0 decade "
                        f"gate: its decades {sorted(nd)} lack the expected "
                        f"buckets {sorted(exp_buckets)}")
        elif got is not None:
            errors.append(f"{sid}: decade_filter_expected empty but extract_decades -> {got['decades']}")

        # --- basics ---
        if not s["evidence"]:
            errors.append(f"{sid}: empty evidence")
        for f in ("question", "answer", "question_type", "source", "authoring_rationale"):
            if not s.get(f):
                errors.append(f"{sid}: empty field {f}")
        if s["question_type"] not in TYPE_QUOTA_SET:
            errors.append(f"{sid}: unknown question_type {s['question_type']!r}")

        type_counts[s["question_type"]] = type_counts.get(s["question_type"], 0) + 1
        diff_counts[diff] = diff_counts.get(diff, 0) + 1

    for t, want in TYPE_QUOTA.items():
        got = type_counts.get(t, 0)
        if got != want:
            errors.append(f"type quota: {t} expected {want}, got {got}")
    for d_, want in DIFF_QUOTA.items():
        got = diff_counts.get(d_, 0)
        if got != want:
            errors.append(f"difficulty quota: {d_} expected {want}, got {got}")

    return errors


TYPE_QUOTA = {
    "Faktentreue": 21,
    "Boolesche Logik": 9,
    "Komplexes Schließen": 17,
    "Kontextuelle Zusammenfassung": 13,
}
TYPE_QUOTA_SET = set(TYPE_QUOTA)


# --------------------------------------------------------------------------- #
# Emit: samples_v2.py + eval_dataset.csv/.jsonl
# --------------------------------------------------------------------------- #
SAMPLES_V2_TEMPLATE = '''"""Ground-truth evaluation samples v2 — GENERATED by
eval/generate_dataset_v2.py (LLM: {model} via UNOROUTER, {date}), following
the Evaluation.md v3 methodology. 60 fresh samples: Easy 21 / Medium 22 /
Hard 17, types F21/B9/K17/Z13, incl. 10 author-centric §3.5 slots and 4
negative Boolean detail-traps §3.4. Freshness vs v1 (samples.py): no
question text or (difficulty, seeds, children) signature reused.

IDs: <Domain>-<hash8> where hash8 = md5(question)[:8].
"""

from __future__ import annotations

import hashlib

SAMPLES_V2: list[dict] = []


def _mk(source: str, question: str, answer: str, qtype: str, difficulty: str,
        seeds: list[str], children: list[str], files: list[str],
        evidence: list[str], relations: list[str], decades: str = "",
        lang: str = "de", rationale: str = "") -> dict:
    sid = f"{{source}}-{{hashlib.md5(question.encode('utf-8')).hexdigest()[:8]}}"
    return {{
        "id": sid, "source": source, "question": question, "answer": answer,
        "question_type": qtype, "difficulty": difficulty,
        "gold_seed_concepts": seeds, "gold_child_concepts": children,
        "gold_files": files, "evidence": evidence,
        "evidence_relations": relations, "decade_filter_expected": decades,
        "query_language": lang, "authoring_rationale": rationale,
    }}


{body}


def get_samples() -> list[dict]:
    seen: set[str] = set()
    out: list[dict] = []
    for s in SAMPLES_V2:
        if s["question"] in seen:
            continue
        seen.add(s["question"])
        out.append(s)
    return out
'''


def emit(samples: list[dict]) -> None:
    import csv
    samples = [{k: v for k, v in s.items() if not k.startswith("_")}
               for s in samples]
    lines = []
    for s in samples:
        lines.append("SAMPLES_V2.append(_mk(")
        lines.append(f"    {s['source']!r},")
        lines.append(f"    {s['question']!r},")
        lines.append(f"    {s['answer']!r},")
        lines.append(f"    {s['question_type']!r}, {s['difficulty']!r},")
        lines.append(f"    {s['gold_seed_concepts']!r},")
        lines.append(f"    {s['gold_child_concepts']!r},")
        lines.append(f"    {s['gold_files']!r},")
        lines.append(f"    {s['evidence']!r},")
        lines.append(f"    {s['evidence_relations']!r},")
        lines.append(f"    {s['decade_filter_expected']!r},")
        lines.append(f"    {s['query_language']!r},")
        lines.append(f"    {s['authoring_rationale']!r},")
        lines.append("))")
        lines.append("")
    src = SAMPLES_V2_TEMPLATE.format(
        model=MODEL, date=time.strftime("%Y-%m-%d"), body="\n".join(lines))
    (Path(__file__).resolve().parent / "samples_v2.py").write_text(
        src, encoding="utf-8")

    rows = [{
        "id": s["id"], "source": s["source"], "difficulty": s["difficulty"],
        "question_type": s["question_type"],
        "gold_evidence_relations": "|".join(s["evidence_relations"]),
        "question": s["question"], "gold_answer": s["answer"],
        "gold_seed_concepts": "|".join(s["gold_seed_concepts"]),
        "gold_child_concepts": "|".join(s["gold_child_concepts"]),
        "gold_files": "|".join(s["gold_files"]),
        "evidence": " || ".join(s["evidence"]),
        "decade_filter_expected": s["decade_filter_expected"],
        "query_language": s["query_language"],
        "authoring_rationale": s["authoring_rationale"],
    } for s in samples]
    cols = ["id", "source", "difficulty", "question_type",
            "gold_evidence_relations", "question", "gold_answer",
            "gold_seed_concepts", "gold_child_concepts", "gold_files",
            "evidence", "decade_filter_expected", "query_language",
            "authoring_rationale"]
    out_csv = Path(__file__).resolve().parent / "eval_dataset.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, quoting=csv.QUOTE_ALL)
        w.writeheader()
        w.writerows(rows)
    with out_csv.with_suffix(".jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {out_csv.name} (+ .jsonl, samples_v2.py) — {len(rows)} rows",
          flush=True)


# --------------------------------------------------------------------------- #
# Repair loop: redraft samples that fail the checks
# --------------------------------------------------------------------------- #
def repair(samples: list[dict], typed: list[dict], by_id, rounds: int,
           model: str = MODEL) -> list[dict]:
    cache = _load_draft_cache()
    api = None
    slot_by_files = {tuple(s["files"]): s for s in typed}
    for round_no in range(1, rounds + 1):
        errs_by_idx: dict[int, list[str]] = {}
        for i, s in enumerate(samples):
            errs = _form_errors(s) + _surface_errors(s, by_id)
            if not errs:
                continue
            errs_by_idx[i] = errs
        if not errs_by_idx:
            print(f"repair round {round_no}: no form/surface errors", flush=True)
            break
        print(f"repair round {round_no}: {len(errs_by_idx)} samples to redraft",
              flush=True)
        for i, errs in errs_by_idx.items():
            slot = slot_by_files.get(tuple(samples[i]["gold_files"]))
            if slot is None or not slot.get("question_type"):
                print(f"  !! no slot for sample {samples[i]['id']}", flush=True)
                continue
            if api is None:
                api = _llm_api()
            feedback = "\n".join(f"- {e}" for e in errs)
            try:
                parsed = _call_llm(api, slot, by_id, feedback=feedback,
                                   model=model, temperature=0.7)
                cache[_cache_key(slot) + f"|r{round_no}"] = parsed
                _save_draft_cache(cache)
                slot["draft"] = parsed
                samples[i] = build_v2_samples([slot])[0]
                print(f"  redrafted {samples[i]['id']} "
                      f"({len(errs)} errors)", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"  redraft failed for {samples[i]['id']}: "
                      f"{str(exc)[:100]}", flush=True)
    return samples


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true",
                    help="offline: build + print the slot plan")
    ap.add_argument("--probe", action="store_true",
                    help="probe model health on UNOROUTER")
    ap.add_argument("--draft", action="store_true",
                    help="run LLM drafting (resumable)")
    ap.add_argument("--emit", action="store_true",
                    help="validate + write samples_v2.py/CSV/JSONL")
    ap.add_argument("--repair", type=int, default=0,
                    help="with --emit: redraft failing samples N rounds")
    ap.add_argument("--limit", type=int, default=None,
                    help="limit drafting to N slots (smoke)")
    ap.add_argument("--model", default=MODEL)
    args = ap.parse_args()

    by_id, parents, children, causal, child_files = _load()

    if args.probe:
        api = _llm_api()
        ok = False
        try:
            out = api.chat_completions_api(
                model=args.model,
                system_prompt="Du bist ein Testsystem.",
                user_prompt="Antworte mit genau einem Wort: Ja",
                temperature=0.0, timeout=45.0,
            )
            ok = bool(out and str(out).strip())
            print(f"probe {args.model}: {'UP' if ok else 'EMPTY'} "
                  f"({str(out)[:40]!r})")
        except Exception as exc:  # noqa: BLE001
            print(f"probe {args.model}: DOWN ({str(exc)[:150]})")
        sys.exit(0 if ok else 1)

    slots = plan_slots(by_id, parents, children, causal, child_files)
    typed = assign_types(slots)
    print(f"slots: {len(typed)} (Easy "
          f"{sum(1 for s in typed if s['difficulty']=='Easy')} / Medium "
          f"{sum(1 for s in typed if s['difficulty']=='Medium')} / Hard "
          f"{sum(1 for s in typed if s['difficulty']=='Hard')}); "
          f"author-centric: {sum(1 for s in typed if s.get('authors'))}; "
          f"negative booleans: "
          f"{sum(1 for s in typed if s.get('boolean_negative'))}", flush=True)
    print("type × difficulty:",
          dict(sorted(collections.Counter(
              (s["question_type"], s["difficulty"]) for s in typed).items())),
          flush=True)
    print("domain spread:", dict(collections.Counter(
        s["domain"] for s in typed)), flush=True)

    if args.plan:
        for s in typed:
            print(f"  [{s['difficulty'][:1]}/{s['question_type'][:4]}] "
                  f"seeds={s['seeds']} kids={s.get('children', [])} "
                  f"authors={s.get('authors', [])} "
                  f"neg={s.get('boolean_negative', False)}")
        return

    if args.draft:
        draft_all(typed, by_id, limit=args.limit, model=args.model)

    if args.emit:
        cache = _load_draft_cache()
        missing = [s for s in typed if _cache_key(s) not in cache]
        if missing:
            print(f"!! {len(missing)} slots lack drafts — run --draft first",
                  flush=True)
            sys.exit(1)
        for slot in typed:
            slot["draft"] = cache[_cache_key(slot)]
        samples = build_v2_samples(typed)

        # freshness: every question must be new compared to v1;
        # Medium/Hard signatures must be new too (Easy links may repeat)
        v1_sigs, v1_questions, _ = _v1_signatures()
        for s in samples:
            sig = (s["difficulty"],
                   tuple(sorted(s["gold_seed_concepts"])),
                   tuple(sorted(s["gold_child_concepts"])))
            if s["difficulty"] != "Easy":
                assert sig not in v1_sigs, f"v1 signature reused: {sig}"
            assert _norm(s["question"]) not in v1_questions, \
                f"v1 question reused: {s['question'][:60]}"

        if args.repair:
            samples = repair(samples, typed, by_id, args.repair,
                            model=args.model)

        errors = validate_v2(samples) + [
            e for s in samples for e in _surface_errors(s, by_id)
        ]
        if errors:
            print(f"VALIDATION FAILED — {len(errors)} error(s):", flush=True)
            for e in errors[:60]:
                print(f"  - {e}", flush=True)
            if len(errors) > 60:
                print(f"  ... and {len(errors)-60} more", flush=True)
            emit(samples)   # artifacts for inspection
            sys.exit(1)
        emit(samples)
        print("OK — eval_dataset validated + emitted", flush=True)


if __name__ == "__main__":
    main()

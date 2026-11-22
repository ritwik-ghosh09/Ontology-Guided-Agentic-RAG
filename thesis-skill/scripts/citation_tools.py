#!/usr/bin/env python3
"""Citation discovery and verification for the thesis (citation-workflow.md §2).

Subcommands:
  discover  claim-driven search: OpenAlex semantic search (meaning, not words)
            for each phrasing, one keyword search, and citation chasing around
            a seed paper (works citing it, works it cites)
  lookup    known item: CrossRef search by title (+ author, year); every hit
            whose title matches is listed, so reprints and editions show up
  verify    one DOI: CrossRef record (type, venue, editors, place, pages),
            OpenAlex record (abstract, other versions, retraction flag)
  bibtex    BibTeX from the publisher (doi.org), DBLP, ACL Anthology or arXiv

Privacy (user, 2026-11-06): requests carry a neutral User-Agent and nothing
else; no e-mail, no mailto, no API key, no IP header (X-Forwarded-For etc.).
A service that refuses requests without contact data is skipped.
Only the Python standard library is used.
"""
import argparse, json, re, sys, time, urllib.error, urllib.parse, urllib.request

HEADERS = {"User-Agent": "thesis-citation-check/2.0"}
assert "@" not in json.dumps(HEADERS)  # no contact data in any request
OA = "https://api.openalex.org"
SEL = "id,display_name,publication_year,doi,cited_by_count,type"


def get(url, accept=None, raw=False, tries=3):
    headers = dict(HEADERS, **({"Accept": accept} if accept else {}))
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as r:
                body = r.read().decode("utf-8", "replace")
            time.sleep(1.1)  # OpenAlex semantic search: 1 request per second
            return body if raw else json.loads(body)
        except urllib.error.HTTPError as e:
            if e.code in (400, 404):
                return None
            time.sleep(3 * (i + 1))
        except Exception:
            time.sleep(3 * (i + 1))
    return None


def oa(path, **params):
    return get(f"{OA}{path}?{urllib.parse.urlencode(params)}") or {}


def norm(s):
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def abstract_of(work):
    inv = work.get("abstract_inverted_index") or {}
    return " ".join(w for _, w in sorted((p, w) for w, ps in inv.items() for p in ps))


def cmd_discover(a):
    hits = {}

    def add(res, tag):
        for rank, w in enumerate(res.get("results", []), 1):
            h = hits.setdefault(w["id"], dict(title=w["display_name"], year=w["publication_year"],
                                              doi=w.get("doi"), cites=w["cited_by_count"],
                                              type=w.get("type"), via=[]))
            h["via"].append(f"{tag}#{rank}")

    for i, claim in enumerate(a.claim, 1):
        add(oa("/works", **{"search.semantic": claim[:2000], "per-page": a.top, "select": SEL}), f"sem{i}")
    if a.keywords:
        add(oa("/works", search=a.keywords, **{"per-page": a.top, "select": SEL}), "kw")
    if a.seed_doi:
        seed = oa(f"/works/doi:{a.seed_doi}", select="id,display_name,referenced_works")
        wid = seed.get("id", "").rsplit("/", 1)[-1]
        if wid:
            add(oa("/works", filter=f"cites:{wid}", sort="cited_by_count:desc",
                   **{"per-page": a.top, "select": SEL}), "citing")
            refs = [r.rsplit("/", 1)[-1] for r in seed.get("referenced_works", [])][:100]
            for k in range(0, len(refs), 50):
                add(oa("/works", filter="openalex_id:" + "|".join(refs[k:k + 50]),
                       sort="cited_by_count:desc", **{"per-page": a.top, "select": SEL}), "cited")
    ranked = sorted(hits.values(), key=lambda h: (-len(h["via"]), -h["cites"]))
    if a.json:
        json.dump(ranked, open(a.json, "w"), indent=1, ensure_ascii=False)
    for h in ranked[:a.show]:
        print(f"{len(h['via'])}x {h['year']} {h['cites']:>6} | {h['title'][:90]} | "
              f"{','.join(h['via'])} | {h['doi']}")


def cmd_lookup(a):
    q = " ".join(x for x in (a.title, a.author) if x)
    params = {"rows": 10, "query.bibliographic": q}
    if a.year:
        params["filter"] = f"from-pub-date:{a.year},until-pub-date:{a.year}"
    res = get("https://api.crossref.org/works?" + urllib.parse.urlencode(params)) or {}
    want = norm(a.title)
    found = 0
    for it in res.get("message", {}).get("items", []):
        title = (it.get("title") or [""])[0]
        if want[:40] not in norm(title):
            continue
        found += 1
        year = (it.get("issued", {}).get("date-parts") or [[None]])[0][0]
        print(f"{it['DOI']} | {year} | {it.get('type')} | {(it.get('container-title') or [''])[0]} | {title}")
    if not found:
        print("no CrossRef hit with a matching title; try OpenAlex: "
              f"{OA}/works?search={urllib.parse.quote(a.title)}")


def cmd_verify(a):
    doi = a.doi.lower().removeprefix("https://doi.org/")
    cr = (get(f"https://api.crossref.org/works/{urllib.parse.quote(doi)}") or {}).get("message")
    if cr:
        ev = cr.get("event") or {}
        print("CrossRef :", cr.get("type"), "|", (cr.get("container-title") or [""])[0], "|",
              (cr.get("issued", {}).get("date-parts") or [[None]])[0])
        print("  editors:", [f"{e.get('family')}, {e.get('given')}" for e in cr.get("editor", [])] or "none",
              "| place:", cr.get("publisher-location"), "| event:", ev.get("name"), ev.get("location"),
              "| pages:", cr.get("page"), "| volume:", cr.get("volume"))
    else:
        print("CrossRef : no record")
    w = oa(f"/works/doi:{doi}")
    if w:
        locs = [(l.get("source") or {}).get("display_name") for l in w.get("locations", [])]
        print("OpenAlex :", w.get("display_name"), "|", w.get("publication_year"), "| retracted:",
              w.get("is_retracted"), "| versions:", [x for x in locs if x])
        print("abstract :", abstract_of(w) or "(none)")
    else:
        print("OpenAlex : no record")
    print("exists in", sum(bool(x) for x in (cr, w)), "of 2 indexes")


def cmd_bibtex(a):
    if a.doi:
        doi = a.doi.lower().removeprefix("https://doi.org/")
        src, bib = "doi.org", get(f"https://doi.org/{urllib.parse.quote(doi)}",
                                  accept="application/x-bibtex", raw=True)
    elif a.dblp:
        src, bib = "DBLP", get(f"https://dblp.org/rec/{a.dblp}.bib", raw=True)
    elif a.acl:
        src, bib = "ACL Anthology", get(f"https://aclanthology.org/{a.acl}.bib", raw=True)
    elif a.openreview:
        note = (get(f"https://api2.openreview.net/notes?id={a.openreview}") or {}).get("notes") or [{}]
        bib = ((note[0].get("content") or {}).get("_bibtex") or {}).get("value")
        src = "OpenReview"
    else:
        src, bib = "arXiv", get(f"https://arxiv.org/bibtex/{a.arxiv}", raw=True)
    if not bib or bib.lstrip().lower().startswith(("<!doctype", "<html")):
        sys.exit(f"{src}: no BibTeX (refused, bot check or not found); take the next source "
                 "in citation-workflow.md §2 step 5 or copy the export from the page by hand")
    print(bib.strip())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="cmd", required=True)
    d = s.add_parser("discover")
    d.add_argument("--claim", action="append", required=True,
                   help="the cited sentence as a general statement; repeat for a second phrasing")
    d.add_argument("--keywords", help="one keyword query as the lexical complement")
    d.add_argument("--seed-doi", help="a paper already known to fit: chase its citations")
    d.add_argument("--top", type=int, default=10, help="results per query")
    d.add_argument("--show", type=int, default=15)
    d.add_argument("--json", help="write all hits to this file")
    l = s.add_parser("lookup")
    l.add_argument("--title", required=True)
    l.add_argument("--author")
    l.add_argument("--year", type=int)
    v = s.add_parser("verify")
    v.add_argument("doi")
    b = s.add_parser("bibtex")
    g = b.add_mutually_exclusive_group(required=True)
    g.add_argument("--doi")
    g.add_argument("--dblp", help="DBLP key, e.g. conf/iclr/HeGC23")
    g.add_argument("--acl", help="ACL Anthology id, e.g. 2020.emnlp-main.733")
    g.add_argument("--openreview", help="OpenReview forum id, e.g. HkuGJ3kCb")
    g.add_argument("--arxiv", help="arXiv id (last resort)")
    a = p.parse_args()
    {"discover": cmd_discover, "lookup": cmd_lookup, "verify": cmd_verify, "bibtex": cmd_bibtex}[a.cmd](a)


if __name__ == "__main__":
    main()

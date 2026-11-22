"""Question-aligned ontology gold for the v6 sets (Ontology v3.3).

The v6 builder took ``gold_seed_concepts`` / ``gold_child_concepts`` from the
gold files' own cluster membership (main: ``Onto.ontology_gold``;
diagnostic: the slot's ontology path, drawn from the same membership).
Every corpus file sits in exactly one v3.3 parent (and at most one child),
a whole-document label. Where that label does not describe what a hop asks
about (e.g. Treitschke's *Deutsche Geschichte* under comparative-biology,
the Gartenlaube under horticulture), the gold concept is replaced by the
v3.3 concept a reader of the question would look in. Rule per evidence hop:

- keep the file's own parent (and child) when it fits the hop's topic;
- else take the v3.3 parent / child whose definition matches the hop;
- a child the hop does not clearly fit is left out (parent only);
  diagnostic Easy items stay parent-only, as built.

Claude-judged (claude-opus-5-5, 2026-10-19). The file-membership gold is
kept in ``gold_*_concepts_membership`` (what the hard Layer-2 prior filter
can reach); ``gold_files_outside_seeds`` lists gold files no gold seed
contains. Derived fields are recomputed against v3.3 exactly as the builder
computes them: ``gold_evidence_relations`` (HAS_SUBTHEME + v3.3 links
between seeds), ``ontology_path_kind``, ``decade_filter_survives``,
``author_filter_survives``. ``gold_files`` / ``gold_chunk_ids`` are checked
against the per-hop decomposition.

    .venv/bin/python eval/align_main_v6_concepts.py
"""

from __future__ import annotations

import csv
import itertools
import json
import sys
from pathlib import Path
from types import SimpleNamespace

EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVAL_DIR.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(EVAL_DIR))

ONTO_DIR = REPO_ROOT / "visualization/concept_pipeline/out"
NODES_JSON = ONTO_DIR / "v3_nodes.json"              # v3.3, as generate_dataset_v6
CAUSAL_JSON = ONTO_DIR / "v3_4/causal_edges.json"    # v3.3 links (18)
SETS = ("main", "diagnostic")

# id -> (seeds, children), one entry per hop in decomposition order;
# items not listed keep their built gold (it fits the question).
ALIGNED: dict[str, tuple[list[str], list[str]]] = {
    # ---------------------------------------------------------------- main
    # hop 2 (1743 critique of Hans Sachs' verse) is German poetics
    "main-F-3b1609ac": (
        ["metallurgy-and-technical-processes",
         "discourse-on-german-language-and-poetics"],
        ["metallurgy-and-technical-processes__0_evolution-of-iron-and-steel-production",
         "discourse-on-german-language-and-poetics__4_theory-of-german-verse-and-poetic-genres"]),
    # both hops judge Fichte's philosophy (v3.3: no children)
    "main-B-3d4fd445": (["systematic-philosophy"], []),
    # Sulzer's Theorie der schönen Künste = doctrine of aesthetics
    "main-B-5610cfcf": (
        ["theory-of-the-beautiful-in-art", "regional-historical-accounts"],
        ["theory-of-the-beautiful-in-art__1_doctrine-of-aesthetics",
         "regional-historical-accounts__1_regional-history"]),
    # both hops are about Kant's work
    "main-B-5fc59833": (["systematic-philosophy"], []),
    # Humboldt on Galilei's Jupiter moons: celestial observation
    "main-B-9c680558": (
        ["moral-and-religious-instruction", "earth-and-cosmos"],
        ["earth-and-cosmos__0_celestial-mechanics-and-observation"]),
    # Treitschke judging Schiller's Glocke: literature and national identity
    "main-B-ce0de7e6": (
        ["discourse-on-german-language-and-poetics",
         "regional-historical-accounts"],
        ["discourse-on-german-language-and-poetics__1_german-cultural-identity",
         "regional-historical-accounts__0_regional-newspaper-edition"]),
    # Lisbon news is not Spanish affairs; Humboldt's seismic speed is earth science
    "main-B-d0870efc": (
        ["periodical-survey-of-events", "earth-and-cosmos"],
        ["earth-and-cosmos__1_earth-sciences"]),
    # the Gartenlaube hop is about Gottsched's literary patronage, not gardens
    "main-K-05f8700d": (
        ["discourse-on-german-language-and-poetics"],
        ["discourse-on-german-language-and-poetics__4_theory-of-german-verse-and-poetic-genres"]),
    # Theatrum Europaeum chronicle; Stein on Grotius = theory of the state
    "main-K-1aae81d2": (
        ["political-and-military-chronicle", "history-of-law"],
        ["political-and-military-chronicle__1_european-military-and-diplomatic-chronicle",
         "history-of-law__3_science-of-state-and-constitution"]),
    # Calvin in Ranke: religious history; Niviandts: religious controversy
    "main-K-342989b0": (
        ["church-state-relations", "christian-theology"],
        ["church-state-relations__0_religious-history",
         "christian-theology__3_religious-controversy"]),
    # the Augsburger Allgemeine is a daily periodical, not an annual compendium
    "main-K-6a96d86d": (
        ["regional-historical-accounts", "periodical-survey-of-events"],
        ["regional-historical-accounts__1_regional-history",
         "periodical-survey-of-events__2_comprehensive-news-periodical"]),
    # Heeren's European state system: European political/military affairs
    "main-Z-8049635d": (
        ["regional-historical-accounts"],
        ["regional-historical-accounts__1_regional-history",
         "regional-historical-accounts__2_european-political-and-military-affairs"]),
    # Theatrum Europaeum hop gets its chronicle child
    "main-Z-ac510de8": (
        ["christian-theology", "church-state-relations",
         "political-and-military-chronicle"],
        ["christian-theology__1_lutheran-theology",
         "church-state-relations__1_imperial-governance",
         "political-and-military-chronicle__1_european-military-and-diplomatic-chronicle"]),
    # Linné's botany (1741); Carus and Haeckel on zoological systematics
    "main-Z-c9d986f9": (
        ["horticulture-and-agriculture", "comparative-biology"],
        ["horticulture-and-agriculture__0_plant-science",
         "comparative-biology__1_systematic-description"]),
    # the Salzburg monument hop is a travelogue, not municipal affairs
    "main-Z-f843d78c": (
        ["domestic-economy", "physical-sciences", "travel-narrative"],
        ["travel-narrative__2_reflective-travelogue"]),
    # a 1712 newspaper on the Northern War is not revolution reporting
    "main-T-0c84678c": (
        ["history-of-law", "periodical-event-documentation"],
        ["history-of-law__2_law-of-nations"]),
    # Karl playing Haydn in Jean Paul's Titan: the arts, not state and war
    "main-T-287bc945": (
        ["municipal-journalism-record", "theater-and-society"],
        ["municipal-journalism-record__0_municipal-newspaper-contents",
         "theater-and-society__0_artistic-identity"]),
    # the Kulturkampf is a church-state conflict, not the Turnbewegung
    "main-T-3d29e53c": (
        ["municipal-journalism-record", "church-state-relations"],
        ["municipal-journalism-record__0_municipal-newspaper-contents"]),
    # a review of Voltaire's Charles XII is no princely-guidance text
    "main-T-41da60d4": (
        ["news-digest", "regional-historical-accounts"],
        ["regional-historical-accounts__1_regional-history"]),
    # Newton on planetary attraction is celestial mechanics
    "main-T-5a281fb0": (
        ["earth-and-cosmos", "technical-handbooks"],
        ["earth-and-cosmos__0_celestial-mechanics-and-observation",
         "technical-handbooks__0_applied-mechanics"]),
    # Burckhardt's Cicerone and Heinse's art critique are art theory
    "main-T-5ec66e6c": (
        ["theory-of-the-beautiful-in-art"],
        ["theory-of-the-beautiful-in-art__0_art-historical-studies",
         "theory-of-the-beautiful-in-art__1_doctrine-of-aesthetics"]),
    # Bismarck's memoirs are a life narrative, not a local newspaper
    "main-T-b355288a": (
        ["history-of-law", "life-narrative"],
        ["history-of-law__4_history-of-german-law",
         "life-narrative__1_experiential-autobiography"]),
    "main-T-d19e3417": (
        ["political-newspaper", "life-narrative"],
        ["political-newspaper__1_democratic-political-newspaper",
         "life-narrative__1_experiential-autobiography"]),
    # Herbart on students, Fichte, Wartburgfest: university affairs;
    # Treitschke on Prussian measures: German Confederation politics
    "main-U-21320e18": (
        ["education-and-governance", "state-affairs-compilation"],
        ["education-and-governance__0_university-governance-and-pedagogy",
         "state-affairs-compilation__2_confederation-political-struggles"]),
    # ---------------------------------------------------------- diagnostic
    # Scheuchzer's natural history (1706) is no newspaper compilation
    "diagnostic-B-0a2da41b": (["earth-and-cosmos", "economic-history"], []),
    # Krüger's comet heat and Kant's planetary motion: celestial mechanics
    "diagnostic-B-4e436c73": (
        ["earth-and-cosmos"],
        ["earth-and-cosmos__0_celestial-mechanics-and-observation"]),
    # Wolff's lebendige Kraft is mechanics, not fortification
    "diagnostic-Z-9fade4ca": (
        ["technical-handbooks"], ["technical-handbooks__0_applied-mechanics"]),
}

EXTRA = ["gold_seed_concepts_membership", "gold_child_concepts_membership",
         "gold_files_outside_seeds", "concept_alignment"]
DERIVED = ["gold_evidence_relations", "ontology_path_kind",
           "decade_filter_survives", "author_filter_survives"]


def _load_onto():
    d = json.loads(NODES_JSON.read_text(encoding="utf-8"))
    by_id = {n["concept_id"]: n for n in d["nodes"]}
    parents = [k for k, n in by_id.items() if n.get("granularity") != "child"]
    file_parent, file_child = {}, {}
    for k, n in by_id.items():
        tgt = file_child if n.get("granularity") == "child" else file_parent
        for fp in n.get("member_filepaths") or []:
            tgt[fp] = k
    edges = json.loads(CAUSAL_JSON.read_text(encoding="utf-8"))["edges"]
    links = {(e["source"], e["target"]): e["relation"] for e in edges}
    snap = SimpleNamespace(
        nodes={k: {**n, "granularity": n.get("granularity") or "parent"}
               for k, n in by_id.items()},
        parents=parents)
    return by_id, file_parent, file_child, links, snap


def _relations(seeds, children, by_id, links):
    """HAS_SUBTHEME per gold child, then the links between gold seeds — the
    builder's order (main: per file; diagnostic: the slot path)."""
    rels = []
    for c in children:
        p = by_id[c]["parent_concept"]
        rels.append(f"{p}-HAS_SUBTHEME->{c}")
    for a, b in itertools.permutations(seeds, 2):
        if (a, b) in links:
            rels.append(f"{a}-{links[(a, b)]}->{b}")
    return rels


def _path_kind(set_, difficulty, seeds, children, links):
    if set_ == "diagnostic":     # builder: by slot difficulty
        if len(seeds) == 1:
            return "same-family"
        return ("causal-link" if any((a, b) in links for a, b in
                                     itertools.permutations(seeds, 2))
                else "cross-family")
    if len(seeds) == 1:
        return "same-child" if len(children) == 1 else "same-family"
    if any((a, b) in links for a, b in itertools.permutations(seeds, 2)):
        return "causal-link"
    return "cross-family"


def _survives(snap, r, seeds, children):
    from filter_replay_v6 import replay_item

    names = [n for n in r["person_names"].split("|") if n]
    rp = replay_item(snap, {**r, "gold_seed_concepts": "|".join(seeds),
                            "gold_child_concepts": "|".join(children)}, names)
    dec = (str(all(rp["seed_decade_ok"].values())
               and all(rp["child_decade_ok"].values())).lower()
           if rp["decades"] else "")
    auth = (str(all(rp["seed_author_ok"].values())
                and all(rp["child_author_ok"].values())).lower()
            if names else "")
    return dec, auth


def align(set_: str, onto) -> list[str]:
    by_id, file_parent, file_child, links, snap = onto
    csv_path = EVAL_DIR / f"eval_{set_}_v6.csv"
    jsonl_path = EVAL_DIR / f"eval_{set_}_v6.jsonl"
    with csv_path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    jl = {json.loads(l)["id"]: json.loads(l)
          for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()}
    for f in EXTRA:
        if f not in fields:
            fields.insert(fields.index("gold_files"), f)

    log = []
    for r in rows:
        files = [f for f in r["gold_files"].split("|") if f]
        chunks = [c for c in r["gold_chunk_ids"].split("|") if c]
        steps = [s for s in json.loads(r["decomposition"]) if s.get("file")]
        step_files = list(dict.fromkeys(s["file"] for s in steps))
        step_chunks = list(dict.fromkeys(c for s in steps for c in s["chunk_ids"]))
        assert step_files == files, (r["id"], step_files, files)
        assert set(step_chunks) == set(chunks), (r["id"], step_chunks, chunks)
        assert all(f in file_parent for f in files), r["id"]

        r["gold_seed_concepts_membership"] = "|".join(
            dict.fromkeys(file_parent[f] for f in files))
        r["gold_child_concepts_membership"] = "|".join(
            dict.fromkeys(file_child[f] for f in files if f in file_child))
        if r["id"] in ALIGNED:
            seeds, children = ALIGNED[r["id"]]
            r["concept_alignment"] = "question-aligned"
        else:
            seeds = [s for s in r["gold_seed_concepts"].split("|") if s]
            children = [c for c in r["gold_child_concepts"].split("|") if c]
            r["concept_alignment"] = "built-gold-fits"
        for c in seeds + children:
            assert c in by_id, (r["id"], c)
        for c in children:
            assert by_id[c]["parent_concept"] in seeds, (r["id"], c)
        r["gold_files_outside_seeds"] = "|".join(
            f for f in files if file_parent[f] not in seeds)

        new = {"gold_seed_concepts": "|".join(seeds),
               "gold_child_concepts": "|".join(children),
               "gold_evidence_relations": "|".join(
                   _relations(seeds, children, by_id, links)),
               "ontology_path_kind": _path_kind(set_, r["difficulty"], seeds,
                                                children, links)}
        new["decade_filter_survives"], new["author_filter_survives"] = \
            _survives(snap, r, seeds, children)
        if r["id"] not in ALIGNED:
            # built gold kept: the recomputation must reproduce the builder
            drift = {k: (r[k], v) for k, v in new.items()
                     if k != "gold_evidence_relations" and r[k] != v}
            if set(r["gold_evidence_relations"].split("|")) != set(
                    new["gold_evidence_relations"].split("|")):
                drift["gold_evidence_relations"] = (
                    r["gold_evidence_relations"], new["gold_evidence_relations"])
            if drift:
                log.append(f"{r['id']}: kept built fields, recompute differs {drift}")
            continue
        for k, v in new.items():
            if r[k] != v:
                log.append(f"{r['id']}: {k}: {r[k]!r} -> {v!r}")
            r[k] = v

    for r in rows:
        j = jl[r["id"]]
        for k in EXTRA + ["gold_seed_concepts", "gold_child_concepts"] + DERIVED:
            j[k] = r[k]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    jsonl_path.write_text(
        "".join(json.dumps(jl[r["id"]], ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8")
    n_al = sum(r["id"] in ALIGNED for r in rows)
    n_out = sum(bool(r["gold_files_outside_seeds"]) for r in rows)
    log.append(f"[{set_}] {n_al}/{len(rows)} items question-aligned; "
               f"{n_out} with gold files outside the gold seeds")
    return log


def main() -> None:
    onto = _load_onto()
    for s in SETS:
        for line in align(s, onto):
            print(line)


if __name__ == "__main__":
    main()

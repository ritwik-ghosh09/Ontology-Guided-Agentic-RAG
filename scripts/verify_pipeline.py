"""Part F verification — Ingestion-and-Retrieval.md manual checks, scripted.

Run:  python scripts/verify_pipeline.py
Checks Qdrant collections/counts/indexes, Neo4j v3 graph shape, the join-key
convention (payload.ID == cache filepath == member_filepaths), and a
deterministic PPR smoke walk (both weighting regimes per B.5/F.2), plus the
v3.3 (2026-10-09) query-driven weights, the local reranker and the batched
Tier-2 scoring, and (2026-10-10) the per-child Stage-5 file selection and
the hard Layer-2 prior filter. v4 (2026-10-18): the default verifies the
Ontology_v4 instance (v4.3: Claude-judged links + RELATES_TO), the graph
retrieval reads; ``ONTOLOGY_GRAPH=v3`` verifies DTA-Corpus against the
frozen v3.3 link set. ``ONTOLOGY_GRAPH=v2`` (2026-10-25, Enhanced-Ontology.md
§14) verifies the flat ablation arm: the local out/v2 snapshot through the
live walk and agent code, with no Neo4j checks.
"""

from __future__ import annotations

import json
import os
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from dotenv import load_dotenv

load_dotenv(REPO_ROOT / ".env")

CHECKS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = ""):
    CHECKS.append((name, bool(ok), detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f" — {detail}" if detail else ""))


# v4 (2026-10-18, Ontology_v4.md §11): by default the separate Aura instance
# "Ontology_v4" (NEO4J_URI2) is verified, the graph retrieval reads;
# ONTOLOGY_GRAPH=v3 verifies DTA-Corpus (NEO4J_URI), whose links are the v3.3
# set frozen in out/v3_4/.
ONTOLOGY_GRAPH = os.getenv("ONTOLOGY_GRAPH", "v4").lower()
PIPE_OUT = REPO_ROOT / "visualization/concept_pipeline/out"
LINKS_ARTIFACT = {"v4": PIPE_OUT / "causal_edges.json",
                  "v2": PIPE_OUT / "v2/causal_edges.json"}.get(
                      ONTOLOGY_GRAPH, PIPE_OUT / "v3_4/causal_edges.json")
# v4.2: the Ontology_v4 nodes = v3.4 nodes + the children of the 7 formerly
# childless parents (complete_children.py)
V4_NODES_ARTIFACT = PIPE_OUT / "v4_nodes.json"


def _neo4j_session_args():
    """(driver, database) of the graph under verification."""
    from neo4j import GraphDatabase

    from visualization.concept_pipeline.common import load_neo4j_config

    cfg = load_neo4j_config("v4" if ONTOLOGY_GRAPH == "v4" else "v3")
    return (GraphDatabase.driver(cfg.uri, auth=(cfg.user, cfg.password)),
            cfg.database)


def verify_qdrant():
    from qdrant_client import QdrantClient

    c = QdrantClient(
        url=os.getenv("QDRANT_URL"), api_key=os.getenv("QDRANT_API_KEY"),
        timeout=120,
    )
    n_files = sum(1 for _ in (REPO_ROOT / "dta_corpus").rglob("*.md"))
    import re as _re

    n_chunks = 0
    for p in (REPO_ROOT / "dta_corpus").rglob("*.md"):
        try:
            n_chunks += len(
                _re.findall(r"^### ", p.read_text(errors="replace"), flags=_re.M)
            )
        except OSError:
            pass

    for name, expected in [
        ("descriptions", n_files), ("chunks", n_chunks),
        ("metatheme_concepts", 243),
    ]:
        info = c.get_collection(name)
        check(
            f"qdrant:{name} count",
            info.points_count == expected,
            f"{info.points_count}/{expected}",
        )

    d = c.get_collection("descriptions")
    check(
        "qdrant:descriptions dense-only",
        list((d.config.params.vectors or {}).keys()) == ["dense"]
        and not (d.config.params.sparse_vectors or {}),
    )
    ch = c.get_collection("chunks")
    check(
        "qdrant:chunks dense+bm42",
        list((ch.config.params.vectors or {}).keys()) == ["dense"]
        and list((ch.config.params.sparse_vectors or {}).keys()) == ["bm42"],
    )
    check(
        "qdrant:chunks INT8 quantized",
        ch.config.quantization_config is not None,
    )
    # metatheme_concepts: heterogeneous ``dense`` + homogeneous German
    # ``dense_de`` on every point, ``definition_de`` on every node that has
    # an English definition (242/243)
    mt = c.get_collection("metatheme_concepts")
    check(
        "qdrant:metatheme_concepts dense+dense_de",
        sorted((mt.config.params.vectors or {}).keys()) == ["dense", "dense_de"],
    )
    n_de_vec = n_de_def = 0
    offset = None
    while True:
        pts, offset = c.scroll(
            "metatheme_concepts", limit=256, offset=offset,
            with_vectors=["dense_de"], with_payload=["definition_de"],
        )
        for p in pts:
            n_de_vec += bool((p.vector or {}).get("dense_de"))
            n_de_def += bool(p.payload.get("definition_de"))
        if not offset:
            break
    check("qdrant:metatheme_concepts dense_de on all points",
          n_de_vec == 243, f"{n_de_vec}/243")
    check("qdrant:metatheme_concepts definition_de payload",
          n_de_def >= 242, f"{n_de_def}/242")
    # payload indexes
    for coll, fields in [
        ("descriptions", ["ID", "Category", "Topics", "Year"]),
        ("chunks", ["ID", "Category", "Topics", "Year"]),
        ("metatheme_concepts", ["concept_id", "granularity"]),
    ]:
        schema = c.get_collection(coll).payload_schema
        check(
            f"qdrant:{coll} payload indexes",
            all(f in schema for f in fields),
            ",".join(sorted(schema.keys())),
        )


def verify_neo4j():
    drv, db = _neo4j_session_args()
    if ONTOLOGY_GRAPH == "v4":
        try:
            _verify_neo4j_v4(drv, db)
        finally:
            drv.close()
        return
    with drv.session(database=db) as s:
        n_nodes = s.run("MATCH (m:MetaTheme) RETURN count(m) AS n").single()["n"]
        parents = s.run(
            "MATCH (m:MetaTheme) WHERE m.granularity IS NULL RETURN count(m) AS n"
        ).single()["n"]
        children = s.run(
            "MATCH (m:MetaTheme {granularity:'child'}) RETURN count(m) AS n"
        ).single()["n"]
        check("neo4j:243 nodes", n_nodes == 243, str(n_nodes))
        check("neo4j:66 parents + 177 children",
              parents == 66 and children == 177,
              f"{parents}+{children}")
        rels = s.run(
            "MATCH ()-[r]->() RETURN type(r) AS t, count(r) AS n ORDER BY t"
        ).data()
        rel_map = {r["t"]: r["n"] for r in rels}
        causal_art = json.loads(
            LINKS_ARTIFACT.read_text(encoding="utf-8"))["edges"]
        check(
            f"neo4j:edge families (HAS_SUBTHEME 177 + causal "
            f"{len(causal_art)} = v3_4/causal_edges.json)",
            rel_map.get("HAS_SUBTHEME") == 177
            and sum(v for k, v in rel_map.items() if k != "HAS_SUBTHEME")
            == len(causal_art),
            str(rel_map),
        )
        # v3.3 (2026-10-09): no presentation-order rule any more (the score
        # is the judges' alone; support_ab/support_ba stay as audit fields).
        # Two-judge consensus: every link was gated by BOTH chosen judges,
        # each at agreement >= the gate
        from visualization.concept_pipeline import causal_edges as ce
        gate = ce.AGREEMENT_GATE
        judges = [ce.judge_tag(m) for m in ce.consensus_judges()]
        not_consensus = s.run(
            "MATCH ()-[r]->() WHERE r.agreement_score IS NOT NULL "
            "AND NOT (coalesce(r.judges, []) = $judges "
            "AND size(coalesce(r.judge_agreements, [])) = size($judges) "
            "AND ALL(a IN r.judge_agreements WHERE a >= $gate)) "
            "RETURN count(r) AS n", judges=judges, gate=gate
        ).single()["n"]
        check(f"neo4j:every causal edge gated by both judges "
              f"({' + '.join(judges)}, each ≥ {gate})",
              not_consensus == 0, f"{not_consensus} not agreed")
        # 2026-10-04: decade-timeline properties on every causal link
        no_timeline = s.run(
            "MATCH ()-[r]->() WHERE r.agreement_score IS NOT NULL "
            "AND NOT (r.shared_decades IS NOT NULL "
            "AND r.co_peak_decades IS NOT NULL "
            "AND r.decade_overlap >= 0 AND r.decade_overlap <= 1 "
            "AND ALL(d IN r.co_peak_decades WHERE d IN r.shared_decades)) "
            "RETURN count(r) AS n"
        ).single()["n"]
        check("neo4j:causal links carry the decade timeline "
              "(shared / co-peak decades, overlap in [0,1])",
              no_timeline == 0, f"{no_timeline} missing")
        # edge direction + quality gates
        wrong_dir = s.run(
            "MATCH (p:MetaTheme {granularity:'child'})-[r:HAS_SUBTHEME]->() "
            "RETURN count(r) AS n"
        ).single()["n"]
        check("neo4j:HAS_SUBTHEME always parent→child", wrong_dir == 0)
        low_agree = s.run(
            "MATCH ()-[r]->() WHERE r.agreement_score IS NOT NULL "
            "AND r.agreement_score < $gate RETURN count(r) AS n", gate=gate
        ).single()["n"]
        check(f"neo4j:causal agreement ≥ {gate}", low_agree == 0)
        vetoed = s.run(
            "MATCH ()-[r]->() WHERE r.temporal_check = 'vetoed' "
            "RETURN count(r) AS n"
        ).single()["n"]
        check("neo4j:no vetoed edges loaded", vetoed == 0)
        # child membership ⊆ parent
        bad_subset = s.run(
            "MATCH (p:MetaTheme)-[:HAS_SUBTHEME]->(c:MetaTheme) "
            "WHERE NOT ALL(f IN c.member_filepaths WHERE f IN p.member_filepaths) "
            "RETURN count(*) AS n"
        ).single()["n"]
        check("neo4j:child member_filepaths ⊆ parent", bad_subset == 0)
        # colors on every node
        uncolored = s.run(
            "MATCH (m:MetaTheme) WHERE m.theme_color IS NULL "
            "RETURN count(m) AS n"
        ).single()["n"]
        check("neo4j:theme_color on all nodes", uncolored == 0)
    drv.close()


def _verify_neo4j_v4(drv, db):
    """Ontology_v4 instance (Ontology_v4.md §11): nodes = out/v4_nodes.json
    (v3.4 nodes + the v4.2 children), links = out/causal_edges.json
    (Claude-judged causal + parent-only RELATES_TO)."""
    from visualization.concept_pipeline import complete_children as cc
    from visualization.concept_pipeline import parent_links as pl

    links = json.loads(LINKS_ARTIFACT.read_text(encoding="utf-8"))["edges"]
    art = json.loads(V4_NODES_ARTIFACT.read_text("utf-8"))["nodes"]
    art_children = {n["concept_id"] for n in art
                    if n.get("granularity") == "child"}
    n_art_par = len(art) - len(art_children)
    with drv.session(database=db) as s:
        def one(q, **kw):
            return s.run(q, **kw).single()[0]

        n_par = one("MATCH (m:MetaTheme) WHERE m.granularity IS NULL "
                    "RETURN count(m)")
        graph_children = {r["c"] for r in s.run(
            "MATCH (m:MetaTheme {granularity:'child'}) RETURN m.concept_id "
            "AS c")}
        check(f"v4:{len(art)} nodes = {n_art_par} parents + "
              f"{len(art_children)} children (v4_nodes.json)",
              n_par == n_art_par and graph_children == art_children,
              f"{n_par}+{len(graph_children)}")
        rel_map = {r["t"]: r["n"] for r in s.run(
            "MATCH ()-[r]->() RETURN type(r) AS t, count(r) AS n")}
        expect = {"HAS_SUBTHEME": len(art_children)}
        for e in links:
            expect[e["relation"]] = expect.get(e["relation"], 0) + 1
        check(f"v4:edge families = HAS_SUBTHEME {len(art_children)} + "
              "causal_edges.json",
              rel_map == expect, f"{rel_map} vs {expect}")
        allowed = set(pl.CAUSAL_RELATIONS) | {pl.RELATED, "HAS_SUBTHEME"}
        check("v4:relation types ⊆ causal 4 ∪ {RELATES_TO} ∪ {HAS_SUBTHEME}",
              set(rel_map) <= allowed, str(sorted(rel_map)))
        check("v4:RELATES_TO joins parents only",
              one("MATCH (a)-[:RELATES_TO]-(b) WHERE a.granularity = 'child' "
                  "OR b.granularity = 'child' RETURN count(*)") == 0)
        # v4.1: every link points from the earlier to the later parent
        # (timeline median of the decade histogram), RELATES_TO included,
        # one link per pair, and the kept RELATES_TO pass the strict gates
        nodes = {n["concept_id"]: n for n in art
                 if n.get("granularity") != "child"}
        graph_links = s.run(
            "MATCH (a)-[r]->(b) WHERE type(r) <> 'HAS_SUBTHEME' RETURN "
            "a.concept_id AS a, b.concept_id AS b, type(r) AS t, "
            "r.symmetric AS sym, r.timeline_directed AS td").data()
        against = [f"{x['a']}->{x['b']}" for x in graph_links
                   if pl.timeline_order(nodes[x["a"]], nodes[x["b"]])[0]
                   ["concept_id"] != x["a"]]
        check("v4.1:every link points from the earlier to the later parent "
              "(timeline median)", not against, ", ".join(against[:5]))
        check("v4.1:links timeline-directed, RELATES_TO not symmetric, one "
              "link per pair",
              all(x["td"] is True and not x["sym"] for x in graph_links)
              and len({frozenset((x["a"], x["b"])) for x in graph_links})
              == len(graph_links))
        df = pl.topic_df(list(nodes.values()))
        failing = [f"{x['a']}->{x['b']}" for x in graph_links
                   if x["t"] == pl.RELATED and not all(
                       (g := pl.strict_gate(nodes[x["a"]], nodes[x["b"]], df))
                       [k] for k in ("gate_categories", "gate_topics"))]
        check(f"v4.1:RELATES_TO pass the strict gates (categories ≥ "
              f"{pl.GATE_CATEGORY_MIN}, ≥ {pl.GATE_SPECIFIC_TOPICS_MIN} "
              f"specific topic)", not failing, ", ".join(failing[:5]))
        check("v4:every link judged by Claude with rationale, verdict, basis "
              "and HDBSCAN evidence",
              one("MATCH ()-[r]->() WHERE type(r) <> 'HAS_SUBTHEME' AND ("
                  "r.judged_by IS NULL OR r.rationale IS NULL OR "
                  "r.review_verdict IS NULL OR r.basis IS NULL OR "
                  "r.hdbscan_runs IS NULL) RETURN count(r)") == 0)
        # v4.3: agreement_score graded by the evidence inside the band of
        # Claude's tier: band low + (high − low) · strength_evidence
        scored = s.run(
            "MATCH ()-[r]->() WHERE type(r) <> 'HAS_SUBTHEME' RETURN "
            "r.agreement_score AS a, r.edge_strength AS tier, "
            "r.strength_evidence AS e, r.evidence_geometry AS g, "
            "r.evidence_categories AS c, r.evidence_topics AS t, "
            "type(r) AS rel").data()
        off = [x for x in scored
               if x["e"] is None or x["tier"] not in pl.STRENGTH_BAND
               or abs(x["a"] - (pl.STRENGTH_BAND[x["tier"]][0] + (
                   pl.STRENGTH_BAND[x["tier"]][1]
                   - pl.STRENGTH_BAND[x["tier"]][0]) * x["e"])) > 1e-3
               or abs(x["e"] - ((x["g"] + x["c"] + x["t"]) / 3
                                if x["rel"] == pl.RELATED else x["g"])) > 1e-3]
        check("v4.3:agreement_score graded inside its tier band by the "
              "evidence (RELATES_TO (G+C+T)/3, causal G)",
              not off and len({x["a"] for x in scored}) > 2,
              f"{len(scored) - len(off)}/{len(scored)}; "
              f"{len({x['a'] for x in scored})} distinct scores")
        lo_strong = min((x["a"] for x in scored if x["tier"] == "strong"),
                        default=1)
        hi_std = max((x["a"] for x in scored if x["tier"] == "standard"),
                     default=0)
        check("v4.3:every strong link scores ≥ every standard link",
              lo_strong >= hi_std, f"{lo_strong:.3f} ≥ {hi_std:.3f}")
        check("v4:links carry the decade timeline",
              one("MATCH ()-[r]->() WHERE type(r) <> 'HAS_SUBTHEME' AND NOT ("
                  "r.shared_decades IS NOT NULL AND r.decade_overlap >= 0 AND "
                  "r.decade_overlap <= 1) RETURN count(r)") == 0)
        degree = {r["p"]: r["d"] for r in s.run(
            "MATCH (p:MetaTheme)-[:RELATES_TO]-() RETURN p.concept_id AS p, "
            "count(*) AS d")}
        check(f"v4:≤ {pl.MAX_RELATED_PER_PARENT} RELATES_TO per parent",
              max(degree.values(), default=0) <= pl.MAX_RELATED_PER_PARENT,
              f"max {max(degree.values(), default=0)}")
        check("v4:HAS_SUBTHEME always parent→child",
              one("MATCH (p:MetaTheme {granularity:'child'})-[r:HAS_SUBTHEME]"
                  "->() RETURN count(r)") == 0)
        check("v4:child member_filepaths ⊆ parent",
              one("MATCH (p:MetaTheme)-[:HAS_SUBTHEME]->(c:MetaTheme) WHERE "
                  "NOT ALL(f IN c.member_filepaths WHERE f IN "
                  "p.member_filepaths) RETURN count(*)") == 0)
        check("v4:theme_color on all nodes, persons on all parents",
              one("MATCH (m:MetaTheme) WHERE m.theme_color IS NULL "
                  "RETURN count(m)") == 0
              and one("MATCH (m:MetaTheme) WHERE m.granularity IS NULL AND "
                      "m.persons IS NULL RETURN count(m)") == 0)
        check("v4:definition_de on every node with a definition",
              one("MATCH (m:MetaTheme) WHERE m.definition <> '' AND "
                  "m.definition_de IS NULL RETURN count(m)") == 0)
        # v4.2 (Ontology_v4.md §17): no parent without a sub-theme
        check("v4.2:every parent has a HAS_SUBTHEME child",
              one("MATCH (p:MetaTheme) WHERE p.granularity IS NULL AND NOT "
                  "(p)-[:HAS_SUBTHEME]->() RETURN count(p)") == 0)
        check("v4.2:sibling children share no member file",
              one("MATCH (p)-[:HAS_SUBTHEME]->(a), (p)-[:HAS_SUBTHEME]->(b) "
                  "WHERE a.concept_id < b.concept_id AND ANY(f IN "
                  "a.member_filepaths WHERE f IN b.member_filepaths) "
                  "RETURN count(*)") == 0)
        new = s.run(
            "MATCH (p:MetaTheme)-[:HAS_SUBTHEME]->(c:MetaTheme) WHERE "
            "c.pipeline_version = $v RETURN p.child_mesh_status AS st, "
            "c.label_model AS lm, c.status AS status, c.split_basis AS b, "
            "c.review_rationale AS r, c.member_count AS n, "
            "c.nli_entailment_rate AS nli, c.definition_de_source AS dds",
            v=cc.PIPELINE_VERSION).data()
        check("v4.2:new children Claude-labelled, NLI-gated, with split basis "
              f"and rationale, ≥ {cc.CHILD_MIN_MEMBERS} members, under "
              f"{cc.CHILD_MESH_STATUS} parents",
              len(new) == sum(1 for n in art if n.get("pipeline_version")
                              == cc.PIPELINE_VERSION) and all(
                  x["st"] == cc.CHILD_MESH_STATUS and x["lm"] == cc.JUDGE
                  and x["dds"] == cc.JUDGE and x["b"] in cc.BASES and x["r"]
                  and x["n"] >= cc.CHILD_MIN_MEMBERS
                  and (x["status"] == "accepted") == (x["nli"] >= 0.8)
                  for x in new),
              f"{len(new)} new, statuses "
              f"{dict(Counter(x['status'] for x in new))}")
    # v4.1: all links are timeline-directed, so the whole link graph (causal
    # and RELATES_TO) must be acyclic; a v4.0 artifact checks causal only
    timeline = all(e.get("timeline_directed") for e in links)
    adj: dict[str, set[str]] = {}
    for e in links:
        if timeline or e["relation"] in pl.CAUSAL_RELATIONS:
            adj.setdefault(e["source"], set()).add(e["target"])

    def cyclic(u, stack, done):
        stack.add(u)
        for v in adj.get(u, ()):
            if v in stack or (v not in done and cyclic(v, stack, done)):
                return True
        stack.discard(u)
        done.add(u)
        return False

    done: set[str] = set()
    check("v4:link graph is acyclic" + (" (all links)" if timeline
                                         else " (causal subset)"),
          not any(cyclic(u, set(), done) for u in list(adj) if u not in done))
    report = json.loads((PIPE_OUT / pl.REPORT_ARTIFACT).read_text("utf-8"))
    index = json.loads((PIPE_OUT / pl.REVIEW_DIR / "index.json").read_text("utf-8"))
    check("v4:every reviewed pair has Claude's verdict",
          report["n_reviewed"] == index["n_pairs"],
          f"{report['n_reviewed']}/{index['n_pairs']}")
    if report.get("strict_round"):
        sr = report["strict_round"]
        check("v4.1:every round-1 link re-judged in the strict round",
              sr["kept"] + sr["dropped"] == sr["n_round1_links"]
              and sr["kept"] == len(links),
              f"{sr['kept']} kept + {sr['dropped']} dropped of "
              f"{sr['n_round1_links']}")


def verify_join_key():
    """payload.ID must be byte-identical to the cache filepath on both stores."""
    from qdrant_client import QdrantClient

    c = QdrantClient(
        url=os.getenv("QDRANT_URL"), api_key=os.getenv("QDRANT_API_KEY"),
        timeout=120,
    )
    pts = c.scroll(
        collection_name="descriptions", limit=5, with_payload=["ID"]
    )[0]
    ids = [p.payload["ID"] for p in pts]
    check(
        "join:payload.ID is repo-root-relative (no leading slash)",
        all(i.startswith("dta_corpus/") for i in ids), ids[0],
    )
    drv, _db = _neo4j_session_args()
    with drv.session(database=_db) as s:
        found = s.run(
            "UNWIND $ids AS id MATCH (m:MetaTheme) "
            "WHERE id IN m.member_filepaths RETURN count(m) AS n",
            ids=ids,
        ).single()["n"]
    drv.close()
    check(
        "join:sampled payload.ID values exist in member_filepaths",
        found > 0, f"{found}/{len(ids)} concepts contain them",
    )


def verify_ppr():
    """Local PPR walk (B.5): both weighting regimes, and the hierarchy
    weights must actually change the result."""
    from agents.graph_walk import GraphStore, GraphWalker

    store = GraphStore()
    snap = store.snapshot()
    walker = GraphWalker(store)
    seeds = snap.parents[:2]
    # regime 1: neutral hierarchy weights
    w1 = walker.run(seeds, child_cosine={}, reflected_children=[])
    check(
        "ppr:non-degenerate (neutral weights)",
        len(w1.node_mass) > 2 and max(w1.node_mass.values()) > 0,
        f"method={w1.method}, {len(w1.node_mass)} nodes, "
        f"files={len(w1.file_scores)}",
    )
    # regime 2: cosine hierarchy weights + analytic reflection boost —
    # a parent with BOTH causal out-edges and >= 2 children, so the
    # sibling split and the causal/children balance are both exercised
    parent = next(
        p for p in snap.parents
        if len(snap.children_of.get(p, [])) >= 2 and snap.causal_out.get(p)
    )
    kids = snap.children_of[parent]
    child_cos = {ch: 0.9 * 0.8 ** i for i, ch in enumerate(kids)}
    w2 = walker.run(
        [parent], child_cosine=child_cos,
        reflected_children=list(child_cos)[:2],
    )
    boosted_ok = all(
        w2.node_mass.get(c, 0) > 0 for c in list(child_cos)[:2]
    )
    check("ppr:non-degenerate (cosine weights + γ boost)", boosted_ok)
    # the walk must actually USE the hierarchy weights: same seed, with vs
    # without child cosines → different child masses, ordered by cosine
    from agents.graph_walk import DAMPING, HIERARCHY_WEIGHT_MODE

    # the v3.3 formulas below hold for causal + hierarchy edges; v4
    # RELATES_TO (2-cycles) is switched off here and checked in
    # verify_relates_to
    off = {"related_mode": "off"}
    with_w = walker.ppr([parent], child_cos, **off)
    without_w = walker.ppr([parent], {}, **off)
    check(
        "ppr:hierarchy weights change child masses",
        any(abs(with_w.get(c, 0) - without_w.get(c, 0)) > 1e-9
            for c in child_cos),
        f"with={[round(with_w.get(c, 0), 5) for c in child_cos]} "
        f"without={[round(without_w.get(c, 0), 5) for c in child_cos]}",
    )
    ranked = sorted(child_cos, key=lambda c: -with_w.get(c, 0))
    check(
        "ppr:higher query-child cosine → more child mass",
        ranked == sorted(child_cos, key=lambda c: -child_cos[c]),
        f"by mass={ranked}",
    )
    a_, b_ = kids[0], kids[1]
    check(
        "ppr:sibling mass ratio = weight ratio",
        abs(with_w[a_] / with_w[b_] - child_cos[a_] / child_cos[b_]) < 1e-9,
        f"mass ratio={with_w[a_] / with_w[b_]:.6f} "
        f"weight ratio={child_cos[a_] / child_cos[b_]:.6f}",
    )
    from agents.graph_walk import CAUSAL_EDGE_UNIT, CAUSAL_WEIGHT_MODE

    causal = snap.causal_out[parent]
    n = len(kids)
    # pre-v3.3 walk (share + sibling_relative) = the GDS PageRank formula:
    # d·(1−d)·w_c / Σ out-weights, the children keeping their neutral total
    old_w = walker.ppr([parent], child_cos, causal_mode="share",
                       hierarchy_mode="sibling_relative", **off)
    old_wo = walker.ppr([parent], {}, causal_mode="share",
                        hierarchy_mode="sibling_relative", **off)
    non_child = [c for c in set(old_w) | set(old_wo) if c not in snap.parent_of]
    check(
        "ppr:sibling_relative child weights leave every parent's mass unchanged",
        all(abs(old_w.get(c, 0) - old_wo.get(c, 0)) < 1e-12 for c in non_child),
        f"{len(non_child)} parent nodes compared",
    )
    w_first = n * child_cos[kids[0]] / sum(child_cos.values())
    total = sum(w for _, _, w, _ in causal) + n
    expect = DAMPING * (1 - DAMPING) * w_first / total
    check(
        "ppr:pre-v3.3 walk (share, sibling_relative) matches the GDS formula",
        abs(old_w.get(kids[0], 0) - expect) < 1e-12,
        f"got={old_w.get(kids[0], 0):.6g} expected={expect:.6g}",
    )
    # v3.3 default: raw child weights + agreement-scaled damping. One hop:
    # child = d·(1−d)·w_c / W ; causal target = d·(1−d)·agreement·unit / W,
    # W = Σ child weights + Σ causal units
    if HIERARCHY_WEIGHT_MODE == "raw" and CAUSAL_WEIGHT_MODE == "damping":
        W = sum(child_cos.values()) + CAUSAL_EDGE_UNIT * len(causal)
        exp_child = DAMPING * (1 - DAMPING) * child_cos[kids[0]] / W
        check(
            "ppr:one-hop child mass = d(1−d)·w_c/W (raw weights)",
            abs(with_w.get(kids[0], 0) - exp_child) < 1e-12,
            f"got={with_w.get(kids[0], 0):.6g} expected={exp_child:.6g}",
        )
        tgt, _rel, agree, _e = causal[0]
        second = {t2 for t, *_ in causal for t2, *_ in snap.causal_out.get(t, [])}
        if tgt not in second:
            exp_c = DAMPING * (1 - DAMPING) * agree * CAUSAL_EDGE_UNIT / W
            check(
                "ppr:one-hop causal mass = d(1−d)·agreement·unit/W "
                "(agreement scales the damping)",
                abs(with_w.get(tgt, 0) - exp_c) < 1e-12,
                f"{tgt}: got={with_w.get(tgt, 0):.6g} expected={exp_c:.6g} "
                f"(agreement {agree})",
            )
        full = walker.ppr([parent], child_cos, **off)
        check(
            "ppr:a less certain link passes less mass (damping < share walk)",
            full.get(tgt, 0) <= walker.ppr([parent], child_cos,
                                           causal_mode="share",
                                           **off).get(tgt, 1e9)
            or agree >= 1.0,
            f"agreement {agree}",
        )
    # the walk is local — nothing may be written to the stored graph
    drv, _db = _neo4j_session_args()
    with drv.session(database=_db) as s:
        residue = s.run(
            "MATCH ()-[r]->() WHERE r.query_weight IS NOT NULL "
            "RETURN count(r) AS n"
        ).single()["n"]
    drv.close()
    check("ppr:no query_weight properties on the stored graph", residue == 0)


def verify_stage5():
    """Stage-5 Reflector file selection (B.5, 2026-10-10): reader, the
    per-child shortlist, one call per kept child over that shortlist (each
    file with its walk score + probe hits since 2026-10-18), at most 6
    picks (2 until 2026-10-18) that become the lane's files, per-child
    fallback —
    offline (stub Reflector / LLM)."""
    import threading
    from types import SimpleNamespace

    from agents.graph_retriever_agent import (
        FILE_PROBE_SLOTS, FILE_SCORE_SLOTS, GraphRetrieverAgent,
    )
    from agents.reflector_agent import FILE_SELECT_MAX, ReflectorAgent

    # 1) the Description reader extracts the corpus Definition section
    sample = next(
        (REPO_ROOT / "dta_corpus").rglob("*.md")
    )
    rel = sample.relative_to(REPO_ROOT).as_posix()
    desc = GraphRetrieverAgent._read_description(rel)
    check(
        "stage5:description reader extracts ## Description",
        bool(desc) and "###" not in desc,
        f"{rel}: {desc[:60]}…",
    )

    # 2) shortlist: top 5 by walk score + top 5 OTHER files by probe hits
    fps = [f"_v/f{k}.md" for k in range(14)]
    fs = {fp: 0.01 * (14 - k) for k, fp in enumerate(fps)}   # f0 best
    hits = {"_v/f1.md": 9, "_v/f13.md": 1, "_v/f12.md": 2, "_v/f11.md": 3,
            "_v/f10.md": 4, "_v/f9.md": 5, "_v/f8.md": 6, "_v/f7.md": 2}
    short = GraphRetrieverAgent._file_shortlist(fps, fs, hits)
    check("stage5:shortlist = top 5 walk score + top 5 other probe hits",
          FILE_SCORE_SLOTS == 5 and FILE_PROBE_SLOTS == 5
          and short == ["_v/f0.md", "_v/f1.md", "_v/f2.md", "_v/f3.md",
                        "_v/f4.md", "_v/f8.md", "_v/f9.md", "_v/f10.md",
                        "_v/f11.md", "_v/f7.md"]
          and GraphRetrieverAgent._file_shortlist(fps, fs, None)
          == fps[:5]
          and GraphRetrieverAgent._file_shortlist(fps[:3], fs, hits)
          == fps[:3],
          str(short))

    # 3) one Reflector call per kept child over its shortlist, path order,
    #    with walk score + probe hits; picks kept (≤ 6), the rest dropped,
    #    failed child → its 6 best-walk-score shortlisted files
    calls, lock = [], threading.Lock()

    class _Ref:
        def select_child_files(self, q, child, files):
            with lock:
                calls.append((child["concept"], files))
            if child["concept"] == "C3":
                return None                      # failed call → fallback
            return [{"filepath": files[-1]["filepath"], "reason": "r",
                     "rank": 1},
                    {"filepath": files[0]["filepath"], "reason": "r",
                     "rank": 2}]

    c3 = [f"_v/e{k}.md" for k in range(8)]
    snap = SimpleNamespace(nodes={
        "c1": {"concept": "C1", "member_filepaths": ["_v/c.md", "_v/a.md",
                                                     "_v/b.md"]},
        "c2": {"concept": "C2", "member_filepaths": ["_v/c.md", "_v/d.md"]},
        "c3": {"concept": "C3", "member_filepaths": c3},
    })
    agent = GraphRetrieverAgent.__new__(GraphRetrieverAgent)
    agent.reflector = _Ref()
    wscore = {fp: 0.1 * k for k, fp in enumerate(c3)} | {
        "_v/a.md": 0.2, "_v/b.md": 0.3, "_v/c.md": 0.5, "_v/d.md": 0.1}
    sel, method = agent.select_files("Q?", ["c1", "c2", "c3"], snap, wscore,
                                     {"_v/e0.md": 2})
    by_child = {c: [f["filepath"] for f in files] for c, files in calls}
    c3_short = sorted(["_v/e7.md", "_v/e6.md", "_v/e5.md", "_v/e4.md",
                       "_v/e3.md", "_v/e0.md"])
    cards = {f["filepath"]: f for _, files in calls for f in files}
    check("stage5:one call per child over its shortlist, path order, "
          "each file with its walk score + probe hits",
          sorted(by_child) == ["C1", "C2", "C3"]
          and by_child["C1"] == ["_v/a.md", "_v/b.md", "_v/c.md"]
          and by_child["C3"] == c3_short
          and all(set(f) <= {"filepath", "title", "author", "year",
                             "category", "description", "walk_score",
                             "probe_hits"}
                  for _, files in calls for f in files)
          and cards["_v/c.md"]["walk_score"] == 0.5
          and cards["_v/e0.md"]["probe_hits"] == 2
          and cards["_v/e7.md"]["probe_hits"] == 0,
          str({c: len(f) for c, f in by_child.items()}))
    picked = {fp for fp, s in sel.items() if s["selected"]}
    check("stage5:≤ 6 picks per child, unpicked dropped, failed child → "
          "top-6 walk score",
          FILE_SELECT_MAX == 6
          and picked == {"_v/a.md", "_v/c.md", "_v/d.md", "_v/e7.md",
                         "_v/e6.md", "_v/e5.md", "_v/e4.md", "_v/e3.md",
                         "_v/e0.md"}
          and sel["_v/b.md"]["selected"] is False
          and sel["_v/c.md"]["child"] == "c1"
          and "_v/e1.md" not in sel
          and method == "reflector+walk_score",
          f"{sorted(picked)} {method}")
    fs2 = {"_v/a.md": 0.2, "_v/c.md": 0.5, "_v/d.md": 0.1}
    check("stage5:lane files = picks ordered by walk score",
          GraphRetrieverAgent._order_selected(
              {k: sel[k] for k in fs2} | {"_v/b.md": sel["_v/b.md"]}, fs2)
          == ["_v/c.md", "_v/a.md", "_v/d.md"])

    # 4) the Reflector call: numbered list, picks mapped by number,
    #    out-of-range / duplicate numbers ignored, capped at 2
    seen = []

    class _Stub:
        def structured(self, model, system, user, schema, **kw):
            seen.append((system, user))
            return schema(selected=[{"file": n, "reason": "r"}
                                    for n in (3, 9, 3, 1, 2)])

    ref = ReflectorAgent.__new__(ReflectorAgent)
    ref.llm, ref._model_override, ref.model, ref.temperature = (
        _Stub(), "stub", "stub", 0.1)
    files = [{"filepath": f"f{k}.md", "title": f"T{k}",
              "description": f"D{k}", "walk_score": 0.01 * k,
              "probe_hits": k - 1} for k in range(1, 5)]
    picks = ref.select_child_files("Q?", {"concept": "C"}, files)
    n_listed = sum(1 for l in seen[0][1].splitlines() if l.startswith("["))
    check("stage5:Reflector maps picks by number, dedups, caps at "
          "FILE_SELECT_MAX",
          len(seen) == 1 and n_listed == 4
          and [p["filepath"] for p in picks] == ["f3.md", "f1.md", "f2.md"],
          str(picks))
    check("stage5:prompt asks for relevance + facet coverage, at most 6, "
          "and shows every file's walk score + probe hits",
          "relevance" in seen[0][0] and "facet coverage" in seen[0][0]
          and "AT MOST 6" in seen[0][0]
          and "Walk score: 0.03 | Probe hits: 2" in seen[0][1]
          and seen[0][1].count("Walk score:") == 4,
          seen[0][1][:200])

    # 5) probe pins (PROBE_PIN_TOP, 2026-11-09): the probe's top chunks'
    #    gated sub-themes in probe-rank order, and their files
    psnap = SimpleNamespace(file_to_nodes={
        "_v/p1.md": ["k1", "parent"], "_v/p2.md": ["k2"],
        "_v/p3.md": ["k9"], "_v/p4.md": ["k4"]})
    pins, pin_files = GraphRetrieverAgent._probe_pins(
        psnap, {"_v/p2.md#5": 1, "_v/p1.md#0": 2, "_v/p3.md#1": 3,
                "_v/p4.md#2": 4},
        {"k1": 1, "k2": 3, "k4": 1}, 3)     # k9 failed the probe's gates
    check("stage5:probe pins = gated sub-themes + files of the top-3 chunks",
          pins == ["k2", "k1"] and pin_files == {"_v/p1.md", "_v/p2.md"},
          f"{pins} {sorted(pin_files)}")
    # a pinned member file joins the shortlist and is picked after the
    # Reflector's picks, also when the Reflector picks nothing
    calls.clear()

    class _RefNone:
        def select_child_files(self, q, child, files):
            calls.append([f["filepath"] for f in files])
            return []

    agent.reflector = _RefNone()
    many = [f"_v/m{k:02d}.md" for k in range(14)]
    snap_p = SimpleNamespace(nodes={"k": {"concept": "K",
                                          "member_filepaths": many}})
    sel, _ = agent.select_files("Q?", ["k"], snap_p,
                                {fp: 1.0 - k / 20 for k, fp in enumerate(many)},
                                None, pinned_files={"_v/m13.md"})
    check("stage5:pinned file shortlisted + picked (source probe_pin)",
          "_v/m13.md" in calls[0]
          and [fp for fp, s in sel.items() if s["selected"]] == ["_v/m13.md"]
          and sel["_v/m13.md"]["source"] == "probe_pin",
          str({fp: s["source"] for fp, s in sel.items() if s["selected"]}))


def verify_prior_filter():
    """Layer 2 searches only the prior files (2026-10-10): no relaxation
    when the filtered search returns < top_k hits; the C-RAG retry keeps
    the prior — stub Layer2Retriever, no network."""
    import inspect

    from agents.orchestrator import AgenticPipeline
    from agents.vector_retriever_agent import VectorRetrieverAgent
    from retrieval.layer2_retriever import ChunkHit

    calls = []

    class _L2:
        def retrieve(self, q, top_k=20, query_filter=None, **kw):
            calls.append(query_filter)
            return [ChunkHit(id="p1.md", chunk_index=k, text_chunk="t",
                             title="T", author=None, year=None,
                             category="", topics=[], score=1.0 - k / 10)
                    for k in range(3)]

    va = VectorRetrieverAgent.__new__(VectorRetrieverAgent)
    va.layer2 = _L2()
    hits = va.layer2_chunks("Q?", prior_files=["p1.md", "p2.md"],
                            prior_weights={"p1.md": 1.0}, top_k=20)
    ids = (calls[0].must[0].match.any if calls and calls[0] else None)
    check("prior:3 < 20 hits kept, filter never relaxed",
          len(calls) == 1 and ids == ["p1.md", "p2.md"] and len(hits) == 3,
          f"calls={len(calls)} hits={len(hits)}")
    src = inspect.getsource(AgenticPipeline)
    run_todo_src = inspect.getsource(AgenticPipeline.run_todo)
    check("prior:one prior-filtered Layer-2 call per TODO, no re-trigger",
          "prior_files=[]" not in src
          and run_todo_src.count("layer2_chunks(") == 1
          and "prior_files=prior_files" in run_todo_src
          and "retrigger" not in src)


def verify_decade_filter():
    """Step-0 deterministic decade filter (B.4): extraction, intersect
    semantics, mass zeroing — fully offline (regex only, no LLM)."""
    from agents.graph_retriever_agent import (
        GraphRetrieverAgent, _decades_intersect, extract_decades,
    )

    # 1) explicit year → decade bucket; "um ±5" widens into neighbors
    r = extract_decades("Zensur für die politische Presse um 1848")
    check(
        "decades:explicit year → bucket 1840 (+neighbors for 'um')",
        r is not None and 1840 in r["decades"]
        and r["source"] == "explicit_years",
        str(r),
    )
    # 2) no explicit period → no filter (recall-safe)
    r_none = extract_decades("Welche Rolle spielte die Zensur für die Presse?")
    check("decades:no period → None (no filtering)", r_none is None)
    # 3) named period (Vormärz) → decade range
    r_per = extract_decades("Zensur im Vormärz")
    check(
        "decades:period word → decade range",
        r_per is not None and 1810 in r_per["decades"]
        and 1840 in r_per["decades"] and r_per["source"] == "period_word",
        str(r_per),
    )
    # 4) decade suffix ("1840er")
    r_dec = extract_decades("Romane der 1840er Jahre")
    check(
        "decades:suffix '1840er' → [1840]",
        r_dec is not None and r_dec["decades"] == [1840]
        and r_dec["source"] == "decade_suffix",
    )
    # 4b) ranges, open ranges, centuries, unions (2026-10-11): the whole
    #     period is read, never just the decade of one year
    from agents.graph_retriever_agent import (
        AFTER_YEAR_WINDOW, CORPUS_FIRST_YEAR,
    )

    def span(a: int, b: int) -> list[int]:
        return list(range(a, b + 1, 10))

    first = CORPUS_FIRST_YEAR // 10 * 10
    cases = {
        "closed ranges": [
            ("von 1800 bis 1900", span(1800, 1900)),
            ("1800-1900", span(1800, 1900)),
            ("zwischen 1800 und 1900", span(1800, 1900)),
            ("zwischen 1789 und 1815", span(1780, 1810)),
            ("1840-70", span(1840, 1870)),
            ("1848/49", [1840]),
            ("von der Romantik bis zum Realismus", span(1790, 1890)),
            ("von 1800 bis zum Ersten Weltkrieg", span(1800, 1910)),
        ],
        "open ranges back to the corpus start": [
            ("bis 1900", span(first, 1900)),
            ("vor 1800", span(first, 1790)),
            ("vor der Märzrevolution", span(first, 1840)),
        ],
        "after-year phrasings: only 8 years ahead": [
            ("seit 1850", [1850]),            # 1850..1858
            ("ab 1850", [1850]),
            ("nach 1850", [1850]),            # 1851..1858
            ("seit 1845", [1840, 1850]),      # 1845..1853
            ("nach 1847", [1840, 1850]),      # 1848..1855
            ("frühestens 1838", [1830, 1840]),
            ("nach der Romantik", [1840, 1850]),            # 1849..1856
            ("seit der Märzrevolution", [1840, 1850]),      # 1848..1857
            ("nach dem Ersten Weltkrieg", [1910, 1920]),    # 1919..1926
        ],
        "centuries": [
            ("im 19. Jahrhundert", span(1800, 1890)),
            ("Ende des 19. Jahrhunderts", span(1860, 1890)),
            ("Mitte des 19. Jh.", span(1830, 1860)),
            ("in der ersten Hälfte des 19. Jahrhunderts", span(1800, 1840)),
            ("im neunzehnten Jahrhundert", span(1800, 1890)),
        ],
        "unions and words": [
            ("von 1840 bis 1870 im Vormärz", span(1810, 1870)),
            ("1848 und 1870", [1840, 1870]),
            ("die 1820er Jahre", [1820]),
            ("die 20er Jahre", [1920]),
        ],
    }
    check("decades:after-year window is 8 years (user: 5–8)",
          AFTER_YEAR_WINDOW == 8)
    for name, rows in cases.items():
        bad = [(t, (extract_decades(t) or {}).get("decades"))
               for t, want in rows
               if (extract_decades(t) or {}).get("decades") != want]
        check(f"decades:{name} → the whole period", not bad, str(bad[:2]))

    # 5) intersect semantics
    check(
        "decades:intersect semantics",
        _decades_intersect([1840, 1850], [1840])
        and not _decades_intersect([1600, 1610], [1840])
        and not _decades_intersect(None, [1840])
        and _decades_intersect([1840], []),
    )
    # 6) post-walk mass zeroing
    class _Snap:
        nodes = {
            "a": {"decades": [1840, 1850]},
            "b": {"decades": [1600, 1610]},
            "c": {},
        }

    masses = {"a": 0.5, "b": 0.3, "c": 0.2}
    zeroed = GraphRetrieverAgent._filter_masses_by_decades(
        _Snap, masses, [1840]
    )
    check(
        "decades:non-matching walk masses zeroed",
        masses == {"a": 0.5, "b": 0.0, "c": 0.0} and zeroed == 2,
        str(masses),
    )


def verify_author_filter():
    """Author filter (additional Tier-1 filter, 2026-09-05): matching
    semantics, recall-safety, mass zeroing — fully offline (no LLM; the
    NAME EXTRACTION itself is the orchestrator's sole authority and is
    exercised only in live mode)."""
    from agents.graph_retriever_agent import (
        GraphRetrieverAgent, _author_matches, _name_core,
    )

    # 1) last-name core extraction (umlauts fold; first names fall back
    #    to the longest token; short cores are unusable)
    check(
        "authors:name core = longest token, umlaut-folded",
        _name_core("Heinrich Heine") == "heine"
        and _name_core("Seume") == "seume"
        and _name_core("Hölderlin") == "hoelderlin"
        and _name_core("Friedrich Schiller") == "schiller"
        and _name_core("Tom") == "",
        "cores: "
        + ",".join(
            _name_core(n) for n in
            ("Heinrich Heine", "Seume", "Hölderlin", "Friedrich Schiller", "Tom")
        ),
    )
    # 2) matching semantics: prefix-tolerant token matching absorbs
    #    prefixes, historic orthography and spelling variants; empty
    #    top_authors stays recall-safe
    check(
        "authors:top_authors token match (prefix/orthography-safe)",
        _author_matches(
            ["Herrn von Hoffmannswaldau", "Christian Weis"],
            ["Hoffmannswaldau"],
        )
        and _author_matches(["Friedrich Hoelderlin"], ["Hölderlin"])
        and _author_matches(["I. G. Seume"], ["Seume"])
        and _author_matches(
            ["Annette Freiin von Droste-Hülshof"], ["Droste-Hülshoff"]
        )
        and not _author_matches(["Theodor Körner"], ["Heine"])
        and not _author_matches(["Goethe"], ["Herder"]),
    )
    # 3) recall safety: no names → everything matches; no authorship →
    #    everything matches (sparse metadata must not drop nodes)
    check(
        "authors:recall-safe on empty filter and empty top_authors",
        _author_matches(["Anyone"], [])
        and _author_matches(None, ["Heine"])
        and _author_matches([], ["Heine"]),
    )
    # 4) post-walk mass zeroing mirrors the decade gate (children match at
    #    node level; parents family-aware through their children)
    class _Snap:
        nodes = {
            "a": {"top_authors": ["Heinrich Heine", "Goethe"]},
            "b": {"top_authors": ["Friedrich Schiller"]},
            # a CHILD with no authorship metadata: recall-safe, mass kept
            "c": {"granularity": "child", "top_authors": []},
            # a PARENT whose family (child "b2") names the query author
            "p": {"granularity": "parent", "top_authors": ["Sonstwer"]},
            "b2": {"granularity": "child", "parent_concept": "p",
                   "top_authors": ["Heinrich Heine"]},
            # a PARENT family without the author → zeroed
            "q": {"granularity": "parent", "top_authors": ["Friedrich Schiller"]},
        }

    masses = {"a": 0.5, "b": 0.3, "c": 0.2, "p": 0.4, "q": 0.1}
    zeroed = GraphRetrieverAgent._filter_masses_by_authors(
        _Snap, masses, ["Heine"]
    )
    check(
        "authors:non-matching walk masses zeroed (empty metadata kept)",
        masses == {"a": 0.5, "b": 0.0, "c": 0.2, "p": 0.4, "q": 0.0}
        and zeroed == 2,
        str(masses),
    )
    # 4b) ontology v3.4 `persons` (Stage C10): a node also matches on the
    #     authors and mentioned persons of its member documents; it only
    #     widens the gate (top_authors still decides first)
    from agents.graph_retriever_agent import _node_author_match

    check(
        "authors:v3.4 persons widen the gate (mentioned persons match)",
        _node_author_match({"top_authors": ["Dannhawern"],
                            "persons": ["Luther", "Dannhawern"]}, ["Martin Luther"])
        and not _node_author_match({"top_authors": ["Dannhawern"]}, ["Martin Luther"])
        and _node_author_match({"top_authors": ["Heinrich Heine"],
                                "persons": []}, ["Heine"])
        and not _node_author_match({"top_authors": ["Schiller"],
                                    "persons": ["Goethe"]}, ["Heine"])
        and _node_author_match({"top_authors": [], "persons": ["Goethe"]},
                               ["Heine"]),   # empty top_authors stays recall-safe
    )
    masses = {"a": 0.5, "b": 0.3}

    class _Snap34:
        nodes = {
            "a": {"granularity": "child", "top_authors": ["Gottsched"],
                  "persons": ["Homer", "Gottsched"]},
            "b": {"granularity": "child", "top_authors": ["Gottsched"],
                  "persons": ["Gottsched"]},
        }

    zeroed = GraphRetrieverAgent._filter_masses_by_authors(
        _Snap34, masses, ["Homer"]
    )
    check(
        "authors:v3.4 persons keep children that mention the person",
        masses == {"a": 0.5, "b": 0.0} and zeroed == 1,
        str(masses),
    )
    # 4c) 2026-11-09: only names some node matches POSITIVELY filter — an
    #     unknown name would pass only the author-less families
    from agents.graph_retriever_agent import _positive_author_names

    class _SnapPos:
        nodes = {
            "news": {"top_authors": [], "persons": []},
            "lit": {"top_authors": ["Samuel Richardson"],
                    "persons": ["Lovelace", "Richardson"]},
            "hist": {"top_authors": ["Leopold Ranke"], "persons": []},
        }

    check(
        "authors:unknown names dropped, author / person matches kept",
        _positive_author_names(_SnapPos, ["Guieysse", "Dupuy de Lome"]) == []
        and _positive_author_names(_SnapPos, ["Lovelace", "Clarissa"])
        == ["Lovelace"]
        and _positive_author_names(_SnapPos, ["Ranke", "Tom"]) == ["Ranke"]
        and _author_matches([], ["Guieysse"]),   # the wildcard it guards
    )
    # 5) orchestrator pass-through: QueryDecomposition carries person_names
    #    and the deterministic fallback NEVER extracts names (LLM-only
    #    extraction, user directive 2026-09-05)
    from agents.orchestrator import AgenticPipeline, QueryDecomposition

    pipe = AgenticPipeline(use_llm_orchestration=False)
    d = pipe.decompose("Welche Reiseskizzen schrieb Heinrich Heine über Italien?")
    check(
        "authors:fallback decomposition extracts NO person names",
        isinstance(d, QueryDecomposition)
        and d.person_names == []
        and bool(d.todos),
        f"person_names={d.person_names}",
    )


def verify_source_todos():
    """Per-source TODOs (ORCH_SOURCE_TODOS, 2026-11-09): the switch adds the
    works / accounts rule and the per-source schema; off, the prompt keeps
    its former wording — offline (stub LLM)."""
    from agents.orchestrator import (
        AgenticPipeline, QueryDecomposition, SourceDecomposition,
    )

    seen = []

    class _Stub:
        strong = "stub"

        def structured(self, model, system, user, schema, **kw):
            seen.append((system, schema))
            return schema(todos=["a", "b"], causal_directions=["none"] * 2)

    out = {}
    for flag in (False, True):
        pipe = AgenticPipeline.__new__(AgenticPipeline)
        pipe.llm, pipe.use_llm_orchestration = _Stub(), True
        pipe.source_todos = flag
        out[flag] = pipe.decompose("Wie stellen A und B das Ereignis dar?")
    (off, s_off), (on, s_on) = seen
    check("todos:switch off → former prompt and schema",
          s_off is QueryDecomposition and "WORKS / ACCOUNTS" not in off
          and "periods, persons, places or works: time periods" in off
          and "A question about ONE event (even" in off)
    check("todos:switch on → one TODO per work / account",
          s_on is SourceDecomposition and "WORKS / ACCOUNTS" in on
          and "periods, persons or places: time periods" in on
          and "ONE event in ONE work" in on
          and out[True].todos == ["a", "b"]
          and "WORK or ACCOUNT" in
          SourceDecomposition.model_json_schema()["properties"]["todos"]
          ["description"])


def verify_todo_dependencies():
    """TODO dependencies (ORCH_TODO_DEPENDENCIES, 2026-11-09): the
    decomposition records which TODO needs another TODO's answer first;
    the reasoning context marks the dependent sub-question and the system
    prompt says to answer the needed one first — offline (stub LLM)."""
    from types import SimpleNamespace

    from agents.orchestrator import (
        AgenticPipeline, BridgeDecomposition, QueryDecomposition,
        SourceBridgeDecomposition, TodoDependency,
    )
    from agents.reasoning_context import DEPENDENCY_RULE, build_reasoning_context

    seen = []

    class _Stub:
        strong = "stub"

        def structured(self, model, system, user, schema, **kw):
            seen.append((system, schema))
            if schema is QueryDecomposition:
                return schema(todos=["a", "b"], causal_directions=["none"] * 2)
            # raw list with a duplicate: "b" twice -> deduped to [a, b, c]
            return schema(
                todos=["a", "b", "b", "c"], causal_directions=["none"] * 4,
                dependencies=[TodoDependency(todo=3, needs=1, bridge="das Epos"),
                              TodoDependency(todo=1, needs=1),     # self
                              TodoDependency(todo=9, needs=1),     # range
                              TodoDependency(todo=4, needs=2, bridge="der Ort"),
                              TodoDependency(todo=2, needs=4)])    # cycle

    out = {}
    for src, dep in ((False, False), (False, True), (True, True)):
        pipe = AgenticPipeline.__new__(AgenticPipeline)
        pipe.llm, pipe.use_llm_orchestration = _Stub(), True
        pipe.source_todos, pipe.todo_dependencies = src, dep
        out[(src, dep)] = pipe.decompose("Welches Epos nennt X, und wie ...?")
    (s_off, k_off), (s_on, k_on), (_s2, k_src) = seen
    check("deps:switch off → former prompt and schema",
          k_off is QueryDecomposition and "DEPENDENCIES" not in s_off)
    res = out[(False, True)]
    check("deps:switch on → rule + schema; renumbered to the deduped TODOs, "
          "self / out-of-range / cyclic entries dropped",
          k_on is BridgeDecomposition and k_src is SourceBridgeDecomposition
          and "DEPENDENCIES" in s_on and res.todos == ["a", "b", "c"]
          and [(d.todo, d.needs, d.bridge) for d in res.dependencies]
          == [(2, 1, "das Epos"), (3, 2, "der Ort")],
          str([(d.todo, d.needs) for d in res.dependencies]))

    snap = SimpleNamespace(nodes={}, file_to_nodes={}, causal_out={})
    chunk = {"id": "x.md", "chunk_index": 0, "text_chunk": "T", "todo_index": 0}
    trs = [{"todo": "Welches Epos?", "graph": {}},
           {"todo": "Wie bewertet Y das Epos?", "graph": {},
            "depends_on": [{"needs": 1, "bridge": "das Epos"}]}]
    card = lambda fp: {"title": "W"}  # noqa: E731
    ctx = build_reasoning_context(trs, [chunk], snap,
                                  excerpt=lambda c: c["text_chunk"],
                                  file_card=card)
    plain = build_reasoning_context(trs[:1], [chunk], snap,
                                    excerpt=lambda c: c["text_chunk"],
                                    file_card=card)
    pipe = AgenticPipeline.__new__(AgenticPipeline)
    sys1, _u = AgenticPipeline._generation_prompts(pipe, "F?", [chunk], None,
                                                   None, ctx)
    sys0, _u = AgenticPipeline._generation_prompts(pipe, "F?", [chunk], None,
                                                   None, plain)
    t = ctx.text
    check("deps:reasoning context marks the dependent sub-question; the "
          "system prompt says to answer the needed one first",
          t.index("Sub-question 2: Wie bewertet Y das Epos?")
          < t.index("Depends on sub-question 1: its answer identifies "
                    "«das Epos»; answer sub-question 1 first.")
          and ctx.dependencies == DEPENDENCY_RULE
          and sys1.index("connected") < sys1.index("Dependent sub-questions:")
          < sys1.index("How to answer:")
          and plain.dependencies == "" and "Dependent sub-questions" not in sys0,
          t)


def verify_l2_root_fixes():
    """Layer-2 root fixes (2026-11-09): summary lane, contextual index and
    the MaxSim length correction — offline (stub Qdrant client)."""
    from types import SimpleNamespace as NS

    import retrieval.layer2_retriever as l2

    check("l2fix:E[max of n] — 0 for one window, rising with n",
          l2.expected_max(1) == 0.0
          and 0.55 < l2.expected_max(2) < 0.6
          and 1.9 < l2.expected_max(24) < 2.0)

    class _Client:
        def __init__(self):
            self.calls = []

        def query_points(self, collection_name, query, using, query_filter,
                         limit, with_payload):
            self.calls.append((collection_name, using, limit))
            pts = {
                "dense": [NS(id="p1", score=0.80, payload={"n_windows": 24}),
                          NS(id="p2", score=0.78, payload={"n_windows": 1}),
                          NS(id="p3", score=0.70, payload={"n_windows": 1})],
                "summary": [NS(id="p3", score=0.9, payload=None),
                            NS(id="p4", score=0.8, payload=None)],
                "bm25": [NS(id="p4", score=9.0, payload=None)],
            }[using]
            return NS(points=pts[:limit])

        def retrieve(self, collection, ids, with_payload, with_vectors):
            return [NS(id=i, payload={"ID": f"{i}.md", "chunk_index": 0})
                    for i in ids]

    def retriever(contextual, summary, sigma):
        r = l2.Layer2Retriever.__new__(l2.Layer2Retriever)
        r.client, r.collection, r.ctx_collection = _Client(), "chunks_raw", "chunks_ctx"
        r.summary_lane, r.contextual, r.sigma = summary, contextual, sigma
        r.bm25_collection = r.dense_collection = (
            "chunks_ctx" if contextual else "chunks_raw")
        r.dense = NS(embed_query=lambda q: [1.0])
        r.sparse = NS(embed_query=lambda q: NS(indices=[1], values=[1.0]))
        return r

    r = retriever(True, True, 0.02)
    hits = r.retrieve("q", top_k=10, prefetch_k=4, rerank=False)
    got = [(h.id, h.dense_rank, h.lexical_rank, h.summary_rank) for h in hits]
    check("l2fix:three lanes fused by RRF; the 24-window chunk falls behind "
          "the one-window chunk it beat by 0.02",
          got == [("p4.md", None, 1, 2), ("p3.md", 3, None, 1),
                  ("p2.md", 1, None, None), ("p1.md", 2, None, None)], str(got))
    check("l2fix:dense + BM25 lanes read chunks_ctx, the length correction "
          "over-fetches, the summary lane reads chunks_ctx",
          sorted(r.client.calls) == sorted([("chunks_ctx", "dense", 6),
                                            ("chunks_ctx", "bm25", 4),
                                            ("chunks_ctx", "summary", 4)]),
          str(r.client.calls))
    r = retriever(False, False, 0.0)
    hits = r.retrieve("q", top_k=10, prefetch_k=4, rerank=False)
    check("l2fix:switches off → the raw lanes of 2026-10-18 (raw MaxSim "
          "order, no summary lane)",
          [h.id for h in hits] == ["p1.md", "p4.md", "p2.md", "p3.md"]
          and sorted(c[:2] for c in r.client.calls)
          == [("chunks_raw", "bm25"), ("chunks_raw", "dense")],
          str([h.id for h in hits]))


def verify_lever_fixes():
    """Deterministic checks for the 2026-09-12 retrieval levers (Fix 1-3):
    fair L2 selection, probe children injection, low-confidence seed trim.
    All offline (no LLM, no Qdrant) — pure logic checks."""
    # ---------- Fix 1: round-robin _best_chunks ---------- #
    from agents.orchestrator import AgenticPipeline

    def chunk(fid, ci, q, s):
        return {"id": fid, "chunk_index": ci, "quality": q, "score": s}

    # single-TODO query: fair select == legacy behavior (sorted, cut 20)
    tr1 = {"chunks": [chunk("a", i, 5 - i, 1.0 - i * 0.01) for i in range(3)]}
    legacy = AgenticPipeline._best_chunks([tr1], fair_select=False)
    fair = AgenticPipeline._best_chunks([tr1], fair_select=True)
    check(
        "fix1: single-TODO fair select degenerates to legacy order",
        [f"{c['id']}#{c['chunk_index']}" for c in legacy]
        == [f"{c['id']}#{c['chunk_index']}" for c in fair],
        f"legacy={[c['id'] for c in legacy]} fair={[c['id'] for c in fair]}",
    )
    # two TODOs: the chunk-rich TODO must not crowd out the small one
    big = {"chunks": [chunk("big", i, 5, 0.9) for i in range(12)]}
    small = {"chunks": [chunk("small", i, 3, 0.8) for i in range(2)]}
    legacy2 = AgenticPipeline._best_chunks([big, small], fair_select=False)
    fair2 = AgenticPipeline._best_chunks([big, small], fair_select=True)
    check(
        "fix1: round-robin keeps both TODOs in the context",
        len({c["id"] for c in fair2}) == 2,
        f"fair ids={sorted({c['id'] for c in fair2})}",
    )
    check(
        "fix1: legacy flood reproduced (regression baseline)",
        len(legacy2) == 14 and len({c["id"] for c in legacy2}) == 2,
        f"legacy n={len(legacy2)}",
    )
    # flood case: 20+20 chunks, fair keeps both; small TODO's chunks present
    b1 = {"chunks": [chunk("f1", i, 5, 0.9) for i in range(20)]}
    b2 = {"chunks": [chunk("f2", i, 4, 0.8) for i in range(20)]}
    fair3 = AgenticPipeline._best_chunks([b1, b2], fair_select=True)
    check(
        "fix1: 2x20 flood split fairly (10/10), cap 20 respected",
        len(fair3) == 20
        and sum(1 for c in fair3 if c["id"] == "f1") == 10
        and sum(1 for c in fair3 if c["id"] == "f2") == 10,
        f"n={len(fair3)} f1={sum(1 for c in fair3 if c['id'] == 'f1')}",
    )
    # dedup: same chunk in two TODOs counted once
    d1 = {"chunks": [chunk("dup", 0, 5, 1.0)]}
    d2 = {"chunks": [chunk("dup", 0, 5, 1.0)]}
    faird = AgenticPipeline._best_chunks([d1, d2], fair_select=True)
    check(
        "fix1: cross-TODO chunk dedup preserved",
        len(faird) == 1,
        f"n={len(faird)}",
    )

    # ---------- Fix 3: consensus trim / consensus order ---------- #
    from agents.reflector_agent import ReflectorAgent

    order = ReflectorAgent._consensus_order(
        ["a", "b", "c"], ["b", "d"], ["e", "a"]
    )
    check(
        "fix3: consensus seeds rank before single-list seeds",
        set(order[:2]) == {"a", "b"}
        and all(c in {"c", "d", "e"} for c in order[2:]),
        f"order={order}",
    )
    trimmed = ReflectorAgent._consensus_trim(
        ["a", "b", "c"], ["a", "b", "c"], ["b"], ["x", "a"]
    )
    check(
        "fix3: low-confidence trim keeps only cross-nominator consensus",
        trimmed == ["a", "b"],
        f"trimmed={trimmed}",
    )
    trimmed_probe = ReflectorAgent._consensus_trim(
        ["x", "a"], ["a", "b"], ["b"], ["x"]
    )
    check(
        "fix3: probe's top suggestion gets no special entry",
        trimmed_probe == ["b"],
        f"trimmed={trimmed_probe}",
    )
    five = ["a", "b", "c", "d", "e"]
    trimmed4 = ReflectorAgent._consensus_trim(["c"], five, five, [])
    check(
        "fix3: consensus trim draws beyond the picks, caps at 4",
        trimmed4 == ["c", "a", "b", "d"],
        f"trimmed={trimmed4}",
    )
    trimmed2 = ReflectorAgent._consensus_trim(
        ["p", "q"], ["p"], ["r"], ["z"]
    )
    check(
        "fix3: no-consensus trim falls back to top-2 of picks",
        trimmed2 == ["p", "q"],
        f"trimmed2={trimmed2}",
    )

    # ---------- reflection pool: 8 by mass + 5 by probe (5 + 3 until ------ #
    # ---------- 2026-11-04), up to 13 > the child-reflection cap of 9 ---- #
    from types import SimpleNamespace as _NS

    from agents.graph_retriever_agent import GraphRetrieverAgent as _GRA
    from agents.reflector_agent import MAX_CHILDREN as _MAX_CHILDREN

    nodes = {f"c{i}": {"granularity": "child", "concept": f"C{i}"}
             for i in range(20)}
    nodes["p0"] = {"granularity": None, "concept": "P0"}
    masses = {f"c{i}": 1.0 - i * 0.05 for i in range(10)} | {"p0": 2.0}
    hits = {"c0": 9, "c9": 2, "c10": 7, "c11": 6, "p0": 4, "c12": 5,
            "c13": 4, "c14": 3, "c15": 1}
    pool = _GRA._reflection_pool(_NS(nodes=nodes), masses, hits)
    check(
        "pool: 8 heaviest children by mass, then 5 most probe-hit others",
        [c["concept_id"] for c in pool]
        == [f"c{i}" for i in range(8)] + ["c10", "c11", "c12", "c13", "c14"]
        and [c["source"] for c in pool] == ["walk"] * 8 + ["chunk_probe"] * 5,
        str([c["concept_id"] for c in pool]),
    )
    check(
        "pool: a full pool exceeds the child-reflection cap (a filter)",
        len(pool) == 13 > _MAX_CHILDREN == 9, f"{len(pool)} vs {_MAX_CHILDREN}",
    )
    check(
        "pool: probe children carry the smallest heaviest-child mass",
        all(abs(c["mass"] - 0.65) < 1e-9 for c in pool[8:]),
        str([round(c["mass"], 3) for c in pool]),
    )
    # 2026-10-18 (user directive): every entry carries its TRUE walk mass
    # and its probe hits — a walked child its hits too — for the prompt
    check(
        "pool: every child carries its true walk mass and its probe hits",
        [c["walk_mass"] for c in pool] == [masses.get(c["concept_id"], 0.0)
                                           for c in pool]
        and [c["probe_hits"] for c in pool] == [9] + [0] * 7 + [7, 6, 5, 4, 3],
        str([(c["concept_id"], c["walk_mass"], c["probe_hits"])
             for c in pool]),
    )
    ss = _GRA._seed_scores(
        _NS(parents=["p0", "p1"], node_to_files={"p0": ["a", "b"],
                                                 "p1": ["c"]}),
        {"p0": 0.7}, {"a": 2, "b": 1, "x": 5})
    check(
        "seed scores: vector score + probe hits = probe chunks in the "
        "parent's member works",
        ss == {"p0": {"vector_score": 0.7, "probe_hits": 3},
               "p1": {"vector_score": None, "probe_hits": 0}},
        str(ss),
    )

    # ---------- Reflector prompts carry definitions, not bare ids ---------- #
    from types import SimpleNamespace

    captured: list[str] = []

    def _fake_structured(model, system, user, schema, **kw):
        captured.append(user)
        return None   # force the deterministic fallback

    refl = ReflectorAgent.__new__(ReflectorAgent)
    refl.llm = SimpleNamespace(structured=_fake_structured, reasoning="m")
    refl._model_override = None
    refl.temperature = 0.1
    concepts = {
        "p1": {"concept": "Press Censorship", "concept_de": "Pressezensur",
               "definition": "DEF-P1 state control of printed news"},
        "p2": {"concept": "Revolution", "concept_de": "Revolution",
               "definition": "DEF-P2 political upheaval"},
        "c1": {"concept": "Censorship Edicts", "concept_de": "Zensuredikte",
               "definition": "DEF-C1 decrees", "parent_concept": "p1"},
    }
    fb_seeds = refl.arbitrate_seeds(
        "Zensur um 1848", [{"concept_id": "p1"}], [{"concept_id": "p2"}],
        probe_nominations=[{"concept_id": "p1"}], concepts=concepts,
        candidate_scores={"p1": {"vector_score": 0.6123, "probe_hits": 4},
                          "p2": {"vector_score": 0.4, "probe_hits": 0}},
    )
    refl.reflect_children(
        "Zensur um 1848",
        [{"concept_id": "c1", "concept": "Censorship Edicts",
          "concept_de": "Zensuredikte", "definition": "DEF-C1 decrees",
          "parent_concept": "p1", "mass": 0.1, "titles": ["T1"]}],
        concepts=concepts,
    )
    check(
        "reflector: seed arbitration shows definitions, ranks, vector score "
        "and probe hits for every candidate",
        len(captured) == 2
        and "DEF-P1" in captured[0] and "DEF-P2" in captured[0]
        and "LLM #1" in captured[0] and "probe #1" in captured[0]
        and "vector score 0.612 | probe hits 4" in captured[0]
        and "vector score 0.400 | probe hits 0" in captured[0],
        captured[0][:300] if captured else "no prompt",
    )
    check(
        "reflector: child reflection shows definition + parent label",
        len(captured) == 2
        and "DEF-C1" in captured[1] and "Press Censorship" in captured[1],
        captured[1][:200] if len(captured) > 1 else "no prompt",
    )
    # 2026-10-18 (user directive): walk mass + probe hits shown for every
    # child; still listed by concept_id
    seen_cr: list[tuple[str, str]] = []
    refl.llm = SimpleNamespace(
        structured=lambda m, system, user, schema, **kw:
        seen_cr.append((system, user)), reasoning="m")
    fb = refl.reflect_children(
        "Zensur um 1848",
        [{"concept_id": "zz", "concept": "Z", "definition": "DEF-Z",
          "mass": 0.123456, "source": "walk", "probe_hits": 0},
         {"concept_id": "aa", "concept": "A", "definition": "DEF-A",
          "mass": 0.0617, "source": "chunk_probe", "probe_hits": 7}],
        concepts=concepts,
    )
    sys_cr, user_cr = seen_cr[0] if seen_cr else ("", "")
    check(
        "reflector: child prompt shows walk mass + probe hits for every "
        "child, concept_id order",
        bool(seen_cr)
        and "walk mass 0.1235 | probe hits 0" in user_cr
        and "walk mass 0.0617 | probe hits 7" in user_cr
        and "WALK MASS" in sys_cr and "PROBE HITS" in sys_cr
        and user_cr.index("- aa |") < user_cr.index("- zz |")
        and fb == ["zz", "aa"],
        user_cr[:300],
    )

    check(
        "reflector: failed-call fallback is consensus-first",
        fb_seeds == ["p1", "p2"],
        f"seeds={fb_seeds}",
    )
    many = [{"concept_id": f"m{i}"} for i in range(10)]
    fb_many = refl.arbitrate_seeds(
        "Zensur um 1848", many,
        [{"concept_id": f"v{i}"} for i in range(10)],
        probe_nominations=[{"concept_id": f"q{i}"} for i in range(10)],
        concepts=concepts,
    )
    check(
        "reflector: failed-call fallback capped at 4 seeds",
        fb_many is not None and len(fb_many) == 4,
        f"seeds={fb_many}",
    )

    # ---------- event-based decomposition fallback ---------- #
    from agents.orchestrator import AgenticPipeline as _AP

    one = _AP._event_todos(
        "Welche Rolle spielten Heine und Börne in der Presse um 1848?"
    )
    two = _AP._event_todos(
        "Was geschah 1848 in Berlin? Wie verlief die Cholera 1831?"
    )
    check(
        "decompose: fallback never splits on years/names/'und'",
        len(one) == 1,
        f"todos={one}",
    )
    check(
        "decompose: fallback splits separately asked questions",
        len(two) == 2,
        f"todos={two}",
    )

    # ---------- Fix 4: boolean polarity helper ---------- #
    import sys as _sys
    _sys.path.insert(0, str(REPO_ROOT / "eval" / "test"))
    from metrics import boolean_polarity

    check(
        "fix4: explicit polarity extraction (de/en)",
        boolean_polarity("Ja. Der Verfasser...") is True
        and boolean_polarity("Nein — laut Titel ...") is False
        and boolean_polarity("Yes, ...") is True
        and boolean_polarity("Die Textstellen zeigen, dass ...") is None,
        "polarity extraction",
    )


def verify_causal_steering():
    """Intent-directed walk, causal-intent cues and the Generator's
    uncitable link hint (2026-10-04)."""
    from agents.graph_walk import GraphStore, GraphWalker
    from agents.orchestrator import AgenticPipeline, causal_direction

    cases = {
        "Was führte zur Revolution von 1848?": "causes",
        "Warum verarmten die schlesischen Weber?": "causes",
        "Welche Voraussetzungen hatte die Massenpresse?": "preconditions",
        "Was machte die Industrialisierung möglich?": "preconditions",
        "Welche Folgen hatte die Zensur für die Presse?": "effects",
        "Welche Rolle spielte die Zensur für die Presse um 1848?": "effects",
        "Wer war Heinrich Heine?": "none",
        "Welche Rolle spielten Frauen in der Literatur?": "none",
    }
    wrong = {q: causal_direction(q) for q, d in cases.items()
             if causal_direction(q) != d}
    check("steer:causal-intent cues (de/en)", not wrong, str(wrong)[:200])

    store = GraphStore()
    snap = store.snapshot()
    walker = GraphWalker(store)
    parents = set(snap.parents)
    incoming: dict[str, list[tuple[str, str]]] = {}
    for src, outs in snap.causal_out.items():
        for tgt, rel, _w, _e in outs:
            incoming.setdefault(tgt, []).append((src, rel))

    def reached(seed, direction):
        # causal steering alone: v4 RELATES_TO switched off (it is walked
        # under none / effects and checked in verify_relates_to)
        m = walker.ppr([seed], direction=direction, related_mode="off")
        return {p for p in m if p in parents and p != seed}

    # a theme with incoming links: forwards it cannot reach its causes,
    # backwards it reaches every one of them
    x = max(incoming, key=lambda t: len(incoming[t]))
    causes = {s for s, _ in incoming[x]}
    fwd, back = reached(x, "none"), reached(x, "causes")
    check("steer:backward walk reaches every linked cause",
          causes <= back and not (causes & fwd),
          f"{x}: causes={sorted(causes)} back={sorted(back)}")
    # preconditions walk only PRECONDITION_OF / ENABLES backwards
    infl = next(((t, s) for t, ins in incoming.items() for s, r in ins
                 if r == "INFLUENCES"
                 and all(r2 == "INFLUENCES" for _, r2 in ins)), None)
    if infl:
        t, s_ = infl
        check("steer:preconditions walk skips INFLUENCES links",
              s_ in reached(t, "causes") and s_ not in reached(t, "preconditions"),
              f"{s_} -INFLUENCES-> {t}")
    seeds = snap.parents[:2]
    check("steer:default walk unchanged (direction None == 'none' == 'effects')",
          walker.ppr(seeds) == walker.ppr(seeds, direction="none")
          == walker.ppr(seeds, direction="effects"))

    # trajectory records only links the walk crossed, in the asked way
    traj = walker._trajectory(snap, [x], walker.ppr([x], direction="causes"),
                              direction="causes")
    crossed = [e for e in traj if e["rel"] != "HAS_SUBTHEME"]
    check("steer:trajectory = crossed causal links (walked backward)",
          {e["source"] for e in crossed} == causes
          and all(e["walked"] == "backward" and e["target"] == x
                  for e in crossed),
          f"{len(crossed)} links")

    # Generator hint: uncitable, only when links are given
    class _GR:
        sub_query = "Wie kam es zu X?"
        causal_direction = "causes"

        class walk:
            trajectory = traj

    links = AgenticPipeline.traversed_causal_links([_GR])
    block = AgenticPipeline.causal_hint_block(links)
    check("steer:hint lists the crossed links, marked uncitable",
          len(links) == len(crossed) and "NICHT zitierfähig" in block
          and all(f"«{l['source_de']}»" in block for l in links)
          and "gefragt: Ursachen" in block,
          block.splitlines()[0][:80] if block else "empty")
    best = [{"title": "T", "author": "A", "year": 1848, "id": "f.md",
             "chunk_index": 0, "text_chunk": "Text"}]
    sys0, usr0 = AgenticPipeline._generation_prompts(
        AgenticPipeline.__new__(AgenticPipeline), "Frage?", best, None)
    sys1, usr1 = AgenticPipeline._generation_prompts(
        AgenticPipeline.__new__(AgenticPipeline), "Frage?", best, None, links)
    check("steer:hint only in the hinted prompt; claims stay passage-bound",
          "Ontologie-Hinweise" not in usr0 + sys0
          and "Ontologie-Hinweise" in usr1 and "KEINE Belege" in sys1
          and usr1.index("Ontologie-Hinweise") < usr1.index("Textauszüge"))


def verify_agreement_dissipation():
    """v4.3: a parental link passes d × agreement_score of its share of the
    source's out-weight and dissipates the rest — the mass reaching the
    target over that link scales exactly with the score (one RELATES_TO and
    one causal link, each the target's only way in from the seed)."""
    from dataclasses import replace

    from agents import graph_walk as gw

    snap = gw.GraphStore().snapshot()

    def walker_for(sn):
        return gw.GraphWalker(type("S", (), {
            "snapshot": lambda self, refresh=False: sn})())

    def only_way(sn_without, p, r):
        return walker_for(sn_without).ppr([p], direction="none").get(r, 0) == 0

    cases = []
    for p, links in sorted(snap.related.items()):
        for k, (r, w, e) in enumerate(links):
            if w >= 1.0:
                continue
            drop = {**snap.related, p: links[:k] + links[k + 1:]}
            if only_way(replace(snap, related=drop), p, r):
                full = {**snap.related,
                        p: links[:k] + [(r, 1.0, e)] + links[k + 1:]}
                cases.append(("RELATES_TO", p, r, w,
                              replace(snap, related=full)))
                break
        if cases:
            break
    for p, links in sorted(snap.causal_out.items()):
        for k, (r, rel, w, e) in enumerate(links):
            if w >= 1.0:
                continue
            drop = {**snap.causal_out, p: links[:k] + links[k + 1:]}
            if only_way(replace(snap, causal_out=drop), p, r):
                full = {**snap.causal_out,
                        p: links[:k] + [(r, rel, 1.0, e)] + links[k + 1:]}
                cases.append((rel, p, r, w, replace(snap, causal_out=full)))
                break
        if len(cases) == 2:
            break
    if not cases:
        check("dissipation:no link below 1.0 on this graph",
              ONTOLOGY_GRAPH != "v4")
        return
    for rel, p, r, w, snap_full in cases:
        m = walker_for(snap).ppr([p], direction="none",
                                 link_loss="dissipate").get(r, 0)
        m1 = walker_for(snap_full).ppr([p], direction="none",
                                       link_loss="dissipate").get(r, 0)
        check(f"dissipation:{rel} passes agreement × its share "
              "(target mass ∝ agreement_score)",
              m1 > 0 and abs(m / m1 - w) < 1e-9,
              f"{p} -> {r}: {m:.4g} / {m1:.4g} = {m / m1:.4f} vs a = {w:.4f}")
    # v4.3 §18.6: dissipate is the default; redistribute hands the unused
    # (1 − agreement) share to the sending seed's own children (in proportion
    # to their weights) and leaves every link's transmission unchanged
    check("dissipation:LINK_LOSS_MODE default is dissipate",
          gw.LINK_LOSS_MODE == "dissipate", gw.LINK_LOSS_MODE)
    w0 = walker_for(snap)
    p = next((c[1] for c in cases if snap.children_of.get(c[1])), None)
    if p is not None:
        out = w0._out_edges(snap, {}, 1.0, direction="none")[p]
        total = sum(x[1] for x in out)
        kids = set(snap.children_of[p])
        unused = sum((1 - t) * wt / total for v, wt, t in out if v not in kids)
        md = w0.ppr([p], direction="none", link_loss="dissipate")
        mr = w0.ppr([p], direction="none", link_loss="redistribute")
        gain = {c: mr.get(c, 0) - md.get(c, 0) for c in kids}
        k_w = {v: wt for v, wt, _t in out if v in kids}
        expect = (1 - gw.DAMPING) * gw.DAMPING * unused
        check("dissipation:redistribute hands the unused share to the seed's "
              "own children (by their weights); every parent's mass unchanged",
              abs(sum(gain.values()) - expect) < 1e-12
              and all(abs(gain[c] - expect * k_w[c] / sum(k_w.values()))
                      < 1e-12 for c in kids)
              and all(abs(mr.get(v, 0) - md.get(v, 0)) < 1e-12
                      for v in snap.parents),
              f"{p}: children +{sum(gain.values()):.4g} = (1-d)·d·"
              f"{unused:.4f}")


def verify_relates_to():
    """v4 RELATES_TO in the walk (Ontology_v4.md §9, §16): walked under
    none / effects only, along its direction (earlier -> later parent,
    v4.1), weighted by the target's query relevance, recorded in the
    trajectory, not part of the causal hint."""
    from agents import graph_walk as gw
    from agents.orchestrator import AgenticPipeline
    from agents.reasoning_context import REL_DE

    store = gw.GraphStore()
    snap = store.snapshot()
    if not snap.related:
        check(f"relates_to:absent on this graph ({ONTOLOGY_GRAPH})",
              ONTOLOGY_GRAPH != "v4")
        return
    walker = gw.GraphWalker(store)
    # a parent whose related neighbour is not causally linked to it
    causal_nb = {p: {t for t, *_ in snap.causal_out.get(p, [])}
                 | {s for s, outs in snap.causal_out.items()
                    for t, *_ in outs if t == p} for p in snap.parents}
    p, r = next((p, r) for p in sorted(snap.related)
                for r, *_ in snap.related[p] if r not in causal_nb[p])
    m_none = walker.ppr([p], direction="none")
    m_off = walker.ppr([p], direction="none", related_mode="off")
    check("relates_to:crossed under none (related parent gains mass)",
          m_none.get(r, 0) > 0 and m_off.get(r, 0) == 0,
          f"{p} ~ {r}: {m_none.get(r, 0):.3g}")
    sym = any(e.get("symmetric") for links in snap.related.values()
              for *_x, e in links)
    if sym:
        check("relates_to:symmetric v4.0 links crossed both ways",
              walker.ppr([r], direction="none").get(p, 0) > 0)
    else:
        check("relates_to:walked along the timeline only (the later parent "
              "sends no mass back to the earlier one)",
              walker.ppr([r], direction="none").get(p, 0) == 0,
              f"{r} -/-> {p}")
    check("relates_to:never crossed for causes / preconditions",
          all(walker.ppr([p], direction=d) ==
              walker.ppr([p], direction=d, related_mode="off")
              for d in ("causes", "preconditions")))
    m_eff = walker.ppr([p], direction="effects")
    check("relates_to:effects walks it like none", m_eff == m_none)
    total = sum(m_none.values())
    check("relates_to:propagation converges (finite masses, Σ ≤ 1 per seed)",
          all(v == v and v < float("inf") for v in m_none.values())
          and total <= 1.0 + 1e-9, f"Σ={total:.4f}")
    # query mode: the link's weight is the target parent's relevance
    ends = set(snap.related) | {t for links in snap.related.values()
                                for t, *_ in links}
    rel = {q: 0.1 + 0.01 * i for i, q in enumerate(sorted(ends))}
    out = walker._out_edges(snap, {}, 1.0, direction="none",
                            related_relevance=rel)
    w_link = next(w for t, w, _t in out[p] if t == r)
    unit = walker._out_edges(snap, {}, 1.0, direction="none",
                             related_relevance=rel, related_mode="unit")
    check("relates_to:weight = target's query relevance (query mode), "
          "unit in unit mode",
          abs(w_link - rel[r]) < 1e-12
          and next(w for t, w, _t in unit[p] if t == r) == gw.CAUSAL_EDGE_UNIT,
          f"{w_link:.3f} vs {rel[r]:.3f}")
    fw = {fp: 0.3 for fp in snap.node_to_files.get(r, [])}
    check("relates_to:parent relevance = mean of top-3 member-file cosines",
          abs(gw.parent_file_relevance(snap, fw).get(r, 0) - 0.3) < 1e-12)
    # 2026-10-18: the batched graph phase (the chat pipeline's path) weighs
    # RELATES_TO by the target's query relevance as well, not by the unit
    from types import SimpleNamespace

    from agents.graph_retriever_agent import GraphRetrieverAgent
    fw_all = {fp: 0.3 for fps in snap.node_to_files.values() for fp in fps}
    m_batch = GraphRetrieverAgent._walk_masses(
        SimpleNamespace(walker=walker), snap, [p], {}, fw_all, "none")
    m_query = walker.ppr([p], {}, direction="none",
                         related_relevance=gw.parent_file_relevance(snap, fw_all))
    m_unit = walker.ppr([p], {}, direction="none", related_mode="unit")
    check("relates_to:batched graph phase weighs RELATES_TO by the target's "
          "query relevance (not the unit)",
          m_batch == m_query and m_batch != m_unit,
          f"{p} -> {r}: {m_batch.get(r, 0):.4g} (unit {m_unit.get(r, 0):.4g})")
    traj = walker._trajectory(snap, [p], m_none, direction="none")
    rel_traj = [e for e in traj if e["rel"] == gw.RELATED_REL]
    want = "both" if sym else "forward"
    check(f"relates_to:trajectory records crossed links as walked = '{want}'",
          rel_traj and all(e["walked"] == want for e in rel_traj)
          and not [e for e in walker._trajectory(
              snap, [p], walker.ppr([p], direction="causes"),
              direction="causes") if e["rel"] == gw.RELATED_REL])

    class _GR:
        sub_query = "Q"
        causal_direction = "none"

        class walk:
            trajectory = traj

    check("relates_to:not part of the causal-link hint; German label set",
          not [l for l in AgenticPipeline.traversed_causal_links([_GR])
               if l["rel"] == gw.RELATED_REL]
          and REL_DE.get(gw.RELATED_REL) == "steht in thematischer Beziehung zu")


def verify_query_weights():
    """v3.3 (2026-10-09): child relevance = mean of the top-3 member-file
    query cosines; file score = (mass rule) × cos(q, f). Offline: synthetic
    deterministic cosines over the live snapshot — no Qdrant needed."""
    import hashlib

    from agents.graph_walk import (CHILD_RELEVANCE_TOPK, GraphStore,
                                   GraphWalker, child_file_relevance)

    store = GraphStore()
    snap = store.snapshot()
    walker = GraphWalker(store)

    def fake_cos(fp: str) -> float:
        h = int(hashlib.md5(fp.encode()).hexdigest()[:8], 16)
        return 0.05 + 0.55 * (h / 0xFFFFFFFF)

    qcos = {fp: fake_cos(fp) for fp in snap.file_to_nodes}
    rel = child_file_relevance(snap, qcos)
    ch = max(snap.children, key=lambda c: len(snap.node_to_files.get(c, [])))
    top = sorted((qcos[f] for f in snap.node_to_files[ch]),
                 reverse=True)[:CHILD_RELEVANCE_TOPK]
    check("qweights:child relevance = mean of its top-3 file cosines",
          abs(rel[ch] - sum(top) / len(top)) < 1e-12 and len(rel) == len(
              [c for c in snap.children if snap.node_to_files.get(c)]),
          f"{ch}: {rel[ch]:.4f} over {len(snap.node_to_files[ch])} files")
    parent = next(p for p in snap.parents
                  if len(snap.children_of.get(p, [])) >= 2)
    m = walker.ppr([parent], rel)
    ones = {fp: 1.0 for fp in qcos}
    f_q = GraphWalker.files_from_masses(snap, m, file_weight=qcos)
    f_1 = GraphWalker.files_from_masses(snap, m, file_weight=ones)
    check("qweights:file score = (mass rule) × cos(q, f)",
          f_q and set(f_q) == set(f_1)
          and all(abs(f_q[f] - f_1[f] * qcos[f]) < 1e-12 for f in f_q),
          f"{len(f_q)} files")


def verify_reranker():
    """Local jina-reranker-v2 (2026-10-09): active without JINA_API_KEY and
    puts the relevant passage first."""
    from retrieval.reranker import JinaReranker

    r = JinaReranker()
    docs = ["Rezept für Apfelkuchen mit Zimt.",
            "Die Pressezensur wurde im März 1848 aufgehoben; politische "
            "Zeitungen erlebten einen Aufschwung.",
            "Die Dreifelderwirtschaft prägte die Landwirtschaft."]
    out = r.rerank("Zensur der politischen Presse 1848", docs, top_n=3)
    check("rerank:backend active (api or local)",
          r.backend in ("api", "local"), r.backend)
    check("rerank:relevant passage ranked first, scores non-zero",
          out and out[0][0] == 1 and any(s != 0.0 for _, s in out),
          str([(i, round(s, 3)) for i, s in out]))


def verify_tier2():
    """Tier-2 C-RAG: every chunk scored on its own, input order kept, a
    missing verdict falls back per chunk. 2026-10-18: the Reflector sees
    the RAW chunk text (not the summary); batch size ceil(n / 6) → at most
    6 calls, each within half of the model's context window; an oversized
    chunk is shown by its query-anchored windows. 2026-11-10: gpt-oss-120b
    takes 2 calls of 10 (TIER2_CALLS_BY_MODEL) — stub LLM, no network."""
    import re as _re
    import threading

    from agents.reflector_agent import (
        ReflectorAgent, TIER2_FALLBACK_SCORE, TIER2_MAX_CONCURRENT,
    )

    calls, lock = [], threading.Lock()
    live = {"now": 0, "peak": 0}

    class _Stub:
        def __init__(self, ctx=131072):
            self.ctx = ctx

        def context_window(self, model):
            return self.ctx

        def structured(self, model, system, user, schema, **kw):
            import time as _t

            with lock:
                live["now"] += 1
                live["peak"] = max(live["peak"], live["now"])
            _t.sleep(0.05)
            pairs = _re.findall(r"^\[(\d+)\]\n(\S+)", user, flags=_re.M)
            with lock:
                calls.append((system, [(int(n), t) for n, t in pairs], user))
                live["now"] -= 1
            # skip chunk 2 of every batch to exercise the fallback
            return schema(verdicts=[{"chunk": int(n), "score": 1 + int(n) % 5,
                                     "reason": "r"} for n, _ in pairs
                                    if int(n) != 2])

    ref = ReflectorAgent.__new__(ReflectorAgent)
    ref.llm, ref._model_override, ref.model, ref.temperature = (
        _Stub(), "stub", "stub", 0.1)
    chunks = [{"id": f"f{i}.md", "chunk_index": i, "title": "T",
               "chunk_summary": f"SUMMARY-{i}", "text_chunk": f"RAWTEXT-{i}"}
              for i in range(20)]
    out = ref.score_tier2_chunks("SUBQ-Wer gründete X?", chunks)
    sizes = sorted(len(n) for _, n, _ in calls)
    check("tier2:top 20 chunks → batch size ceil(20/6)=4, 5 calls, <= 6 at once",
          len(calls) == 5 and sizes == [4] * 5
          and live["peak"] <= TIER2_MAX_CONCURRENT,
          f"{sizes} peak={live['peak']}")
    check("tier2:every chunk scored, input order kept",
          [c["chunk_index"] for c in out] == list(range(20)))
    exp = {}
    for _, pairs, _ in calls:
        for n, t in pairs:
            exp[int(t.split("-")[1])] = None if n == 2 else 1 + n % 5
    # 2026-11-11: a missing verdict leaves the chunk unscored (was the
    # fallback grade TIER2_FALLBACK_SCORE)
    check("tier2:scores tied to chunk numbers; missing verdict → unscored",
          [c["quality"] for c in out] == [exp[i] for i in range(20)]
          and all(c.get("unscored") and c["pass"] is None
                  for c in out if c["quality"] is None)
          and sum(1 for c in out if c["quality"] is None) == len(calls))
    check("tier2:prompt demands independent, non-comparative scoring",
          all("INDEPENDENTLY" in sys_ and "do not compare" in sys_
              for sys_, _, _ in calls))
    check("tier2:every call carries the sub-question; rubric = relevance "
          "+ facet coverage",
          all(u.startswith("Sub-question: SUBQ-Wer gründete X?")
              and "relevance" in sys_ and "facet coverage" in sys_
              for sys_, _, u in calls))
    prompts = "".join(u for _, _, u in calls)
    check("tier2:Reflector sees the raw chunk text, not the summary",
          "SUMMARY" not in prompts
          and all(f"RAWTEXT-{i}" in prompts for i in range(20)),
          prompts[:120])

    # a chunk without text is not sent and stays unscored (2026-11-11)
    calls.clear()
    out = ref.score_tier2_chunks("Sub-question?", [
        {"id": "a.md", "title": "T", "text_chunk": "RAW-A"},
        {"id": "b.md", "title": "T", "text_chunk": ""},
        {"id": "c.md", "title": "T", "text_chunk": "RAW-C"}])
    sent = sorted(t for _, pairs, _ in calls for _, t in pairs)
    check("tier2:chunk without text → not sent, unscored",
          sent == ["RAW-A", "RAW-C"]
          and [c["quality"] for c in out][1] is None
          and out[1].get("unscored"),
          f"{[c['quality'] for c in out]} {sent}")

    # a small context window splits the batches further (each call fits)
    calls.clear()
    ref.llm = _Stub(ctx=16384)
    budget = ref._tier2_budget_chars()
    long = [{"id": f"L{i}.md", "chunk_index": i, "title": "T",
             "text_chunk": f"LONG-{i} " + "wort " * 1400} for i in range(12)]
    ref.score_tier2_chunks("Sub-question?", long)
    biggest = max(len(u) for _, _, u in calls)
    check("tier2:batches respect half the context window (16k model)",
          len(calls) > 2 and biggest <= budget + 2000,
          f"calls={len(calls)} biggest={biggest} budget={budget}")

    # a book-sized chunk is shown by its windows sharing the query terms
    calls.clear()
    ref.llm = _Stub()
    huge = ("Füllwort " * 6000) + "Wielands Oberon wird hier zitiert. " \
        + ("Füllwort " * 6000)
    ref.score_tier2_chunks("Zitiert Bölsche Wielands Oberon?",
                           [{"id": "h.md", "title": "T", "text_chunk": huge}])
    u = calls[0][2] if calls else ""
    check("tier2:oversized chunk → query-anchored windows, mention kept",
          "Oberon" in u and len(u) < len(huge) and "[…]" not in u[:40],
          f"len={len(u)}")

    # calls by model (2026-11-10): gpt-oss-120b 2 calls of 10, others 5 of 4
    calls.clear()
    ref._model_override = "gpt-oss-120b"
    out = ref.score_tier2_chunks("Sub-question?", chunks)
    sizes = sorted(len(n) for _, n, _ in calls)
    check("tier2:gpt-oss-120b → 2 calls of 10, every chunk scored",
          sizes == [10, 10] and [c["chunk_index"] for c in out] == list(range(20)),
          f"{sizes}")
    calls.clear()
    ref.llm = _Stub(ctx=16384)
    ref.score_tier2_chunks("Sub-question?", long)
    check("tier2:2-call model still split by a small context window",
          len(calls) > 2, f"calls={len(calls)}")
    ref.llm, ref._model_override = _Stub(), "stub"


def verify_chunk_summaries():
    """Chunk summaries (2026-10-10): the local corpus gives every stored
    chunk its '### ' summary under the same (ID, chunk_index) numbering —
    full-corpus count vs Qdrant + a live sample of stored chunks."""
    import random

    from ingestion.qdrant_uploader import point_id_for
    from ingestion.run_ingestion import parse_markdown
    from qdrant_client import QdrantClient
    from retrieval.layer2_retriever import chunk_summary

    files = sorted(p.relative_to(REPO_ROOT).as_posix()
                   for p in (REPO_ROOT / "dta_corpus").rglob("*.md"))
    docs = {f: parse_markdown(f) for f in files}
    n_chunks = sum(len(d.chunks) for d in docs.values() if d)
    n_empty = sum(1 for d in docs.values() if d for c in d.chunks
                  if not c.summary.strip())
    client = QdrantClient(url=os.getenv("QDRANT_URL"),
                          api_key=os.getenv("QDRANT_API_KEY"), timeout=60)
    coll = os.getenv("QDRANT_CHUNKS_COLLECTION", "chunks")
    n_qdrant = client.count(coll, exact=True).count
    check("summaries:every corpus chunk has a summary; count = Qdrant",
          n_empty == 0 and n_chunks == n_qdrant,
          f"corpus {n_chunks} (empty {n_empty}), Qdrant {n_qdrant}")
    rng = random.Random(7)
    sample = []
    for f in rng.sample([f for f in files if docs[f] and docs[f].chunks], 40):
        c = rng.choice(docs[f].chunks)
        sample.append((f, c))
    pts = client.retrieve(coll, ids=[point_id_for(f"{f}#{c.index}")
                                     for f, c in sample], with_payload=True)
    stored = {(p.payload["ID"], p.payload["chunk_index"]):
              p.payload.get("Text_Chunk") for p in pts}
    ok = sum(1 for f, c in sample
             if stored.get((f, c.index)) == c.text
             and chunk_summary(f, c.index) == c.summary)
    check("summaries:stored chunk text matches the local chunk; summary "
          "lookup by (ID, chunk_index)", ok == len(sample),
          f"{ok}/{len(sample)}")


def verify_crag_triage():
    """Tier-2 triage (2026-10-11): no re-trigger; chunks scored >= 3 are
    kept, at most 3 lower ones the chunk probe also found are rescued (best
    probe rank first), the rest dropped; no chunk left → the Generator
    answers without an LLM call — offline."""
    from agents.orchestrator import AgenticPipeline

    def c(i, q):
        return {"id": f"f{i}.md", "chunk_index": i, "quality": q,
                "pass": q >= 3}

    # minority low: 2 low, one probe-hit → rescued
    kept, info = AgenticPipeline._triage_chunks(
        [c(0, 4), c(1, 2), c(2, 3), c(3, 1)], {"f3.md#3": 7, "f9.md#9": 1})
    check("triage:minority low → passing kept, probe-hit low rescued",
          [k["chunk_index"] for k in kept] == [0, 2, 3]
          and kept[-1]["rescued_by_probe"] and kept[-1]["probe_rank"] == 7
          and info == {"n_scored": 4, "n_pass": 2, "n_low": 2,
                       "n_rescued": 1, "n_rescued_lexical": 0,
                       "n_dropped": 1},
          str(info))
    # majority low: 6 low, 4 probe-hit → the 3 best probe ranks
    chunks = [c(0, 5)] + [c(i, 2) for i in range(1, 7)]
    probe = {"f1.md#1": 9, "f2.md#2": 2, "f4.md#4": 5, "f6.md#6": 1}
    kept, info = AgenticPipeline._triage_chunks(chunks, probe)
    check("triage:majority low → top 3 by probe rank, rest dropped",
          [k["chunk_index"] for k in kept] == [0, 6, 2, 4]
          and info["n_rescued"] == 3 and info["n_dropped"] == 3,
          str([k["chunk_index"] for k in kept]))
    kept, info = AgenticPipeline._triage_chunks(
        [c(0, 2), c(1, 1)], {"f7.md#7": 1})
    check("triage:no probe hit among low chunks → all dropped",
          kept == [] and info["n_dropped"] == 2, str(info))
    # 2026-10-18: a low chunk ranked in the BM25 lane's top 10 is
    # rescue-eligible too; shared cap 3, best rank first, probe wins ties
    lx = [c(0, 2), c(1, 1), c(2, 2), c(3, 1), c(4, 2)]
    for k, r in zip(lx, (12, 3, None, 1, 4)):
        k["lexical_rank"] = r
    kept, info = AgenticPipeline._triage_chunks(lx, {"f2.md#2": 4})
    check("triage:BM25-lane rescue (rank <= 10), shared cap 3",
          [k["chunk_index"] for k in kept] == [3, 1, 2]
          and kept[0].get("rescued_by_lexical")
          and kept[2].get("rescued_by_probe")
          and info["n_rescued"] == 3 and info["n_rescued_lexical"] == 2,
          f"{[k['chunk_index'] for k in kept]} {info}")

    # 2026-11-09: strict triage keeps >= 4, tops up to 2 with score-3
    # chunks in Layer-2 order, rescues none (probe / BM25 ranks ignored)
    st = [c(0, 3), c(1, 5), c(2, 3), c(3, 2), c(4, 3)]
    st[3]["lexical_rank"] = 1
    kept, info = AgenticPipeline._triage_chunks(
        st, {"f3.md#3": 1}, strict=True)
    check("triage:strict keeps >= 4, floor 2 at score 3, no rescue",
          [k["chunk_index"] for k in kept] == [0, 1]
          and info["n_rescued"] == 0 and info["n_floor"] == 1
          and info["n_dropped"] == 3 and info["triage"] == "strict",
          f"{[k['chunk_index'] for k in kept]} {info}")
    kept, info = AgenticPipeline._triage_chunks(
        [c(0, 4), c(1, 3), c(2, 5), c(3, 1)], {}, strict=True)
    check("triage:strict with >= 2 strong chunks adds no score-3 chunk",
          [k["chunk_index"] for k in kept] == [0, 2]
          and info["n_floor"] == 0, str(info))
    # 2026-11-11: an unscored chunk reads as the old fallback 4 in the
    # strict and rescue modes (their recorded runs stay reproducible)
    un = {"id": "u.md", "chunk_index": 9, "quality": None, "pass": None,
          "unscored": True}
    kept, _ = AgenticPipeline._triage_chunks([c(0, 2), dict(un)], {},
                                             strict=True)
    kept_r, _ = AgenticPipeline._triage_chunks([c(0, 2), dict(un)], {})
    check("triage:strict / rescue read an unscored chunk as the fallback 4",
          [(k["chunk_index"], k["quality"]) for k in kept] == [(9, 4)]
          and [(k["chunk_index"], k["quality"]) for k in kept_r] == [(9, 4)],
          f"{kept} {kept_r}")

    # 2026-11-11: gated triage keeps 5s; 4s and unscored chunks only when a
    # Layer-2 lane ranks them within TIER2_GATE_RANK; floor 2 from the rest
    # (4, unscored, 3) in Layer-2 order; rescues none; no LLM call
    g = AgenticPipeline.TIER2_GATE_RANK

    def r(i, q, dense=None, lexical=None):
        d = {**c(i, q if q is not None else 0), "quality": q,
             "dense_rank": dense, "lexical_rank": lexical}
        if q is None:
            d.update({"pass": None, "unscored": True})
        return d

    gt = [r(0, 4, dense=g + 3, lexical=g + 1), r(1, 5, dense=40),
          r(2, 4, lexical=g), r(3, None, dense=1), r(4, None, dense=g + 1),
          r(5, 3, lexical=1), r(6, 2, dense=1)]
    kept, info = AgenticPipeline._triage_chunks(gt, {}, strict="gated")
    check("triage:gated keeps 5s and top-ranked 4s / unscored, drops the "
          "rest",
          [k["chunk_index"] for k in kept] == [1, 2, 3]
          and info["triage"] == "gated" and info["n_floor"] == 0
          and info["n_gated_out"] == 2 and info["n_unscored"] == 2
          and info["n_unscored_kept"] == 1 and info["n_rescued"] == 0,
          f"{[k['chunk_index'] for k in kept]} {info}")
    kept, info = AgenticPipeline._triage_chunks(
        [r(0, 3, lexical=1), r(1, None, dense=g + 5), r(2, 4, dense=g + 9),
         r(3, 4, dense=g + 2)], {}, strict="gated")
    check("triage:gated floor 2 tops up with 4s first, in Layer-2 order",
          [k["chunk_index"] for k in kept] == [2, 3] and info["n_floor"] == 2,
          f"{[k['chunk_index'] for k in kept]} {info}")
    kept, info = AgenticPipeline._triage_chunks(
        [r(0, 3, lexical=1), r(1, None, dense=g + 5), r(2, 2, dense=1),
         r(3, 5, dense=30)], {}, strict="gated")
    check("triage:gated floor after the 4s: unscored, then 3s",
          [k["chunk_index"] for k in kept] == [1, 3] and info["n_floor"] == 1,
          f"{[k['chunk_index'] for k in kept]} {info}")
    kept, info = AgenticPipeline._triage_chunks(
        [r(0, 3, lexical=9), r(1, 1, dense=1), r(2, 3, dense=7)], {},
        strict="gated")
    check("triage:gated with no 4 or 5 falls back to the 3s (floor 2)",
          [k["chunk_index"] for k in kept] == [0, 2] and info["n_floor"] == 2,
          f"{[k['chunk_index'] for k in kept]} {info}")

    # L2_FILE_CHUNK_CAP: at most n chunks per file, others fill the slots
    tr = [{"todo": "a", "chunks": [
        {"id": "x.md", "chunk_index": i, "quality": 5, "score": 1 - i / 10}
        for i in range(3)] + [{"id": "y.md", "chunk_index": 0,
                               "quality": 4, "score": 0.5}]}]
    capped = AgenticPipeline._best_chunks(tr, fair_select=True, file_cap=2)
    uncapped = AgenticPipeline._best_chunks(tr, fair_select=True)
    check("triage:file cap keeps at most 2 chunks per file",
          [(k["id"], k["chunk_index"]) for k in capped]
          == [("x.md", 0), ("x.md", 1), ("y.md", 0)]
          and len(uncapped) == 4,
          str([(k["id"], k["chunk_index"]) for k in capped]))

    class _NoLLM:
        def __getattr__(self, name):
            raise AssertionError(f"LLM used: {name}")

    pipe = AgenticPipeline.__new__(AgenticPipeline)
    pipe.llm, pipe.l2_fair_select = _NoLLM(), True
    try:
        res = pipe.generate("Frage?", [{"todo": "t", "chunks": []}])
        ok = (res["citations"] == []
              and res["answer"] == AgenticPipeline.NO_EVIDENCE_ANSWER)
    except AssertionError as exc:
        ok, res = False, str(exc)
    check("triage:no chunk left → fixed answer, no LLM call", ok, str(res)[:80])


def verify_layer1_and_prior():
    """Layer 1 + the Layer-2 prior (2026-10-18, user directive: no fusion).
    Layer 1 is exact and S0-gated (no file in the window → ungated); the
    prior is the graph phase's final file picks, and Layer 1 runs only as
    their alternate — graph lane off, or no graph picks for the TODO —
    offline, stub matrix and stub agents."""
    from types import SimpleNamespace

    import numpy as np

    import agents.graph_walk as gw
    import agents.vector_retriever_agent as vra
    from agents.orchestrator import AgenticPipeline
    from agents.vector_retriever_agent import VectorRetrieverAgent

    ids = [f"f{i}.md" for i in range(10)]
    mat = np.full((10, 4), 0.05, dtype=np.float32)
    mat[:, 0] = np.linspace(1.0, 0.1, 10)        # cos falls with the index
    mat /= np.linalg.norm(mat, axis=1, keepdims=True)
    years = {f"f{i}.md": 1700 + 10 * i for i in range(10)}
    saved = (gw.description_matrix, vra.description_payloads)
    gw.description_matrix = lambda: (ids, mat)
    vra.description_payloads = lambda c, n: {
        f: {"ID": f, "Title": f, "Year": y} for f, y in years.items()}
    try:
        va = VectorRetrieverAgent.__new__(VectorRetrieverAgent)
        va.client, va.layer1_collection, va.layer1_k = None, "d", 3
        va.prior_top_k = 40
        va.dense = SimpleNamespace(embed_query=lambda t: [1.0, 0.0, 0.0, 0.0])
        q = [1.0, 0.0, 0.0, 0.0]
        hits, _ = va.layer1("Q", query_vec=q)
        gated, _ = va.layer1("Q", query_vec=q, decades=[1760, 1780])
        nowin, _ = va.layer1("Q", query_vec=q, decades=[1500])
        check("layer1:exact top-k; S0-gated to the decades; empty window → "
              "ungated",
              [h["filepath"] for h in hits] == ["f0.md", "f1.md", "f2.md"]
              and [h["filepath"] for h in gated] == ["f6.md", "f8.md"]
              and [h["filepath"] for h in nowin] == ["f0.md", "f1.md", "f2.md"],
              str([h["filepath"] for h in gated]))

        calls = []
        layer1 = va.layer1
        va.layer1 = lambda *a, **kw: (calls.append(kw), layer1(*a, **kw))[1]

        def prior(graph_lane, picks, decades=None):
            calls.clear()
            pipe = SimpleNamespace(graph_lane=graph_lane, vector_agent=va,
                                   PRIOR_RRF_K=AgenticPipeline.PRIOR_RRF_K,
                                   _todo_decades=AgenticPipeline._todo_decades)
            gr = SimpleNamespace(
                ranked_files=[{"filepath": f} for f in picks],
                decade_filter={"decades": decades} if decades else None)
            return AgenticPipeline._prior(pipe, "Q", gr)

        files, w, info, l1 = prior(True, ["f9.md", "f4.md", "f9.md"])
        check("prior:the graph picks are the prior — no fusion, no Layer-1 "
              "call; weights 1/(60 + rank)",
              files == ["f9.md", "f4.md"] and info["source"] == "graph_picks"
              and not calls and not l1
              and abs(w["f9.md"] - 1 / 61) < 1e-12
              and abs(w["f4.md"] - 1 / 62) < 1e-12, str(files))
        files, w, info, l1 = prior(True, [], decades=[1760, 1780])
        check("prior:no graph picks → the Layer-1 alternate (S0-gated)",
              files == ["f6.md", "f8.md"] and info["source"] == "layer1"
              and info["reason"] == "no_graph_picks"
              and calls == [{"decades": [1760, 1780]}], str(files))
        files, w, info, l1 = prior(False, ["f9.md"])
        check("prior:graph lane off → the Layer-1 alternate, graph picks "
              "ignored",
              files == ["f0.md", "f1.md", "f2.md"]
              and info["reason"] == "graph_lane_off" and len(calls) == 1,
              str(files))
    finally:
        gw.description_matrix, vra.description_payloads = saved


def verify_probe_gates():
    """Chunk probe (2026-10-18): raw-text lanes, S0-gated by the chunk Year
    and node decades, S0b author-gated (recall-safe); the walk's decade
    filter is skipped when it would zero every positive mass — offline."""
    import types

    import retrieval.layer2_retriever as l2m
    from agents.graph_retriever_agent import GraphRetrieverAgent
    from retrieval.layer2_retriever import ChunkHit, decade_filter

    f = decade_filter([1900, 1780])
    check("probe:decade filter = Year ranges per bucket",
          f is not None and sorted((c.range.gte, c.range.lte) for c in f.should)
          == [(1780, 1789), (1900, 1909)] and decade_filter(None) is None)

    seen = {}

    class _L2:
        def __init__(self, **kw):
            seen["dense"] = type(kw.get("dense")).__name__

        def retrieve(self, q, top_k=20, rerank=True, query_filter=None, **kw):
            seen["filter"] = query_filter
            return [ChunkHit(id=fp, chunk_index=0, text_chunk="t", title="T",
                             author=None, year=None, category="", topics=[],
                             score=1.0) for fp in ("a.md", "b.md", "c.md")]

    nodes = {
        "P1": {"granularity": "parent", "decades": [1900], "top_authors": ["Wilhelm Bölsche"]},
        "P2": {"granularity": "parent", "decades": [1700], "top_authors": ["X"]},
        "P3": {"granularity": "parent", "decades": [1900], "top_authors": ["Y"]},
        "C1": {"granularity": "child", "parent_concept": "P1", "decades": [1900], "top_authors": ["Wilhelm Bölsche"]},
        "C2": {"granularity": "child", "parent_concept": "P2", "decades": [1700], "top_authors": ["X"]},
        "C3": {"granularity": "child", "parent_concept": "P3", "decades": [1900], "top_authors": ["Y"]},
    }
    snap = types.SimpleNamespace(nodes=nodes, file_to_nodes={
        "a.md": ["C1"], "b.md": ["C2"], "c.md": ["C3"]})
    agent = GraphRetrieverAgent.__new__(GraphRetrieverAgent)
    agent.store = types.SimpleNamespace(snapshot=lambda: snap)
    saved = l2m.Layer2Retriever
    l2m.Layer2Retriever = _L2
    try:
        noms, kids, _, _ = agent.nominate_parents_chunk_probe(
            "Q", decade_filter=[1900], author_filter=["Bölsche"])
        noms_nb, _, _, _ = agent.nominate_parents_chunk_probe(
            "Q", decade_filter=[1900], author_filter=["Niemand"])
    finally:
        l2m.Layer2Retriever = saved
    check("probe:raw lanes, Year-filtered, node decade + author gates",
          seen.get("dense") == "RawDenseEmbedder"
          and seen.get("filter") is not None
          and [n["concept_id"] for n in noms] == ["P1"] and set(kids) == {"C1"},
          f"{[n['concept_id'] for n in noms]} {kids}")
    check("probe:author gate leaving no parent → decade-gated (recall-safe)",
          sorted(n["concept_id"] for n in noms_nb) == ["P1", "P3"],
          str([n["concept_id"] for n in noms_nb]))

    masses = {"P2": 0.5, "C2": 0.2}
    z = GraphRetrieverAgent._decade_gate_masses(snap, masses, [1900], "Q")
    masses2 = {"P1": 0.5, "P2": 0.3}
    z2 = GraphRetrieverAgent._decade_gate_masses(snap, masses2, [1900], "Q")
    check("decades:filter skipped when it would zero every positive mass",
          z == 0 and masses == {"P2": 0.5, "C2": 0.2}
          and z2 == 1 and masses2 == {"P1": 0.5, "P2": 0.0},
          f"{masses} {masses2}")


def verify_raw_index():
    """Layer-2 raw-chunk index (2026-10-18): local ``chunks_raw`` = one point
    per corpus chunk, dense multivector (MaxSim) + BM25 (IDF), the stored
    raw text equal to the local chunk; config written by the ingest."""
    import random

    from ingestion.qdrant_uploader import point_id_for
    from ingestion.run_ingestion import parse_markdown
    from retrieval.embeddings import raw_index_config
    from retrieval.layer2_retriever import l2_client

    cfg = raw_index_config()
    c = l2_client()
    coll = os.getenv("L2_CHUNKS_COLLECTION", "chunks_raw")
    info = c.get_collection(coll)
    vp = (info.config.params.vectors or {}).get("dense")
    sp = (info.config.params.sparse_vectors or {}).get("bm25")
    check("raw:dense multivector MaxSim at the configured dim + BM25 IDF",
          vp is not None and vp.multivector_config is not None
          and vp.multivector_config.comparator.value == "max_sim"
          and vp.size == cfg.get("dense_dim")
          and sp is not None and sp.modifier is not None
          and sp.modifier.value == "idf",
          f"{vp} {sp}")
    files = sorted(p.relative_to(REPO_ROOT).as_posix()
                   for p in (REPO_ROOT / "dta_corpus").rglob("*.md"))
    n_corpus = sum(len(d.chunks) for d in map(parse_markdown, files) if d)
    n = c.count(coll, exact=True).count
    check("raw:one point per corpus chunk (= config n_points)",
          n == n_corpus == cfg.get("n_points"),
          f"qdrant {n}, corpus {n_corpus}, config {cfg.get('n_points')}")
    rng = random.Random(11)
    sample = []
    for f in rng.sample(files, 30):
        d = parse_markdown(f)
        if d and d.chunks:
            sample.append((f, rng.choice(d.chunks)))
    pts = c.retrieve(coll, ids=[point_id_for(f"{f}#{ch.index}")
                                for f, ch in sample], with_payload=True)
    stored = {(p.payload["ID"], p.payload["chunk_index"]):
              p.payload.get("Text_Chunk") for p in pts}
    ok = sum(1 for f, ch in sample if stored.get((f, ch.index)) == ch.text)
    check("raw:stored raw text = local chunk under the same uuid5 id",
          ok == len(sample), f"{ok}/{len(sample)}")


def verify_ctx_index():
    """Contextual Layer-2 index (2026-11-09): ``chunks_ctx`` holds a point
    under every ``chunks_raw`` id with the phases the switched-on lanes
    need — summary vector + context-header BM25 (light), the contextual
    MaxSim windows (dense; one per raw window, ``n_windows``)."""
    import random

    from ingestion.ingest_context_chunks import doc_headers, summary_names
    from ingestion.qdrant_uploader import point_id_for
    from ingestion.run_ingestion import parse_markdown
    from retrieval import layer2_retriever as l2
    from retrieval.embeddings import ctx_index_config, raw_index_config
    from retrieval.text_windows import windows

    cfg, c = ctx_index_config(), l2.l2_client()
    coll = os.getenv("L2_CTX_COLLECTION", "chunks_ctx")
    n = c.count(coll, exact=True).count
    check("ctx:one point per chunks_raw point; light + BM25 phases complete",
          n == cfg.get("n_points") == raw_index_config().get("n_points")
          and cfg.get("light_built_at") and cfg.get("bm25_built_at"),
          f"qdrant {n}, config {cfg.get('n_points')}")
    files = sorted(p.relative_to(REPO_ROOT).as_posix()
                   for p in (REPO_ROOT / "dta_corpus").rglob("*.md"))
    rng = random.Random(13)
    sample = []
    for f in rng.sample(files, 20):
        d = parse_markdown(f)
        if d and d.chunks:
            sample.append((d, rng.choice(d.chunks)))
    pts = {str(p.id): p for p in c.retrieve(
        coll, ids=[point_id_for(f"{d.rel_path}#{ch.index}") for d, ch in sample],
        with_payload=True, with_vectors=True)}
    dense_on = l2.CONTEXT_DENSE
    ok = 0
    for d, ch in sample:
        p = pts.get(point_id_for(f"{d.rel_path}#{ch.index}"))
        if not p:
            continue
        v, nw = p.vector or {}, len(windows(ch.text))
        ok += (len(v.get("summary") or []) == cfg.get("dense_dim")
               and bool(getattr(v.get("bm25"), "indices", None))
               and p.payload.get("n_windows") == nw
               and (not dense_on or len(v.get("dense") or []) == nw))
    check("ctx:sampled points carry summary + BM25 (+ one contextual window "
          "per raw window when L2_CONTEXT_DENSE)", ok == len(sample),
          f"{ok}/{len(sample)}")
    check("ctx:dense phase complete when L2_CONTEXT_DENSE is on",
          not dense_on or bool(cfg.get("dense_built_at")),
          f"dense_built_at={cfg.get('dense_built_at')}")
    d, ch = sample[0]
    head = doc_headers(d, summary_names([d.rel_path]))[ch.index]
    check("ctx:context header = work line + summary (+ previous names)",
          head.startswith("Werk: ") and f"Abschnitt: {ch.summary}" in head, head)


def verify_reasoning_context():
    """Generator reasoning context (2026-10-11; layout 2026-11-04): per
    sub-question the chunks grouped meta-theme → concept (sub-theme
    definition + properties) → work → chunks, each labelled «meta-theme» ›
    «concept», numbered in that order; only themes holding chunks, no
    meta-theme definition or pooled property, no walk mass; the parent
    links between chunk-holding meta-themes with meaning, direction and
    rationale in the system prompt, with the question and the
    conversation. Offline, synthetic graph."""
    from types import SimpleNamespace

    from agents import reasoning_context as rc
    from agents.orchestrator import AgenticPipeline
    from agents.reasoning_context import build_reasoning_context

    child = {"granularity": "child"}
    props = {"year_min": 1840, "year_max": 1852, "top_authors": ["A. Autor"],
             "source_categories": ["politik"],
             "topics_normalized": ["revolution 1848/49", "wahlberichte"]}
    pooled = {"year_min": 1700, "year_max": 1900, "top_authors": ["P. Autor"],
              "source_categories": ["vermischtes"],
              "topics_normalized": ["gepoolt"]}
    nodes = {
        "P1": {"concept_de": "Regionalgeschichte", "definition": "DEF-P1",
               **pooled},
        "P2": {"concept_de": "Wirtschaftsgeschichte", "definition": "DEF-P2"},
        "P3": {"concept_de": "Astronomie"},
        "C1": {**child, "concept_de": "Zeitungsausgabe",
               "parent_concept": "P1", "definition": "DEF-C1", **props},
        "C2": {**child, "concept_de": "Chronik", "parent_concept": "P1",
               "definition": "DEF-C2"},
        "C3": {**child, "concept_de": "Handel", "parent_concept": "P2",
               "definition": "DEF-C3"},
        "C5": {**child, "concept_de": "Leerthema", "parent_concept": "P1",
               "definition": "DEF-C5"},
    }
    files = {"a.md": ["P1", "C1"], "b.md": ["P1", "C2"],
             "c.md": ["P2", "C3"], "d.md": ["P2"]}
    snap = SimpleNamespace(
        nodes=nodes, file_to_nodes=files,
        causal_out={
            "P2": [("P1", "ENABLES", 0.9167, {"co_peak_decades": [1840]})],
            "P1": [("P2", "INFLUENCES", 0.75, {})],
            "P3": [("P1", "CAUSES", 1.0, {})],
        },
        related={"P1": [("P2", 0.7, {"source": "P1", "target": "P2"})]},
    )
    graph = {
        "causal_direction": "causes",
        "walk": {"node_mass": {"P1": 0.15, "C1": 0.031, "C2": 0.012,
                               "P2": 0.0151, "P3": 0.02},
                 "trajectory": [{"source": "P2", "target": "P1",
                                 "rel": "ENABLES"}]},
        "reflected_children": [{"concept_id": "C1"}],
        "child_weights": {"C1": 0.41, "C2": 0.33},
    }

    def chunk(f, i, ci=0):
        return {"id": f, "chunk_index": ci, "quality": 4,
                "score": 1.0 - i / 10, "text_chunk": f"T-{f}#{ci}",
                "chunk_summary": f"Sum-{f}", "topics": [f"Thema-{f}"]}

    # round-robin order a, c, b, d, e (T1) with T2's a#1 second; the
    # display regroups T1 by meta-theme and concept
    todo_results = [
        {"todo": "Wie kam es zu X?", "graph": graph,
         "chunks": [chunk(f, i) for i, f in enumerate(
             ["a.md", "c.md", "b.md", "d.md", "e.md"])]},
        {"todo": "Und danach?", "graph": {}, "chunks": [chunk("a.md", 0, 1)]},
    ]

    def card(fp):
        return {"title": f"Titel-{fp}", "author": "Verf", "year": "1848",
                "category": "politik", "description": f"Beschreibung-{fp}"}

    best = AgenticPipeline._best_chunks(todo_results, fair_select=True)
    check("graphctx:evidence chunks carry the TODO they were kept for",
          [c["todo_index"] for c in best] == [0, 1, 0, 0, 0, 0])
    saved = rc._RATIONALES
    rc._RATIONALES = {("P2", "ENABLES", "P1"): "WHY-P2-P1"}
    try:
        ctx = build_reasoning_context(todo_results, best, snap,
                                      excerpt=lambda c: c["text_chunk"],
                                      file_card=card)
    finally:
        rc._RATIONALES = saved
    got = [(a["child"], a["parent"]) for a in ctx.anchors]
    check("graphctx:display order sub-question → meta-theme → concept → "
          "work; [n] = display position",
          ctx.order == [0, 3, 2, 4, 5, 1]
          and got == [("C1", "P1"), ("C2", "P1"), ("C3", "P2"), (None, "P2"),
                      (None, None), ("C1", "P1")]
          and [a["number"] for a in ctx.anchors] == [1, 2, 3, 4, 5, 6],
          f"{ctx.order} {got}")
    t, r = ctx.text, ctx.relations
    check("graphctx:only themes holding chunks; no meta-theme definition or "
          "pooled property",
          "Meta-theme: Regionalgeschichte" in t
          and "Meta-theme: Wirtschaftsgeschichte" in t
          and "Astronomie" not in t + r and "Leerthema" not in t
          and "DEF-P1" not in t and "DEF-P2" not in t
          and "P. Autor" not in t and "gepoolt" not in t
          and "Without a meta-theme:" in t, t[:300])
    check("graphctx:meta-theme → concept (definition, properties) → work → "
          "labelled chunk",
          t.index("Sub-question 1: Wie kam es zu X?")
          < t.index("Meta-theme: Regionalgeschichte")
          < t.index("  Concept: Zeitungsausgabe\n")
          < t.index("Definition: DEF-C1")
          < t.index("Time period 1840–1852; Authors: A. Autor; Genres: "
                    "politik; Topics/Events: revolution 1848/49, wahlberichte")
          < t.index("- Work «Titel-a.md» (Verf, 1848, politik)")
          < t.index("Topics of the work: Thema-a.md")
          < t.index("[1] «Regionalgeschichte» › «Zeitungsausgabe»")
          < t.index("T-a.md#0")
          and "Works directly under the meta-theme:" in t
          and "[4] «Wirtschaftsgeschichte»\n" in t
          and "[5] (no meta-theme)" in t)
    check("graphctx:no walk masses, weights, codes, descriptions or "
          "summaries",
          "walk" not in t.lower() and "mass" not in t.lower()
          and "Relevanz" not in t and "W1" not in t and "O1" not in t
          and "Beschreibung" not in t and "Sum-" not in t)
    check("graphctx:a concept shown before is named only",
          t.index("Sub-question 2: Und danach?")
          < t.index("Concept: Zeitungsausgabe (defined above)")
          < t.index("[6] «Regionalgeschichte» › «Zeitungsausgabe»")
          and t.count("Definition: DEF-C1") == 1)
    check("graphctx:parent links between chunk-holding meta-themes, with "
          "meaning, direction, chunks and rationale",
          r.index("- enables: A made B possible") < r.index("- influences:")
          < r.index("- is related to: A and B treat related subject matter")
          < r.index("«Wirtschaftsgeschichte» enables «Regionalgeschichte» — "
                    "connects [3], [4] with [1], [2], [6]. Why: WHY-P2-P1")
          and "«Regionalgeschichte» influences «Wirtschaftsgeschichte» — "
              "connects [1], [2], [6] with [3], [4]." in r
          and "«Regionalgeschichte» is related to «Wirtschaftsgeschichte»" in r
          and r.count("Why:") == 1 and "- causes:" not in r
          and "durchlaufen" not in r, r)
    bare = SimpleNamespace(nodes=nodes, file_to_nodes=files, causal_out={})
    ctx0 = build_reasoning_context(todo_results, best, bare,
                                   excerpt=lambda c: c["text_chunk"],
                                   file_card=card)
    check("graphctx:no link between the chunks' meta-themes is said so",
          ctx0.relations.endswith("- none: the meta-themes of these chunks "
                                  "are not connected."), ctx0.relations)
    pipe = AgenticPipeline.__new__(AgenticPipeline)
    history = [{"query": "Vorfrage", "answer": "Vorantwort"}]
    sys1, usr1 = AgenticPipeline._generation_prompts(
        pipe, "Frage?", best, history, None, ctx)
    sys0, usr0 = AgenticPipeline._generation_prompts(
        pipe, "Frage?", best, None)
    check("graphctx:system prompt = question, conversation, relations, "
          "rules; user prompt = the grouped chunks; no ontology wording",
          sys1.index("The question to answer:\n«Frage?»")
          < sys1.index("Question 1: Vorfrage\nAnswer 1: Vorantwort")
          < sys1.index("The meta-themes of the chunks are connected")
          < sys1.index("How to answer:")
          and "invent no other connections" in sys1
          and "never cite them with [n]" in sys1
          and "Answer in German" in sys1
          and usr1.startswith("Question: Frage?\n\nSub-question 1:")
          and "ontolog" not in (sys1 + usr1).lower()
          and "Meta-theme" not in sys0 + usr0 and "Textauszüge" in usr0)


def verify_v2_snapshot():
    """v2 (Enhanced-Ontology.md §14): the flat ablation arm reads the frozen
    snapshot out/v2 locally — 66 parents, no children, its 23 causal links
    (22 INFLUENCES + 1 PRECONDITION_OF), no RELATES_TO; the files match the
    manifest hashes; every member file has a Description point; the
    Generator's reasoning context reads the v2 nodes."""
    import hashlib

    from qdrant_client import QdrantClient

    from agents import graph_walk as gw
    from agents.reasoning_context import NODES_ARTIFACT
    from agents.vector_retriever_agent import description_payloads

    store = gw.GraphStore()
    snap = store.snapshot()
    check("v2:local snapshot out/v2, no Neo4j driver",
          store.driver is None and gw.V2_SNAPSHOT_DIR == PIPE_OUT / "v2")
    check("v2:66 parents, no children",
          len(snap.nodes) == len(snap.parents) == 66 and not snap.children
          and not snap.children_of,
          f"{len(snap.parents)} parents, {len(snap.children)} children")
    rels = Counter(e["rel"] for e in snap.edges)
    check("v2:23 causal links (22 INFLUENCES + 1 PRECONDITION_OF), "
          "no RELATES_TO",
          rels == Counter({"INFLUENCES": 22, "PRECONDITION_OF": 1})
          and not snap.related, str(dict(rels)))
    manifest = json.loads((gw.V2_SNAPSHOT_DIR / "manifest.json").read_text())
    names = (manifest["node_artifact"], manifest["edge_artifact"])
    check("v2:node and link artifacts match the manifest (sha256)",
          all(hashlib.sha256((gw.V2_SNAPSHOT_DIR / n).read_bytes()).hexdigest()
              == manifest["artifacts"][n]["sha256"] for n in names),
          ", ".join(names))
    client = QdrantClient(url=os.getenv("QDRANT_URL"),
                          api_key=os.getenv("QDRANT_API_KEY"), timeout=120)
    described = set(description_payloads(
        client, os.getenv("QDRANT_DESCRIPTIONS_COLLECTION", "descriptions")))
    missing = set(snap.file_to_nodes) - described
    check("v2:every member file has a Description point (join key)",
          not missing, f"{len(snap.file_to_nodes)} files, "
          f"{len(missing)} missing")
    check("v2:reasoning context reads the v2 nodes",
          NODES_ARTIFACT == PIPE_OUT / "v2/meta_theme_nodes.json",
          str(NODES_ARTIFACT.relative_to(REPO_ROOT)))


def verify_v2_flat_lane():
    """v2 through the live walk and agent code: a link passes d ×
    agreement_score of its share and dissipates the rest; redistribute
    equals dissipate (no children); the agent has no sub-theme to reflect
    on, so Stage 5 is skipped and the graph lane's files are the walk's
    top-k, which become the Layer-2 prior with no Layer-1 call. Offline:
    synthetic file cosines, stub agents."""
    import hashlib
    from types import SimpleNamespace

    from agents import graph_walk as gw
    from agents.graph_retriever_agent import GraphRetrieverAgent
    from agents.orchestrator import AgenticPipeline

    store = gw.GraphStore()
    snap = store.snapshot()
    walker = gw.GraphWalker(store)
    d = gw.DAMPING
    bad, n_links = [], 0
    for p, outs in sorted(snap.causal_out.items()):
        m = walker.ppr([p], direction="none")
        for tgt, _rel, a, _e in outs:
            n_links += 1
            want = (1 - d) * d * a / len(outs)
            if abs(m.get(tgt, 0.0) - want) > 1e-12:
                bad.append(f"{p}->{tgt}")
    check("v2:each link passes (1-d)·d·agreement/n_out of the seed's mass "
          "(the rest dissipates)", not bad and n_links == 23,
          f"{n_links} links" + (f", off: {bad[:3]}" if bad else ""))
    same = all(walker.ppr([p], link_loss="redistribute")
               == walker.ppr([p], link_loss="dissipate") for p in snap.parents)
    check("v2:redistribute equals dissipate on every seed (no children)", same)

    def fake_cos(fp: str) -> float:
        h = int(hashlib.md5(fp.encode()).hexdigest()[:8], 16)
        return 0.05 + 0.55 * (h / 0xFFFFFFFF)

    seed = "christian-theology"
    qcos = {fp: fake_cos(fp) for fp in snap.file_to_nodes}
    masses = walker.ppr([seed], direction="none")
    agent = GraphRetrieverAgent(store=store, walker=walker,
                                vector_nomination=False)
    pool = agent._reflection_pool(snap, masses, {})
    analysis, method = agent.select_files("Q", [], snap, {})
    walk = gw.WalkResult(
        node_mass=masses, seed_ids=[seed], boosted_children=[],
        file_scores=gw.GraphWalker.files_from_masses(snap, masses,
                                                     file_weight=qcos),
        method="local_ppr", elapsed_ms=0.0, trajectory=[])
    ranked = agent._selected_ranking(walk, analysis, 30)
    top = [fp for fp, _ in sorted(walk.file_scores.items(),
                                  key=lambda kv: (-kv[1], kv[0]))[:30]]
    check("v2:no sub-theme to reflect on → Stage 5 skipped, the walk's "
          "top-30 are the graph lane's files",
          pool == [] and analysis == {} and method == "skipped"
          and [r["filepath"] for r in ranked] == top and len(top) == 30,
          f"{len(walk.file_scores)} scored files, seed {seed}")

    calls = []
    va = SimpleNamespace(prior_top_k=40,
                         layer1=lambda *a, **kw: calls.append(kw) or ([], None))
    pipe = SimpleNamespace(graph_lane=True, vector_agent=va,
                           PRIOR_RRF_K=AgenticPipeline.PRIOR_RRF_K,
                           _todo_decades=AgenticPipeline._todo_decades)
    gr = SimpleNamespace(ranked_files=ranked, decade_filter=None)
    files, _w, info, l1 = AgenticPipeline._prior(pipe, "Q", gr)
    check("v2:the walk's files are the prior — no fusion, no Layer-1 call",
          files == top and info["source"] == "graph_picks"
          and not calls and not l1, f"{len(files)} prior files")


def main():
    print("=" * 70)
    print(f"Part F — pipeline verification (ONTOLOGY_GRAPH={ONTOLOGY_GRAPH})")
    print("=" * 70)
    suite = (
        verify_qdrant, verify_neo4j, verify_join_key, verify_ppr,
        verify_stage5, verify_decade_filter, verify_author_filter,
        verify_source_todos, verify_todo_dependencies, verify_l2_root_fixes,
        verify_lever_fixes, verify_causal_steering, verify_relates_to,
        verify_agreement_dissipation,
        verify_query_weights,
        verify_reranker, verify_tier2, verify_prior_filter,
        verify_chunk_summaries, verify_crag_triage,
        verify_reasoning_context, verify_layer1_and_prior, verify_probe_gates,
        verify_raw_index, verify_ctx_index,
    )
    if ONTOLOGY_GRAPH == "v2":
        # the flat v2 snapshot is local and childless: no Neo4j checks, and
        # the two checks that walk the real sub-themes give way to the v2 ones
        skip = {verify_neo4j, verify_join_key, verify_ppr, verify_query_weights}
        suite = tuple(fn for fn in suite if fn not in skip) + (
            verify_v2_snapshot, verify_v2_flat_lane)
    for fn in suite:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            check(f"{fn.__name__} (suite)", False, str(exc)[:200])
    n_pass = sum(1 for _, ok, _ in CHECKS if ok)
    print("-" * 70)
    print(f"{n_pass}/{len(CHECKS)} checks passed")
    sys.exit(0 if n_pass == len(CHECKS) else 1)


if __name__ == "__main__":
    main()

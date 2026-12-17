"""Cross-theme analysis of eval_v7: do the arms of the
v2, v4.3 and vector-only ablation (ab_walk_gold_v2.py)
find and connect gold documents from different themes?"""

from __future__ import annotations

import json
import random
import statistics as st
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
GOLD = REPO_ROOT / "eval" / "eval_v7.jsonl"
ARM_RESULTS = REPO_ROOT / "eval" / "test" / "results" / "ab_walk_gold_v2.json"
OUT = REPO_ROOT / "eval" / "test" / "results" / "ab_crosstheme_v7.json"
NODES = REPO_ROOT / "visualization" / "concept_pipeline" / "out" / "v4_nodes.json"

ARMS = ["v43-graph-lane+T2", "v43-graph-lane", "vector-only+T2", "vector-only",
        "v2-walk-own-links", "v43-walk-cut"]
METRICS = ["file_p", "file_r", "file_f1", "chunk_r", "chunk_f1", "n_sel_docs",
           "all_theme_docs", "all_theme_chunks", "chunk_theme_cov"]
CONTRASTS = [("v43-graph-lane", "vector-only"),
             ("v43-graph-lane+T2", "vector-only+T2"),
             ("v43-graph-lane", "v2-walk-own-links"),
             ("v43-graph-lane", "v43-walk-cut")]


def _split(v) -> list[str]:
    return v if isinstance(v, list) else [x for x in str(v).split("|") if x]


def _theme_of() -> dict[str, str]:
    """Map each document path to its v4.3 theme."""
    nodes = json.load(NODES.open())["nodes"]
    return {f: n["concept_id"] for n in nodes if "__" not in n["concept_id"]
            for f in n["member_filepaths"]}


THEME = _theme_of()


def _theme(path: str) -> str:
    return THEME.get(path, "<no theme>")


def load_gold() -> dict[str, dict]:
    gold = {}
    for line in GOLD.open(encoding="utf-8"):
        r = json.loads(line)
        files, chunks = _split(r["gold_files"]), _split(r["gold_chunk_ids"])
        gold[r["id"]] = {"files": files, "chunks": chunks,
                         "themes": sorted({_theme(f) for f in files}),
                         "question_type": r["question_type"],
                         "hops": r["hops"], "path": r["ontology_path_kind"]}
    return gold


def item_metrics(gold: dict, arm_row: dict) -> dict:
    fin = arm_row["final"]
    sel = set(arm_row.get("selected_chunks") or [])
    sel_docs = {s.split("#")[0] for s in sel}
    themes = set(gold["themes"])
    doc_t = {_theme(f) for f in gold["files"] if f in sel_docs}
    chunk_t = {_theme(c.split("#")[0]) for c in gold["chunks"] if c in sel}
    return {"file_p": fin["files"]["precision"], "file_r": fin["files"]["recall"],
            "file_f1": fin["files"]["f1"], "chunk_r": fin["chunks"]["recall"],
            "chunk_f1": fin["chunks"]["f1"], "n_sel_docs": len(sel_docs),
            "all_theme_docs": int(doc_t == themes),
            "all_theme_chunks": int(chunk_t == themes),
            "chunk_theme_cov": len(chunk_t) / len(themes)}


def paired(a: list[float], b: list[float], n_boot: int = 20000) -> dict:
    d = [x - y for x, y in zip(a, b)]
    rnd = random.Random(1)
    boots = sorted(st.mean(rnd.choices(d, k=len(d))) for _ in range(n_boot))
    wins, losses = sum(v > 0 for v in d), sum(v < 0 for v in d)
    p = None
    if wins + losses:
        try:
            from scipy.stats import wilcoxon
            p = round(float(wilcoxon(a, b).pvalue), 4)
        except Exception:  # noqa: BLE001
            p = None
    return {"mean_diff": round(st.mean(d), 3),
            "ci95": [round(boots[int(.025 * n_boot)], 3),
                     round(boots[int(.975 * n_boot)], 3)],
            "wins": wins, "losses": losses, "wilcoxon_p": p}


def main() -> None:
    gold = load_gold()
    rows = {r["id"]: r for r in json.load(ARM_RESULTS.open())["rows"]}
    per = defaultdict(dict)
    for qid, g in gold.items():
        for arm in ARMS:
            per[qid][arm] = item_metrics(g, rows[qid][arm])
    cross = sorted(q for q, g in gold.items() if len(g["themes"]) >= 2)
    within = sorted(q for q in gold if q not in cross)
    subsets = {"cross_theme": cross, "within_theme": within, "all": sorted(gold)}
    means = {name: {arm: {m: round(st.mean(per[q][arm][m] for q in ids), 3)
                          for m in METRICS} for arm in ARMS}
             for name, ids in subsets.items()}
    tests = {f"{a} vs {b}": {m: paired([per[q][a][m] for q in cross],
                                       [per[q][b][m] for q in cross])
                             for m in METRICS}
             for a, b in CONTRASTS}
    out = {"source": str(ARM_RESULTS.relative_to(REPO_ROOT)), "k": 10,
           "subsets": {k: len(v) for k, v in subsets.items()},
           "cross_theme_items": {q: {"themes": gold[q]["themes"],
                                     "hops": gold[q]["hops"],
                                     "path": gold[q]["path"],
                                     "question_type": gold[q]["question_type"]}
                                 for q in cross},
           "means": means, "tests_cross_theme": tests,
           "per_item": {q: per[q] for q in sorted(per)}}
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for name in subsets:
        print(f"\n{name} (n={len(subsets[name])})")
        print(f"{'arm':20s}" + "".join(f"{m:>17s}" for m in METRICS))
        for arm in ARMS:
            print(f"{arm:20s}" + "".join(f"{means[name][arm][m]:17.3f}"
                                         for m in METRICS))
    print("\ncross-theme contrasts (mean diff [CI], W/L, p):")
    for c, ms in tests.items():
        for m in ("file_p", "file_f1", "chunk_r", "all_theme_chunks"):
            t = ms[m]
            print(f"  {c:40s} {m:12s} {t['mean_diff']:+.3f} {t['ci95']} "
                  f"{t['wins']}/{t['losses']} p={t['wilcoxon_p']}")
    print(f"\nwritten {OUT.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()

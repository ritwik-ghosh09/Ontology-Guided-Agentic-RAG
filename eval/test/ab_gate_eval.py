"""A/B gate evaluation (Round 2 levers, gpt-oss-120b, 15-row stratified subset).

OFF arm: eval/test/results/archive_pre_v6/gpt-oss-120b_pre_levers.jsonl
ON  arm: eval/test/results/gpt-oss-120b.jsonl (levers ON, judge ON)

Gates (locked with user, see eval/IMPLEMENTATION_TRACE.md Round 2):
  G1  per-metric family <=0.02 abs drop (all metric families)
  G2  no question_type regression (per-type means, <=0.02 drop)
  G3  Komplexes Schließen: files_f1 + answer_correctness/faithfulness
      (Fix 1 sentinels) must not drop
  G4  Easy rows (Fix 2): children metrics untouched (<=0.02 drop)
  G5  seeds_recall must not decrease (Fix 3)
  G6  boolean rows all scored (Fix 4: boolean_accuracy non-null on every
      Boolesche-Logik row)
"""
from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OFF = REPO / "eval/test/results/archive_pre_v6/gpt-oss-120b_pre_levers.jsonl"
ON = REPO / "eval/test/results/gpt-oss-120b.jsonl"
IDS_FILE = Path("/tmp/opencode/ab15_ids.txt")

METRIC_FAMILIES = [
    "seeds_f1", "seeds_precision", "seeds_recall",
    "children_f1", "children_precision", "children_recall",
    "relations_f1", "relations_precision", "relations_recall",
    "files_f1", "files_precision", "files_recall",
    "files_hit_rate_at_k", "files_mrr",
    "evidence_f1", "evidence_precision", "evidence_recall",
    "answer_correctness", "coverage", "faithfulness",
    "context_relevance",
]


def load(path: Path, ids: list[str]) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    for line in path.open(encoding="utf-8"):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("id") in ids and not r.get("error"):
            rows[r["id"]] = r  # last non-error occurrence wins
    return rows


def mean_metric(rows: dict[str, dict], metric: str,
                only: set[str] | None = None) -> tuple[float, int]:
    vals = [r["scores"][metric] for r in rows.values()
            if metric in r.get("scores", {})
            and isinstance(r["scores"][metric], (int, float))
            and (only is None or r["question_type"] in only)]
    return (statistics.mean(vals), len(vals)) if vals else (0.0, 0)


def main() -> int:
    ids = [x.strip() for x in IDS_FILE.read_text().split(",")]
    off = load(OFF, ids)
    on = load(ON, ids)
    missing = [i for i in ids if i not in on]
    if missing:
        print(f"ON arm incomplete: {len(missing)} ids missing ({missing[:3]}...)")
        return 2
    print(f"OFF arm rows (of 15): {len(off)}   ON arm rows: {len(on)}\n")

    fails: list[str] = []

    # G1 — per-metric families
    print("G1  per-metric means (OFF -> ON, delta):")
    for m in METRIC_FAMILIES:
        o, no = mean_metric(off, m)
        n, nn = mean_metric(on, m)
        if no == 0 or nn == 0:  # not applicable in this subset
            continue
        d = n - o
        flag = "  **DROP>0.02**" if d < -0.02 else ""
        print(f"  {m:26s} {o:.3f} (n={no:2d}) -> {n:.3f} (n={nn:2d})  {d:+.3f}{flag}")
        if d < -0.02:
            fails.append(f"G1: {m} dropped {d:+.3f}")

    # G2 — per-question_type
    types = {r["question_type"] for r in on.values()}
    print("\nG2  per-question_type (key metrics):")
    for t in sorted(types):
        print(f"  --- {t} ---")
        for m in ["seeds_f1", "children_f1", "files_f1", "relations_f1",
                  "answer_correctness", "faithfulness"]:
            o, no = mean_metric(off, m, {t})
            n, nn = mean_metric(on, m, {t})
            if no == 0:
                continue
            d = n - o
            flag = "  **DROP>0.02**" if d < -0.02 else ""
            print(f"  {m:26s} {o:.3f} (n={no:2d}) -> {n:.3f} (n={nn:2d})  {d:+.3f}{flag}")
            if d < -0.02:
                fails.append(f"G2: {t}/{m} dropped {d:+.3f}")

    # G3 — Komplexes sentinels
    print("\nG3  Komplexes sentinels (Fix 1):")
    KX = {"Komplexes Schließen"}
    for m in ["files_f1", "answer_correctness", "faithfulness"]:
        o, _ = mean_metric(off, m, KX)
        n, _ = mean_metric(on, m, KX)
        d = n - o
        flag = "  **REGRESSION**" if d < 0 else ""
        print(f"  {m:26s} {o:.3f} -> {n:.3f}  {d:+.3f}{flag}")
        if d < 0:
            fails.append(f"G3: Komplexes/{m} dropped {d:+.3f}")

    # G4 — Easy rows untouched (Fix 2 sentinel: children)
    print("\nG4  Easy children (Fix 2 sentinel):")
    EZ = {r["id"]: r for r in on.values() if r.get("difficulty") == "Easy"}
    EZ_OFF = {r["id"]: r for r in off.values() if r.get("difficulty") == "Easy"}
    for m in ["children_f1", "children_recall", "files_f1"]:
        vals_on = [r["scores"][m] for r in EZ.values()
                   if isinstance(r.get("scores", {}).get(m), (int, float))]
        vals_off = [r["scores"][m] for r in EZ_OFF.values()
                    if isinstance(r.get("scores", {}).get(m), (int, float))]
        if not vals_on or not vals_off:
            print(f"  {m:26s} (no Easy rows with this metric in subset)")
            continue
        o, n = statistics.mean(vals_off), statistics.mean(vals_on)
        d = n - o
        flag = "  **DROP>0.02**" if d < -0.02 else ""
        print(f"  {m:26s} {o:.3f} (n={len(vals_off)}) -> {n:.3f} (n={len(vals_on)})  {d:+.3f}{flag}")
        if d < -0.02:
            fails.append(f"G4: Easy/{m} dropped {d:+.3f}")

    # G5 — seeds_recall must not decrease
    o, _ = mean_metric(off, "seeds_recall")
    n, _ = mean_metric(on, "seeds_recall")
    d = n - o
    print(f"\nG5  seeds_recall (global): {o:.3f} -> {n:.3f}  {d:+.3f}"
          + ("  **DECREASED**" if d < 0 else ""))
    if d < 0:
        fails.append(f"G5: seeds_recall decreased {d:+.3f}")

    # G6 — boolean rows all scored
    print("\nG6  boolean rows (Fix 4):")
    bad = [i for i, r in on.items()
           if r["question_type"] == "Boolesche Logik"
           and not isinstance(r.get("scores", {}).get("boolean_accuracy"),
                              (int, float))]
    scored = [r for r in on.values()
              if r["question_type"] == "Boolesche Logik"]
    accs = [r["scores"]["boolean_accuracy"] for r in scored
            if isinstance(r.get("scores", {}).get("boolean_accuracy"),
                         (int, float))]
    print(f"  Boolesche rows: {len(scored)}, scored: {len(accs)}, "
          f"boolAcc mean: {statistics.mean(accs) if accs else 'n/a'}")
    off_accs = [r["scores"]["boolean_accuracy"] for r in off.values()
                if r["question_type"] == "Boolesche Logik"
                and isinstance(r.get("scores", {}).get("boolean_accuracy"),
                               (int, float))]
    if off_accs:
        print(f"  OFF boolAcc mean: {statistics.mean(off_accs)}")
    if bad:
        fails.append(f"G6: boolean unscored rows: {bad}")

    print("\n" + "=" * 60)
    if fails:
        print(f"GATE RESULT: FAIL ({len(fails)} violation(s))")
        for f in fails:
            print(f"  - {f}")
        return 1
    print("GATE RESULT: PASS — all gates clear; proceed to full 60-row re-run")
    return 0


if __name__ == "__main__":
    sys.exit(main())

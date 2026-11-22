"""Did a run cross the gold parent link to reach the target-side evidence?
(eval_v7_ext rule 6, 2026-11-07; also reads the eval_v7 cross-link items.)

Per cross-link item (gold relation ``source -REL-> target`` in
``gold_evidence_relations``) and per TODO of the capture:
  walked     the TODO's walk trajectory holds the link (source → target)
  seeded     which link ends the TODO seeded
  delivered  the TODO's Tier-2-passed chunks hold a gold chunk of the
             target-side document

Item level:
  link_walked     some TODO walked the link
  link_delivered  a TODO walked the link and delivered target-side gold
  link_required   ... and that TODO did not seed the target parent: the
                  evidence came through the link alone
  target_found    a target-side gold chunk is in the final selection

No LLM call; reads the raw captures of ``run_v7.py``.

Usage:
  .venv/bin/python eval/test/link_traversal_v7.py \\
      --captures eval/test/results/gpt-oss-120b_v7_ext.raw.jsonl \\
      [--dataset eval/eval_v7_ext.jsonl]
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
REL_RE = re.compile(r"^(.+?)-(INFLUENCES|ENABLES|CAUSES|PRECONDITION_OF|RELATES_TO)->(.+)$")


def _link(row: dict) -> tuple[str, str, str] | None:
    for part in (row.get("gold_evidence_relations") or "").split("|"):
        m = REL_RE.match(part.strip())
        if m:
            return m.group(1), m.group(2), m.group(3)
    return None


def _target_chunks(row: dict, target: str) -> set[str]:
    """Gold chunks of the document that sits under the target parent."""
    kids = [c for c in (row.get("gold_child_concepts") or "").split("|")
            if c.startswith(target + "__")]
    files = {c["file"] for c in row.get("contexts") or [] if c.get("node") in kids}
    return {c for c in (row.get("gold_chunk_ids") or "").split("|")
            if c.partition("#")[0] in files}


def traversal(capture: dict, row: dict) -> dict | None:
    link = _link(row)
    if not link:
        return None
    src, rel, tgt = link
    gold_t = _target_chunks(row, tgt)
    todos = []
    for i, tr in enumerate(capture.get("todo_results") or []):
        walk = (tr.get("graph") or {}).get("walk") or {}
        seeds = set(walk.get("seed_ids") or [])
        walked = any(e.get("source") == src and e.get("target") == tgt
                     and e.get("rel") == rel for e in walk.get("trajectory") or [])
        passed = {f"{c['id']}#{c['chunk_index']}" for c in tr.get("chunks") or []
                  if c.get("pass", True)}
        todos.append({"todo": i, "walked": walked, "seeded_source": src in seeds,
                      "seeded_target": tgt in seeds,
                      "delivered": bool(passed & gold_t)})
    return {
        "id": row["id"], "link": f"{src}-{rel}->{tgt}",
        "link_walked": any(t["walked"] for t in todos),
        "link_delivered": any(t["walked"] and t["delivered"] for t in todos),
        "link_required": any(t["walked"] and t["delivered"] and not t["seeded_target"]
                             for t in todos),
        "target_found": bool(set(capture.get("selected_chunks") or []) & gold_t),
        "todos": todos,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--captures", type=Path, required=True)
    ap.add_argument("--dataset", type=Path, default=REPO_ROOT / "eval/eval_v7_ext.jsonl")
    a = ap.parse_args()
    gold = {json.loads(line)["id"]: json.loads(line)
            for line in a.dataset.open(encoding="utf-8") if line.strip()}
    rows = []
    for line in a.captures.open(encoding="utf-8"):
        r = json.loads(line)
        if r.get("id") in gold and r.get("capture"):
            t = traversal(r["capture"], gold[r["id"]])
            if t:
                rows.append(t)
    for t in rows:
        print(f"{t['id']}  walked {int(t['link_walked'])}  delivered "
              f"{int(t['link_delivered'])}  required {int(t['link_required'])}  "
              f"target found {int(t['target_found'])}  {t['link']}")
    n = len(rows) or 1
    print(" | ".join(f"{k} {sum(t[k] for t in rows) / n:.2f}" for k in
                     ("link_walked", "link_delivered", "link_required", "target_found"))
          + f"  (n={len(rows)})")


if __name__ == "__main__":
    main()

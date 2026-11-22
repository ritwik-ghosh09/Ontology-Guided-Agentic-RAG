"""Freeze link golds, shortlist sibling candidates, and publish checked items.

This controller reuses the existing generator and never relaxes its checks.
Run from the repository root with .venv/bin/python eval/v7ext_workflow.py.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path

import generate_dataset_v7_ext as ext

FROZEN = ext.EVAL_DIR / "_v7ext_frozen_links"
MANIFEST = FROZEN / "manifest.json"
PARTS = ("slot", "contexts", "item", "prompt", "check")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def accepted():
    return [s for s in ext._sids(need="item")
            if (ext._get(s, "check") or {}).get("problems") == []
            and ext._get(s, "check").get("fingerprint") == ext._fingerprint(s)]


def verify():
    manifest = read(MANIFEST)
    errors = [f"changed frozen source: {p}" for p, digest in manifest["source_sha256"].items()
              if not (ext.REPO_ROOT / p).exists() or sha(ext.REPO_ROOT / p) != digest]
    errors += [f"changed gold corpus file: {p}" for p, digest in manifest["corpus_sha256"].items()
               if not (ext.REPO_ROOT / p).exists() or sha(ext.REPO_ROOT / p) != digest]
    for rel, digest in manifest["snapshot_sha256"].items():
        if not (FROZEN / rel).exists() or sha(FROZEN / rel) != digest:
            errors.append(f"changed frozen snapshot: {rel}")
    if errors:
        raise SystemExit("\n".join(errors))
    return manifest


@contextlib.contextmanager
def selected_emission(sids, outdir):
    original_load = ext._load
    original_paths = ext.OUT_CSV, ext.OUT_JSONL, ext.REPORT_JSON
    ext._load = lambda only=None: original_load(sids)
    ext.OUT_CSV = outdir / "eval_v7_ext.csv"
    ext.OUT_JSONL = outdir / "eval_v7_ext.jsonl"
    ext.REPORT_JSON = outdir / "_v7ext_build_report.json"
    try:
        yield
    finally:
        ext._load = original_load
        ext.OUT_CSV, ext.OUT_JSONL, ext.REPORT_JSON = original_paths


def publish(initial=False, require_complete=False):
    manifest = verify()
    sids = manifest["slots"] if initial else accepted()
    if not set(manifest["slots"]) <= set(sids):
        raise SystemExit("A frozen link is missing from the accepted items")
    if require_complete:
        siblings = [s for s in sids if ext._get(s, "slot")["mode"] == "single-hop"]
        if len(sids) != 50 or len(siblings) != 33:
            raise SystemExit(f"Need 17 links + 33 checked siblings; have {len(sids)} total / {len(siblings)} siblings")
    # The generator validates fingerprints again. Publish only after every
    # frozen row has been compared, keeping existing exports intact on failure.
    with tempfile.TemporaryDirectory(prefix="v7ext-", dir=ext.EVAL_DIR) as tmp:
        target = Path(tmp)
        with selected_emission(sids, target):
            ext.emit()
        rows = [json.loads(line) for line in (target / "eval_v7_ext.jsonl").read_text().splitlines()]
        by_id = {r["slot_id"]: r for r in rows}
        frozen_rows = FROZEN / "rows.jsonl"
        if frozen_rows.exists():
            for line in frozen_rows.read_text().splitlines():
                row = json.loads(line)
                if by_id.get(row["slot_id"]) != row:
                    raise SystemExit(f"Frozen gold record changed: {row['slot_id']}")
        elif initial:
            shutil.copy2(target / "eval_v7_ext.jsonl", frozen_rows)
            manifest["snapshot_sha256"]["rows.jsonl"] = sha(frozen_rows)
            write(MANIFEST, manifest)
        else:
            raise SystemExit("Missing frozen row snapshot")
        chunks, events = {}, {}
        for row in rows:
            sid = row["slot_id"]
            event = row["anchor_event"].strip().casefold()
            if event in events:
                raise SystemExit(f"Duplicate event: {sid} / {events[event]}")
            events[event] = sid
            for cid in row["gold_chunk_ids"].split("|"):
                if cid in chunks:
                    raise SystemExit(f"Reused gold chunk: {sid} / {chunks[cid]} / {cid}")
                chunks[cid] = sid
        verify()
        for name in ("eval_v7_ext.jsonl", "eval_v7_ext.csv", "_v7ext_build_report.json"):
            (target / name).replace(ext.EVAL_DIR / name)
    print(f"Published {len(sids)} checked items; all 17 frozen rows and source parts unchanged")


def freeze():
    if MANIFEST.exists():
        verify()
        print("Existing freeze verified; refusing to replace its baseline")
        return
    sids = [s for s in accepted() if ext._get(s, "slot")["mode"] == "link"]
    if len(sids) != 17:
        raise SystemExit(f"Expected 17 accepted links, found {len(sids)}")
    FROZEN.mkdir(exist_ok=True)
    manifest = {"slots": sids, "source_sha256": {}, "corpus_sha256": {}, "snapshot_sha256": {},
                "scope": "Complete source parts and exported rows, including all gold files, seeds, children, relations, chunks, evidence, decompositions, answers and key points"}
    for sid in sids:
        dst = FROZEN / "parts" / sid
        dst.mkdir(parents=True, exist_ok=True)
        for name in PARTS:
            src = ext.PARTS_DIR / sid / f"{name}.json"
            shutil.copy2(src, dst / src.name)
            manifest["source_sha256"][str(src.relative_to(ext.REPO_ROOT))] = sha(src)
            manifest["snapshot_sha256"][str((dst / src.name).relative_to(FROZEN))] = sha(dst / src.name)
        for c in ext._get(sid, "contexts"):
            manifest["corpus_sha256"][c["file"]] = sha(ext.REPO_ROOT / c["file"])
    for name in ("eval_v7_ext.jsonl", "eval_v7_ext.csv", "_v7ext_build_report.json"):
        src = ext.EVAL_DIR / name
        if src.exists():
            dst = FROZEN / ("previous_" + name)
            shutil.copy2(src, dst)
            manifest["snapshot_sha256"][dst.name] = sha(dst)
    write(MANIFEST, manifest)
    publish(initial=True)


def shortlist():
    manifest = verify()
    onto = ext.Onto4()
    occupied = {p for sid in ext._sids() for p in ext._get(sid, "slot")["parents"]}
    reserved = {c["chunk_id"] for sid in ext._sids() for c in ext._get(sid, "contexts", [])}
    parents = []
    for path in ext.REVIEW_DIR.glob("events_sib_*.md"):
        if path.name == "events_sib_index.md":
            continue
        pid = path.stem.removeprefix("events_sib_")
        records = []
        for block in re.split(r"^## ", path.read_text(), flags=re.M)[1:]:
            lines = block.splitlines()
            hits = re.findall(r"^- ([AB]) `([^`]+)` · ([^·]+) · ([^·]+) · (\d+) chars — (.*)$", block, re.M)
            if len(hits) != 2 or any(h[1] in reserved for h in hits):
                continue
            if any(re.search(r"Abonnement|Schiffsankünfte|Schiffsverbindungen|Buchanzeigen|Masthead|Inserate|Handelsanzeigen", h[5], re.I) for h in hits):
                continue
            records.append({"candidate": lines[0], "chunks": [{"id": h[1], "year": h[2].strip(), "child": h[3].strip(), "chars": int(h[4]), "summary": h[5]} for h in hits]})
        parents.append({"parent": pid, "children": len(onto.kids(pid)), "occupied": pid in occupied,
                        "usable_listed_pairs": len(records), "candidates": records})
    parents.sort(key=lambda r: (r["occupied"], -r["children"], -r["usable_listed_pairs"], r["parent"]))
    out = ext.REVIEW_DIR / "sibling_shortlist.json"
    write(out, {"frozen_links": manifest["slots"], "reserved_chunks": sorted(reserved), "parents": parents})
    lines = ["# Sibling shortlist", "", "Unused parents first, then descending child count; reserved gold chunks and obvious advertisement summaries excluded.", "", "| Parent | Children | Existing slot | Listed candidates |", "|---|---:|---|---:|"]
    lines += [f"| {r['parent']} | {r['children']} | {r['occupied']} | {r['usable_listed_pairs']} |" for r in parents]
    (ext.REVIEW_DIR / "sibling_shortlist.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:25]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["freeze", "verify", "shortlist", "publish"])
    ap.add_argument("--require-complete", action="store_true")
    args = ap.parse_args()
    if args.action == "freeze": freeze()
    elif args.action == "verify":
        m = verify(); print(f"Verified {len(m['slots'])} frozen links, {len(m['corpus_sha256'])} corpus files and all source parts")
    elif args.action == "shortlist": shortlist()
    else: publish(require_complete=args.require_complete)


if __name__ == "__main__":
    main()

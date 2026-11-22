"""Loader for the v6 evaluation sets (Evaluation.md Part V6).

Every scoring script reads the sets through ``load_v6``: the main set
(corpus-first, topic-linked multi-hop items) and the diagnostic set
(ontology-first traversal items), from their JSONL files (the CSVs carry
the same columns; JSONL keeps the decomposition and contexts structured).

    rows = load_v6("all")            # main + diagnostic
    rows = load_v6("main")
    rows = load_v6(path="my_subset.jsonl")
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = REPO_ROOT / "eval"
SETS = {"main": EVAL_DIR / "eval_main_v6.jsonl",
        "diagnostic": EVAL_DIR / "eval_diagnostic_v6.jsonl"}
QUESTION_TYPES = ["Faktentreue", "Boolesche Logik", "Komplexes Schließen",
                  "Kontextuelle Zusammenfassung", "Zeitlicher Vergleich",
                  "Unbeantwortbar"]
TYPE_SHORT = {"Faktentreue": "F", "Boolesche Logik": "B",
              "Komplexes Schließen": "K", "Kontextuelle Zusammenfassung": "Z",
              "Zeitlicher Vergleich": "T", "Unbeantwortbar": "U"}


def split(s) -> list[str]:
    if isinstance(s, list):
        return [x for x in s if x]
    return [x for x in (s or "").split("|") if x.strip()]


def _read(path: Path) -> list[dict]:
    if path.suffix == ".csv":
        with path.open(newline="", encoding="utf-8") as fh:
            return list(csv.DictReader(fh))
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _norm(r: dict) -> dict:
    """Parsed list fields next to the raw strings (the raw columns stay as
    in the files, so writers can echo them back)."""
    decomp = r.get("decomposition") or []
    if isinstance(decomp, str):
        try:
            decomp = json.loads(decomp) if decomp.strip() else []
        except json.JSONDecodeError:
            decomp = []
    r = dict(r)
    r.setdefault("set", "main" if str(r.get("id", "")).startswith("main-") else
                 "diagnostic")
    r["decomposition"] = decomp
    r["answerable"] = str(r.get("answerable", "true")).lower() != "false"
    r["_gold_files"] = split(r.get("gold_files"))
    r["_gold_chunks"] = split(r.get("gold_chunk_ids"))
    r["_context_chunks"] = split(r.get("context_chunk_ids"))
    r["_seeds"] = split(r.get("gold_seed_concepts"))
    r["_children"] = split(r.get("gold_child_concepts"))
    r["_person_names"] = split(r.get("person_names"))
    r["_context_years"] = [int(y) for y in split(r.get("context_years"))
                           if str(y).isdigit()]
    r["_decades_expected"] = [int(x) for x in
                              str(r.get("decade_filter_expected") or "").split(",")
                              if x.strip().isdigit()]
    r["_evidence"] = [e.strip() for e in str(r.get("evidence") or "").split("||")
                      if e.strip()]
    return r


def load_v6(which: str = "all", path: str | Path | None = None) -> list[dict]:
    """``which``: main | diagnostic | all. ``path`` overrides (one JSONL or
    CSV file in the v6 schema)."""
    if path:
        return [_norm(r) for r in _read(Path(path))]
    names = list(SETS) if which == "all" else [which]
    rows: list[dict] = []
    for n in names:
        if not SETS[n].exists():
            raise SystemExit(f"{SETS[n]} missing — build it with "
                             "eval/generate_dataset_v6.py --emit")
        rows += [_norm({**r, "set": r.get("set") or n}) for r in _read(SETS[n])]
    return rows

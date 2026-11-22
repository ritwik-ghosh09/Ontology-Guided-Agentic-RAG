"""Prepend each chunk's raw index to its ``### `` heading in dta_corpus.

    ### Einleitung und Figurenbeschreibung …   ->   ### #0 Einleitung und Figurenbeschreibung …

The number is the Layer-2 ``chunk_index`` — the ``#<n>`` suffix of the chunk
ids ``<file>#<n>`` used by the pipeline and the eval datasets (eval_v7
``gold_chunk_ids``, captures' ``selected_chunks``). It is 0-based and counts
only the headings ``ingestion.run_ingestion.parse_markdown`` turns into a
chunk: a ``### `` heading without body lines yields no chunk and stays
unnumbered. The scan below mirrors ``parse_markdown`` line by line (same
``str.splitlines``, same header / description handling) and is checked
against it per file; ``parse_markdown`` strips the prefix again, so chunk
summaries, ingestion and retrieval are unchanged.

Bytes outside the numbered headings are kept as they are (line endings
included). Idempotent: an existing ``#<n> `` prefix is replaced.

    .venv/bin/python data-processing/number_chunk_headings.py [--dry-run] [--limit N]
    .venv/bin/python data-processing/number_chunk_headings.py --strip   # undo
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from ingestion.run_ingestion import (  # noqa: E402
    _HDR_RE, _TITLE_RE, CHUNK_NO_RE, parse_markdown)

CORPUS = REPO / "dta_corpus"


def chunk_heading_lines(lines: list[str]) -> dict[int, int]:
    """Line number -> chunk index for the ``### `` lines that become chunks:
    ``parse_markdown``'s loop verbatim, recording where each chunk's heading
    sits instead of collecting its text."""
    out: dict[int, int] = {}
    in_description = False
    cur: int | None = None          # line number of the open heading
    body = False                    # parse_markdown's ``cur_body`` non-empty

    def flush() -> None:
        if cur is not None and body:
            out[cur] = len(out)

    i = 0
    while i < len(lines):
        line = lines[i]
        if _TITLE_RE.match(line):
            i += 1
            continue
        m = _HDR_RE.match(line)
        if m and not in_description:
            if m.group(1) == "Description":
                in_description = True
            i += 1
            continue
        if line.startswith("### "):
            flush()
            cur, body, in_description = i, False, False
            i += 1
            continue
        if in_description:
            if line.startswith("## "):
                in_description = False
                continue                # same line again, outside the description
        else:
            body = True
        i += 1
    flush()
    return out


def number_file(path: Path, strip: bool = False) -> tuple[str | None, int, int]:
    """New text (None if unchanged), numbered headings, unnumbered headings."""
    raw = path.read_bytes().decode("utf-8")          # strict: never rewrite mojibake
    lines = raw.splitlines(keepends=True)
    bare = raw.splitlines()                          # parse_markdown's lines
    assert len(bare) == len(lines)
    idx = {} if strip else chunk_heading_lines(bare)
    n_skip = 0
    for k, line in enumerate(bare):
        if not line.startswith("### "):
            continue
        rest = line[4:]
        m = CHUNK_NO_RE.match(rest.lstrip())
        if m:                                        # re-run: drop the old number
            rest = rest.lstrip()[m.end():]
        if k in idx:
            new = f"### #{idx[k]} {rest}"
        else:
            new = f"### {rest}"
            n_skip += not strip
        lines[k] = new + lines[k][len(line):]
    text = "".join(lines)
    return (None if text == raw else text), len(idx), n_skip


def check(rel: str, path: Path, text: str, n: int) -> None:
    """The numbered file parses into the same chunks, each heading carrying
    its own chunk index."""
    before = parse_markdown(rel)
    tmp = path.with_suffix(".md.numbering-check")
    tmp.write_bytes(text.encode("utf-8"))
    try:
        after = parse_markdown(str(tmp.relative_to(REPO)))
    finally:
        tmp.unlink()
    assert before and after and n == len(before.chunks), (rel, n, len(before.chunks))
    assert [(c.index, c.summary, c.text) for c in before.chunks] == \
        [(c.index, c.summary, c.text) for c in after.chunks], rel
    # the numbered headings, in order, are chunks 0..n-1 with their summaries
    heads = [ln[4:].strip() for ln in text.splitlines() if ln.startswith("### #")]
    assert [int(h[1:].split(None, 1)[0]) for h in heads] == list(range(n)), rel
    assert [CHUNK_NO_RE.sub("", h, count=1) for h in heads] == \
        [c.summary for c in before.chunks], rel


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--strip", action="store_true", help="remove the numbers")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    files = sorted(CORPUS.rglob("*.md"))[: a.limit]
    changed = chunks = skipped = 0
    bad: list[str] = []
    for p in files:
        rel = str(p.relative_to(REPO))
        try:
            text, n, s = number_file(p, a.strip)
        except UnicodeDecodeError:
            bad.append(rel)
            continue
        chunks += n
        skipped += s
        if text is None:
            continue
        if not a.strip:
            check(rel, p, text, n)
        changed += 1
        if not a.dry_run:
            p.write_bytes(text.encode("utf-8"))
    print(f"{len(files)} files, {changed} {'to change' if a.dry_run else 'changed'}, "
          f"{chunks} chunk headings numbered, {skipped} body-less headings "
          f"left unnumbered, {len(bad)} not valid UTF-8 (untouched): {bad[:5]}")


if __name__ == "__main__":
    main()

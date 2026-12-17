"""Character windows over the raw chunk text.

Some chunks are very long, so every step with a length limit
cuts the text into windows instead of cutting off the end.
"""

from __future__ import annotations

import re

WINDOW_CHARS = 4000     # ~1,000 jina/Qwen tokens of German (3.8 chars/token)
WINDOW_OVERLAP = 400
MAX_WINDOWS = 24

_WORD_RE = re.compile(r"\w{3,}", re.UNICODE)


def windows(
    text: str,
    size: int = WINDOW_CHARS,
    overlap: int = WINDOW_OVERLAP,
    max_windows: int = MAX_WINDOWS,
) -> list[str]:
    """Cut text into windows of at most size
    chars at whitespace (one window if it fits)."""
    text = text or ""
    if len(text) <= size:
        return [text]
    spans: list[tuple[int, int]] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = text.rfind(" ", start + size // 2, end)
            end = cut if cut > start else end
        spans.append((start, end))
        if end >= len(text):
            break
        nxt = text.find(" ", max(end - overlap, start + 1), end)
        start = nxt + 1 if nxt > start else end
    if len(spans) > max_windows:
        step = (len(spans) - 1) / (max_windows - 1)
        spans = [spans[round(i * step)] for i in range(max_windows)]
    return [text[a:b].strip() for a, b in spans]


def query_terms(query: str) -> set[str]:
    """Lower-cased content words (>= 3 letters) of a query."""
    return {w.lower() for w in _WORD_RE.findall(query or "")}


def best_windows(
    text: str, query: str, budget_chars: int,
    size: int = WINDOW_CHARS, overlap: int = WINDOW_OVERLAP,
) -> str:
    """Return the text if it fits the budget, else
    its windows that share the most query words."""
    text = text or ""
    if len(text) <= budget_chars:
        return text
    size = min(size, budget_chars)
    wins = windows(text, size=size, overlap=overlap, max_windows=10_000)
    terms = query_terms(query)
    scored = sorted(
        range(len(wins)),
        key=lambda i: (-len(terms & query_terms(wins[i])), i),
    )
    keep, used = [], 0
    for i in scored:
        if used + len(wins[i]) > budget_chars:
            continue
        keep.append(i)
        used += len(wins[i]) + 5
    if not keep:
        return wins[scored[0]][:budget_chars]
    return " […] ".join(wins[i] for i in sorted(keep))


def share_budget(lengths: list[int], total: int, floor: int = 0) -> list[int]:
    """Split total chars over texts of the given lengths.

    Short texts are kept whole and the longer ones share the rest
    evenly. No text gets less than floor (or its own length).
    """
    out = [0] * len(lengths)
    left, rest = total, len(lengths)
    for i in sorted(range(len(lengths)), key=lambda i: lengths[i]):
        out[i] = min(lengths[i], max(floor, left // rest))
        left -= out[i]
        rest -= 1
    return out

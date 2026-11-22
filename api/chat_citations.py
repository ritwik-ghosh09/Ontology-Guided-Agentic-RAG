"""Chat-only answer handling: citation reminder, reasoning-tag filter and
lexical citation backfill (no LLM call; the eval pipeline is untouched).

The Generator's rules already demand a ``[n]`` after every statement, but
models comply unevenly: some cite once per answer, some use other formats,
some (small models) not at all. The chat UI therefore

1. appends a short citation-format reminder to the Generator prompts
   (``with_citation_reminder``; the server's pipeline instance only — the
   eval runners call ``_generation_prompts`` unchanged),
2. hides reasoning (``<think>…</think>``, or reasoning that ends in a bare
   ``</think>``) from the streamed and the final answer (``AnswerFilter``,
   ``strip_reasoning``), and
3. backfills citations for passages the model left uncited
   (``auto_citations``): the sentences of a paragraph or list item WITHOUT
   any citation of the model's — and runs of ``MIN_RUN`` or more uncited
   sentences inside a cited paragraph (a model that cites once at the end
   of a long paragraph) — get, per group of sentences, the chunk whose text
   covers their content words best (idf-weighted overlap over the evidence
   chunks). Sentences the model cited are never touched, and a backfilled
   citation is marked as such in the UI ("automatisch zugeordnet") — it is
   a lexical match, not the model's attribution.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter

# --------------------------------------------------------------------------- #
# 1) prompt reminder
# --------------------------------------------------------------------------- #
CITE_SYSTEM = (
    "\n\nCitation format: put the number of the supporting chunk in square "
    "brackets directly after each statement, e.g. \"... [3].\" or "
    "\"... [2][5].\" Use only the numbers [1]-[{n}] of the chunks shown. No "
    "footnotes, no superscripts, no (n), no [Chunk n] and no list of sources "
    "at the end."
)
CITE_USER = ("\n\nAnswer in German and cite every statement with the [n] of "
             "its chunk.")


def with_citation_reminder(prompts_fn):
    """Wrap a pipeline's ``_generation_prompts`` so the chat's Generator
    sees the citation-format reminder (system end + user end)."""
    def wrapped(query, best, *args, **kwargs):
        system, user = prompts_fn(query, best, *args, **kwargs)
        n = max(1, len(best or []))
        return system + CITE_SYSTEM.format(n=n), user + CITE_USER
    wrapped.__wrapped__ = prompts_fn
    return wrapped


# --------------------------------------------------------------------------- #
# 2) reasoning filter
# --------------------------------------------------------------------------- #
_THINK_BLOCK = re.compile(r"<(think|thinking|reasoning)>.*?(</\1>|$)", re.S | re.I)
_THINK_CLOSE = re.compile(r"</(think|thinking|reasoning)>", re.I)
_THINK_TAGS = ("<think>", "<thinking>", "<reasoning>",
               "</think>", "</thinking>", "</reasoning>")


def strip_reasoning(text: str) -> str:
    """The answer without the model's reasoning: ``<think>…</think>``
    blocks (an unclosed one runs to the end) and, when the reasoning was
    opened by the chat template, everything up to a bare ``</think>``."""
    if not text:
        return text or ""
    closes = list(_THINK_CLOSE.finditer(text))
    if closes and not re.search(r"<(think|thinking|reasoning)>",
                                text[:closes[-1].start()], re.I):
        text = text[closes[-1].end():]
    text = _THINK_BLOCK.sub("", text)
    return text.lstrip("\n")


class AnswerFilter:
    """Streaming counterpart of ``strip_reasoning``: ``feed`` returns the
    events that bring the client's text to the cleaned answer so far — an
    ``answer_token`` delta, or ``answer_replace`` when a late ``</think>``
    turns already streamed text into reasoning. A trailing fragment that may
    still become a tag (``<thi``) is held back until it resolves."""

    def __init__(self):
        self.raw = ""
        self.sent = ""

    def _visible(self, final: bool) -> str:
        raw = self.raw
        if not final:
            cut = raw.rfind("<")
            if cut != -1 and ">" not in raw[cut:]:
                frag = raw[cut:].lower()
                if any(t.startswith(frag) for t in _THINK_TAGS):
                    raw = raw[:cut]
        return strip_reasoning(raw)

    def feed(self, piece: str, final: bool = False) -> list[dict]:
        self.raw += piece or ""
        clean = self._visible(final)
        if clean == self.sent:
            return []
        if clean.startswith(self.sent):
            delta, self.sent = clean[len(self.sent):], clean
            return [{"type": "answer_token", "token": delta}]
        self.sent = clean
        return [{"type": "answer_replace", "text": clean}]

    def flush(self) -> list[dict]:
        return self.feed("", final=True)


# --------------------------------------------------------------------------- #
# 3) citation detection (same forms as the UI's CITE_RE) + backfill
# --------------------------------------------------------------------------- #
CITE_RE = re.compile(
    r"(?:\[\^?|【)\s*((?:(?:Quellen?|Nr\.?|Chunks?|Belege?|Q)\s*)?\d+"
    r"(?:\s*(?:[,;]|[-–—]|und|&)\s*(?:(?:Quelle|Nr\.?|Q)\s*)?\d+)*)\s*(?:\]|】)",
    re.I)


def has_citation(text: str) -> bool:
    for m in CITE_RE.finditer(text):
        nums = [int(x) for x in re.findall(r"\d+", m.group(1))]
        if nums and all(n <= 300 for n in nums):     # "[1848]" is a year
            return True
    return False


_MARKER_WS = re.compile(r"[ \t\u00a0\u202f]*" + CITE_RE.pattern, re.I)


def strip_citations(text: str) -> str:
    """The answer without its [n] markers (session memory: the numbers of
    one run mean nothing to the next run's Generator)."""
    def drop(m):
        nums = [int(x) for x in re.findall(r"\d+", m.group(1))]
        return "" if nums and all(n <= 300 for n in nums) else m.group(0)
    out = _MARKER_WS.sub(drop, text or "")
    return re.sub(r"[ \t\u00a0\u202f]+([.,;:!?])", r"\1", out)


_STOP = set("""
aber alle allem allen aller alles also auch auf aus bei beim bereits besonders
bis bzw dabei dadurch dafür dagegen daher damit dann daran darauf daraus darin
darüber das dass dem den denen denn der deren des dessen die dies diese diesem
diesen dieser dieses doch dort durch eben ebenfalls eine einem einen einer
eines einige einmal etwa etwas ganz gegen gerade gibt habe haben hatte hatten
hier hinaus hinter immer indem infolge insbesondere jedoch jene jener jedes
kann kein keine keinen können konnte konnten lässt machen mehr mehrere mich
mit muss musste nach nachdem neben nicht noch nunmehr nur oder ohne sehr seine
seinem seinen seiner sich sie sind sodass solche solchen sollte sowie später
statt über ueber um und uns unter viel vom von vor während waren warum weil
weiter welche welchem welchen welcher wenn werden wieder wird wobei wurde
wurden zudem zum zur zwar zwischen sowohl teil teile zeigt zeigen beschreibt
beschrieben beschreiben schildert geschildert dargestellt darstellung
auszug auszüge auszuegen chunk chunks text texte quelle quellen beleg belege
werk werke autor jahr jahrhundert frage teilfrage antwort
""".split())
_SUFFIXES = ("ungen", "ung", "heiten", "heit", "keiten", "keit", "lichen",
             "liche", "lich", "ischen", "ische", "isch", "en", "er", "es",
             "em", "e", "n", "s")


def _norm_word(w: str) -> str:
    w = w.lower().replace("ſ", "s").replace("ß", "ss")
    w = unicodedata.normalize("NFKD", w)
    w = w.replace("ͤ", "e")                         # aͤ = ä
    w = "".join(c for c in w if not unicodedata.combining(c))
    w = w.replace("ä", "ae").replace("ö", "oe").replace("ü", "ue")
    w = w.replace("th", "t").replace("ey", "ei").replace("ay", "ai")
    w = w.replace("cz", "z").replace("ck", "k").replace("ph", "f")
    return w


def _stem(w: str) -> str:
    for s in _SUFFIXES:
        if w.endswith(s) and len(w) - len(s) >= 4:
            return w[: -len(s)]
    return w


def content_words(text: str) -> list[str]:
    out = []
    for raw in re.findall(r"[^\W\d_]+", text or ""):
        if len(raw) < 4 or raw.lower() in _STOP:
            continue
        w = _norm_word(raw)
        if len(w) < 4 or w in _STOP:
            continue
        out.append(_stem(w))
    return out


class Attributor:
    """idf-weighted coverage of a passage by each evidence chunk."""

    # calibrated 2026-11-12 on the 1,663 single-cited sentences / clauses of
    # 120 recorded v7 answers (gpt-oss, Qwen, GLM): with the model's [k]
    # removed, 81 % get a chunk and 85 % of those are the model's own [k]
    # (0.25 → 86 % / 84 %; 0.35 → 75 % / 86 %)
    MIN_SCORE = 0.30          # share of the passage's idf mass a chunk covers
    MIN_SHARED = 3            # distinct content words shared at least
    SECOND = 0.85             # a second chunk within 85 % of the best one

    def __init__(self, chunks: list[dict]):
        self.sets = [set(content_words(c.get("text_chunk") or "")) for c in chunks]
        df = Counter(w for s in self.sets for w in s)
        n = max(1, len(self.sets))
        self.idf = lambda w: math.log(1.0 + n / (1.0 + df.get(w, 0)))

    def cite(self, passage: str) -> list[int]:
        words = set(content_words(passage))
        if len(words) < 3 or not self.sets:
            return []
        total = sum(self.idf(w) for w in words)
        scored = []
        for i, s in enumerate(self.sets, 1):
            shared = words & s
            if len(shared) < self.MIN_SHARED:
                continue
            scored.append((sum(self.idf(w) for w in shared) / total, i))
        if not scored:
            return []
        scored.sort(reverse=True)
        best = scored[0][0]
        if best < self.MIN_SCORE:
            return []
        picks = [scored[0][1]]
        if len(scored) > 1 and scored[1][0] >= max(self.MIN_SCORE, self.SECOND * best):
            picks.append(scored[1][1])
        return sorted(picks)


# a passage that talks about the evidence's gaps is not itself a claim
_META = re.compile(r"(auszüg|auszueg|textstell|chunk|beleg|quellenlage|"
                   r"vorliegend\w* (text|material|quell))", re.I)
_NEG = re.compile(r"\b(keine?[nrms]?|nicht|fehl\w*|weder)\b", re.I)
_SENT_END = re.compile(r"(?<=[.!?])[\"“”»«'’)\]]*\s+(?=[A-ZÄÖÜ„\"»(\[0-9])")
_ABBREV = re.compile(r"\b(z|u|d|v|s|vgl|bzw|ca|Nr|Jh|Jhd|Bd|Hg|Dr|St|Abs|Art|"
                     r"geb|gest|ff|usw|etc|bes|insb)\.$", re.I)


def _blocks(text: str):
    """(start, end) of each paragraph / list item / quote line; headings,
    table rows and code are skipped."""
    pos, start, in_code = 0, None, False
    for line in text.splitlines(keepends=True):
        s = line.strip()
        line_start, pos = pos, pos + len(line)
        if s.startswith("```"):
            in_code = not in_code
            if start is not None:
                yield start, line_start
                start = None
            continue
        if in_code or not s or s.startswith(("#", "|")) or re.fullmatch(r"[-*_]{3,}", s):
            if start is not None:
                yield start, line_start
                start = None
            continue
        if re.match(r"^\s*([-*+•]|\d+[.)])\s+", line) and start is not None:
            yield start, line_start            # a new list item ends the block
            start = None
        if start is None:
            start = line_start
    if start is not None:
        yield start, len(text)


_CLAUSE_END = re.compile(r"(?<=;)\s+")


def _sentences(text: str, start: int, end: int):
    """(start, end) spans of the sentences in text[start:end], a sentence
    split further at semicolons (models cite such clauses separately)."""
    seg, spans, s0 = text[start:end], [], 0
    for m in _SENT_END.finditer(seg):
        if _ABBREV.search(seg[s0:m.start()]):
            continue
        spans.append((s0, m.start()))
        s0 = m.end()
    if seg[s0:].strip():
        spans.append((s0, len(seg.rstrip())))
    out = []
    for a, b in spans:
        c0 = a
        for m in _CLAUSE_END.finditer(seg, a, b):
            out.append((start + c0, start + m.start()))
            c0 = m.end()
        out.append((start + c0, start + b))
    return [(a, b) for a, b in out if text[a:b].strip()]


def _insert_at(text: str, s: int, e: int) -> int:
    """Where a citation goes in sentence text[s:e]: before its final
    punctuation (and closing quotes), else at its end."""
    j = e
    while j > s and text[j - 1] in " \t\n":
        j -= 1
    k = j
    while k > s and text[k - 1] in "\"“”»«'’)":
        k -= 1
    if k > s and text[k - 1] in ".!?:;":
        return k - 1
    return j


MIN_RUN = 3     # uncited sentences in a row that count as left uncited


def auto_citations(answer: str, chunks: list[dict],
                   attributor: Attributor | None = None,
                   upto: int | None = None) -> list[dict]:
    """``[{"pos", "nums"}]``: backfilled citations for the uncited passages
    of ``answer`` (positions index ``answer``; only blocks that end before
    ``upto`` when streaming)."""
    if not answer or not chunks:
        return []
    att = attributor or Attributor(chunks)
    out = []
    for b0, b1 in _blocks(answer):
        if upto is not None and b1 > upto:
            break
        if len(content_words(answer[b0:b1])) < 5:
            continue
        sents = _sentences(answer, b0, b1)
        cited = [has_citation(answer[s:e]) for s, e in sents]
        runs, cur = [], []
        for span, c in zip(sents, cited):
            if c:
                if cur:
                    runs.append(cur)
                cur = []
            else:
                cur.append(span)
        if cur:
            runs.append(cur)
        for run in runs:
            if any(cited) and len(run) < MIN_RUN:
                continue                 # the model's own citations cover it
            group_nums, group_end = None, None
            for s, e in run:
                sent = answer[s:e]
                nums = [] if (_META.search(sent) and _NEG.search(sent)) else att.cite(sent)
                if nums != group_nums and group_nums:
                    out.append({"pos": _insert_at(answer, *group_end), "nums": group_nums})
                group_nums, group_end = (nums, (s, e)) if nums else (None, None)
            if group_nums:
                out.append({"pos": _insert_at(answer, *group_end), "nums": group_nums})
    return out


class AutoCiter:
    """Streaming backfill: called with the cleaned answer so far, returns
    the citations of blocks completed since the last call (a block is
    complete once a blank line or a new list item follows it)."""

    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self.att = Attributor(chunks) if chunks else None
        self.done_upto = 0
        self.sent: list[dict] = []

    def update(self, text: str, final: bool = False) -> list[dict]:
        if not self.att:
            return []
        if final:
            upto = len(text)
        else:
            m = None
            for m in re.finditer(r"\n\s*\n|\n(?=\s*([-*+•]|\d+[.)])\s)", text):
                pass
            upto = m.start() if m else 0
        if upto <= self.done_upto:
            return []
        new = [c for c in auto_citations(text, self.chunks, self.att, upto)
               if c["pos"] >= self.done_upto
               and not any(c["pos"] == x["pos"] for x in self.sent)]
        self.done_upto = upto
        self.sent += new
        return new

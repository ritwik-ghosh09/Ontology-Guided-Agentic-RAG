#!/usr/bin/env python3
"""
Markdownify DTA *Gebrauchsliteratur* text files using the FAU inference API
(fau-llm-api.py), per-sentence semantic chunking (Ollama jina embeddings +
spaCy), and German expert LLM summaries.

For every ``.txt`` file under ``dta_corpus/Gebrauchsliteratur/<author>/``:
  1. LLM-extract bibliographic metadata (title, author, year) from the first
     500 characters, retrying over the first 1000 characters if any field is
     missing.
  2. Split the text into sentences (spaCy ``de_core_news_sm``). For each
     position pair it with the next sentence (a two-sentence sliding window),
     embed those windows via Ollama ``jina-embeddings-v2-base-de`` and chain
     consecutive sentences into chunks while the cosine similarity between
     consecutive windows >= the threshold (default 0.4). Chunks below
     ``--min-chunk-chars`` are merged into a neighbor.
  3. LLM-summarize the chunks (Stage 1): consecutive chunks are packed into
     context-window-budgeted groups (as many per call as fit
     ``SUMMARY_BATCH_MAX_CHARS``). Each chunk receives its own faithful German
     heading, parsed back to the matching chunk by index; any chunk a group
     response misses is backfilled by an individual per-chunk call.
  4. Reconcile the interim extracted title with the list of chunk summaries
     into a single final title and, in the same LLM call, generate a brief
     (2-4 sentence) German description of the work's overall theme inferred
     from those summaries (Stage 2).
  5. Write a sibling ``<name>.md`` file beside the source ``.txt`` (with a
     ``## Description:`` metadata line after ``## Year:``) (Stage 2).

Files are processed concurrently in two stages over waves of ``--window-size``
files: Stage 1 (step 3) pools every chunk-heading call across all files in the
wave at ``--heading-concurrency``; once the whole wave is headed, Stage 2
(steps 4-5) reconciles and writes ``--file-concurrency`` files at once, each
checkpointed as it lands. The ``--sequential`` flag presets one-file-at-a-time
processing identical to the legacy pipeline.

A one-off ``--backfill-description`` mode inserts the same ``## Description:``
line into existing ``.md`` files (idempotent; processes files concurrently).

Usage:
    python markdownify_gebrauchsliteratur.py --dir dta_corpus/Gebrauchsliteratur --limit 2 --dry-run --verbose
    python markdownify_gebrauchsliteratur.py --dir dta_corpus/Zeitung
    python markdownify_gebrauchsliteratur.py --dir dta_corpus/Zeitung --window-size 200 --file-concurrency 20 --heading-concurrency 200
    python markdownify_gebrauchsliteratur.py --dir dta_corpus/Gebrauchsliteratur/campe --sequential
    python markdownify_gebrauchsliteratur.py --dir dta_corpus/Gebrauchsliteratur --remove-source
    python markdownify_gebrauchsliteratur.py --dir dta_corpus/Zeitung --backfill-description --backfill-concurrency 20
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import math
import os
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Callable, Optional, TypeVar

import numpy as np
import ollama
import spacy
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
#: Single knob to change the LLM used for every call in this script.
MODEL = "gpt-oss-120b"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CORPUS_ROOT = PROJECT_ROOT / "dta_corpus"
DEFAULT_DIR = CORPUS_ROOT / "Gebrauchsliteratur"
LOG_DIR = PROJECT_ROOT / "logs"
FAU_API_PATH = PROJECT_ROOT / "fau-llm-api.py"

EMBEDDING_MODEL = "jina/jina-embeddings-v2-base-de:latest"

# Defaults (overridable via CLI)
MIN_CHUNK_CHARS = 1000
SIMILARITY_THRESHOLD = 0.4
#: Files larger than this (bytes) are treated as "large": their minimum chunk
#: size and embedding sliding-window are scaled up proportionally to how much
#: they exceed this threshold (see :func:`_size_scale`). This keeps very large
#: works (e.g. multi-thousand-page verse epics) from exploding into tens of
#: thousands of tiny chunks and LLM summarization calls.
LARGE_FILE_THRESHOLD_BYTES = 900_000
#: Base number of sentences combined per embedding sliding-window. Scaled up
#: for large files so the cosine-similarity curve is smoother and produces
#: fewer, larger chunk boundaries.
EMBED_WINDOW_SENTENCES = 2
#: Maximum combined character budget for the chunk-excerpt block packed into a
#: single heading-generation LLM call. As many consecutive chunks as fit this
#: budget share one call, so gpt-oss-120b's 131,072-token context (~87,000
#: German chars at ~1.5 chars/token) is used efficiently instead of a fixed
#: number of chunks per call. Set below the ~87k ceiling (matching
#: :data:`TITLE_HEADINGS_MAX_CHARS`) to leave headroom for the German prompt
#: preamble and the structured JSON heading response. Only a chunk whose own
#: sampled excerpt already approaches this budget is ever sent alone.
SUMMARY_BATCH_MAX_CHARS = 70_000
#: Maximum number of independent heading-generation LLM calls issued
#: concurrently *within a single file*. Files are still processed strictly
#: sequentially (no inter-file concurrency), so the total in-flight request
#: count never exceeds this value. The FAU API (a shared, thread-safe OpenAI
#: httpx client) and the Ollama embedding endpoint both tolerate concurrent
#: requests; 4 balances throughput against API rate limits and Ollama VRAM.
#: Used only by the ``--sequential`` preset (which sets the Stage-1
#: heading-call concurrency to this value); the default windowed pipeline uses
#: :data:`HEADING_CONCURRENCY` instead.
MAX_CONCURRENCY = 4
#: Stage-1 chunk-heading concurrency for the default windowed pipeline: the
#: maximum number of :func:`_summarize_chunk_batch` calls in flight at once,
#: pooled across ALL files in a window rather than capped per file. Set to 200
#: from the concurrency feasibility probe (200 simultaneous faithful heading
#: calls completed with zero errors against the FAU API).
HEADING_CONCURRENCY = 200
#: Number of files processed concurrently during prep (metadata + chunking) and
#: Stage-2 (reconcile + write). One reconcile LLM call per file, so 20 keeps the
#: in-flight reconcile/metadata calls well under the proven 200 ceiling while
#: overlapping the Ollama-bound embedding work across files.
FILE_CONCURRENCY = 20
#: Number of files per processing wave. Stage 1 completes for an entire wave
#: before Stage 2 begins, bounding peak memory (held chunks) to one window while
#: still pooling all of a window's heading calls globally. A very large value
#: reduces to a single literal-global wave over every pending file.
WINDOW_SIZE = 200
#: Number of times an individual chunk-heading LLM call is retried before a
#: content-derived heading is used as an absolute last resort. Guarantees every
#: chunk receives a faithful heading rather than a vague placeholder.
SUMMARY_MAX_RETRIES = 3
#: Hard floor on the number of chunks produced for a "large" file (one whose
#: byte size exceeds :data:`LARGE_FILE_THRESHOLD_BYTES`). Large files are never
#: collapsed below this many sections; any additional chunks beyond the floor
#: are decided purely by the proportional scaling of ``min_chunk_chars`` and the
#: embedding sliding-window (which remains unchanged).
MIN_CHUNKS_LARGE_FILE = 10
#: Hard character cap on the text sent to the LLM for a single chunk summary.
#: The gpt-oss-120b model's context is 131,072 tokens; German text averages
#: ~1.5 chars/token, giving ~87 000 chars. We cap at 80 000 to leave headroom
#: for the system prompt, batch preamble, and JSON response tokens.
#: Chunks longer than this are sampled (beginning + middle + end) before being
#: sent to the LLM so that *every* chunk receives a meaningful heading.
LLM_MAX_CHUNK_CHARS = 80_000
#: Hard character cap on the *combined* block of all chunk headings sent to the
#: final title-reconciliation LLM call (see
#: :func:`reconcile_title_and_description`). Derived
#: from the same context budget as :data:`LLM_MAX_CHUNK_CHARS` (gpt-oss-120b's
#: 131,072-token window, ~1.5 chars/token -> ~87 000 chars), but set lower
#: (70 000) because the reconcile prompt also carries a German instruction
#: preamble and the interim title. When the total characters across *all*
#: headings for a file exceed this limit, the headings are K-means clustered and
#: only one representative (medoid) heading per cluster is forwarded, so the
#: payload never overflows the model context regardless of how many chunks a
#: large work produced.
TITLE_HEADINGS_MAX_CHARS = 70_000
META_WINDOW_SMALL = 500
#: When embedding, process sentences in sub-batches of this size and zero-fill
#: any sub-batch that fails (e.g. poisoned by a NaN-producing verse line).
#: Bounds HTTP calls to ~len(sentences)/SUBBATCH_SIZE instead of one per
#: sentence, while keeping zero-fill granularity fine enough for prose.
SUBBATCH_SIZE = 64
META_WINDOW_LARGE = 1000

CHECKPOINT_FILE = "markdownify_checkpoint.json"

# Artifact / non-source filenames that must never be treated as corpus input.
ARTIFACT_BASENAMES = {
    CHECKPOINT_FILE,
    "category_mapping_partial.json",
    "category_mapping.json",
    "category_summary.txt",
    "rename_log.json",
    "folder_rename_log.json",
    "rollback_rename.py",
}

logger = logging.getLogger("markdownify_gebrauch")

# Generic return type for the order-preserving concurrency helper.
T = TypeVar("T")

# Load spaCy model once.
_nlp = None


# ---------------------------------------------------------------------------
# FAU API loader (module filename has dashes -> load explicitly)
# ---------------------------------------------------------------------------
def load_fau_api():
    """Import FauLlmApi from the dash-named fau-llm-api.py module."""
    spec = importlib.util.spec_from_file_location("fau_llm_api", FAU_API_PATH)
    if spec is None or spec.loader is None:
        sys.exit(f"ERROR: could not load FAU API module at {FAU_API_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.FauLlmApi()


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
def setup_logging(verbose: bool) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / "markdownify_gebrauchsliteratur.log"

    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s  %(levelname)-7s  %(message)s",
                            datefmt="%H:%M:%S")

    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.DEBUG if verbose else logging.INFO)
    console.setFormatter(fmt)
    logger.addHandler(console)

    file_handler = RotatingFileHandler(
        log_path, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    logger.debug("Logging initialised -> %s", log_path)


# ---------------------------------------------------------------------------
# Structured response model for metadata extraction
# ---------------------------------------------------------------------------
class WorkMetadata(BaseModel):
    title: str
    author: str
    year: str


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------
def read_text(filepath: Path) -> str:
    """Read a UTF-8 text file in full."""
    return filepath.read_text(encoding="utf-8", errors="replace")


def _get_nlp():
    global _nlp
    if _nlp is None:
        _nlp = spacy.load("de_core_news_sm")
        _nlp.max_length = 5_000_000  # handle large documents
    return _nlp


def _split_into_blocks(text: str, max_chars: int) -> list[str]:
    """Split *text* into blocks no longer than *max_chars*.

    spaCy enforces a hard ``nlp.max_length`` and allocates roughly 1 GB of
    temporary memory per 100 000 characters, so a single very large work (e.g.
    a multi-million-character encyclopaedia) cannot be parsed in one call. This
    breaks the text at the newline boundary closest to (but not exceeding)
    ``max_chars``, falling back to a whitespace boundary, and finally to a hard
    cut, so each block stays within the limit while preserving sentence-internal
    text. Blocks are processed independently and their sentences concatenated.
    """
    blocks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = start + max_chars
        if end >= n:
            blocks.append(text[start:])
            break
        boundary = text.rfind("\n", start, end)
        if boundary <= start:
            boundary = text.rfind(" ", start, end)
        if boundary <= start:
            boundary = end
        blocks.append(text[start:boundary])
        start = boundary
    return blocks


def _split_sentences(text: str) -> list[str]:
    """Split text into sentences using spaCy.

    Texts longer than the configured ``nlp.max_length`` are processed in
    successive blocks (see :func:`_split_into_blocks`) so arbitrarily large
    works never trip spaCy's hard length limit or exhaust memory.
    """
    nlp = _get_nlp()
    limit = nlp.max_length
    if len(text) <= limit:
        doc = nlp(text)
        return [sent.text.strip() for sent in doc.sents if sent.text.strip()]

    logger.info("  text length %d exceeds spaCy max_length %d; splitting into "
                "blocks", len(text), limit)
    sentences: list[str] = []
    for block in _split_into_blocks(text, limit):
        doc = nlp(block)
        sentences.extend(s.text.strip() for s in doc.sents if s.text.strip())
    return sentences


def _embed_texts(texts: list[str], model: str = EMBEDDING_MODEL) -> list[list[float]]:
    """Embed a list of texts using Ollama, in fixed-size sub-batches.

    The jina model occasionally emits ``NaN`` values for certain short or
    degenerate sentences (common in verse/poetry). Ollama fails the *entire*
    response (HTTP 500) if any single value is ``NaN``, so a single bad sentence
    poisons whatever batch it sits in. Rather than attempt one giant batch over
    the whole document (which, for a 20k+ line poetry file, wastes ~150s only to
    fail), we embed directly in fixed-size sub-batches. Any sub-batch that fails
    or returns a non-finite value is replaced with zero vectors -- cosine
    similarity 0, i.e. a chunk boundary, which is the desired behaviour. For
    normal prose the sub-batches simply succeed and produce identical vectors;
    only the rare poisoned sub-batch is zero-filled.
    """
    if not texts:
        return []
    return _embed_subbatched(texts, model)


def _is_finite_vector(vec: list[float]) -> bool:
    return bool(vec) and all(math.isfinite(x) for x in vec)


def _embed_subbatched(texts: list[str], model: str) -> list[list[float]]:
    """Embed *texts* in fixed-size sub-batches with zero-vector fallback.

    Each sub-batch is embedded with a single Ollama call. If a sub-batch fails
    or returns non-finite values, the whole sub-batch is replaced with zero
    vectors (cosine similarity 0 -> chunk boundary). This bounds the number of
    HTTP calls to ~``len(texts) / SUBBATCH_SIZE`` instead of one per sentence,
    which is critical for verse/poetry files (tens of thousands of short lines)
    where almost every line makes the jina model emit NaN.
    """
    raw: list[Optional[list[float]]] = []
    dim: Optional[int] = None
    failed = 0
    for start in range(0, len(texts), SUBBATCH_SIZE):
        sub = texts[start:start + SUBBATCH_SIZE]
        emb: Optional[list[list[float]]] = None
        try:
            resp = ollama.embed(model=model, input=sub)
            candidate = [list(e) for e in resp.embeddings]
            if len(candidate) == len(sub) and all(
                _is_finite_vector(e) for e in candidate
            ):
                emb = candidate
                dim = len(candidate[0])
        except Exception as exc:  # noqa: BLE001
            logger.debug("Sub-batch embedding failed (%d sentences): %s",
                         len(sub), exc)
        if emb is not None:
            raw.extend(emb)
        else:
            failed += len(sub)
            raw.extend([None] * len(sub))

    if dim is None:
        dim = 768  # jina-embeddings-v2-base-de dimensionality
    zero = [0.0] * dim
    if failed:
        logger.debug("Substituted zero vectors for %d/%d sentence(s) "
                     "(sub-batch size %d)", failed, len(texts), SUBBATCH_SIZE)
    return [e if e is not None else zero for e in raw]


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    a_arr = np.array(a)
    b_arr = np.array(b)
    denom = np.linalg.norm(a_arr) * np.linalg.norm(b_arr)
    if denom == 0:
        return 0.0
    return float(np.dot(a_arr, b_arr) / denom)


def _merge_small_chunks(chunks: list[str], min_chars: int) -> list[str]:
    """Merge chunks smaller than min_chars with their neighbor."""
    if not chunks:
        return chunks

    merged = [chunks[0]]
    for chunk in chunks[1:]:
        if len(merged[-1]) < min_chars:
            merged[-1] = merged[-1] + " " + chunk
        else:
            merged.append(chunk)

    # Handle the last chunk being too small.
    if len(merged) > 1 and len(merged[-1]) < min_chars:
        last = merged.pop()
        merged[-1] = merged[-1] + " " + last

    return merged


def _combine_consecutive(sentences: list[str],
                         window: int = EMBED_WINDOW_SENTENCES) -> list[str]:
    """Combine each sentence with the following ``window - 1`` sentences.

    Returns a list the same length as *sentences* where entry ``i`` is the
    concatenation of ``sentences[i:i + window]`` (entries near the end combine
    however many sentences remain, so the final entry is the last sentence
    alone). Embedding these multi-sentence windows -- rather than single
    sentences -- yields a smoother cosine-similarity curve between consecutive
    positions, which produces more coherent chunk boundaries. A larger *window*
    smooths the curve further, which is desirable for very large files.
    """
    window = max(1, window)
    n = len(sentences)
    return [" ".join(sentences[i:i + window]) for i in range(n)]


# ---------------------------------------------------------------------------
# Per-sentence semantic chunking
# ---------------------------------------------------------------------------
def _size_scale(size_bytes: int) -> float:
    """Return a proportional scale factor (>= 1.0) for a file's byte size.

    Files at or below :data:`LARGE_FILE_THRESHOLD_BYTES` get ``1.0`` (no
    scaling). Larger files scale linearly with how far they exceed the
    threshold, e.g. a file twice the threshold returns ``2.0``. This factor is
    applied to both the minimum chunk size and the embedding sliding-window so
    that larger inputs yield proportionally fewer, larger chunks.
    """
    if size_bytes <= LARGE_FILE_THRESHOLD_BYTES:
        return 1.0
    return size_bytes / LARGE_FILE_THRESHOLD_BYTES


def _split_chunk_once(chunk: str) -> Optional[tuple[str, str]]:
    """Split *chunk* into two coherent parts near its midpoint.

    Prefers a sentence boundary (``. ``, ``! ``, ``? ``, ``; ``, ``: ``)
    closest to the midpoint so both halves remain readable; falls back to the
    nearest whitespace. Returns ``None`` when the chunk has no interior split
    point. Used only to enforce the large-file chunk floor.
    """
    text = chunk.strip()
    if not text:
        return None
    mid = len(text) // 2
    best: Optional[tuple[int, int]] = None
    for sep in (". ", "! ", "? ", "; ", ": "):
        start = 0
        while True:
            idx = text.find(sep, start)
            if idx == -1:
                break
            boundary = idx + len(sep)
            if 0 < boundary < len(text):
                dist = abs(boundary - mid)
                if best is None or dist < best[0]:
                    best = (dist, boundary)
            start = idx + len(sep)
    if best is not None:
        boundary = best[1]
    else:
        left = text.rfind(" ", 0, mid)
        right = text.find(" ", mid)
        candidates = [c for c in (left, right) if c != -1 and 0 < c < len(text)]
        if not candidates:
            return None
        boundary = min(candidates, key=lambda c: abs(c - mid)) + 1
    left_part = text[:boundary].strip()
    right_part = text[boundary:].strip()
    if not left_part or not right_part:
        return None
    return left_part, right_part


def _enforce_min_chunks(chunks: list[str], min_chunks: int) -> list[str]:
    """Ensure at least *min_chunks* chunks by splitting the largest chunks.

    Repeatedly splits the longest splittable chunk at a sentence boundary near
    its midpoint until the floor is reached or no chunk can be split further.
    This protects large files from collapsing into too few sections (e.g. when
    the content is so uniform that the similarity walk yields one giant chunk).
    The proportional ``min_chunk_chars`` scaling is intentionally not re-applied
    here: the floor takes priority so the granularity guarantee always holds.
    """
    if min_chunks <= 0 or len(chunks) >= min_chunks:
        return chunks
    result = list(chunks)
    while len(result) < min_chunks:
        order = sorted(range(len(result)), key=lambda i: len(result[i]),
                       reverse=True)
        split = None
        idx = -1
        for i in order:
            split = _split_chunk_once(result[i])
            if split is not None:
                idx = i
                break
        if split is None:
            logger.debug("Cannot reach %d chunks; stopping at %d",
                         min_chunks, len(result))
            break
        result[idx:idx + 1] = [split[0], split[1]]
    return result


def chunk_text_by_sentence(
    text: str,
    similarity_threshold: float = SIMILARITY_THRESHOLD,
    min_chunk_chars: int = MIN_CHUNK_CHARS,
    embedding_model: str = EMBEDDING_MODEL,
    embed_window: int = EMBED_WINDOW_SENTENCES,
    min_chunks: int = 0,
) -> list[str]:
    """Chunk *text* by chaining consecutive sentences with high cosine similarity.

    1. spaCy sentence split.
    2. Combine each sentence with the next ``embed_window - 1`` sentences
       (sliding window) and embed those windows via Ollama jina.
    3. Walk sentences; cosine(window[i-1], window[i]) >= threshold -> append to
       the current chunk (chaining), else start a new chunk.
    4. Post-merge any chunk < ``min_chunk_chars`` into a neighbor.
    5. If ``min_chunks`` > 0 and fewer chunks resulted, split the largest chunks
       until the floor is met (large-file granularity guarantee).
    """
    sentences = _split_sentences(text)
    if not sentences:
        return []

    full_text = " ".join(sentences)
    if len(full_text) < min_chunk_chars * 2 or len(sentences) == 1:
        return [full_text]

    windows = _combine_consecutive(sentences, window=embed_window)
    embeddings = _embed_texts(windows, model=embedding_model)

    chunks: list[str] = []
    current_parts = [sentences[0]]
    for i in range(1, len(sentences)):
        sim = _cosine_similarity(embeddings[i - 1], embeddings[i])
        if sim >= similarity_threshold:
            current_parts.append(sentences[i])
        else:
            chunks.append(" ".join(current_parts))
            current_parts = [sentences[i]]
    chunks.append(" ".join(current_parts))

    chunks = _merge_small_chunks(chunks, min_chars=min_chunk_chars)
    if min_chunks > 0 and len(chunks) < min_chunks:
        before = len(chunks)
        chunks = _enforce_min_chunks(chunks, min_chunks)
        logger.debug("Enforced min chunk floor: %d -> %d (floor %d)",
                     before, len(chunks), min_chunks)
    logger.debug("Chunked into %d chunks (sizes: %s)",
                 len(chunks), [len(c) for c in chunks])
    return chunks


# ---------------------------------------------------------------------------
# LLM call 1 — metadata extraction (500 -> 1000 char window fallback)
# ---------------------------------------------------------------------------
METADATA_SYSTEM = (
    "You are an expert in historical German literature and bibliography. "
    "Extract bibliographic metadata from the given excerpt of an old German "
    "text. If a field is unknown, use an empty string."
)


def _is_complete(meta: Optional[WorkMetadata]) -> bool:
    return bool(meta and meta.title.strip() and meta.author.strip()
               and meta.year.strip())


def _extract_metadata_once(api, excerpt: str) -> Optional[WorkMetadata]:
    try:
        result = api.chat_completions_api(
            model=MODEL,
            system_prompt=METADATA_SYSTEM,
            user_prompt=f"Excerpt (first characters of the work):\n\n{excerpt}",
            temperature=0.0,
            response_model=WorkMetadata,
        )
        logger.debug("Metadata: %s", result.model_dump())
        return result
    except Exception as exc:  # noqa: BLE001 - log and continue gracefully
        logger.warning("Metadata extraction failed: %s", exc)
        return None


def extract_metadata(api, text: str) -> Optional[WorkMetadata]:
    """Extract metadata from the first 500 chars; retry over 1000 on gaps."""
    meta = _extract_metadata_once(api, text[:META_WINDOW_SMALL])
    if _is_complete(meta):
        return meta
    logger.debug("Metadata incomplete on %d chars, retrying over %d chars",
                 META_WINDOW_SMALL, META_WINDOW_LARGE)
    extended = _extract_metadata_once(api, text[:META_WINDOW_LARGE])
    # Prefer the extended result, but backfill from the first pass if needed.
    if extended is None:
        return meta
    if meta is not None:
        extended = WorkMetadata(
            title=extended.title.strip() or meta.title,
            author=extended.author.strip() or meta.author,
            year=extended.year.strip() or meta.year,
        )
    return extended


# ---------------------------------------------------------------------------
# LLM call 2 — chunk summaries
# ---------------------------------------------------------------------------
#: Expert persona per top-level DTA corpus category. The persona steers the
#: tone and domain expertise of the chunk summaries and final title.
CATEGORY_PERSONAS = {
    "Belletristik": (
        "Du bist ein deutscher Literaturwissenschaftler und Experte fuer "
        "historische deutsche Belletristik (Romane, Erzaehlungen, Lyrik und "
        "Dramen). Du fasst Textabschnitte praezise und sachlich auf Deutsch "
        "zusammen."
    ),
    "Gebrauchsliteratur": (
        "Du bist ein deutscher Historiker und Literaturexperte mit "
        "Spezialisierung auf historische deutsche Gebrauchsliteratur. Du fasst "
        "Textabschnitte praezise und sachlich auf Deutsch zusammen."
    ),
    "Wissenschaft": (
        "Du bist ein deutscher Wissenschaftshistoriker und Experte fuer "
        "historische deutsche wissenschaftliche und gelehrte Texte. Du fasst "
        "Textabschnitte praezise und sachlich auf Deutsch zusammen."
    ),
    "Zeitung": (
        "Du bist ein deutscher Medien- und Pressehistoriker und Experte fuer "
        "historische deutsche Zeitungen und Periodika. Du fasst Textabschnitte "
        "praezise und sachlich auf Deutsch zusammen."
    ),
}

#: Fallback persona when a file's category cannot be determined from its path.
DEFAULT_PERSONA = CATEGORY_PERSONAS["Gebrauchsliteratur"]


def persona_for_path(path: Path) -> str:
    """Return the expert persona for *path* based on its top-level category.

    The category is the first path component beneath ``dta_corpus`` (e.g.
    ``Belletristik``, ``Wissenschaft``, ``Zeitung``). Unknown or out-of-tree
    paths fall back to :data:`DEFAULT_PERSONA`.
    """
    try:
        rel = path.resolve().relative_to(CORPUS_ROOT)
    except ValueError:
        return DEFAULT_PERSONA
    category = rel.parts[0] if rel.parts else ""
    return CATEGORY_PERSONAS.get(category, DEFAULT_PERSONA)


# ---------------------------------------------------------------------------
# LLM call 2 — chunk summaries (batched: several raw chunks per call)
# ---------------------------------------------------------------------------
class ChunkHeading(BaseModel):
    index: int
    heading: str


class ChunkHeadingBatch(BaseModel):
    headings: list[ChunkHeading]


# ``from __future__ import annotations`` stores the ``list[ChunkHeading]``
# annotation as a string, so resolve the forward reference explicitly.
ChunkHeadingBatch.model_rebuild()


def _clean_heading(raw: str) -> str:
    """Normalise a raw LLM heading to a single clean line."""
    return " ".join(raw.strip().splitlines()).strip().strip('"\u201c\u201d')


def _sample_chunk_for_llm(chunk: str,
                          max_chars: int = LLM_MAX_CHUNK_CHARS) -> str:
    """Return a representative excerpt of *chunk* capped at *max_chars*.

    When a chunk fits within the limit it is returned unchanged. Otherwise the
    excerpt is composed of three windows (beginning 40 % + middle 20 % + end
    40 %) separated by a visible ellipsis marker so the LLM knows it is
    reading a sampled extract, not the full text. This prevents any individual
    chunk from exceeding the model's context window regardless of file size.
    """
    if len(chunk) <= max_chars:
        return chunk
    budget = max_chars
    head_sz = int(budget * 0.40)
    mid_sz  = int(budget * 0.20)
    tail_sz = budget - head_sz - mid_sz  # absorbs rounding
    head = chunk[:head_sz].rsplit(" ", 1)[0]
    mid_start = (len(chunk) - mid_sz) // 2
    mid = chunk[mid_start:mid_start + mid_sz]
    tail = chunk[-tail_sz:].split(" ", 1)[-1]
    sep = "\n\n[... Auszug ...] \n\n"
    sampled = head + sep + mid + sep + tail
    logger.debug("Sampled chunk for LLM: %d -> %d chars", len(chunk), len(sampled))
    return sampled


def _fallback_heading_from_chunk(chunk: str, max_chars: int = 80) -> str:
    """Derive a faithful heading from the chunk's own opening sentence.

    Absolute last resort, used only when every LLM summary attempt for a chunk
    has failed. Unlike a generic ``Abschnitt N`` placeholder, this reflects the
    actual content of the chunk so the heading still carries meaning.
    """
    text = " ".join(chunk.split())
    if not text:
        return "Ohne Inhalt"
    for sep in (". ", "! ", "? "):
        idx = text.find(sep)
        if 0 < idx <= max_chars:
            return text[:idx].strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(" ", 1)[0].strip() + " \u2026"


def summarize_chunk(api, chunk: str, index: int, total: int,
                    persona: str = DEFAULT_PERSONA) -> str:
    """Return a single faithful German heading for one chunk.

    Retries the LLM call up to :data:`SUMMARY_MAX_RETRIES` times so that no
    chunk is left with a vague placeholder heading. Only if every attempt fails
    is a heading derived from the chunk's own opening sentence -- never a
    generic ``Abschnitt N``.
    """
    excerpt = _sample_chunk_for_llm(chunk)
    prompt = (
        "Fasse den folgenden Abschnitt eines historischen deutschen Textes in "
        "einer einzigen praegnanten Ueberschrift auf Deutsch zusammen, die das "
        "Kernthema des Abschnitts erfasst. Die Ueberschrift muss ausschliesslich "
        "auf dem tatsaechlichen Inhalt dieses Abschnitts beruhen: Nenne nur Behauptungen,"
        "Personen, Aussagen oder Ereignisse, die im Text wirklich "
        "vorkommen. Erfinde keine plausibel klingenden Details, verallgemeinere "
        "nicht und uebernimm keine Themen, die nur naheliegen, aber nicht "
        "belegt sind. Antworte ausschliesslich mit der "
        "Ueberschrift, ohne Anfuehrungszeichen, ohne Nummerierung und ohne "
        "weitere Erklaerung.\n\n"
        f"--- ABSCHNITT {index + 1} von {total} ---\n{excerpt}\n--- ENDE ---"
    )
    for attempt in range(1, SUMMARY_MAX_RETRIES + 1):
        try:
            raw = api.chat_completions_api(
                model=MODEL,
                system_prompt=persona,
                user_prompt=prompt,
                temperature=0.1,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Chunk summary attempt %d/%d failed (chunk %d): %s",
                           attempt, SUMMARY_MAX_RETRIES, index + 1, exc)
            continue
        heading = _clean_heading(raw)
        if heading:
            return heading
        logger.debug("Empty heading on attempt %d/%d for chunk %d",
                     attempt, SUMMARY_MAX_RETRIES, index + 1)
    logger.warning("All %d summary attempts failed for chunk %d; deriving "
                   "heading from chunk text", SUMMARY_MAX_RETRIES, index + 1)
    return _fallback_heading_from_chunk(chunk)


def _summarize_chunk_batch(api, batch: list[str], persona: str) -> dict[int, str]:
    """Summarize a batch of raw chunks in ONE LLM call.

    The chunks are presented with explicit 1-based numbers. The model returns a
    structured list of ``{index, heading}`` items, which we map back to local
    (0-based) chunk positions so each heading stays faithful to its own chunk.
    Returns ``{local_index: heading}``; callers backfill any missing positions
    via a per-chunk fallback.
    """
    parts = [f"--- ABSCHNITT {i + 1} ---\n{_sample_chunk_for_llm(chunk)}"
             for i, chunk in enumerate(batch)]
    joined = "\n\n".join(parts)
    prompt = (
        "Du erhaeltst mehrere nummerierte Abschnitte eines historischen "
        "deutschen Textes. Erstelle fuer JEDEN Abschnitt genau EINE praegnante "
        "Ueberschrift auf Deutsch, die das Kernthema GENAU dieses Abschnitts "
        "erfasst. Jede Ueberschrift muss inhaltlich treu zum jeweiligen "
        "Abschnitt sein und darf sich nicht auf andere Abschnitte beziehen. "
        "Stuetze jede Ueberschrift ausschliesslich auf den tatsaechlichen "
        "Inhalt des jeweiligen Abschnitts: Nenne nur Behauptungen,"
        "Personen, Aussagen oder Ereignisse, die im Text wirklich vorkommen. Erfinde keine plausibel "
        "klingenden Details, verallgemeinere nicht und uebernimm keine Themen, "
        "die nur naheliegen, aber im Abschnitt nicht belegt sind. "
        "Gib fuer jeden Abschnitt ein Objekt mit 'index' (die Abschnittsnummer "
        f"von 1 bis {len(batch)}, exakt wie unten angegeben) und 'heading' "
        "zurueck. Erstelle genau eine Ueberschrift pro Abschnitt - nicht mehr "
        "und nicht weniger.\n\n"
        f"{joined}"
    )
    result = api.chat_completions_api(
        model=MODEL,
        system_prompt=persona,
        user_prompt=prompt,
        temperature=0.1,
        response_model=ChunkHeadingBatch,
    )
    mapping: dict[int, str] = {}
    for item in result.headings:
        local = item.index - 1
        if 0 <= local < len(batch) and local not in mapping:
            heading = _clean_heading(item.heading)
            if heading:
                mapping[local] = heading
    return mapping


def _run_concurrent(tasks: list[Callable[[], T]],
                    max_workers: int = MAX_CONCURRENCY) -> list[T]:
    """Run zero-argument *tasks* concurrently, preserving input order.

    Results are returned positionally aligned to *tasks*. With ``max_workers <=
    1`` (or a single task) the tasks run sequentially in-process, so the output
    is identical regardless of the concurrency setting -- only the wall-clock
    time differs. Exceptions raised inside a task propagate from
    :meth:`concurrent.futures.Future.result`; callers that must keep going on a
    per-task failure catch the error inside the task closure (as
    :func:`summarize_chunks` does for its batch calls).
    """
    if not tasks:
        return []
    if max_workers <= 1 or len(tasks) == 1:
        return [task() for task in tasks]
    results: list[Optional[T]] = [None] * len(tasks)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(task): i for i, task in enumerate(tasks)}
        for future in as_completed(futures):
            results[futures[future]] = future.result()
    return results  # type: ignore[return-value]


def _group_chunks_by_budget(
    chunks: list[str],
    max_chars: int = SUMMARY_BATCH_MAX_CHARS,
    max_count: Optional[int] = None,
) -> list[tuple[int, list[str]]]:
    """Pack consecutive chunks into context-window-budgeted groups.

    Returns ``(start_index, group)`` tuples where ``start_index`` is the global
    0-based index of the group's first chunk. Each group's combined payload --
    measured exactly as :func:`_summarize_chunk_batch` builds it (the
    ``--- ABSCHNITT n ---`` wrapper plus each chunk's
    :func:`_sample_chunk_for_llm` excerpt, joined by blank lines) -- stays at or
    below *max_chars*, so every group fits gpt-oss-120b's context in a single
    call. This is what lets one LLM call cover many chunks instead of a fixed
    few. A chunk whose own sampled excerpt already meets or exceeds the budget
    becomes a solo group (the only case a group may approach the context
    window). When *max_count* is set, no group exceeds that many chunks
    regardless of the character budget.
    """
    groups: list[tuple[int, list[str]]] = []
    current: list[str] = []
    current_start = 0
    current_len = 0
    for i, chunk in enumerate(chunks):
        piece = (f"--- ABSCHNITT {len(current) + 1} ---\n"
                 f"{_sample_chunk_for_llm(chunk)}")
        # +2 for the "\n\n" separator joining this piece to the previous one.
        added = len(piece) + (2 if current else 0)
        over_budget = bool(current) and current_len + added > max_chars
        over_count = (bool(current) and max_count is not None
                      and len(current) >= max_count)
        if over_budget or over_count:
            groups.append((current_start, current))
            current = []
            current_start = i
            current_len = 0
            piece = f"--- ABSCHNITT 1 ---\n{_sample_chunk_for_llm(chunk)}"
            added = len(piece)
        current.append(chunk)
        current_len += added
    if current:
        groups.append((current_start, current))
    return groups


def _safe_summarize_batch(api, group: list[str], persona: str):
    """Run :func:`_summarize_chunk_batch`, returning the exception on failure.

    Lets one heading batch call fail without tearing down the surrounding
    concurrent pool: the returned ``Exception`` is recognised by
    :func:`_assemble_group_results`, which routes that group's chunks to the
    per-chunk fallback. Shared by :func:`summarize_chunks` (single-file path)
    and :func:`run_stage1` (global multi-file pool) so both fail identically.
    """
    try:
        return _summarize_chunk_batch(api, group, persona)
    except Exception as exc:  # noqa: BLE001 - reported by _assemble_group_results
        return exc


def _assemble_group_results(
    total_chunks: int,
    groups: list[tuple[int, list[str]]],
    batch_results: list,
) -> tuple[list[Optional[str]], list[int]]:
    """Map per-group heading results back onto per-chunk positions.

    Given the budget *groups* (``(start_index, group_chunks)`` tuples) and the
    positionally-aligned *batch_results* (each either a ``{local_index:
    heading}`` mapping from :func:`_summarize_chunk_batch` or an ``Exception``),
    return a ``summaries`` list of length *total_chunks* (``None`` wherever no
    heading was obtained) plus the global chunk indices still needing a
    per-chunk fallback. Shared by :func:`summarize_chunks` and
    :func:`run_stage1` so both reassemble identically and preserve chunk order.
    """
    summaries: list[Optional[str]] = [None] * total_chunks
    fallback_indices: list[int] = []
    for (start, group), result in zip(groups, batch_results):
        if isinstance(result, Exception):
            logger.warning("Batch summary failed (chunks %d-%d): %s; "
                           "per-chunk fallback", start + 1, start + len(group),
                           result)
            mapping: dict[int, str] = {}
        else:
            mapping = result
        missing = len(group) - len(mapping)
        if missing:
            logger.debug("Batch %d-%d: %d/%d headings from batch call, "
                         "%d via per-chunk fallback", start + 1,
                         start + len(group), len(mapping), len(group), missing)
        for local in range(len(group)):
            gi = start + local
            if local in mapping:
                summaries[gi] = mapping[local]
            else:
                fallback_indices.append(gi)
    return summaries, fallback_indices


def summarize_chunks(api, chunks: list[str], persona: str = DEFAULT_PERSONA,
                     max_batch_chars: int = SUMMARY_BATCH_MAX_CHARS,
                     max_batch_count: Optional[int] = None,
                     max_concurrency: int = MAX_CONCURRENCY) -> list[str]:
    """Summarize every chunk of ONE file, packing per call and running concurrently.

    Single-file heading path; the global multi-file equivalent is
    :func:`run_stage1`. Consecutive chunks are grouped by
    :func:`_group_chunks_by_budget` so each LLM call carries the largest set of
    chunks whose combined payload fits *max_batch_chars*; the independent group
    calls run concurrently bounded by *max_concurrency*. Results are reassembled
    by :func:`_assemble_group_results`, any chunk a batch missed is backfilled
    by a concurrent per-chunk call, and one faithful heading per chunk is
    returned, index-aligned to *chunks*.
    """
    if not chunks:
        return []
    workers = max(1, max_concurrency)
    groups = _group_chunks_by_budget(chunks, max_batch_chars, max_batch_count)
    logger.debug("Grouped %d chunk(s) into %d LLM call(s) (budget %d chars, "
                 "count cap %s, concurrency %d)", len(chunks), len(groups),
                 max_batch_chars, max_batch_count or "none", workers)

    batch_results = _run_concurrent(
        [(lambda g=group: _safe_summarize_batch(api, g, persona))
         for _, group in groups], workers)
    summaries, fallback_indices = _assemble_group_results(
        len(chunks), groups, batch_results)

    if fallback_indices:
        fallback_headings = _run_concurrent(
            [(lambda gi=gi: summarize_chunk(api, chunks[gi], gi, len(chunks),
                                            persona))
             for gi in fallback_indices], workers)
        for gi, heading in zip(fallback_indices, fallback_headings):
            summaries[gi] = heading

    return [s if s else _fallback_heading_from_chunk(chunks[i])
            for i, s in enumerate(summaries)]


# ---------------------------------------------------------------------------
# LLM call 3 — final title reconciliation + work description
# ---------------------------------------------------------------------------
#: Shared German instruction describing the ``## Description`` field: a brief
#: 2-4 sentence summary of the work's overall theme, inferred strictly from the
#: section headings. Used by both the combined title+description call in the
#: main pipeline (:func:`reconcile_title_and_description`) and the
#: description-only call that backfills existing ``.md`` files
#: (:func:`generate_description`) so both paths produce equivalent descriptions.
DESCRIPTION_INSTRUCTION = (
    "Die Beschreibung soll in 2 bis 3 Saetzen auf Deutsch das uebergreifende "
    "Thema und den inhaltlichen Gesamtzusammenhang des Werkes zusammenfassen, "
    "abgeleitet aus den Abschnitts-Ueberschriften. Stuetze die Beschreibung "
    "ausschliesslich auf die tatsaechlich genannten Ueberschriften: Erfinde "
    "keine Details, verallgemeinere nicht und uebernimm keine Themen, die nur "
    "naheliegen, aber nicht belegt sind."
)


class TitleAndDescription(BaseModel):
    title: str
    description: str


class DescriptionOnly(BaseModel):
    description: str


def _headings_block_len(summaries: list[str]) -> int:
    """Return the character length of the headings block sent to the LLM.

    This is the single source of truth for measuring the heading payload: it is
    exactly the string :func:`reconcile_title_and_description` builds (``"- "``
    prefix per heading, ``"\\n"`` separators), summed over *every* heading.
    Using one shared measure for both the budget check and the prompt build
    guarantees the check can never diverge from the actual payload.
    """
    return len("\n".join(f"- {s}" for s in summaries))


def _select_representative_headings(
    summaries: list[str],
    max_chars: int = TITLE_HEADINGS_MAX_CHARS,
    embedding_model: str = EMBEDDING_MODEL,
) -> list[str]:
    """Cap the combined headings block at *max_chars* via K-means clustering.

    The hard limit is evaluated against the **total characters across all
    sub-headings generated for the file** (measured by
    :func:`_headings_block_len`, i.e. the exact block sent to the LLM). When the
    file-wide total fits the budget the headings are returned unchanged.

    When it exceeds the budget, the headings are embedded (Ollama jina) and
    L2-normalized so Euclidean K-means approximates spherical (cosine) K-means.
    ``K`` is estimated from the same file-wide total so the selected medoids are
    expected to fit, then :class:`sklearn.cluster.KMeans` partitions the
    headings. For each cluster the *medoid* (the heading whose embedding has the
    highest cosine similarity to the cluster centroid) is chosen as the single
    distinguished heading. The selected medoids are restored to their original
    chunk order and re-measured with the same :func:`_headings_block_len`; if
    they still exceed the budget, the lowest-priority clusters are dropped until
    the file-wide total fits. If embedding fails entirely, the function falls
    back to order-preserving truncation that re-measures the same file-wide
    total after each kept heading.
    """
    if not summaries:
        return summaries
    total = _headings_block_len(summaries)
    if total <= max_chars:
        return summaries

    logger.info("  headings block %d chars exceeds budget %d; clustering %d "
                "headings", total, max_chars, len(summaries))

    embeddings = _embed_texts(summaries, model=embedding_model)
    matrix = np.array(embeddings, dtype=float)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    valid = bool(matrix.size) and bool(np.all(np.isfinite(matrix))) and \
        bool(np.all(norms.flatten() > 0))
    if not valid:
        logger.warning("  heading embeddings unusable; falling back to "
                       "order-preserving truncation")
        return _truncate_headings_to_budget(summaries, max_chars)

    normalized = matrix / norms

    avg_heading_len = total / len(summaries)
    k = max(1, min(len(summaries) - 1, int(max_chars // max(1, avg_heading_len))))

    try:
        from sklearn.cluster import KMeans
        labels = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(
            normalized)
    except Exception as exc:  # noqa: BLE001
        logger.warning("  KMeans clustering failed (%s); falling back to "
                       "order-preserving truncation", exc)
        return _truncate_headings_to_budget(summaries, max_chars)

    # Pick the medoid (closest to the cluster centroid by cosine) per cluster.
    selected: list[int] = []
    cluster_sizes: list[int] = []
    for cluster_id in range(k):
        members = [i for i in range(len(summaries)) if labels[i] == cluster_id]
        if not members:
            continue
        centroid = normalized[members].mean(axis=0)
        best_idx = max(
            members,
            key=lambda i: _cosine_similarity(list(normalized[i]),
                                             list(centroid)),
        )
        selected.append(best_idx)
        cluster_sizes.append(len(members))

    non_empty_clusters = len(selected)
    selected.sort()  # restore original chunk order
    # Re-check against the same file-wide measure; drop trailing clusters until
    # the medoid block fits the budget.
    dropped = 0
    while selected and _headings_block_len(
            [summaries[i] for i in selected]) > max_chars:
        selected.pop()
        dropped += 1

    chosen = [summaries[i] for i in selected] or \
        _truncate_headings_to_budget(summaries, max_chars)
    logger.debug("  cluster sizes (headings absorbed per selected medoid): %s",
                 cluster_sizes)
    if dropped:
        logger.debug("  dropped %d trailing medoid heading(s) to fit the "
                     "%d-char budget", dropped, max_chars)
    logger.info("  %d non-empty cluster(s) of %d requested -> %d unique "
                "selected heading(s); %d reach the LLM context",
                non_empty_clusters, k, non_empty_clusters, len(chosen))
    return chosen


def _truncate_headings_to_budget(summaries: list[str],
                                 max_chars: int) -> list[str]:
    """Keep headings in original order until the file-wide block fills budget.

    Order-preserving fallback used only when embedding or clustering is
    unavailable. Re-measures the kept headings with the same
    :func:`_headings_block_len` after each addition so the resulting block never
    exceeds *max_chars*.
    """
    kept: list[str] = []
    for heading in summaries:
        if _headings_block_len(kept + [heading]) > max_chars:
            break
        kept.append(heading)
    return kept or summaries[:1]


def reconcile_title_and_description(
        api, interim_title: str, summaries: list[str],
        persona: str = DEFAULT_PERSONA) -> TitleAndDescription:
    """Reconcile the final title and generate a work description in one call.

    The chunk headings are first passed through
    :func:`_select_representative_headings`, which caps the combined headings
    block at :data:`TITLE_HEADINGS_MAX_CHARS` (clustering and selecting one
    medoid heading per cluster for large works) so the prompt never overflows
    the model context. A single LLM call returns both the reconciled final
    title and a brief German description of the work's overall theme (see
    :data:`DESCRIPTION_INSTRUCTION`). On failure the interim title is kept and
    the description is left empty.
    """
    headings = _select_representative_headings(summaries)
    summaries_block = "\n".join(f"- {s}" for s in headings) or "(keine)"
    logger.info("  %d of %d chunk-heading(s) sent to the title/description "
                "LLM context (%d chars)", len(headings), len(summaries),
                len(summaries_block))
    prompt = (
        "Bestimme den endgueltigen Titel eines historischen deutschen Werkes "
        "und erstelle eine kurze Beschreibung des Werkes. Beruecksichtige fuer "
        "den Titel sowohl den vorlaeufig extrahierten Titel als auch die Liste "
        "der Abschnitts-Ueberschriften und gleiche sie zu einem einzigen "
        "stimmigen Titel ab. "
        f"{DESCRIPTION_INSTRUCTION}\n\n"
        "Gib ein JSON-Objekt mit den Feldern 'title' (nur der Titel, ohne "
        "Anfuehrungszeichen) und 'description' zurueck.\n\n"
        f"Vorlaeufig extrahierter Titel: {interim_title or '(unbekannt)'}\n\n"
        f"Abschnitts-Ueberschriften:\n{summaries_block}"
    )
    try:
        result = api.chat_completions_api(
            model=MODEL,
            system_prompt=persona,
            user_prompt=prompt,
            temperature=0.1,
            response_model=TitleAndDescription,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Title/description reconciliation failed: %s", exc)
        return TitleAndDescription(title=interim_title, description="")
    title = _clean_heading(result.title) or interim_title
    description = _clean_heading(result.description)
    return TitleAndDescription(title=title, description=description)


def generate_description(api, headings: list[str],
                         persona: str = DEFAULT_PERSONA) -> str:
    """Generate a brief German description of a work's overall theme.

    Uses the same representative-heading selection and
    :data:`DESCRIPTION_INSTRUCTION` as the combined main-pipeline call so a
    description backfilled into an existing ``.md`` is equivalent to one
    generated for a freshly created file. Returns an empty string on failure.
    """
    selected = _select_representative_headings(headings)
    headings_block = "\n".join(f"- {s}" for s in selected) or "(keine)"
    prompt = (
        "Erstelle eine kurze Beschreibung eines historischen deutschen Werkes. "
        f"{DESCRIPTION_INSTRUCTION}\n\n"
        "Gib ein JSON-Objekt mit dem Feld 'description' zurueck.\n\n"
        f"Abschnitts-Ueberschriften:\n{headings_block}"
    )
    try:
        result = api.chat_completions_api(
            model=MODEL,
            system_prompt=persona,
            user_prompt=prompt,
            temperature=0.1,
            response_model=DescriptionOnly,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Description generation failed: %s", exc)
        return ""
    return _clean_heading(result.description)


# ---------------------------------------------------------------------------
# Markdown assembly
# ---------------------------------------------------------------------------
def build_markdown(title: str, author: str, year: str, description: str,
                   summaries: list[str], chunks: list[str]) -> str:
    lines = [
        f"# Title: {title}",
        f"## Author_Name: {author}",
        f"## Year: {year}",
        f"## Description: {description}",
        "",
    ]
    for summary, chunk in zip(summaries, chunks):
        lines.append(f"### {summary}")
        lines.append(chunk)
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# File enumeration
# ---------------------------------------------------------------------------
def enumerate_txt_files(target_dir: Path) -> list[Path]:
    """All ``.txt`` files under *target_dir* (recursively), excluding artifacts."""
    return sorted(
        f for f in target_dir.rglob("*.txt")
        if f.name not in ARTIFACT_BASENAMES
    )


def enumerate_md_files(target_dir: Path) -> list[Path]:
    """All ``.md`` files under *target_dir* (recursively), excluding artifacts."""
    return sorted(
        f for f in target_dir.rglob("*.md")
        if f.name not in ARTIFACT_BASENAMES
    )


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------
def load_checkpoint(path: Path) -> dict:
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not read checkpoint %s: %s", path, exc)
    return {}


def save_checkpoint(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False),
                    encoding="utf-8")


def _atomic_write(path: Path, text: str) -> None:
    """Write *text* to *path* atomically (temp file in same dir, then replace)."""
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp-",
                               suffix=path.suffix)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


# ---------------------------------------------------------------------------
# Two-stage pipeline: per-file prep -> Stage 1 (headings) -> Stage 2 (write)
# ---------------------------------------------------------------------------
@dataclass
class FileJob:
    """Mutable per-file work item carried through the two-stage pipeline.

    Created by :func:`prepare_file` (read + metadata + chunk + budget-group),
    then enriched in place by :func:`run_stage1` (``summaries``) and
    :func:`run_stage2` (``recon`` + the written ``.md``). ``status`` is one of
    ``"ok"`` (ready for Stage 1/2), ``"empty"`` (no text or no chunks; skipped)
    or ``"error"`` (an exception during prep; skipped and logged).
    """
    rel: str
    txt_path: Path
    persona: str
    title: str = ""
    author: str = ""
    year: str = ""
    chunks: list[str] = field(default_factory=list)
    groups: list[tuple[int, list[str]]] = field(default_factory=list)
    summaries: list[str] = field(default_factory=list)
    recon: Optional[TitleAndDescription] = None
    status: str = "ok"
    error: str = ""


def prepare_file(api, txt_path: Path, args) -> FileJob:
    """Stage-0 prep: read, extract metadata, chunk, and budget-group one file.

    Performs the per-file work that must finish before Stage 1: reads the text,
    LLM-extracts interim metadata, applies the large-file size scaling,
    semantically chunks the text (spaCy split + jina embeddings), and packs the
    chunks into context-window-budgeted heading groups. Returns a
    :class:`FileJob` whose ``status`` reflects whether the file is ready
    (``"ok"``), trivially skippable (``"empty"``) or failed (``"error"``);
    exceptions are captured rather than raised so one bad file never aborts a
    concurrent prep wave.
    """
    rel = str(txt_path.relative_to(args.dir))
    job = FileJob(rel=rel, txt_path=txt_path, persona=persona_for_path(txt_path))
    try:
        text = read_text(txt_path)
        if not text.strip():
            logger.warning("Empty file, skipping: %s", txt_path)
            job.status = "empty"
            return job

        meta = extract_metadata(api, text)
        job.title = meta.title.strip() if meta else ""
        job.author = meta.author.strip() if meta else ""
        job.year = meta.year.strip() if meta else ""

        size_bytes = txt_path.stat().st_size
        scale = _size_scale(size_bytes)
        min_chunk = max(args.min_chunk_chars,
                        int(round(args.min_chunk_chars * scale)))
        embed_window = max(EMBED_WINDOW_SENTENCES,
                           int(round(EMBED_WINDOW_SENTENCES * scale)))
        min_chunks = MIN_CHUNKS_LARGE_FILE if scale > 1.0 else 0
        if scale > 1.0:
            logger.info("  large file (%.0f kB): scale=%.2f -> min_chunk=%d, "
                        "embed_window=%d, min_chunks=%d", size_bytes / 1000,
                        scale, min_chunk, embed_window, min_chunks)

        chunks = chunk_text_by_sentence(
            text,
            similarity_threshold=args.similarity_threshold,
            min_chunk_chars=min_chunk,
            embed_window=embed_window,
            min_chunks=min_chunks,
        )
        if not chunks:
            logger.warning("No chunks produced, skipping: %s", txt_path)
            job.status = "empty"
            return job

        job.chunks = chunks
        job.groups = _group_chunks_by_budget(
            chunks, SUMMARY_BATCH_MAX_CHARS, args.summary_batch_size or None)
        logger.info("  [prep] %s: %d chunk(s) -> %d heading group(s)",
                    rel, len(chunks), len(job.groups))
    except Exception as exc:  # noqa: BLE001 - one bad file must not abort a wave
        logger.exception("Prep failed for %s: %s", rel, exc)
        job.status = "error"
        job.error = str(exc)
    return job


def run_stage1(api, jobs: list[FileJob], heading_concurrency: int) -> None:
    """Stage 1: generate every chunk heading across *jobs* in one global pool.

    Flattens the heading-group tasks of all ready jobs into a single work queue
    and runs them concurrently (bounded by *heading_concurrency*) so the
    in-flight chunk-heading LLM calls are pooled across files rather than capped
    per file. Each job's group results are reassembled with
    :func:`_assemble_group_results`; any chunk a batch call missed is then
    backfilled by a per-chunk :func:`summarize_chunk` call, and those fallbacks
    run in a second global pool at the same concurrency. On return every job's
    ``summaries`` is a complete, chunk-aligned heading list (order preserved, as
    :func:`build_markdown` zips ``summaries`` with ``chunks``).
    """
    workers = max(1, heading_concurrency)
    # Flatten (job, group) heading tasks across all jobs into one global pool.
    batch_tasks: list[Callable[[], object]] = []
    task_owner: list[tuple[int, int]] = []  # (job_idx, group_idx)
    for ji, job in enumerate(jobs):
        for gi, (_, group) in enumerate(job.groups):
            batch_tasks.append(
                lambda a=api, g=group, p=job.persona: _safe_summarize_batch(
                    a, g, p))
            task_owner.append((ji, gi))
    logger.info("[stage1] %d file(s) -> %d heading group call(s) at "
                "concurrency %d", len(jobs), len(batch_tasks), workers)
    batch_results = _run_concurrent(batch_tasks, workers) if batch_tasks else []

    # Regroup the flat results back into per-job/per-group order.
    per_job_results: list[list[object]] = [[None] * len(job.groups)
                                           for job in jobs]
    for (ji, gi), result in zip(task_owner, batch_results):
        per_job_results[ji][gi] = result

    # Assemble per-chunk summaries per job; collect a GLOBAL per-chunk fallback
    # pool across all jobs so stragglers also run at the full concurrency.
    assembled: list[list[Optional[str]]] = []
    fallback_tasks: list[Callable[[], str]] = []
    fallback_owner: list[tuple[int, int]] = []  # (job_idx, global_chunk_idx)
    for ji, job in enumerate(jobs):
        summaries, fb = _assemble_group_results(
            len(job.chunks), job.groups, per_job_results[ji])
        assembled.append(summaries)
        for gci in fb:
            fallback_tasks.append(
                lambda a=api, j=job, idx=gci: summarize_chunk(
                    a, j.chunks[idx], idx, len(j.chunks), j.persona))
            fallback_owner.append((ji, gci))
    if fallback_tasks:
        logger.info("[stage1] %d per-chunk fallback call(s) at concurrency %d",
                    len(fallback_tasks), workers)
        fb_headings = _run_concurrent(fallback_tasks, workers)
        for (ji, gci), heading in zip(fallback_owner, fb_headings):
            assembled[ji][gci] = heading

    for ji, job in enumerate(jobs):
        job.summaries = [s if s else _fallback_heading_from_chunk(job.chunks[i])
                         for i, s in enumerate(assembled[ji])]


def run_stage2(api, jobs: list[FileJob], file_concurrency: int, args,
               checkpoint: dict, checkpoint_path: Optional[Path],
               lock: "threading.Lock") -> int:
    """Stage 2: reconcile title/description, write each ``.md``, checkpoint.

    For every ready job (those carrying Stage-1 ``summaries``) this reconciles
    the final title and work description, builds the markdown, and writes the
    sibling ``.md`` -- all concurrently across files, bounded by
    *file_concurrency*. After a successful write the source ``.txt`` is removed
    if requested and the checkpoint is updated under *lock* (so concurrent
    writers never corrupt the shared file); a ``None`` *checkpoint_path* skips
    persistence (single-file delegate). In ``--dry-run`` mode a short preview is
    logged and neither the file nor the checkpoint is touched. Returns the
    number of files actually written.
    """
    workers = max(1, file_concurrency)
    logger.info("[stage2] %d file(s) -> reconcile + write at concurrency %d",
                len(jobs), workers)

    def _finish(job: FileJob) -> str:
        recon = reconcile_title_and_description(
            api, job.title, job.summaries, job.persona)
        job.recon = recon
        logger.info("  title: '%s' -> '%s'", job.title or "(none)", recon.title)
        if recon.description:
            logger.debug("  description: %s", recon.description)
        markdown = build_markdown(recon.title, job.author, job.year,
                                  recon.description, job.summaries, job.chunks)
        md_path = job.txt_path.with_suffix(".md")
        if args.dry_run:
            logger.info("[dry-run] would write %s (%d chars)\n%s",
                        md_path, len(markdown),
                        "\n".join(markdown.splitlines()[:12]))
            return "dry-run"
        md_path.write_text(markdown, encoding="utf-8")
        logger.info("[saved] %s", md_path)
        if args.remove_source:
            job.txt_path.unlink()
            logger.info("[removed source] %s", job.txt_path)
        with lock:
            checkpoint[job.rel] = True
            if checkpoint_path is not None:
                save_checkpoint(checkpoint_path, checkpoint)
        return "written"

    def _task(job: FileJob) -> str:
        try:
            return _finish(job)
        except Exception as exc:  # noqa: BLE001 - keep the pool alive
            logger.exception("Stage-2 failed for %s: %s", job.rel, exc)
            return "error"

    results = _run_concurrent([(lambda j=job: _task(j)) for job in jobs],
                              workers)
    return sum(1 for r in results if r == "written")


def process_file(api, txt_path: Path, args) -> bool:
    """Convert one ``.txt`` to a sibling ``.md`` via the three pipeline phases.

    Thin single-file delegate for debugging and one-off conversions: it runs
    :func:`prepare_file`, :func:`run_stage1` and :func:`run_stage2` on a
    one-element job list (no checkpoint persistence -- the caller owns that).
    Both this and :func:`run` share the exact same phase functions, so their
    output is structurally identical. Returns ``True`` when the file produced a
    markdown output (or would have, in ``--dry-run``), ``False`` when it was
    empty or failed prep.
    """
    job = prepare_file(api, txt_path, args)
    if job.status != "ok":
        return False
    logger.info("  %d chunk(s); summarizing...", len(job.chunks))
    run_stage1(api, [job], args.heading_concurrency)
    written = run_stage2(api, [job], 1, args, {}, None, threading.Lock())
    return bool(args.dry_run or written)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def run(api, args) -> None:
    """Windowed two-stage concurrent driver over every ``.txt`` under ``--dir``.

    Loads the checkpoint, enumerates source files, drops those already
    processed, applies ``--limit``, and processes the remainder in waves of
    ``--window-size`` files. Each wave runs the three phases in turn:
    :func:`prepare_file` (concurrent at ``--file-concurrency``), then
    :func:`run_stage1` (all chunk-heading calls pooled globally at
    ``--heading-concurrency``), then :func:`run_stage2` (reconcile + write +
    checkpoint, concurrent at ``--file-concurrency``). Running Stage 1 to
    completion before Stage 2 within each wave satisfies the "all headings
    before reconciliation" ordering; a very large ``--window-size`` reduces to a
    single literal-global wave. The ``--sequential`` preset (window-size=1,
    file-concurrency=1, heading-concurrency=``--max-concurrency``) makes this
    behave exactly like one-file-at-a-time processing without a separate path.
    """
    checkpoint_path = args.dir / CHECKPOINT_FILE
    checkpoint = {} if args.dry_run else load_checkpoint(checkpoint_path)
    if checkpoint:
        logger.info("[resume] %d files already processed", len(checkpoint))
    lock = threading.Lock()

    txt_files = enumerate_txt_files(args.dir)
    total = len(txt_files)
    logger.info("Found %d text file(s) under %s", total, args.dir)

    pending = [p for p in txt_files
               if str(p.relative_to(args.dir)) not in checkpoint]
    skipped = total - len(pending)
    if skipped:
        logger.info("[skip] %d already-processed file(s)", skipped)
    if args.limit is not None:
        pending = pending[:args.limit]
        logger.info("[limit] processing at most %d file(s) this run",
                    args.limit)

    window_size = max(1, args.window_size)
    logger.info("Processing %d file(s) in waves of %d "
                "(file-concurrency=%d, heading-concurrency=%d)", len(pending),
                window_size, max(1, args.file_concurrency),
                max(1, args.heading_concurrency))

    written = empty = failed = 0
    for w0 in range(0, len(pending), window_size):
        wave = pending[w0:w0 + window_size]
        wnum = w0 // window_size + 1
        logger.info("=== window %d: %d file(s) ===", wnum, len(wave))

        prep_jobs = _run_concurrent(
            [(lambda p=p: prepare_file(api, p, args)) for p in wave],
            max(1, args.file_concurrency))
        ready = [j for j in prep_jobs if j.status == "ok"]
        wave_empty = sum(1 for j in prep_jobs if j.status == "empty")
        wave_failed = sum(1 for j in prep_jobs if j.status == "error")
        empty += wave_empty
        failed += wave_failed

        wave_written = 0
        if ready:
            run_stage1(api, ready, args.heading_concurrency)
            wave_written = run_stage2(api, ready, args.file_concurrency, args,
                                      checkpoint, checkpoint_path, lock)
            written += wave_written
            if not args.dry_run:
                failed += len(ready) - wave_written
        logger.info("window %d done: prepped=%d empty=%d failed=%d written=%d",
                    wnum, len(ready), wave_empty, wave_failed, wave_written)

    logger.info("Done. written=%d empty=%d failed=%d (of %d pending file(s)).",
                written, empty, failed, len(pending))


# ---------------------------------------------------------------------------
# Backfill: add a ``## Description:`` line to existing .md files
# ---------------------------------------------------------------------------
def backfill_description_for_file(api, md_path: Path) -> str:
    """Insert a ``## Description:`` line into one existing ``.md`` file.

    Idempotent: a file that already contains a ``## Description:`` line is left
    untouched. The description is generated by :func:`generate_description` from
    the file's existing ``### `` headings, so it matches what the main pipeline
    would now produce. The line is inserted immediately after ``## Year:`` and
    the file is rewritten atomically. Returns one of ``"inserted"``,
    ``"skipped"``, ``"empty"`` or ``"error"``.
    """
    try:
        md_text = md_path.read_text(encoding="utf-8", errors="replace")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not read %s: %s", md_path, exc)
        return "error"

    # ``split("\n")`` (not ``splitlines()``) is an exact inverse of
    # ``"\n".join(...)`` for the ``\n``-terminated text these files use, so the
    # rewrite preserves every byte except the one inserted line.
    lines = md_text.split("\n")
    if any(line.startswith("## Description:") for line in lines):
        logger.debug("[skip] description already present: %s", md_path.name)
        return "skipped"

    year_idx = next((i for i, line in enumerate(lines)
                     if line.startswith("## Year:")), None)
    headings = [line[4:].strip() for line in lines if line.startswith("### ")]
    if year_idx is None:
        logger.warning("[skip] no '## Year:' header: %s", md_path.name)
        return "error"
    if not headings:
        logger.warning("[skip] no '### ' headings: %s", md_path.name)
        return "empty"

    description = generate_description(api, headings, persona_for_path(md_path))
    if not description:
        logger.warning("[skip] empty description generated: %s", md_path.name)
        return "empty"

    lines.insert(year_idx + 1, f"## Description: {description}")
    _atomic_write(md_path, "\n".join(lines))
    logger.info("[backfilled] %s", md_path.name)
    return "inserted"


def run_backfill(api, args) -> None:
    """Insert ``## Description:`` into every existing ``.md`` under ``--dir``.

    Files that already have a description are skipped, so the run is idempotent
    and resumable. Unlike the main pipeline (strictly sequential per file), the
    backfill processes files concurrently (bounded by
    ``--backfill-concurrency``) because each file needs only a single LLM call.
    """
    md_files = enumerate_md_files(args.dir)
    total = len(md_files)
    logger.info("Found %d markdown file(s) under %s", total, args.dir)
    if not total:
        return

    if args.dry_run:
        for md_path in md_files:
            lines = md_path.read_text(encoding="utf-8",
                                      errors="replace").split("\n")
            if any(line.startswith("## Description:") for line in lines):
                continue
            headings = [line[4:].strip() for line in lines
                        if line.startswith("### ")]
            if not headings:
                continue
            description = generate_description(api, headings,
                                               persona_for_path(md_path))
            logger.info("[dry-run] would update %s\n## Description: %s",
                        md_path, description)
            return
        logger.info("[dry-run] no eligible files (all already have a "
                    "description).")
        return

    workers = max(1, args.backfill_concurrency)
    logger.info("Backfilling descriptions with file-level concurrency %d",
                workers)

    def _task(md_path: Path) -> str:
        try:
            return backfill_description_for_file(api, md_path)
        except Exception as exc:  # noqa: BLE001 - keep the pool alive
            logger.exception("Backfill failed for %s: %s", md_path, exc)
            return "error"

    results = _run_concurrent(
        [(lambda p=p: _task(p)) for p in md_files], workers)

    counts = {k: results.count(k)
              for k in ("inserted", "skipped", "empty", "error")}
    logger.info("Done. inserted=%d skipped=%d empty=%d error=%d (of %d "
                "file(s)).", counts["inserted"], counts["skipped"],
                counts["empty"], counts["error"], total)


def main() -> None:
    global MODEL
    parser = argparse.ArgumentParser(
        description="Markdownify DTA Gebrauchsliteratur via the FAU API.")
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR,
                        help=f"Target directory (default: {DEFAULT_DIR}).")
    parser.add_argument("--model", default=MODEL,
                        help=f"LLM model id (default: {MODEL}).")
    parser.add_argument("--limit", type=int, default=None,
                        help="Stop after N files this run (testing).")
    parser.add_argument("--dry-run", action="store_true",
                        help="Preview markdown without writing files.")
    parser.add_argument("--remove-source", action="store_true",
                        help="Delete the source .txt after a successful write.")
    parser.add_argument("--min-chunk-chars", type=int, default=MIN_CHUNK_CHARS,
                        help=f"Minimum chunk size (default: {MIN_CHUNK_CHARS}).")
    parser.add_argument("--summary-batch-size", type=int, default=0,
                        help="Optional hard cap on chunks per heading LLM call "
                             "(0 = unlimited; consecutive chunks are packed to "
                             "fill the model context by character budget).")
    parser.add_argument("--max-concurrency", type=int, default=MAX_CONCURRENCY,
                        help=f"Heading-call concurrency used by the "
                             f"--sequential preset (default: {MAX_CONCURRENCY}). "
                             f"Ignored otherwise; the default windowed pipeline "
                             f"uses --heading-concurrency.")
    parser.add_argument("--heading-concurrency", type=int,
                        default=HEADING_CONCURRENCY,
                        help=f"Stage-1 chunk-heading LLM calls in flight at "
                             f"once, pooled across ALL files in a window "
                             f"(default: {HEADING_CONCURRENCY}).")
    parser.add_argument("--file-concurrency", type=int, default=FILE_CONCURRENCY,
                        help=f"Files prepped and Stage-2 reconciled/written "
                             f"concurrently (default: {FILE_CONCURRENCY}).")
    parser.add_argument("--window-size", type=int, default=WINDOW_SIZE,
                        help=f"Files per wave; Stage 1 finishes for the whole "
                             f"wave before Stage 2 starts (default: "
                             f"{WINDOW_SIZE}). A very large value = one global "
                             f"wave.")
    parser.add_argument("--sequential", action="store_true",
                        help="Process one file at a time (preset: "
                             "--window-size 1 --file-concurrency 1 "
                             "--heading-concurrency=--max-concurrency); "
                             "behaviorally identical to the legacy pipeline.")
    parser.add_argument("--similarity-threshold", type=float,
                        default=SIMILARITY_THRESHOLD,
                        help=f"Cosine similarity to chain sentences "
                             f"(default: {SIMILARITY_THRESHOLD}).")
    parser.add_argument("--backfill-description", action="store_true",
                        help="One-off mode: insert a '## Description:' line "
                             "into every existing .md under --dir (idempotent; "
                             "skips files that already have one). Does not "
                             "create new .md files.")
    parser.add_argument("--backfill-concurrency", type=int, default=20,
                        help="Files processed concurrently in "
                             "--backfill-description mode (default: 20). Each "
                             "file makes a single LLM call.")
    parser.add_argument("--verbose", action="store_true",
                        help="Enable DEBUG logging on the console.")
    args = parser.parse_args()

    MODEL = args.model

    setup_logging(args.verbose)
    args.dir = args.dir.resolve()
    if not args.dir.is_dir():
        sys.exit(f"Target directory not found: {args.dir}")
    logger.info("Target: %s | model: %s | sim>=%.2f | min_chunk=%d",
                args.dir, MODEL, args.similarity_threshold, args.min_chunk_chars)

    if args.sequential:
        args.window_size = 1
        args.file_concurrency = 1
        args.heading_concurrency = max(1, args.max_concurrency)
        logger.info("[sequential] preset: window-size=1, file-concurrency=1, "
                    "heading-concurrency=%d", args.heading_concurrency)

    api = load_fau_api()
    if args.backfill_description:
        run_backfill(api, args)
    else:
        run(api, args)


if __name__ == "__main__":
    main()

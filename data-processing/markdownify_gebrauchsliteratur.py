#!/usr/bin/env python3
"""Convert the DTA Gebrauchsliteratur .txt
files into the corpus markdown format.

For each file: extract the metadata with the LLM, split the text into
semantic chunks (spaCy + jina embeddings via Ollama), write a German
heading for each chunk, then a title and a description for the work.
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
# LLM model used for every call in this script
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
# files bigger than this (bytes) get bigger chunks and embedding windows
LARGE_FILE_THRESHOLD_BYTES = 900_000
# sentences per embedding window (scaled up for large files)
EMBED_WINDOW_SENTENCES = 2
# max chars of chunk text packed into one heading call
SUMMARY_BATCH_MAX_CHARS = 70_000
# max parallel heading calls within one file
MAX_CONCURRENCY = 4
# max parallel heading calls across all files of a window
HEADING_CONCURRENCY = 200
# files processed in parallel during prep and Stage 2
FILE_CONCURRENCY = 20
# files per wave; Stage 1 finishes for the whole wave before Stage 2
WINDOW_SIZE = 200
# retries per heading call before a fallback heading from the text is used
SUMMARY_MAX_RETRIES = 3
# a large file gets at least this many chunks
MIN_CHUNKS_LARGE_FILE = 10
# max chars of one chunk sent to the LLM (longer chunks are sampled)
LLM_MAX_CHUNK_CHARS = 80_000
# max chars of all headings sent to the title call
TITLE_HEADINGS_MAX_CHARS = 70_000
META_WINDOW_SMALL = 500
# sentences per embedding call; a failed sub-batch is filled with zeros
SUBBATCH_SIZE = 64
META_WINDOW_LARGE = 1000

CHECKPOINT_FILE = "markdownify_checkpoint.json"

# file names that are never corpus input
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

# return type for the order-keeping concurrency helper
T = TypeVar("T")

# Load spaCy model once.
_nlp = None


# ---------------------------------------------------------------------------
# load the FAU API module (its file name has dashes)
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
    """Split text into blocks of at most max_chars,
    at newlines if possible (spaCy has a max length)."""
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
    """Split text into sentences with spaCy (long texts in blocks)."""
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
    """Embed texts with Ollama in sub-batches."""
    if not texts:
        return []
    return _embed_subbatched(texts, model)


def _is_finite_vector(vec: list[float]) -> bool:
    return bool(vec) and all(math.isfinite(x) for x in vec)


def _embed_subbatched(texts: list[str], model: str) -> list[list[float]]:
    """Embed texts in sub-batches; a failed sub-batch gets zero vectors."""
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
        dim = 768  # size of jina-embeddings-v2-base-de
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
    """Join each sentence with the next window - 1 sentences."""
    window = max(1, window)
    n = len(sentences)
    return [" ".join(sentences[i:i + window]) for i in range(n)]


# ---------------------------------------------------------------------------
# Per-sentence semantic chunking
# ---------------------------------------------------------------------------
def _size_scale(size_bytes: int) -> float:
    """Scale factor (>= 1.0) for large files,
    linear in how far they exceed the threshold."""
    if size_bytes <= LARGE_FILE_THRESHOLD_BYTES:
        return 1.0
    return size_bytes / LARGE_FILE_THRESHOLD_BYTES


def _split_chunk_once(chunk: str) -> Optional[tuple[str, str]]:
    """Split a chunk in two near its middle, at a sentence
    end if possible (None if it cannot be split)."""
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
    """Split the longest chunks until there are at least min_chunks."""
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
    """Chunk text by joining neighbor sentences with a high cosine.

    Split into sentences, embed sliding windows of sentences, and
    start a new chunk when the cosine drops below the threshold.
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
# LLM call 1: metadata extraction (first 500 chars, then 1000)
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
    # use the extended result, fill gaps from the first pass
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
# LLM call 2: chunk summaries
# ---------------------------------------------------------------------------
# expert persona per corpus category, sets
# the tone of the headings and the title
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

# fallback persona if the category is unknown
DEFAULT_PERSONA = CATEGORY_PERSONAS["Gebrauchsliteratur"]


def persona_for_path(path: Path) -> str:
    """Return the expert persona for a file based on its corpus category."""
    try:
        rel = path.resolve().relative_to(CORPUS_ROOT)
    except ValueError:
        return DEFAULT_PERSONA
    category = rel.parts[0] if rel.parts else ""
    return CATEGORY_PERSONAS.get(category, DEFAULT_PERSONA)


# ---------------------------------------------------------------------------
# LLM call 2: chunk headings (several chunks per call)
# ---------------------------------------------------------------------------
class ChunkHeading(BaseModel):
    index: int
    heading: str


class ChunkHeadingBatch(BaseModel):
    headings: list[ChunkHeading]


# resolve the forward reference (annotations are strings here)
ChunkHeadingBatch.model_rebuild()


def _clean_heading(raw: str) -> str:
    """Normalise a raw LLM heading to a single clean line."""
    return " ".join(raw.strip().splitlines()).strip().strip('"\u201c\u201d')


def _sample_chunk_for_llm(chunk: str,
                          max_chars: int = LLM_MAX_CHUNK_CHARS) -> str:
    """Return the chunk, or an excerpt (start 40%,
    middle 20%, end 40%) if it is longer than max_chars."""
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
    """Last-resort heading made from the first sentence of the chunk."""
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
    """Return one German heading for one
    chunk (with retries and a fallback)."""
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
    """Write headings for several chunks in one LLM call.

    Returns {local_index: heading}; the caller fills in missing ones.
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
    """Run tasks in parallel and return the results in input order."""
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
    """Pack neighbor chunks into groups that fit the batch budget.

    Returns (start_index, group) tuples.
    """
    groups: list[tuple[int, list[str]]] = []
    current: list[str] = []
    current_start = 0
    current_len = 0
    for i, chunk in enumerate(chunks):
        piece = (f"--- ABSCHNITT {len(current) + 1} ---\n"
                 f"{_sample_chunk_for_llm(chunk)}")
        # +2 for the "\n\n" separator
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
    """Run _summarize_chunk_batch and return
    the exception instead of raising."""
    try:
        return _summarize_chunk_batch(api, group, persona)
    except Exception as exc:  # noqa: BLE001 - reported by _assemble_group_results
        return exc


def _assemble_group_results(
    total_chunks: int,
    groups: list[tuple[int, list[str]]],
    batch_results: list,
) -> tuple[list[Optional[str]], list[int]]:
    """Map the group results back to one heading
    per chunk (None where a group failed)."""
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
    """Write the headings for all chunks of one file (batched, in parallel)."""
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
# LLM call 3: final title and work description
# ---------------------------------------------------------------------------
# German instruction for the ## Description field (2-4 sentences)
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
    """Length of the headings block sent to the LLM."""
    return len("\n".join(f"- {s}" for s in summaries))


def _select_representative_headings(
    summaries: list[str],
    max_chars: int = TITLE_HEADINGS_MAX_CHARS,
    embedding_model: str = EMBEDDING_MODEL,
) -> list[str]:
    """Cap the headings block at max_chars.

    If it is too long, cluster the headings with
    k-means and keep one heading per cluster.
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

    # pick the heading closest to each cluster center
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
    # check again and drop clusters until the block fits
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
    """Fallback: keep headings in order until the budget is full."""
    kept: list[str] = []
    for heading in summaries:
        if _headings_block_len(kept + [heading]) > max_chars:
            break
        kept.append(heading)
    return kept or summaries[:1]


def reconcile_title_and_description(
        api, interim_title: str, summaries: list[str],
        persona: str = DEFAULT_PERSONA) -> TitleAndDescription:
    """Write the final title and the work description in one LLM call."""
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
    """Write a short German description of a
    work from its headings ("" on failure)."""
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
    """All .txt files under target_dir, without artifacts."""
    return sorted(
        f for f in target_dir.rglob("*.txt")
        if f.name not in ARTIFACT_BASENAMES
    )


def enumerate_md_files(target_dir: Path) -> list[Path]:
    """All .md files under target_dir, without artifacts."""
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
# Pipeline: prep per file -> Stage 1 (headings) -> Stage 2 (write)
# ---------------------------------------------------------------------------
@dataclass
class FileJob:
    """Work item of one file, filled in by the pipeline stages."""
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
    """Prep one file: read it, extract
    metadata, chunk it and group the chunks."""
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
    """Stage 1: write all chunk headings of all jobs in one shared pool."""
    workers = max(1, heading_concurrency)
    # put all heading tasks of all jobs in one pool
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

    # assemble the headings per job; failed
    # chunks go to one shared fallback pool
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
    """Stage 2: write the title and description,
    save each .md and update the checkpoint."""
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
    """Convert one .txt file to .md (for debugging and single files)."""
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
    """Convert every .txt under --dir in waves of --window-size files.

    Skips files that are already done (checkpoint) and applies --limit.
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
# Backfill: add a ## Description: line to existing .md files
# ---------------------------------------------------------------------------
def backfill_description_for_file(api, md_path: Path) -> str:
    """Add a ## Description: line to one
    existing .md file (skipped if it has one)."""
    try:
        md_text = md_path.read_text(encoding="utf-8", errors="replace")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not read %s: %s", md_path, exc)
        return "error"

    # split("\n") keeps every byte except the inserted line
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
    """Add ## Description: to every .md under --dir that does not have one."""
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

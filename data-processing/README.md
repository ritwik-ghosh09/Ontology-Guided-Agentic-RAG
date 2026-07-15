# Markdownify Pipeline — Chunking & Summarization Design

This document describes the conceptual strategies, algorithms, and engineering
decisions behind `markdownify_gebrauchsliteratur.py`, which converts raw
historical German plain-text corpus files (DTA) into structured Markdown with
LLM-generated section headings.

---

## Table of Contents

1. [Overview](#overview)
2. [Models & Technical Parameters](#models--technical-parameters)
3. [Pipeline Stages](#pipeline-stages)
   - [Stage 1 — Metadata Extraction](#stage-1--metadata-extraction)
   - [Stage 2 — Sentence Splitting](#stage-2--sentence-splitting)
   - [Stage 3 — Semantic Chunking](#stage-3--semantic-chunking)
   - [Stage 4 — Chunk Summarization](#stage-4--chunk-summarization)
   - [Stage 5 — Title Reconciliation](#stage-5--title-reconciliation)
   - [Stage 6 — Markdown Assembly](#stage-6--markdown-assembly)
4. [Large File Strategy](#large-file-strategy)
   - [Proportional Scaling of Parameters](#proportional-scaling-of-parameters)
   - [Hard Chunk Floor](#hard-chunk-floor)
5. [Context-Window Safety — LLM Sampling](#context-window-safety--llm-sampling)
6. [Embedding Resilience — NaN Sub-batch Handling](#embedding-resilience--nan-sub-batch-handling)
7. [Summarization Reliability — Retry & Fallback Chain](#summarization-reliability--retry--fallback-chain)
8. [Checkpointing & Resume](#checkpointing--resume)
9. [Category-Specific Expert Personas](#category-specific-expert-personas)
10. [CLI Reference](#cli-reference)
11. [Key Constants Cheat-Sheet](#key-constants-cheat-sheet)

---

## Overview

Each `.txt` file in the DTA corpus goes through a five-step transformation:

```
.txt  →  Metadata  →  Sentences  →  Chunks  →  Headings  →  .md
```

The embedding step uses a local Ollama server; the LLM steps use the
FAU inference API, which proxies to a hosted vLLM backend.

---

## Models & Technical Parameters

| Component | Model / Tool | Key Limit |
|-----------|-------------|-----------|
| Summarization & metadata LLM | `gpt-oss-120b` (hosted vLLM via FAU API) | **131,072 tokens** context window |
| Embedding | `jina/jina-embeddings-v2-base-de:latest` (Ollama, local) | 768-dimensional output vectors |
| Sentence splitting | spaCy `de_core_news_sm` | `max_length` raised to 5,000,000 chars |
| Structured output | Pydantic v2 `BaseModel` with `response_model` | parsed from LLM JSON |

**Token-to-character approximation:** German text averages roughly 1.5
characters per token, placing the practical safe limit at ~87,000 characters
per LLM call. A conservative cap of **80,000 characters** (`LLM_MAX_CHUNK_CHARS`)
is applied to leave headroom for system-prompt text, batch preambles, and
structured JSON response tokens.

---

## Pipeline Stages

### Stage 1 — Metadata Extraction

**Goal:** Extract `title`, `author`, and `year` from the opening of the text
without reading the full document.

**Strategy — two-pass windowed extraction:**

1. Send the first **500 characters** to the LLM with a bibliography-expert
   system prompt. The model returns a structured `WorkMetadata` JSON object
   (Pydantic-validated).
2. If any field is empty, retry over the first **1,000 characters** and
   backfill missing fields from the first pass.

Restricting the window to 500–1,000 characters keeps metadata calls fast and
avoids wasting context budget on content that has nothing to do with
bibliographic information. The two-pass approach trades one extra API call for
higher completeness on texts whose metadata is spread across the first
paragraph.

---

### Stage 2 — Sentence Splitting

spaCy's German model (`de_core_news_sm`) tokenizes the full text and splits it
into sentences. Short or blank sentences are discarded. The result is a flat
list of sentence strings that forms the atomic unit for both embedding and
chunking.

`spacy.nlp.max_length` is set to **5,000,000** characters so that even the
largest corpus files (3–4 MB) are processed without raising spaCy's built-in
safety exception.

---

### Stage 3 — Semantic Chunking

**Core idea — sliding-window cosine similarity walk:**

Each consecutive pair of sentences is embedded and their cosine similarity is
computed. A new chunk boundary is inserted whenever similarity drops below the
threshold, meaning the topic has shifted.

**Detailed algorithm:**

1. **Sliding embedding window.** Instead of embedding individual sentences,
   each position `i` is represented by the concatenation of sentences
   `i` through `i + embed_window − 1`. A multi-sentence window produces a
   smoother similarity curve than a single sentence, reducing noise-induced
   spurious boundaries.
   - Default window: **2 sentences**.
   - Scaled up for large files (see [Large File Strategy](#large-file-strategy)).

2. **Boundary detection.** Walk positions 1…N−1. If
   `cosine(embedding[i-1], embedding[i]) < similarity_threshold`, end the
   current chunk and start a new one.
   - Default threshold: **0.40** (configurable via `--similarity-threshold`).

3. **Small-chunk merging.** After boundary detection, any chunk shorter than
   `min_chunk_chars` is absorbed into its neighbor. The left neighbor is
   preferred; the very last chunk is merged backward if needed.
   - Default minimum: **1,000 characters** (configurable via
     `--min-chunk-chars`).

4. **Large-file chunk floor** (see dedicated section below).

---

### Stage 4 — Chunk Summarization

**Goal:** Produce one precise, faithful German heading per chunk that captures
the chunk's core topic — never a generic placeholder.

**Batched LLM calls:**

Chunks are processed in groups of `SUMMARY_BATCH_SIZE` (**5**) per LLM call.
Each batch call presents the chunks with explicit 1-based numbering and
requests a structured `ChunkHeadingBatch` response (list of `{index, heading}`
objects). Batch processing reduces the total number of API round-trips by up to
5×.

**Per-chunk fallback with retries:**

Any chunk not covered by the batch response (e.g., the model omitted an index
or returned a duplicate) is re-summarized individually. Each individual call is
retried up to `SUMMARY_MAX_RETRIES` (**3**) times before giving up.

**Content-derived last-resort heading:**

If every retry fails, a heading is derived mechanically from the chunk's own
opening sentence — *never* a vague `Abschnitt N` placeholder. The first
sentence (up to 80 characters) is extracted and used verbatim as the heading,
ensuring it still reflects the actual content.

**Oversized-chunk sampling** (see [Context-Window Safety](#context-window-safety--llm-sampling)).

---

### Stage 5 — Title Reconciliation

After all chunks are summarized, the interim bibliographic title (from Stage 1)
is reconciled with the full list of chunk headings in a single LLM call. This
corrects titles that were abbreviated, misspelled, or incomplete in the opening
characters by cross-referencing the semantic content of the whole work.

The reconciled title replaces the interim title in the final Markdown output.

---

### Stage 6 — Markdown Assembly

The final `.md` file is written beside the source `.txt` with this structure:

```markdown
# Title: <reconciled title>
## Author_Name: <author>
## Year: <year>

### <heading for chunk 1>
<raw text of chunk 1>

### <heading for chunk 2>
<raw text of chunk 2>
...
```

Headings use `###` (H3) so they are visually subordinate to the document-level
metadata headers.

---

## Large File Strategy

Files above **900,000 bytes** (`LARGE_FILE_THRESHOLD_BYTES`) are classified as
"large" and receive scaled-up parameters. The scale factor is:

$$\text{scale} = \frac{\text{file\_size\_bytes}}{\text{LARGE\_FILE\_THRESHOLD\_BYTES}}$$

For a 1.8 MB file: scale = 2.0. For a 3.6 MB file: scale ≈ 4.0.

### Proportional Scaling of Parameters

| Parameter | Normal file | Large file |
|-----------|------------|------------|
| `min_chunk_chars` | 1,000 (default) | `round(1000 × scale)` |
| `embed_window` | 2 sentences | `round(2 × scale)` |

**Why this is necessary:** An unscaled embedding window of 2 sentences
produces a very noisy similarity curve on a 20,000-line verse epic. Tiny
fluctuations in consecutive lines create hundreds of spurious boundaries,
resulting in thousands of micro-chunks that would require thousands of LLM
calls to summarize. Scaling the window up smooths the curve and scales the
minimum chunk size up proportionally, producing a manageable number of
substantive sections regardless of file size.

The proportional approach is intentional — a 4 MB file should naturally yield
more sections than a 100 KB file, but not 40× more. The linear scale keeps the
number of chunks in a sensible range.

### Hard Chunk Floor

Even with proportional scaling, a very uniform or repetitive text (e.g., a
verse epic with consistent metre and vocabulary throughout) can produce a
single enormous chunk because the cosine-similarity walk never drops below the
threshold.

**Floor guarantee:** Files above the large-file threshold are guaranteed at
least `MIN_CHUNKS_LARGE_FILE` = **10** chunks.

**Enforcement algorithm — `_enforce_min_chunks`:**

1. While the chunk count is below the floor:
   - Sort chunks by length, descending.
   - Try to split the longest chunk at the sentence boundary closest to its
     midpoint. Preferred separators: `. ` → `! ` → `? ` → `; ` → `: `.
     Falls back to the nearest whitespace.
   - If no chunk can be split further, stop (the floor is a best-effort
     guarantee, not an absolute one for pathological inputs).
2. The proportional `min_chunk_chars` is intentionally *not* re-enforced
   during floor splitting — the floor takes priority over the minimum size.

This ensures that even pathologically uniform texts (where the similarity walk
yields 1–2 chunks) receive at least 10 independently summarized sections,
providing meaningful structural granularity in the output Markdown.

---

## Context-Window Safety — LLM Sampling

**Problem:** The `gpt-oss-120b` model has a **131,072-token** context window.
With German text averaging ~1.5 chars/token, the per-call text budget is
approximately 87,000 characters after reserving space for the system prompt and
response. For a 3.6 MB file with proportional scaling producing only 2 chunks
(scale ≈ 4), each chunk can be ~1.8 MB — roughly **14× the context limit**.
Sending such a chunk verbatim raises HTTP 400 `BadRequestError` from the
hosted vLLM backend.

**Solution — representative sampling (`_sample_chunk_for_llm`):**

When a chunk exceeds `LLM_MAX_CHUNK_CHARS` = **80,000 characters**, it is
sampled into three windows before being sent to the LLM:

| Window | Share of budget | Rationale |
|--------|----------------|-----------|
| Beginning (40 %) | 32,000 chars | Introduction, scene-setting, opening argument |
| Middle (20 %) | 16,000 chars | Body / development |
| End (40 %) | 32,000 chars | Resolution, conclusion, closing statements |

The three windows are joined by a visible marker `[... Auszug ...]` so the
model is aware it is reading a sampled extract rather than the full text.
Word boundaries are respected: the head window is cut at the last space before
the limit; the tail window starts at the first space after the rear boundary.

This approach ensures:
- **Every chunk receives an LLM-generated heading**, regardless of raw size.
- **No HTTP 400 errors** from context-window overflow.
- **Headings remain meaningful**: the model sees the beginning, a mid-section
  sample, and the ending — the three regions that best characterize a text's
  content.

The sampling applies transparently in both the **batch path**
(`_summarize_chunk_batch`) and the **per-chunk fallback path**
(`summarize_chunk`), so no code path can inadvertently send an oversized chunk.

---

## Embedding Resilience — NaN Sub-batch Handling

The `jina-embeddings-v2-base-de` model occasionally emits `NaN` values for
degenerate or very short inputs (common in verse/poetry where individual lines
may be a single word). Ollama propagates this as an HTTP 500 error for the
entire batch.

**Strategy — fixed-size sub-batches with zero-vector fallback:**

Sentences are embedded in groups of `SUBBATCH_SIZE` = **64**. If a sub-batch
fails or returns non-finite values:
- The entire sub-batch is replaced with **zero vectors** (768-dimensional).
- A zero vector produces a cosine similarity of **0.0** with any non-zero
  neighbour, which is below the default threshold of 0.4 — i.e., the failed
  positions become chunk boundaries.

This is the desired conservative behaviour: when the embedding is unreliable,
assume a topic change rather than silently merging potentially unrelated content.

The fallback limits the HTTP call count to `⌈N/64⌉` instead of one call per
sentence, which is critical for poetry files with tens of thousands of short
lines.

---

## Summarization Reliability — Retry & Fallback Chain

The summarization layer applies a three-tier resilience strategy so that no
chunk is ever left without a heading:

```
Tier 1: Batch LLM call (up to 5 chunks per call)
        └─ success → heading stored for each covered chunk
        └─ failure / missing index → Tier 2

Tier 2: Per-chunk individual LLM call, retried SUMMARY_MAX_RETRIES (3) times
        └─ success on any attempt → heading stored
        └─ all attempts fail → Tier 3

Tier 3: Content-derived heading from chunk's opening sentence (≤ 80 chars)
        └─ always produces a heading; reflects actual content
        └─ NEVER produces a vague placeholder like "Abschnitt N"
```

**Why retry rather than immediate fallback?** Transient network errors and
occasional model refusals are common in long batch runs. Three retries with no
backoff are cheap (each call is < 2 s) and catch the vast majority of
recoverable failures without substantially slowing down processing.

---

## Checkpointing & Resume

A `markdownify_checkpoint.json` file is maintained in the target directory. It
records the relative path of every successfully processed `.txt` file. On the
next run, files already in the checkpoint are skipped (logged at DEBUG level).

- In `--dry-run` mode the checkpoint is never read or written.
- The checkpoint is updated *after* each successfully saved `.md` file, so an
  interrupted run leaves no partially-written files in the checkpoint.

---

## Category-Specific Expert Personas

The LLM system prompt is varied by corpus category to improve heading quality:

| Category | Persona |
|----------|---------|
| `Belletristik` | German literary scholar, expert in historical fiction, poetry, and drama |
| `Gebrauchsliteratur` | German historian, expert in historical practical/applied literature |
| `Wissenschaft` | German historian of science, expert in historical scholarly texts |
| `Zeitung` | German media historian, expert in historical newspapers and periodicals |

The category is inferred from the first path component beneath `dta_corpus/`
(e.g. `dta_corpus/Belletristik/` → `Belletristik`). Unknown paths fall back to
the `Gebrauchsliteratur` persona.

---

## CLI Reference

```
python markdownify_gebrauchsliteratur.py [OPTIONS]

Options:
  --dir PATH                 Target directory (default: dta_corpus/Gebrauchsliteratur)
  --model MODEL_ID           LLM model id (default: gpt-oss-120b)
  --similarity-threshold F   Cosine similarity to chain sentences (default: 0.40)
  --min-chunk-chars N        Minimum chunk size in characters (default: 1000)
  --summary-batch-size N     Raw chunks summarized per LLM call (default: 5)
  --limit N                  Stop after N files this run (for testing)
  --dry-run                  Preview markdown without writing files
  --remove-source            Delete the source .txt after a successful write
  --verbose                  Enable DEBUG logging on the console
```

---

## Key Constants Cheat-Sheet

| Constant | Value | Purpose |
|----------|-------|---------|
| `MODEL` | `gpt-oss-120b` | LLM for all summarization and metadata calls |
| `EMBEDDING_MODEL` | `jina/jina-embeddings-v2-base-de:latest` | Sentence embedding via local Ollama |
| `LARGE_FILE_THRESHOLD_BYTES` | 900,000 | Files above this get proportional scaling |
| `MIN_CHUNK_CHARS` | 1,000 | Minimum chunk size (normal files) |
| `SIMILARITY_THRESHOLD` | 0.40 | Cosine similarity threshold for chunk boundary |
| `EMBED_WINDOW_SENTENCES` | 2 | Base sentences per embedding window |
| `SUMMARY_BATCH_SIZE` | 5 | Chunks per batched LLM summarization call |
| `SUMMARY_MAX_RETRIES` | 3 | Per-chunk retry attempts before content-derived fallback |
| `MIN_CHUNKS_LARGE_FILE` | 10 | Hard floor on chunk count for large files |
| `LLM_MAX_CHUNK_CHARS` | 80,000 | Max chars sent per chunk to LLM (context-window safety) |
| `SUBBATCH_SIZE` | 64 | Sentences per Ollama embedding sub-batch |
| `META_WINDOW_SMALL` | 500 | Characters sent on first metadata extraction pass |
| `META_WINDOW_LARGE` | 1,000 | Characters sent on metadata retry pass |

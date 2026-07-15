# Plan: Markdownify Gebrauchsliteratur Corpus

## Goal

Create one new script, `data-processing/markdownify_gebrauchsliteratur.py`, that walks every
`.txt` file under `dta_corpus/Gebrauchsliteratur/<author>/`, semantically chunks each file by
**per-sentence** embedding similarity (merge consecutive sentences at cosine similarity ≥ 0.6),
LLM-summarizes each chunk as a German historic literature expert, and writes a sibling `.md` file
with a `Title` / `Author_Name` / `Year` header and per-chunk summary subheadings. The final title is
produced by **reconciling the previously extracted title with the list of chunk summaries**.

The script reuses the existing FAU API wrapper, Ollama embedding, and spaCy patterns already present
in the repository.

## Confirmed Decisions

- **Output location:** write `<name>.md` in the **same folder** as the source `.txt`. Add a
  `--remove-source` flag to delete the original `.txt` after a successful conversion (off by
  default, at user discretion).
- **Metadata (Title, Author, Year):** LLM-extract from the first 500 characters; if any field is
  missing/empty, retry over the first 1000 characters (extended window). Structured Pydantic
  response.
- **Embeddings:** Ollama `jina/jina-embeddings-v2-base-de:latest`, computed **per sentence**
  (reusing the pattern from `ingestion/semantic_chunker.py`).
- **Summary language:** German. Persona: "Deutscher Historiker und Literaturexperte".
- **Tiny-chunk handling:** enforce `MIN_CHUNK_CHARS` (default **300**); merge small chunks into a
  neighbor to bound the number of LLM summary calls.
- **Similarity threshold:** default **0.6** (configurable).
- **Scope/robustness:** checkpoint/resume JSON + `--limit` + `--dry-run` flags.
- **Model:** default `mistralai/Mistral-Medium-3.5-128B`, overridable via `--model` / `MODEL`
  constant. All LLM usage goes through `fau-llm-api.py`.

## Steps

1. **Scaffold** the script in `data-processing/` — copy the FAU-API importlib loader and
   `RotatingFileHandler` logging setup from `data-processing/categorize_gebrauchsliteratur.py`.
   Add `argparse` flags: `--dir`, `--model` (default `mistralai/Mistral-Medium-3.5-128B`),
   `--limit`, `--dry-run`, `--remove-source`, `--min-chunk-chars` (default `300`),
   `--similarity-threshold` (default `0.6`), `--verbose`.
2. **Metadata extraction** (LLM) — a Pydantic `WorkMetadata` model (`title`, `author`, `year`).
   Extract from the first 500 chars; if any field is empty, retry over the first 1000 chars.
   *(depends on 1)*
3. **Per-sentence chunking** — new function adapting `ingestion/semantic_chunker.py`:
   spaCy `de_core_news_sm` sentence split → embed **each sentence** via Ollama
   `jina-embeddings-v2-base-de` → walk pairwise, chaining sentences while cosine similarity ≥ 0.6
   into one chunk, else split → post-merge chunks below `--min-chunk-chars` into a neighbor (reuse
   `_merge_small_chunks` logic). *(parallel with 2)*
4. **Chunk summaries** (LLM) — one call per chunk with persona "Deutscher Historiker und
   Literaturexperte", capturing the chunk's core theme in German, low temperature. *(depends on 3)*
5. **Final title** (LLM) — one call that takes **both** the interim extracted title (step 2) and the
   joined list of chunk summaries (not the chunk texts), and reconciles them into a single aligned
   final title. *(depends on 2, 4)*
6. **Markdown assembly + write** — build the layout below, write `<name>.md` beside the `.txt`; if
   `--remove-source`, delete the original `.txt` after a successful write; skip writing on
   `--dry-run`. *(depends on 5)*
7. **Checkpoint/resume** — `markdownify_checkpoint.json` in `--dir`, keyed by relative path; skip
   already-processed files; honor `--limit`. *(depends on 6)*

## Chunking Algorithm (per-sentence — differs from existing block-based chunker)

1. spaCy `de_core_news_sm` split into sentences (reuse `_split_sentences` pattern).
2. Embed **each** sentence via Ollama jina (batched).
3. Walk sentences; cosine similarity(prev, curr) ≥ 0.6 → append to current chunk (chaining), else
   start a new chunk.
4. Post-merge: any chunk < `MIN_CHUNK_CHARS` (300) merged into a neighbor (reuse
   `_merge_small_chunks` logic).

## Markdown Layout

```markdown
# Title: <final reconciled title>
## Author_Name: <author>
## Year: <year>

### <chunk 1 summary>
<chunk 1 text>

### <chunk 2 summary>
<chunk 2 text>
```

## LLM Calls

- **Metadata extraction:** 1 call/file (structured model: title, author, year) with the
  500 → 1000 char window-extend fallback.
- **Chunk summary:** 1 call/chunk, German expert persona, core theme, low temperature.
- **Final title:** 1 call/file using the **joined list of chunk summaries** plus the interim
  extracted title (step 2), reconciled into the final aligned title.

## File to Create

- `data-processing/markdownify_gebrauchsliteratur.py`
  - Reuse the FAU loader pattern (`importlib.util.spec_from_file_location` for the dash-named
    module) from `categorize_gebrauchsliteratur.py`.
  - Reuse the logging setup (`RotatingFileHandler`) pattern.
  - Reuse the Ollama embed + cosine + spaCy patterns from `ingestion/semantic_chunker.py`.
  - `argparse`: `--dir`, `--model`, `--limit`, `--dry-run`, `--remove-source`,
    `--min-chunk-chars` (default 300), `--similarity-threshold` (default 0.6), `--verbose`.
  - Checkpoint file in `--dir` (`markdownify_checkpoint.json`), keyed by relative path.

## Relevant Existing Files

- `data-processing/categorize_gebrauchsliteratur.py` — reuse `load_fau_api()`, `setup_logging()`,
  file/folder enumeration, and the checkpoint pattern.
- `ingestion/semantic_chunker.py` — reuse `_split_sentences`, `_embed_texts`,
  `_cosine_similarity`, `_merge_small_chunks` (adapt block → sentence granularity).
- `fau-llm-api.py` — `FauLlmApi.chat_completions_api` with `response_model` for structured metadata.

## Verification

1. `python data-processing/markdownify_gebrauchsliteratur.py --dir dta_corpus/Gebrauchsliteratur --limit 2 --dry-run --verbose`
   — inspect logged markdown structure, confirm no files written.
2. Real run on `campe/` only; open `campe_theophron01_1783.md` and verify the header, chunk
   subheadings, and that the final title aligns with the extracted "Theophron" title.
3. Re-run and confirm the checkpoint skips already-processed files.

# Plan: KG-Guided Two-Level Qdrant Retrieval for DTA Corpus

## TL;DR
Build a two-level retrieval system: 4 Qdrant collection pairs (file_summaries + chunks) per DTA category, an RDFLib ontology for routing, semantic chunking with LLM-generated summaries/keywords, and RRF-based multi-query retrieval at the file level. An orchestrator agent queries the KG to route to the right collection(s), sub-agents run RRF on file_summaries (top-10), pick the best file, then do filtered chunk retrieval within that file. Entirely local and free (Ollama + Docker Qdrant + RDFLib).

---

## Architecture Overview

```
User Query
    ↓
Orchestrator Agent → SPARQL (RDFLib KG) → Identifies target category/categories
    ↓
Sub-agents (async, one per target category)
    ↓
Level 1: Multi-Query RRF on file_summaries collection → Top-10 file_summaries
    ↓
Agent selects best-fitting file(s) from file_summaries
    ↓
Level 2: Filtered vector search on chunks collection (filter: document_id) → Retrieved chunks
    ↓
Chunks → Agent for downstream decisions
```

### Qdrant Collections (8 total)

| Category             | File Summaries Collection         | Chunks Collection              |
|----------------------|-----------------------------------|--------------------------------|
| Belletristik         | `belletristik_files`              | `belletristik_chunks`          |
| Gebrauchsliteratur   | `gebrauchsliteratur_files`        | `gebrauchsliteratur_chunks`    |
| Wissenschaft         | `wissenschaft_files`              | `wissenschaft_chunks`          |
| Zeitung              | `zeitung_files`                   | `zeitung_chunks`               |

---

## Phase 1: Ontology Design (RDFLib OWL)

### Steps
1. Define class hierarchy mirroring `dta_corpus/` using `rdfs:subClassOf`:
   - Top-level: `Belletristik`, `Gebrauchsliteratur`, `Wissenschaft`, `Zeitung`
   - Subclasses: e.g., `Belletristik > Buch`, `Belletristik > Roman`, `Wissenschaft > Physikalisch`, etc.
2. Define properties: `dta:category`, `dta:subcategory`, `dta:documentId`, `dta:author`, `dta:year`
3. Auto-populate document-level individuals by walking `dta_corpus/` directories
4. Serialize as Turtle (`.ttl`)
5. Build SPARQL query helpers:
   - `get_category_for_query(keywords)` — resolve which top-level category(ies) match
   - `get_subcategories(category)` — expand a category into all its subcategories
   - `get_documents_by_filter(category, subcategory, author, year_range)` — filter docs

### Files
- `ontology/dta_ontology.ttl` — schema + instances
- `ontology/build_ontology.py` — generates .ttl from directory structure
- `ontology/query_helpers.py` — SPARQL query functions

---

## Phase 2: Semantic Chunking Pipeline

### Chunking Algorithm
```
For each text file:
  1. Split text into sentences (using spaCy de_core_news_sm)
  2. Group sentences into blocks of 5
  3. Embed each 5-sentence block using jina-embeddings-v2-base-de (via Ollama)
  4. Compute cosine similarity between consecutive block embeddings
  5. If similarity >= threshold → merge adjacent blocks into one chunk
     If similarity < threshold → keep as separate chunks
  6. Post-process: if any chunk < 500 characters, merge with adjacent chunk
  7. Result: list of variable-length semantic chunks, each ≥ 500 chars
```

### Threshold Tuning
- Start with similarity threshold = 0.75 (adjustable)
- Log chunk size distribution for validation

### Files
- `ingestion/semantic_chunker.py` — implements the algorithm above
- Dependency: `spaCy` (with German model `de_core_news_sm`) for sentence splitting

---

## Phase 3: LLM-Based Metadata Generation

### Per-Chunk Processing (using qwen2.5:7b via Ollama)
For each chunk, a single LLM call generates:
1. **chunk_summary**: 2-3 sentence digest capturing the crux
2. **keywords**: list of 5-10 essential keywords/phrases

Prompt template (single call, structured output):
```
Given the following text chunk from a German historical document:
---
{chunk_text}
---
Produce a JSON object with:
- "chunk_summary": A brief 2-3 sentence summary capturing the main point.
- "keywords": A list of 5-10 essential keywords or key phrases.
Respond ONLY with valid JSON.
```

### Per-File Processing
After all chunks of a file are processed:
1. Collect all chunk_summaries into a list
2. Read the first 500 characters of the original file
3. LLM call to generate file_summary:
```
Given these chunk summaries from a German historical document:
{chunk_summaries_list}

And the opening passage of the document:
{first_500_chars}

Generate a cohesive file summary (3-5 sentences) that captures the overall content
and themes. Ensure the summary is consistent with the opening passage.
Respond with the summary text only.
```

### Files
- `ingestion/metadata_generator.py` — LLM calls for chunk_summary, keywords, file_summary
- Uses `ollama` Python client

### Title Reconciliation & Context-Window Budgeting (markdownify pipeline)

The `.md` files in `dta_corpus/` are produced by
`data-processing/markdownify_gebrauchsliteratur.py`, which converts each raw
`.txt` work into a structured Markdown document (`# Title`, `## Author_Name`,
`## Year`, then one `### <heading>` + chunk body per semantic chunk). After all
chunks receive their faithful German headings, a final LLM call
(`reconcile_title`) reconciles the interim extracted title with the list of all
chunk headings into a single coherent work title.

**Context-window budget (gpt-oss-120b).** The summarization model
(`gpt-oss-120b`) has a native **131,072-token** context window. German text
averages **~1.5 chars/token**, giving **~87,000 chars** of usable context. Two
hard character caps are derived from this budget:

| Constant | Value | Guards |
|----------|-------|--------|
| `LLM_MAX_CHUNK_CHARS` | 80,000 | Text of a *single chunk* sent for heading generation |
| `TITLE_HEADINGS_MAX_CHARS` | 70,000 | *Combined block of all chunk headings* sent to `reconcile_title` |

`TITLE_HEADINGS_MAX_CHARS` is set below the raw 87k ceiling to leave headroom for
the German instruction preamble and the interim title carried in the same
prompt.

**Per-chunk safety (`_sample_chunk_for_llm`).** No individual chunk can overflow
the context: chunks longer than `LLM_MAX_CHUNK_CHARS` are reduced to a
representative excerpt — **beginning 40% + middle 20% + end 40%**, joined by a
visible `[... Auszug ...]` marker so the LLM knows it is reading a sampled
extract. This applies in both the per-chunk and batched heading calls.

**Heading-block cap via K-means clustering.** For very large works (which the
chunker may split into hundreds of sections via the large-file floor), the
*combined* block of all chunk headings can itself exceed the context. The hard
limit is evaluated against the **total characters across all sub-headings for
the file**, measured by `_headings_block_len(summaries)` — the exact `"- "`/`"\n"`
formatted block `reconcile_title` sends. When that file-wide total exceeds
`TITLE_HEADINGS_MAX_CHARS`, only *distinguished* headings are forwarded:

```
1. Embed all headings (Ollama jina-embeddings-v2-base-de).
2. L2-normalize the embeddings so Euclidean K-means ≈ spherical (cosine) K-means.
3. Estimate K = TITLE_HEADINGS_MAX_CHARS / avg_heading_len  (clamped to [1, n-1]),
   derived from the same file-wide total so the medoids are expected to fit.
4. sklearn.cluster.KMeans partitions the headings into K clusters.
5. Per cluster, pick the MEDOID — the heading whose embedding has the highest
   cosine similarity to the cluster centroid — as the single representative.
6. Restore medoids to original chunk order; re-measure with _headings_block_len
   and drop trailing clusters until the file-wide block fits the budget.
```

Fallback: if embedding or clustering is unavailable, the headings are kept in
original order via order-preserving truncation that re-measures the same
file-wide block after each kept heading. Small/medium works (block ≤ budget)
bypass clustering entirely and pass all headings through unchanged.

### Chunk-Heading Generation: Budget Batching & Intra-File Concurrency (markdownify pipeline)

Before the title is reconciled, every semantic chunk of a file is given its own
faithful German `### <heading>`. Two mechanisms keep this step both
context-efficient and fast, implemented in
`data-processing/markdownify_gebrauchsliteratur.py`.

**Budget-packed batching (`_group_chunks_by_budget`).** Headings are *not*
generated one LLM call per chunk. Instead, consecutive chunks are greedily
packed into groups whose **combined excerpt block** stays within a character
budget, and each group is summarized in a *single* `gpt-oss-120b` call that
returns one heading per chunk (parsed back by index). The budget is measured
exactly as the prompt is assembled — the `--- ABSCHNITT n ---` wrapper plus each
chunk's `_sample_chunk_for_llm` excerpt, joined by blank lines — so a group is
guaranteed to fit the model context.

| Constant | Value | Role |
|----------|-------|------|
| `SUMMARY_BATCH_MAX_CHARS` | 70,000 | Max combined chunk-excerpt characters packed into one heading call |
| `MAX_CONCURRENCY` | 4 | Max heading calls in flight at once *within a single file* |

`SUMMARY_BATCH_MAX_CHARS` is derived from the same ~87,000-char
(131,072-token) window used above for `TITLE_HEADINGS_MAX_CHARS`, kept below the
ceiling to leave room for the German instruction preamble and the structured
JSON heading response. Because typical DTA chunks are ~1,000 chars, a single
call now covers many dozens of chunks instead of a fixed five — collapsing the
number of LLM round-trips by roughly an order of magnitude. Only a chunk whose
*own* sampled excerpt already approaches the budget is ever sent in a solo call.
An optional `--summary-batch-size` adds a hard *count* cap on top of the
character budget (`0` = unlimited, the default).

**Intra-file concurrency (`_run_concurrent`).** The independent group calls are
dispatched concurrently through a `concurrent.futures.ThreadPoolExecutor`
bounded by `MAX_CONCURRENCY` (overridable via `--max-concurrency`). Threads are
appropriate because both back-ends are I/O-bound and thread-safe: the FAU
inference API is reached through one shared, stateless `OpenAI` httpx client, and
Ollama embeddings go through its module-level httpx client. **Files are still
processed strictly sequentially** (no inter-file concurrency), so the total
number of in-flight requests never exceeds `MAX_CONCURRENCY` for the whole
pipeline — bounding load on both the API rate limit and Ollama VRAM.

**Order and correctness are concurrency-independent.** `_run_concurrent`
collects results positionally, and `summarize_chunks` assembles headings by
global chunk index, so the produced `.md` is *byte-identical* whether run with
`--max-concurrency 1` or `4` — concurrency changes only wall-clock time. Any
chunk a group response fails to cover (or a whole group whose call errors) is
backfilled by an individual per-chunk call, and those fallbacks are likewise run
concurrently and re-aligned by index.

### Files
- `ingestion/metadata_generator.py` — LLM calls for chunk_summary, keywords, file_summary
- `data-processing/markdownify_gebrauchsliteratur.py` — raw `.txt` → structured `.md` (chunking, budget-packed concurrent per-chunk headings, K-means heading selection, title reconciliation)


---

## Phase 4: Qdrant Ingestion

### Steps
1. **Start Qdrant** via Docker (local, port 6333)
2. **Create 8 collections** (4 chunk collections + 4 file_summary collections)
   - Vector dimension: match jina-embeddings-v2-base-de output (768-dim)
   - Distance metric: Cosine
3. **For each category directory** (Belletristik, etc.):
   a. For each subcategory directory:
      b. For each text file:
         - Run semantic chunker → chunks
         - Generate chunk_summary + keywords per chunk (LLM)
         - Embed chunk_summary using jina-embeddings-v2-base-de
         - Upsert to `{category}_chunks` collection with payload:
           ```json
           {
             "subcategory": "roman",
             "document_id": "fontane_briest_1896",
             "author": "fontane",
             "year": 1896,
             "chunk_index": 3,
             "chunk_text": "<full flat chunk text>",
             "chunk_summary": "<LLM-generated summary>",
             "keywords": ["keyword1", "keyword2", ...]
           }
           ```
         - Note: The VECTOR is the embedding of chunk_summary, NOT chunk_text
         - After all chunks: generate file_summary (LLM)
         - Embed file_summary
         - Upsert to `{category}_files` collection with payload:
           ```json
           {
             "subcategory": "roman",
             "document_id": "fontane_briest_1896",
             "author": "fontane",
             "year": 1896,
             "file_summary": "<LLM-generated file summary>",
             "num_chunks": 42
           }
           ```
4. **Create payload indexes** on each chunks collection:
   - `document_id` (keyword index) — critical for Level 2 filtered search
   - `subcategory` (keyword index)
   - `keywords` (keyword index) — for keyword-based filtering
   - `author`, `year` (keyword/integer index)

### Files
- `ingestion/qdrant_uploader.py` — collection creation + upsert logic
- `ingestion/run_ingestion.py` — orchestrates full pipeline: chunk → metadata → embed → upload
- `docker-compose.yml` — Qdrant service with persistent volume

---

## Phase 5: Two-Level Retrieval

### Level 0: KG-Based Routing
1. Orchestrator agent receives user query
2. Queries RDFLib ontology via SPARQL to determine target category/categories
3. Dispatches sub-agents asynchronously to target category collections

### Level 1: Multi-Query RRF on File Summaries
1. **Query expansion**: LLM (qwen2.5:7b) generates 3 query variants from the original query
2. **Embed** each variant using jina-embeddings-v2-base-de
3. **Search** `{category}_files` collection with each variant vector (top-K=10 each)
4. **RRF fusion**: combine ranked lists using Reciprocal Rank Fusion
   ```
   RRF_score(doc) = Σ 1/(k + rank_i(doc))  where k=60 (standard constant)
   ```
5. **Return top-10 file_summaries** with their document_ids and summaries
6. **Agent decision**: agent reads top-10 file_summaries, selects the best-fitting file(s)

### Level 2: Chunk Retrieval Within Selected File
1. Embed the original query using jina-embeddings-v2-base-de
2. Search `{category}_chunks` collection with filter: `document_id == selected_file_id`
3. Optionally also filter by `keywords` if query contains specific terms
4. Return top-K chunk results → each result includes `chunk_text` (the flat content) + `chunk_summary` + `keywords`

### Files
- `retrieval/query_expander.py` — LLM-based multi-query generation
- `retrieval/rrf.py` — Reciprocal Rank Fusion implementation
- `retrieval/file_retriever.py` — Level 1: multi-query → RRF → top-10 file_summaries
- `retrieval/chunk_retriever.py` — Level 2: filtered chunk search by document_id
- `retrieval/router.py` — Level 0: KG query → collection routing
- `retrieval/service.py` — unified retrieval orchestrator

---

## Phase 6: Visualization

1. Load `.ttl` into RDFLib, convert to pyvis Network
2. Nodes: category classes + subcategory classes + document instances
3. Edges: `subClassOf`, `belongsToCategory`, `belongsToSubcategory`
4. Export as interactive HTML

### File
- `visualization/visualize_kg.py`

---

## Verification

1. **Chunking quality**: Log chunk count + avg/min/max length per file; verify no chunk < 500 chars
2. **Metadata quality**: Spot-check 10 random chunk_summaries and keyword lists; verify file_summaries align with opening passages
3. **Collection integrity**:
   - Each `_files` collection point count == number of text files in that category
   - Each `_chunks` collection total == sum of chunks across all files
4. **Level 1 retrieval**: Query "Gedichte über die Natur" → top-10 files should include lyrik documents
5. **Level 2 retrieval**: After selecting a file, chunks returned should be from that file only
6. **RRF correctness**: Unit test with mock ranked lists → verify fusion formula
7. **End-to-end**: Full query through KG routing → file selection → chunk retrieval → verify relevance
8. **KG visualization**: Open HTML, verify hierarchy matches directory structure

---

## Decisions

| Decision | Rationale |
|----------|-----------|
| 4 collection pairs (8 total) | Separate DB per top-level category |
| Embed chunk_summary, not chunk_text | Retrieval searches summaries → points to flat chunks |
| Single LLM call for summary + keywords | Efficiency: one call per chunk instead of two |
| RRF with LLM query variants (k=60) | Multi-query fusion; k=60 is standard |
| qwen2.5:7b for all LLM tasks | Handles German text, structured output |
| Sentence splitting with spaCy de_core_news_sm | German-aware sentence boundaries |
| Similarity threshold 0.75 for merge/split | Starting point; tunable parameter |
| Cap heading block at 70k chars; K-means medoid selection when exceeded | Keeps the final title-reconciliation prompt within gpt-oss-120b's 131,072-token context even for very large works with hundreds of chunks |

---

## Dependencies

- `rdflib` — ontology + SPARQL
- `qdrant-client` — Qdrant SDK
- `ollama` — Python client (embeddings + LLM)
- `pyvis` — KG visualization
- `spacy` + `de_core_news_sm` — German sentence splitting
- `numpy` — cosine similarity computation
- `scikit-learn` — K-means clustering of chunk headings for context-budget-bounded title reconciliation
- Docker — Qdrant runtime

---

## Execution Order & Dependencies

```
Phase 1 (Ontology) ──────────────────────────┐
                                              ├─→ Phase 5 (Retrieval) → Phase 6 (Viz)
Phase 2 (Chunking) → Phase 3 (LLM Metadata) │
                          ↓                   │
                   Phase 4 (Qdrant Ingestion) ┘
```

- Phases 1 and 2 can run in parallel
- Phase 3 depends on Phase 2
- Phase 4 depends on Phase 3
- Phase 5 depends on Phases 1 and 4
- Phase 6 depends on Phase 1 (can run anytime after)

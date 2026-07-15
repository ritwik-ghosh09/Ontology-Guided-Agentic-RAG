# Ingestion & Retrieval — Two-Layer RAG + Causal MetaTheme Ontology

## 0. Overview & rationale

Two retrieval subsystems run **in parallel** and are fused:

- **Vector RAG (Qdrant Cloud)** — a coarse **Layer 1** (document Descriptions) and a
  fine **Layer 2** (chunk summaries → raw chunks).
- **Symbolic graph (Neo4j Aura)** — the pre-built `:MetaTheme` causal ontology,
  queried as an **independent retriever** that ranks files by graph topology.

**Why both.** Dense vectors excel at paraphrase/semantic similarity but miss rare
archaic tokens and *causal/associative* relationships between themes. The graph
captures concept-level and causal structure the vectors can't. Because they are
**independent signals**, fusing their file rankings is meaningful (fusing correlated
signals would add nothing — hence the graph must have its *own* entry point, not be
seeded from Layer-1 hits).

**Unified embedding model.** Everything vector-based uses **jina-embeddings-v3**
(1024-d, L2-normalized, cosine) — the same *model and dimension* as the ontology's
`description_embeddings.npy` cache. **Task adapters differ by purpose:** retrieval
collections embed documents with `task="retrieval.passage"` and queries with
`task="retrieval.query"`, whereas the ontology **build** used `task="separation"`
(tuned for clustering). Consequence: the ontology's stored `centroid` vectors are in
*separation* space and must **not** be cosine-compared against retrieval query vectors;
`metatheme_concepts` therefore embeds node **text** freshly in retrieval space (§B.4),
never the stored centroid. Same model keeps Qdrant and the ontology interpretable; the
task split keeps each space optimal for its job.

**Server-side only, no local infra:** jina embeddings + BM42 sparse + RRF fusion +
jina-reranker-v2 all run server-side; Neo4j Aura + Qdrant Cloud are managed.

> **Embedding placement (as built).** jina-v3 is not free through Qdrant Cloud
> Inference (the Jina external-provider path is billed), and Jina's 10M free-token
> trial is far below the ~1M-chunk ingest. So **dense jina-v3 and BM42 sparse are
> computed LOCALLY / client-side** (free) and their vectors are sent to Qdrant; the
> RRF fusion and the reranker still run server-side. This keeps the unified jina
> space with the ontology cache. Set `JINA_EMBED_USE_API=1` to switch dense to the
> paid hosted Jina API.

**Implementation status.** ✅ = built & import-validated, 🔲 = not yet built.

| Component | Module | Status |
|-----------|--------|--------|
| Qdrant Cloud provisioning (3 collections) | [`ingestion/qdrant_uploader.py`](ingestion/qdrant_uploader.py) | ✅ |
| Shared dense (jina-v3) + sparse (BM42) embedders | [`retrieval/embeddings.py`](retrieval/embeddings.py) | ✅ |
| Layer 2 hybrid dense+BM42 → server-side RRF | [`retrieval/layer2_retriever.py`](retrieval/layer2_retriever.py) | ✅ |
| jina-reranker-v2 rerank stage | [`retrieval/reranker.py`](retrieval/reranker.py) | ✅ |
| Markdown → embed → upsert ingestion driver | `ingestion/run_ingestion.py` (rewrite pending) | 🔲 |
| Layer 1 dense retriever + graph fusion + reranker | (pending) | 🔲 |
| Graph Retriever Agent (Neo4j seeding/PPR) | (pending) | 🔲 |

Required `.env` keys: `QDRANT_URL`, `QDRANT_API_KEY` (Qdrant Cloud); optional
`QDRANT_DESCRIPTIONS_COLLECTION` / `QDRANT_CHUNKS_COLLECTION` /
`QDRANT_METATHEME_COLLECTION` (defaults `descriptions` / `chunks` /
`metatheme_concepts`); `JINA_API_KEY` (reranker only; also enables the hosted Jina
embeddings API **only** if `JINA_EMBED_USE_API=1`); optional `SPARSE_MODEL` (default
`Qdrant/bm42-all-minilm-l6-v2-attentions`). **Dense jina-v3 and BM42 sparse are both
computed LOCALLY (client-side) by default** — free, no API charge — and the query
vectors are passed to Qdrant, which fuses them server-side via RRF.

### A.1 Collection A: `descriptions` (Layer 1, ~3337 points)

- **Vector:** `dense` = jina-v3 (1024-d, cosine). **Dense-only by design.**
- **Payload:** `ID` (path), `Title`, `Author_Name`, `Year`, `Category`, `Topics`.
- **Payload indexes:** `Year` (range), `Category` (keyword), `Topics` (keyword[]),
  `ID` (keyword).
- **Rationale for dense-only:** Layer 1's retrieved set goes in **union** with the
  Neo4j graph set. Lexical recall for archaic tokens is supplied by the graph's
  concept/label matching, so a sparse index here would be redundant and would also
  correlate Layer 1 with Layer 2.

### A.2 Collection B: `chunks` (Layer 2, ~1M+ points)

- **Vectors:** `dense` = jina-v3 (cosine) **+** `sparse` = **BM42**.
- **Payload:** `ID` (path), `Title`, `Author_Name`, `Year`, `Category`, `Topics`,
  `Text_Chunk` (raw).
- **Payload indexes:** `ID`, `Year`, `Category`, `Topics`.
- **Dense quantization** (scalar/binary + rescore) at ~1M scale for RAM.
- **Rationale:** Embed the `### chunk_summary` (denser signal than raw text);
  **return the raw `Text_Chunk`** to the LLM. BM42 restores lexical precision at the
  fine layer where exact archaic terms matter most.

### A.3 Ingestion steps

1. Parse each markdown: header metadata + `## Description` + list of
   (`chunk_summary`, `Text_Chunk`).
2. Embed each Description (jina-v3) → upsert to `descriptions`.
3. For each chunk: embed `chunk_summary` (jina-v3 dense) + compute BM42 sparse →
   upsert to `chunks` with raw `Text_Chunk` in payload.
4. Batch upserts; no contextual prepending (contextual retrieval deliberately
   skipped).

**Implementation.** Collections are provisioned by
[`ingestion/qdrant_uploader.py`](ingestion/qdrant_uploader.py) (`QdrantUploader`):
`descriptions` (dense-only), `chunks` (named `dense` on-disk + INT8-quantized, named
sparse `bm42` with `Modifier.IDF`), and `metatheme_concepts` (dense-only). It exposes
`build_description_point()` / `build_chunk_point()` (payload `ID` = the cache
`filepath`; point ids = `uuid5`) and `verify()`. Run `python
ingestion/qdrant_uploader.py [--recreate]` to create + verify. Dense passage vectors
and BM42 document sparse vectors are produced by
[`retrieval/embeddings.py`](retrieval/embeddings.py) (`DenseEmbedder.embed_passages`,
`SparseEmbedder.embed_documents`) — the **same** embedder classes used at query time,
so ingest/query vocabularies stay aligned. The corpus-walking + upsert driver
(`run_ingestion.py`) still needs its jina-v2/Ollama body replaced with these classes.

The ontology is **already built** per `Ontology_nodes.md` (HDBSCAN purity clustering →
coherence gate → LLM subsumption → causal DAG). **No canonicalization** — the
clustering supersedes it.

### B.1 Nodes: `:MetaTheme` (existing property bag, kept as-is)

`concept_id` (key), `cluster_id`, `concept`, `definition`, `alternatives`,
`coherence`, `subsumption_mean/min`, `member_count`, `member_point_ids`,
`member_filepaths`, `source_parents`, `source_categories`, `cross_domain`,
`top_keyphrases`, `title_terms`, `representative_titles`, `representative_snippets`,
`year_min/max`, `centroid` (optional, off).

### B.2 Edges: causal-only DAG

`:CAUSES`, `:ENABLES`, `:PRECONDITION_OF`, `:INFLUENCES`; properties `confidence`
(≥0.6), `rationale`, `asserted_by`. No `is-a`/similarity/co-occurrence edges.

### B.3 Metadata enrichment (only the facets currently missing)

Extend Step-4 `aggregate_metadata` with **flat Neo4j-legal array properties** (no new
nodes, no maps):

- `source_authors` — distinct `Author_Name` across members → enables author-scoped
  self-query.
- `member_topics` / `topic_terms` — distinct/frequent `Topics` aggregated per cluster.
  Per-file Topics were noisy, but **aggregated per concept** they enrich
  concept-linking recall and query expansion.
- `decade_span` (optional) — from `year_min/max`, for coarse temporal filters.

### B.4 Node seeding — Graph Retriever Agent (default) + vector fallback

Seeding = mapping the free-text (sub-)query to the correct starting `:MetaTheme`
nodes. Two mechanisms, agent-first:

- **Default — Graph Retriever Agent (LLM, `fau-llm-api.py`).** The agent is given the
  (sub-)query plus a compact catalog of candidate concepts (`concept`, `definition`,
  `alternatives`, `concept_id` — optionally pre-narrowed by the vector shortlist
  below to keep the prompt bounded) and returns a **structured list of seed
  `concept_id`s** (Pydantic response model, `temperature` 0.1–0.2, a strong MoE such
  as `api.deepseekv4`/`api.gptoss`). Rationale: the agent resolves paraphrase,
  historical-German orthography, and *causal intent* ("what led to X" → seed the
  cause-concepts, not just the surface theme) better than pure nearest-neighbour, and
  it can pick **multiple** disjoint seeds for a compound query.
- **`metatheme_concepts` (small Qdrant collection) — the shortlist + fallback.** One
  point per `:MetaTheme`; vector = jina-v3 embedding of
  `concept + definition + alternatives + top_keyphrases`; payload = `concept_id`. It
  (i) supplies the bounded candidate shortlist the agent chooses from, and (ii) is
  the **deterministic fallback seeder** if the agent is unavailable / returns nothing
  / times out (top-K nearest concepts become the seeds directly). This keeps the
  graph a **separate** retriever (concept-space, independent of Layer-1 Descriptions →
  valid fusion) and reuses text the TF-IDF/LLM subsumption already produced. Small
  (dozens–low hundreds of nodes). Optional exactness upgrade: an Aura vector index on
  `centroid` (`STORE_CENTROID` on) — deferred.

> Seeding is the one step that genuinely benefits from the LLM (natural-language →
> nodes). Everything after seeding is deterministic by default (B.5).

### B.5 Graph → ranked files (runs **in parallel** to Layer 1)

Given the seed nodes from B.4, score every file. **Traversal is deterministic by
default**; the Graph Retriever Agent is invoked here **only when it demonstrably
improves accuracy** (see B.6), never as the default path:

- **Primary — Personalized PageRank / spreading activation** (Neo4j GDS): restart on
  the seed set, edge weight = `confidence`, propagate across the causal DAG → per-node
  mass → distribute to member files via `member_filepaths` (each file inherits its
  cluster's mass). Captures **multi-hop causal propagation** (e.g., a cause-theme
  lifting its effect-themes).
- **Alternative — weighted concept-overlap** (no GDS):

  ```
  score(f) = Σ over seed nodes s hit by query of
             overlap(query, s) × edge_weight(s ⇝ node(f)) × node_specificity(s)
  ```

  where `node_specificity` is IDF-like (rarer concept → higher weight) and
  `edge_weight` is the decayed product of causal-edge confidences along ≤2 hops.
  Lightweight fallback if GDS isn't available on the Aura tier.

Both yield a per-file score → file ranking. **Primary is default.** This is the graph
retriever that runs **parallel to Qdrant Layer 1**; the two rankings are fused in
Part C.

### B.6 Optional LLM assist on traversal (deterministic-first)

Traversal (PPR/spreading activation + `member_filepaths` inheritance) is a
**deterministic graph computation** and is the default — it is reproducible, cheap,
and has no per-query LLM latency. The Graph Retriever Agent is used **after** seeding
only where it is empirically better, and each assist has a deterministic fallback:

- **Candidate cases:** re-ranking/pruning traversal-reached nodes by causal relevance
  to the query; choosing PPR restart weights per seed; expanding along a specific
  causal-edge type (`:CAUSES` vs `:INFLUENCES`) when the query is explicitly causal.
- **Guard ("only if more accurate"):** enable an assist **only** when the standalone
  spot-check (C.4) shows it raises graded precision/nDCG over the deterministic
  baseline on the sample queries; otherwise keep the deterministic path. Record the
  decision in `fusion_defaults.json` (e.g. `graph_llm_assist: false` by default).
- **Fallbacks:** any LLM unavailability/timeout/parse-failure silently reverts to the
  deterministic PPR/overlap result, so the pipeline never blocks.

### B.7 Graph Retriever Agent — agentic provision (summary)

A single **Graph Retriever Agent** backed by `fau-llm-api.py`
(`FauLlmApi.chat_completions_api(...)`, structured Pydantic output, `temperature`
0.1–0.2, strong MoE model such as `api.deepseekv4` / `api.gptoss`) owns the graph
retriever's LLM decisions. Its responsibilities, in priority order:

| # | Responsibility | Mode | Fallback |
|---|----------------|------|----------|
| 1 | **Node seeding (default, always on)** — query (+ `metatheme_concepts` shortlist) → structured seed `concept_id`s | LLM by default | deterministic vector-NN top-K |
| 2 | **Query expansion** — neighbor concepts / `topic_terms` → HyDE terms | LLM | none (skip expansion) |
| 3 | **Self-query metadata** — extract `Category`/`Author`/`decade` → Qdrant Filter | LLM | no filter (recall-safe) |
| 4 | **Traversal assist (opt-in)** — re-rank/prune reached nodes, restart weights, edge-type focus | LLM **only if** C.4 shows accuracy gain (`graph_llm_assist`) | deterministic PPR/overlap |

**Design invariants:**

- **Agentic only where language→graph mapping is hard** (seeding, expansion,
  self-query); the **ranking math stays deterministic** (PPR/overlap) unless proven
  otherwise (row 4).
- **Structured I/O** — every call uses a Pydantic `response_model`; a parse failure is
  treated as unavailability and triggers the row's fallback.
- **Non-blocking** — any LLM timeout/error degrades gracefully to the deterministic
  path, so retrieval always completes.
- **Independence preserved** — the agent seeds from the concept catalog, never from
  Layer-1 Description hits, keeping the graph a valid independent signal for fusion.
- **Reproducibility** — enabled assists and chosen defaults are recorded in
  `fusion_defaults.json`; with the agent off, the whole graph retriever is fully
  deterministic.

---

## Part C — Fusion (two independent retrievers → one document prior)

Graph ranking (node/causal space) and Layer-1 dense ranking (description space) are
parallel experts over the same ~3337 files. Fuse over the **union** of both candidate
sets (the graph recovers archaic-lexical + causal-concept files Layer-1 dense misses).
Fusion is **app-side** (not Qdrant-native, since one signal comes from Neo4j).

### C.1 Equation — magnitude-aware prior

```
score(d) = z(cos(d)) + λ · z( log( PPR(d) + ε ) )
```

- **Prior framing:** vector = evidence, graph = prior (matches "graph edges carry
  causal guidance"). Additive (not multiplicative) → forgiving when one signal is
  noisy.
- **Normalization** `z(·)` computed over the **candidate union only**
  (`PPR>0` ∪ Layer-1 top-K), so files that are neither reached nor retrieved never hit
  the floor.
- **Consensus bonus:** files found by *both* retrievers rise.

### C.2 Distribution-aware ε (curbs `log(0) = −∞`)

```
ε = α · min{ PPR(d) : PPR(d) > 0 },   α_default = 0.1
```

Recomputed **per query** (PPR scale shifts with seed-set size); one decade below the
smallest reached mass. Unreached files → `log(ε)`, finite, at a common floor;
**winsorize** the log term at ~1st percentile so that floor can't dominate the
z-variance.

### C.3 λ — coarse, manual-overridable

- λ ∈ **[0, 2]** coarse continuous (0 = vector-only; 1 = equal footing after z-norm;
  up to 2 = graph-emphasized). Runtime config, **manual override always wins**.
- Default from the standalone spot-check (C.4); fallback **λ = 0.3** if unset.

### C.4 Standalone offline spot-check (decoupled from the live pipeline)

A **separate offline script** whose only output is `fusion_defaults.json
{lambda, alpha}`. The live pipeline just *reads* it; if absent, it uses hardcoded
fallbacks (λ=0.3, α=0.1) — so **absence of human supervision never blocks retrieval**.

1. Hand-pick ~10–12 queries across 4 types: paraphrase, rare-entity/needle,
   metadata-scoped, cross-domain **causal** (exercises the DAG).
2. Human grades top-10 fused chunks → graded precision@10 / manual nDCG@10.
3. **λ sweep** `{0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0}` → argmax mean grade, tie-break
   toward smaller λ.
4. **α sweep** `{0.01, 0.1, 0.5}` at best λ → pick the value that doesn't invert
   human-correct orderings; default 0.1 if indistinguishable.
5. Sanity: ε prevents −∞/NaN; winsorize percentile stable. Write
   `fusion_defaults.json`. Re-run only if corpus/ontology changes materially.

---

## Part D — Retriever Agent & end-to-end flow

### D.1 Query transformation (Retriever Agent)

Decompose the query into sub-queries. Per sub-query, run **two parallel retrievers**
plus build a filter:

- **(a) Graph:** **Graph Retriever Agent (`fau-llm-api.py`) seeds the nodes by
  default** — query (+ `metatheme_concepts` top-K shortlist) → structured seed
  `concept_id`s; deterministic vector-NN seeding is the fallback. Then the
  **deterministic** PPR/overlap traversal → per-file scores (LLM assist on traversal
  only if B.6's guard is satisfied). Also emits query-expansion (neighbor concepts /
  `topic_terms` into HyDE) and a metadata filter
  (`source_categories` / `source_authors` / `decade` → Qdrant Filter).
- **(b) Layer 1:** jina-v3 **dense** on `descriptions` + HyDE hypothetical Description
  + filter → ranked files.
- **(c) Self-query:** extract `Year`/`Category`/`Topics`/author → Qdrant payload
  Filter for Layer 2.

### D.2 Flow (per sub-query)

1. Run **(a)** graph file-ranking and **(b)** Layer-1 dense file-ranking **in
   parallel** (independent).
2. **Fuse** app-side over the union (Part C) → `doc-prior`.
3. **Layer 2** (Qdrant Query API): `prefetch` dense (jina-v3) + `prefetch` sparse
   (BM42), with the self-query filter → **RRF fusion** → **jina-reranker-v2** rerank →
   top ~20. Inject `doc-prior` as a **FormulaQuery soft boost**
   (`payload.ID ∈ prior set`, weighted by fused score) — a soft prior, **not** a hard
   gate (recall-safe; no eval).
   *Implemented (hybrid RRF stage):*
   [`retrieval/layer2_retriever.py`](retrieval/layer2_retriever.py)
   (`Layer2Retriever.retrieve`) runs the two `Prefetch` branches +
   `FusionQuery(Fusion.RRF)` server-side, then (when `rerank=True` and `JINA_API_KEY`
   is set) reorders the fused candidates with **jina-reranker-v2** over the raw
   `Text_Chunk` via [`retrieval/reranker.py`](retrieval/reranker.py)
   (`JinaReranker`, POST `https://api.jina.ai/v1/rerank`, model
   `jina-reranker-v2-base-multilingual` — multilingual, well-suited to historical
   German); it fails safe to RRF order if the key/API is unavailable. `build_filter()`
   builds the self-query `Filter`. The doc-prior `FormulaQuery` boost is the pending
   stage layered on top of these hits.
4. If decomposed: **RRF-merge** sub-query result lists.
5. Return raw `Text_Chunk` + citations
   (`ID`/`Title`/`Author`/`Year`/`Category`/`Topics`).

---

## Part E — `payload.ID` convention (collision-proof join key)

- `ID` = repo-root-relative path, exactly as stored in the ontology cache's
  `filepath` field, e.g. `dta_corpus/Wissenschaft/medizin/<stem>.md` (**no leading
  slash**). Resolves the ~1072 duplicate-filename collisions across category/parent
  dirs.
- **Payload-only, never vectorized** → pure keyword filter + lookup + join key.
- **Byte-identical string on both sides** (Qdrant `payload.ID` and Neo4j
  `member_filepaths`, both = the cache `filepath`) so the graph↔vector file join and
  the doc-prior boost match exactly. Qdrant point IDs use `uuid5(filepath)` to align
  with the ontology's `member_point_ids` and stay idempotent across re-ingests.

---

## Part F — Verification (manual)

1. **Qdrant:** `descriptions` ≈ 3337 (dense-only); `chunks` == total chunks (dense
   jina-v3 + BM42 sparse); payload indexes present; jina-reranker-v2 runs server-side
   after RRF.
2. **Neo4j:** `:MetaTheme` loaded; `source_authors` + `member_topics` enrichment
   present; causal DAG acyclic, `confidence ≥ 0.6`; PPR non-degenerate on sample
   seeds; file inheritance via `member_filepaths` works.
3. **Independence:** the Graph Retriever Agent / `metatheme_concepts` resolve query →
   seed nodes **without** using Layer-1 hits (parallelism preserved); agent-off
   fallback still seeds via vector-NN.
3a. **Seeding & traversal:** agent seeding returns valid `concept_id`s and falls back
   to vector-NN when unavailable; traversal is deterministic unless
   `graph_llm_assist` was enabled by the spot-check.
4. **Fusion:** ε distribution-aware, finite floor, no −∞; standalone spot-check writes
   `fusion_defaults.json`; pipeline falls back when absent; manual λ override honored.
5. **Join:** `payload.ID` = the cache `filepath` string (repo-root-relative, e.g.
   `dta_corpus/...`) matches byte-for-byte on both stores.

---

## Part G — Deliberate exclusions

- **Contextual Retrieval** (chunk-prefix augmentation) — skipped; chunk summaries
  indexed as-is.
- **Automated evaluation harness** — skipped; only the lightweight human spot-check
  sets defaults.

---

## Open items to confirm before build

1. Qdrant supports **BM42 sparse + native RRF FusionQuery** — ✅ confirmed on
   installed `qdrant-client 1.18.0` (Query API `Prefetch` + `FusionQuery(Fusion.RRF)`
   + sparse `Modifier.IDF`). **jina-reranker-v2** rerank stage still to be wired.
2. **jina-v3 embedding host** — ✅ available server-side. **Qdrant Cloud Inference**
   (default-on for clusters created after 2025-07-07) both hosts native dense/sparse
   models AND can **proxy external providers including Jina AI**, so jina-v3 can be
   embedded at upsert/query time through the Qdrant API with no separate process. The
   direct **Jina embeddings API** (`JINA_API_KEY`) is the alternative; local
   `jinaai/jina-embeddings-v3` is the offline fallback in
   [`retrieval/embeddings.py`](retrieval/embeddings.py).
3. **jina-reranker-v2** — ✅ implemented via the Jina `/v1/rerank` API
   ([`retrieval/reranker.py`](retrieval/reranker.py)); server-side, no local infra.
   (Not offered through Qdrant Cloud Inference, which proxies *embeddings* only.)
4. **GDS availability** on your Aura tier (else use the weighted concept-overlap
   fallback for graph ranking).

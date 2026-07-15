# Ontology_nodes.md — Concept Clustering → Cross-Domain Causal Ontology (Neo4j LPG)

**Goal.** Cluster DTA descriptions that share a very similar theme, assign each
cluster a **meta-theme** that is a *valid concept subsuming every member*, and
populate a **Labeled Property Graph (LPG) in Neo4j**. Each meta-theme becomes a
**node** whose **properties aggregate the metadata** of its member descriptions and
titles. **Edges exist only for concrete causal / influential relationships** between
meta-themes — no structural `is-a` edges.

**Hard dependency boundary.** This pipeline uses **only**:

- `dta_corpus/` — source markdown (`## Description:` / `## Topics:` blocks).
- `fau-llm-api.py` — `FauLlmApi.chat_completions_api(...)` for labeling, subsumption
  arbitration, and causal-edge assertion (structured Pydantic output).
- `visualization/` — the on-disk embedding cache under `visualization/cache/`
  (`description_embeddings.npy` + `description_meta.json`, and the `topics_*`
  counterparts) and the jina-v3 embedding recipe in
  `visualization/description_embedder.py`.

It **must not** import or call anything under `ontology/`, `agents/`, `ingestion/`,
`retrieval/`, or `api/`. All outputs are written by **new self-contained code** that
talks to Neo4j directly via the official Python driver — never through
`ontology/build_ontology.py` or the RDF stack.

**Suggested home for new code (all self-contained, under `visualization/`):**

- `visualization/concept_pipeline/`
  - `cluster_concepts.py`  (Steps 1–2)
  - `label_concepts.py`    (Step 3)
  - `aggregate_metadata.py`(Step 4 — build node property bags)
  - `causal_edges.py`      (Step 5)
  - `load_neo4j.py`        (Step 6 — MERGE nodes + edges into Neo4j)
  - `run_pipeline.py`      (orchestrates 1→6)
- Intermediate artifacts → `visualization/concept_pipeline/out/`:
  `concepts.json`, `meta_theme_nodes.json`, `causal_edges.json`.
- Final store: a **Neo4j** database (LPG), populated via Cypher `MERGE`.

---

## Grounded facts the plan relies on

- **Embedding cache** (`visualization/cache/`), produced by
  `visualization/description_embedder.py`:
  - `description_embeddings.npy` — `(N=3337, 1024)` `float32`, **jina-embeddings-v3**,
    cosine space, **L2-normalized**.
  - `description_meta.json` — `{source, corpus_hash, count, rows: [...]}`, each row =
    `{point_id, parent, category, filepath, text}`. Row order matches the `.npy`
    row order 1:1. The `topics_*` pair has the same schema (title/keyword text).
- **Re-embedding new phrases** (Step 3 subsumption): reuse the exact recipe from
  `description_embedder.embed_texts` — `SentenceTransformer("jinaai/jina-embeddings-v3",
  trust_remote_code=True, truncate_dim=1024)`, `encode(..., task="separation",
  normalize_embeddings=True)`. Same space ⇒ cosine comparisons are valid.
- **LLM access** (`fau-llm-api.py`): `api = FauLlmApi();
  api.chat_completions_api(model, system_prompt, user_prompt, temperature=0.1,
  response_model=<StructuredResponse subclass>, timeout=...)`. Prefer a strong MoE
  model (`api.deepseekv4` or `api.gptoss`) for labeling / causal reasoning; keep
  `temperature` low (0.1–0.2) for determinism.
- **Neo4j driver**: use the official `neo4j` Python package (new dependency).
  Target is **Neo4j AuraDB Free** (managed cloud). Connection uses the
  **`neo4j+s://`** TLS scheme with env vars loaded from a git-ignored `.env`
  (`NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`, `NEO4J_DATABASE`). The existing
  `Neo4j-*.txt` at project root is the Aura credentials dump; copy its values into
  `.env` and keep both out of git.

**AuraDB Free constraints baked into this plan:**

- **APOC Core only** (not APOC Full). To stay portable, node/edge upserts use
  **static per-type `MERGE`** (four fixed branches for the causal relationship
  types); `apoc.merge.relationship` is noted as an optional convenience, not a
  dependency.
- **Size caps** (~200k nodes / 400k rels): irrelevant here — the graph is dozens to
  low-hundreds of `:MetaTheme` nodes plus a few hundred causal edges.
- **Idle pause** after 3 days: the loader retries the initial connection.
- **`centroid` property off by default** (1024 floats/node) — enable only if you
  later want an Aura vector index for in-graph similarity.

---

## Target LPG data model (Neo4j)

**Node label:** `:MetaTheme`. One node per validated meta-theme; members are folded
in as node properties (no member nodes, no `is-a`/containment edges). All property
values are Neo4j-legal primitives or arrays of primitives — **map/dict properties are
dropped at load** (see `parent_histogram`/`category_histogram` below).

### Node properties (`:MetaTheme`)

| Property | Type | Source step | Meaning |
|----------|------|-------------|---------|
| `concept_id` | str (unique) | 4 | **Merge key.** Slug of `concept` (e.g. `moral-conflict`), disambiguated by `-<cluster_id>` on slug collision. Backed by a uniqueness constraint. |
| `cluster_id` | int | 1–2 | HDBSCAN cluster index the node was built from; lets Step 5 rejoin the 1024-D centroid by id. |
| `concept` | str | 3 | The meta-theme label — a 1–4-word noun phrase that validly **subsumes every member** (a genus, not a keyword). |
| `definition` | str | 3 | One-sentence intensional definition of `concept`. |
| `alternatives` | list<str> | 3 | 2–4 equivalent phrasings of the same concept (paraphrase aliases); the geometrically best-fitting candidate may be promoted to the front during subsumption verification. |
| `coherence` | float | 2 | Mean cosine of members to the L2-normalized centroid in 1024-D — how tightly the cluster holds together. |
| `subsumption_mean` | float | 3 | Cosine of the chosen concept phrase to the cluster centroid — how well the label covers the cluster on average. |
| `subsumption_min` | float | 3 | Minimum cosine of the concept phrase to the representative members — worst-case subsumption. |
| `member_count` | int | 4 | Number of member descriptions in the cluster. |
| `member_point_ids` | list<str> | 4 | `point_id`s of all members — provenance back to the embedding-cache rows. |
| `member_filepaths` | list<str> | 4 | Member file paths — provenance back to `dta_corpus/`. |
| `source_parents` | list<str> | 4 | Distinct top-level DTA parents present (Belletristik, Gebrauchsliteratur, Wissenschaft, Zeitung). |
| `source_categories` | list<str> | 4 | Distinct immediate categories of the members (e.g. `drama`, `medizin`). |
| `cross_domain` | bool | 4 | `True` when members span more than one `source_parent` — a cross-domain meta-theme. |
| `top_keyphrases` | list<str> | 3 | c-TF-IDF terms (unigrams/bigrams) that most distinguish this cluster's **descriptions** from the rest. |
| `title_terms` | list<str> | 4 | Most frequent distinctive terms from member **titles** (the `topics` cache). |
| `representative_titles` | list<str> | 4 | Titles of the ≤8 centroid-nearest members. |
| `representative_snippets` | list<str> | 2–4 | Short description excerpts of the same ≤8 representatives — human-readable evidence of the theme. |
| `year_min` / `year_max` | int (optional) | 4 | Temporal span, present only when a 4-digit year is parseable from member text/titles. |
| `centroid` | list<float>[1024] (optional) | 4 | 1024-D cluster centroid — **off by default** (`STORE_CENTROID=False`); enable only for an in-graph Aura vector index. |
| `parent_histogram` / `category_histogram` | map | 4 | Member counts per parent/category. **Computed in Step 4 but intentionally dropped at load** — Neo4j cannot store map properties; the distinct-value lists above preserve the coverage information. |

### Relationship types (edges) — causal/influential ONLY

All edges go `(:MetaTheme)-[REL]->(:MetaTheme)` where `REL` is asserted by the LLM in
Step 5. The set is closed to the four types below; `NONE`, mere similarity,
co-occurrence, and `is-a`/part-of are never stored. Edges form a **DAG** (a final pass
drops any edge that would close a cycle, keeping higher-confidence edges first).

| Edge type | Direction meaning (A→B) |
|-----------|-------------------------|
| `:CAUSES` | A **brings about** B (strong, direct causation). |
| `:ENABLES` | A **makes B possible** (necessary/facilitating condition, not full cause). |
| `:PRECONDITION_OF` | A **must hold before** B can occur (temporal/logical prerequisite). |
| `:INFLUENCES` | A **shapes** B without strict causation (weaker, non-deterministic influence). |

### Edge properties

| Property | Type | Meaning |
|----------|------|---------|
| `confidence` | float 0–1 | LLM-calibrated strength of the asserted link; only edges with `confidence ≥ 0.6` are kept. |
| `rationale` | str | One-sentence justification grounded in the two concepts' definitions. |
| `asserted_by` | str | Name of the model that asserted the edge (`api.deepseekv4`). |

> Note: earlier drafts listed an `evidence_point_ids` edge property; the implemented
> `CausalEdge` model does not emit it, so it is not stored on edges (member provenance
> lives on the nodes via `member_point_ids`).

---

## Step 1 — Cluster for high **purity** (not coverage)

**Objective.** Produce many tight, conceptually homogeneous clusters. Accept more
noise; over-merging siblings is worse than leaving points unassigned, because each
cluster must be subsumable by a *single* meta-theme concept.

**Procedure (`cluster_concepts.py`):**

1. **Load** `description_embeddings.npy` (X: `(N,1024)`) and the aligned rows from
   `description_meta.json`. Load the `topics_*` pair too (used for title metadata in
   Step 4); align by `point_id`.
2. **Reduce to a dedicated clustering space** (separate from any 3-D display):
   `umap.UMAP(n_components=10, metric="cosine", n_neighbors=30, min_dist=0.0,
   random_state=42)`. HDBSCAN density estimates are unreliable in 1024-D (distance
   concentration); a ~10-D manifold preserves neighborhood topology.
3. **Cluster with leaf selection** for fine concepts:
   `hdbscan.HDBSCAN(min_cluster_size=∈[15..30], min_samples=∈[5..15],
   cluster_selection_method="leaf", metric="euclidean",
   cluster_selection_epsilon=tunable, prediction_data=True)`.
   `leaf` keeps granular, unambiguous clusters. Keep category supervision **off** —
   concepts are *allowed* to cross DTA categories.
4. **Parameter selection heuristic.** Grid `min_cluster_size ∈ {15,20,25,30}` ×
   `min_samples ∈ {5,10,15}`; for each fit compute `clusterer.relative_validity_`
   (DBCV approximation) and the noise fraction. Pick the config with **highest
   `relative_validity_`** subject to `noise_fraction ≤ 0.40`.

**Output:** cluster label per row + retained `clusterer`.

---

## Step 2 — **Coherence gate** (does one concept plausibly fit all members?)

**Objective.** Reject or split clusters that are dense but *conceptually mixed*,
measured in the **full 1024-D** space.

**Procedure (`cluster_concepts.py`, continued):**

1. For each candidate cluster `c` with member rows `I_c`:
   - Take the **1024-D normalized** vectors `X[I_c]`.
   - Centroid `μ_c = normalize(mean(X[I_c]))`.
   - **Coherence** `coh(c) = mean_i cosine(X[i], μ_c)`; also record the worst member
     `min_i cosine(X[i], μ_c)`.
2. **Gate:**
   - `coh(c) ≥ τ_high` → **accept** as a concept candidate.
   - `τ_low ≤ coh(c) < τ_high` → **recursively sub-cluster** `X[I_c]` (re-run Step 1
     on that subset with a smaller `min_cluster_size`), then re-gate children.
   - `coh(c) < τ_low` or a small far tail → drop outlier members to noise; discard if
     it collapses.
3. **Threshold calibration.** Set `τ_high` from the empirical `coh` distribution
   (e.g. the 40th percentile) so it adapts to embedding scale.

**Output:** coherent concept candidates = `{cluster_id, member point_ids, centroid,
coh, representative_member_ids}` (k = 8 centroid-nearest members).

---

## Step 3 — Assign a **meta-theme** and **verify subsumption**

**Objective.** One genus-level concept + short definition per cluster, proven to
subsume every member.

**3a. Draft label (two independent signals):**

1. **c-TF-IDF keyphrases** (statistical, no LLM): treat each cluster as one document
   (concatenated member descriptions); class-based TF-IDF across clusters yields the
   top distinctive terms per cluster (also reused as `top_keyphrases` in Step 4).
2. **LLM abstraction** (`label_concepts.py` via `fau-llm-api.py`): feed the k
   representative descriptions + the keyphrases; request one genus concept + a
   one-sentence definition. Structured output:

   ```python
   class ConceptLabel(StructuredResponse):
       concept: str            # short noun-phrase, the node label
       definition: str         # one-sentence intensional definition
       alternatives: list[str] # 2-3 fallback names
   ```

   Constraints: the label must be an abstract concept **every** listed description
   instantiates — not a keyword list, not a title, no proper nouns.
   `temperature=0.1`, `model=api.deepseekv4`.

**3b. Subsumption verification (embedding-based validity test):**

1. **Embed** `concept + definition` with the same jina-v3 recipe → `v_concept`
   (1024-D, normalized).
2. Compute `cosine(v_concept, X[i])` for **every** member.
3. **Pass** if `min_i cosine ≥ σ_min` AND `mean_i cosine ≥ σ_mean`
   (e.g. `σ_min ≈ 0.30`, `σ_mean ≈ 0.45`, calibrated). Otherwise:
   - Minority fails → **split** (re-cluster the failing members, relabel).
   - Systematic mismatch → **relabel** with failing members shown as counter-examples
     (≤2 retries).

**Output:** validated `concepts.json` — one entry per accepted meta-theme with its
label, definition, subsumption stats, and member `point_id`s.

---

## Step 4 — Build the **meta-theme node** (aggregate member metadata as properties)

**Objective.** For each validated concept, assemble the `:MetaTheme` node's property
bag by **folding the metadata of its member descriptions and titles into the node**.
There are **no member nodes and no containment edges** — the members live entirely as
aggregated node properties.

**Procedure (`aggregate_metadata.py`):**

For each concept `c` with member rows `I_c` (joined across the `description` and
`topics` caches by `point_id`):

1. **Provenance lists:** `member_point_ids`, `member_filepaths`, `member_count`.
2. **Domain spread:** `source_categories = sorted(set(row.category))`,
   `source_parents = sorted(set(row.parent))`,
   `cross_domain = len(source_parents) > 1 or len(source_categories) > 1`.
3. **Description signal:** `top_keyphrases` (reuse Step-3a c-TF-IDF),
   `representative_snippets` = trimmed description excerpts of the k centroid-nearest
   members.
4. **Title signal:** from the `topics` text and filename stems of members, compute
   `title_terms` (distinctive terms via the same c-TF-IDF over titles) and
   `representative_titles` for the k representatives.
5. **Temporal signal (optional):** parse a 4-digit year from member text/titles; set
   `year_min` and `year_max` (temporal span). *(No `year_hist` is emitted.)*
6. **Quality signal:** carry `coherence`, `subsumption_min`, `subsumption_mean` from
   Steps 2–3. Optionally store the 1024-D `centroid` for later similarity queries.

**Output:** `meta_theme_nodes.json` — a list of fully-populated `:MetaTheme` property
bags keyed by `concept_id`.

---

## Step 5 — Assert **causal / influential** relationships (the only edges)

**Objective.** Connect meta-theme nodes with **concrete causal or influential**
edges. Proximity in embedding space is *not* causality, so this is an explicit,
evidence-backed reasoning pass — and it is the **only** source of edges in the graph.

**Procedure (`causal_edges.py`):**

1. **Candidate generation** (cheap prefilter to bound LLM calls): propose ordered
   meta-theme pairs `(A → B)` from (a) high centroid cosine (thematic adjacency) and
   (b) member co-occurrence across `category`/`topics`. Keep top-M candidates.
2. **LLM causal arbitration** (`fau-llm-api.py`, structured output):

   ```python
   class CausalEdge(StructuredResponse):
       source: str          # concept_id
       target: str          # concept_id
       relation: str        # CAUSES | ENABLES | PRECONDITION_OF | INFLUENCES | NONE
       confidence: float    # 0..1
       rationale: str       # 1-2 sentences citing member evidence
   ```

   Prompt with both concept labels + definitions + a few representative member
   snippets/titles from each; ask whether a **concrete causal or influential** link
   holds and in which direction. `temperature=0.1`, `model=api.deepseekv4`.
   **Discard** `relation == "NONE"` or `confidence < 0.6`.
3. **Consistency check.** Reject edges creating obvious contradictions (mutual
   `CAUSES`); keep the higher-confidence direction. Flag low-confidence edges for
   human review rather than auto-accepting.
4. **Attach edge properties:** `confidence`, `rationale`, `asserted_by`. *(No
   `evidence_point_ids` is stored on edges; member provenance lives on the nodes via
   `member_point_ids`.)*

**Output:** `causal_edges.json`.

---

## Step 6 — Load into **Neo4j** (LPG)

**Procedure (`load_neo4j.py`, official `neo4j` driver):**

1. **Constraints/indexes (idempotent):**

   ```cypher
   CREATE CONSTRAINT metatheme_id IF NOT EXISTS
   FOR (m:MetaTheme) REQUIRE m.concept_id IS UNIQUE;
   ```

2. **Upsert nodes** from `meta_theme_nodes.json`:

   ```cypher
   UNWIND $nodes AS n
   MERGE (m:MetaTheme {concept_id: n.concept_id})
   SET m += n.props;   // concept, definition, member_* , source_*, cross_domain,
                       // top_keyphrases, title_terms, representative_*, year_*, ...
   ```

   (Neo4j property values must be primitives or arrays of primitives — store lists
   like `member_point_ids` as `list<str>`; do not nest maps.)

3. **Upsert causal edges** from `causal_edges.json`. The shipped loader uses a **static
   per-type `MERGE`** (one fixed branch per relation type) so it needs no APOC plugin on
   Aura Free:

   ```cypher
   UNWIND $edges AS e
   MATCH (a:MetaTheme {concept_id: e.source})
   MATCH (b:MetaTheme {concept_id: e.target})
   MERGE (a)-[r:CAUSES]->(b)      // one such block per relation type
   SET r.confidence = e.confidence,
       r.rationale  = e.rationale,
       r.asserted_by = e.asserted_by;
   ```

   *Optional convenience (not used by default):* where APOC Core is available, a single
   dynamic `apoc.merge.relationship(a, e.relation, {}, {...}, b)` can replace the four
   fixed blocks.

4. **Batch** with `UNWIND` in chunks; wrap in an explicit transaction; run
   idempotently (re-runs `MERGE`, never duplicating).

---

## Parameters & thresholds (defaults to tune)

| Stage | Parameter | Default | Selector |
|------|-----------|---------|----------|
| UMAP (cluster space) | `n_components` | 10 | sweep {5,10,15,30}; largest with non-collapsed DBCV |
| UMAP | `n_neighbors` / `min_dist` | 30 / 0.0 | fixed |
| HDBSCAN | `min_cluster_size` / `min_samples` | 20 / 10 | max `relative_validity_`, noise ≤ 0.40 |
| HDBSCAN | `cluster_selection_method` | `leaf` | granular concepts |
| Coherence gate | `τ_high` | ~P40 of `coh` dist. | data-adaptive percentile |
| Subsumption | `σ_min` / `σ_mean` | 0.30 / 0.45 | calibrate on a labeled sample |
| Causal | `confidence` | ≥ 0.60 | LLM-reported; human review below |
| LLM | model / temperature | `deepseekv4` / 0.1 | deterministic structured output |

---

## Verification

1. **Purity:** print per-cluster `coh` distribution + noise fraction; confirm chosen
   HDBSCAN config maximizes `relative_validity_` under the noise cap.
2. **Subsumption:** every accepted concept satisfies `min_i cosine ≥ σ_min`; log any
   concept that needed a split/relabel.
3. **Node metadata:** for a sample `:MetaTheme`, confirm `member_count ==
   len(member_point_ids)` and that `source_parents`/`source_categories` match the
   members; check `cross_domain` is set correctly.
4. **Edges are causal-only:** Cypher `MATCH ()-[r]->() RETURN DISTINCT type(r)`
   returns only `CAUSES|ENABLES|PRECONDITION_OF|INFLUENCES`; there are **no**
   structural/`is-a` relationship types and no member nodes
   (`MATCH (n) RETURN DISTINCT labels(n)` → only `["MetaTheme"]`).
5. **Causal sanity:** manually review a sample of high-confidence edges against the
   cited member snippets; confirm direction is defensible and no cycles remain.
6. **Boundary check:** `grep` the new package for imports — zero references to
   `ontology/`, `agents/`, `ingestion/`, `retrieval/`, `api/`.
7. **Provenance:** pick a node in Neo4j Browser, follow its `member_filepaths` back to
   the exact files under `dta_corpus/`.

## Technological concepts — how the ontology is built (conceptual walk-through)

This section explains the *ideas* behind each stage — what problem it solves and why
the chosen technique works — rather than the code. It follows the data from raw
descriptions to a queryable causal graph in Neo4j Aura.

### 1. Text embeddings — turning descriptions into geometry

Every DTA `## Description:` block is represented as a single high-dimensional vector
(an **embedding**) produced by a neural sentence-embedding model (**jina-embeddings-v3**).
The model is trained so that texts with similar meaning land close together and
unrelated texts land far apart, so *semantic similarity becomes geometric distance*.
Two design choices matter here:

- **Cosine geometry with normalized vectors.** Each vector is scaled to unit length,
  so the only thing that distinguishes two texts is the *angle* between them, not their
  magnitude. This makes "how similar are these two descriptions?" a simple, stable
  cosine measurement and lets us average vectors to get a meaningful cluster centre.
- **A reused embedding cache.** The corpus is embedded once and stored on disk
  (vectors plus aligned metadata rows). Everything downstream reads this cache, so the
  pipeline never re-runs the expensive embedding step — it only re-embeds a handful of
  short *concept phrases* later, using the exact same model recipe so the new vectors
  live in the same space and remain directly comparable.

### 2. Dimensionality reduction — making density meaningful

Raw embeddings have 1024 dimensions. In such high-dimensional spaces distances
"concentrate" (everything looks roughly equidistant), which defeats density-based
clustering. To fix this we first project the vectors down to a compact ~10-dimensional
manifold with **UMAP (Uniform Manifold Approximation and Projection)**. UMAP is a
non-linear technique that preserves *neighbourhood structure* — points that were close
in the original space stay close — while discarding the noise dimensions that confuse
clustering. The reduction is done in a dedicated clustering space (separate from any
2-/3-D space used only for display), and cosine is used as UMAP's metric to stay
consistent with the embedding geometry.

**Why UMAP (and not PCA or t-SNE)?** **PCA** is linear and cannot unfold the curved
semantic manifold that a sentence-embedding model produces — it would flatten distinct
themes onto overlapping axes. **t-SNE** preserves only *local* neighbourhoods, badly
distorts global distances, and is non-deterministic run-to-run, so density estimates
built on top of it are unstable. UMAP preserves both local *and* global structure,
runs deterministically with a fixed seed (reproducible clusters), and scales to the
whole corpus — so the density estimates HDBSCAN computes afterward are trustworthy.

### 3. Density clustering — discovering themes without fixing their number

We do **not** know in advance how many themes exist, and themes are unevenly sized. So
we use **HDBSCAN**, a density-based clustering method that:

- finds clusters as connected regions of high density and **decides the number of
  clusters automatically**;
- **labels sparse points as noise** instead of forcing every description into a cluster
  (purity over coverage — a cluster we keep should be subsumable by *one* concept);
- uses a *leaf* selection strategy to prefer many small, conceptually homogeneous
  clusters rather than a few broad ones.

Because clustering quality depends on two sensitivity knobs (minimum cluster size and
minimum samples), we sweep a small grid and score each result with an internal validity
measure (**DBCV**, density-based cluster validity, which rewards dense, well-separated
clusters) subject to a cap on how much data is left as noise. The configuration with the
best validity under that noise ceiling is selected. The chosen run yields the working
set of candidate themes.

**Why density-based clustering (and not *k*-means, spectral, or agglomerative)?** The
choice is driven by the structure of the problem — subsuming descriptions under a
*single* valid meta-theme — which matches what density methods do well and what the
alternatives do badly:

- **Unknown number of themes.** The corpus has a latent, data-determined number of
  themes. HDBSCAN infers the cluster count from the density structure, whereas *k*-means,
  spectral clustering, and agglomerative-with-a-cut all require fixing `k` (or a cut
  height) in advance. A wrong `k` would either merge distinct themes or fragment coherent
  ones — fatal when each cluster must be nameable by one concept.
- **Purity over coverage — noise must be allowed.** The design deliberately prefers
  leaving ambiguous descriptions unassigned over forcing them into a cluster. HDBSCAN
  natively marks low-density points as noise; partitional methods like *k*-means are
  *exhaustive* (every point joins its nearest centroid), so outliers and "in-between"
  texts get dragged in and pollute the very homogeneity the labelling step depends on.
- **Unequal, non-spherical themes.** Themes vary enormously in frequency (dozens vs.
  hundreds of members) and form irregular shapes in embedding space. HDBSCAN finds
  arbitrarily-shaped clusters of *varying* density; *k*-means assumes roughly equal-sized,
  isotropic blobs and is biased toward balanced partitions. Plain DBSCAN handles shape but
  assumes one global density (a single `eps`), whereas HDBSCAN's hierarchical formulation
  copes with clusters of *different* densities — exactly what a mixed literary / scientific
  / newspaper corpus looks like.
- **Fits the embedding geometry.** Meaning is expressed as local neighbourhood density on
  a manifold, so density connectivity is the natural notion of "these texts are about the
  same thing" — a better match than centroid-distance compactness around a mean (hence the
  UMAP→HDBSCAN pairing rather than *k*-means on raw vectors).
- **Built-in model selection.** HDBSCAN exposes an internal validity score (DBCV) and
  membership stability, enabling the principled grid sweep under a noise cap; equivalent
  selection for *k*-means (elbow / silhouette) is weaker on noisy, non-spherical data.

The accepted trade-off — density methods can yield high noise and are sensitive to their
size knobs — is mitigated by the UMAP reduction (which restores meaningful density before
clustering) and by the grid sweep with a noise ceiling.

### 4. Coherence gating — is one concept plausible for the whole cluster?

A cluster can be dense yet still mix two ideas. Before naming it, we test **conceptual
homogeneity** back in the full 1024-D space: compute the cluster centroid and measure
each member's cosine to it. High mean coherence means a single concept can plausibly
cover the cluster; a low value flags a mixed cluster for splitting or trimming. We also
keep the handful of *most central* members as **representatives** — these are the
cleanest examples of the theme and are reused for naming and as human-readable evidence.

### 5. Concept labelling — from a cloud of texts to a named meta-theme

Naming combines a statistical signal with a reasoning signal:

- **c-TF-IDF (class-based TF-IDF)** treats each cluster as one document and ranks the
  words/phrases that are distinctive to *that* cluster versus all others. This surfaces
  the vocabulary that characterizes the theme, with no LLM cost.
- **LLM abstraction.** The representative passages plus those keyphrases are handed to a
  large language model (DeepSeek-V4, accessed through the FAU LLM API with **structured
  output** so it returns clean fields, not free prose). The model is instructed to
  produce a genuine *genus-level* concept — a short noun phrase that **subsumes every
  member** — together with a one-sentence definition and a few equivalent phrasings
  (alternatives). Low temperature keeps the output deterministic.

**Why low temperature and structured output?** A knowledge artifact should be
reproducible, so a temperature of ~0.1 minimizes sampling randomness and makes repeated
runs converge on the same labels. Requesting **structured (schema-validated) output**
rather than free prose guarantees the model returns clean, machine-parseable fields
(`concept`, `definition`, `alternatives`); this prevents stray commentary from corrupting
the downstream JSON and removes brittle text-parsing from the pipeline.

### 6. Subsumption verification — proving the label actually fits

An LLM label is only trusted if the geometry agrees. We **re-embed** the concept phrase
(and its alternatives) with the same jina-v3 recipe and measure their cosine to the
cluster centroid and to the representative members. The best-fitting phrasing is chosen;
if it clears a minimum threshold the label is accepted, and its mean/worst-case
similarity are recorded as `subsumption_mean`/`subsumption_min`. This turns "does this
name really cover the cluster?" into a measurable validity check rather than a matter of
trust.

### 7. Metadata aggregation — folding members into node properties (the LPG idea)

The graph deliberately has **no member nodes**. Instead, everything about a theme's
members is *aggregated into the theme node's properties* — this is the core strength of
a **Labeled Property Graph (LPG)**, where nodes and edges carry rich attributes
directly. **Why fold members in rather than model them as nodes?** Turning each of the
~3,300 descriptions into its own node would force structural `is-a`/containment edges
(explicitly out of scope) and would bury the few dozen meaningful causal edges among
thousands of membership edges, making the graph unreadable. Folding members into node
properties keeps the graph small (dozens of nodes), keeps *every* edge causal, and still
preserves full provenance through `member_point_ids` / `member_filepaths`. For each theme
we join the description and title caches by a stable member id
and roll up: provenance (member ids and file paths back to `dta_corpus/`), domain spread
(which DTA parents and categories appear, and whether the theme is `cross_domain`),
characteristic vocabulary from descriptions and titles, representative titles/snippets,
optional temporal span, and the quality scores from earlier steps. A stable, unique
`concept_id` (a slug of the concept name) is assigned as the node's identity key.

### 8. Causal edge inference — relationships that similarity cannot give

Proximity in embedding space means "similar", not "causes". Relationships are therefore
inferred in an explicit reasoning pass, not read off the geometry:

- **Candidate prefiltering.** To bound cost, only *thematically adjacent* pairs (each
  theme's nearest neighbours by centroid cosine) are considered as candidates — distant,
  unrelated themes are unlikely to have a defensible causal link.
- **LLM causal arbitration.** For each candidate pair the model is shown both concepts
  and their definitions and asked whether a concrete **causal or influential** link
  holds and in which *direction*, choosing from `CAUSES`, `ENABLES`, `PRECONDITION_OF`,
  `INFLUENCES`, or `NONE`. It returns a calibrated confidence and a short rationale.
  Weak (`NONE` or low-confidence) links are discarded.
- **DAG enforcement.** Kept edges are added highest-confidence first, and any edge that
  would close a cycle is dropped. This guarantees the causal graph is acyclic — a
  meaningful constraint for "A leads to B" style relationships. **Why acyclicity?** Causal
  and precondition semantics imply a temporal-logical ordering, so a cycle (A causes B
  which ultimately causes A) is a contradiction. Keeping the graph acyclic makes it
  interpretable and enables topological reasoning — tracing ancestors/descendants and
  influence chains — which a graph with cycles cannot support.

### 9. Loading into Neo4j Aura — persisting the property graph

The final store is **Neo4j AuraDB Free**, a managed cloud graph database. Integration
is done with the official Neo4j Python driver over an encrypted `neo4j+s://` connection,
with credentials read from a git-ignored `.env`. Conceptually:

- **A uniqueness constraint** on `concept_id` guarantees one node per meta-theme and
  makes upserts safe.
- **Idempotent upserts (`MERGE`).** Nodes and edges are merged rather than blindly
  inserted, so re-running the pipeline updates the same graph instead of duplicating it;
  a `--wipe` option clears prior theme nodes for a clean rebuild.
- **Batched writes.** All nodes (and all edges of a given type) are sent in a single
  parameterized statement that expands a list server-side, which is far more efficient
  than one query per row.
- **Portability over convenience.** Because Aura Free ships only APOC Core, edges are
  created with four fixed per-type `MERGE` statements — one for each relationship type —
  rather than a dynamic APOC helper, so the loader needs no special plugins.
- **Property constraints.** Neo4j properties must be primitives or arrays of primitives.
  Lists (member ids, keyphrases, etc.) are stored directly; the per-parent/per-category
  *histograms* are map-shaped and therefore dropped at load, with their information
  preserved by the distinct-value lists.

### 10. Verification and the dependency boundary

The result is validated conceptually as well as mechanically: cluster purity and noise
are inspected, every accepted concept must pass the subsumption threshold, node counts
must match their member lists, and a graph query confirms only the four causal edge
types (and only `:MetaTheme` nodes) exist. Throughout, the pipeline stays inside a
**hard dependency boundary** — it reads only the embedding cache, the DTA corpus, and
the LLM API, and never touches the project's RDF/ontology, agent, ingestion, or
retrieval stacks — so the causal LPG is a self-contained artifact.

---

## Scope

- **In scope:** clustering, coherence gating, concept labeling + subsumption,
  member-metadata aggregation into node properties, causal/influential edge
  assertion, and Neo4j LPG loading — all driven from the existing embedding cache and
  `fau-llm-api.py`.
- **Out of scope / excluded:** RDF/Turtle output and the project `ontology/` builder,
  `agents/`/`retrieval/` stacks, re-running the embedder (reuse the cache; only
  re-embed short concept phrases), separate member nodes, any structural `is-a`
  edges, and auto-accepting causal edges without a review pass.

## New dependencies

- `neo4j` (official Python driver). Everything else (`umap-learn`, `hdbscan`,
  `sentence-transformers`, `scikit-learn`, `numpy`) is already present for the
  visualization stack.

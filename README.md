# Ontology-Guided Agentic RAG

Question answering over 3,337 German historical documents from the
[Deutsches Textarchiv](https://www.deutschestextarchiv.de/) (1525–1918). This
is the code of the Master's thesis *Cross-domain Ontology driven Agentic RAG
over Gigantic Collection of German Historic Text* (FAU Erlangen-Nürnberg).

The system builds a two-level ontology of **66 themes and 191 sub-themes**
from the corpus. A team of LLM agents uses it to decide which documents to
read before it searches for passages. A chat UI shows the sub-questions, the
cited answer and the route each sub-question took through the ontology.

## What the architecture does

```
 offline                                  query time (per question)
 ───────                                  ────────────────────────
 DTA corpus                               question
   │ semantic chunking + summaries          │ Orchestrator: split into ≤ 4 sub-questions
   ▼                                        ▼
 Layer-1 vectors (Qdrant)                 Graph Retriever: nominate themes (catalog,
 Layer-2 raw-chunk index (local Qdrant)     concept vectors, chunk probe)
   │                                        │ Reflector: pick ≤ 3 seed themes
   ▼                                        ▼
 Ontology construction                    ontology walk (personalised PageRank over
   themes (Leiden) → sub-themes (HDBSCAN)   themes, sub-themes, RELATES_TO links)
   → NLI membership check                   │ Reflector: pick sub-themes, then documents
   → evidence-graded RELATES_TO links       ▼
   → Neo4j AuraDB (Ontology v4.3)         document prior (≤ 40 documents)
                                            │ Layer 2: BM25 + Qwen3 MaxSim, RRF,
                                            │ jina-reranker-v2 cross-encoder
                                            ▼
                                          Tier 2: LLM grades chunks, keep rule
                                            │
                                            ▼
                                          Generator: answer with chunk citations
```

- **Offline.** Ingestion chunks every document semantically and indexes
  each chunk twice: by summary (Layer 1, jina-embeddings-v3) and by raw text
  (Layer 2, Qwen3-Embedding-4B multi-vector + German BM25). The ontology
  pipeline groups documents into themes and sub-themes, keeps only members
  that an NLI model confirms, and links themes only where several clustering
  runs agree. The result goes to Neo4j.
- **Query time.** The Orchestrator splits a question into sub-questions and
  runs one retrieval chain per sub-question in parallel. Each chain finds
  seed themes, walks the ontology, and lets the Reflector choose sub-themes
  and documents. Passage search then runs only inside those documents. An
  LLM grades the returned chunks, and the Generator answers from the kept
  ones with numbered citations. A plain vector route (Vector Retriever,
  Layer 1) serves as the alternative.

## Repository layout

| Thesis term | Code |
|---|---|
| Orchestrator (decomposition, fan-out, keep rule, evidence set) | `agents/orchestrator.py` |
| Graph Retriever (theme nomination, chunk probe, pools, shortlists) | `agents/graph_retriever_agent.py` |
| Ontology walk, document scores | `agents/graph_walk.py` |
| Reflector (seed, sub-theme and document selection; Tier 2) | `agents/reflector_agent.py` |
| Vector Retriever (vector route, Layer 1) | `agents/vector_retriever_agent.py` |
| Layer 2 (chunk search) | `retrieval/layer2_retriever.py` |
| Reasoning context | `agents/reasoning_context.py` |
| LLM access | `agents/llm.py` (providers: `fau-llm-api.py`) |
| Session memory, chat interface | `api/main.py`, `frontend/index.html` |
| Ontology construction | `visualization/concept_pipeline/` |
| Ingestion | `data-processing/`, `ingestion/` |

Also included: `eval/` (dataset generation, evaluation runs and results),
`visualization/` (figure scripts), Layer 1 as data (`data/layer1/`), the
manifest of the Layer-2 release (`config/l2_snapshots.json`), and the
container setup (`Dockerfile`, `docker-compose.yml`, `run_chat.sh`,
`docker/`).

## Required access

Setting up needs no account: the image comes from ghcr.io, Layer 1 ships in
this repository and Layer 2 in a GitHub release. Answering questions needs
the LLM gateway. Put the credentials in `.env`; see
[`.env.example`](.env.example) for every variable.

| Service | Used for | Variables | Needed |
|---|---|---|---|
| **FAU LLM gateway** (`hub.nhr.fau.de/api/llmgw/v1`) | all agent LLM calls (default `deepseek-ai/DeepSeek-V4-Flash-0731`, also `gpt-oss-120b` and others); query embeddings `Qwen/Qwen3-Embedding-4B` for Layer 2 (another OpenAI-compatible host of that model: `L2_DENSE_BASE_URL`) | `OPENAI_API_KEY` | yes, to answer |
| Neo4j AuraDB | Ontology v4.3 graph (themes, sub-themes, links, documents). Unset or unreachable: the bundled export `visualization/concept_pipeline/out/v4_3/aura_export.json`, the same graph as Aura served it during the evaluation runs | `NEO4J_URI2`, `NEO4J_USER2`, `NEO4J_PASSWORD2`, `ONTOLOGY_SOURCE` (`auto` / `neo4j` / `local`) | no |
| Qdrant Cloud | Layer 1 of the evaluation runs (`descriptions`, `metatheme_concepts`). The repository carries a copy (`data/layer1/`) that the local Qdrant serves with the same results | `LAYER1_QDRANT_URL`, `LAYER1_QDRANT_API_KEY` (Docker); `QDRANT_URL`, `QDRANT_API_KEY` (host scripts) | no |
| Local Qdrant | Layer 1 (`descriptions`, 3,337 points; `metatheme_concepts`, 243) and Layer 2 (`chunks_raw` + `chunks_ctx`, 471,594 points each, ~10 GB), filled on first start (see below) | `L2_QDRANT_URL` (default `http://127.0.0.1:6343`) | set up for you |
| NVIDIA NIM | LLM failover, more models in the menu | `NVIDIA_API_KEY` | no |
| Groq | more models in the menu | `GROQ_API_KEY1` … `GROQ_API_KEY4` | no |
| AcademicCloud (GWDG) | more models in the menu | `ACADEMICCLOUD_API_KEY`, `ACADEMICCLOUD_BASE_URL` | no |

Local models, inside the image (downloaded from Hugging Face when the image
is built; public, no token needed): `jinaai/jina-embeddings-v3` (~2.2 GB,
query embeddings for Layer 1 and the ontology),
`jinaai/jina-reranker-v2-base-multilingual` (ONNX cross-encoder),
`Qdrant/bm42-all-minilm-l6-v2-attentions` and `Qdrant/bm25` (sparse
vectors).

## Quick start (Docker)

The host needs Docker with the compose plugin and about 30 GB of free disk
(image 7.5 GB, index 10 GB, and the downloads while they are unpacked). If
Docker is missing on Linux, the script offers to install it.

```bash
git clone https://github.com/ritwik-ghosh09/Ontology-Guided-Agentic-RAG.git
cd Ontology-Guided-Agentic-RAG
cp .env.example .env          # fill in OPENAI_API_KEY (see "Required access")
./run_chat.sh                 # pull, fill the index, start, wait until ready, open the UI
```

The UI opens at <http://127.0.0.1:8070>. If that port is taken, the script
uses the next free one and prints it. `./run_chat.sh stop | restart | status
| logs [chat|l2-index|qdrant-l2]` manages the containers.

**The first start takes minutes.** It downloads about 10 GB:

1. The image `ghcr.io/ritwik-ghosh09/ontology-guided-rag-chat:1.0`
   (2.3 GB compressed). If the pull fails, the script builds the image from
   the checkout instead (about 10 minutes).
2. Layer 1 needs no download: `l2-index` loads it from `data/layer1/` into
   the local Qdrant in about 10 seconds.
3. Layer 2 comes from the release
   [`l2-index-v1`](https://github.com/ritwik-ghosh09/Ontology-Guided-Agentic-RAG/releases/tag/l2-index-v1):
   Qdrant snapshots of `chunks_raw` and `chunks_ctx`, zstd-compressed and cut
   into five files below GitHub's 2 GiB limit (7.4 GB in all). `l2-index`
   downloads them, checks the SHA-256 of every file listed in
   [`config/l2_snapshots.json`](config/l2_snapshots.json), unpacks them and
   restores both collections (about 3 minutes once downloaded).

On a 100 Mbit/s line the downloads take about 15 minutes; later starts find
everything in place within seconds. Downloads resume where they stopped:
after Ctrl-C, a reboot or a network error, run `./run_chat.sh` again.

The restored index is identical to the one of the evaluation runs: a
restored copy returned the same ids and scores as the original in 100 of
100 test searches (dense MaxSim, BM25 and the summary vector, with and
without a document filter). The Layer-1 copy answers like the Qdrant Cloud
collections did (45 of 45 searches in the same order, score differences
≤ 1.2e-7).

If the release cannot be reached, `l2-index` falls back to building Layer 2
from the corpus with the ingestion scripts of the thesis. That takes about
four hours and needs the FAU key, because the gateway computes the
Qwen3-Embedding-4B vectors. The build uses the same model, windows and BM25
parameters (`config/l2_raw_index.json`, `config/l2_ctx_index.json`); a test
rebuild of two files gave identical payloads and BM25 vectors, and dense
vectors with cosine ≥ 0.9999 to the originals. `L2_SNAPSHOT=off
./run_chat.sh` forces this path.

After changing the code, run `./run_chat.sh build`: it builds the image from
the checkout instead of using the published one. The published image is
built for `linux/amd64`; on ARM machines (e.g. Apple silicon) Docker runs it
emulated, and `./run_chat.sh build` builds a native one.

The image has five layers:

| Layer | Contents |
|---|---|
| OS | `python:3.12-slim`, `libgomp1`, `curl`, `tini` |
| Python | the pinned packages of `requirements-chat.txt` (CPU-only `torch`) |
| models | jina-embeddings-v3, BM42, BM25 and jina-reranker-v2, downloaded at build time; at run time the container works offline (`HF_HUB_OFFLINE=1`) |
| corpus | the 3,337 Markdown documents of `dta_corpus/` |
| app | `agents/`, `retrieval/`, `api/`, `frontend/`, `config/` (with the snapshot manifest), `fau-llm-api.py`, the Ontology v4.3 node, link and graph files, Layer 1 (`data/layer1/`), the Layer-2 ingestion scripts and `docker/` (`build_layer2.py`, `layer1.py`, `l2_snapshots.py`) |

`docker-compose.yml` runs three services from this image and Qdrant:

| Service | Role |
|---|---|
| `qdrant-l2` | serves Layer 1 and Layer 2 from `./qdrant_l2_storage`, published on `127.0.0.1:6343` |
| `l2-index` | one-shot: fills what is missing (Layer 1 from `data/layer1/`, Layer 2 from the release, a build from the corpus only if the restore fails), then exits |
| `chat` | the UI and the pipeline; starts only after `l2-index` succeeded |

`chat` and `l2-index` read `.env` at run time, so no credential is baked into
the image. If a Qdrant with `chunks_raw` already listens on port 6343 (one
started outside this project), the script uses it as it is and never writes
into it. Layer 1 then comes from that Qdrant if it holds the two
collections, otherwise from `QDRANT_URL` of `.env`; `./run_chat.sh layer1`
loads the copy into it. The runtime state (model selection, model probes,
LLM usage ledger, downloads and checkpoints of the first start) lives in
`./.chat-state/`. Plain `docker compose up -d` also works (it pulls the
image, or builds it if the pull fails). It shows no progress; follow the
first start with `docker compose logs -f l2-index`.

### Docker build: buildx

BuildKit, which comes with the `buildx` plugin, is the recommended builder.
It builds faster and caches better, and Docker has deprecated the legacy
builder. Docker Desktop (macOS, Windows) already includes it. On Linux,
install it once:

```bash
sudo apt-get install docker-buildx          # Ubuntu / Debian (docker.io package)
sudo apt-get install docker-buildx-plugin   # Docker CE from download.docker.com
docker buildx version                       # check
```

Without buildx, `run_chat.sh` builds with the legacy builder by itself and
prints a short notice. The image is the same either way. Plain
`docker compose build` also works without buildx: Compose falls back to its
built-in builder and warns that buildx is missing.

## Local install (Python)

Requirements: Python 3.12, about 8 GB RAM (the jina-v3 model and the
cross-encoder run on CPU), and the access listed above.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-chat.txt   # chat only; requirements.txt = everything
cp .env.example .env                   # then fill in the keys

# Layer 1 + Layer 2 in a local Qdrant on port 6343 (QDRANT_URL of .env.example)
docker compose up -d qdrant-l2
docker compose up l2-index             # first time: minutes; later: seconds

uvicorn api.main:app --port 8070
```

Open <http://127.0.0.1:8070>. The first start loads the graph snapshot and the
local models (a few minutes when they are downloaded for the first time);
`/api/health` reports `"pipeline": "ready"` when the pipeline is built.
`requirements.txt` adds the packages of the offline pipelines (ingestion,
ontology construction, evaluation, figures).

## Rebuilding the indexes

The Docker setup fills both layers by itself (see above). To build a store
from the corpus instead, use the scripts below. They read the corpus in
`dta_corpus/` and need the FAU gateway for embeddings.

```bash
python ingestion/ingest_raw_chunks.py        # Layer 2: chunks_raw (local Qdrant)
for phase in light dense; do                  # Layer 2: chunks_ctx (contextual lanes)
  python ingestion/ingest_context_chunks.py --phase $phase
done
python ingestion/run_ingestion.py            # Layer 1 (the Qdrant at QDRANT_URL)
python visualization/concept_pipeline/run_pipeline.py   # ontology stages → Neo4j (--stage to run one)
```

### Publishing the index and the image

How the files that the Docker setup downloads were made (maintainers):

```bash
python docker/layer1.py export                         # Layer 1: Qdrant at QDRANT_URL → data/layer1/
python docker/l2_snapshots.py make --tag l2-index-v1   # Layer 2 → dist/l2-index-v1/ + config/l2_snapshots.json
gh release create l2-index-v1 dist/l2-index-v1/* --title "Layer-2 index v1" --notes "…"
docker build -t ghcr.io/ritwik-ghosh09/ontology-guided-rag-chat:1.0 .
docker push ghcr.io/ritwik-ghosh09/ontology-guided-rag-chat:1.0
```

A new index needs a new release tag, because `config/l2_snapshots.json`
pins the checksums of the files.

## Corpus

`dta_corpus/` holds 3,337 works of the
[Deutsches Textarchiv](https://www.deutschestextarchiv.de/) (DTA, BBAW),
1525–1918, converted to Markdown by `data-processing/`. Each document has a
header (title, author, year, category, topics), a description, and the text
cut into semantic chunks, each under a `### #<n> <summary>` heading. The DTA
publishes its texts under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) unless a text
is marked otherwise. The converted corpus, including the added descriptions
and summaries, is shared under the same license (see
[`dta_corpus/LICENSE`](dta_corpus/LICENSE)).

## License

Code: Apache 2.0, see [LICENSE](LICENSE). Corpus: CC BY-SA 4.0 (see [Corpus](#corpus)).

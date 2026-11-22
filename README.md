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
 Layer-1 vectors (Qdrant Cloud)           Graph Retriever: nominate themes (catalog,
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
`visualization/` (figure scripts), and the container setup (`Dockerfile`,
`docker-compose.yml`, `run_chat.sh`, `docker/`).

## Required access

The chat UI needs these services. Put the credentials in `.env`; see
[`.env.example`](.env.example) for every variable.

| Service | Used for | Variables | Needed |
|---|---|---|---|
| **FAU LLM gateway** (`hub.nhr.fau.de/api/llmgw/v1`) | all agent LLM calls (default `deepseek-ai/DeepSeek-V4-Flash-0731`, also `gpt-oss-120b` and others); query embeddings `Qwen/Qwen3-Embedding-4B` for Layer 2 | `OPENAI_API_KEY` | yes |
| Neo4j AuraDB | Ontology v4.3 graph (themes, sub-themes, links, documents). Unset or unreachable: the bundled export `visualization/concept_pipeline/out/v4_3/aura_export.json`, the same graph as Aura served it during the evaluation runs | `NEO4J_URI2`, `NEO4J_USER2`, `NEO4J_PASSWORD2`, `ONTOLOGY_SOURCE` (`auto` / `neo4j` / `local`) | no |
| **Qdrant Cloud** | Layer-1 summary vectors (`descriptions`) and theme vectors (`metatheme_concepts`) | `QDRANT_URL`, `QDRANT_API_KEY` | yes |
| Local Qdrant (Layer 2) | raw-chunk index `chunks_raw` + `chunks_ctx`, 471,594 points each (~10 GB). The Docker setup builds it from the corpus on first start (see below) | `L2_QDRANT_URL` (default `http://127.0.0.1:6343`) | built for you |
| NVIDIA NIM | LLM failover, more models in the menu | `NVIDIA_API_KEY` | no |
| Groq | more models in the menu | `GROQ_API_KEY1` … `GROQ_API_KEY4` | no |
| AcademicCloud (GWDG) | more models in the menu | `ACADEMICCLOUD_API_KEY`, `ACADEMICCLOUD_BASE_URL` | no |

Local models, downloaded from Hugging Face on first use (public, no token
needed): `jinaai/jina-embeddings-v3` (~2.2 GB, query embeddings for Layer 1
and the ontology), `jinaai/jina-reranker-v2-base-multilingual` (ONNX
cross-encoder), `Qdrant/bm42-all-minilm-l6-v2-attentions` and `Qdrant/bm25`
(sparse vectors).

Included in the repository: the corpus (`dta_corpus/`, see
[Corpus](#corpus)) and the ontology graph (see the Neo4j row above). Not
included: the Qdrant Cloud collections, which their owner must provide (ask
the author for access), and the Layer-2 index, which is too large for GitHub
and is built from the corpus instead.

## Quick start (Docker)

The only thing the host needs is Docker with the compose plugin. If Docker is
missing on Linux, the script offers to install it.

```bash
git clone https://github.com/ritwik-ghosh09/Ontology-Guided-Agentic-RAG.git
cd Ontology-Guided-Agentic-RAG
cp .env.example .env          # fill in the keys of "Required access"
./run_chat.sh                 # build, index, start, wait until ready, open the UI
```

The UI opens at <http://127.0.0.1:8070>. If that port is taken, the script
uses the next free one and prints it. `./run_chat.sh stop | restart | status
| logs [chat|l2-index|qdrant-l2]` manages the containers.

**The first start takes hours.** The image builds in about 10 minutes and
takes 7.5 GB. Then the Layer-2 index is built from the corpus (about 10 GB in
`./qdrant_l2_storage`). This needs the FAU key, because the gateway computes
the Qwen3-Embedding-4B vectors. The contextual windows alone took about
2.5 hours on the gateway. The script shows the progress. The build resumes
where it stopped: after Ctrl-C, a reboot or a gateway error, run
`./run_chat.sh` again. Later starts find the index complete within seconds.

The rebuilt index matches the one of the evaluation runs. It uses the same
model, windows and BM25 parameters (`config/l2_raw_index.json`,
`config/l2_ctx_index.json`). A test rebuild of two files gave identical
payloads and BM25 vectors, and dense vectors with cosine ≥ 0.9999 to the
originals.

The image has five layers:

| Layer | Contents |
|---|---|
| OS | `python:3.12-slim`, `libgomp1`, `curl`, `tini` |
| Python | the pinned packages of `requirements-chat.txt` (CPU-only `torch`) |
| models | jina-embeddings-v3, BM42, BM25 and jina-reranker-v2, downloaded at build time; at run time the container works offline (`HF_HUB_OFFLINE=1`) |
| corpus | the 3,337 Markdown documents of `dta_corpus/` |
| app | `agents/`, `retrieval/`, `api/`, `frontend/`, `config/`, `fau-llm-api.py`, the Ontology v4.3 node, link and graph files, the Layer-2 ingestion scripts and `docker/build_layer2.py` |

`docker-compose.yml` runs three services from this image and Qdrant:

| Service | Role |
|---|---|
| `qdrant-l2` | serves the Layer-2 index from `./qdrant_l2_storage`, published on `127.0.0.1:6343` |
| `l2-index` | one-shot: builds the missing parts of the index (`chunks_raw`, then the `chunks_ctx` light and dense phases) with the ingestion scripts, then exits |
| `chat` | the UI and the pipeline; starts only after `l2-index` succeeded |

`chat` and `l2-index` read `.env` at run time, so no credential is baked into
the image. If a Qdrant with `chunks_raw` already listens on port 6343 (one
started outside this project), the script uses it as it is. It neither builds
into it nor opens the same storage a second time. The runtime state (model
selection, model probes, LLM usage ledger, index checkpoints) lives in
`./.chat-state/`. Plain `docker compose up -d` also works. It skips these
checks and shows no progress; follow the build with
`docker compose logs -f l2-index`.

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

# Layer-2 index: a local Qdrant on port 6343, built by the l2-index service
docker compose up -d qdrant-l2
docker compose up l2-index             # first time: hours; later: seconds

uvicorn api.main:app --port 8070
```

Open <http://127.0.0.1:8070>. The first start loads the graph snapshot and the
local models (a few minutes when they are downloaded for the first time);
`/api/health` reports `"pipeline": "ready"` when the pipeline is built.
`requirements.txt` adds the packages of the offline pipelines (ingestion,
ontology construction, evaluation, figures).

## Rebuilding the indexes

The Docker setup builds Layer 2 by itself (see above). Without Docker, or
to rebuild the other stores, use the scripts below. They read the corpus in
`dta_corpus/` and need the FAU gateway for embeddings.

```bash
python ingestion/ingest_raw_chunks.py        # Layer 2: chunks_raw (local Qdrant)
for phase in light dense; do                  # Layer 2: chunks_ctx (contextual lanes)
  python ingestion/ingest_context_chunks.py --phase $phase
done
python ingestion/run_ingestion.py            # Layer 1 (Qdrant Cloud)
python visualization/concept_pipeline/run_pipeline.py   # ontology stages → Neo4j (--stage to run one)
```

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

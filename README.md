# Ontology-Guided Agentic RAG

Question answering over 3,337 German historical documents from the
[Deutsches Textarchiv](https://www.deutschestextarchiv.de/) (1525–1918). This
is the code of the Master's thesis *Cross-domain Ontology driven Agentic RAG
over Gigantic Collection of German Historic Text* (FAU Erlangen-Nürnberg).

The system builds a two-level ontology of **66 themes and 191 sub-themes**
from the corpus. A team of LLM agents uses it to decide which documents to
read before it searches for passages. A chat UI shows the sub-questions, the
cited answer and the route each sub-question took through the ontology.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)"
            srcset="docs/figures/ontology-overview-dark.png">
    <img src="docs/figures/ontology-overview.png" width="620"
         alt="The hierarchical ontology at a glance: 66 themes, 191 sub-themes and the links between themes">
  </picture>
</p>

The Deutsches Textarchiv supplies no thematic scheme that links its
historical subjects, so the ontology is induced from the documents
themselves. Each larger circle is a **theme**, a broad historical subject
that defines one thematic domain; each smaller circle is a **sub-theme**, a
narrower group of documents within a theme. A theme and its sub-themes form
a family: they share one colour and are joined by thin grey edges. The 39
**links** connect themes whose subjects share a topic, an author or an
event, or follow each other in time; arrows point from the earlier to the
later theme, and the legend gives the link types. Along these links, a
question can move across thematic domains on multi-hop paths, which is what
*cross-domain* means here, while the sub-themes narrow the search to the few
documents worth reading before the passage search starts. Positions in the
figure are illustrative.

## How it works

![Overview of the method](docs/figures/method-overview.png)

The corpus is indexed once, and the ontology is induced from the document
descriptions. For each question, the agents use both to retrieve evidence
and answer with citations. The section numbers refer to Chapter 3 of the
thesis.

![Hierarchical indexing and retrieval](docs/figures/architecture-overview.png)

Indexing runs bottom-up: documents are chunked and described, which gives
Layer 1 over the descriptions and Layer 2 over the raw chunks. Retrieval runs
top-down: the ontology route walks the theme graph to pick documents (the
vector route over Layer 1 is the alternative), and the passage search then
runs only inside those documents.

![Ontology-guided retrieval workflow](docs/figures/retrieval-workflow.png)

Each column is one agent. In the ontology phase, the Orchestrator splits the
question into sub-questions, and the Graph Retriever and the Reflector choose
themes, sub-themes and documents for each of them. In the Layer-2 phase,
passages are searched inside those documents and graded by an LLM, and the
Generator answers from the passages that are kept.

## Quick start (Docker)

You need Docker with the compose plugin, about 30 GB of free disk, and a key
for the FAU LLM gateway.

```bash
git clone https://github.com/ritwik-ghosh09/Ontology-Guided-Agentic-RAG.git
cd Ontology-Guided-Agentic-RAG
cp .env.example .env          # fill in OPENAI_API_KEY
./run_chat.sh                 # pulls the image, fills the index, opens http://127.0.0.1:8070
```

The first start downloads the published image and the Layer-2 index from the
release [`l2-index-v1`](https://github.com/ritwik-ghosh09/Ontology-Guided-Agentic-RAG/releases/tag/l2-index-v1),
checked against [`config/l2_snapshots.json`](config/l2_snapshots.json);
Layer 1 ships with the repository (`data/layer1/`). Both are identical to the
indexes of the evaluation runs. Later starts take seconds. If the release
cannot be reached, Layer 2 is rebuilt from the corpus instead, which takes
hours and needs the FAU key.

`./run_chat.sh stop | restart | status | logs` manages the containers.
`./run_chat.sh build` builds the image from your checkout, after code changes
or for a native image on ARM machines.

## Required access

Put the keys in `.env`; [`.env.example`](.env.example) lists every variable.

| Service | Used for | Needed |
|---|---|---|
| FAU LLM gateway (`OPENAI_API_KEY`) | the agents' LLM calls and the Layer-2 query embeddings | yes |
| NVIDIA NIM, Groq, AcademicCloud | more models in the menu, failover | no |
| Neo4j AuraDB (`NEO4J_URI2`, …) | the ontology graph; without it, the bundled export | no |
| Qdrant Cloud (`LAYER1_QDRANT_URL`, …) | Layer 1 of the evaluation runs; without it, the bundled copy | no |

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
`visualization/` (figure scripts), `data/layer1/` (Layer 1), and the
container setup (`Dockerfile`, `docker-compose.yml`, `run_chat.sh`,
`docker/`).

## Local install (Python)

Requirements: Python 3.12, about 8 GB RAM, and the access listed above.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-chat.txt   # chat only; requirements.txt = everything
cp .env.example .env                   # then fill in the keys

docker compose up -d qdrant-l2         # local Qdrant on port 6343
docker compose up l2-index             # fills it with Layer 1 and Layer 2

uvicorn api.main:app --port 8070
```

Open <http://127.0.0.1:8070>; `/api/health` reports `"pipeline": "ready"`
when the pipeline is built.

## Rebuilding the indexes

The scripts below build the stores from the corpus in `dta_corpus/`; they
need the FAU gateway for embeddings.

```bash
python ingestion/ingest_raw_chunks.py        # Layer 2: chunks_raw
for phase in light dense; do                  # Layer 2: chunks_ctx
  python ingestion/ingest_context_chunks.py --phase $phase
done
python ingestion/run_ingestion.py            # Layer 1
python visualization/concept_pipeline/run_pipeline.py   # ontology → Neo4j
```

The files the Docker setup downloads are made with
`python docker/layer1.py export` (Layer 1) and
`python docker/l2_snapshots.py make --tag <tag>` (Layer 2, uploaded as a
GitHub release).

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

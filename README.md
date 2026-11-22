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
`visualization/` (figure scripts), `thesis-templates-master/` (thesis LaTeX
sources).

## Required access

The chat UI needs these services. Put the credentials in `.env`; see
[`.env.example`](.env.example) for every variable.

| Service | Used for | Variables | Needed |
|---|---|---|---|
| **FAU LLM gateway** (`hub.nhr.fau.de/api/llmgw/v1`) | all agent LLM calls (default `deepseek-ai/DeepSeek-V4-Flash-0731`, also `gpt-oss-120b` and others); query embeddings `Qwen/Qwen3-Embedding-4B` for Layer 2 | `OPENAI_API_KEY` | yes |
| **Neo4j AuraDB** | Ontology v4.3 graph (themes, sub-themes, links, documents) | `NEO4J_URI2`, `NEO4J_USER2`, `NEO4J_PASSWORD2` | yes |
| **Qdrant Cloud** | Layer-1 summary vectors (`descriptions`) and theme vectors (`metatheme_concepts`) | `QDRANT_URL`, `QDRANT_API_KEY` | yes |
| **Local Qdrant** (Layer 2) | raw-chunk index `chunks_raw` + `chunks_ctx`, 471,594 points each (~9.6 GB) | `L2_QDRANT_URL` (default `http://127.0.0.1:6343`) | yes |
| NVIDIA NIM | LLM failover, more models in the menu | `NVIDIA_API_KEY` | no |
| Groq | more models in the menu | `GROQ_API_KEY1` … `GROQ_API_KEY4` | no |
| AcademicCloud (GWDG) | more models in the menu | `ACADEMICCLOUD_API_KEY`, `ACADEMICCLOUD_BASE_URL` | no |

Local models, downloaded from Hugging Face on first use (public, no token
needed): `jinaai/jina-embeddings-v3` (~2.2 GB, query embeddings for Layer 1
and the ontology), `jinaai/jina-reranker-v2-base-multilingual` (ONNX
cross-encoder), `Qdrant/bm42-all-minilm-l6-v2-attentions` and `Qdrant/bm25`
(sparse vectors).

The databases are not part of this repository. The Neo4j graph and the Qdrant
Cloud collections must be provided by their owner; ask the author for access.
The Layer-2 index can be rebuilt from the DTA corpus (see
[Rebuilding the indexes](#rebuilding-the-indexes)).

## Installation

Requirements: Python 3.12, about 8 GB RAM (the jina-v3 model and the
cross-encoder run on CPU), and the access listed above.

```bash
git clone https://github.com/ritwik-ghosh09/Ontology-Guided-Agentic-RAG.git
cd Ontology-Guided-Agentic-RAG
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # then fill in the keys

# Layer-2 index: a local Qdrant on port 6343 with the chunks_raw collection
docker run -d --name thesis-qdrant-l2 -p 127.0.0.1:6343:6333 \
  -v "$PWD/qdrant_l2_storage:/qdrant/storage" qdrant/qdrant:v1.19.0

uvicorn api.main:app --port 8070
```

Open <http://127.0.0.1:8070>. The first start loads the graph snapshot and the
local models (a few minutes when they are downloaded for the first time);
`/api/health` reports `"pipeline": "ready"` when the pipeline is built.

## Rebuilding the indexes

Only needed without access to existing indexes. These steps need the DTA
corpus as Markdown in `dta_corpus/` (~1.9 GB) and the FAU gateway for
embeddings.

```bash
python ingestion/run_ingestion.py            # chunks + summaries, Layer 1 (Qdrant Cloud)
python ingestion/ingest_raw_chunks.py        # Layer 2: chunks_raw (local Qdrant)
for phase in light dense bm25; do             # Layer 2: chunks_ctx (contextual lanes)
  python ingestion/ingest_context_chunks.py --phase $phase
done
python visualization/concept_pipeline/run_pipeline.py   # ontology stages → Neo4j (--stage to run one)
```

## License

See [LICENSE](LICENSE).

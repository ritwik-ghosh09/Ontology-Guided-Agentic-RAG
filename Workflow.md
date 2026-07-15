# Multi-Agent RAG Pipeline with GUI — Workflow Plan

## Architecture

```
┌────────────────────────────────────────────────────────────────┐
│ Docker Compose                                                  │
│                                                                 │
│  ┌────────────┐    ┌──────────────────────────────────────┐    │
│  │  Qdrant    │    │  FastAPI App (:8000)                  │    │
│  │  :6333     │    │                                       │    │
│  └────────────┘    │  ┌─ LangGraph Agent Pipeline ───────┐ │    │
│                    │  │ Orchestrator → Retriever(s)       │ │    │
│                    │  │    → Reflector → Generator        │ │    │
│                    │  └──────────────────────────────────┘ │    │
│                    │                                       │    │
│                    │  Static frontend (index.html, app.js) │    │
│                    └───────────────────────────────────────┘    │
│                                                                 │
│  Host: Ollama (:11434) accessed via host.docker.internal       │
└────────────────────────────────────────────────────────────────┘
```

## Agent Definitions (LangGraph StateGraph)

### Shared State

```python
class AgentState(TypedDict):
    query: str                             # Original user query
    todos: list[Todo]                      # Decomposed tasks
    current_todo_idx: int                  # Active todo index
    graph_results: list[dict]              # KG retrieval data
    vector_results: list[dict]             # Qdrant retrieval data (chunks + paths)
    reflection_log: list[ReflectionEntry]  # Reflector judgments
    retry_count: int                       # Current retry attempts (max 2)
    final_response: str                    # Generator output
    references: list[str]                  # File directory paths in response
    messages: list[dict]                   # WebSocket events for GUI
```

### 1. Orchestrator
- LLM decomposes query into ordered Todos
- **Cross-domain** (spans 2+ categories): first Todo → Graph_Retriever (fetch relationships), subsequent → Vector_Retriever
- **Single-domain** (one micro-topic): all Todos → Vector_Retriever only

### 2. Graph_Retriever
- Wraps `ontology/query_helpers.py` (OntologyManager)
- Queries KG via SPARQL: relationships, subcategory expansions, document metadata (relative_paths, authors, years)
- Provides routing context to Vector_Retriever

### 3. Vector_Retriever
- Wraps `retrieval/file_retriever.py` + `retrieval/chunk_retriever.py`
- Level 1: Multi-query RRF on `{category}_files` → top-10 file summaries
- Level 2: Filtered chunk search by `document_id` → chunks with `chunk_text` + `relative_path`

### 4. Reflector
- After each retrieval step, validates relevance via LLM
- Confidence ≥ 0.6 → PASS; < 0.6 AND retries < 2 → RETRY; < 0.6 AND retries ≥ 2 → PASS with warning

### 5. Generator
- Produces cited response: [1], [2] inline, `dta_corpus/...` file paths listed at end
- Configurable LLM: default qwen2.5:7b via Ollama, overridable

## LangGraph Workflow

```
START → orchestrator → [conditional: next pending todo]
                            ↓                    ↓
                   graph_retriever        vector_retriever
                            ↓                    ↓
                         reflector ← ─ ─ ─ ─ ─ ─┘
                            ↓
                  [conditional: pass/retry/done]
                   ↓            ↓            ↓
                retry       next_todo     generator → END
```

## GUI Layout

```
┌──────────────────────────────────────────────────────────────┐
│ DTA Corpus RAG                                    [⚙ Config] │
├──────────────────┬───────────────────────────────────────────┤
│ Todo Panel (25%) │  Chat Panel (75%)                          │
│                  │                                            │
│ ┌──────────────┐ │  ┌────────────────────────────────────────┐│
│ │○ Todo 1      │ │  │ User: "..."                           ││
│ │⏳ Todo 2     │ │  │                                       ││
│ │○ Todo 3      │ │  │ Assistant: [streaming response]       ││
│ │              │ │  │   ... based on [1] ... and [2] ...    ││
│ │ Reflections: │ │  │                                       ││
│ │  ✓ 0.85     │ │  │ References:                           ││
│ │  ↺ Retry    │ │  │  [1] dta_corpus/Belletristik/roman/...││
│ │  ✓ 0.72     │ │  │  [2] dta_corpus/Wissenschaft/...     ││
│ └──────────────┘ │  └────────────────────────────────────────┘│
│                  │  ┌────────────────────────────────────────┐│
│                  │  │ [Type your question...]       [Send]   ││
│                  │  └────────────────────────────────────────┘│
└──────────────────┴───────────────────────────────────────────┘
```

## File Structure

```
agents/
  __init__.py
  state.py              — AgentState, Todo, ReflectionEntry
  orchestrator.py       — Query decomposition → todos
  graph_retriever.py    — KG SPARQL queries
  vector_retriever.py   — Qdrant two-level search
  reflector.py          — Validation + retry logic
  generator.py          — Response synthesis with citations
  workflow.py           — LangGraph StateGraph wiring
  llm_config.py         — LLM provider abstraction

api/
  __init__.py
  main.py               — FastAPI app, WebSocket, static files
  models.py             — Pydantic schemas

frontend/
  index.html            — TailwindCSS layout
  app.js                — WebSocket client + DOM logic
  styles.css            — Custom animations

docker-compose.yml      — Qdrant + app
Dockerfile              — Python app container
requirements.txt        — All dependencies
```

## WebSocket Message Types

```json
{"type": "todos_created", "todos": [...]}
{"type": "todo_update", "id": 1, "status": "in_progress", "agent": "graph_retriever"}
{"type": "todo_update", "id": 1, "status": "completed", "result_summary": "..."}
{"type": "reflection", "todo_id": 1, "confidence": 0.85, "status": "pass"}
{"type": "reflection", "todo_id": 1, "confidence": 0.3, "status": "retry"}
{"type": "generation_start"}
{"type": "generation_token", "token": "..."}
{"type": "generation_complete", "response": "...", "references": [...]}
{"type": "error", "message": "..."}
```

## Dependencies

langgraph, langchain-core, langchain-ollama, fastapi, uvicorn[standard], websockets, pydantic
Existing: rdflib, qdrant-client, ollama, numpy, spacy, pyvis

## Decisions

| Decision | Rationale |
|----------|-----------|
| LangGraph | Best fit for stateful conditional workflows with retry loops |
| FastAPI + vanilla JS | Lightweight, no npm, Docker-friendly |
| WebSocket | Real-time todo tracking requires server push |
| Ollama on host | GPU access; already running; `host.docker.internal` |
| Reflector max 2 retries | Active correction without infinite loops |
| Provider abstraction | Switch LLM without code changes |

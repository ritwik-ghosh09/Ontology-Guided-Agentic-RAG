"""
Vector Retriever agent: two-level Qdrant search (files → chunks).

Uses RetrievalService for Level 1 (file summaries) and Level 2 (chunks).
Attaches relative_path from KG metadata for citation references.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.state import AgentState
from retrieval.service import RetrievalService

logger = logging.getLogger(__name__)

_service = None


def _get_service() -> RetrievalService:
    global _service
    if _service is None:
        qdrant_url = os.environ.get("QDRANT_URL", "http://localhost:6333")
        _service = RetrievalService(qdrant_url=qdrant_url)
    return _service


def vector_retriever(state: AgentState) -> AgentState:
    """Perform two-level retrieval for the current todo."""
    idx = state["current_todo_idx"]
    todos = state["todos"]
    todo = todos[idx]

    # Mark in-progress
    todo.status = "in_progress"
    messages = state.get("messages", [])
    messages.append({
        "type": "todo_update",
        "id": todo.id,
        "status": "in_progress",
        "agent": "vector_retriever",
    })

    service = _get_service()

    # Determine category filter from graph_results if available
    category = None
    subcategory = None
    graph_results = state.get("graph_results", [])
    if graph_results:
        # Use the most recent graph result's filters
        latest = graph_results[-1]
        filters = latest.get("filters", {})
        category = filters.get("category")
        subcategory = filters.get("subcategory")

    # Level 1: File retrieval
    query = todo.description
    files = service.retrieve_files(
        query=query,
        category=category,
        subcategory=subcategory,
        top_k=5,
    )

    # Level 2: Chunk retrieval from top files
    all_chunks = []
    for f in files[:3]:  # Top 3 files for chunk retrieval
        chunks = service.retrieve_chunks(
            query=query,
            category=f.category,
            document_id=f.document_id,
            top_k=3,
        )
        for c in chunks:
            all_chunks.append({
                "document_id": c.document_id,
                "chunk_index": c.chunk_index,
                "chunk_text": c.chunk_text,
                "chunk_summary": c.chunk_summary,
                "keywords": c.keywords,
                "score": c.score,
                "category": f.category,
                "subcategory": f.subcategory,
                "file_summary": f.file_summary,
                "author": f.author,
                "year": f.year,
            })

    # Store results
    vector_results = state.get("vector_results", [])
    result_entry = {
        "todo_id": todo.id,
        "files_found": len(files),
        "chunks_retrieved": len(all_chunks),
        "files": [
            {
                "document_id": f.document_id,
                "category": f.category,
                "subcategory": f.subcategory,
                "file_summary": f.file_summary[:200],
                "rrf_score": f.rrf_score,
                "author": f.author,
                "year": f.year,
            }
            for f in files
        ],
        "chunks": all_chunks,
    }
    vector_results.append(result_entry)

    todo.status = "completed"
    todo.result_summary = f"Found {len(files)} files, retrieved {len(all_chunks)} chunks"
    messages.append({
        "type": "todo_update",
        "id": todo.id,
        "status": "completed",
        "result_summary": todo.result_summary,
    })

    return {
        **state,
        "todos": todos,
        "vector_results": vector_results,
        "messages": messages,
    }

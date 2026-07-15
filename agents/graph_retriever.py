"""
Graph Retriever agent: queries the DTA ontology via SPARQL.

Extracts structural information — category/subcategory relationships,
document metadata (authors, years, paths) — to guide Vector_Retriever.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.state import AgentState, Todo
from agents.llm_config import get_llm
from ontology.query_helpers import OntologyManager

logger = logging.getLogger(__name__)

_ontology = None


def _get_ontology() -> OntologyManager:
    global _ontology
    if _ontology is None:
        _ontology = OntologyManager()
    return _ontology


SYSTEM_PROMPT = """\
You are a knowledge-graph query agent. Given a retrieval task, extract the relevant
structural filters from the DTA corpus ontology.

Available categories: Belletristik, Gebrauchsliteratur, Wissenschaft, Zeitung.

Respond with ONLY valid JSON (no markdown):
{
  "category": "...",      // or null if unknown
  "subcategory": "...",   // or null
  "author": "...",        // or null
  "year_min": ...,        // or null
  "year_max": ...,        // or null
  "summary": "brief explanation of what you found"
}
"""


def graph_retriever(state: AgentState) -> AgentState:
    """Query the ontology for structural metadata relevant to the current todo."""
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
        "agent": "graph_retriever",
    })

    ontology = _get_ontology()
    llm = get_llm()

    # Ask LLM to determine filters from the todo description
    all_categories = ontology.get_all_categories()
    all_subcats = {}
    for cat in all_categories:
        all_subcats[cat] = ontology.get_subcategories(cat)

    context = f"Categories and subcategories:\n"
    for cat, subs in all_subcats.items():
        context += f"  {cat}: {', '.join(subs)}\n"

    llm_messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"Available structure:\n{context}\n\nTask: {todo.description}"),
    ]

    response = llm.invoke(llm_messages)
    content = response.content.strip()

    import json
    try:
        if content.startswith("```"):
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
        parsed = json.loads(content)
    except json.JSONDecodeError:
        logger.warning(f"Graph retriever parse error: {content}")
        parsed = {"category": None, "subcategory": None, "author": None,
                  "year_min": None, "year_max": None, "summary": "Parse error"}

    # Query ontology with extracted filters
    docs = ontology.get_documents_by_filter(
        category=parsed.get("category"),
        subcategory=parsed.get("subcategory"),
        author=parsed.get("author"),
        year_min=parsed.get("year_min"),
        year_max=parsed.get("year_max"),
    )

    # Store results (limit to 50 for context size)
    graph_results = state.get("graph_results", [])
    result_entry = {
        "todo_id": todo.id,
        "filters": parsed,
        "document_count": len(docs),
        "documents": docs[:50],
    }
    graph_results.append(result_entry)

    todo.status = "completed"
    todo.result_summary = parsed.get("summary", f"Found {len(docs)} documents")
    messages.append({
        "type": "todo_update",
        "id": todo.id,
        "status": "completed",
        "result_summary": todo.result_summary,
    })

    return {
        **state,
        "todos": todos,
        "graph_results": graph_results,
        "messages": messages,
    }

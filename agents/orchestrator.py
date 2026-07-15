"""
Orchestrator agent: decomposes the user query into Todos and decides routing.

Cross-domain queries (spanning 2+ corpus categories) route through
Graph_Retriever first; single-domain queries go directly to Vector_Retriever.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.state import AgentState, Todo
from agents.llm_config import get_llm

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You are a query decomposition agent for the DTA (Deutsches Textarchiv) corpus.
The corpus has 4 top-level categories: Belletristik, Gebrauchsliteratur, Wissenschaft, Zeitung.

Given a user query, you must:
1. Decide if the query is "cross-domain" (involves 2+ categories) or "single-domain".
2. Break the query into 1-5 ordered sub-tasks (todos). Each todo is a focused retrieval step.

Respond with ONLY valid JSON (no markdown, no explanation):
{
  "is_cross_domain": true/false,
  "todos": [
    {"id": 1, "description": "...", "agent": "graph_retriever" or "vector_retriever"},
    ...
  ]
}

Rules:
- If cross_domain=true, the FIRST todo MUST use "graph_retriever" to find structural relationships.
- Subsequent todos use "vector_retriever" for content retrieval.
- If cross_domain=false, ALL todos use "vector_retriever".
- Keep todos focused and specific. Don't exceed 5 todos.
- Write todo descriptions in the same language as the user query.
"""


def orchestrator(state: AgentState) -> AgentState:
    """Decompose the user query into todos with agent routing."""
    query = state["query"]
    llm = get_llm()

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"User query: {query}"),
    ]

    response = llm.invoke(messages)
    content = response.content.strip()

    # Parse JSON from LLM response
    try:
        # Handle potential markdown code blocks
        if content.startswith("```"):
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
        parsed = json.loads(content)
    except json.JSONDecodeError:
        logger.warning(f"Failed to parse orchestrator response: {content}")
        # Fallback: single vector retrieval todo
        parsed = {
            "is_cross_domain": False,
            "todos": [
                {"id": 1, "description": query, "agent": "vector_retriever"}
            ],
        }

    todos = [
        Todo(
            id=t["id"],
            description=t["description"],
            agent=t.get("agent", "vector_retriever"),
        )
        for t in parsed["todos"]
    ]

    messages_out = state.get("messages", [])
    messages_out.append({
        "type": "todos_created",
        "todos": [
            {"id": t.id, "description": t.description, "agent": t.agent, "status": t.status}
            for t in todos
        ],
    })

    return {
        **state,
        "todos": todos,
        "current_todo_idx": 0,
        "is_cross_domain": parsed.get("is_cross_domain", False),
        "graph_results": state.get("graph_results", []),
        "vector_results": state.get("vector_results", []),
        "reflection_log": state.get("reflection_log", []),
        "retry_count": 0,
        "messages": messages_out,
    }

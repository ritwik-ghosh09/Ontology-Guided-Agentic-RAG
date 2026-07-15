"""
LangGraph workflow: wires all agents into a conditional state graph.

Flow:
  START → orchestrator → route_todo → [graph_retriever | vector_retriever]
    → reflector → check_reflection → [retry | advance_todo | generator → END]
"""

from __future__ import annotations

import sys
from pathlib import Path

from langgraph.graph import StateGraph, END

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.state import AgentState
from agents.orchestrator import orchestrator
from agents.graph_retriever import graph_retriever
from agents.vector_retriever import vector_retriever
from agents.reflector import reflector
from agents.generator import generator


def route_todo(state: AgentState) -> str:
    """Route to the correct retriever based on current todo's agent field."""
    idx = state["current_todo_idx"]
    todos = state["todos"]

    if idx >= len(todos):
        return "generator"

    todo = todos[idx]
    if todo.agent == "graph_retriever":
        return "graph_retriever"
    return "vector_retriever"


def check_reflection(state: AgentState) -> str:
    """After reflection, decide: retry, advance to next todo, or generate."""
    reflection_log = state.get("reflection_log", [])
    if not reflection_log:
        return "advance_todo"

    latest = reflection_log[-1]

    if latest.status == "retry":
        return "retry"

    # Check if there are more todos
    idx = state["current_todo_idx"]
    todos = state["todos"]
    if idx + 1 < len(todos):
        return "advance_todo"

    return "generator"


def advance_todo(state: AgentState) -> AgentState:
    """Move to the next todo in the list."""
    return {
        **state,
        "current_todo_idx": state["current_todo_idx"] + 1,
        "retry_count": 0,
    }


def retry_retrieval(state: AgentState) -> AgentState:
    """Reset current todo status for retry."""
    idx = state["current_todo_idx"]
    todos = state["todos"]
    todo = todos[idx]
    todo.status = "pending"

    messages = state.get("messages", [])
    messages.append({
        "type": "todo_update",
        "id": todo.id,
        "status": "retry",
        "agent": todo.agent,
    })
    return {**state, "todos": todos, "messages": messages}


def build_workflow() -> StateGraph:
    """Build and compile the LangGraph workflow."""
    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("orchestrator", orchestrator)
    workflow.add_node("graph_retriever", graph_retriever)
    workflow.add_node("vector_retriever", vector_retriever)
    workflow.add_node("reflector", reflector)
    workflow.add_node("generator", generator)
    workflow.add_node("advance_todo", advance_todo)
    workflow.add_node("retry_retrieval", retry_retrieval)

    # Set entry point
    workflow.set_entry_point("orchestrator")

    # Orchestrator → route to appropriate retriever
    workflow.add_conditional_edges(
        "orchestrator",
        route_todo,
        {
            "graph_retriever": "graph_retriever",
            "vector_retriever": "vector_retriever",
            "generator": "generator",
        },
    )

    # Both retrievers → reflector
    workflow.add_edge("graph_retriever", "reflector")
    workflow.add_edge("vector_retriever", "reflector")

    # Reflector → conditional: retry, advance, or generate
    workflow.add_conditional_edges(
        "reflector",
        check_reflection,
        {
            "retry": "retry_retrieval",
            "advance_todo": "advance_todo",
            "generator": "generator",
        },
    )

    # Retry → route back to retriever
    workflow.add_conditional_edges(
        "retry_retrieval",
        route_todo,
        {
            "graph_retriever": "graph_retriever",
            "vector_retriever": "vector_retriever",
            "generator": "generator",
        },
    )

    # Advance → route next todo
    workflow.add_conditional_edges(
        "advance_todo",
        route_todo,
        {
            "graph_retriever": "graph_retriever",
            "vector_retriever": "vector_retriever",
            "generator": "generator",
        },
    )

    # Generator → END
    workflow.add_edge("generator", END)

    return workflow.compile()


# Pre-built compiled workflow
app = build_workflow()

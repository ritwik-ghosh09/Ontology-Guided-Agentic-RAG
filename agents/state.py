from __future__ import annotations

from dataclasses import dataclass, field
from typing import TypedDict


@dataclass
class Todo:
    id: int
    description: str
    status: str = "pending"  # pending | in_progress | completed | failed
    agent: str = ""
    result_summary: str = ""


@dataclass
class ReflectionEntry:
    todo_id: int
    confidence: float
    status: str  # pass | retry | pass_with_warning
    reason: str = ""


class AgentState(TypedDict, total=False):
    query: str
    todos: list[Todo]
    current_todo_idx: int
    graph_results: list[dict]
    vector_results: list[dict]
    reflection_log: list[ReflectionEntry]
    retry_count: int
    final_response: str
    references: list[str]
    messages: list[dict]
    is_cross_domain: bool

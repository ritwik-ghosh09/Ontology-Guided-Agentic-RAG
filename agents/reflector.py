"""
Reflector agent: validates retrieval quality via LLM confidence scoring.

- confidence >= 0.6 → PASS
- confidence < 0.6 AND retries < 2 → RETRY
- confidence < 0.6 AND retries >= 2 → PASS with warning
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.state import AgentState, ReflectionEntry
from agents.llm_config import get_llm

logger = logging.getLogger(__name__)

CONFIDENCE_THRESHOLD = 0.6
MAX_RETRIES = 2

SYSTEM_PROMPT = """\
You are a retrieval quality evaluator. Given a user query, a sub-task description,
and the retrieved chunks, assess whether the retrieval is relevant and sufficient.

Respond with ONLY valid JSON (no markdown):
{
  "confidence": 0.0-1.0,
  "reason": "brief explanation"
}

Scoring guide:
- 0.9-1.0: Highly relevant, directly answers the task
- 0.7-0.89: Relevant with some useful content
- 0.5-0.69: Partially relevant, may need refinement
- 0.0-0.49: Mostly irrelevant to the task
"""


def reflector(state: AgentState) -> AgentState:
    """Evaluate the most recent retrieval results."""
    idx = state["current_todo_idx"]
    todos = state["todos"]
    todo = todos[idx]
    query = state["query"]

    llm = get_llm()
    messages = state.get("messages", [])

    # Gather latest retrieval context
    vector_results = state.get("vector_results", [])
    context_chunks = []
    if vector_results:
        latest = vector_results[-1]
        for chunk in latest.get("chunks", [])[:5]:
            context_chunks.append(
                f"[{chunk['document_id']}] {chunk['chunk_summary']}"
            )

    if not context_chunks:
        # No results to evaluate — pass with low confidence
        entry = ReflectionEntry(
            todo_id=todo.id,
            confidence=0.3,
            status="pass_with_warning",
            reason="No retrieval results to evaluate",
        )
        reflection_log = state.get("reflection_log", [])
        reflection_log.append(entry)
        messages.append({
            "type": "reflection",
            "todo_id": todo.id,
            "confidence": entry.confidence,
            "status": entry.status,
            "reason": entry.reason,
        })
        return {**state, "reflection_log": reflection_log, "messages": messages}

    context_str = "\n".join(context_chunks)
    llm_messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=(
            f"Original query: {query}\n"
            f"Sub-task: {todo.description}\n\n"
            f"Retrieved content:\n{context_str}"
        )),
    ]

    response = llm.invoke(llm_messages)
    content = response.content.strip()

    try:
        if content.startswith("```"):
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
        parsed = json.loads(content)
    except json.JSONDecodeError:
        logger.warning(f"Reflector parse error: {content}")
        parsed = {"confidence": 0.5, "reason": "Parse error, assuming partial relevance"}

    confidence = float(parsed.get("confidence", 0.5))
    reason = parsed.get("reason", "")
    retry_count = state.get("retry_count", 0)

    if confidence >= CONFIDENCE_THRESHOLD:
        status = "pass"
    elif retry_count < MAX_RETRIES:
        status = "retry"
    else:
        status = "pass_with_warning"

    entry = ReflectionEntry(
        todo_id=todo.id,
        confidence=confidence,
        status=status,
        reason=reason,
    )

    reflection_log = state.get("reflection_log", [])
    reflection_log.append(entry)
    messages.append({
        "type": "reflection",
        "todo_id": todo.id,
        "confidence": confidence,
        "status": status,
        "reason": reason,
    })

    # Update retry count if retrying
    new_retry_count = retry_count + 1 if status == "retry" else retry_count

    return {
        **state,
        "reflection_log": reflection_log,
        "retry_count": new_retry_count,
        "messages": messages,
    }

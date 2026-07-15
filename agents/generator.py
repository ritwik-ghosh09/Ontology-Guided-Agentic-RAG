"""
Generator agent: synthesizes a cited response from retrieved chunks.

Produces inline citations [1], [2] etc. with dta_corpus/... file paths listed at end.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.state import AgentState
from agents.llm_config import get_llm

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You are a scholarly assistant for the DTA (Deutsches Textarchiv) corpus.
Generate a comprehensive answer using the retrieved text chunks.

Rules:
- Use inline citations [1], [2] etc. referencing the source chunks.
- At the end, list all referenced file paths under "Quellen:" with format:
  [n] dta_corpus/<Category>/<subcategory>/<filename>.txt
- Answer in the same language as the user's question.
- Be thorough but concise. Directly reference the source content.
- If retrieval was insufficient (marked with warnings), acknowledge limitations.
"""


def _build_context(state: AgentState) -> tuple[str, list[str]]:
    """Build context string from vector results and return reference paths."""
    vector_results = state.get("vector_results", [])
    references: list[str] = []
    context_parts: list[str] = []
    ref_idx = 1

    seen_docs = set()
    for vr in vector_results:
        for chunk in vr.get("chunks", []):
            doc_id = chunk["document_id"]
            # Build file path from document_id: category__subcategory__filename
            parts = doc_id.split("__")
            if len(parts) >= 3:
                cat_map = {
                    "belletristik": "Belletristik_segregated",
                    "gebrauchsliteratur": "Gebrauchsliteratur_segregated",
                    "wissenschaft": "Wissenschaft_segregated",
                    "zeitung": "Zeitung_segregated",
                }
                cat = cat_map.get(parts[0], parts[0])
                subcat = parts[1]
                filename = parts[2] + ".txt"
                rel_path = f"dta_corpus/{cat}/{subcat}/{filename}"
            else:
                rel_path = f"dta_corpus/{doc_id}"

            if doc_id not in seen_docs:
                seen_docs.add(doc_id)
                references.append(rel_path)

            context_parts.append(
                f"[{ref_idx}] (from {rel_path}):\n{chunk['chunk_text'][:500]}"
            )
            ref_idx += 1

    return "\n\n".join(context_parts), references


def generator(state: AgentState) -> AgentState:
    """Generate the final response with citations."""
    query = state["query"]
    messages = state.get("messages", [])

    messages.append({"type": "generation_start"})

    context, references = _build_context(state)

    # Check for warnings from reflector
    warnings = []
    for entry in state.get("reflection_log", []):
        if entry.status == "pass_with_warning":
            warnings.append(f"Todo {entry.todo_id}: {entry.reason}")

    warning_str = ""
    if warnings:
        warning_str = "\n\nNOTE: Some retrieval steps had low confidence:\n" + "\n".join(warnings)

    llm = get_llm(temperature=0.4)
    llm_messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=(
            f"User question: {query}\n\n"
            f"Retrieved context:\n{context}"
            f"{warning_str}"
        )),
    ]

    response = llm.invoke(llm_messages)
    final_response = response.content.strip()

    messages.append({
        "type": "generation_complete",
        "response": final_response,
        "references": references,
    })

    return {
        **state,
        "final_response": final_response,
        "references": references,
        "messages": messages,
    }

from __future__ import annotations

import os

from langchain_ollama import ChatOllama


def get_llm(
    model: str | None = None,
    base_url: str | None = None,
    temperature: float = 0.3,
) -> ChatOllama:
    model = model or os.environ.get("LLM_MODEL", "qwen2.5:7b")
    base_url = base_url or os.environ.get(
        "OLLAMA_HOST", "http://localhost:11434"
    )
    return ChatOllama(
        model=model,
        base_url=base_url,
        temperature=temperature,
    )

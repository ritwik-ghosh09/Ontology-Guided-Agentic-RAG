"""
LLM-based multi-query expansion for RRF retrieval.

Takes a user query and generates 3 alternative phrasings via qwen2.5:7b,
each capturing the same intent from a different perspective.
"""

import json
import logging

import ollama

logger = logging.getLogger(__name__)

LLM_MODEL = "qwen2.5:7b"

QUERY_EXPANSION_PROMPT = """Given the search query: "{query}"

Generate 3 alternative phrasings in German that capture the same intent from different perspectives.
Return as a JSON list of strings. Example: ["phrase1", "phrase2", "phrase3"]
Respond ONLY with valid JSON."""


def expand_query(query: str, model: str = LLM_MODEL) -> list[str]:
    """
    Generate 3 query variants from the original query using LLM.

    Returns list of 3 alternative phrasings (plus the original).
    Always includes the original query as the first element.
    """
    variants = [query]  # Always include original

    try:
        response = ollama.chat(
            model=model,
            messages=[{"role": "user", "content": QUERY_EXPANSION_PROMPT.format(query=query)}],
            options={"temperature": 0.7, "num_predict": 256},
        )
        raw = response.message.content.strip()

        # Handle markdown-wrapped JSON
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
            raw = raw.strip()

        data = json.loads(raw)
        if isinstance(data, list):
            variants.extend(str(v) for v in data[:3])
    except (json.JSONDecodeError, Exception) as e:
        logger.warning(f"Query expansion failed: {e}. Using original query only.")

    return variants

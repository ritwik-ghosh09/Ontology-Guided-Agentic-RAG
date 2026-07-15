"""
LLM-based metadata generation for DTA corpus chunks.

Uses qwen2.5:7b via Ollama to generate:
- Per chunk: chunk_summary (2-3 sentences) + keywords (5-10)
- Per file: file_summary (3-5 sentences) aligned with opening passage

All LLM calls use structured JSON output for chunk metadata.
"""

import json
import logging
from dataclasses import dataclass

import ollama

logger = logging.getLogger(__name__)

LLM_MODEL = "qwen2.5:7b"

CHUNK_METADATA_PROMPT = """Given the following text chunk from a German historical document:
---
{chunk_text}
---
Produce a JSON object with exactly these fields:
- "chunk_summary": A brief 2-3 sentence summary in German capturing the main point of this passage.
- "keywords": A list of 5-10 essential keywords or key phrases in German.

Respond ONLY with valid JSON. No explanation, no markdown."""

FILE_SUMMARY_PROMPT = """Given these chunk summaries from a German historical document:
---
{chunk_summaries}
---

And the opening passage of the document:
---
{first_500_chars}
---

Generate a cohesive file summary (3-5 sentences in German) that captures the overall content and themes of the entire document. Ensure the summary is consistent with the opening passage.

Respond with the summary text only. No explanation, no markdown."""


@dataclass
class ChunkMetadata:
    chunk_summary: str
    keywords: list[str]


def generate_chunk_metadata(chunk_text: str, model: str = LLM_MODEL) -> ChunkMetadata:
    """
    Generate summary and keywords for a single chunk via LLM.

    Returns ChunkMetadata with chunk_summary and keywords.
    Falls back to extractive approach if LLM JSON parsing fails.
    """
    prompt = CHUNK_METADATA_PROMPT.format(chunk_text=chunk_text)

    try:
        response = ollama.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0.3, "num_predict": 512},
        )
        raw = response.message.content.strip()

        # Try to extract JSON from the response
        # Handle cases where LLM wraps in ```json ... ```
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
            raw = raw.strip()

        data = json.loads(raw)
        return ChunkMetadata(
            chunk_summary=data.get("chunk_summary", ""),
            keywords=data.get("keywords", []),
        )
    except (json.JSONDecodeError, KeyError) as e:
        logger.warning(f"LLM JSON parse failed: {e}. Using extractive fallback.")
        # Extractive fallback: first 2 sentences as summary, no keywords
        sentences = chunk_text.split(".")
        summary = ". ".join(s.strip() for s in sentences[:2] if s.strip())
        if summary and not summary.endswith("."):
            summary += "."
        return ChunkMetadata(chunk_summary=summary, keywords=[])


def generate_file_summary(
    chunk_summaries: list[str],
    first_500_chars: str,
    model: str = LLM_MODEL,
) -> str:
    """
    Generate a cohesive file-level summary from all chunk summaries
    and the document's opening passage.
    """
    summaries_text = "\n".join(
        f"- {s}" for s in chunk_summaries if s
    )
    prompt = FILE_SUMMARY_PROMPT.format(
        chunk_summaries=summaries_text,
        first_500_chars=first_500_chars,
    )

    try:
        response = ollama.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0.3, "num_predict": 512},
        )
        return response.message.content.strip()
    except Exception as e:
        logger.error(f"File summary generation failed: {e}")
        # Fallback: concatenate first few chunk summaries
        return " ".join(chunk_summaries[:3])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Quick test
    test_chunk = (
        "In Front des schon seit Kurfürst Georg Wilhelm von der Familie von Briest "
        "bewohnten Herrenhauses zu Hohen-Cremmen fiel heller Sonnenschein auf die "
        "mittagsstille Dorfstraße, während nach der Park- und Gartenseite hin ein "
        "rechtwinklig angebauter Seitenflügel einen breiten Schatten erst auf einen "
        "weiß und grün quadrierten Fliesengang und dann über diesen hinaus auf ein "
        "großes in seiner Mitte mit einer Sonnenuhr und an seinem Rande mit Canna "
        "indica und Rhabarberstauden besetztes Rondell warf."
    )

    print("=== Chunk Metadata ===")
    meta = generate_chunk_metadata(test_chunk)
    print(f"Summary: {meta.chunk_summary}")
    print(f"Keywords: {meta.keywords}")

    print("\n=== File Summary ===")
    file_sum = generate_file_summary(
        [meta.chunk_summary, "Effi und ihre Mutter verbringen den Nachmittag im Garten."],
        test_chunk[:500],
    )
    print(f"File summary: {file_sum}")

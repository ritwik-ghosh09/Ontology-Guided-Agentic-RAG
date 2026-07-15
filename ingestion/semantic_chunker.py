"""
Semantic chunker for DTA corpus text files.

Algorithm:
1. Split text into sentences using spaCy de_core_news_sm
2. Group sentences into blocks of BLOCK_SIZE (default: 5)
3. Embed each block using jina-embeddings-v2-base-de via Ollama
4. Compute cosine similarity between consecutive block embeddings
5. If similarity >= threshold → merge adjacent blocks
   If similarity < threshold → keep as separate chunks
6. Post-process: merge any chunk < MIN_CHUNK_CHARS with its neighbor
7. Result: variable-length semantic chunks, each ≥ MIN_CHUNK_CHARS
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import ollama
import spacy

logger = logging.getLogger(__name__)

# Defaults
EMBEDDING_MODEL = "jina/jina-embeddings-v2-base-de:latest"
BLOCK_SIZE = 5           # sentences per initial block
SIMILARITY_THRESHOLD = 0.75
MIN_CHUNK_CHARS = 500

# Load spaCy model once
_nlp = None


def _get_nlp():
    global _nlp
    if _nlp is None:
        _nlp = spacy.load("de_core_news_sm")
        _nlp.max_length = 5_000_000  # handle large documents
    return _nlp


@dataclass
class Chunk:
    text: str
    index: int
    start_sentence: int
    end_sentence: int


def _split_sentences(text: str) -> list[str]:
    """Split text into sentences using spaCy."""
    nlp = _get_nlp()
    doc = nlp(text)
    sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
    return sentences


def _group_into_blocks(sentences: list[str], block_size: int = BLOCK_SIZE) -> list[dict]:
    """Group sentences into blocks of block_size."""
    blocks = []
    for i in range(0, len(sentences), block_size):
        block_sents = sentences[i : i + block_size]
        blocks.append({
            "text": " ".join(block_sents),
            "start_sentence": i,
            "end_sentence": min(i + block_size, len(sentences)),
        })
    return blocks


def _embed_texts(texts: list[str], model: str = EMBEDDING_MODEL) -> list[list[float]]:
    """Embed a list of texts using Ollama. Batches automatically."""
    if not texts:
        return []
    resp = ollama.embed(model=model, input=texts)
    return resp.embeddings


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    a_arr = np.array(a)
    b_arr = np.array(b)
    denom = np.linalg.norm(a_arr) * np.linalg.norm(b_arr)
    if denom == 0:
        return 0.0
    return float(np.dot(a_arr, b_arr) / denom)


def _merge_small_chunks(chunks: list[Chunk], min_chars: int = MIN_CHUNK_CHARS) -> list[Chunk]:
    """Merge chunks smaller than min_chars with their neighbor."""
    if not chunks:
        return chunks

    merged = [chunks[0]]
    for chunk in chunks[1:]:
        if len(merged[-1].text) < min_chars:
            # Merge with previous
            merged[-1] = Chunk(
                text=merged[-1].text + " " + chunk.text,
                index=merged[-1].index,
                start_sentence=merged[-1].start_sentence,
                end_sentence=chunk.end_sentence,
            )
        else:
            merged.append(chunk)

    # Handle the last chunk being too small
    if len(merged) > 1 and len(merged[-1].text) < min_chars:
        last = merged.pop()
        merged[-1] = Chunk(
            text=merged[-1].text + " " + last.text,
            index=merged[-1].index,
            start_sentence=merged[-1].start_sentence,
            end_sentence=last.end_sentence,
        )

    # Re-index
    for i, chunk in enumerate(merged):
        chunk.index = i

    return merged


def chunk_text(
    text: str,
    block_size: int = BLOCK_SIZE,
    similarity_threshold: float = SIMILARITY_THRESHOLD,
    min_chunk_chars: int = MIN_CHUNK_CHARS,
    embedding_model: str = EMBEDDING_MODEL,
) -> list[Chunk]:
    """
    Semantically chunk a text document.

    Args:
        text: Full document text
        block_size: Number of sentences per initial block
        similarity_threshold: Cosine similarity threshold for merging
        min_chunk_chars: Minimum characters per chunk (post-merge)
        embedding_model: Ollama model name for embeddings

    Returns:
        List of Chunk objects with text and metadata
    """
    # Step 1: Split into sentences
    sentences = _split_sentences(text)
    if not sentences:
        return []

    # If very short text, return as single chunk
    full_text = " ".join(sentences)
    if len(full_text) < min_chunk_chars * 2:
        return [Chunk(text=full_text, index=0, start_sentence=0, end_sentence=len(sentences))]

    # Step 2: Group into blocks
    blocks = _group_into_blocks(sentences, block_size)

    if len(blocks) <= 1:
        return [Chunk(text=blocks[0]["text"], index=0,
                       start_sentence=0, end_sentence=len(sentences))]

    # Step 3: Embed all blocks
    block_texts = [b["text"] for b in blocks]
    embeddings = _embed_texts(block_texts, model=embedding_model)

    # Step 4: Compute similarities between consecutive blocks
    similarities = []
    for i in range(len(embeddings) - 1):
        sim = _cosine_similarity(embeddings[i], embeddings[i + 1])
        similarities.append(sim)

    # Step 5: Merge or split based on threshold
    chunks = []
    current_text_parts = [blocks[0]["text"]]
    current_start = blocks[0]["start_sentence"]

    for i, sim in enumerate(similarities):
        next_block = blocks[i + 1]
        if sim >= similarity_threshold:
            # Merge: append next block to current chunk
            current_text_parts.append(next_block["text"])
        else:
            # Split: finalize current chunk, start new one
            chunks.append(Chunk(
                text=" ".join(current_text_parts),
                index=len(chunks),
                start_sentence=current_start,
                end_sentence=blocks[i]["end_sentence"],
            ))
            current_text_parts = [next_block["text"]]
            current_start = next_block["start_sentence"]

    # Don't forget the last chunk
    chunks.append(Chunk(
        text=" ".join(current_text_parts),
        index=len(chunks),
        start_sentence=current_start,
        end_sentence=blocks[-1]["end_sentence"],
    ))

    # Step 6: Post-process - merge small chunks
    chunks = _merge_small_chunks(chunks, min_chars=min_chunk_chars)

    logger.debug(f"Chunked into {len(chunks)} chunks "
                 f"(sizes: {[len(c.text) for c in chunks]})")
    return chunks


def chunk_file(filepath: Path, **kwargs) -> list[Chunk]:
    """Chunk a text file. Reads the file and applies semantic chunking."""
    text = Path(filepath).read_text(encoding="utf-8", errors="replace")
    return chunk_text(text, **kwargs)


if __name__ == "__main__":
    # Quick test with a sample file
    import sys
    logging.basicConfig(level=logging.DEBUG)

    test_file = Path(__file__).resolve().parent.parent / "dta_corpus" / "Belletristik" / "roman" / "fontane_briest_1896.txt"
    if not test_file.exists():
        # Find any .txt file
        corpus = Path(__file__).resolve().parent.parent / "dta_corpus"
        for f in corpus.rglob("*.txt"):
            test_file = f
            break

    print(f"Chunking: {test_file.name}")
    chunks = chunk_file(test_file)
    print(f"Total chunks: {len(chunks)}")
    for c in chunks[:3]:
        print(f"  Chunk {c.index}: {len(c.text)} chars, sentences {c.start_sentence}-{c.end_sentence}")
        print(f"    Preview: {c.text[:100]}...")
    sizes = [len(c.text) for c in chunks]
    print(f"Sizes - min: {min(sizes)}, max: {max(sizes)}, avg: {sum(sizes)//len(sizes)}")

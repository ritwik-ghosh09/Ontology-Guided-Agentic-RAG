"""
Full ingestion pipeline: chunk → metadata → embed → upload to Qdrant.

Orchestrates the complete flow for all files in the DTA corpus:
1. Walk corpus directories (using ontology for document metadata)
2. Semantic chunking per file
3. LLM-generated chunk_summary + keywords per chunk
4. LLM-generated file_summary per file
5. Embed chunk_summaries and file_summaries via Ollama
6. Upload to Qdrant (8 collections)

Supports resumption: tracks processed files in a JSON checkpoint file.
"""

import json
import logging
import os
import sys
import time
import uuid
from pathlib import Path

import ollama
from qdrant_client.models import PointStruct

# Add parent dir to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingestion.semantic_chunker import chunk_file, EMBEDDING_MODEL
from ingestion.metadata_generator import generate_chunk_metadata, generate_file_summary
from ingestion.qdrant_uploader import QdrantUploader
from ontology.query_helpers import OntologyManager

logger = logging.getLogger(__name__)

CORPUS_DIR = Path(__file__).resolve().parent.parent / "dta_corpus"
CHECKPOINT_FILE = Path(__file__).resolve().parent / "ingestion_checkpoint.json"


def _embed_texts(texts: list[str], model: str = EMBEDDING_MODEL) -> list[list[float]]:
    """Embed a list of texts using Ollama."""
    if not texts:
        return []
    resp = ollama.embed(model=model, input=texts)
    return resp.embeddings


def _load_checkpoint() -> set[str]:
    """Load set of already-processed document_ids."""
    if CHECKPOINT_FILE.exists():
        with open(CHECKPOINT_FILE) as f:
            data = json.load(f)
        return set(data.get("processed", []))
    return set()


def _save_checkpoint(processed: set[str]):
    """Save processed document_ids to checkpoint file."""
    with open(CHECKPOINT_FILE, "w") as f:
        json.dump({"processed": sorted(processed)}, f)


def process_single_file(
    file_path: Path,
    document_id: str,
    category: str,
    subcategory: str,
    author: str | None,
    year: int | None,
    uploader: QdrantUploader,
) -> dict:
    """
    Process a single text file through the full pipeline.

    Returns dict with stats: num_chunks, processing_time, etc.
    """
    start = time.time()

    # 1. Read file
    text = file_path.read_text(encoding="utf-8", errors="replace")
    first_500 = text[:500]

    # 2. Semantic chunking
    chunks = chunk_file(file_path)
    if not chunks:
        logger.warning(f"No chunks produced for {document_id}")
        return {"num_chunks": 0, "time": 0}

    # 3. Generate metadata per chunk
    chunk_summaries = []
    chunk_points = []

    for chunk in chunks:
        meta = generate_chunk_metadata(chunk.text)
        chunk_summaries.append(meta.chunk_summary)

        # 4. Embed the chunk_summary (NOT chunk_text)
        embeddings = _embed_texts([meta.chunk_summary])
        if not embeddings:
            logger.warning(f"Empty embedding for chunk {chunk.index} of {document_id}")
            continue

        point = PointStruct(
            id=str(uuid.uuid4()),
            vector=embeddings[0],
            payload={
                "document_id": document_id,
                "subcategory": subcategory,
                "chunk_index": chunk.index,
                "chunk_text": chunk.text,
                "chunk_summary": meta.chunk_summary,
                "keywords": meta.keywords,
                **({"author": author} if author else {}),
                **({"year": year} if year is not None else {}),
            },
        )
        chunk_points.append(point)

    # 5. Upload chunk points in batch
    if chunk_points:
        uploader.upsert_chunks_batch(category, chunk_points)

    # 6. Generate file_summary from all chunk_summaries
    file_summary = generate_file_summary(chunk_summaries, first_500)

    # 7. Embed file_summary and upload
    file_embeddings = _embed_texts([file_summary])
    if file_embeddings:
        uploader.upsert_file_summary(
            category=category,
            vector=file_embeddings[0],
            document_id=document_id,
            subcategory=subcategory,
            file_summary=file_summary,
            num_chunks=len(chunk_points),
            author=author,
            year=year,
        )

    elapsed = time.time() - start
    return {"num_chunks": len(chunk_points), "time": elapsed}


def run_ingestion(
    corpus_dir: Path = CORPUS_DIR,
    resume: bool = True,
    categories: list[str] | None = None,
    dry_run: bool = False,
):
    """
    Run the full ingestion pipeline for all DTA corpus files.

    Args:
        corpus_dir: Path to dta_corpus directory
        resume: If True, skip already-processed files (from checkpoint)
        categories: If set, only process these categories (lowercase)
        dry_run: If True, only print what would be done without processing
    """
    # Load ontology for document metadata
    ontology = OntologyManager()
    all_docs = ontology.get_documents_by_filter()
    logger.info(f"Ontology loaded: {len(all_docs)} documents")

    # Filter by category if specified
    if categories:
        all_docs = [d for d in all_docs if d["category"] in [c.lower() for c in categories]]
        logger.info(f"Filtered to {len(all_docs)} documents for categories: {categories}")

    # Load checkpoint
    processed = _load_checkpoint() if resume else set()
    remaining = [d for d in all_docs if d["document_id"] not in processed]
    logger.info(f"Already processed: {len(processed)}, remaining: {len(remaining)}")

    if dry_run:
        print(f"DRY RUN: Would process {len(remaining)} files")
        for d in remaining[:10]:
            print(f"  {d['document_id']} ({d['category']}/{d['subcategory']})")
        if len(remaining) > 10:
            print(f"  ... and {len(remaining) - 10} more")
        return

    # Connect to Qdrant and create collections
    uploader = QdrantUploader()
    uploader.create_all_collections(recreate=not resume)

    total = len(remaining)
    total_chunks = 0
    errors = 0

    for i, doc in enumerate(remaining):
        doc_id = doc["document_id"]
        rel_path = doc.get("relative_path")
        if not rel_path:
            logger.warning(f"No relative_path for {doc_id}, skipping")
            continue

        file_path = corpus_dir / rel_path
        if not file_path.exists():
            logger.warning(f"File not found: {file_path}")
            continue

        logger.info(f"[{i+1}/{total}] Processing {doc_id}")

        try:
            stats = process_single_file(
                file_path=file_path,
                document_id=doc_id,
                category=doc["category"],
                subcategory=doc["subcategory"],
                author=doc.get("author"),
                year=doc.get("year"),
                uploader=uploader,
            )
            total_chunks += stats["num_chunks"]
            processed.add(doc_id)

            # Save checkpoint periodically
            if (i + 1) % 10 == 0:
                _save_checkpoint(processed)
                logger.info(f"  Checkpoint saved ({len(processed)} processed, "
                           f"{total_chunks} total chunks)")

        except Exception as e:
            logger.error(f"Error processing {doc_id}: {e}")
            errors += 1
            continue

    # Final checkpoint
    _save_checkpoint(processed)

    # Print summary
    print(f"\n{'='*60}")
    print(f"Ingestion complete!")
    print(f"  Files processed: {len(processed)}")
    print(f"  Total chunks: {total_chunks}")
    print(f"  Errors: {errors}")
    print(f"\nCollection stats:")
    uploader.print_all_stats()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="DTA Corpus Ingestion Pipeline")
    parser.add_argument("--no-resume", action="store_true", help="Start fresh (recreate collections)")
    parser.add_argument("--categories", nargs="+", help="Only process specific categories")
    parser.add_argument("--dry-run", action="store_true", help="Print plan without processing")
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable debug logging")
    args = parser.parse_args()

    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(message)s")

    run_ingestion(
        resume=not args.no_resume,
        categories=args.categories,
        dry_run=args.dry_run,
    )

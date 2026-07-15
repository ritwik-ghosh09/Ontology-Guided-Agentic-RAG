"""
Unified retrieval service: orchestrates KG routing → file retrieval → chunk retrieval.

This is the main entry point for agents to query the DTA corpus.
"""

import logging
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from retrieval.router import KGRouter
from retrieval.file_retriever import FileRetriever
from retrieval.chunk_retriever import ChunkRetriever
from retrieval.rrf import RRFResult

logger = logging.getLogger(__name__)


@dataclass
class FileResult:
    document_id: str
    category: str
    subcategory: str
    file_summary: str
    rrf_score: float
    author: str | None = None
    year: int | None = None
    num_chunks: int = 0


@dataclass
class ChunkResult:
    document_id: str
    chunk_index: int
    chunk_text: str
    chunk_summary: str
    keywords: list[str]
    score: float


class RetrievalService:
    """
    Two-level retrieval orchestrator.

    Level 0: KG routing → determines target collection(s)
    Level 1: Multi-query RRF on file_summaries → top-10 files
    Level 2: Filtered chunk search within selected file → chunks
    """

    def __init__(self, qdrant_url: str = "http://localhost:6333"):
        self.router = KGRouter()
        self.file_retriever = FileRetriever(qdrant_url)
        self.chunk_retriever = ChunkRetriever(qdrant_url)

    def retrieve_files(
        self,
        query: str,
        category: str | None = None,
        subcategory: str | None = None,
        author: str | None = None,
        year_min: int | None = None,
        year_max: int | None = None,
        top_k: int = 10,
    ) -> list[FileResult]:
        """
        Level 0+1: Route via KG and retrieve top-K file summaries.

        If no category specified, queries all 4 collections in parallel
        and fuses results.
        """
        # Level 0: KG routing
        routes = self.router.route(
            category=category,
            subcategory=subcategory,
            author=author,
            year_min=year_min,
            year_max=year_max,
        )

        all_file_results: list[FileResult] = []

        # Level 1: Query file_summaries collections (parallel if multiple)
        def _search_category(route: dict) -> list[RRFResult]:
            return self.file_retriever.retrieve(
                query=query,
                category=route["category"],
                top_k=top_k,
            )

        if len(routes) == 1:
            rrf_results = _search_category(routes[0])
            cat = routes[0]["category"]
            for r in rrf_results:
                all_file_results.append(FileResult(
                    document_id=r.doc_id,
                    category=cat,
                    subcategory=r.payload.get("subcategory", ""),
                    file_summary=r.payload.get("file_summary", ""),
                    rrf_score=r.score,
                    author=r.payload.get("author"),
                    year=r.payload.get("year"),
                    num_chunks=r.payload.get("num_chunks", 0),
                ))
        else:
            # Parallel search across multiple categories
            with ThreadPoolExecutor(max_workers=4) as executor:
                futures = {
                    executor.submit(_search_category, route): route
                    for route in routes
                }
                for future in as_completed(futures):
                    route = futures[future]
                    try:
                        rrf_results = future.result()
                        for r in rrf_results:
                            all_file_results.append(FileResult(
                                document_id=r.doc_id,
                                category=route["category"],
                                subcategory=r.payload.get("subcategory", ""),
                                file_summary=r.payload.get("file_summary", ""),
                                rrf_score=r.score,
                                author=r.payload.get("author"),
                                year=r.payload.get("year"),
                                num_chunks=r.payload.get("num_chunks", 0),
                            ))
                    except Exception as e:
                        logger.error(f"Error searching {route['category']}: {e}")

        # Sort by RRF score and return top-K
        all_file_results.sort(key=lambda x: x.rrf_score, reverse=True)
        return all_file_results[:top_k]

    def retrieve_chunks(
        self,
        query: str,
        category: str,
        document_id: str,
        top_k: int = 5,
        keyword_filter: list[str] | None = None,
    ) -> list[ChunkResult]:
        """
        Level 2: Retrieve chunks from a specific file.

        Call this after the agent selects the best file from retrieve_files().
        """
        raw_chunks = self.chunk_retriever.retrieve(
            query=query,
            category=category,
            document_id=document_id,
            top_k=top_k,
            keyword_filter=keyword_filter,
        )

        return [
            ChunkResult(
                document_id=c["document_id"],
                chunk_index=c["chunk_index"],
                chunk_text=c["chunk_text"],
                chunk_summary=c["chunk_summary"],
                keywords=c["keywords"],
                score=c["score"],
            )
            for c in raw_chunks
        ]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    service = RetrievalService()

    # Example: retrieve files across all categories
    print("=== Level 1: File Summaries ===")
    files = service.retrieve_files("Gedichte über die Natur")
    for f in files:
        print(f"  [{f.rrf_score:.4f}] {f.document_id} ({f.category}/{f.subcategory})")
        print(f"    Summary: {f.file_summary[:100]}...")

    if files:
        # Example: retrieve chunks from the top file
        top = files[0]
        print(f"\n=== Level 2: Chunks from {top.document_id} ===")
        chunks = service.retrieve_chunks(
            query="Gedichte über die Natur",
            category=top.category,
            document_id=top.document_id,
        )
        for c in chunks:
            print(f"  Chunk {c.chunk_index} (score={c.score:.4f}):")
            print(f"    {c.chunk_text[:100]}...")

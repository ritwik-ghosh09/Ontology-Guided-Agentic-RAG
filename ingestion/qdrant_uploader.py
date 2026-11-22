"""
Qdrant Cloud storage: provisioning + upload for the two-layer RAG design.

Implements Part A of Ingestion-and-Retrieval.md:

- Collection ``descriptions`` (Layer 1, ~3337 pts): dense-only jina-v3 (1024-d,
  cosine). One point per corpus document (its ``## Description``).
- Collection ``chunks`` (Layer 2, ~1M+ pts): named dense jina-v3 (1024-d, cosine)
  + named sparse ``bm42`` (IDF-weighted). One point per chunk (embeds the
  ``chunk_summary``; stores the raw ``Text_Chunk`` in payload).
- Collection ``metatheme_concepts`` (graph entry, 243 pts): two named jina-v3
  vectors per Neo4j ``:MetaTheme`` -- ``dense`` (heterogeneous: concept +
  definition + aliases + concept_de/alternatives_de) and ``dense_de``
  (homogeneous German: concept_de + definition_de + alternatives_de).

Design invariants (cross-checked against Enhanced-Ontology.md):
- ``payload.ID`` == the ontology cache ``filepath`` string, repo-root-relative,
  e.g. ``dta_corpus/Wissenschaft/medizin/<stem>.md`` (no leading slash). It is the
  graph<->vector join key and is never vectorized.
- Point IDs are ``uuid5(NAMESPACE_URL, <id-string>)`` for idempotent re-ingests and
  alignment with the ontology's UUID5 ``member_point_ids``.
- Dense vectors are jina-embeddings-v3, 1024-d, cosine. Documents use task
  ``retrieval.passage``; queries use ``retrieval.query`` (handled at query time, not
  here). This is a DIFFERENT task adapter than the ontology build's ``separation``
  space -- the stored ``centroid`` must not be compared against retrieval vectors.

Connection + collection names are read from ``.env``:
    QDRANT_URL, QDRANT_API_KEY,
    QDRANT_DESCRIPTIONS_COLLECTION (default "descriptions"),
    QDRANT_CHUNKS_COLLECTION      (default "chunks"),
    QDRANT_METATHEME_COLLECTION   (default "metatheme_concepts").

Run (provision the collections):
    python ingestion/qdrant_uploader.py --recreate   # drop + recreate
    python ingestion/qdrant_uploader.py              # create if missing, then verify
"""

from __future__ import annotations

import argparse
import logging
import os
import uuid
from pathlib import Path

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    Modifier,
    PayloadSchemaType,
    PointStruct,
    ScalarQuantization,
    ScalarQuantizationConfig,
    ScalarType,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
DENSE_DIM = 1024                     # jina-embeddings-v3 (Matryoshka prefix)
DENSE_VECTOR_NAME = "dense"          # named dense vector (both layers)
DENSE_DE_VECTOR_NAME = "dense_de"    # metatheme_concepts: homogeneous German text
SPARSE_VECTOR_NAME = "bm42"          # named sparse vector (Layer 2 only)

# UUID5 namespace so Qdrant point IDs are deterministic and match the ontology
# cache (which builds member_point_ids as uuid5 over the same id-strings).
POINT_ID_NAMESPACE = uuid.NAMESPACE_URL


def point_id_for(id_string: str) -> str:
    """Deterministic UUID5 point id from a stable id-string (e.g. the filepath)."""
    return str(uuid.uuid5(POINT_ID_NAMESPACE, id_string))


def _load_env() -> None:
    """Load .env from the repo root (idempotent)."""
    repo_root = Path(__file__).resolve().parent.parent
    load_dotenv(repo_root / ".env")


def _dense_params(on_disk: bool, quantize: bool) -> VectorParams:
    """Dense vector config; quantization is used only for the large chunk layer."""
    quant = None
    if quantize:
        quant = ScalarQuantization(
            scalar=ScalarQuantizationConfig(
                type=ScalarType.INT8,
                always_ram=True,   # keep quantized vectors in RAM, originals on disk
            )
        )
    return VectorParams(
        size=DENSE_DIM,
        distance=Distance.COSINE,
        on_disk=on_disk,
        quantization_config=quant,
    )


class QdrantUploader:
    """Provisions and populates the two-layer Cloud collections."""

    def __init__(
        self,
        url: str | None = None,
        api_key: str | None = None,
        descriptions_collection: str | None = None,
        chunks_collection: str | None = None,
        metatheme_collection: str | None = None,
        timeout: int = 120,
    ):
        _load_env()
        url = url or os.getenv("QDRANT_URL")
        api_key = api_key or os.getenv("QDRANT_API_KEY")
        if not url:
            raise RuntimeError(
                "QDRANT_URL is not set. Add it to .env (Qdrant Cloud cluster URL)."
            )
        if not api_key:
            raise RuntimeError(
                "QDRANT_API_KEY is not set. Add it to .env (Qdrant Cloud API key)."
            )

        self.client = QdrantClient(url=url, api_key=api_key, timeout=timeout)
        self.descriptions = descriptions_collection or os.getenv(
            "QDRANT_DESCRIPTIONS_COLLECTION", "descriptions"
        )
        self.chunks = chunks_collection or os.getenv(
            "QDRANT_CHUNKS_COLLECTION", "chunks"
        )
        self.metatheme = metatheme_collection or os.getenv(
            "QDRANT_METATHEME_COLLECTION", "metatheme_concepts"
        )

    # ---------------------- provisioning ---------------------- #
    def _exists(self, name: str) -> bool:
        return self.client.collection_exists(name)

    def _maybe_drop(self, name: str, recreate: bool) -> bool:
        """Return True if the collection should be (re)created."""
        if self._exists(name):
            if recreate:
                self.client.delete_collection(name)
                logger.info("Dropped existing collection: %s", name)
                return True
            logger.info("Collection already exists, leaving as-is: %s", name)
            return False
        return True

    def create_collections(self, recreate: bool = False) -> None:
        """Create the three collections with the planned schema."""
        # Layer 1 -- descriptions: dense-only, no quantization (tiny collection).
        if self._maybe_drop(self.descriptions, recreate):
            self.client.create_collection(
                collection_name=self.descriptions,
                vectors_config={
                    DENSE_VECTOR_NAME: _dense_params(on_disk=False, quantize=False)
                },
            )
            self._create_indexes(self.descriptions)
            logger.info(
                "Created collection: %s (Layer 1, dense-only)", self.descriptions
            )

        # Layer 2 -- chunks: dense (on-disk + INT8 quantized) + sparse BM42 (IDF).
        if self._maybe_drop(self.chunks, recreate):
            self.client.create_collection(
                collection_name=self.chunks,
                vectors_config={
                    DENSE_VECTOR_NAME: _dense_params(on_disk=True, quantize=True)
                },
                sparse_vectors_config={
                    SPARSE_VECTOR_NAME: SparseVectorParams(modifier=Modifier.IDF)
                },
            )
            self._create_indexes(self.chunks)
            logger.info("Created collection: %s (Layer 2, dense+bm42)", self.chunks)

        # Graph entry -- metatheme_concepts: tiny; two named dense vectors:
        # ``dense`` (heterogeneous EN+DE concept text) and ``dense_de``
        # (homogeneous German: concept_de + definition_de + alternatives_de).
        if self._maybe_drop(self.metatheme, recreate):
            self.client.create_collection(
                collection_name=self.metatheme,
                vectors_config={
                    DENSE_VECTOR_NAME: _dense_params(on_disk=False, quantize=False),
                    DENSE_DE_VECTOR_NAME: _dense_params(
                        on_disk=False, quantize=False
                    ),
                },
            )
            for field in ("concept_id", "granularity"):
                self.client.create_payload_index(
                    collection_name=self.metatheme,
                    field_name=field,
                    field_schema=PayloadSchemaType.KEYWORD,
                )
            logger.info("Created collection: %s (graph entry)", self.metatheme)

    def _create_indexes(self, collection: str) -> None:
        """Payload indexes shared by both retrieval layers."""
        for field, schema in [
            ("ID", PayloadSchemaType.KEYWORD),
            ("Category", PayloadSchemaType.KEYWORD),
            ("Topics", PayloadSchemaType.KEYWORD),
            ("Author_Name", PayloadSchemaType.KEYWORD),
            ("Year", PayloadSchemaType.INTEGER),
        ]:
            try:
                self.client.create_payload_index(
                    collection_name=collection,
                    field_name=field,
                    field_schema=schema,
                )
            except Exception as exc:  # index may already exist
                logger.debug("Index %s on %s skipped: %s", field, collection, exc)

    # ---------------------- upload helpers ---------------------- #
    def upsert_descriptions(
        self, points: list[PointStruct], batch_size: int = 128
    ) -> None:
        self._batched_upsert(self.descriptions, points, batch_size)

    def upsert_chunks(self, points: list[PointStruct], batch_size: int = 128) -> None:
        self._batched_upsert(self.chunks, points, batch_size)

    def upsert_metathemes(
        self, points: list[PointStruct], batch_size: int = 128
    ) -> None:
        self._batched_upsert(self.metatheme, points, batch_size)

    def _batched_upsert(
        self, collection: str, points: list[PointStruct], batch_size: int
    ) -> None:
        for i in range(0, len(points), batch_size):
            batch = points[i : i + batch_size]
            self.client.upsert(collection_name=collection, points=batch, wait=True)
        logger.debug("Upserted %d points to %s", len(points), collection)

    @staticmethod
    def build_description_point(
        file_id: str,
        dense_vector: list[float],
        title: str,
        author: str | None,
        year: int | None,
        category: str,
        topics: list[str],
    ) -> PointStruct:
        """Layer-1 point. ``file_id`` is the repo-root-relative filepath (payload.ID)."""
        payload = {
            "ID": file_id,
            "Title": title,
            "Category": category,
            "Topics": topics,
        }
        if author:
            payload["Author_Name"] = author
        if year is not None:
            payload["Year"] = year
        return PointStruct(
            id=point_id_for(file_id),
            vector={DENSE_VECTOR_NAME: dense_vector},
            payload=payload,
        )

    @staticmethod
    def build_chunk_point(
        file_id: str,
        chunk_index: int,
        dense_vector: list[float],
        sparse_indices: list[int],
        sparse_values: list[float],
        text_chunk: str,
        title: str,
        author: str | None,
        year: int | None,
        category: str,
        topics: list[str],
    ) -> PointStruct:
        """Layer-2 point. Point id is uuid5 over ``<file_id>#<chunk_index>``."""
        payload = {
            "ID": file_id,
            "Title": title,
            "Category": category,
            "Topics": topics,
            "Text_Chunk": text_chunk,
            "chunk_index": chunk_index,
        }
        if author:
            payload["Author_Name"] = author
        if year is not None:
            payload["Year"] = year
        return PointStruct(
            id=point_id_for(f"{file_id}#{chunk_index}"),
            vector={
                DENSE_VECTOR_NAME: dense_vector,
                SPARSE_VECTOR_NAME: SparseVector(
                    indices=sparse_indices, values=sparse_values
                ),
            },
            payload=payload,
        )

    # ---------------------- verification ---------------------- #
    def verify(self) -> dict[str, dict]:
        """Return a summary of each collection's config + point count."""
        summary: dict[str, dict] = {}
        for name in (self.descriptions, self.chunks, self.metatheme):
            if not self._exists(name):
                summary[name] = {"exists": False}
                continue
            info = self.client.get_collection(name)
            summary[name] = {
                "exists": True,
                "points": info.points_count,
                "vectors": list((info.config.params.vectors or {}).keys()),
                "sparse": list((info.config.params.sparse_vectors or {}).keys()),
            }
        return summary


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    parser = argparse.ArgumentParser(description="Provision Qdrant Cloud collections.")
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Drop and recreate the collections (DESTRUCTIVE).",
    )
    args = parser.parse_args()

    uploader = QdrantUploader()
    uploader.create_collections(recreate=args.recreate)
    summary = uploader.verify()
    logger.info("Collection summary:")
    for name, info in summary.items():
        logger.info("  %s -> %s", name, info)


if __name__ == "__main__":
    main()

"""Shared helpers for the concept ontology pipeline.

Centralizes: repo paths, cache loading (description + topics), the jina-v3
re-embedding recipe (for scoring concept-phrase subsumption), the FAU LLM API
loader (the module file name contains a hyphen so it is loaded via importlib),
and Neo4j connection config sourced from ``.env``.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / "visualization" / "cache"
OUT_DIR = Path(__file__).resolve().parent / "out"

# jina-v3 embedding recipe (must match description_embedder.py so concept-phrase
# vectors live in the same space as the cached description vectors).
EMBED_MODEL = "jinaai/jina-embeddings-v3"
EMBED_TASK = "separation"
OUTPUT_DIM = 1024


# --------------------------------------------------------------------------- #
# Cache loading
# --------------------------------------------------------------------------- #
@dataclass
class Cache:
    """A single embedding cache (``description`` or ``topics``).

    ``emb`` rows align 1:1 with ``rows`` (and with ``point_ids``).
    """

    source: str
    emb: np.ndarray                # (N, 1024) float32, L2-normalized
    rows: list[dict[str, Any]]     # {point_id, parent, category, filepath, text}
    corpus_hash: str

    @property
    def point_ids(self) -> list[str]:
        return [r["point_id"] for r in self.rows]


def load_cache(source: str) -> Cache:
    """Load the ``{source}_embeddings.npy`` / ``{source}_meta.json`` pair."""
    emb_path = CACHE_DIR / f"{source}_embeddings.npy"
    meta_path = CACHE_DIR / f"{source}_meta.json"
    if not emb_path.exists() or not meta_path.exists():
        sys.exit(
            f"ERROR: cache for '{source}' not found under {CACHE_DIR}. "
            "Run: python visualization/description_embedder.py"
        )
    emb = np.load(emb_path).astype(np.float32)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    rows = meta["rows"]
    if emb.shape[0] != len(rows):
        sys.exit(
            f"ERROR: '{source}' cache mismatch: {emb.shape[0]} vectors vs {len(rows)} rows"
        )
    return Cache(source=source, emb=emb, rows=rows, corpus_hash=meta.get("corpus_hash", ""))


def index_by_point_id(cache: Cache) -> dict[str, int]:
    """Map ``point_id`` -> row index for fast joins across caches."""
    return {pid: i for i, pid in enumerate(cache.point_ids)}


# --------------------------------------------------------------------------- #
# jina-v3 re-embedding (for subsumption scoring of concept phrases)
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def _embedder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBED_MODEL, trust_remote_code=True, truncate_dim=OUTPUT_DIM)


def embed_phrases(texts: list[str]) -> np.ndarray:
    """Embed short concept phrases into the cached description vector space.

    Returns an ``(N, 1024)`` float32 array, L2-normalized (cosine-ready).
    """
    if not texts:
        return np.zeros((0, OUTPUT_DIM), dtype=np.float32)
    arr = _embedder().encode(
        texts,
        task=EMBED_TASK,
        batch_size=16,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)
    return arr


# --------------------------------------------------------------------------- #
# FAU LLM API (module file name has a hyphen -> importlib)
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def _fau_module():
    path = REPO_ROOT / "fau-llm-api.py"
    spec = importlib.util.spec_from_file_location("fau_llm_api", path)
    if spec is None or spec.loader is None:
        sys.exit(f"ERROR: cannot load LLM API module at {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=1)
def llm_api():
    """Return a shared ``FauLlmApi`` instance."""
    return _fau_module().FauLlmApi()


def structured_response_base():
    """Return the ``StructuredResponse`` base class for defining schemas."""
    return _fau_module().StructuredResponse


# --------------------------------------------------------------------------- #
# Neo4j config
# --------------------------------------------------------------------------- #
@dataclass
class Neo4jConfig:
    uri: str
    user: str
    password: str
    database: str


def load_neo4j_config() -> Neo4jConfig:
    """Read Neo4j AuraDB connection details from the project ``.env``.

    Accepts either ``NEO4J_USER`` or ``NEO4J_USERNAME``. If ``NEO4J_DATABASE`` is
    unset, defaults to the instance id parsed from the ``neo4j+s://<id>...`` host
    (Aura names the database after the instance id, not ``neo4j``).
    """
    from dotenv import load_dotenv

    load_dotenv(REPO_ROOT / ".env")
    uri = os.getenv("NEO4J_URI", "").strip().strip('"')
    user = (os.getenv("NEO4J_USER") or os.getenv("NEO4J_USERNAME") or "").strip().strip('"')
    password = (os.getenv("NEO4J_PASSWORD") or "").strip().strip('"')
    database = (os.getenv("NEO4J_DATABASE") or "").strip().strip('"')
    if not database and "://" in uri:
        host = uri.split("://", 1)[1]
        database = host.split(".", 1)[0]
    if not (uri and user and password):
        sys.exit("ERROR: NEO4J_URI / NEO4J_USER / NEO4J_PASSWORD missing from .env")
    return Neo4jConfig(uri=uri, user=user, password=password, database=database or "neo4j")


# --------------------------------------------------------------------------- #
# JSON IO
# --------------------------------------------------------------------------- #
def write_json(name: str, payload: Any) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / name
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def read_json(name: str) -> Any:
    path = OUT_DIR / name
    if not path.exists():
        sys.exit(f"ERROR: expected pipeline artifact not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))

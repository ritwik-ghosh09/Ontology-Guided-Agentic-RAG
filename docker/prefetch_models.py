"""Download the chat's local models into the image at build time.

The query-time pipeline runs four models on the CPU (retrieval/embeddings.py,
retrieval/reranker.py). Baking them into their own image layer means the
container starts without network downloads and runs with HF_HUB_OFFLINE=1.
Each model is loaded once and used once, so a broken download fails the build
rather than the first question.
"""

from __future__ import annotations

import time


def step(name: str, fn) -> None:
    t = time.time()
    fn()
    print(f"  ok  {name}  ({time.time() - t:.0f} s)", flush=True)


def jina_v3() -> None:
    # Layer 1 + ontology query vectors (retrieval.embeddings.DenseEmbedder)
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("jinaai/jina-embeddings-v3",
                                trust_remote_code=True, truncate_dim=1024)
    vec = model.encode(["Wann wurde die Universität Erlangen gegründet?"],
                       task="retrieval.query", prompt_name="retrieval.query",
                       normalize_embeddings=True)
    assert vec.shape == (1, 1024), vec.shape


def bm42() -> None:
    # Layer-1 sparse lane (retrieval.embeddings.SparseEmbedder)
    from fastembed import SparseTextEmbedding

    model = SparseTextEmbedding("Qdrant/bm42-all-minilm-l6-v2-attentions")
    next(iter(model.query_embed("Erlangen Universität")))


def bm25() -> None:
    # Layer-2 BM25 lane (retrieval.embeddings.RawSparseEmbedder)
    from fastembed.sparse.bm25 import Bm25

    model = Bm25("Qdrant/bm25", language="german")
    next(iter(model.query_embed("Erlangen Universität")))


def reranker() -> None:
    # Layer-2 cross-encoder (retrieval.reranker, local ONNX backend)
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    model = TextCrossEncoder("jinaai/jina-reranker-v2-base-multilingual")
    scores = list(model.rerank("Universität Erlangen",
                               ["Die Universität Erlangen wurde 1743 gegründet."]))
    assert len(scores) == 1


if __name__ == "__main__":
    print("prefetching local models", flush=True)
    step("jinaai/jina-embeddings-v3", jina_v3)
    step("Qdrant/bm42-all-minilm-l6-v2-attentions", bm42)
    step("Qdrant/bm25 (german)", bm25)
    step("jinaai/jina-reranker-v2-base-multilingual", reranker)

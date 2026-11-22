# syntax=docker/dockerfile:1
#
# Chat UI of the ontology-guided agentic RAG pipeline, built in four layers
# so that a code change rebuilds only the last one:
#
#   1. OS       python:3.12-slim + the few system libraries the wheels need
#   2. Python   the pinned packages of requirements-chat.txt (CPU-only torch)
#   3. models   jina-embeddings-v3, BM42, BM25, jina-reranker-v2 (~3.5 GB)
#   4. app      the query-time code, the frontend and the ontology artifacts
#               (incl. the Ontology v4.3 graph export, out/v4_3/aura_export.json)
#
# Start it with ./run_chat.sh (or `docker compose up -d`); the credentials
# come from .env at run time and are never part of the image.

# --------------------------------------------------------------------------- #
# 1. OS layer
# --------------------------------------------------------------------------- #
FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/tmp

RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl libgomp1 tini \
 && rm -rf /var/lib/apt/lists/*

# --------------------------------------------------------------------------- #
# 2. Python layer (torch first, as the CPU wheel: the pipeline needs no GPU and
#    the default CUDA wheel would add ~4 GB)
# --------------------------------------------------------------------------- #
WORKDIR /app
COPY requirements-chat.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.13.0 \
 && pip install -r requirements-chat.txt

# --------------------------------------------------------------------------- #
# 3. Model layer
# --------------------------------------------------------------------------- #
ENV HF_HOME=/opt/models/hf \
    FASTEMBED_CACHE_PATH=/opt/models/fastembed \
    TOKENIZERS_PARALLELISM=false
COPY docker/prefetch_models.py /tmp/prefetch_models.py
RUN python /tmp/prefetch_models.py \
 && rm /tmp/prefetch_models.py \
 && chmod -R a+rwX /opt/models

# --------------------------------------------------------------------------- #
# 4. App layer: exactly the files the chat server imports or reads
# --------------------------------------------------------------------------- #
COPY fau-llm-api.py ./
COPY config/ config/
COPY agents/ agents/
COPY retrieval/ retrieval/
COPY api/ api/
COPY frontend/ frontend/
COPY ingestion/run_ingestion.py ingestion/
COPY eval/llm_lanes_v6.py eval/
COPY visualization/concept_pipeline/out/v4_nodes.json \
     visualization/concept_pipeline/out/causal_edges.json \
     visualization/concept_pipeline/out/
# Ontology v4.3 as Aura served it, used when Neo4j is unset or unreachable
COPY visualization/concept_pipeline/out/v4_3/aura_export.json \
     visualization/concept_pipeline/out/v4_3/

# runtime: models offline, state on the /state volume, served on all
# interfaces inside the container (compose publishes it on localhost only)
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    CHAT_STATE_DIR=/state \
    CHAT_HOST=0.0.0.0 \
    CHAT_PORT=8070
RUN mkdir -p /state && chmod a+rwx /state

USER 1000:1000
EXPOSE 8070
# warm-up (graph snapshot, models, Layer 2) takes a few minutes; /api/health
# answers from the first second and reports "pipeline": "ready" when done
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${CHAT_PORT}/api/health" > /dev/null || exit 1

ENTRYPOINT ["tini", "--"]
CMD ["sh", "-c", "exec uvicorn api.main:app --host \"$CHAT_HOST\" --port \"$CHAT_PORT\""]

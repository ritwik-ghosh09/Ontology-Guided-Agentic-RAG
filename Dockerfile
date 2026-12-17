# syntax=docker/dockerfile:1
# Docker image of the chat UI, built in five layers so a code change only
# rebuilds the last one: OS, Python packages, models, corpus and app.
# The same image runs two services (docker-compose.yml):
# l2-index fills the local Qdrant on first start, then chat
# serves the UI. Start both with ./run_chat.sh; the credentials
# come from .env at run time and are never in the image.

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
# 2. Python layer (CPU torch first, the CUDA wheel would add about 4 GB)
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
# 4. Corpus layer
# --------------------------------------------------------------------------- #
COPY dta_corpus/ dta_corpus/

# --------------------------------------------------------------------------- #
# 5. App layer: only the files the chat server and the index build read
# --------------------------------------------------------------------------- #
COPY fau-llm-api.py ./
COPY config/ config/
COPY agents/ agents/
COPY retrieval/ retrieval/
COPY api/ api/
COPY frontend/ frontend/
COPY ingestion/run_ingestion.py ingestion/qdrant_uploader.py \
     ingestion/ingest_raw_chunks.py ingestion/ingest_context_chunks.py \
     ingestion/
# NER cache of the context headers (no spaCy needed)
COPY ingestion/checkpoints/summary_names.json ingestion/checkpoints/
COPY docker/build_layer2.py docker/layer1.py docker/l2_snapshots.py docker/
# Layer 1, loaded into the local Qdrant
COPY data/layer1/ data/layer1/
COPY eval/llm_lanes_v6.py eval/
COPY visualization/concept_pipeline/out/v4_nodes.json \
     visualization/concept_pipeline/out/causal_edges.json \
     visualization/concept_pipeline/out/
# ontology v4.3 export, used when Neo4j is not set or not reachable
COPY visualization/concept_pipeline/out/v4_3/aura_export.json \
     visualization/concept_pipeline/out/v4_3/

LABEL org.opencontainers.image.source="https://github.com/ritwik-ghosh09/Ontology-Guided-Agentic-RAG" \
      org.opencontainers.image.title="ontology-guided-rag-chat" \
      org.opencontainers.image.description="Chat UI of the ontology-guided agentic RAG pipeline over the Deutsches Textarchiv corpus" \
      org.opencontainers.image.licenses="Apache-2.0 AND CC-BY-SA-4.0"

# runtime: models offline, state on the /state
# volume, listen on all interfaces in the container
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    CHAT_STATE_DIR=/state \
    INGEST_CHECKPOINT_DIR=/state/l2_checkpoints \
    CHAT_HOST=0.0.0.0 \
    CHAT_PORT=8070
# the index scripts rewrite their build stamps in config/
RUN mkdir -p /state && chmod a+rwx /state && chmod -R a+rwX config

USER 1000:1000
EXPOSE 8070
# warm-up takes a few minutes; /api/health says "pipeline": "ready" when done
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${CHAT_PORT}/api/health" > /dev/null || exit 1

ENTRYPOINT ["tini", "--"]
CMD ["sh", "-c", "exec uvicorn api.main:app --host \"$CHAT_HOST\" --port \"$CHAT_PORT\""]

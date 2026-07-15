FROM python:3.12-slim

WORKDIR /app

# Install system deps for spaCy
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download spaCy model
RUN python -m spacy download de_core_news_sm

COPY agents/ ./agents/
COPY api/ ./api/
COPY frontend/ ./frontend/
COPY retrieval/ ./retrieval/
COPY ontology/ ./ontology/
COPY ingestion/ ./ingestion/

EXPOSE 8000

CMD ["uvicorn", "api.main:fastapi_app", "--host", "0.0.0.0", "--port", "8000"]

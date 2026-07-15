"""Cross-domain concept ontology pipeline.

Reads the jina-v3 description/topics embedding caches produced by
``visualization/description_embedder.py``, clusters descriptions into coherent
themes, assigns each cluster a subsuming meta-theme concept via the FAU LLM
gateway, aggregates member metadata into node property bags, arbitrates causal
relationships between meta-themes, and loads the result into Neo4j AuraDB as a
Labeled Property Graph.

Dependency boundary (enforced): this package depends ONLY on ``dta_corpus`` (via
the prebuilt caches), ``fau-llm-api.py``, and ``visualization/`` artifacts. It
must NOT import from ``ontology/``, ``agents/``, ``ingestion/``, ``retrieval/``,
or ``api/``.
"""

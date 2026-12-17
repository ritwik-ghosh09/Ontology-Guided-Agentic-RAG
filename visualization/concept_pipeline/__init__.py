"""Concept ontology pipeline.

Clusters the corpus descriptions into themes, labels them with
the LLM, finds the links between them and loads the graph into
Neo4j AuraDB. This package only depends on dta_corpus (through
the caches), fau-llm-api.py and visualization/ files.
"""

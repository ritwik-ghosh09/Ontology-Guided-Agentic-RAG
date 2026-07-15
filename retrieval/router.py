"""
Level 0: KG-based routing to determine which Qdrant collections to query.

Uses SPARQL queries on the RDFLib ontology to resolve:
- Which category/categories are relevant for a user query
- Subcategory narrowing when applicable
"""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ontology.query_helpers import OntologyManager

logger = logging.getLogger(__name__)

# Mapping from category labels to Qdrant collection prefixes
CATEGORY_MAP = {
    "Belletristik": "belletristik",
    "Gebrauchsliteratur": "gebrauchsliteratur",
    "Wissenschaft": "wissenschaft",
    "Zeitung": "zeitung",
}


class KGRouter:
    """Route queries to appropriate Qdrant collections using the ontology."""

    def __init__(self):
        self.ontology = OntologyManager()
        self._all_categories = self.ontology.get_all_categories()
        # Build a lookup: subcategory -> category
        self._subcat_to_cat: dict[str, str] = {}
        for cat in self._all_categories:
            for sub in self.ontology.get_subcategories(cat):
                self._subcat_to_cat[sub.lower()] = cat

    def route(
        self,
        category: str | None = None,
        subcategory: str | None = None,
        author: str | None = None,
        year_min: int | None = None,
        year_max: int | None = None,
    ) -> list[dict]:
        """
        Determine which collections and filters to use.

        Args:
            category: Explicit category (if known)
            subcategory: Explicit subcategory (if known)
            author: Author filter
            year_min/year_max: Year range filter

        Returns:
            List of dicts, each with:
                - category: str (lowercase collection prefix)
                - subcategory: str | None
                - document_ids: list[str] | None (if narrowed by filters)
        """
        routes = []

        # If subcategory given, resolve category from ontology
        if subcategory and not category:
            cat = self._subcat_to_cat.get(subcategory.lower())
            if cat:
                category = cat

        # Determine target categories
        if category:
            target_cats = [category]
        else:
            target_cats = self._all_categories

        for cat in target_cats:
            cat_lower = CATEGORY_MAP.get(cat, cat.lower())
            route = {"category": cat_lower, "subcategory": subcategory}

            # If we have additional filters, query the ontology for matching docs
            if author or year_min or year_max:
                docs = self.ontology.get_documents_by_filter(
                    category=cat,
                    subcategory=subcategory,
                    author=author,
                    year_min=year_min,
                    year_max=year_max,
                )
                route["document_ids"] = [d["document_id"] for d in docs]
                logger.info(f"KG filter narrowed to {len(docs)} docs in {cat}")
            else:
                route["document_ids"] = None

            routes.append(route)

        logger.info(f"Routing to {len(routes)} collection(s): "
                    f"{[r['category'] for r in routes]}")
        return routes

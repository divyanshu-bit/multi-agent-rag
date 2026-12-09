"""Cohere reranking is handled inline in src/retrieval/hybrid_search.py.

This module is intentionally left empty. The standalone ``CohereReranker``
class that lived here was unused and duplicated the inline rerank logic,
so it was removed. If a dedicated reranker component is needed later,
re-implement it here and import it from hybrid search.
"""


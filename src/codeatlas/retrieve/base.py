"""The retriever interface every strategy implements (BM25 now; dense, hybrid, graph, agent
later). Eval configs select implementations, so ablations swap them without touching callers."""

from __future__ import annotations

from typing import Any, Protocol

from codeatlas.core.models import Query, RetrievalResult


class Retriever(Protocol):
    name: str
    stats: dict[str, Any]  # reproducible facts about what was built (recorded with each run)
    embeddings_computed: int  # embedding work done while building (0 when all cached)

    def retrieve(self, query: Query, k: int) -> list[RetrievalResult]:
        """Top ``k`` results, best first, with 1-indexed ``rank``."""
        ...

"""Dense (embedding) retriever: nearest chunks to the question in vector space."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np

from codeatlas.core.models import Chunk, Provenance, Query, RetrievalResult
from codeatlas.index.embedder import Embedder, Vectors
from codeatlas.index.embedding_cache import EmbeddingCache, embed_with_cache
from codeatlas.index.vector import VectorIndex


def embedding_text(chunk: Chunk, include_header: bool = True) -> str:
    """The exact text that gets embedded for a chunk.

    The header puts the path and qualified name first, so they survive truncation and a split
    or fixed-window chunk still says where it comes from.
    """
    if not include_header:
        return chunk.content
    return f"{chunk.file_path}\n{chunk.qualified_name}\n{chunk.content}"


class DenseRetriever:
    name = "dense"

    def __init__(
        self,
        chunks: Iterable[Chunk],
        embedder: Embedder,
        cache: EmbeddingCache,
        *,
        include_header: bool = True,
        include_tests: bool = True,
    ) -> None:
        kept = sorted((c for c in chunks if include_tests or not c.is_test), key=lambda c: c.id)
        texts = [embedding_text(c, include_header) for c in kept]
        vectors, computed = embed_with_cache(embedder, texts, cache)
        self._embedder = embedder
        self._index = VectorIndex([c.id for c in kept], vectors)
        self.embeddings_computed = computed
        self.stats: dict[str, Any] = {
            "documents": len(kept),
            "truncated_documents": embedder.count_truncated(texts),
            "embedding_model": embedder.cache_key,
        }

    def embed_snippet(self, text: str) -> Vectors:
        """Embed text the way documents are embedded (no query instruction): for code-like
        text such as a HyDE snippet."""
        return np.asarray(self._embedder.embed_documents([text])[0], dtype=np.float32)

    def search(self, vector: Vectors, k: int, *, stage: str = "dense") -> list[RetrievalResult]:
        return [
            RetrievalResult(
                chunk_id=chunk_id,
                score=score,
                rank=rank,
                stage=stage,
                provenance=[Provenance(stage=stage, score=score)],
            )
            for rank, (chunk_id, score) in enumerate(self._index.search(vector, k), start=1)
        ]

    def retrieve(self, query: Query, k: int) -> list[RetrievalResult]:
        return self.search(self._embedder.embed_query(query.text), k)

"""Exact nearest-neighbour search with FAISS.

``IndexFlatIP`` compares the query with every vector (no approximation), and on L2-normalized
vectors the inner product is cosine similarity. At a few thousand chunks this is instant; an
approximate index would only add a source of noise to the experiments. The index is built in
memory from cached embeddings, so there is no separate file that could drift from SQLite.
"""

from __future__ import annotations

from collections.abc import Sequence

import faiss
import numpy as np

from codeatlas.index.embedder import Vectors


class VectorIndex:
    def __init__(self, ids: Sequence[str], vectors: Vectors) -> None:
        if len(ids) != len(vectors):
            raise ValueError(f"{len(ids)} ids but {len(vectors)} vectors")
        self._ids = list(ids)
        self._index = None
        if self._ids:
            self._index = faiss.IndexFlatIP(vectors.shape[1])
            self._index.add(np.ascontiguousarray(vectors, dtype=np.float32))

    def __len__(self) -> int:
        return len(self._ids)

    def search(self, query: Vectors, k: int) -> list[tuple[str, float]]:
        """Top ``k`` as ``(id, cosine similarity)``, best first, ties broken by id."""
        if self._index is None or k <= 0:
            return []
        matrix = np.ascontiguousarray(query.reshape(1, -1), dtype=np.float32)
        scores, rows = self._index.search(matrix, min(k, len(self._ids)))
        hits = [
            (self._ids[row], float(score))
            for score, row in zip(scores[0], rows[0], strict=True)
            if row >= 0
        ]
        return sorted(hits, key=lambda hit: (-hit[1], hit[0]))

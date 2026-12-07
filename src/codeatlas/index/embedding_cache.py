"""Persistent cache of document embeddings, keyed by (model, hash of the exact embedded text).

Shared across commits and chunkers: unchanged code is never embedded twice. This is also what
makes incremental indexing (Sprint 6) cheap.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from types import TracebackType

import numpy as np

from codeatlas.core.ids import content_hash
from codeatlas.index.embedder import Embedder, Vectors

_QUERY_BATCH = 500  # stay under SQLite's bound-parameter limit
_EMBED_BATCH = 256  # saved after each batch, so an interrupted run keeps its progress


class EmbeddingCache:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS embeddings ("
            "model TEXT NOT NULL, text_hash TEXT NOT NULL, vector BLOB NOT NULL, "
            "PRIMARY KEY (model, text_hash))"
        )
        self._db.commit()

    def __enter__(self) -> EmbeddingCache:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._db.close()

    def get(self, model: str, hashes: Iterable[str]) -> dict[str, Vectors]:
        wanted = list(hashes)
        found: dict[str, Vectors] = {}
        for start in range(0, len(wanted), _QUERY_BATCH):
            batch = wanted[start : start + _QUERY_BATCH]
            marks = ", ".join("?" * len(batch))
            rows = self._db.execute(
                f"SELECT text_hash, vector FROM embeddings "
                f"WHERE model = ? AND text_hash IN ({marks})",
                (model, *batch),
            )
            for text_hash, blob in rows:
                found[text_hash] = np.frombuffer(blob, dtype=np.float32)
        return found

    def put(self, model: str, vectors: Mapping[str, Vectors]) -> None:
        self._db.executemany(
            "INSERT OR REPLACE INTO embeddings VALUES (?, ?, ?)",
            [(model, h, np.asarray(v, dtype=np.float32).tobytes()) for h, v in vectors.items()],
        )
        self._db.commit()


def embed_with_cache(
    embedder: Embedder, texts: Sequence[str], cache: EmbeddingCache
) -> tuple[Vectors, int]:
    """Vectors for ``texts`` (same order) and how many had to be computed."""
    hashes = [content_hash(t) for t in texts]
    found = cache.get(embedder.cache_key, set(hashes))
    missing = list({h: t for h, t in zip(hashes, texts, strict=True) if h not in found}.items())
    for start in range(0, len(missing), _EMBED_BATCH):
        batch = missing[start : start + _EMBED_BATCH]
        vectors = embedder.embed_documents([text for _, text in batch])
        new = {h: vectors[i] for i, (h, _) in enumerate(batch)}
        cache.put(embedder.cache_key, new)
        found.update(new)
    if not hashes:
        return np.zeros((0, 0), dtype=np.float32), 0
    return np.stack([found[h] for h in hashes]), len(missing)

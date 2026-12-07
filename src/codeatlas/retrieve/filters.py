"""Narrow a search to part of a repository: ``search(query, filters)``.

| filter  | keeps                                                             |
|---------|-------------------------------------------------------------------|
| path    | one file, or everything under a folder                            |
| kind    | ``function``, ``method``, ``class`` or ``module_block``           |
| tests   | ``exclude`` test files, or ``only`` them                          |

The retriever ranks as usual and unwanted results are removed afterwards, so the order among
what remains is exactly the unfiltered order. It asks for every chunk, which is cheap for the
local search methods and would not be for a re-ranker.
"""

from __future__ import annotations

from collections.abc import Mapping

from codeatlas.core.models import Chunk, ChunkKind, Query, RetrievalResult
from codeatlas.retrieve.base import Retriever

KINDS = tuple(k.value for k in ChunkKind if k is not ChunkKind.FIXED_WINDOW)
TESTS = ("exclude", "only")
FILTERS = ("path", "kind", "tests")


def check_filters(filters: Mapping[str, str]) -> None:
    unknown = sorted(set(filters) - set(FILTERS))
    if unknown:
        raise ValueError(f"unknown filter {', '.join(unknown)}; use {', '.join(FILTERS)}")
    if "kind" in filters and filters["kind"] not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}")
    if "tests" in filters and filters["tests"] not in TESTS:
        raise ValueError(f"tests must be one of {', '.join(TESTS)}")


def matches(chunk: Chunk, filters: Mapping[str, str]) -> bool:
    path = filters.get("path", "").strip("/")
    if path and chunk.file_path != path and not chunk.file_path.startswith(f"{path}/"):
        return False
    if "kind" in filters and chunk.kind.value != filters["kind"]:
        return False
    wanted = filters.get("tests")
    return wanted is None or chunk.is_test == (wanted == "only")


def search(
    retriever: Retriever, chunks: Mapping[str, Chunk], query: Query, k: int
) -> list[RetrievalResult]:
    """The ``k`` best results that pass ``query.filters`` (all of them when there are none)."""
    if not query.filters:
        return retriever.retrieve(query, k)
    check_filters(query.filters)
    everything = retriever.retrieve(query.model_copy(update={"filters": {}}), max(k, len(chunks)))
    kept = [r for r in everything if matches(chunks[r.chunk_id], query.filters)][:k]
    return [result.model_copy(update={"rank": rank}) for rank, result in enumerate(kept, 1)]

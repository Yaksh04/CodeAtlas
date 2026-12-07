"""Assemble an ``Answerer`` for one indexed repository."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

from codeatlas.answer.answerer import Answerer
from codeatlas.core.models import Repository
from codeatlas.index.pipeline import build_index, index_exists, open_store
from codeatlas.ingest.chunker import get_chunker
from codeatlas.llm.base import LLM
from codeatlas.retrieve.base import Retriever
from codeatlas.retrieve.factory import RetrieverContext, build_retriever
from codeatlas.verify.checker import CitationVerifier, SourceAtCommit


class _NoRetriever:
    """Placeholder for the no-retrieval control, which never calls it."""

    name = "none"
    embeddings_computed = 0

    def __init__(self) -> None:
        self.stats: dict[str, Any] = {}

    def retrieve(self, query: object, k: int) -> list[Any]:
        return []


def build_answerer(
    repo: Repository,
    llm: LLM,
    *,
    retriever: tuple[str, dict[str, Any]] | None = ("hybrid", {}),
    chunker_name: str = "ast",
    home: Path | None = None,
    k: int = 8,
    max_evidence_chars: int = 24_000,
    context: Callable[[], RetrieverContext] | None = None,
) -> Answerer:
    """``retriever=None`` builds an answerer for the no-retrieval control."""
    chunker = get_chunker(chunker_name)
    if not index_exists(repo, chunker, home):
        build_index(repo, chunker, home)
    with open_store(repo, chunker, home) as store:
        chunks = {c.id: c for c in store.iter_chunks()}
        nodes = list(store.iter_nodes())
        edges = list(store.iter_edges())
    built: Retriever = _NoRetriever()
    if retriever is not None:
        kind, params = retriever
        built = build_retriever(
            kind,
            params,
            chunks.values(),
            replace(context() if context else RetrieverContext(home=home), edges=edges),
        )
    source = SourceAtCommit(Path(repo.local_path), repo.indexed_commit)
    return Answerer(
        repo,
        built,
        chunks,
        llm,
        CitationVerifier(source, nodes),
        source,
        k=k,
        max_evidence_chars=max_evidence_chars,
    )

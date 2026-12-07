"""Build a retriever from a config entry. Every ablation row is just a different entry.

Entries nest: ``rerank`` and ``graph`` wrap a ``base`` entry, so
``rerank(graph(hybrid(bm25, dense, hyde)))`` is written as it reads.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from codeatlas.core.models import Chunk, GraphEdge
from codeatlas.core.paths import cache_dir
from codeatlas.index.embedder import (
    DEFAULT_EMBEDDER,
    Embedder,
    EmbedderConfig,
    SentenceTransformerEmbedder,
)
from codeatlas.index.embedding_cache import EmbeddingCache
from codeatlas.llm.base import LLM
from codeatlas.llm.factory import build_llm
from codeatlas.retrieve.base import Retriever
from codeatlas.retrieve.bm25 import BM25Retriever
from codeatlas.retrieve.callers import CallersRetriever
from codeatlas.retrieve.dense import DenseRetriever
from codeatlas.retrieve.expand import ExpansionConfig, GraphExpansionRetriever
from codeatlas.retrieve.hybrid import HybridRetriever
from codeatlas.retrieve.hyde import HydeRetriever, HydeRewriter
from codeatlas.retrieve.rerank import (
    DEFAULT_RERANKER,
    CrossEncoderReranker,
    Reranker,
    RerankerConfig,
    RerankRetriever,
)

EmbedderFactory = Callable[[EmbedderConfig], Embedder]
RerankerFactory = Callable[[RerankerConfig], Reranker]
LLMFactory = Callable[[str], LLM]


@dataclass(frozen=True)
class RetrieverContext:
    """What a retriever may need besides its chunks and parameters."""

    home: Path | None = None  # data directory holding the caches
    embedder_factory: EmbedderFactory = SentenceTransformerEmbedder
    reranker_factory: RerankerFactory = CrossEncoderReranker
    llm_factory: LLMFactory | None = None  # None: the real provider, with its prompt cache
    edges: Sequence[GraphEdge] | None = None  # the code graph, for expansion

    def llm(self, spec: str) -> LLM:
        return self.llm_factory(spec) if self.llm_factory else build_llm(spec, self.home)


def _dense(
    params: dict[str, Any], chunks: list[Chunk], context: RetrieverContext
) -> DenseRetriever:
    rest = dict(params)
    include_header = rest.pop("include_header", True)
    include_tests = rest.pop("include_tests", True)
    if "model" not in rest:  # default model, possibly with some settings overridden
        rest = {**DEFAULT_EMBEDDER.model_dump(), **rest}
    embedder = context.embedder_factory(EmbedderConfig.model_validate(rest))
    with EmbeddingCache(cache_dir(context.home) / "embeddings.sqlite") as cache:
        return DenseRetriever(
            chunks, embedder, cache, include_header=include_header, include_tests=include_tests
        )


def _base(
    params: dict[str, Any], chunks: list[Chunk], context: RetrieverContext, kind: str
) -> Retriever:
    entry = params.pop("base", None)
    if not isinstance(entry, dict) or "type" not in entry or set(entry) - {"type", "params"}:
        raise ValueError(f"{kind!r} needs a base: {{type: ..., params: {{...}}}}")
    return build_retriever(entry["type"], entry.get("params", {}), chunks, context)


def retriever_entry(name: str) -> tuple[str, dict[str, Any]]:
    """A retriever's short name as a factory entry. ``callers`` wraps hybrid search."""
    if name == "callers":
        return name, {"base": {"type": "hybrid"}}
    return name, {}


def build_retriever(
    kind: str,
    params: dict[str, Any],
    chunks: Iterable[Chunk],
    context: RetrieverContext | None = None,
) -> Retriever:
    context = context or RetrieverContext()
    chunks = list(chunks)
    rest = dict(params)
    if kind == "bm25":
        return BM25Retriever(chunks, **rest)
    if kind == "dense":
        return _dense(rest, chunks, context)
    if kind == "hybrid":
        hyde = rest.pop("hyde", None)
        bm25 = BM25Retriever(chunks, **rest.pop("bm25", {}))
        dense = _dense(rest.pop("dense", {}), chunks, context)
        # The order is the tie-break priority in fusion.
        sources: dict[str, Retriever] = {"bm25": bm25, "dense": dense}
        if hyde is not None:
            if set(hyde) != {"llm"}:
                raise ValueError("hyde takes exactly one setting: llm")
            sources["hyde"] = HydeRetriever(dense, HydeRewriter(context.llm(hyde["llm"])))
        return HybridRetriever(sources, **rest)
    if kind == "graph":
        base = _base(rest, chunks, context, kind)
        if context.edges is None:
            raise ValueError("graph expansion needs the code graph (RetrieverContext.edges)")
        return GraphExpansionRetriever(
            base, chunks, context.edges, ExpansionConfig.model_validate(rest)
        )
    if kind == "callers":
        base = _base(rest, chunks, context, kind)
        if context.edges is None:
            raise ValueError("callers needs the code graph (RetrieverContext.edges)")
        return CallersRetriever(base, chunks, context.edges, **rest)
    if kind == "rerank":
        base = _base(rest, chunks, context, kind)
        candidates = rest.pop("candidates", 30)
        include_header = rest.pop("include_header", True)
        if "model" not in rest:
            rest = {**DEFAULT_RERANKER.model_dump(), **rest}
        reranker = context.reranker_factory(RerankerConfig.model_validate(rest))
        return RerankRetriever(
            base, chunks, reranker, candidates=candidates, include_header=include_header
        )
    raise ValueError(f"unknown retriever type {kind!r}")

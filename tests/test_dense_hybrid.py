"""Embedding cache, FAISS index, dense and hybrid retrievers, and the factory."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from codeatlas.core.models import Chunk, ChunkKind, Provenance, Query, RetrievalResult
from codeatlas.index.embedder import DEFAULT_EMBEDDER, EmbedderConfig
from codeatlas.index.embedding_cache import EmbeddingCache, embed_with_cache
from codeatlas.index.vector import VectorIndex
from codeatlas.retrieve.dense import DenseRetriever, embedding_text
from codeatlas.retrieve.factory import RetrieverContext, build_retriever
from codeatlas.retrieve.hybrid import HybridRetriever

from .fakes import FakeEmbedder


def chunk(name: str, content: str, *, is_test: bool = False) -> Chunk:
    return Chunk(
        id=f"r:pkg/{name}.py:pkg.{name}#0",
        repository_id="r",
        file_path=f"pkg/{name}.py",
        language="python",
        kind=ChunkKind.FUNCTION,
        symbol_name=name,
        qualified_name=f"pkg.{name}",
        start_line=1,
        end_line=2,
        content=content,
        content_hash="h",
        indexed_commit="c" * 40,
        is_test=is_test,
    )


CHUNKS = [
    chunk("open_database", "def open_database(path): connect sqlite database"),
    chunk("validate_token", "def validate_token(token): verify jwt signature expiry"),
    chunk("render_page", "def render_page(name): load html template"),
]


def q(text: str) -> Query:
    return Query(text=text, repo_id="r")


# ------------------------------------------------------------------ vector index


def test_vector_index_returns_nearest_first_with_id_tie_break() -> None:
    vectors = np.array([[1, 0], [0, 1], [1, 0]], dtype=np.float32)
    index = VectorIndex(["b", "c", "a"], vectors)
    hits = index.search(np.array([1, 0], dtype=np.float32), 3)
    assert [h[0] for h in hits] == ["a", "b", "c"]
    assert hits[0][1] == pytest.approx(1.0) and hits[2][1] == pytest.approx(0.0)
    assert len(index.search(vectors[0], 10)) == 3  # k larger than the index


def test_vector_index_edge_cases() -> None:
    assert VectorIndex([], np.zeros((0, 0), dtype=np.float32)).search(np.ones(2), 5) == []
    assert VectorIndex(["a"], np.ones((1, 2), dtype=np.float32)).search(np.ones(2), 0) == []
    with pytest.raises(ValueError):
        VectorIndex(["a", "b"], np.ones((1, 2), dtype=np.float32))


# ------------------------------------------------------------------ embedding cache


def test_cache_embeds_each_distinct_text_once_and_persists(tmp_path: Path) -> None:
    embedder = FakeEmbedder()
    with EmbeddingCache(tmp_path / "e.sqlite") as cache:
        first, computed = embed_with_cache(embedder, ["alpha", "beta", "alpha"], cache)
    assert computed == 2 and embedder.documents_embedded == ["alpha", "beta"]
    assert np.array_equal(first[0], first[2])

    with EmbeddingCache(tmp_path / "e.sqlite") as cache:  # reopened: read back from disk
        again, computed = embed_with_cache(embedder, ["beta", "alpha", "gamma"], cache)
    assert computed == 1 and embedder.documents_embedded[-1] == "gamma"
    assert np.array_equal(again[0], first[1]) and np.array_equal(again[1], first[0])
    assert again.dtype == np.float32


def test_cache_is_separate_per_model(tmp_path: Path) -> None:
    one = FakeEmbedder(EmbedderConfig(model="one", revision="1"))
    two = FakeEmbedder(EmbedderConfig(model="two", revision="1"))
    with EmbeddingCache(tmp_path / "e.sqlite") as cache:
        embed_with_cache(one, ["alpha"], cache)
        _, computed = embed_with_cache(two, ["alpha"], cache)
    assert computed == 1


def test_cache_handles_more_texts_than_one_query_and_empty_input(tmp_path: Path) -> None:
    texts = [f"text number {i}" for i in range(1200)]
    embedder = FakeEmbedder()
    with EmbeddingCache(tmp_path / "e.sqlite") as cache:
        assert embed_with_cache(embedder, texts, cache)[1] == 1200
        assert embed_with_cache(embedder, texts, cache)[1] == 0
        matrix, computed = embed_with_cache(embedder, [], cache)
    assert len(matrix) == 0 and computed == 0


# ------------------------------------------------------------------ dense retriever


def test_embedding_text_header_is_optional() -> None:
    c = CHUNKS[0]
    assert embedding_text(c) == f"pkg/open_database.py\npkg.open_database\n{c.content}"
    assert embedding_text(c, include_header=False) == c.content


def test_dense_retrieves_by_similarity_and_reports_work(tmp_path: Path) -> None:
    with EmbeddingCache(tmp_path / "e.sqlite") as cache:
        first = DenseRetriever(CHUNKS, FakeEmbedder(max_tokens=3), cache)
        second = DenseRetriever(CHUNKS, FakeEmbedder(max_tokens=3), cache)
    assert (first.embeddings_computed, second.embeddings_computed) == (3, 0)
    assert (
        first.stats
        == second.stats
        == {
            "documents": 3,
            "truncated_documents": 3,
            "embedding_model": "fake:default",
        }
    )
    top = first.retrieve(q("verify the jwt token"), 2)
    assert top[0].chunk_id.endswith("validate_token#0")
    assert [r.rank for r in top] == [1, 2] and top[0].stage == "dense"
    assert top[0].provenance[0].stage == "dense"


def test_dense_can_exclude_tests(tmp_path: Path) -> None:
    chunks = [*CHUNKS, chunk("test_token", "def test_token(): jwt", is_test=True)]
    with EmbeddingCache(tmp_path / "e.sqlite") as cache:
        retriever = DenseRetriever(chunks, FakeEmbedder(), cache, include_tests=False)
    assert len(retriever.retrieve(q("jwt"), 10)) == 3


# ------------------------------------------------------------------ factory and hybrid


@pytest.fixture
def context(tmp_path: Path) -> RetrieverContext:
    return RetrieverContext(home=tmp_path, embedder_factory=FakeEmbedder)


def test_factory_defaults_to_the_pinned_model(tmp_path: Path) -> None:
    seen: list[EmbedderConfig] = []

    def factory(config: EmbedderConfig) -> FakeEmbedder:
        seen.append(config)
        return FakeEmbedder(config)

    ctx = RetrieverContext(home=tmp_path, embedder_factory=factory)
    build_retriever("dense", {}, CHUNKS, ctx)
    build_retriever("dense", {"batch_size": 4}, CHUNKS, ctx)
    assert seen[0] == DEFAULT_EMBEDDER
    assert seen[1].model == DEFAULT_EMBEDDER.model and seen[1].batch_size == 4
    assert (tmp_path / "cache" / "embeddings.sqlite").exists()


def test_factory_rejects_unpinned_model_and_unknown_params(context: RetrieverContext) -> None:
    with pytest.raises(ValidationError):
        build_retriever("dense", {"model": "some/model"}, CHUNKS, context)  # no revision
    with pytest.raises(ValidationError):
        build_retriever("dense", {"surprise": 1}, CHUNKS, context)
    with pytest.raises(TypeError):
        build_retriever("hybrid", {"surprise": 1}, CHUNKS, context)
    with pytest.raises(ValueError):
        build_retriever("graph", {}, CHUNKS, context)


def test_hybrid_fuses_both_sources_and_keeps_provenance(context: RetrieverContext) -> None:
    retriever = build_retriever("hybrid", {"rrf_k": 10, "candidates": 5}, CHUNKS, context)
    results = retriever.retrieve(q("validate_token"), 3)
    top = results[0]
    assert top.chunk_id.endswith("validate_token#0") and top.stage == "rrf"
    stages = [p.stage for p in top.provenance]
    assert stages == ["bm25", "exact_name", "dense", "rrf", "name_pin"]  # a bare-name query
    assert top.score == pytest.approx(2 / 11)  # rank 1 in both lists
    # chunks only the dense side found are still candidates
    assert len(results) == 3 and [p.stage for p in results[-1].provenance] == ["dense", "rrf"]
    assert retriever.embeddings_computed == 3
    assert retriever.stats["rrf_k"] == 10 and set(retriever.stats) >= {"bm25", "dense"}


def test_hybrid_respects_k(context: RetrieverContext) -> None:
    assert len(build_retriever("hybrid", {}, CHUNKS, context).retrieve(q("database"), 1)) == 1


class Scripted:
    """A retriever that returns a fixed ranking; ``named`` ids carry an exact-name match."""

    embeddings_computed = 0

    def __init__(self, name: str, ids: list[str], named: tuple[str, ...] = ()) -> None:
        self.name, self.ids, self.named = name, ids, named
        self.stats: dict[str, object] = {}

    def retrieve(self, query: Query, k: int) -> list[RetrievalResult]:
        return [
            RetrievalResult(
                chunk_id=i,
                score=1.0,
                rank=rank,
                stage=self.name,
                provenance=[Provenance(stage="exact_name", score=1.0)] if i in self.named else [],
            )
            for rank, i in enumerate(self.ids[:k], start=1)
        ]


def outvoted(pin: bool) -> HybridRetriever:
    # "route" is the exact match, but "get" has two good ranks and wins plain RRF.
    return HybridRetriever(
        {
            "bm25": Scripted("bm25", ["route", "get"], named=("route",)),
            "dense": Scripted("dense", ["get", "x", "y", "route"]),
        },
        pin_exact_names=pin,
    )


@pytest.mark.parametrize("query", ["Scaffold.route", "  route  "])
def test_bare_name_query_pins_the_exact_match(query: str) -> None:
    assert outvoted(pin=False).retrieve(q(query), 1)[0].chunk_id == "get"
    results = outvoted(pin=True).retrieve(q(query), 4)
    assert [r.chunk_id for r in results] == ["route", "get", "x", "y"]
    assert results[0].provenance[-1].stage == "name_pin"
    assert outvoted(pin=True).retrieve(q(query), 1)[0].chunk_id == "route"  # pinned before cut


@pytest.mark.parametrize("query", ["Where is Scaffold.route defined?", "route decorator", "route?"])
def test_questions_in_words_are_never_pinned(query: str) -> None:
    pinned = outvoted(pin=True).retrieve(q(query), 4)
    assert pinned == outvoted(pin=False).retrieve(q(query), 4)

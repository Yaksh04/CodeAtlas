"""Graph expansion, re-ranking and HyDE on small synthetic inputs."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest
from pydantic import ValidationError

from codeatlas.core.models import (
    Chunk,
    ChunkKind,
    Confidence,
    EdgeType,
    GraphEdge,
    Provenance,
    Query,
    RetrievalResult,
)
from codeatlas.retrieve.expand import ExpansionConfig, GraphExpansionRetriever, node_id_for_chunk
from codeatlas.retrieve.factory import RetrieverContext, build_retriever
from codeatlas.retrieve.hyde import HYDE_PROMPT, HydeRewriter
from codeatlas.retrieve.rerank import DEFAULT_RERANKER, RerankerConfig, RerankRetriever

from .fakes import FakeEmbedder, FakeLLM


def chunk(
    name: str,
    *,
    part: tuple[int, int] = (0, 1),
    kind: ChunkKind = ChunkKind.FUNCTION,
    content: str | None = None,
) -> Chunk:
    suffix = f".p{part[0]}" if part[1] > 1 else ""
    return Chunk(
        id=f"r:m.py:m.{name}#0{suffix}",
        repository_id="r",
        file_path="m.py",
        language="python",
        kind=kind,
        symbol_name=name,
        qualified_name=f"m.{name}",
        start_line=1 + part[0],
        end_line=2 + part[0],
        content=content or f"def {name}(): pass",
        content_hash="h",
        part_index=part[0],
        part_count=part[1],
        indexed_commit="c" * 40,
    )


def cid(name: str) -> str:
    return f"r:m.py:m.{name}#0"


def edge(
    src: str,
    dst: str,
    type: EdgeType = EdgeType.CALLS,
    confidence: Confidence = Confidence.RESOLVED,
) -> GraphEdge:
    return GraphEdge(
        src=cid(src),
        dst=cid(dst),
        dst_name=dst,
        type=type,
        confidence=confidence,
        evidence_file="m.py",
        evidence_line=1,
    )


class Scripted:
    embeddings_computed = 0

    def __init__(self, names: Sequence[str], pinned: Sequence[str] = ()) -> None:
        self.name = "scripted"
        self.stats: dict[str, object] = {}
        self.names, self.pinned = list(names), set(pinned)
        self.asked: list[int] = []

    def retrieve(self, query: Query, k: int) -> list[RetrievalResult]:
        self.asked.append(k)
        return [
            RetrievalResult(
                chunk_id=cid(n),
                score=1 / rank,
                rank=rank,
                stage="rrf",
                provenance=[Provenance(stage="name_pin", score=1)] if n in self.pinned else [],
            )
            for rank, n in enumerate(self.names[:k], start=1)
        ]


NAMES = ["a", "b", "c", "d", "e", "f", "x", "y", "z", "w"]
CHUNKS = [chunk(n) for n in NAMES]
Q = Query(text="how does it work", repo_id="r")


def expand(
    base: Sequence[str], edges: list[GraphEdge], **config: object
) -> GraphExpansionRetriever:
    return GraphExpansionRetriever(
        Scripted(base), CHUNKS, edges, ExpansionConfig.model_validate(config)
    )


def names(results: list[RetrievalResult]) -> list[str]:
    return [r.chunk_id.split(".")[-1].split("#")[0] for r in results]


# ------------------------------------------------------------------ expansion


def test_neighbours_take_only_the_reserved_places() -> None:
    r = expand(["a", "b", "c", "d", "e"], [edge("a", "x"), edge("y", "b")], slots=2)
    results = r.retrieve(Q, 5)
    assert names(results) == ["a", "b", "c", "x", "y"]  # callee of a, caller of b
    assert [x.rank for x in results] == [1, 2, 3, 4, 5]
    step = results[3].provenance[-1]
    assert (step.stage, step.via_edge, step.from_chunk_id) == ("graph", "calls:out", cid("a"))
    assert results[4].provenance[-1].via_edge == "calls:in"
    assert r.base.asked == [50]  # type: ignore[attr-defined]  # reads deep to order neighbours


def test_unused_places_are_refilled_from_the_base_ranking() -> None:
    results = expand(["a", "b", "c", "d"], [edge("a", "x")], slots=3).retrieve(Q, 4)
    assert names(results) == ["a", "x", "b", "c"]
    assert names(expand(["a", "b", "c"], [], slots=2).retrieve(Q, 3)) == ["a", "b", "c"]


def test_zero_slots_changes_nothing() -> None:
    assert names(expand(["a", "b"], [edge("a", "x")], slots=0).retrieve(Q, 2)) == ["a", "b"]


def test_seeds_take_turns_so_one_hub_cannot_fill_every_place() -> None:
    edges = [edge("a", n) for n in ("x", "y", "z")] + [edge("b", "w")]
    results = expand(["a", "b", "c", "d", "e"], edges, slots=3).retrieve(Q, 5)
    assert names(results) == ["a", "b", "x", "w", "y"]


def test_neighbours_the_base_also_ranked_come_first() -> None:
    edges = [edge("a", n) for n in ("x", "y", "z")]
    base = ["a", "b", "c", "z"]  # z is further down the base ranking: more relevant than x, y
    assert names(expand(base, edges, slots=1).retrieve(Q, 3)) == ["a", "b", "z"]


def test_neighbours_already_kept_are_not_repeated() -> None:
    results = expand(["a", "b", "c"], [edge("a", "b")], slots=1).retrieve(Q, 3)
    assert names(results) == ["a", "b", "c"]


def test_only_top_seeds_are_expanded() -> None:
    results = expand(["a", "b", "c"], [edge("c", "x")], slots=1, seeds=2).retrieve(Q, 3)
    assert "x" not in names(results)


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        ({"direction": "out"}, {"x"}),
        ({"direction": "in"}, {"y"}),
        ({"edge_types": ["inherits"]}, {"z"}),
        ({"confidences": ["resolved", "ambiguous"]}, {"x", "y", "w"}),
        ({"depth": 2}, {"x", "y", "f"}),
    ],
)
def test_filters(config: dict[str, object], expected: set[str]) -> None:
    edges = [
        edge("a", "x"),
        edge("y", "a"),
        edge("a", "z", EdgeType.INHERITS),
        edge("a", "w", confidence=Confidence.AMBIGUOUS),
        edge("x", "f"),
    ]
    results = expand(["a", "b", "c", "d", "e"], edges, slots=4, **config).retrieve(Q, 5)
    assert set(names(results)) - {"a", "b", "c", "d", "e"} == expected


def test_depth_prefers_the_shorter_path_and_ignores_cycles() -> None:
    r = expand(["a"], [edge("a", "x"), edge("x", "a"), edge("x", "y")], depth=3)
    found = {n.node_id: n.distance for n in r.neighbours(cid("a"))}
    assert found == {cid("x"): 1, cid("y"): 2}


def test_chunk_to_node_mapping() -> None:
    first, second = chunk("big", part=(0, 2)), chunk("big", part=(1, 2))
    assert node_id_for_chunk(first) == node_id_for_chunk(second) == "r:m.py:m.big#0"
    assert node_id_for_chunk(chunk("m", kind=ChunkKind.MODULE_BLOCK)) == "r:m.py"
    assert node_id_for_chunk(chunk("w", kind=ChunkKind.FIXED_WINDOW)) is None
    r = GraphExpansionRetriever(
        Scripted(["a"]), [*CHUNKS, first, second], [edge("a", "big")], ExpansionConfig(slots=1)
    )
    assert r.retrieve(Q, 2)[-1].chunk_id.endswith("big#0.p0")  # the first part stands for it


def test_config_is_validated() -> None:
    for bad in ({"depth": 0}, {"edge_types": ["owns"]}, {"surprise": 1}):
        with pytest.raises(ValidationError):
            ExpansionConfig.model_validate(bad)


# ------------------------------------------------------------------ re-ranking


class KeywordReranker:
    """Scores a text by the number written after 'score=' in its content."""

    model_key = "keyword"

    def __init__(self, config: RerankerConfig | None = None) -> None:
        self.config = config
        self.seen: list[tuple[str, str]] = []

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        self.seen += [(query, t) for t in texts]
        return [float(t.rsplit("score=", 1)[1]) for t in texts]


SCORED = [
    chunk(n, content=f"def {n}(): score={s}") for n, s in zip("abcd", (1, 9, 5, 9), strict=True)
]


def test_reranker_reorders_candidates_and_keeps_history() -> None:
    base, reranker = Scripted("abcd"), KeywordReranker()
    r = RerankRetriever(base, SCORED, reranker, candidates=4)
    results = r.retrieve(Q, 3)
    assert names(results) == ["b", "d", "c"]  # ties keep the base order
    assert results[0].stage == "rerank" and results[0].score == 9
    assert results[0].provenance[-1].stage == "rerank"
    assert reranker.seen[0][1] == "m.py\nm.a\ndef a(): score=1"
    assert base.asked == [4]


def test_reranker_sees_only_the_candidates_but_never_fewer_than_k() -> None:
    base = Scripted("abcd")
    assert names(RerankRetriever(base, SCORED, KeywordReranker(), candidates=2).retrieve(Q, 1)) == [
        "b"
    ]
    RerankRetriever(base, SCORED, KeywordReranker(), candidates=1).retrieve(Q, 3)
    assert base.asked == [2, 3]


def test_exact_name_pin_survives_reranking() -> None:
    base = Scripted("abcd", pinned=["a"])
    results = RerankRetriever(base, SCORED, KeywordReranker()).retrieve(Q, 2)
    assert names(results) == ["a", "b"]


# ------------------------------------------------------------------ HyDE and the factory


def test_hyde_asks_for_code_without_naming_the_repository_and_strips_fences() -> None:
    llm = FakeLLM()
    llm.generate = lambda prompt: FakeLLM.generate(llm, prompt).model_copy(  # type: ignore[method-assign]
        update={"text": "```python\ndef save(x):\n    pass\n```"}
    )
    assert HydeRewriter(llm).rewrite("How is it saved?") == "def save(x):\n    pass"
    assert llm.prompts == [HYDE_PROMPT.format(question="How is it saved?")]
    assert "flask" not in HYDE_PROMPT.lower()


def test_hyde_falls_back_to_the_question_on_an_empty_reply() -> None:
    llm = FakeLLM()
    llm.generate = lambda prompt: FakeLLM.generate(llm, prompt).model_copy(  # type: ignore[method-assign]
        update={"text": "```\n```"}
    )
    assert HydeRewriter(llm).rewrite("q?") == "q?"


@pytest.fixture
def context(tmp_path: Path) -> RetrieverContext:
    return RetrieverContext(
        home=tmp_path,
        embedder_factory=FakeEmbedder,
        reranker_factory=KeywordReranker,
        llm_factory=FakeLLM,
        edges=[edge("a", "x")],
    )


def test_factory_builds_the_full_nested_ladder(context: RetrieverContext) -> None:
    chunks = [chunk(n, content=f"def {n}(): score=1") for n in NAMES]
    entry = {
        "base": {
            "type": "graph",
            "params": {
                "slots": 2,
                "base": {"type": "hybrid", "params": {"hyde": {"llm": "fake"}}},
            },
        },
        "candidates": 5,
    }
    retriever = build_retriever("rerank", entry, chunks, context)
    results = retriever.retrieve(Q, 3)
    stages = {step.stage for r in results for step in r.provenance}
    assert {"dense", "hyde", "rrf", "rerank"} <= stages
    assert retriever.stats["reranker"] == "keyword"
    hybrid = retriever.stats["base"]["base"]
    assert hybrid["hyde"]["rewriter"] == "fake" and retriever.embeddings_computed == len(chunks)
    assert entry["base"]["params"]["slots"] == 2  # the caller's config is not consumed


def test_factory_default_reranker_and_errors(context: RetrieverContext) -> None:
    seen: list[RerankerConfig] = []

    def factory(config: RerankerConfig) -> KeywordReranker:
        seen.append(config)
        return KeywordReranker()

    from dataclasses import replace

    build_retriever(
        "rerank", {"base": {"type": "bm25"}}, CHUNKS, replace(context, reranker_factory=factory)
    )
    assert seen == [DEFAULT_RERANKER]
    with pytest.raises(ValueError, match="needs a base"):
        build_retriever("rerank", {}, CHUNKS, context)
    with pytest.raises(ValueError, match="needs a base"):
        build_retriever("graph", {"base": {"kind": "bm25"}}, CHUNKS, context)
    with pytest.raises(ValueError, match="code graph"):
        build_retriever("graph", {"base": {"type": "bm25"}}, CHUNKS, replace(context, edges=None))
    with pytest.raises(ValueError, match="exactly one setting"):
        build_retriever("hybrid", {"hyde": {}}, CHUNKS, context)

"""The callers retriever on a small package built with the real chunker and graph builder."""

from __future__ import annotations

from pathlib import Path

import pytest

from codeatlas.cli import build_parser, retriever_entry
from codeatlas.core.models import Chunk, GraphEdge, Query, SourceFile
from codeatlas.ingest.chunker import get_chunker
from codeatlas.ingest.graph import build_graph
from codeatlas.ingest.python_extractor import extract_python
from codeatlas.retrieve.bm25 import BM25Retriever
from codeatlas.retrieve.callers import CallersRetriever
from codeatlas.retrieve.factory import RetrieverContext, build_retriever

from .fakes import FakeEmbedder

FILES = {
    "pkg/core.py": "def load_rows():\n    return []\n\n\nclass BaseStore:\n    pass\n",
    "pkg/app.py": "from pkg.core import BaseStore, load_rows\n\n\n"
    "def render_page():\n    return load_rows()\n\n\n"
    "def export_report():\n    return load_rows()\n\n\n"
    "def unrelated_helper():\n    return 'load rows load rows'\n\n\n"
    "class DiskStore(BaseStore):\n    pass\n",
    "pkg/loop.py": "def count_down(n):\n    return count_down(n - 1)\n",
    "tests/test_core.py": "from pkg.core import load_rows\n\n\ndef test_load():\n    load_rows()\n",
}


def build(chunker: str = "ast") -> tuple[list[Chunk], list[GraphEdge]]:
    chunks: list[Chunk] = []
    extracted = []
    for path, text in FILES.items():
        source = SourceFile(
            repository_id="r",
            path=path,
            language="python",
            blob_sha="b",
            commit="c" * 40,
            n_lines=text.count("\n"),
            is_test=path.startswith("tests/"),
        )
        chunks += get_chunker(chunker).chunk_file(source, text)
        extracted.append((source, extract_python(text, path)))
    return chunks, build_graph(extracted)[1]


def names(retriever: CallersRetriever, question: str, k: int = 10) -> list[str]:
    by_id = {c.id: c.qualified_name for c in retriever_chunks(retriever)}
    results = retriever.retrieve(Query(text=question, repo_id="r"), k)
    assert [r.rank for r in results] == list(range(1, len(results) + 1))
    assert len({r.chunk_id for r in results}) == len(results)
    return [by_id[r.chunk_id] for r in results]


def retriever_chunks(retriever: CallersRetriever) -> list[Chunk]:
    return [c for chunks in retriever._in_file.values() for c in chunks]


@pytest.fixture
def retriever() -> CallersRetriever:
    chunks, edges = build()
    return CallersRetriever(BM25Retriever(chunks), chunks, edges)


def test_call_sites_come_first_library_before_tests(retriever: CallersRetriever) -> None:
    found = names(retriever, "What calls load_rows?")
    assert found[:3] == [
        "pkg.app.render_page",
        "pkg.app.export_report",
        "tests.test_core.test_load",
    ]
    result = retriever.retrieve(Query(text="What calls load_rows?", repo_id="r"), 10)[0]
    assert result.stage == "callers" and result.provenance[-1].via_edge == "calls:in"
    assert result.provenance[-1].from_chunk_id == "r:pkg/core.py:pkg.core.load_rows#0"


def test_subclasses_count_as_users(retriever: CallersRetriever) -> None:
    assert names(retriever, "What inherits from BaseStore?")[0] == "pkg.app.DiskStore"


def test_reserved_places_stay_with_the_base_ranking(retriever: CallersRetriever) -> None:
    question = Query(text="What calls load_rows?", repo_id="r")
    results = retriever.retrieve(question, 3)
    assert [r.stage for r in results].count("callers") == 1  # 3 places, 2 reserved
    base = retriever.base.retrieve(question, 3)
    assert [r.chunk_id for r in results[1:]] == [
        r.chunk_id for r in base if r.chunk_id != results[0].chunk_id
    ][:2]


@pytest.mark.parametrize(
    "question",
    [
        "How are rows loaded by load_rows?",  # not a reference question
        "What calls missing_function?",  # unknown name
        "Who calls count_down?",  # only calls itself
        "What calls the loader?",  # no code name
    ],
)
def test_everything_else_passes_through(retriever: CallersRetriever, question: str) -> None:
    query = Query(text=question, repo_id="r")
    assert retriever.retrieve(query, 5) == retriever.base.retrieve(query, 5)


def test_works_with_fixed_windows_too() -> None:
    chunks, edges = build("fixed")
    # fixed windows are not definitions, so there are no targets and nothing changes
    fixed = CallersRetriever(BM25Retriever(chunks), chunks, edges)
    assert fixed.callers("What calls load_rows?") == []


def test_ask_uses_callers_by_default(home: Path) -> None:
    args = build_parser().parse_args(["ask", "repo", "question"])
    assert args.retriever == "callers"
    assert retriever_entry("callers") == ("callers", {"base": {"type": "hybrid"}})
    assert retriever_entry("bm25") == ("bm25", {})
    chunks, edges = build()
    context = RetrieverContext(home=home, edges=edges, embedder_factory=FakeEmbedder)
    kind, params = retriever_entry("callers")
    assert build_retriever(kind, params, chunks, context).name == "callers"


def test_factory_and_settings() -> None:
    chunks, edges = build()
    params = {"base": {"type": "bm25"}, "reserve": 0}
    built = build_retriever("callers", params, chunks, RetrieverContext(edges=edges))
    assert isinstance(built, CallersRetriever) and built.reserve == 0
    with pytest.raises(ValueError, match="code graph"):
        build_retriever("callers", {"base": {"type": "bm25"}}, chunks)
    with pytest.raises(ValueError, match="base"):
        build_retriever("callers", {}, chunks, RetrieverContext(edges=edges))
    with pytest.raises(ValueError, match="reserve"):
        CallersRetriever(BM25Retriever(chunks), chunks, edges, reserve=-1)

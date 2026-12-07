"""Search filters, in the retriever helper, the agent tool and the command line."""

from __future__ import annotations

from pathlib import Path

import pytest

import codeatlas.cli
from codeatlas.agent.tools import TOOL_HELP, Toolbox
from codeatlas.core.models import Chunk, Query, Repository
from codeatlas.index.pipeline import build_index, open_store
from codeatlas.ingest.chunker import get_chunker
from codeatlas.retrieve.bm25 import BM25Retriever
from codeatlas.retrieve.filters import check_filters, matches, search
from codeatlas.verify.checker import SourceAtCommit


@pytest.fixture
def built(sample_repo: Repository, home: Path) -> tuple[Repository, dict[str, Chunk], Toolbox]:
    build_index(sample_repo, get_chunker("ast"), home)
    with open_store(sample_repo, get_chunker("ast"), home) as store:
        chunks = {c.id: c for c in store.iter_chunks()}
        nodes, edges = list(store.iter_nodes()), list(store.iter_edges())
    source = SourceAtCommit(Path(sample_repo.local_path), sample_repo.indexed_commit)
    retriever = BM25Retriever(chunks.values())

    def toolbox(filters: bool) -> Toolbox:
        return Toolbox(sample_repo, retriever, chunks, nodes, edges, source, search_filters=filters)

    return sample_repo, chunks, toolbox(True)


def test_filters_keep_the_unfiltered_order(
    built: tuple[Repository, dict[str, Chunk], Toolbox],
) -> None:
    repo, chunks, toolbox = built
    retriever = toolbox.retriever
    query = Query(text="validate token user", repo_id=repo.id)
    everything = [r.chunk_id for r in retriever.retrieve(query, len(chunks))]
    assert search(retriever, chunks, query, 5) == retriever.retrieve(query, 5)

    for filters in ({"path": "pkg"}, {"kind": "method"}, {"tests": "exclude"}):
        found = search(retriever, chunks, query.model_copy(update={"filters": filters}), 3)
        expected = [i for i in everything if matches(chunks[i], filters)][:3]
        assert [r.chunk_id for r in found] == expected and expected
        assert [r.rank for r in found] == list(range(1, len(found) + 1))


def test_path_means_a_file_or_a_folder(
    built: tuple[Repository, dict[str, Chunk], Toolbox],
) -> None:
    chunks = built[1].values()
    inside = {c.file_path for c in chunks if matches(c, {"path": "pkg/"})}
    assert inside and all(p.startswith("pkg/") for p in inside)
    one = {c.file_path for c in chunks if matches(c, {"path": "pkg/auth.py"})}
    assert one == {"pkg/auth.py"}
    assert not any(matches(c, {"path": "pk"}) for c in chunks)  # not a name prefix


@pytest.mark.parametrize(
    "filters", [{"language": "python"}, {"kind": "fixed_window"}, {"tests": "yes"}]
)
def test_unknown_filters_are_refused(filters: dict[str, str]) -> None:
    with pytest.raises(ValueError):
        check_filters(filters)


def test_agent_tool(built: tuple[Repository, dict[str, Chunk], Toolbox]) -> None:
    toolbox = built[2]
    assert "search(query, path, kind, tests)" in toolbox.help
    assert "go_to_definition" in toolbox.help
    found = toolbox.call("search", {"query": "token", "path": "pkg/auth.py", "kind": ""})
    assert found.ok and found.spans and {s.file_path for s in found.spans} == {"pkg/auth.py"}
    bad = toolbox.call("search", {"query": "token", "kind": "module"})
    assert not bad.ok and "kind must be one of" in bad.output
    assert not toolbox.call("search", {"query": "token", "path": 3}).ok


def test_filters_are_off_unless_asked_for(
    built: tuple[Repository, dict[str, Chunk], Toolbox],
) -> None:
    repo, chunks, on = built
    off = Toolbox(repo, on.retriever, chunks, [], [], on.source)
    assert off.help == TOOL_HELP  # earlier experiments' prompts are unchanged
    result = off.call("search", {"query": "token", "path": "pkg"})
    assert not result.ok and "does not take path" in result.output


def test_cli(sample_repo_path: Path, home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    command = ["search", str(sample_repo_path), "token", "--home", str(home)]
    assert codeatlas.cli.main([*command, "--path", "pkg/auth.py", "--kind", "function"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines and all("pkg/auth.py:" in line and " function " in line for line in lines)

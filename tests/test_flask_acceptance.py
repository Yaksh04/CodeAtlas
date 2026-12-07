"""Sprint 1 to 3 acceptance criteria on the real pinned Flask checkout.

Skipped unless CODEATLAS_FLASK_REPO points at a clone containing the pinned commit.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from codeatlas.core.models import Confidence, EdgeType, Query
from codeatlas.eval.dataset import load_dataset, validate_against_repo
from codeatlas.eval.edges import edge_precision, load_edge_labels
from codeatlas.index.pipeline import build_index, open_store
from codeatlas.ingest.chunker import AstChunker
from codeatlas.ingest.repo import resolve_repository
from codeatlas.ingest.scan import iter_source_files
from codeatlas.ingest.text import slice_lines, split_lines
from codeatlas.retrieve.bm25 import BM25Retriever
from codeatlas.retrieve.factory import RetrieverContext, build_retriever

FLASK_SHA = "22d924701a6ae2e4cd01e9a15bbaf3946094af65"
DATASETS = Path(__file__).parent.parent / "datasets"

# query -> qualified name that must come first
EXACT_NAMES = {
    "find_best_app": "flask.cli.find_best_app",
    "stream_with_context": "flask.helpers.stream_with_context",
    "get_debug_flag": "flask.helpers.get_debug_flag",
    "load_dotenv": "flask.cli.load_dotenv",
    "SecureCookieSessionInterface": "flask.sessions.SecureCookieSessionInterface",
    "Scaffold.route": "flask.sansio.scaffold.Scaffold.route",
}

pytestmark = pytest.mark.flask


@pytest.fixture(scope="module")
def flask_index(tmp_path_factory: pytest.TempPathFactory):  # type: ignore[no-untyped-def]
    clone = os.environ.get("CODEATLAS_FLASK_REPO")
    if not clone or not (Path(clone) / ".git").exists():
        pytest.skip("set CODEATLAS_FLASK_REPO to a Flask clone containing the pinned commit")
    home = tmp_path_factory.mktemp("home")
    repo = resolve_repository(clone, FLASK_SHA, home)
    stats = build_index(repo, AstChunker(), home)
    return repo, stats, home


def test_every_chunk_matches_committed_source_and_nothing_crashes(flask_index) -> None:  # type: ignore[no-untyped-def]
    repo, stats, home = flask_index
    assert stats.files > 50 and stats.chunks > 500
    assert stats.files_with_syntax_errors == 0

    sources = {s.path: split_lines(t) for s, t in iter_source_files(repo)}
    seen: set[str] = set()
    with open_store(repo, AstChunker(), home) as store:
        for c in store.iter_chunks():
            assert c.id not in seen
            seen.add(c.id)
            lines = sources[c.file_path]
            assert 1 <= c.start_line <= c.end_line <= len(lines), c.id
            if c.part_count == 1:
                assert c.content == slice_lines(lines, c.start_line, c.end_line), c.id
    assert len(seen) == stats.chunks


def test_seed_dataset_is_valid_for_the_pinned_commit(flask_index) -> None:  # type: ignore[no-untyped-def]
    repo, _, _ = flask_index
    for name in ("flask_seed.jsonl", "flask_v2.jsonl", "flask_answers.jsonl"):
        assert validate_against_repo(load_dataset(DATASETS / name), repo) == [], name


def test_extended_dataset_keeps_every_seed_question_unchanged() -> None:
    seed = load_dataset(DATASETS / "flask_seed.jsonl")
    extended = {q.id: q for q in load_dataset(DATASETS / "flask_v2.jsonl").questions}
    assert all(extended[q.id] == q for q in seed.questions)


def test_exact_symbol_queries_return_a_definition_at_rank_1(flask_index) -> None:  # type: ignore[no-untyped-def]
    """Spec F1: 'a query for an exact function name returns it at rank 1'.

    Checked by name, not by gold span: a symbol defined several times (``@overload`` stubs)
    may legitimately return any of its definitions first.
    """
    repo, _, home = flask_index
    with open_store(repo, AstChunker(), home) as store:
        chunks = {c.id: c for c in store.iter_chunks()}
    retriever = BM25Retriever(chunks.values())
    for query, qualified in EXACT_NAMES.items():
        top = retriever.retrieve(Query(text=query, repo_id=repo.id), 1)[0]
        assert chunks[top.chunk_id].qualified_name == qualified, query


@pytest.mark.model
def test_hybrid_returns_exact_names_at_rank_1(flask_index) -> None:  # type: ignore[no-untyped-def]
    """Sprint 2: fusing in embeddings must not push an exact-name match off the top."""
    if os.environ.get("CODEATLAS_RUN_MODEL_TESTS") != "1":
        pytest.skip("set CODEATLAS_RUN_MODEL_TESTS=1 to run the real model")
    repo, _, home = flask_index
    with open_store(repo, AstChunker(), home) as store:
        chunks = {c.id: c for c in store.iter_chunks()}
    retriever = build_retriever("hybrid", {}, chunks.values(), RetrieverContext(home=home))
    for query, qualified in EXACT_NAMES.items():
        top = retriever.retrieve(Query(text=query, repo_id=repo.id), 1)[0]
        assert chunks[top.chunk_id].qualified_name == qualified, query


def callers(store, name: str) -> set[str]:  # type: ignore[no-untyped-def]
    return {
        store.get_node(edge.src).qualified_name
        for node in store.find_nodes(name)
        for edge in store.edges_to(node.id, EdgeType.CALLS)
    }


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        # the "what calls X" questions in the dataset: the graph must contain their answers
        ("flask.cli.locate_app", {"flask.cli.ScriptInfo.load_app"}),
        (
            "flask.sessions.SecureCookieSessionInterface.save_session",
            {"flask.app.Flask.process_response", "flask.testing.FlaskClient.session_transaction"},
        ),
        (
            "SessionInterface.should_set_cookie",
            {"flask.sessions.SecureCookieSessionInterface.save_session"},
        ),
        ("Flask.do_teardown_request", {"flask.ctx.RequestContext.pop"}),
        (
            "SessionInterface.open_session",
            {"flask.ctx.RequestContext.push", "flask.testing.FlaskClient.session_transaction"},
        ),
    ],
)
def test_graph_finds_known_callers(flask_index, target: str, expected: set[str]) -> None:  # type: ignore[no-untyped-def]
    repo, _, home = flask_index
    with open_store(repo, AstChunker(), home) as store:
        assert expected <= callers(store, target)


def test_graph_follows_the_request_flow_with_resolved_edges(flask_index) -> None:  # type: ignore[no-untyped-def]
    repo, _, home = flask_index
    with open_store(repo, AstChunker(), home) as store:
        for source, target in (
            ("Flask.wsgi_app", "flask.app.Flask.full_dispatch_request"),
            ("Flask.full_dispatch_request", "flask.app.Flask.dispatch_request"),
            ("Flask.full_dispatch_request", "flask.app.Flask.preprocess_request"),
        ):
            (node,) = store.find_nodes(source)
            resolved = {
                store.get_node(e.dst).qualified_name
                for e in store.edges_from(node.id, EdgeType.CALLS)
                if e.confidence is Confidence.RESOLVED
            }
            assert target in resolved, source


def test_every_hand_checked_edge_is_still_in_the_graph(flask_index) -> None:  # type: ignore[no-untyped-def]
    """If the builder changes, the precision figures must be re-measured on a new sample."""
    repo, _, home = flask_index
    _, labels = load_edge_labels(DATASETS / "flask_edge_labels.jsonl")
    # An id starts with the repository's name, which for a local clone is its folder name (CI
    # checks Flask out as `flask-src`), so the labels are renamed to this clone.
    labels = [
        label.model_copy(
            update={
                "src": f"{repo.id}:{label.src.partition(':')[2]}",
                "dst": f"{repo.id}:{label.dst.partition(':')[2]}",
            }
        )
        for label in labels
    ]
    with open_store(repo, AstChunker(), home) as store:
        report = edge_precision(labels, store.iter_edges())
    assert len(labels) == 100
    assert all(row["missing"] == 0 for row in report.values())
    assert report["calls/resolved/all"]["precision"] == 1.0

"""The web server on a real throwaway repository, with a scripted model and a fake embedder."""

from __future__ import annotations

import json
from collections.abc import Iterator
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from codeatlas.api.library import Library, NotFound
from codeatlas.api.subgraph import answer_graph, neighbourhood
from codeatlas.core.models import (
    Citation,
    CitationStatus,
    Repository,
    RetrievalResult,
    VerifiedCitation,
)
from codeatlas.index.pipeline import build_index
from codeatlas.ingest.chunker import get_chunker
from codeatlas.llm.base import LLMError, LLMResponse
from codeatlas.llm.cache import CachedLLM
from codeatlas.llm.groq import GroqLLM
from codeatlas.retrieve.factory import RetrieverContext
from codeatlas.tours.cache import TOUR_NAME, save_tour

from .fakes import FakeEmbedder, evidence_reply

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from codeatlas.api.app import create_app  # noqa: E402

ANSWER = "`validate_token` checks the token shape [pkg/auth.py:4-6]."
ANSWER_REPLY = evidence_reply(("`validate_token` checks the token shape.", ["E1"]))


class Model:
    """Single pass answers at once; in JSON mode it calls one tool first."""

    model_key = "scripted"

    def __init__(self, json_mode: bool, failure: Exception | None = None) -> None:
        self.json_mode = json_mode
        self.failure = failure

    def generate(self, prompt: str) -> LLMResponse:
        if self.failure:
            raise self.failure
        if self.json_mode and "4| def validate_token" not in prompt:
            text = json.dumps({"tool": "go_to_definition", "args": {"symbol": "validate_token"}})
        else:
            text = ANSWER_REPLY
        return LLMResponse(text=text, input_tokens=5, output_tokens=2)


@pytest.fixture
def library(sample_repo: Repository, home: Path, tmp_path: Path) -> Library:
    build_index(sample_repo, get_chunker("ast"), home)

    def llm(json_mode: bool) -> CachedLLM:
        return CachedLLM(Model(json_mode), tmp_path / f"llm-{json_mode}.sqlite")

    return Library(home, llm_factory=llm, context=RetrieverContext(embedder_factory=FakeEmbedder))


@pytest.fixture
def client(library: Library) -> Iterator[TestClient]:
    with TestClient(create_app(library, allowed_hosts=["testserver"])) as test_client:
        yield test_client


@pytest.fixture
def key(library: Library) -> str:
    return library.repositories()[0].key


def events(text: str) -> list[tuple[str, Any]]:
    found = []
    for block in text.strip().split("\n\n"):
        kind, data = block.split("\n", 1)
        found.append((kind.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return found


def ask(client: TestClient, key: str, question: str, mode: str = "rag") -> list[tuple[str, Any]]:
    body = {"repository": key, "question": question, "mode": mode}
    response = client.post("/api/ask", json=body)
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")
    return events(response.text)


def test_repositories_files_and_search(
    client: TestClient, key: str, sample_repo: Repository
) -> None:
    (info,) = client.get("/api/repositories").json()
    assert info["key"] == key and info["commit"] == sample_repo.indexed_commit
    assert info["chunks"] > 0 and info["history"] is True
    names = client.get(f"/api/repositories/{key}/files").json()
    assert "pkg/auth.py" in names
    file = client.get(f"/api/repositories/{key}/file", params={"path": "pkg/auth.py"}).json()
    assert "def validate_token" in file["text"] and file["lines"] > 5 and not file["truncated"]
    results = client.get(f"/api/repositories/{key}/search", params={"q": "validate_token"}).json()
    assert results[0]["name"] == "pkg.auth.validate_token" and results[0]["rank"] == 1
    assert {s["stage"] for s in results[0]["found_by"]} >= {"bm25", "rrf"}


@pytest.mark.parametrize(
    "path", ["../secret", "/etc/passwd", "pkg/../pkg/auth.py", ".git/config", "nope.py", ""]
)
def test_only_files_of_the_commit_can_be_read(client: TestClient, key: str, path: str) -> None:
    response = client.get(f"/api/repositories/{key}/file", params={"path": path})
    assert response.status_code == 404


def test_uncommitted_files_are_invisible(
    client: TestClient, key: str, sample_repo_path: Path
) -> None:
    (sample_repo_path / "secret.py").write_text("KEY = 1\n")
    response = client.get(f"/api/repositories/{key}/file", params={"path": "secret.py"})
    assert response.status_code == 404


@pytest.mark.parametrize("bad", ["nothing@000000000000", "..", "a@b"])
def test_unknown_repository(client: TestClient, bad: str) -> None:
    assert client.get(f"/api/repositories/{bad}/files").status_code == 404
    body = {"repository": bad, "question": "x", "mode": "rag"}
    assert client.post("/api/ask", json=body).status_code == 404


def test_single_pass_streams_retrieval_then_answer(client: TestClient, key: str) -> None:
    got = ask(client, key, "What does validate_token check?")
    assert [kind for kind, _ in got] == ["status", "retrieval", "answer"]
    answer = got[-1][1]
    assert not answer["abstained"] and answer["text"] == ANSWER
    assert answer["claims"][0]["citations"][0]["status"] == "verified"
    assert answer["retrieval"][0]["file_path"].endswith(".py")
    cited = [n for n in answer["graph"]["nodes"] if n["mark"] == "cited"]
    assert [n["name"] for n in cited] == ["pkg.auth.validate_token"]


def test_rag_flow_includes_callee_outside_base_results(
    client: TestClient, library: Library, key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened = library._open(key)
    caller = next(
        chunk
        for chunk in opened.chunks.values()
        if chunk.qualified_name == "pkg.auth.HTTPAuthMiddleware.process_request"
    )
    base = library._retriever(opened, "callers")
    first = RetrievalResult(chunk_id=caller.id, rank=1, score=1, stage="test")
    monkeypatch.setattr(base, "retrieve", lambda query, k: [first])

    flow = ask(client, key, "Trace how process_request checks a token.")
    assert [kind for kind, _ in flow] == ["status", "retrieval", "answer"]
    _, callee = flow[1][1]
    assert callee["name"] == "pkg.auth.validate_token"
    assert callee["found_by"][0]["stage"] == "graph"
    assert any(
        span["file_path"] == "pkg/auth.py" and span["start_line"] == 4
        for span in flow[-1][1]["evidence"]
    )
    single = ask(client, key, "Where is process_request defined?")
    assert [hit["name"] for hit in single[1][1]] == [caller.qualified_name]


def test_agent_streams_each_step(client: TestClient, key: str) -> None:
    got = ask(client, key, "How does a token eventually get checked?", "routed")
    assert [kind for kind, _ in got] == ["status", "route", "tool", "answer"]
    assert got[1][1] == "flow" and got[2][1]["tool"] == "go_to_definition"
    assert got[-1][1]["route"] == "flow" and got[-1][1]["tool_calls"][0]["ok"]
    assert got[-1][1]["text"] == ANSWER and not got[-1][1]["abstained"]
    agent = ask(client, key, "What checks the token?", "agent")
    assert [kind for kind, _ in agent] == ["status", "tool", "answer"]
    assert agent[-1][1]["text"] == ANSWER and not agent[-1][1]["abstained"]


@pytest.mark.parametrize(
    "mode,question,calls",
    [
        ("rag", "validate_token", 1),
        ("agent", "What checks the token?", 2),
        ("routed", "How does a token eventually get checked?", 2),
        ("routed", "validate_token", 1),
        ("routed", "Who calls `validate_token`?", 1),
    ],
)
def test_groq_through_default_api_factory(
    library: Library,
    key: str,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    question: str,
    calls: int,
) -> None:
    from codeatlas.llm import factory
    from tests.test_groq import Reply, ok

    requests: list[dict[str, Any]] = []
    reference_answer = "`validate_token` is called there [pkg/auth.py:18-19]."
    expected = reference_answer if question.startswith("Who calls") else ANSWER

    def transport(url: str, headers: dict[str, str], body: bytes, timeout: float) -> Reply:
        request = json.loads(body)
        requests.append(request)
        json_mode = "response_format" in request
        prompt = request["messages"][0]["content"]
        text = (
            evidence_reply(("`validate_token` is called there.", ["E1"]))
            if "call to pkg.auth.validate_token" in prompt
            else Model(json_mode).generate(prompt).text
        )
        return ok(text, prompt_tokens=5, completion_tokens=2)

    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "fake-key")
    monkeypatch.setenv("GROQ_MODEL", "integration-model")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(factory, "GroqLLM", partial(GroqLLM, transport=transport))
    groq_library = Library(library.home, context=RetrieverContext(embedder_factory=FakeEmbedder))
    with TestClient(create_app(groq_library, allowed_hosts=["testserver"])) as client:
        answer = ask(client, key, question, mode)[-1][1]
        assert answer["text"] == expected and not answer["abstained"]
        assert answer["model"].startswith("groq:integration-model|")
        assert answer["llm_calls"] == calls
        assert (answer["input_tokens"], answer["output_tokens"]) == (5 * calls, 2 * calls)
        assert answer["latency_ms"] >= 0 and not answer["cached"]
        assert answer["claims"][0]["citations"][0]["status"] == "verified"
        if calls == 2:
            assert answer["tool_calls"][0]["tool"] == "go_to_definition"
        again = ask(client, key, question, mode)[-1][1]
        assert again["cached"] and again["text"] == answer["text"]
    assert len(requests) == calls
    assert all("tools" not in request and "tool_choice" not in request for request in requests)


def test_model_failure_ends_the_stream_with_an_error(
    library: Library, key: str, tmp_path: Path
) -> None:
    for failure, shown in [
        (LLMError("quota exceeded"), "quota exceeded"),
        (RuntimeError("secret internal detail"), "answering failed; see the server's log"),
    ]:
        broken = Library(
            library.home,
            llm_factory=lambda json_mode, f=failure: CachedLLM(  # type: ignore[misc]
                Model(json_mode, f), tmp_path / "broken.sqlite"
            ),
            context=RetrieverContext(embedder_factory=FakeEmbedder),
        )
        with TestClient(create_app(broken, allowed_hosts=["testserver"])) as client:
            got = ask(client, key, "anything at all")
        assert got[-1] == ("error", shown)


def test_requests_a_web_page_could_forge_are_refused(client: TestClient, key: str) -> None:
    body = json.dumps({"repository": key, "question": "x", "mode": "rag"})
    # a "simple" cross-origin request: no preflight, so the content type gives it away
    plain = client.post("/api/ask", content=body, headers={"content-type": "text/plain"})
    assert plain.status_code in (415, 422)
    preflight = client.options(
        "/api/ask",
        headers={"origin": "https://evil.example", "access-control-request-method": "POST"},
    )
    assert "access-control-allow-origin" not in preflight.headers
    allowed = client.options(
        "/api/ask",
        headers={"origin": "http://localhost:3000", "access-control-request-method": "POST"},
    )
    assert allowed.headers["access-control-allow-origin"] == "http://localhost:3000"
    rebound = client.get("/api/repositories", headers={"host": "evil.example"})
    assert rebound.status_code == 400


@pytest.mark.parametrize(
    "change",
    [
        {"question": ""},
        {"question": "x" * 2001},
        {"mode": "no_retrieval"},
        {"url": "https://example.com/repo"},
    ],
)
def test_bad_questions_are_rejected(client: TestClient, key: str, change: dict[str, str]) -> None:
    body = {"repository": key, "question": "q", "mode": "rag", **change}
    assert client.post("/api/ask", json=body).status_code == 422


def test_graph_around_a_definition(client: TestClient, key: str, library: Library) -> None:
    nodes, edges = library.graph(key)
    called = next(e for e in edges if e.type == "calls" and e.dst is not None and e.dst != e.src)
    picture = client.get(f"/api/repositories/{key}/neighbours", params={"node": called.dst}).json()
    marks = {n["id"]: n["mark"] for n in picture["nodes"]}
    assert marks[called.dst] == "focus" and marks[called.src] == "caller"
    assert any(
        e["source"] == called.src and e["target"] == called.dst and e["line"] >= 1
        for e in picture["edges"]
    )
    assert picture["not_shown"] == {"callers": 0, "callees": 0}
    missing = client.get(f"/api/repositories/{key}/neighbours", params={"node": "r:x"})
    assert missing.status_code == 404 and neighbourhood(nodes, edges, "r:x") is None


def test_answer_graph_marks_cited_and_shown(library: Library, key: str) -> None:
    nodes, edges = library.graph(key)
    node = next(n for n in nodes if n.qualified_name == "pkg.auth.validate_token")
    span = Citation(
        repository_id="r", commit="c", file_path=node.file_path, start_line=1, end_line=40
    )

    def cite(status: CitationStatus) -> VerifiedCitation:
        return VerifiedCitation(
            file_path=node.file_path,
            start_line=node.start_line + 1,
            end_line=node.start_line + 1,
            status=status,
        )

    good = answer_graph(nodes, edges, [span], [cite(CitationStatus.VERIFIED)])
    marks = {n["name"]: n["mark"] for n in good["nodes"]}
    assert marks["pkg.auth.validate_token"] == "cited" and "shown" in marks.values()
    assert all(e["source"] in {n["id"] for n in good["nodes"]} for e in good["edges"])
    rejected = answer_graph(nodes, edges, [span], [cite(CitationStatus.BAD_RANGE)])
    assert "cited" not in {n["mark"] for n in rejected["nodes"]}
    assert answer_graph(nodes, edges, [], []) == {"nodes": [], "edges": []}


def test_static_page_is_served_beside_the_api(library: Library, tmp_path: Path) -> None:
    page = tmp_path / "web"
    page.mkdir()
    (page / "index.html").write_text("<title>CodeAtlas</title>")
    app = create_app(library, static_dir=page, allowed_hosts=["testserver"])
    with TestClient(app) as client:
        assert "CodeAtlas" in client.get("/").text
        assert client.get("/api/repositories").status_code == 200


def test_library_skips_unusable_indexes(library: Library, home: Path) -> None:
    broken = home / "indexes" / "x" / "abc" / "ast"
    broken.mkdir(parents=True)
    (broken / "manifest.json").write_text("not json")
    assert [r.repository_id for r in library.repositories()] == ["sample_repo"]
    with pytest.raises(NotFound):
        library.files("x@abc")


def test_tour_is_built_or_read_never_written_by_a_model(
    client: TestClient, library: Library, key: str, home: Path
) -> None:
    built = client.get(f"/api/repositories/{key}/tour")
    assert built.status_code == 200, built.text
    tour = built.json()
    assert tour["model"] is None and tour["clusters"] and "reading" in tour
    stored = next(home.glob("indexes/*/*/ast"))
    assert not (stored / TOUR_NAME).exists()  # browsing writes nothing

    # a stored (perhaps narrated) tour is what gets served
    save_tour(stored, library.tour(key).model_copy(update={"notes": ["from disk"]}))
    assert client.get(f"/api/repositories/{key}/tour").json()["notes"] == ["from disk"]
    assert client.get("/api/repositories/nothing@0/tour").status_code == 404


def test_search_filters(client: TestClient, key: str) -> None:
    base = f"/api/repositories/{key}/search"
    found = client.get(base, params={"q": "token", "path": "pkg/auth.py"})
    assert found.status_code == 200, found.text
    assert found.json() and {r["file_path"] for r in found.json()} == {"pkg/auth.py"}
    bad = client.get(base, params={"q": "token", "kind": "nonsense"})
    assert bad.status_code == 422 and "kind must be" in bad.json()["detail"]

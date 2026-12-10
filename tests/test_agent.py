"""Tools, the agent loop, the router and the routed system, on a real throwaway git repo."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest

import codeatlas.cli
from codeatlas.agent.build import build_agent, build_routed
from codeatlas.agent.loop import Agent, parse_action
from codeatlas.agent.router import Route, route_question
from codeatlas.agent.tools import Toolbox
from codeatlas.answer.answerer import ABSTAIN_MESSAGE, Answerer
from codeatlas.answer.build import build_answerer
from codeatlas.core.models import Repository
from codeatlas.eval.answers import AnswerEvalConfig, compare_answer_runs, run_answer_eval
from codeatlas.eval.routing import from_dataset, load_router_questions, routing_report
from codeatlas.llm.base import LLMResponse
from codeatlas.llm.cache import CachedLLM
from codeatlas.retrieve.factory import RetrieverContext

from .conftest import git
from .fakes import FakeEmbedder, evidence_reply
from .test_eval_runner import write_dataset

ROOT = Path(__file__).resolve().parent.parent


class Script:
    """Replies in order; or computes each reply from the prompt."""

    model_key = "scripted"

    def __init__(self, *replies: str | Callable[[str], str]) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> LLMResponse:
        self.prompts.append(prompt)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        text = reply(prompt) if callable(reply) else reply
        return LLMResponse(text=text, input_tokens=10, output_tokens=1)


def tool(name: str, **args: object) -> str:
    return json.dumps({"tool": name, "args": args})


GOOD = "`validate_token` checks the token shape [pkg/auth.py:4-6]."
GOOD_REPLY = evidence_reply(("`validate_token` checks the token shape.", ["E1"]))


@pytest.fixture
def answerer(sample_repo: Repository, home: Path) -> Answerer:
    return build_answerer(sample_repo, Script(GOOD_REPLY), retriever=("bm25", {}), home=home)


@pytest.fixture
def toolbox(answerer: Answerer, home: Path) -> Toolbox:
    return build_agent(answerer, Script("x"), home=home).toolbox


def agent(
    answerer: Answerer, home: Path, *replies: str | Callable[[str], str], **kwargs: int
) -> Agent:
    return build_agent(answerer, Script(*replies), home=home, **kwargs)


def lines(toolbox: Toolbox, name: str, **args: object) -> list[tuple[str, int, int]]:
    result = toolbox.call(name, args)
    assert result.ok, result.error
    return [(s.file_path, s.start_line, s.end_line) for s in result.spans]


# ------------------------------------------------------------------ tools


def test_there_are_exactly_the_six_tools_of_the_spec(toolbox: Toolbox) -> None:
    assert toolbox.names == [
        "search",
        "go_to_definition",
        "find_references",
        "read_lines",
        "list_dir",
        "git_log",
    ]


def test_search_shows_numbered_lines_and_records_them(toolbox: Toolbox) -> None:
    result = toolbox.call("search", {"query": "validate_token"})
    assert "=== pkg/auth.py lines 4-6 (pkg.auth.validate_token)\n4| def" in result.output
    assert ("pkg/auth.py", 4, 6) in [(s.file_path, s.start_line, s.end_line) for s in result.spans]


def test_go_to_definition(toolbox: Toolbox) -> None:
    assert lines(toolbox, "go_to_definition", symbol="validate_token()") == [("pkg/auth.py", 4, 6)]
    assert lines(toolbox, "go_to_definition", symbol="HTTPAuthMiddleware.process_request") == [
        ("pkg/auth.py", 17, 19)
    ]
    missing = toolbox.call("go_to_definition", {"symbol": "nothing"})
    assert not missing.ok and "try search" in missing.output and missing.spans == []


def test_go_to_definition_follows_inheritance_and_prefers_override(
    sample_repo_path: Path, home: Path
) -> None:
    from codeatlas.ingest.repo import resolve_repository

    (sample_repo_path / "pkg" / "base.py").write_text(
        "class Parent:\n    def receive(self):\n        return 1\n",
        encoding="utf-8",
    )
    (sample_repo_path / "pkg" / "derived.py").write_text(
        "from .base import Parent\n\n"
        "class Middle(Parent):\n"
        "    pass\n\n"
        "class Child(Middle):\n"
        "    pass\n\n"
        "class Override(Child):\n"
        "    def receive(self):\n"
        "        return 2\n\n"
        "class Unrelated:\n"
        "    pass\n",
        encoding="utf-8",
    )
    git(sample_repo_path, "add", "-A")
    git(sample_repo_path, "commit", "-q", "-m", "add inherited method")
    repo = resolve_repository(str(sample_repo_path), home=home)
    built = build_answerer(repo, Script(GOOD_REPLY), retriever=("bm25", {}), home=home)
    box = build_agent(built, Script("unused"), home=home).toolbox

    assert lines(box, "go_to_definition", symbol="Child.receive") == [("pkg/base.py", 2, 3)]
    assert lines(box, "go_to_definition", symbol="pkg.derived.Override.receive") == [
        ("pkg/derived.py", 10, 11)
    ]
    assert not box.call("go_to_definition", {"symbol": "Unrelated.receive"}).ok


def test_find_references_shows_call_sites(toolbox: Toolbox) -> None:
    result = toolbox.call("find_references", {"symbol": "validate_token"})
    assert "resolved call to pkg.auth.validate_token" in result.output
    assert "19|         return validate_token(token)" in result.output
    assert [(s.start_line, s.end_line) for s in result.spans] == [(18, 19)]  # clipped at EOF
    none = toolbox.call("find_references", {"symbol": "save_record"})
    assert none.ok and "no callers found" in none.output and none.spans == []


def test_read_lines_clips_and_accepts_path_as_alias(toolbox: Toolbox) -> None:
    assert lines(toolbox, "read_lines", file="pkg/auth.py", start=4, end=999) == [
        ("pkg/auth.py", 4, 19)
    ]
    assert lines(toolbox, "read_lines", path="pkg/auth.py", start="4", end="5") == [
        ("pkg/auth.py", 4, 5)
    ]


def test_read_lines_limit(answerer: Answerer, home: Path, sample_repo_path: Path) -> None:
    (sample_repo_path / "long.py").write_text("".join(f"x{i} = {i}\n" for i in range(300)))
    git(sample_repo_path, "add", "-A")
    git(sample_repo_path, "commit", "-q", "-m", "add long file")
    from codeatlas.ingest.repo import resolve_repository

    repo = resolve_repository(str(sample_repo_path), home=home)
    box = build_agent(
        build_answerer(repo, Script(GOOD_REPLY), retriever=("bm25", {}), home=home),
        Script("x"),
        home=home,
    ).toolbox
    result = box.call("read_lines", {"file": "long.py", "start": 1, "end": 300})
    assert result.truncated and result.spans[0].end_line == 120


@pytest.mark.parametrize(
    "args",
    [
        {"file": "pkg/nope.py", "start": 1, "end": 2},
        {"file": "../outside.py", "start": 1, "end": 2},
        {"file": "pkg/auth.py\nHEAD:pkg/auth.py", "start": 1, "end": 2},
        {"file": "pkg/auth.py", "start": 0, "end": 2},
        {"file": "pkg/auth.py", "start": 5, "end": 4},
        {"file": "pkg/auth.py", "start": 500, "end": 501},
        {"file": "pkg/auth.py", "start": True, "end": 2},
        {"file": "pkg/auth.py", "start": "1.5", "end": 2},
        {"file": 7, "start": 1, "end": 2},
        {"file": "pkg/auth.py", "start": 1},
        {"file": "pkg/auth.py", "start": 1, "end": 2, "extra": 1},
    ],
)
def test_read_lines_rejects_bad_arguments(toolbox: Toolbox, args: dict[str, object]) -> None:
    result = toolbox.call("read_lines", args)
    assert not result.ok and result.spans == [] and result.error == result.output


def test_working_tree_files_are_invisible(toolbox: Toolbox, sample_repo_path: Path) -> None:
    (sample_repo_path / "secret.py").write_text("TOKEN = 'x'\n")  # never committed
    assert not toolbox.call("read_lines", {"file": "secret.py", "start": 1, "end": 1}).ok
    assert "secret.py" not in toolbox.call("list_dir", {"path": ""}).output


def test_list_dir(toolbox: Toolbox) -> None:
    assert toolbox.call("list_dir", {}).output == "pkg/"
    assert toolbox.call("list_dir", {"path": "pkg/"}).output.splitlines() == [
        "auth.py",
        "shapes.py",
        "storage.py",
    ]
    assert not toolbox.call("list_dir", {"path": "pk"}).ok


def test_git_log_shows_history_without_email_addresses(toolbox: Toolbox) -> None:
    result = toolbox.call("git_log", {"path": "pkg/auth.py", "n": 500})
    assert result.ok and "initial" in result.output and "@" not in result.output
    assert result.spans == []
    assert "initial" in toolbox.call("git_log", {}).output


@pytest.mark.parametrize(
    "path", ["--output=x", "-p", "../..", "no/such", ":(top)pkg", "pkg\n--all"]
)
def test_git_log_cannot_be_given_options_or_unknown_paths(
    toolbox: Toolbox, sample_repo_path: Path, path: str
) -> None:
    result = toolbox.call("git_log", {"path": path})
    assert not result.ok
    assert not (sample_repo_path / "x").exists()


def test_unknown_tool(toolbox: Toolbox) -> None:
    result = toolbox.call("delete_repo", {})
    assert not result.ok and "available: search" in result.output


# ------------------------------------------------------------------ the loop


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ('{"answer": "hi"}', {"answer": "hi"}),
        ('```json\n{"tool": "list_dir"}\n```', {"tool": "list_dir", "args": {}}),
        ('Sure! {"tool": "search", "args": {"query": "a"}} then', None),
        ('{"tool": "search", "args": "a"}', None),
        ('{"answer": 3}', None),
        ("[1, 2]", None),
        ("no json here", None),
        ('{"broken": ', None),
    ],
)
def test_parse_action(reply: str, expected: dict[str, object] | None) -> None:
    assert parse_action(reply) == expected


def test_tool_then_answer(answerer: Answerer, home: Path) -> None:
    a = agent(answerer, home, tool("go_to_definition", symbol="validate_token"), GOOD_REPLY)
    result = a.ask("What does validate_token check?")
    assert not result.abstained and result.text == GOOD
    assert [c.tool for c in result.tool_calls] == ["go_to_definition"]
    assert result.llm_calls == 2 and result.input_tokens == 20 and not result.cached
    assert result.evidence == result.tool_calls[0].spans
    first, second = a.llm.prompts  # type: ignore[attr-defined]
    assert "8 more tool calls" in first and "4| def validate_token" not in first
    assert "4| def validate_token" in second and "7 more tool calls" in second


def test_only_lines_a_tool_showed_may_be_cited(answerer: Answerer, home: Path) -> None:
    reply = evidence_reply(("`getUserById` looks users up.", ["E2"]))
    a = agent(answerer, home, tool("read_lines", file="pkg/auth.py", start=4, end=6), reply)
    result = a.ask("q")
    assert result.abstained and result.abstain_reason == "evidence_repair_failed"
    assert result.claims[0].citations == [] and "E2 was not shown" in result.text


def test_answer_without_looking_is_withheld(answerer: Answerer, home: Path) -> None:
    result = agent(answerer, home, GOOD_REPLY).ask("q")
    assert result.abstained and result.tool_calls == []


def test_model_abstention(answerer: Answerer, home: Path) -> None:
    result = agent(answerer, home, evidence_reply()).ask("q")
    assert result.abstain_reason == "model" and result.text == ABSTAIN_MESSAGE


def test_tool_budget_is_enforced(answerer: Answerer, home: Path) -> None:
    calls = iter(range(100))

    def endless(prompt: str) -> str:
        return tool("read_lines", file="pkg/auth.py", start=next(calls) % 15 + 1, end=19)

    a = agent(answerer, home, endless, max_tool_calls=3)
    result = a.ask("q")
    assert len(result.tool_calls) == 3
    assert result.llm_calls == 3 + 3 + 1  # tools, refused attempts, answer-only repair
    assert result.abstained and result.abstain_reason == "evidence_repair_failed"
    assert "No tool calls are left" in a.llm.prompts[3]  # type: ignore[attr-defined]


def test_model_can_still_answer_when_the_budget_is_spent(answerer: Answerer, home: Path) -> None:
    a = agent(
        answerer,
        home,
        tool("go_to_definition", symbol="validate_token"),
        GOOD_REPLY,
        max_tool_calls=1,
    )
    assert not a.ask("q").abstained


def test_bad_replies_are_explained_then_give_up(answerer: Answerer, home: Path) -> None:
    result = agent(answerer, home, "hmm").ask("q")
    assert result.llm_calls == 3 and result.abstain_reason == "no_evidence"
    recovered = agent(
        answerer,
        home,
        "hmm",
        tool("go_to_definition", symbol="validate_token"),
        GOOD_REPLY,
    ).ask("q")
    assert not recovered.abstained


def test_agent_recovers_from_an_empty_reply(answerer: Answerer, home: Path) -> None:
    a = agent(answerer, home, "", tool("go_to_definition", symbol="validate_token"), GOOD_REPLY)
    result = a.ask("q")
    assert not result.abstained and result.llm_calls == 3 and len(result.tool_calls) == 1


def test_repeated_calls_are_not_rerun_and_cannot_loop(answerer: Answerer, home: Path) -> None:
    a = agent(answerer, home, tool("list_dir", path="pkg"))
    result = a.ask("q")
    assert len(result.tool_calls) == 1 and result.llm_calls == 4
    assert "already made this call" in a.llm.prompts[-1]  # type: ignore[attr-defined]


def test_failed_tool_call_is_reported_to_the_model(answerer: Answerer, home: Path) -> None:
    a = agent(answerer, home, tool("explode"), evidence_reply())
    result = a.ask("q")
    assert not result.tool_calls[0].ok
    assert "unknown tool 'explode'" in a.llm.prompts[1]  # type: ignore[attr-defined]


def test_cached_agent_run_replays_identically(
    answerer: Answerer, home: Path, tmp_path: Path
) -> None:
    inner = Script(tool("go_to_definition", symbol="validate_token"), GOOD_REPLY)
    with CachedLLM(inner, tmp_path / "llm.sqlite") as llm:
        a = build_agent(answerer, llm, home=home)
        first, second = a.ask("q"), a.ask("q")
    assert len(inner.prompts) == 2 and second.cached and first.text == second.text


# ------------------------------------------------------------------ router


@pytest.mark.parametrize(
    ("question", "route"),
    [
        ("Where is UserService defined?", Route.DEFINITION),
        ("get_user_by_id", Route.DEFINITION),
        ("Where is validate_token called?", Route.REFERENCES),
        ("What calls processPayment?", Route.REFERENCES),
        ("What does validate_token do?", Route.EXPLAIN),
        ("Why do I get an error when the key is empty?", Route.EXPLAIN),
        ("How does login eventually generate a JWT?", Route.FLOW),
        ("What could be affected if I change this model?", Route.FLOW),
        ("Why was this rate-limiting logic added?", Route.HISTORY),
        ("Who last modified this?", Route.HISTORY),
        ("When was this introduced?", Route.HISTORY),
    ],
)
def test_router_on_the_examples_in_the_brief(question: str, route: Route) -> None:
    decision = route_question(question)
    assert decision.route is route and decision.rule


def test_routing_report_and_dataset_mapping(tmp_path: Path) -> None:
    questions = load_router_questions(ROOT / "datasets" / "router_questions.jsonl")
    assert len(questions) == 50 and len({q[0] for q in questions}) == 50
    report = routing_report(
        "x", [("a", "What calls f?", Route.REFERENCES), ("b", "What calls g?", Route.FLOW)]
    )
    assert "1/2 correct (0.500)" in report and "b expected flow, got references" in report
    mapped = from_dataset(ROOT / "datasets" / "flask_v2.jsonl")
    assert len(mapped) == 51
    with pytest.raises(ValueError, match="_meta"):
        (tmp_path / "bad.jsonl").write_text('{"id": "a"}\n')
        load_router_questions(tmp_path / "bad.jsonl")


# ------------------------------------------------------------------ routed system


def routed(answerer: Answerer, home: Path, *replies: str):  # type: ignore[no-untyped-def]
    return build_routed(answerer, Script(*replies), home=home)


def test_references_route_uses_graph_call_sites_and_one_call(
    answerer: Answerer, home: Path
) -> None:
    answerer.llm = Script(evidence_reply(("`validate_token` is called there.", ["E1"])))
    system = routed(answerer, home, "unused")
    result = system.ask("What calls validate_token?")
    assert result.route == "references" and result.llm_calls == 1 and not result.abstained
    assert [c.tool for c in result.tool_calls] == ["find_references"]
    assert result.retrieval == []
    assert "call to pkg.auth.validate_token" in answerer.llm.prompts[0]
    assert system.agent.llm.prompts == []  # type: ignore[attr-defined]


def test_references_route_falls_back_to_retrieval(answerer: Answerer, home: Path) -> None:
    result = routed(answerer, home, "unused").ask("What calls unknown_thing?")
    assert result.route == "references" and result.tool_calls == [] and result.retrieval == []
    found = routed(answerer, home, "unused").ask("Who calls validate token?")
    assert found.route == "references" and found.retrieval  # no code name: retrieval


def test_flow_goes_to_the_agent_and_explain_to_one_pass(answerer: Answerer, home: Path) -> None:
    system = routed(answerer, home, evidence_reply())
    flow = system.ask("How does a token eventually get checked?")
    assert flow.route == "flow" and system.agent.llm.prompts  # type: ignore[attr-defined]
    explain = system.ask("What does validate_token do?")
    assert explain.route == "explain" and explain.retrieval and explain.llm_calls == 1


# ------------------------------------------------------------------ evaluation and CLI


def eval_config(tmp: Path, repo: Repository, name: str, mode: str) -> Path:
    import yaml

    path = tmp / f"{name}.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "name": name,
                "repo": repo.local_path,
                "rev": repo.indexed_commit,
                "mode": mode,
                "retriever": {"type": "hybrid"},
                "llm": "scripted",
                "dataset": "data.jsonl",
            }
        )
    )
    write_dataset(tmp / "data.jsonl", repo.indexed_commit)
    return path


def reply_for_eval(prompt: str) -> str:
    """Single-pass: never answers. Agent: looks up validate_token, then answers it."""
    if "JSON:" not in prompt:
        return evidence_reply()
    if "Question: Where is validate_token" not in prompt:
        return evidence_reply()
    if "4| def validate_token" not in prompt:
        return tool("go_to_definition", symbol="validate_token")
    return GOOD_REPLY


def test_eval_measures_gold_coverage_tools_and_routes(
    tmp_path: Path, sample_repo: Repository, home: Path
) -> None:
    runs = []
    for name, mode in (("static", "rag"), ("agent", "agent"), ("routed", "routed")):
        cfg, base = AnswerEvalConfig.load(eval_config(tmp_path, sample_repo, name, mode))
        runs.append(
            run_answer_eval(
                cfg,
                base,
                home=home,
                results_root=tmp_path / "r",
                llm=Script(reply_for_eval),
                agent_llm=Script(reply_for_eval) if mode != "rag" else None,
                embedder_factory=FakeEmbedder,
            )
        )
    metrics = [json.loads((r / "metrics.json").read_text()) for r in runs]
    static, agentic, mixed = metrics
    assert static["gold_coverage"] == 0.0 and static["tool_calls_per_question"] == 0.0
    assert agentic["gold_coverage"] == pytest.approx(1 / 3, abs=1e-4)
    assert agentic["tool_use"] == {"go_to_definition": 1}
    assert agentic["llm_calls_per_question"] == 1.25  # 2 + 1 + 1 + 1 over four questions
    assert agentic["gold_coverage_multi_hop"] is None
    assert mixed["routes"]["definition"] == 1
    report = compare_answer_runs(runs)
    assert "## Gold coverage against static" in report
    assert "| agent | +0.333" in report and "| gold_coverage |" in report
    snapshot = json.loads((runs[1] / "config.json").read_text())
    assert snapshot["agent_model_key"] == "scripted"
    assert snapshot["config"]["max_tool_calls"] == 8


@pytest.mark.parametrize("mode", ["agent", "routed"])
def test_cli_ask_shows_the_trace(
    mode: str,
    tmp_path: Path,
    sample_repo: Repository,
    home: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def build_llm(spec: str, home_: Path, json_mode: bool = False) -> CachedLLM:
        replies = (
            (tool("find_references", symbol="validate_token"), evidence_reply())
            if json_mode
            else (GOOD_REPLY,)
        )
        return CachedLLM(Script(*replies), tmp_path / f"{mode}{json_mode}.sqlite")

    monkeypatch.setattr(codeatlas.cli, "build_llm", build_llm)
    code = codeatlas.cli.main(
        ["ask", sample_repo.local_path, "How does a token eventually get checked?"]
        + ["--retriever", "bm25", "--mode", mode, "--home", str(home)]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "step 1     find_references(symbol='validate_token') -> 1 excerpt(s)" in out
    assert ("route      flow" in out) == (mode == "routed")


def test_cli_eval_router(capsys: pytest.CaptureFixture[str]) -> None:
    path = str(ROOT / "datasets" / "router_questions.jsonl")
    assert codeatlas.cli.main(["eval-router", "--questions", path]) == 0
    assert "router_questions.jsonl:" in capsys.readouterr().out
    assert codeatlas.cli.main(["eval-router"]) == 2


def test_context_factory(sample_repo: Repository, home: Path) -> None:
    built = build_answerer(
        sample_repo,
        Script(GOOD_REPLY),
        retriever=("hybrid", {}),
        home=home,
        context=lambda: RetrieverContext(home=home, embedder_factory=FakeEmbedder),
    )
    assert (
        build_agent(built, Script("x"), home=home)
        .toolbox.call("search", {"query": "validate_token"})
        .ok
    )

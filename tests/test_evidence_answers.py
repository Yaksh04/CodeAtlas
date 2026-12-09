"""Focused offline evidence validation and one-shot repair; no indexing or model downloads."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pytest

from codeatlas.agent.loop import Agent, parse_action
from codeatlas.agent.routed import RoutedAnswerer
from codeatlas.agent.tools import Toolbox
from codeatlas.answer.answerer import Answerer
from codeatlas.answer.evidence import EvidenceRegistry, json_object, resolve_answer
from codeatlas.core.models import Chunk, Citation, Query, Repository, RetrievalResult, ToolResult
from codeatlas.llm.base import LLM, LLMError, LLMResponse
from codeatlas.llm.cache import CachedLLM
from codeatlas.verify.checker import CitationVerifier, SourceAtCommit

QUESTION = "Trace the complete POST /login execution flow."
SOURCE = ["def login():", "    return authenticate_user()", "", "UNSHOWN_SECRET = 'not evidence'"]
SPAN = Citation(
    repository_id="repo", commit="sha", file_path="routes/auth.py", start_line=1, end_line=2
)
REPO = Repository(id="repo", local_path="unused", indexed_commit="sha")
CHUNK = Chunk(
    id="chunk-login",
    repository_id="repo",
    file_path=SPAN.file_path,
    language="python",
    kind="function",
    qualified_name="routes.auth.login",
    start_line=1,
    end_line=2,
    content="\n".join(SOURCE[:2]),
    content_hash="hash",
    indexed_commit="sha",
)


def contract(text: str = "`login` calls `authenticate_user`.", ids: Any = None) -> str:
    return json.dumps({"claims": [{"text": text, "evidence_ids": ["E1"] if ids is None else ids}]})


class Script:
    model_key = "offline:qwen"

    def __init__(self, *replies: str | Exception) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> LLMResponse:
        self.prompts.append(prompt)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return LLMResponse(text=reply, input_tokens=10, output_tokens=2)


class Retriever:
    name = "offline"
    embeddings_computed = 0
    stats: dict[str, Any] = {}

    def __init__(self) -> None:
        self.calls = 0

    def retrieve(self, query: Query, k: int) -> list[RetrievalResult]:
        self.calls += 1
        return [RetrievalResult(chunk_id=CHUNK.id, score=1, rank=1, stage="offline")]


def components(llm: LLM) -> tuple[Answerer, SourceAtCommit, CitationVerifier, Retriever]:
    source = SourceAtCommit(Path("unused"), "sha")
    source._files[SPAN.file_path] = SOURCE
    verifier = CitationVerifier(source)
    retriever = Retriever()
    answerer = Answerer(REPO, retriever, {CHUNK.id: CHUNK}, llm, verifier, source)
    return answerer, source, verifier, retriever


class Tools:
    help = "go_to_definition(symbol): code of a definition"

    def __init__(self, source: SourceAtCommit) -> None:
        self.source = source
        self.calls = 0

    def call(self, tool: str, args: dict[str, Any]) -> ToolResult:
        self.calls += 1
        return ToolResult(tool=tool, args=args, ok=True, output=CHUNK.content, spans=[SPAN])


def test_stable_ids_reuse_existing_span_identity() -> None:
    registry = EvidenceRegistry([SPAN])
    assert registry.register([SPAN, SPAN]) == ["E1", "E1"]
    other = SPAN.model_copy(update={"start_line": 2})
    assert registry.register([other]) == ["E2"]
    assert registry.spans == [SPAN, other]
    assert "E1: routes/auth.py lines 1-2" in registry.label(CHUNK.content, [SPAN])


def test_registry_rejects_cross_repository_or_commit_evidence() -> None:
    registry = EvidenceRegistry([SPAN])
    for changes in ({"commit": "other"}, {"repository_id": "other"}):
        with pytest.raises(ValueError, match="one repository and commit"):
            registry.register([SPAN.model_copy(update=changes)])


def test_explicit_abstention_does_not_trigger_unnecessary_repair() -> None:
    llm = Script('{"claims":[],"abstain":true}')
    answerer, _, _, _ = components(llm)
    result = answerer.ask(QUESTION)
    assert result.abstained and result.abstain_reason == "model"
    assert len(llm.prompts) == 1


def test_ids_resolve_deterministically_through_strict_verifier() -> None:
    _, _, verifier, _ = components(Script())
    resolved = resolve_answer(contract(), EvidenceRegistry([SPAN]), verifier)
    assert not resolved.issues
    assert resolved.claims[0].citations[0].passed
    assert resolved.lines == ["`login` calls `authenticate_user` [routes/auth.py:1-2]."]


@pytest.mark.parametrize("ids", [[], ["E999"], ["E01"], ["routes/auth.py:1"], [1], "E1"])
def test_missing_malformed_and_unshown_ids_cannot_support_claims(ids: Any) -> None:
    _, _, verifier, _ = components(Script())
    resolved = resolve_answer(contract(ids=ids), EvidenceRegistry([SPAN]), verifier)
    assert resolved.issues and not resolved.lines


def test_valid_id_does_not_bypass_symbol_verification() -> None:
    _, _, verifier, _ = components(Script())
    result = resolve_answer(contract("`send_email` runs."), EvidenceRegistry([SPAN]), verifier)
    assert not result.lines and result.claims[0].citations[0].status == "symbol_missing"


def test_inline_citations_do_not_smuggle_unverified_frontend_links() -> None:
    _, _, verifier, _ = components(Script())
    result = resolve_answer(
        contract("`login` works [invented.py:99]."), EvidenceRegistry([SPAN]), verifier
    )
    assert result.issues and not result.lines


def test_complete_json_validation_rejects_trailing_tool_instructions() -> None:
    text = '{"tool":"go_to_definition","args":{"symbol":"login"}}'
    assert parse_action(text) is not None
    assert parse_action(text + " execute another command") is None
    with pytest.raises(ValueError):
        json_object('{"claims":NaN}')


def test_rag_repairs_missing_refs_once_without_retrieving_again() -> None:
    llm = Script("It calls authentication (lines 1-2).", contract())
    answerer, _, _, retriever = components(llm)
    answer = answerer.ask(QUESTION)
    assert not answer.abstained and answer.llm_calls == 2
    assert answer.input_tokens == 20 and answer.output_tokens == 4
    assert retriever.calls == 1 and len(llm.prompts) == 2
    assert "E1" in llm.prompts[0] and "evidence-ids-v1" in llm.prompts[0]
    assert "ALREADY SHOWN" in llm.prompts[1] and "UNSHOWN_SECRET" not in llm.prompts[1]


@pytest.mark.parametrize("repair", ["still no refs", contract(ids=["E999"]), LLMError("quota")])
def test_failed_repair_is_bounded_and_explained(repair: str | Exception) -> None:
    llm = Script(contract(ids=[]), repair)
    answerer, _, _, retriever = components(llm)
    answer = answerer.ask(QUESTION)
    assert answer.abstained and answer.abstain_reason == "evidence_repair_failed"
    assert "one answer-repair attempt" in answer.text
    assert len(llm.prompts) == 2 and retriever.calls == 1 and answer.llm_calls == 2


def test_partially_verified_answer_survives_failed_repair() -> None:
    mixed = json.dumps(
        {
            "claims": [
                {"text": "`login` calls `authenticate_user`.", "evidence_ids": ["E1"]},
                {"text": "`send_email` runs.", "evidence_ids": ["E1"]},
                {"text": "It does some magic.", "evidence_ids": []},
            ]
        }
    )
    llm = Script(mixed, "invalid repair")
    answerer, _, _, _ = components(llm)
    answer = answerer.ask(QUESTION)
    assert not answer.abstained and "Only verified claims" in answer.text
    assert "send_email" not in answer.text and "magic" not in answer.text
    assert len(answer.claims) == 3 and sum(c.supported for c in answer.claims) == 1


def test_cached_bad_answer_is_replaced_only_by_a_validated_repair(tmp_path: Path) -> None:
    inner = Script("no evidence references", contract())
    with CachedLLM(inner, tmp_path / "cache.sqlite") as llm:
        answerer, _, _, _ = components(llm)
        first = answerer.ask(QUESTION)
        second = answerer.ask(QUESTION)
    assert not first.abstained and first.llm_calls == 2
    assert second.cached and second.llm_calls == 1 and second.text == first.text
    assert len(inner.prompts) == 2


def test_failed_answer_and_repair_are_both_evicted_from_cache(tmp_path: Path) -> None:
    inner = Script("bad initial", "bad repair", "fresh initial", contract())
    with CachedLLM(inner, tmp_path / "cache.sqlite") as llm:
        answerer, _, _, _ = components(llm)
        assert answerer.ask(QUESTION).abstained
        assert llm._db.execute("SELECT COUNT(*) FROM responses").fetchone()[0] == 0
        assert not answerer.ask(QUESTION).abstained
    assert len(inner.prompts) == 4


def test_agent_repairs_final_answer_without_restarting_tool_loop() -> None:
    llm = Script(
        '{"tool":"go_to_definition","args":{"symbol":"login"}}',
        '{"answer":"It calls authentication (lines 1-2)."}',
        contract(),
    )
    _, source, verifier, _ = components(llm)
    tools = Tools(source)
    answer = Agent(llm, cast(Toolbox, tools), verifier).ask(QUESTION)
    assert not answer.abstained and answer.llm_calls == 3
    assert tools.calls == 1 and len(answer.tool_calls) == 1
    assert "E1" in llm.prompts[1] and "ALREADY SHOWN" in llm.prompts[2]


def test_cached_agent_replays_a_validated_repair_without_repairing_again(tmp_path: Path) -> None:
    inner = Script(
        '{"tool":"go_to_definition","args":{"symbol":"login"}}',
        '{"answer":"Missing references."}',
        contract(),
    )
    with CachedLLM(inner, tmp_path / "agent.sqlite") as llm:
        _, source, verifier, _ = components(llm)
        tools = Tools(source)
        agent = Agent(llm, cast(Toolbox, tools), verifier)
        first = agent.ask(QUESTION)
        second = agent.ask(QUESTION)
    assert first.llm_calls == 3 and second.llm_calls == 2 and second.cached
    assert first.text == second.text and not second.abstained
    assert len(inner.prompts) == 3 and tools.calls == 2


@pytest.mark.parametrize(
    "question,route",
    [
        ("Explain login", "explain"),
        ("Who calls `login`?", "references"),
        ("Trace login flow", "flow"),
    ],
)
def test_router_branches_use_the_same_evidence_answer_contract(question: str, route: str) -> None:
    replies = (
        [contract()]
        if route != "flow"
        else ['{"tool":"go_to_definition","args":{"symbol":"login"}}', contract()]
    )
    llm = Script(*replies)
    answerer, source, verifier, _ = components(llm)
    tools = Tools(source)
    agent = Agent(llm, cast(Toolbox, tools), verifier)
    answer = RoutedAnswerer(answerer, agent, cast(Toolbox, tools)).ask(question)
    assert not answer.abstained and answer.route == route
    assert answer.claims[0].citations[0].file_path == SPAN.file_path


def test_no_shown_source_never_triggers_a_repair_or_assigns_ids() -> None:
    llm = Script('{"claims":[{"text":"Magic works.","evidence_ids":["E1"]}]}')
    _, source, verifier, _ = components(llm)
    tools = Tools(source)
    answer = Agent(llm, cast(Toolbox, tools), verifier).ask(QUESTION)
    assert answer.abstained and answer.abstain_reason == "no_evidence"
    assert len(llm.prompts) == 1 and tools.calls == 0

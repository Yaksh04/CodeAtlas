"""The answering pipeline, the answer evaluation and the CLI, with a scripted model."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest
import yaml

import codeatlas.cli
from codeatlas.answer.answerer import ABSTAIN_MESSAGE, Answerer
from codeatlas.answer.build import build_answerer
from codeatlas.core.models import CitationStatus, Repository
from codeatlas.eval.answers import (
    AnswerEvalConfig,
    answer_metrics,
    compare_answer_runs,
    run_answer_eval,
)
from codeatlas.llm.base import LLMError, LLMResponse
from codeatlas.llm.cache import CachedLLM
from codeatlas.retrieve.factory import RetrieverContext

from .fakes import FakeEmbedder, evidence_reply
from .test_eval_runner import write_dataset


class ScriptedLLM:
    model_key = "scripted"

    def __init__(self, reply: str | Callable[[str], str]) -> None:
        self.reply = reply
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> LLMResponse:
        self.prompts.append(prompt)
        text = self.reply(prompt) if callable(self.reply) else self.reply
        return LLMResponse(text=text, input_tokens=100, output_tokens=10)


def answerer(repo: Repository, home: Path, reply: str, **kwargs: object) -> Answerer:
    return build_answerer(
        repo,
        ScriptedLLM(reply),
        retriever=("bm25", {}),
        home=home,
        **kwargs,  # type: ignore[arg-type]
    )


GOOD = "`validate_token` checks the token shape [pkg/auth.py:4-6]."
GOOD_REPLY = evidence_reply(("`validate_token` checks the token shape.", ["E1"]))


def test_prompt_shows_numbered_committed_lines(sample_repo: Repository, home: Path) -> None:
    a = answerer(sample_repo, home, GOOD_REPLY, k=2)
    a.ask("validate_token")
    (prompt,) = a.llm.prompts  # type: ignore[attr-defined]
    assert "=== pkg/auth.py lines 4-6 (pkg.auth.validate_token)" in prompt
    assert '4| def validate_token(token: str) -> bool:\n5|     """Check' in prompt
    assert "Question: validate_token" in prompt and '"abstain": true' in prompt
    assert "E1: pkg/auth.py lines 4-6" in prompt


def test_good_answer_renders_source_links(sample_repo: Repository, home: Path) -> None:
    answer = answerer(sample_repo, home, GOOD_REPLY).ask("validate_token")
    assert not answer.abstained and answer.text == GOOD
    (claim,) = answer.claims
    assert claim.supported and claim.citations[0].status is CitationStatus.VERIFIED
    assert answer.evidence and answer.retrieval and answer.input_tokens == 100


def test_bad_evidence_and_unsupported_claims_are_withheld(
    sample_repo: Repository, home: Path
) -> None:
    reply = evidence_reply(
        ("`validate_token` checks the shape.", ["E1", "E99"]),
        ("It then calls `send_email`.", ["E1"]),
        ("`PhantomClass` stores the result.", []),
        ("That is all.", []),
    )
    answer = answerer(sample_repo, home, reply).ask("validate_token")
    assert answer.text.startswith("`validate_token` checks the shape [pkg/auth.py:4-6].")
    assert "one answer-repair attempt did not fully resolve" in answer.text
    assert all(s not in answer.text for s in ("send_email", "PhantomClass", "That is all"))
    assert answer.raw_text == reply and not answer.abstained
    assert answer.llm_calls == 2
    statuses = [c.status for claim in answer.claims for c in claim.citations]
    assert statuses == [CitationStatus.VERIFIED, CitationStatus.SYMBOL_MISSING]
    assert [c.supported for c in answer.claims] == [True, False, False, False]


def test_answer_with_nothing_verifiable_becomes_an_abstention(
    sample_repo: Repository, home: Path
) -> None:
    reply = evidence_reply(("`sign_with_rsa` uses RSA keys.", ["E1"]))
    answer = answerer(sample_repo, home, reply).ask("validate_token")
    assert answer.abstained and answer.abstain_reason == "evidence_repair_failed"
    assert "No verified answer" in answer.text and "RSA" not in answer.text
    assert "RSA" in answer.raw_text


def test_uncited_prose_is_never_shown(sample_repo: Repository, home: Path) -> None:
    answer = answerer(sample_repo, home, "Trust me, it works.").ask("validate_token")
    assert answer.abstained and answer.abstain_reason == "evidence_repair_failed"
    assert "Trust me" not in answer.text


@pytest.mark.parametrize(
    "reply", [evidence_reply(), "INSUFFICIENT_EVIDENCE", "`INSUFFICIENT_EVIDENCE`."]
)
def test_model_abstention(sample_repo: Repository, home: Path, reply: str) -> None:
    answer = answerer(sample_repo, home, reply).ask("validate_token")
    assert answer.abstained and answer.abstain_reason == "model" and answer.claims == []
    assert answer.text == ABSTAIN_MESSAGE


def test_nothing_retrieved_abstains_without_calling_the_model(
    sample_repo: Repository, home: Path
) -> None:
    a = answerer(sample_repo, home, GOOD_REPLY)
    answer = a.ask("zzzz qqqq")
    assert answer.abstain_reason == "no_evidence" and a.llm.prompts == []  # type: ignore[attr-defined]


def test_evidence_budget_limits_and_truncates(sample_repo: Repository, home: Path) -> None:
    small = answerer(sample_repo, home, evidence_reply(), max_evidence_chars=500, k=8)
    answer = small.ask("token database user record shape")
    prompt = small.llm.prompts[0]  # type: ignore[attr-defined]
    assert 0 < len(answer.evidence) < len(answer.retrieval)
    assert prompt.count("=== ") == len(answer.evidence)

    tiny = answerer(sample_repo, home, evidence_reply(), max_evidence_chars=60, k=1)
    only = tiny.ask("validate_token").evidence[0]
    assert only.end_line < 6  # one oversized chunk is cut, and the record says so


def test_no_retrieval_shows_no_code_but_still_verifies(sample_repo: Repository, home: Path) -> None:
    a = build_answerer(sample_repo, ScriptedLLM(GOOD), retriever=None, home=home)
    answer = a.ask_without_retrieval("validate_token")
    assert "===" not in a.llm.prompts[0]  # type: ignore[attr-defined]
    assert not answer.abstained and answer.evidence == [] and answer.retrieval == []


# ------------------------------------------------------------------ evaluation


def reply_by_question(prompt: str) -> str:
    question = prompt.rsplit("Question: ", 1)[1]
    if "validate_token" in question:
        return GOOD_REPLY
    if "primary key" in question:
        return evidence_reply(("`missing_user_lookup` resolves the user.", ["E1"]))
    return evidence_reply()


def eval_config(tmp: Path, repo: Repository, name: str, mode: str = "rag") -> Path:
    data = {
        "name": name,
        "repo": repo.local_path,
        "rev": repo.indexed_commit,
        "mode": mode,
        "llm": "scripted",
        "dataset": "data.jsonl",
    }
    if mode == "rag":
        data["retriever"] = {"type": "hybrid"}
    path = tmp / f"{name}.yaml"
    path.write_text(yaml.safe_dump(data))
    write_dataset(tmp / "data.jsonl", repo.indexed_commit)
    return path


def run(tmp: Path, path: Path, home: Path, llm: object) -> Path:
    cfg, base = AnswerEvalConfig.load(path)
    return run_answer_eval(
        cfg,
        base,
        home=home,
        results_root=tmp / "results",
        llm=llm,  # type: ignore[arg-type]
        embedder_factory=FakeEmbedder,
    )


def test_answer_eval_metrics(tmp_path: Path, sample_repo: Repository, home: Path) -> None:
    out = run(
        tmp_path,
        eval_config(tmp_path, sample_repo, "rag"),
        home,
        ScriptedLLM(reply_by_question),
    )
    m = json.loads((out / "metrics.json").read_text())
    # q1 good, q2 unsupported claim, q3 model abstains, q4 unanswerable and abstains
    assert (m["questions"], m["answerable"], m["unanswerable"]) == (4, 3, 1)
    assert m["citations"] == 2 and m["citation_validity"] == 0.5
    assert m["citations_by_status"]["symbol_missing"] == 1
    assert m["answered_answerable"] == pytest.approx(1 / 3, abs=1e-4)
    assert m["abstained_unanswerable"] == 1.0 and m["abstention_accuracy"] == 0.5
    assert m["abstain_reasons"] == {"evidence_repair_failed": 1, "model": 2}
    assert m["cited_gold"] == pytest.approx(1 / 3, abs=1e-4)
    assert m["evidence_has_gold"] == 1.0 and m["complete"] and m["errors"] == 0
    assert m["usage"]["input_tokens"] == 500

    snapshot = json.loads((out / "config.json").read_text())
    assert snapshot["model_key"] == "scripted" and snapshot["prompt_version"]
    assert len((out / "answers.jsonl").read_text().splitlines()) == 4
    assert "Wrong answer-or-refuse decisions: 2" in (out / "report.md").read_text()


def test_answer_eval_reruns_from_cache_identically(
    tmp_path: Path, sample_repo: Repository, home: Path
) -> None:
    path = eval_config(tmp_path, sample_repo, "rag")
    inner = ScriptedLLM(
        lambda prompt: GOOD_REPLY if "Where is validate_token" in prompt else evidence_reply()
    )
    with CachedLLM(inner, tmp_path / "llm.sqlite") as llm:
        first, second = run(tmp_path, path, home, llm), run(tmp_path, path, home, llm)
    assert len(inner.prompts) == 4  # the second run asked nothing
    assert (first / "config.json").read_text() == (second / "config.json").read_text()
    usage = json.loads((second / "metrics.json").read_text())["usage"]
    assert usage["cached_responses"] == 4 and usage["median_live_latency_ms"] is None


def test_comparison_of_rag_and_no_retrieval(
    tmp_path: Path, sample_repo: Repository, home: Path
) -> None:
    def reply(prompt: str) -> str:
        if "Answer contract:" in prompt:
            return reply_by_question(prompt)
        return GOOD if "Where is validate_token" in prompt else "INSUFFICIENT_EVIDENCE"

    llm = ScriptedLLM(reply)
    rag = run(tmp_path, eval_config(tmp_path, sample_repo, "rag"), home, llm)
    control = run(tmp_path, eval_config(tmp_path, sample_repo, "ctl", "no_retrieval"), home, llm)
    report = compare_answer_runs([rag, control])
    assert "| metric | rag | ctl |" in report
    assert "| evidence_has_gold | 1.000 | - |" in report


def test_repeated_errors_stop_the_run_and_mark_it_incomplete(
    tmp_path: Path, sample_repo: Repository, home: Path
) -> None:
    def fail(prompt: str) -> str:
        raise LLMError("quota")

    llm = ScriptedLLM(fail)
    out = run(tmp_path, eval_config(tmp_path, sample_repo, "rag"), home, llm)
    m = json.loads((out / "metrics.json").read_text())
    assert m["errors"] == 3 and not m["complete"] and len(llm.prompts) == 3
    assert m["citation_validity"] is None
    assert "INCOMPLETE" in (out / "report.md").read_text()
    assert len(json.loads((out / "errors.json").read_text())) == 3


def test_config_requires_retriever_exactly_for_rag(tmp_path: Path) -> None:
    base = {"name": "n", "repo": "r", "rev": "v", "llm": "x", "dataset": "d"}
    for extra in ({"mode": "rag"}, {"mode": "no_retrieval", "retriever": {"type": "bm25"}}):
        with pytest.raises(ValueError):
            AnswerEvalConfig.model_validate({**base, **extra})


def test_metrics_on_no_rows() -> None:
    m = answer_metrics([], "rag")
    assert m["citation_validity"] is None and m["abstention_accuracy"] is None


# ------------------------------------------------------------------ command line


def test_cli_ask_prints_checked_answer_and_writes_trace(
    tmp_path: Path,
    sample_repo: Repository,
    home: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    reply = evidence_reply(
        ("`validate_token` checks the shape.", ["E1"]),
        ("`send_email` sends mail.", ["E1"]),
    )
    monkeypatch.setattr(
        codeatlas.cli,
        "build_llm",
        lambda spec, home: CachedLLM(ScriptedLLM(reply), tmp_path / "llm.sqlite"),
    )
    trace = tmp_path / "trace.json"
    code = codeatlas.cli.main(
        ["ask", sample_repo.local_path, "validate_token", "--retriever", "bm25"]
        + ["--home", str(home), "--trace", str(trace)]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "checks the shape [pkg/auth.py:4-6]." in out
    assert "1 of 2 passed" in out and "rejected pkg/auth.py:4-6  symbol_missing" in out
    assert json.loads(trace.read_text(encoding="utf-8"))["claims"]


def test_cli_ask_without_a_key_explains_what_to_do(
    sample_repo: Repository,
    home: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    code = codeatlas.cli.main(["ask", sample_repo.local_path, "q", "--home", str(home)])
    assert code == 2 and "GEMINI_API_KEY" in capsys.readouterr().err


def test_cli_graph(sample_repo: Repository, home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = ["graph", sample_repo.local_path, "validate_token", "--home", str(home)]
    assert codeatlas.cli.main(args) == 0
    out = capsys.readouterr().out
    assert "function pkg.auth.validate_token" in out
    assert "resolved   pkg.auth.HTTPAuthMiddleware.process_request" in out
    assert (
        codeatlas.cli.main(["graph", sample_repo.local_path, "nothing", "--home", str(home)]) == 1
    )


def test_context_factory_is_used_for_dense(sample_repo: Repository, home: Path) -> None:
    built = build_answerer(
        sample_repo,
        ScriptedLLM(GOOD_REPLY),
        retriever=("hybrid", {}),
        home=home,
        context=lambda: RetrieverContext(home=home, embedder_factory=FakeEmbedder),
    )
    assert built.retriever.stats["dense"]["embedding_model"].startswith("fake:")

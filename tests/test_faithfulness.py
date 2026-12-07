"""The faithfulness judge with a scripted model on a real throwaway repository."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import codeatlas.cli
from codeatlas.core.models import Repository
from codeatlas.eval.faithfulness import (
    agreement,
    judge_prompt,
    parse_labels,
    run_faithfulness,
    statements,
    write_sample,
)
from codeatlas.llm.base import LLMResponse
from codeatlas.llm.cache import CachedLLM
from codeatlas.verify.checker import SourceAtCommit

TEXT = (
    "`validate_token` checks the token shape [pkg/auth.py:4-6]. It is fast. "
    "Users are looked up by id [pkg/auth.py:9-11]. Nothing here [unverified]."
)


class Judge:
    model_key = "judge"

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> LLMResponse:
        self.prompts.append(prompt)
        return LLMResponse(text=self.reply, input_tokens=1, output_tokens=1)


@pytest.fixture
def source(sample_repo: Repository) -> SourceAtCommit:
    return SourceAtCommit(Path(sample_repo.local_path), sample_repo.indexed_commit)


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    folder = tmp_path / "answers" / "sys" / "1"
    folder.mkdir(parents=True)
    rows = [
        {"id": "q1", "abstained": False, "text": TEXT},
        {"id": "q2", "abstained": True, "text": "I could not verify an answer."},
        {"id": "q3", "abstained": False, "text": "No citation at all."},
        {"id": "q4", "abstained": False, "text": "Same check again [pkg/auth.py:4-6]."},
    ]
    (folder / "answers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return folder


def test_only_cited_sentences_are_judged_with_their_lines(source: SourceAtCommit) -> None:
    found = statements({"id": "q1", "abstained": False, "text": TEXT}, source)
    assert [(s.number, s.sentence.split()[0]) for s in found] == [
        (1, "`validate_token`"),
        (2, "Users"),
    ]
    assert "4| def validate_token" in found[0].code and "lines 4-6" in found[0].code
    assert "9|" in found[1].code and "4|" not in found[1].code
    prompt = judge_prompt(found)
    assert "Statement 2: Users are looked up" in prompt and "JSON:" in prompt
    assert statements({"id": "x", "abstained": True, "text": TEXT}, source) == []


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ('{"labels": {"1": "supported", "2": "partly"}}', {1: "supported", 2: "partly"}),
        ('```json\n{"labels": {"2": "unsupported"}}\n```', {2: "unsupported"}),
        ('{"labels": {"1": "yes", "9": "supported"}}', {}),
        ('{"labels": ["supported"]}', {}),
        ("no", {}),
        ('{"other": 1}', {}),
    ],
)
def test_parse_labels(reply: str, expected: dict[int, str]) -> None:
    assert parse_labels(reply, 2) == expected


def test_run_sample_and_agreement(source: SourceAtCommit, run_dir: Path, tmp_path: Path) -> None:
    judge = Judge('{"labels": {"1": "supported", "2": "partly"}}')
    out = run_faithfulness(run_dir, source, judge, results_root=tmp_path / "r")
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["statements"] == 3 and metrics["judged"] == 3 and len(judge.prompts) == 2
    assert metrics["share"] == {"supported": 0.6667, "partly": 0.3333, "unsupported": 0.0}
    assert metrics["answers_fully_supported"] == 0.5
    assert out.parent.name == "faithfulness-sys"

    sheet = write_sample(out, size=10)
    rows = [json.loads(line) for line in sheet.read_text().splitlines()]
    assert len(rows) == 3 and all("judge" not in r and r["human"] == "" for r in rows)
    with pytest.raises(ValueError, match="someone's labels"):
        write_sample(out)
    assert agreement(out) == {"labelled": 0}

    for row in rows:  # the person agrees except on one, where they are stricter
        row["human"] = (
            "partly" if row["question_id"] == "q1" and row["number"] == 2 else "supported"
        )
    next(r for r in rows if r["question_id"] == "q4")["human"] = "unsupported"
    sheet.write_text("".join(json.dumps(r) + "\n" for r in rows))
    result = agreement(out)
    assert result["labelled"] == 3 and result["agreement"] == 0.6667
    assert result["judge_more_generous"] == 1 and result["judge_stricter"] == 0
    assert result["kappa"] == pytest.approx(0.5, abs=1e-4)

    rows[0]["human"] = "maybe"
    sheet.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="unknown human labels"):
        agreement(out)


def test_unusable_reply_is_counted_not_guessed(
    source: SourceAtCommit, run_dir: Path, tmp_path: Path
) -> None:
    out = run_faithfulness(run_dir, source, Judge("sorry"), results_root=tmp_path / "r")
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["unjudged"] == 3 and metrics["share"]["supported"] is None
    assert metrics["answers_fully_supported"] is None


def test_cli(
    sample_repo: Repository,
    run_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def build_llm(spec: str, home: Path | None = None, json_mode: bool = False) -> CachedLLM:
        assert json_mode
        reply = '{"labels": {"1": "supported", "2": "supported"}}'
        return CachedLLM(Judge(reply), tmp_path / "judge.sqlite")

    monkeypatch.setattr(codeatlas.cli, "build_llm", build_llm)
    base = ["eval-faithfulness", "--home", str(tmp_path / "home")]
    code = codeatlas.cli.main(
        [*base, "--answers", str(run_dir), "--repo", sample_repo.local_path]
        + [
            "--rev",
            sample_repo.indexed_commit,
            "--results-dir",
            str(tmp_path / "r"),
            "--sample",
            "5",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0 and '"supported": 1.0' in out and "human_sample.jsonl" in out
    judged = next((tmp_path / "r" / "faithfulness-sys").iterdir())
    assert codeatlas.cli.main([*base, "--agreement", str(judged)]) == 0
    assert '"labelled": 0' in capsys.readouterr().out
    assert codeatlas.cli.main(base) == 2

"""The judge's negative control, with a stand-in judge."""

from __future__ import annotations

import json
from pathlib import Path

from codeatlas.eval.judge_control import BATCH, mismatched, run_control
from codeatlas.llm.base import LLMResponse


def rows(count: int) -> list[dict[str, object]]:
    return [
        {
            "question_id": f"q{i}",
            "number": 1,
            "sentence": f"Sentence {i}.",
            "code": f"--- file{i % 3}.py lines 1-2\n1| x\n2| y",
        }
        for i in range(count)
    ]


class Judge:
    model_key = "stand-in"

    def __init__(self) -> None:
        self.calls = 0

    def generate(self, prompt: str) -> LLMResponse:
        self.calls += 1
        count = prompt.count("\nCited lines:\n")
        labels = {str(n): "unsupported" for n in range(1, count + 1)}
        labels["1"] = "partly"
        return LLMResponse(text=json.dumps({"labels": labels}))


def test_no_sentence_keeps_its_own_file() -> None:
    source = rows(15)
    pairs = mismatched(source, size=10, seed=3)
    assert len(pairs) == 10 and pairs == mismatched(source, size=10, seed=3)
    assert [p.number for p in pairs] == [*range(1, BATCH + 1), 1, 2, 3, 4]
    for pair in pairs:
        number = int(pair.question_id[1:])
        assert f"file{number % 3}.py" not in pair.code
    one_file = [{**r, "code": "--- only.py lines 1-1\n1| x"} for r in source]
    assert mismatched(one_file) == []


def test_run_control(tmp_path: Path) -> None:
    (tmp_path / "judged.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows(15)))
    judge = Judge()
    result = run_control(tmp_path, judge, size=12)
    assert judge.calls == 2 and result["pairs"] == result["judged"] == 12
    assert result["share"] == {"supported": 0.0, "partly": 0.1667, "unsupported": 0.8333}
    assert json.loads((tmp_path / "control.json").read_text()) == result

"""Can the faithfulness judge say no? A control with evidence that is plainly wrong.

Each sentence is shown with the code cited by **another** sentence that cites a different file,
so the right label is almost always ``unsupported``. A judge that accepts such pairs cannot be
trusted on harder ones. Passing says nothing about subtle errors: only a person's labels do.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from codeatlas.eval.faithfulness import (
    JUDGE_PROMPT_VERSION,
    LABELS,
    Statement,
    judge_prompt,
    parse_labels,
)
from codeatlas.llm.base import LLM

BATCH = 6  # statements per judge call, about as many as one answer holds

_HEADER = re.compile(r"^--- (.+) lines \d+-\d+$", re.MULTILINE)


def _files(code: str) -> set[str]:
    return set(_HEADER.findall(code))


def mismatched(rows: Sequence[Mapping[str, Any]], size: int = 60, seed: int = 0) -> list[Statement]:
    """Up to ``size`` sentences, each with the code of a sentence citing none of its files.
    Numbers restart in every batch, as the judge prompt expects."""
    rng = random.Random(seed)
    pairs: list[Statement] = []
    for row in rng.sample(list(rows), len(rows)):
        if len(pairs) == size:
            break
        own = _files(str(row["code"]))
        others = [r for r in rows if not own & _files(str(r["code"]))]
        if others:
            pairs.append(
                Statement(
                    question_id=str(row["question_id"]),
                    number=len(pairs) % BATCH + 1,
                    sentence=str(row["sentence"]),
                    code=str(rng.choice(others)["code"]),
                )
            )
    return pairs


def run_control(judged_dir: Path, judge: LLM, size: int = 60, seed: int = 0) -> dict[str, Any]:
    """Judge mismatched pairs made from ``judged.jsonl``; writes ``control.json``."""
    lines = (judged_dir / "judged.jsonl").read_text(encoding="utf-8").splitlines()
    pairs = mismatched([json.loads(line) for line in lines if line.strip()], size, seed)
    labels: list[str] = []
    for start in range(0, len(pairs), BATCH):
        batch = pairs[start : start + BATCH]
        reply = parse_labels(judge.generate(judge_prompt(batch)).text, len(batch))
        labels += reply.values()
    result: dict[str, Any] = {
        "pairs": len(pairs),
        "judged": len(labels),
        "share": {
            label: round(labels.count(label) / len(labels), 4) if labels else None
            for label in LABELS
        },
        "judge_model": judge.model_key,
        "judge_prompt_version": JUDGE_PROMPT_VERSION,
        "seed": seed,
    }
    (judged_dir / "control.json").write_text(json.dumps(result, indent=2, sort_keys=True))
    return result

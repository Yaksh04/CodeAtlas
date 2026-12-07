"""Sheets for the team to check what a model wrote or judged: question answers, graph edge labels
and the faithfulness sample.

A sheet is a Markdown file. For each item it shows the code and some boxes; the reviewer puts an
``x`` in one. Edge and faithfulness sheets hide the existing label so it cannot steer the
reviewer. ``read_sheet`` reads the marks. Nothing here changes a dataset: corrections go through
a reviewed pull request.
"""

from __future__ import annotations

import random
import re
from collections.abc import Collection, Mapping, Sequence
from typing import Any

from codeatlas.core.models import GraphNode
from codeatlas.eval.dataset import Dataset
from codeatlas.eval.edges import EdgeLabel
from codeatlas.eval.faithfulness import LABELS
from codeatlas.verify.checker import SourceAtCommit

MAX_LINES = 40  # of each piece of code shown
VERDICTS = ("right", "wrong")

_ITEM = re.compile(r"^## (\S+)", re.MULTILINE)
_BOX = re.compile(
    rf"^- \[([ xX])\] ({'|'.join((*VERDICTS, *LABELS))})\b",
    re.MULTILINE,
)


def _code(source: SourceAtCommit, path: str, start: int, end: int) -> str:
    lines = source.lines(path) or []
    shown = min(end, len(lines), start + MAX_LINES - 1)
    body = "\n".join(f"{i:>5}  {lines[i - 1]}" for i in range(start, shown + 1))
    more = f"\n       ... to line {end}" if shown < end else ""
    return f"`{path}` lines {start}-{end}\n\n````\n{body}{more}\n````"


def spot_check(total: int, count: int, seed: int = 0) -> set[int]:
    """Positions (from 0) of a random subset of ``count`` of ``total`` items, the same for the
    same seed. A short review that says "N of M, chosen at random" is honest; the first N are
    not a random sample."""
    return set(random.Random(seed).sample(range(total), min(count, total)))


def _boxes(right: str, wrong: str) -> str:
    return f"- [ ] right: {right}\n- [ ] wrong: {wrong}\n\nNote:\n"


def question_sheet(
    dataset: Dataset, source: SourceAtCommit, only: Collection[str] | None = None
) -> str:
    out = [
        f"# Question review: {dataset.meta.repo} at {dataset.meta.commit[:12]}",
        "",
        *(
            [
                f"Spot check: {len(only)} of {len(dataset.questions)} questions, chosen at random.",
                "",
            ]
            if only is not None
            else []
        ),
        "For each question put an x in one box. **Answerable:** is the question clear, and is "
        "the code shown a correct and complete answer? **Unanswerable:** is it true that the "
        "repository does not answer it?",
        "",
    ]
    for q in dataset.questions:
        if only is not None and q.id not in only:
            continue
        kind = "answerable" if q.answerable else "unanswerable"
        out += [f"## {q.id} ({q.category.value}, {kind})", "", f"**{q.question}**", ""]
        for span in q.gold_spans:
            out += [_code(source, span.file_path, span.start_line, span.end_line), ""]
        if q.answerable:
            out.append(_boxes("this answers it", "bad question, or wrong or missing code"))
        else:
            out.append(_boxes("the repository does not answer this", "it does answer it"))
    return "\n".join(out)


def edge_sheet(
    labels: Sequence[EdgeLabel],
    nodes: dict[str, GraphNode],
    source: SourceAtCommit,
    only: Collection[int] | None = None,
) -> str:
    """``only`` holds item numbers (from 1); numbers stay those of the full list."""
    out = [
        "# Graph edge review",
        "",
        *(
            [f"Spot check: {len(only)} of {len(labels)} edges, chosen at random.", ""]
            if only is not None
            else []
        ),
        "For each item: can the call (or base class) on the marked line really refer to the "
        "definition shown under it when the program runs? Put an x in one box.",
        "",
    ]
    for number, label in enumerate(labels, start=1):
        if only is not None and number not in only:
            continue
        caller, target = nodes.get(label.src), nodes.get(label.dst)
        if caller is None or target is None:
            continue
        out += [
            f"## e{number:03d} ({label.stratum})",
            "",
            f"In `{caller.qualified_name}`, line **{label.line}**:",
            "",
            _code(source, caller.file_path, max(1, label.line - 3), label.line + 3),
            "",
            f"Target: `{target.qualified_name}`",
            "",
            _code(
                source,
                target.file_path,
                target.start_line,
                min(target.end_line, target.start_line + 11),
            ),
            "",
            _boxes("it can be this target", "it cannot"),
        ]
    return "\n".join(out)


def label_sheet(sample: Sequence[Mapping[str, Any]]) -> str:
    """The faithfulness sample as a sheet. It holds no label of the judge's."""
    meanings = {
        "supported": "the lines show everything the sentence says",
        "partly": "they show some of it; the rest cannot be seen in them",
        "unsupported": "they do not show it, or they show something different",
    }
    out = [
        "# Faithfulness labels",
        "",
        "For each sentence put an x in one box. Judge **only from the lines shown under it**, not "
        "from what you know about the project.",
        "",
    ]
    for number, row in enumerate(sample, start=1):
        out += [
            f"## s{number:03d} (question {row['question_id']})",
            "",
            "> " + " ".join(str(row["sentence"]).split()),
            "",
            f"````\n{row['code']}\n````",
            "",
            *(f"- [ ] {label}: {meanings[label]}" for label in LABELS),
            "",
            "Note:",
            "",
        ]
    return "\n".join(out)


def read_sheet(text: str) -> dict[str, str]:
    """``{item: mark}``: the word of the ticked box, ``unmarked`` or ``both``."""
    starts = list(_ITEM.finditer(text))
    found: dict[str, str] = {}
    for index, item in enumerate(starts):
        end = starts[index + 1].start() if index + 1 < len(starts) else len(text)
        marked = [word for box, word in _BOX.findall(text[item.end() : end]) if box != " "]
        found[item[1]] = "unmarked" if not marked else "both" if len(set(marked)) > 1 else marked[0]
    return found


def fill_labels(
    marks: Mapping[str, str], sample: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """The sample with ``human`` taken from a filled-in sheet. An item without exactly one mark
    keeps what it had."""
    if sorted(marks) != [f"s{n:03d}" for n in range(1, len(sample) + 1)]:
        raise ValueError("this sheet was not made from this sample")
    rows = []
    for number, row in enumerate(sample, start=1):
        mark = marks[f"s{number:03d}"]
        rows.append({**row, "human": mark} if mark in LABELS else dict(row))
    return rows


def summarise(marks: dict[str, str], labels: Sequence[EdgeLabel] | None = None) -> dict[str, Any]:
    """Counts, and the items needing attention. With edge labels, how often the reviewer
    agrees with them."""
    result: dict[str, Any] = {
        "items": len(marks),
        **{v: sum(m == v for m in marks.values()) for v in (*VERDICTS, "unmarked", "both")},
        "wrong_items": sorted(i for i, m in marks.items() if m == "wrong"),
    }
    if labels is not None:
        compared = [
            (item, mark == "right", labels[int(item[1:]) - 1].correct)
            for item, mark in marks.items()
            if mark in VERDICTS
        ]
        result["compared_with_labels"] = len(compared)
        result["disagree_with_labels"] = sorted(i for i, mine, theirs in compared if mine != theirs)
    return result

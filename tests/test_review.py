"""Review sheets on the small sample repository."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import codeatlas.cli
from codeatlas.core.models import Repository
from codeatlas.eval.dataset import load_dataset
from codeatlas.eval.review import (
    fill_labels,
    label_sheet,
    question_sheet,
    read_sheet,
    spot_check,
    summarise,
)
from codeatlas.index.pipeline import build_index, open_store
from codeatlas.ingest.chunker import get_chunker
from codeatlas.verify.checker import SourceAtCommit
from tests.conftest import git


@pytest.fixture
def dataset(sample_repo: Repository, tmp_path: Path) -> Path:
    path = tmp_path / "set.jsonl"
    commit = git(Path(sample_repo.local_path), "rev-parse", "HEAD")
    records = [
        {"_meta": {"repo": sample_repo.local_path, "commit": commit}},
        {
            "id": "q1",
            "question": "Where is a token checked?",
            "category": "definition",
            "gold_spans": [{"file_path": "pkg/auth.py", "start_line": 4, "end_line": 6}],
        },
        {"id": "q2", "question": "Is mail sent?", "category": "definition", "answerable": False},
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return path


def mark(sheet: str, item: str, verdict: str) -> str:
    head, found, tail = sheet.partition(f"## {item} ")
    return head + found + tail.replace(f"- [ ] {verdict}", f"- [x] {verdict}", 1)


def test_question_sheet_and_marks(sample_repo: Repository, dataset: Path) -> None:
    source = SourceAtCommit(Path(sample_repo.local_path), sample_repo.indexed_commit)
    sheet = question_sheet(load_dataset(dataset), source)
    assert "def validate_token" in sheet and "`pkg/auth.py` lines 4-6" in sheet
    assert "the repository does not answer this" in sheet
    assert read_sheet(sheet) == {"q1": "unmarked", "q2": "unmarked"}
    done = mark(mark(sheet, "q1", "right"), "q2", "wrong")
    assert read_sheet(done) == {"q1": "right", "q2": "wrong"}
    assert summarise(read_sheet(done))["wrong_items"] == ["q2"]
    assert read_sheet(mark(done, "q1", "wrong"))["q1"] == "both"


def test_cli_questions_and_edges(
    sample_repo: Repository,
    dataset: Path,
    home: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    base = ["review", "--home", str(home)]
    sheet = tmp_path / "q.md"
    assert codeatlas.cli.main([*base, "--dataset", str(dataset), "--out", str(sheet)]) == 0
    assert "## q1 " in sheet.read_text(encoding="utf-8")
    # a sheet may hold someone's marks, so it is never replaced
    assert codeatlas.cli.main([*base, "--dataset", str(dataset), "--out", str(sheet)]) == 2

    build_index(sample_repo, get_chunker("ast"), home)
    with open_store(sample_repo, get_chunker("ast"), home) as store:
        edge = next(e for e in store.iter_edges() if e.type.value == "calls" and e.dst)
    labels = tmp_path / "labels.jsonl"
    records = [
        {"_meta": {"repo": sample_repo.local_path, "commit": sample_repo.indexed_commit}},
        {
            "stratum": "calls",
            "src": edge.src,
            "dst": edge.dst,
            "line": edge.evidence_line,
            "correct": True,
        },
    ]
    labels.write_text("".join(json.dumps(r) + "\n" for r in records))
    edges = tmp_path / "e.md"
    assert codeatlas.cli.main([*base, "--edges", str(labels), "--out", str(edges)]) == 0
    text = edges.read_text(encoding="utf-8")
    assert "## e001 " in text and "correct" not in text  # the existing label is not shown
    edges.write_text(mark(text, "e001", "wrong"), encoding="utf-8")
    capsys.readouterr()
    assert codeatlas.cli.main([*base, "--check", str(edges), "--edges", str(labels)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["wrong"] == 1 and result["disagree_with_labels"] == ["e001"]
    assert codeatlas.cli.main(base) == 2


def test_faithfulness_labels_go_back_into_the_sample(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = [
        {"question_id": "q1", "number": n, "sentence": f"Claim {n}.", "code": "1| x = 1"}
        for n in (1, 2)
    ]
    judged = [{**r, "judge": "supported"} for r in rows]
    (tmp_path / "judged.jsonl").write_text("".join(json.dumps(r) + "\n" for r in judged))
    sample = tmp_path / "human_sample.jsonl"
    sample.write_text("".join(json.dumps({**r, "human": ""}) + "\n" for r in rows))
    sheet = tmp_path / "s.md"
    assert codeatlas.cli.main(["review", "--sample", str(tmp_path), "--out", str(sheet)]) == 0
    text = sheet.read_text(encoding="utf-8")
    assert "> Claim 2." in text and read_sheet(text) == {"s001": "unmarked", "s002": "unmarked"}
    assert "judge" not in text.lower().replace("judge **only", "")  # no label of the judge's

    sheet.write_text(mark(text, "s002", "unsupported"), encoding="utf-8")
    capsys.readouterr()
    assert codeatlas.cli.main(["review", "--sample", str(tmp_path), "--check", str(sheet)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["labelled"] == 1 and result["judge_more_generous"] == 1
    assert result["without_one_mark"] == ["s001"]
    saved = [json.loads(line) for line in sample.read_text().splitlines()]
    assert [r["human"] for r in saved] == ["", "unsupported"]

    with pytest.raises(ValueError, match="not made from this sample"):
        fill_labels(read_sheet(label_sheet(rows[:1])), rows)


def test_spot_check_is_random_repeatable_and_keeps_item_numbers(
    sample_repo: Repository, dataset: Path
) -> None:
    assert spot_check(10, 4, seed=1) == spot_check(10, 4, seed=1)
    assert spot_check(10, 4, seed=1) != spot_check(10, 4, seed=2)
    assert len(spot_check(10, 4)) == 4 and spot_check(3, 50) == {0, 1, 2}

    source = SourceAtCommit(Path(sample_repo.local_path), sample_repo.indexed_commit)
    sheet = question_sheet(load_dataset(dataset), source, only={"q2"})
    assert "Spot check: 1 of 2 questions" in sheet
    assert read_sheet(sheet) == {"q2": "unmarked"}

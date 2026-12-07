from __future__ import annotations

import json
from pathlib import Path

import pytest

from codeatlas.cli import main
from codeatlas.core.models import Confidence, EdgeType, GraphEdge, Repository
from codeatlas.eval.edges import EdgeLabel, edge_precision, load_edge_labels, wilson_interval
from codeatlas.index.pipeline import build_index, open_store
from codeatlas.ingest.chunker import AstChunker


def edge(src: str, dst: str, line: int) -> GraphEdge:
    return GraphEdge(
        src=src,
        dst=dst,
        dst_name="f",
        type=EdgeType.CALLS,
        confidence=Confidence.RESOLVED,
        evidence_file="a.py",
        evidence_line=line,
    )


def label(src: str, dst: str, line: int, correct: bool, stratum: str = "s") -> EdgeLabel:
    return EdgeLabel(stratum=stratum, src=src, dst=dst, line=line, correct=correct)


def test_precision_counts_only_edges_still_in_the_graph() -> None:
    labels = [
        label("a", "b", 1, True),
        label("a", "c", 2, False),
        label("a", "d", 3, True),  # no longer produced
        label("x", "y", 9, True, "gone"),
    ]
    report = edge_precision(labels, [edge("a", "b", 1), edge("a", "c", 2), edge("a", "d", 4)])
    assert report["s"]["checked"] == 2 and report["s"]["correct"] == 1
    assert report["s"]["missing"] == 1 and report["s"]["precision"] == 0.5
    assert report["gone"] == {
        "checked": 0,
        "correct": 0,
        "missing": 1,
        "precision": None,
        "interval_95": (0.0, 1.0),
    }


def test_wilson_interval() -> None:
    assert wilson_interval(40, 40) == (0.912, 1.0)
    low, high = wilson_interval(10, 20)
    assert low == pytest.approx(0.299) and high == pytest.approx(0.701)
    assert wilson_interval(0, 10)[0] == 0.0


def test_label_file_needs_meta(tmp_path: Path) -> None:
    path = tmp_path / "l.jsonl"
    path.write_text(label("a", "b", 1, True).model_dump_json() + "\n")
    with pytest.raises(ValueError, match="_meta"):
        load_edge_labels(path)


def test_cli_eval_graph(
    tmp_path: Path, sample_repo: Repository, home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    build_index(sample_repo, AstChunker(), home)
    with open_store(sample_repo, AstChunker(), home) as store:
        real = next(e for e in store.iter_edges(EdgeType.CALLS) if e.dst)
    meta = {"_meta": {"repo": sample_repo.local_path, "commit": sample_repo.indexed_commit}}
    path = tmp_path / "l.jsonl"
    record = label(real.src, real.dst or "", real.evidence_line, True).model_dump_json()
    path.write_text(json.dumps(meta) + "\n" + record + "\n")
    assert main(["eval-graph", "--labels", str(path), "--home", str(home)]) == 0
    assert "1/1" in capsys.readouterr().out

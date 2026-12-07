"""Dense/hybrid eval runs, the comparison table, and the multi-config CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from codeatlas.cli import main
from codeatlas.core.models import Repository
from codeatlas.eval.compare import comparison_report
from codeatlas.eval.dataset import load_dataset
from codeatlas.eval.runner import EvalConfig, run_eval

from .fakes import FakeEmbedder
from .test_eval_runner import QUESTIONS, write_dataset


def config(tmp: Path, repo: Repository, name: str, retriever: str, chunker: str = "ast") -> Path:
    path = tmp / f"{name}.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "name": name,
                "repo": repo.local_path,
                "rev": repo.indexed_commit,
                "chunker": chunker,
                "retriever": {"type": retriever},
                "dataset": "data.jsonl",
            }
        )
    )
    write_dataset(tmp / "data.jsonl", repo.indexed_commit)
    return path


def run(tmp: Path, path: Path, home: Path) -> Path:
    cfg, base = EvalConfig.load(path)
    return run_eval(
        cfg, base, home=home, results_root=tmp / "results", embedder_factory=FakeEmbedder
    )


@pytest.mark.parametrize("retriever", ["dense", "hybrid"])
def test_dense_and_hybrid_runs_record_work_and_are_deterministic(
    tmp_path: Path, sample_repo: Repository, home: Path, retriever: str
) -> None:
    path = config(tmp_path, sample_repo, retriever, retriever)
    first, second = run(tmp_path, path, home), run(tmp_path, path, home)
    assert first != second  # two runs in the same second still get separate folders
    for name in ("config.json", "per_question.jsonl"):
        assert (first / name).read_text() == (second / name).read_text(), name

    work = [json.loads((d / "metrics.json").read_text())["work"] for d in (first, second)]
    assert work[0]["embeddings_computed"] > 0 and work[1]["embeddings_computed"] == 0
    stats = json.loads((first / "config.json").read_text())["retriever_stats"]
    dense = stats if retriever == "dense" else stats["dense"]
    assert dense["embedding_model"].startswith("fake:") and dense["documents"] > 0


def test_config_snapshot_is_identical_from_separate_empty_data_directories(
    tmp_path: Path, sample_repo: Repository
) -> None:
    path = config(tmp_path, sample_repo, "hybrid", "hybrid")
    first = run(tmp_path, path, tmp_path / "home-a")
    second = run(tmp_path, path, tmp_path / "home-b")
    for name in ("config.json", "per_question.jsonl"):
        assert (first / name).read_text() == (second / name).read_text(), name
    assert "index_build_seconds" in json.loads((first / "metrics.json").read_text())["work"]


def test_comparison_table_lists_every_run_by_category(
    tmp_path: Path, sample_repo: Repository, home: Path
) -> None:
    runs = [
        run(tmp_path, config(tmp_path, sample_repo, name, kind), home)
        for name, kind in (("lex", "bm25"), ("vec", "dense"))
    ]
    report = comparison_report(runs)
    assert "| lex | 1.000 |" in report and "| vec |" in report
    assert "## mrr by question category" in report
    assert "| category | n | lex | vec |" in report
    assert "3 answerable questions" in report


def test_comparison_refuses_runs_on_different_datasets(
    tmp_path: Path, sample_repo: Repository, home: Path
) -> None:
    path = config(tmp_path, sample_repo, "lex", "bm25")
    first = run(tmp_path, path, home)
    write_dataset(tmp_path / "data.jsonl", sample_repo.indexed_commit, QUESTIONS[:2])
    cfg, base = EvalConfig.load(path)
    second = run_eval(cfg, base, home=home, results_root=tmp_path / "results")
    with pytest.raises(ValueError, match="dataset_sha256"):
        comparison_report([first, second])


def test_dataset_hash_ignores_line_endings(tmp_path: Path) -> None:
    write_dataset(tmp_path / "lf.jsonl", "a" * 40)
    lf = (tmp_path / "lf.jsonl").read_bytes().replace(b"\r\n", b"\n")
    (tmp_path / "lf.jsonl").write_bytes(lf)
    (tmp_path / "crlf.jsonl").write_bytes(lf.replace(b"\n", b"\r\n"))
    assert load_dataset(tmp_path / "lf.jsonl").sha256 == (
        load_dataset(tmp_path / "crlf.jsonl").sha256
    )


def test_cli_runs_several_configs_and_writes_a_comparison(
    tmp_path: Path,
    sample_repo: Repository,
    home: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ast = config(tmp_path, sample_repo, "ast", "bm25", "ast")
    fixed = config(tmp_path, sample_repo, "fixed", "bm25", "fixed")
    other = tmp_path / "other.jsonl"
    write_dataset(other, sample_repo.indexed_commit, QUESTIONS[:2])
    results = tmp_path / "results"
    code = main(
        ["eval", "--config", str(ast), str(fixed), "--dataset", str(other)]
        + ["--home", str(home), "--results-dir", str(results)]
    )
    assert code == 0
    assert "# Ablation comparison" in capsys.readouterr().out
    (comparison,) = results.glob("comparison-*.md")
    assert "2 answerable questions" in comparison.read_text()  # --dataset override applied

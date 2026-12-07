"""The bootstrap, the difference table, and eval/search runs with the new retrievers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

import codeatlas.cli
from codeatlas.core.models import Repository
from codeatlas.eval.compare import comparison_report
from codeatlas.eval.runner import EvalConfig, run_eval
from codeatlas.eval.stats import paired_bootstrap
from codeatlas.llm.cache import CachedLLM
from codeatlas.retrieve.factory import RetrieverContext

from .fakes import FakeEmbedder, FakeLLM
from .test_eval_runner import write_dataset
from .test_expand_rerank import KeywordReranker


def test_bootstrap_is_deterministic_and_brackets_the_mean() -> None:
    diffs = [1.0, 0.0, 0.0, 0.5, -0.25, 0.0]
    first = paired_bootstrap(diffs)
    assert first == paired_bootstrap(diffs)
    centre, low, high = first
    assert centre == pytest.approx(sum(diffs) / 6) and low <= centre <= high


def test_bootstrap_edge_cases() -> None:
    assert paired_bootstrap([0.0, 0.0]) == (0.0, 0.0, 0.0)
    _, low, high = paired_bootstrap([0.5] * 20)
    assert low == high == 0.5  # always positive: excludes zero
    _, low, high = paired_bootstrap([1.0, -1.0] * 20)
    assert low < 0 < high
    with pytest.raises(ValueError):
        paired_bootstrap([])


class Reranker(KeywordReranker):
    def score(self, query: str, texts: list[str]) -> list[float]:  # type: ignore[override]
        return [float(len(set(query.split()) & set(t.split()))) for t in texts]


def config(tmp: Path, repo: Repository, name: str, retriever: dict[str, object]) -> Path:
    path = tmp / f"{name}.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "name": name,
                "repo": repo.local_path,
                "rev": repo.indexed_commit,
                "chunker": "ast",
                "retriever": retriever,
                "dataset": "data.jsonl",
            }
        )
    )
    write_dataset(tmp / "data.jsonl", repo.indexed_commit)
    return path


HYBRID_HYDE = {"type": "hybrid", "params": {"hyde": {"llm": "fake"}}}
FULL = {
    "type": "rerank",
    "params": {"base": {"type": "graph", "params": {"slots": 2, "base": HYBRID_HYDE}}},
}


def test_eval_runs_the_full_pipeline_and_counts_model_calls(
    tmp_path: Path, sample_repo: Repository, home: Path
) -> None:
    inner = FakeLLM()
    with CachedLLM(inner, tmp_path / "llm.sqlite") as llm:
        context = RetrieverContext(
            embedder_factory=FakeEmbedder,
            reranker_factory=Reranker,
            llm_factory=lambda spec: llm,
        )
        cfg, base = EvalConfig.load(config(tmp_path, sample_repo, "full", FULL))
        runs = [
            run_eval(cfg, base, home=home, results_root=tmp_path / "r", context=context)
            for _ in range(2)
        ]
    work = [json.loads((r / "metrics.json").read_text())["work"] for r in runs]
    assert work[0]["llm_calls"] == 3 and work[0]["llm_cached_calls"] == 0
    assert work[1]["llm_cached_calls"] == 3 and work[0]["llm_input_tokens"] == 9
    for name in ("config.json", "per_question.jsonl"):
        assert (runs[0] / name).read_text() == (runs[1] / name).read_text(), name
    stats = json.loads((runs[0] / "config.json").read_text())["retriever_stats"]
    assert stats["base"]["expansion"]["slots"] == 2 and stats["base"]["edges_used"] > 0


def test_comparison_shows_differences_from_the_first_run(
    tmp_path: Path, sample_repo: Repository, home: Path
) -> None:
    runs = []
    for name in ("one", "two"):
        cfg, base = EvalConfig.load(config(tmp_path, sample_repo, name, {"type": "bm25"}))
        runs.append(run_eval(cfg, base, home=home, results_root=tmp_path / "r"))
    report = comparison_report(runs)
    assert "## Difference from one" in report
    assert "| two | +0.000 [+0.000, +0.000] (0/0) |" in report
    assert "Difference from" not in comparison_report(runs[:1])


def test_cli_search_can_use_a_config_and_explain_graph_steps(
    tmp_path: Path,
    sample_repo: Repository,
    home: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    graph = {
        "type": "graph",
        "params": {"slots": 2, "seeds": 1, "base": {"type": "bm25"}},
    }
    path = config(tmp_path, sample_repo, "g", graph)
    code = codeatlas.cli.main(
        ["search", sample_repo.local_path, "process_request", "--config", str(path)]
        + ["--explain", "-k", "3", "--home", str(home)]
    )
    out = capsys.readouterr().out
    assert code == 0 and "via calls:out of pkg.auth.HTTPAuthMiddleware.process_request" in out
    assert "pkg.auth.validate_token" in out and "bm25" in out

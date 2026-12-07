"""Issue localisation on a throwaway repository with two commits."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

import codeatlas.cli
from codeatlas.eval.localization import (
    Instance,
    LocalizationConfig,
    load_instances,
    modified_files,
    rank_files,
    run_localization,
    score,
)

from .conftest import git
from .fakes import FakeEmbedder

PATCH = """diff --git a/pkg/money.py b/pkg/money.py
index 1..2 100644
--- a/pkg/money.py
+++ b/pkg/money.py
@@ -1 +1 @@
-x
+y
diff --git a/pkg/brand_new.py b/pkg/brand_new.py
new file mode 100644
--- /dev/null
+++ b/pkg/brand_new.py
@@ -0,0 +1 @@
+z
diff --git a/docs/old.rst b/docs/old.rst
deleted file mode 100644
--- a/docs/old.rst
+++ /dev/null
@@ -1 +0,0 @@
-gone
"""


def test_gold_files_are_those_that_existed_before() -> None:
    assert modified_files(PATCH) == ["pkg/money.py", "docs/old.rst"]
    assert modified_files('diff --git "a/p q.py" "b/p q.py"\n@@\n') == ["p q.py"]
    assert modified_files("") == []


def test_file_ranking_and_scores() -> None:
    assert rank_files(["a", "b", "a", "c", "b"]) == ["a", "b", "c"]
    assert score(["x", "g", "y"], ["g"]) == {
        "file_recall@1": 0.0,
        "file_recall@5": 1.0,
        "file_recall@10": 1.0,
        "mrr": 0.5,
    }
    assert score(["g"], ["g", "h"])["file_recall@10"] == 0.5
    assert score([], ["g"])["mrr"] == 0.0


@pytest.fixture
def project(tmp_path: Path) -> tuple[Path, list[Instance]]:
    repo = tmp_path / "shop"
    (repo / "pkg").mkdir(parents=True)
    git(repo, "init", "-q")

    def write(path: str, text: str) -> None:
        (repo / path).write_text(text, encoding="utf-8", newline="\n")

    def commit() -> str:
        git(repo, "add", "-A")
        git(repo, "commit", "-q", "-m", "c")
        return git(repo, "rev-parse", "HEAD")

    write("pkg/money.py", "def round_currency(amount):\n    return round(amount)\n")
    write("pkg/mail.py", "def send_invoice(address):\n    return address\n")
    first = commit()
    write("pkg/basket.py", "def add_item(basket, item):\n    basket.append(item)\n")
    second = commit()

    def instance(name: str, base: str, text: str, gold: str, day: str) -> Instance:
        patch = f"diff --git a/{gold} b/{gold}\n--- a/{gold}\n+++ b/{gold}\n@@ -1 +1 @@\n"
        return Instance(
            instance_id=name,
            repo=str(repo),
            base_commit=base,
            created_at=day,
            problem_statement=text,
            patch=patch,
        )

    return repo, [
        instance("b", second, "add_item loses the item in the basket", "pkg/basket.py", "2"),
        instance("a", first, "round_currency rounds amounts wrongly", "pkg/money.py", "1"),
        instance("c", second, "something about a file that is not there", "pkg/nope.py", "3"),
    ]


def config(tmp_path: Path) -> LocalizationConfig:
    path = tmp_path / "loc.yaml"
    bm25 = {"type": "bm25"}
    hybrid = {"type": "hybrid"}
    path.write_text(
        yaml.safe_dump(
            {
                "name": "loc",
                "systems": [
                    {"name": "bm25", "retriever": bm25},
                    {"name": "hybrid", "retriever": hybrid},
                ],
            }
        )
    )
    return LocalizationConfig.load(path)


def test_run_updates_indexes_scores_and_skips(
    tmp_path: Path, home: Path, project: tuple[Path, list[Instance]]
) -> None:
    seen: list[str] = []
    out = run_localization(
        config(tmp_path),
        project[1],
        home=home,
        results_root=tmp_path / "r",
        embedder_factory=FakeEmbedder,
        progress=seen.append,
    )
    rows = [json.loads(line) for line in (out / "per_instance.jsonl").read_text().splitlines()]
    assert [r["instance_id"] for r in rows] == ["a", "b"]  # oldest first
    assert all(r["scores"]["bm25"]["file_recall@1"] == 1.0 for r in rows)
    assert rows[1]["chunks"] == rows[0]["chunks"] + 1
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["instances"] == 2 and metrics["skipped"][0]["instance_id"] == "c"
    report = (out / "report.md").read_text()
    assert "| hybrid - bm25 |" in report and "(n=2)" in report
    assert len(seen) == 3
    # only the last commit's index is kept
    assert len(list((home / "indexes" / "shop").iterdir())) == 1


def test_bad_inputs(tmp_path: Path, home: Path, project: tuple[Path, list[Instance]]) -> None:
    data = tmp_path / "i.jsonl"
    line = project[1][0].model_dump_json()
    data.write_text(f"{line}\n{line}\n")
    with pytest.raises(ValueError, match="duplicate"):
        load_instances(data)
    cfg = config(tmp_path).model_copy(update={"repos": ["someone/else"]})
    with pytest.raises(ValueError, match="no instance"):
        run_localization(cfg, project[1], home=home, results_root=tmp_path / "r")


def test_cli(
    tmp_path: Path,
    home: Path,
    project: tuple[Path, list[Instance]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    data = tmp_path / "i.jsonl"
    data.write_text("".join(i.model_dump_json() + "\n" for i in project[1]))
    cfg = tmp_path / "only_bm25.yaml"
    cfg.write_text("name: b\nsystems:\n  - name: bm25\n    retriever: {type: bm25}\n")
    code = codeatlas.cli.main(
        ["eval-localization", "--config", str(cfg), "--instances", str(data)]
        + ["--home", str(home), "--results-dir", str(tmp_path / "r")]
    )
    assert code == 0 and "2 instances scored, 1 skipped" in capsys.readouterr().out

"""History and incremental indexing on real throwaway git repositories.

The central promise is tested the blunt way: after every kind of change, the updated index must be
identical, table by table, to one built from scratch.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

import codeatlas.cli
from codeatlas.agent.loop import plain_commit_ids
from codeatlas.agent.tools import TOOL_HELP, Toolbox
from codeatlas.core.models import Repository
from codeatlas.index.incremental import TABLES, index_differences, update_index
from codeatlas.index.pipeline import DB_NAME, build_index, index_path, open_store
from codeatlas.ingest.chunker import get_chunker
from codeatlas.ingest.history import blame, read_commits, touched_paths
from codeatlas.ingest.python_extractor import extract_python
from codeatlas.ingest.repo import resolve_repository
from codeatlas.ingest.symbols import extracted_from_json, extracted_to_json
from codeatlas.verify.checker import SourceAtCommit

from .conftest import git

BASE = {
    "pkg/__init__.py": "",
    "pkg/store.py": "class Store:\n    def save(self, row):\n        return row\n",
    "pkg/app.py": "from pkg.store import Store\n\n\ndef run():\n    Store().save(1)\n",
    "pkg/old_name.py": "def helper():\n    return 1\n",
    "README.md": "hello\n",
}
AST = get_chunker("ast")


def commit(repo: Path, files: dict[str, str | None], message: str, author: str = "ann") -> str:
    for path, text in files.items():
        target = repo / path
        if text is None:
            target.unlink()
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8", newline="\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "--allow-empty", "-m", message, f"--author={author} <a@example.com>")
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture
def work(tmp_path: Path) -> Path:
    path = tmp_path / "work"
    path.mkdir()
    git(path, "init", "-q")
    git(path, "config", "core.autocrlf", "false")
    commit(path, dict(BASE), "start", author="ann")
    return path


def at(work: Path, rev: str, home: Path) -> Repository:
    return resolve_repository(str(work), rev, home)


def assert_same_as_scratch(
    work: Path, old: str, new: str, home: Path, tmp: Path, chunker: str = "ast"
):  # type: ignore[no-untyped-def]
    """Update from ``old`` in one home, build from scratch in another, compare the databases."""
    built = get_chunker(chunker)
    stats = update_index(at(work, new, home), old, built, home)
    scratch = tmp / f"scratch-{new[:8]}-{chunker}"
    build_index(at(work, new, scratch), built, scratch)
    updated_db = index_path(at(work, new, home), built, home) / DB_NAME
    scratch_db = index_path(at(work, new, scratch), built, scratch) / DB_NAME
    assert index_differences(updated_db, scratch_db) == []
    shutil.rmtree(scratch)
    return stats


CHANGES: list[tuple[str, dict[str, str | None]]] = [
    (
        "edit one function",
        {"pkg/store.py": "class Store:\n    def save(self, row):\n        return [row]\n"},
    ),
    (
        "add a file that changes how names resolve",
        {"pkg/extra.py": "class Other:\n    def save(self):\n        pass\n"},
    ),
    ("delete a file", {"pkg/extra.py": None}),
    ("rename a file", {"pkg/old_name.py": None, "pkg/new_name.py": BASE["pkg/old_name.py"]}),
    ("only a non-code file", {"README.md": "changed\n"}),
    ("nothing at all", {}),
    (
        "shift lines down",
        {"pkg/app.py": "import os\n\n" + BASE["pkg/app.py"]},
    ),
    ("syntax error", {"pkg/app.py": "def run(:\n    pass\n"}),
    ("empty file", {"pkg/app.py": ""}),
]


@pytest.mark.parametrize("chunker", ["ast", "fixed"])
def test_a_chain_of_updates_matches_building_from_scratch(
    work: Path, home: Path, tmp_path: Path, chunker: str
) -> None:
    old = git(work, "rev-parse", "HEAD")
    build_index(at(work, old, home), get_chunker(chunker), home)
    for number, (message, files) in enumerate(CHANGES):
        new = commit(work, files, message, author=f"dev{number}")
        stats = assert_same_as_scratch(work, old, new, home, tmp_path, chunker)
        changed = {p for p, text in files.items() if p.endswith(".py") and text is not None}
        assert set(stats.parsed) == changed, message
        assert stats.commits_added == 1
        old = new


def test_update_reports_what_it_reused(work: Path, home: Path, tmp_path: Path) -> None:
    old = git(work, "rev-parse", "HEAD")
    build_index(at(work, old, home), AST, home)
    new = commit(work, {"pkg/old_name.py": None, "pkg/new_name.py": BASE["pkg/old_name.py"]}, "mv")
    stats = assert_same_as_scratch(work, old, new, home, tmp_path)
    assert stats.parsed == ["pkg/new_name.py"] and stats.deleted == ["pkg/old_name.py"]
    assert stats.reused == 3 and stats.blamed == 1
    assert stats.new_chunks == 1 and stats.removed_chunks == 1
    assert set(stats.index.phases) == {"parse", "history", "write"}


def test_change_and_revert_still_updates_the_history(
    work: Path, home: Path, tmp_path: Path
) -> None:
    old = git(work, "rev-parse", "HEAD")
    build_index(at(work, old, home), AST, home)
    commit(work, {"pkg/old_name.py": "def helper():\n    return 2\n"}, "change", author="bo")
    new = commit(work, {"pkg/old_name.py": BASE["pkg/old_name.py"]}, "revert", author="cy")
    stats = assert_same_as_scratch(work, old, new, home, tmp_path)
    assert stats.parsed == [] and stats.blamed == 1  # same text, different history
    with open_store(at(work, new, home), AST, home) as store:
        (helper,) = store.chunks_in_file("pkg/old_name.py")
    assert helper.last_modified_commit == new and helper.last_modified_author == "cy"
    assert touched_paths(work, old, new) == {"pkg/old_name.py"}


def test_merge_commits(work: Path, home: Path, tmp_path: Path) -> None:
    old = git(work, "rev-parse", "HEAD")
    build_index(at(work, old, home), AST, home)
    main = git(work, "symbolic-ref", "--short", "HEAD")
    git(work, "checkout", "-q", "-b", "side")
    commit(work, {"pkg/side.py": "def side():\n    return 1\n"}, "side work", author="sam")
    git(work, "checkout", "-q", main)
    commit(work, {"pkg/main_only.py": "def main_only():\n    return 1\n"}, "main work")
    git(work, "merge", "-q", "--no-ff", "-m", "merge side", "side")
    new = git(work, "rev-parse", "HEAD")
    stats = assert_same_as_scratch(work, old, new, home, tmp_path)
    assert stats.commits_added == 3
    assert sorted(stats.parsed) == ["pkg/main_only.py", "pkg/side.py"]


def test_moving_to_a_commit_that_is_not_a_descendant(
    work: Path, home: Path, tmp_path: Path
) -> None:
    base = git(work, "rev-parse", "HEAD")
    first = commit(work, {"pkg/app.py": "def a():\n    pass\n"}, "first")
    build_index(at(work, first, home), AST, home)
    git(work, "reset", "-q", "--hard", base)
    second = commit(work, {"pkg/app.py": "def b():\n    pass\n"}, "second")
    stats = assert_same_as_scratch(work, first, second, home, tmp_path)
    assert stats.blamed == 4  # history was rewritten: every file blamed again


def test_updates_keep_the_history_setting(work: Path, home: Path) -> None:
    old = git(work, "rev-parse", "HEAD")
    build_index(at(work, old, home), AST, home, history=False)
    new = commit(work, {"pkg/app.py": "def run():\n    pass\n"}, "edit")
    stats = update_index(at(work, new, home), old, AST, home)
    assert stats.blamed == 0 and stats.index.commits == 0


def test_update_refuses_what_it_cannot_do(work: Path, home: Path) -> None:
    old = git(work, "rev-parse", "HEAD")
    new = commit(work, {"README.md": "x\n"}, "x")
    with pytest.raises(ValueError, match="no usable index"):
        update_index(at(work, new, home), old, AST, home)
    with pytest.raises(ValueError, match="same"):
        update_index(at(work, old, home), old, AST, home)
    fixed = get_chunker("fixed")
    build_index(at(work, old, home), fixed, home)
    other = type(fixed)(window_lines=5, overlap_lines=1)
    with pytest.raises(ValueError, match="other settings"):
        update_index(at(work, new, home), old, other, home)


def test_differences_are_noticed(work: Path, home: Path, tmp_path: Path) -> None:
    old = git(work, "rev-parse", "HEAD")
    build_index(at(work, old, home), AST, home)
    database = index_path(at(work, old, home), AST, home) / DB_NAME
    copy = tmp_path / "copy.sqlite"
    shutil.copy(database, copy)
    assert index_differences(database, copy) == []
    import sqlite3

    db = sqlite3.connect(copy)
    db.execute("DELETE FROM commits")
    db.commit()
    db.close()
    assert index_differences(database, copy) == ["commits"] and "chunks" in TABLES


@pytest.mark.parametrize("attempt", [1, 2, 3])  # commit ids differ, the answer must not
def test_equal_commit_times_are_ordered_by_history(
    work: Path, home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, attempt: int
) -> None:
    monkeypatch.setenv("GIT_COMMITTER_DATE", "2030-01-01T00:00:00Z")
    old = git(work, "rev-parse", "HEAD")
    build_index(at(work, old, home), AST, home)
    for number in range(4):  # each rewrites one more line of the same function
        body = [f"    v{n} = {n if n > number else n + attempt * 100}" for n in range(4)]
        new = commit(
            work,
            {"pkg/old_name.py": "def helper():\n" + "\n".join(body) + "\n"},
            f"step {number}",
            author=f"dev{number}",
        )
    assert_same_as_scratch(work, old, new, home, tmp_path)
    with open_store(at(work, new, home), AST, home) as store:
        (helper,) = store.chunks_in_file("pkg/old_name.py")
    assert helper.last_modified_commit == new and helper.last_modified_author == "dev3"


def test_history_is_stored_without_email_addresses(work: Path, home: Path) -> None:
    second = commit(
        work,
        {"pkg/store.py": "class Store:\n    def save(self, row):\n        return row or 0\n"},
        "Handle empty rows\n\nA longer explanation.",
        author="bea",
    )
    repo = at(work, second, home)
    stats = build_index(repo, AST, home)
    assert stats.commits == 2
    with open_store(repo, AST, home) as store:
        newest = store.get_commit(second)
        save = next(c for c in store.iter_chunks() if c.symbol_name == "save")
        run = next(c for c in store.iter_chunks() if c.symbol_name == "run")
        assert store.get_commit("0" * 40) is None
    assert newest is not None and newest.author == "bea" and newest.files == ("pkg/store.py",)
    assert newest.subject == "Handle empty rows" and "longer explanation" in newest.message
    assert save.last_modified_commit == second and save.last_modified_author == "bea"
    assert run.last_modified_author == "ann"
    assert b"a@example.com" not in (index_path(repo, AST, home) / DB_NAME).read_bytes()
    origins = blame(work, second, "pkg/store.py")
    assert [o.author for o in origins] == ["ann", "ann", "bea"]
    assert [c.sha for c in read_commits(work, second, since=git(work, "rev-parse", "HEAD~1"))] == [
        second
    ]


def test_extraction_survives_storage() -> None:
    text = (
        "import os\nfrom x import y as z\n\n\n@dec\nclass C(Base, m.Other):\n"
        "    def f(self, a):\n        b = a\n        return z.call(b) + os.sep\n"
    )
    extracted = extract_python(text, "pkg/mod.py")
    assert extracted_from_json(extracted_to_json(extracted)) == extracted
    assert extracted.class_bases and extracted.local_names and extracted.calls


def test_line_history_tool_is_off_by_default_and_citable(work: Path, home: Path) -> None:
    second = commit(
        work, {"pkg/app.py": BASE["pkg/app.py"] + "\n# note\n"}, "Add a note", author="dee"
    )
    repo = at(work, second, home)
    source = SourceAtCommit(work, second)
    plain = Toolbox(repo, None, {}, [], [], source)  # type: ignore[arg-type]
    assert plain.help == TOOL_HELP and "line_history" not in plain.names
    toolbox = Toolbox(repo, None, {}, [], [], source, line_history=True)  # type: ignore[arg-type]
    assert "line_history" in toolbox.help
    result = toolbox.call("line_history", {"file": "pkg/app.py", "start": 4, "end": 7})
    assert result.ok, result.error
    assert (
        second[:8] in result.output and "Add a note" in result.output and "by dee" in result.output
    )
    assert "start" in result.output and "@" not in result.output
    assert [(s.file_path, s.start_line, s.end_line) for s in result.spans] == [("pkg/app.py", 4, 7)]
    bad = toolbox.call("line_history", {"file": "../secret", "start": 1, "end": 2})
    assert not bad.ok
    made_up = "0123abcd"
    text = f"Changed in `{second[:8]}` (`{second}`), not in `{made_up}`; see `run`."
    cleaned = plain_commit_ids(text, [result])
    assert cleaned == f"Changed in {second[:8]} ({second}), not in `{made_up}`; see `run`."
    assert plain_commit_ids(text, []) == text  # without the tool nothing changes


def test_cli_full_then_incremental(
    work: Path, home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    old = git(work, "rev-parse", "HEAD")
    new = commit(work, {"pkg/app.py": "def run():\n    pass\n"}, "edit")
    args = ["index", str(work), "--home", str(home)]
    assert codeatlas.cli.main([*args, "--rev", new, "--from", old]) == 2
    assert codeatlas.cli.main([*args, "--rev", old]) == 0
    assert codeatlas.cli.main([*args, "--rev", new, "--from", old]) == 0
    out = capsys.readouterr().out
    assert "1 file(s) parsed, 3 reused" in out and "history   2 commit(s)" in out


FLASK = os.environ.get("CODEATLAS_FLASK_REPO")


@pytest.mark.skipif(not FLASK, reason="set CODEATLAS_FLASK_REPO to a Flask clone")
def test_flask_updates_match_scratch_builds(home: Path, tmp_path: Path) -> None:
    """Real history: the last few commits before 3.1.3 that touch code (needs a full clone)."""
    assert FLASK
    root = Path(FLASK)
    pinned = "22d924701a6ae2e4cd01e9a15bbaf3946094af65"
    commits = git(root, "log", "--first-parent", "-3", "--format=%H", pinned, "--", "*.py").split()
    assert len(commits) == 3, "the clone needs history (git fetch --unshallow)"
    old = git(root, "rev-parse", f"{commits[-1]}~1")
    build_index(at(root, old, home), AST, home)
    for new in reversed(commits):
        assert_same_as_scratch(root, old, new, home, tmp_path)
        old = new

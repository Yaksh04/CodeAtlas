"""Filesystem scan: which files at a commit are worth parsing, and their text."""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path, PurePosixPath

from codeatlas.core.models import Repository, SourceFile
from codeatlas.ingest.git import GitReader, TreeEntry, list_tree
from codeatlas.ingest.text import normalize_newlines, split_lines

LANGUAGE_BY_EXTENSION = {".py": "python"}
MAX_FILE_BYTES = 1_000_000
SKIP_DIRS = frozenset({"node_modules", "vendor", "site-packages", ".venv", "venv", "__pycache__"})
_TEST_FILE = re.compile(r"(^test_.*\.py$)|(.*_test\.py$)|(^conftest\.py$)")


def is_test_path(path: str) -> bool:
    p = PurePosixPath(path)
    return bool(_TEST_FILE.match(p.name)) or any(part in ("tests", "test") for part in p.parts[:-1])


def language_for(path: str) -> str | None:
    return LANGUAGE_BY_EXTENSION.get(PurePosixPath(path).suffix)


def source_entries(repo: Repository) -> list[TreeEntry]:
    """Files at the commit worth reading, judged by path and size alone."""
    return [
        entry
        for entry in list_tree(Path(repo.local_path), repo.indexed_commit)
        if language_for(entry.path) is not None
        and entry.size <= MAX_FILE_BYTES
        and not SKIP_DIRS.intersection(PurePosixPath(entry.path).parts[:-1])
    ]


def read_source(
    repo: Repository, reader: GitReader, entry: TreeEntry
) -> tuple[SourceFile, str] | None:
    """The file and its text, or None if it turns out to be binary."""
    data = reader.read(entry.blob_sha)
    language = language_for(entry.path)
    if language is None or data is None or b"\0" in data:
        return None
    text = normalize_newlines(data.decode("utf-8", errors="replace"))
    source = SourceFile(
        repository_id=repo.id,
        path=entry.path,
        language=language,
        blob_sha=entry.blob_sha,
        commit=repo.indexed_commit,
        n_lines=len(split_lines(text)),
        is_test=is_test_path(entry.path),
    )
    return source, text


def iter_source_files(repo: Repository) -> Iterator[tuple[SourceFile, str]]:
    """Yield ``(SourceFile, text)`` for every supported, non-vendored, non-binary file."""
    with GitReader(Path(repo.local_path)) as reader:
        for entry in source_entries(repo):
            found = read_source(repo, reader, entry)
            if found is not None:
                yield found

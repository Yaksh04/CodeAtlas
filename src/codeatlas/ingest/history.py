"""Git history: who last changed each line, and what each commit did.

Author e-mail addresses are never read: only names, dates, messages and file paths are stored.
"""

from __future__ import annotations

import datetime as dt
import functools
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

from codeatlas.core.models import Commit
from codeatlas.ingest.git import GitError, run_git

# separators that cannot occur in names or messages typed by people
_RECORD, _FIELD, _FILES = "\x01", "\x02", "\x03"
_LOG_FORMAT = f"{_RECORD}%H{_FIELD}%an{_FIELD}%cI{_FIELD}%B{_FILES}"


def _log(repo: Path, rev_range: str, *options: str) -> str:
    raw = run_git(
        repo,
        "-c",
        "core.quotePath=false",
        "log",
        "--no-renames",  # a rename is listed as its old and its new path
        "--name-only",
        f"--format={_LOG_FORMAT}",
        *options,
        rev_range,
        "--",
    )
    return raw.decode("utf-8", "replace")


def read_commits(repo: Path, commit: str, since: str | None = None) -> list[Commit]:
    """Commits reachable from ``commit``, or only those not reachable from ``since``.
    Merge commits are listed without files."""
    commits = []
    for record in _log(repo, f"{since}..{commit}" if since else commit).split(_RECORD)[1:]:
        header, _, files = record.partition(_FILES)
        sha, author, date, message = header.split(_FIELD, 3)
        message = message.strip()
        commits.append(
            Commit(
                sha=sha,
                author=author,
                date=date,
                subject=message.splitlines()[0] if message else "",
                message=message,
                files=tuple(sorted({line for line in files.splitlines() if line})),
            )
        )
    return commits


def touched_paths(repo: Path, since: str, commit: str) -> set[str]:
    """Every path any commit in ``since..commit`` changed, merges compared with each parent.
    A superset of the net diff: a file changed and changed back is included, because its
    blame may differ although its content does not."""
    paths: set[str] = set()
    for record in _log(repo, f"{since}..{commit}", "-m").split(_RECORD)[1:]:
        paths.update(line for line in record.partition(_FILES)[2].splitlines() if line)
    return paths


def is_ancestor(repo: Path, older: str, newer: str) -> bool:
    try:
        run_git(repo, "merge-base", "--is-ancestor", older, newer)
    except GitError:
        return False
    return True


class LineOrigin(NamedTuple):
    sha: str  # the commit that last changed the line
    author: str
    time: int  # commit time (when it entered this history), seconds since the epoch


def blame(repo: Path, commit: str, path: str) -> list[LineOrigin]:
    """The commit that last changed each line of ``path`` as of ``commit`` (index 0 = line 1)."""
    raw = run_git(repo, "blame", "--porcelain", commit, "--", path)
    authors: dict[str, str] = {}
    times: dict[str, int] = {}
    lines: list[LineOrigin] = []
    sha = ""
    for line in raw.decode("utf-8", "replace").split("\n"):
        if line.startswith("\t"):  # the line's text closes its entry
            lines.append(LineOrigin(sha, authors[sha], times[sha]))
            continue
        key, _, value = line.partition(" ")
        if len(key) == 40 and all(c in "0123456789abcdef" for c in key):
            sha = key
        elif key == "author":
            authors[sha] = value
        elif key == "committer-time":
            times[sha] = int(value)
    return lines


@functools.lru_cache(maxsize=100_000)  # how two commits are related never changes
def _came_before(repo: Path, older: str, newer: str) -> bool:
    return is_ancestor(repo, older, newer)


def last_change(
    repo: Path, origins: Sequence[LineOrigin], start: int, end: int
) -> LineOrigin | None:
    """The newest origin among lines ``start..end`` (1-indexed, inclusive).

    Commit times have whole seconds and are often equal (a rebase stamps many commits at once),
    so among equal times the commit graph decides. Only commits on parallel branches remain
    tied; the larger id is then taken, to be repeatable.
    """
    span = origins[start - 1 : end]
    if not span:
        return None
    newest = max(origin.time for origin in span)
    tied = {origin.sha: origin for origin in span if origin.time == newest}
    latest = [
        sha
        for sha in tied
        if not any(other != sha and _came_before(repo, sha, other) for other in tied)
    ]
    return tied[max(latest)]


def short_date(timestamp: int) -> str:
    return dt.datetime.fromtimestamp(timestamp, tz=dt.UTC).date().isoformat()

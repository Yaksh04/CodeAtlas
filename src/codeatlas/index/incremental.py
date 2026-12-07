"""Update an index from an earlier commit instead of reading the whole repository again.

What is reused, and why that is safe:

* a file whose git blob is unchanged keeps its chunks and extraction (both depend only on the
  file's path and text);
* its blame is reused only if no commit in between touched the path;
* the graph is always rebuilt from all extractions, because a change in one file can change how
  names in another resolve. Building it is cheap; parsing is what was saved;
* new embeddings are needed only for new chunk texts: the embedding cache is keyed by text.
"""

from __future__ import annotations

import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from codeatlas.core.models import Chunk, Repository
from codeatlas.index.pipeline import (
    IndexedFile,
    IndexStats,
    add_history,
    chunker_params,
    open_store,
    parse_file,
    read_manifest,
    write_index,
)
from codeatlas.ingest.chunker import Chunker
from codeatlas.ingest.git import GitReader
from codeatlas.ingest.history import is_ancestor, read_commits, touched_paths
from codeatlas.ingest.scan import read_source, source_entries
from codeatlas.ingest.symbols import extracted_from_json


@dataclass
class UpdateStats:
    index: IndexStats
    parsed: list[str]  # new or changed files, read and parsed again
    deleted: list[str]  # files gone since the old commit (a rename is a delete and an add)
    reused: int  # files taken from the old index
    blamed: int  # files whose history was computed again
    new_chunks: int  # chunks with no identical (path, name, text) before
    removed_chunks: int
    commits_added: int


def _key(chunk: Chunk) -> tuple[str, str, str]:
    return chunk.file_path, chunk.qualified_name, chunk.content_hash


def update_index(
    repo: Repository, old_commit: str, chunker: Chunker, home: Path | None = None
) -> UpdateStats:
    """Build the index of ``repo.indexed_commit`` from the existing index of ``old_commit``."""
    started = time.perf_counter()
    if old_commit == repo.indexed_commit:
        raise ValueError("old and new commit are the same")
    old = repo.model_copy(update={"indexed_commit": old_commit})
    manifest = read_manifest(old, chunker, home)
    if manifest is None:
        raise ValueError(f"no usable index of {old_commit[:12]}; run a full index first")
    if manifest["chunker_params"] != chunker_params(chunker):
        raise ValueError("the old index was chunked with other settings; run a full index")
    history = bool(manifest["history"])

    with open_store(old, chunker, home) as store:
        old_files = {f.path: f for f in store.iter_files()}
        old_extractions = store.load_extractions()
        old_chunks: dict[str, list[Chunk]] = {}
        for chunk in store.iter_chunks():
            old_chunks.setdefault(chunk.file_path, []).append(chunk)
        old_commits = list(store.iter_commits())

    root = Path(repo.local_path)
    ancestor = history and is_ancestor(root, old_commit, repo.indexed_commit)
    # None: the history was rewritten (or moved backwards), so no blame can be trusted
    touched = touched_paths(root, old_commit, repo.indexed_commit) if ancestor else None

    files: list[IndexedFile] = []
    parsed: list[str] = []
    blamed = 0
    history_seconds = 0.0
    commit_update = {"indexed_commit": repo.indexed_commit}
    with GitReader(root) as reader:
        for entry in source_entries(repo):
            before = old_files.get(entry.path)
            changed = before is None or before.blob_sha != entry.blob_sha
            if changed:
                found = read_source(repo, reader, entry)
                if found is None:
                    continue
                file = parse_file(chunker, *found)
                parsed.append(entry.path)
            else:
                assert before is not None
                data = old_extractions.get(entry.path)
                file = IndexedFile(
                    before.model_copy(update={"commit": repo.indexed_commit}),
                    [c.model_copy(update=commit_update) for c in old_chunks.get(entry.path, [])],
                    extracted_from_json(data) if data else None,
                )
            if history and (changed or touched is None or entry.path in touched):
                began = time.perf_counter()
                add_history(repo, file)
                history_seconds += time.perf_counter() - began
                blamed += 1
            files.append(file)

    log_started = time.perf_counter()
    commits = None
    added = 0
    if history:
        if ancestor:
            new = read_commits(root, repo.indexed_commit, since=old_commit)
            commits, added = old_commits + new, len(new)
        else:
            commits = read_commits(root, repo.indexed_commit)
            added = len({c.sha for c in commits} - {c.sha for c in old_commits})

    log_seconds = time.perf_counter() - log_started
    phases = {
        # includes loading the old index and asking git which commits touched what
        "parse": log_started - started - history_seconds,
        "history": history_seconds + log_seconds,
    }
    stats = write_index(repo, chunker, files, commits, started, home, phases)
    before_keys = {_key(c) for chunks in old_chunks.values() for c in chunks}
    after_keys = {_key(c) for f in files for c in f.chunks}
    kept = {f.source.path for f in files}
    return UpdateStats(
        index=stats,
        parsed=parsed,
        deleted=sorted(set(old_files) - kept),
        reused=len(files) - len(parsed),
        blamed=blamed,
        new_chunks=len(after_keys - before_keys),
        removed_chunks=len(before_keys - after_keys),
        commits_added=added,
    )


TABLES = ("meta", "files", "chunks", "extractions", "nodes", "edges", "commits")


def index_differences(first: Path, second: Path) -> list[str]:
    """Names of the tables that differ between two index databases (empty: identical)."""
    different = []
    with closing(sqlite3.connect(first)) as a, closing(sqlite3.connect(second)) as b:
        for table in TABLES:
            query = f"SELECT * FROM {table}"
            if sorted(map(repr, a.execute(query))) != sorted(map(repr, b.execute(query))):
                different.append(table)
    return different

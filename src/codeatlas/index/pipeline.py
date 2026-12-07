"""Indexing: repository -> files, chunks, graph and history -> SQLite.

``build_index`` reads everything. ``update_index`` (see ``incremental``) reuses an earlier
commit's index for the files that did not change. Both end in ``write_index``, so they produce
the same database from the same inputs.
"""

from __future__ import annotations

import json
import shutil
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

from codeatlas.core.models import Chunk, Commit, Repository, SourceFile
from codeatlas.core.paths import index_dir
from codeatlas.index.store import SCHEMA_VERSION, ChunkStore
from codeatlas.ingest.chunker import Chunker
from codeatlas.ingest.graph import build_graph
from codeatlas.ingest.history import blame, last_change, read_commits
from codeatlas.ingest.python_extractor import extract_python
from codeatlas.ingest.scan import iter_source_files
from codeatlas.ingest.symbols import ExtractedFile, extracted_to_json

DB_NAME = "index.sqlite"
MANIFEST_NAME = "manifest.json"


@dataclass
class IndexStats:
    files: int
    chunks: int
    files_with_syntax_errors: int
    chunks_by_kind: dict[str, int]
    nodes: int
    edges: dict[str, int]  # "<type>:<confidence>" -> count
    seconds: float
    commits: int = 0
    # seconds in "parse" (reading, chunking, extraction), "history" (blame, log) and
    # "write" (graph and database)
    phases: dict[str, float] = field(default_factory=dict)


@dataclass
class IndexedFile:
    """Everything one source file contributes to an index."""

    source: SourceFile
    chunks: list[Chunk]
    extracted: ExtractedFile | None  # None for languages without an extractor


def index_path(repo: Repository, chunker: Chunker, home: Path | None = None) -> Path:
    return index_dir(repo.id, repo.indexed_commit, chunker.name, home)


def chunker_params(chunker: Chunker) -> dict[str, object]:
    return {k: v for k, v in vars(chunker).items() if not k.startswith("_")}


def read_manifest(
    repo: Repository, chunker: Chunker, home: Path | None = None
) -> dict[str, object] | None:
    """The manifest of an index written by the current schema, else None."""
    path = index_path(repo, chunker, home) / MANIFEST_NAME
    if not path.exists():
        return None
    manifest: dict[str, object] = json.loads(path.read_text())
    return manifest if manifest.get("schema_version") == SCHEMA_VERSION else None


def index_exists(repo: Repository, chunker: Chunker, home: Path | None = None) -> bool:
    """True only for an index written by the current schema."""
    return read_manifest(repo, chunker, home) is not None


def parse_file(chunker: Chunker, source: SourceFile, text: str) -> IndexedFile:
    chunks = chunker.chunk_file(source, text)
    extracted = extract_python(text, source.path) if source.language == "python" else None
    return IndexedFile(source, chunks, extracted)


def add_history(repo: Repository, file: IndexedFile) -> None:
    """Tag each chunk with the newest commit that changed any of its lines."""
    if not file.chunks:
        return
    root = Path(repo.local_path)
    origins = blame(root, repo.indexed_commit, file.source.path)
    tagged = []
    for chunk in file.chunks:
        origin = last_change(root, origins, chunk.start_line, chunk.end_line)
        tagged.append(
            chunk.model_copy(
                update={
                    "last_modified_commit": origin.sha if origin else None,
                    "last_modified_author": origin.author if origin else None,
                }
            )
        )
    file.chunks = tagged


def write_index(
    repo: Repository,
    chunker: Chunker,
    files: Sequence[IndexedFile],
    commits: Sequence[Commit] | None,
    started: float,
    home: Path | None = None,
    phases: Mapping[str, float] | None = None,
) -> IndexStats:
    """Replace any index of this commit. ``commits=None`` means history was not collected."""
    writing = time.perf_counter()
    target = index_path(repo, chunker, home)
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)

    chunks = [c for f in files for c in f.chunks]
    extracted = [(f.source, f.extracted) for f in files if f.extracted is not None]
    # the graph needs every file before any name can be resolved
    nodes, edges = build_graph(extracted)
    with ChunkStore(target / DB_NAME) as store:
        store.save_repository(repo)
        store.upsert_files(f.source for f in files)
        store.upsert_chunks(chunks)
        store.save_extractions({s.path: extracted_to_json(e) for s, e in extracted})
        store.replace_graph(nodes, edges)
        store.save_commits(commits or [])

    stats = IndexStats(
        files=len(files),
        chunks=len(chunks),
        files_with_syntax_errors=sum(e.has_syntax_errors for _, e in extracted),
        chunks_by_kind=dict(sorted(Counter(c.kind.value for c in chunks).items())),
        nodes=len(nodes),
        edges=dict(sorted(Counter(f"{e.type}:{e.confidence}" for e in edges).items())),
        seconds=round(time.perf_counter() - started, 3),
        commits=len(commits or []),
    )
    done = {**(phases or {}), "write": time.perf_counter() - writing}
    stats.phases = {name: round(seconds, 4) for name, seconds in done.items()}
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "repository": repo.model_dump(),
        "chunker": chunker.name,
        "chunker_params": chunker_params(chunker),
        "history": commits is not None,
        "stats": asdict(stats),
    }
    # written last: an index without a manifest is treated as missing
    (target / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return stats


def build_index(
    repo: Repository, chunker: Chunker, home: Path | None = None, *, history: bool = True
) -> IndexStats:
    """Build (replacing any previous build) the index for ``repo`` at its pinned commit.
    ``history=False`` skips git blame and the commit log, which are slow on very large
    repositories."""
    started = time.perf_counter()
    files = [parse_file(chunker, source, text) for source, text in iter_source_files(repo)]
    parsed = time.perf_counter()
    commits = None
    if history:
        for file in files:
            add_history(repo, file)
        commits = read_commits(Path(repo.local_path), repo.indexed_commit)
    phases = {"parse": parsed - started, "history": time.perf_counter() - parsed}
    return write_index(repo, chunker, files, commits, started, home, phases)


def open_store(repo: Repository, chunker: Chunker, home: Path | None = None) -> ChunkStore:
    return ChunkStore(index_path(repo, chunker, home) / DB_NAME)

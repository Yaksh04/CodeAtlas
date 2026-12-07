"""SQLite metadata store: repository, files, chunks, and the code graph.

SQLite is the durable source of truth. Search structures (BM25, FAISS) are derived from it and
can always be rebuilt.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from types import TracebackType

from codeatlas.core.models import (
    Chunk,
    Commit,
    EdgeType,
    GraphEdge,
    GraphNode,
    Repository,
    SourceFile,
)

# Older indexes are rebuilt. 2 added the graph, 3 `tests` edges, 4 history and stored
# extractions. Bump this when the extractor's output changes: updates reuse it.
SCHEMA_VERSION = 4

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS files (
    path TEXT PRIMARY KEY, repository_id TEXT NOT NULL, language TEXT NOT NULL,
    blob_sha TEXT NOT NULL, commit_sha TEXT NOT NULL, n_lines INTEGER NOT NULL,
    is_test INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY, repository_id TEXT NOT NULL, file_path TEXT NOT NULL,
    language TEXT NOT NULL, kind TEXT NOT NULL, symbol_name TEXT,
    qualified_name TEXT NOT NULL, signature TEXT, docstring TEXT,
    parent_qualified_name TEXT, start_line INTEGER NOT NULL, end_line INTEGER NOT NULL,
    content TEXT NOT NULL, content_hash TEXT NOT NULL, part_index INTEGER NOT NULL,
    part_count INTEGER NOT NULL, indexed_commit TEXT NOT NULL, last_modified_commit TEXT,
    last_modified_author TEXT, is_test INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_file ON chunks(file_path);
CREATE INDEX IF NOT EXISTS chunks_symbol ON chunks(symbol_name);
CREATE TABLE IF NOT EXISTS nodes (
    id TEXT PRIMARY KEY, kind TEXT NOT NULL, qualified_name TEXT NOT NULL,
    file_path TEXT NOT NULL, start_line INTEGER NOT NULL, end_line INTEGER NOT NULL,
    is_test INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS edges (
    src TEXT NOT NULL, dst TEXT, dst_name TEXT NOT NULL, type TEXT NOT NULL,
    confidence TEXT NOT NULL, evidence_file TEXT NOT NULL, evidence_line INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS extractions (path TEXT PRIMARY KEY, data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS commits (
    sha TEXT PRIMARY KEY, author TEXT NOT NULL, date TEXT NOT NULL, subject TEXT NOT NULL,
    message TEXT NOT NULL, files TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS nodes_name ON nodes(qualified_name);
CREATE INDEX IF NOT EXISTS edges_src ON edges(src, type);
CREATE INDEX IF NOT EXISTS edges_dst ON edges(dst, type);
"""

_CHUNK_COLUMNS = tuple(Chunk.model_fields)
_NODE_COLUMNS = tuple(GraphNode.model_fields)
_EDGE_COLUMNS = tuple(GraphEdge.model_fields)
_EDGE_ORDER = "ORDER BY evidence_file, evidence_line, src, dst, dst_name"


class ChunkStore:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path)
        self._db.row_factory = sqlite3.Row
        self._db.executescript(_SCHEMA)
        self._db.execute(
            "INSERT OR IGNORE INTO meta VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),)
        )
        self._db.commit()

    def __enter__(self) -> ChunkStore:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._db.commit()
        self._db.close()

    # ------------------------------------------------------------- repository

    def save_repository(self, repo: Repository) -> None:
        self._db.execute(
            "INSERT OR REPLACE INTO meta VALUES ('repository', ?)", (repo.model_dump_json(),)
        )
        self._db.commit()

    def load_repository(self) -> Repository | None:
        row = self._db.execute("SELECT value FROM meta WHERE key = 'repository'").fetchone()
        return Repository.model_validate_json(row["value"]) if row else None

    # ------------------------------------------------------------------ files

    def upsert_files(self, files: Iterable[SourceFile]) -> None:
        self._db.executemany(
            "INSERT OR REPLACE INTO files VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    f.path,
                    f.repository_id,
                    f.language,
                    f.blob_sha,
                    f.commit,
                    f.n_lines,
                    int(f.is_test),
                )
                for f in files
            ],
        )
        self._db.commit()

    def iter_files(self) -> Iterator[SourceFile]:
        for row in self._db.execute("SELECT * FROM files ORDER BY path"):
            values = dict(row)
            values["commit"] = values.pop("commit_sha")
            yield SourceFile(**values)

    def count_files(self) -> int:
        return int(self._db.execute("SELECT COUNT(*) FROM files").fetchone()[0])

    # ----------------------------------------------------------------- chunks

    def upsert_chunks(self, chunks: Iterable[Chunk]) -> None:
        placeholders = ", ".join("?" * len(_CHUNK_COLUMNS))
        self._db.executemany(
            f"INSERT OR REPLACE INTO chunks ({', '.join(_CHUNK_COLUMNS)}) VALUES ({placeholders})",
            [tuple(getattr(c, col) for col in _CHUNK_COLUMNS) for c in chunks],
        )
        self._db.commit()

    def get_chunk(self, chunk_id: str) -> Chunk | None:
        row = self._db.execute("SELECT * FROM chunks WHERE id = ?", (chunk_id,)).fetchone()
        return Chunk(**dict(row)) if row else None

    def iter_chunks(self) -> Iterator[Chunk]:
        for row in self._db.execute("SELECT * FROM chunks ORDER BY file_path, start_line, id"):
            yield Chunk(**dict(row))

    def chunks_in_file(self, file_path: str) -> list[Chunk]:
        rows = self._db.execute(
            "SELECT * FROM chunks WHERE file_path = ? ORDER BY start_line, id", (file_path,)
        )
        return [Chunk(**dict(r)) for r in rows]

    def count_chunks(self) -> int:
        return int(self._db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])

    # ------------------------------------------------------------ extractions

    def save_extractions(self, extractions: Mapping[str, str]) -> None:
        """``{path: extracted_to_json(...)}``."""
        self._db.executemany(
            "INSERT OR REPLACE INTO extractions VALUES (?, ?)", sorted(extractions.items())
        )
        self._db.commit()

    def load_extractions(self) -> dict[str, str]:
        return {r["path"]: r["data"] for r in self._db.execute("SELECT * FROM extractions")}

    # ---------------------------------------------------------------- history

    def save_commits(self, commits: Iterable[Commit]) -> None:
        self._db.executemany(
            "INSERT OR REPLACE INTO commits VALUES (?, ?, ?, ?, ?, ?)",
            [(c.sha, c.author, c.date, c.subject, c.message, json.dumps(c.files)) for c in commits],
        )
        self._db.commit()

    def iter_commits(self) -> Iterator[Commit]:
        for row in self._db.execute("SELECT * FROM commits ORDER BY sha"):
            yield Commit(**{**dict(row), "files": tuple(json.loads(row["files"]))})

    def get_commit(self, sha: str) -> Commit | None:
        row = self._db.execute("SELECT * FROM commits WHERE sha = ?", (sha,)).fetchone()
        if row is None:
            return None
        return Commit(**{**dict(row), "files": tuple(json.loads(row["files"]))})

    # ------------------------------------------------------------------ graph

    def replace_graph(self, nodes: Iterable[GraphNode], edges: Iterable[GraphEdge]) -> None:
        self._db.execute("DELETE FROM nodes")
        self._db.execute("DELETE FROM edges")
        for table, columns, rows in (
            ("nodes", _NODE_COLUMNS, nodes),
            ("edges", _EDGE_COLUMNS, edges),
        ):
            marks = ", ".join("?" * len(columns))
            self._db.executemany(
                f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({marks})",
                [tuple(getattr(row, column) for column in columns) for row in rows],
            )
        self._db.commit()

    def get_node(self, node_id: str) -> GraphNode | None:
        row = self._db.execute("SELECT * FROM nodes WHERE id = ?", (node_id,)).fetchone()
        return GraphNode(**dict(row)) if row else None

    def iter_nodes(self) -> Iterator[GraphNode]:
        for row in self._db.execute("SELECT * FROM nodes ORDER BY id"):
            yield GraphNode(**dict(row))

    def find_nodes(self, name: str) -> list[GraphNode]:
        """Nodes whose qualified name is ``name`` or ends with ``.name``."""
        suffix = f".{name}"
        rows = self._db.execute(
            "SELECT * FROM nodes WHERE qualified_name = ? "
            "OR substr(qualified_name, -length(?)) = ? ORDER BY qualified_name, id",
            (name, suffix, suffix),
        )
        return [GraphNode(**dict(r)) for r in rows]

    def iter_edges(self, edge_type: EdgeType | None = None) -> Iterator[GraphEdge]:
        where = "WHERE type = ? " if edge_type else ""
        args = (edge_type.value,) if edge_type else ()
        for row in self._db.execute(f"SELECT * FROM edges {where}{_EDGE_ORDER}", args):
            yield GraphEdge(**dict(row))

    def edges_from(self, node_id: str, edge_type: EdgeType) -> list[GraphEdge]:
        rows = self._db.execute(
            f"SELECT * FROM edges WHERE src = ? AND type = ? {_EDGE_ORDER}",
            (node_id, edge_type.value),
        )
        return [GraphEdge(**dict(r)) for r in rows]

    def edges_to(self, node_id: str, edge_type: EdgeType) -> list[GraphEdge]:
        rows = self._db.execute(
            f"SELECT * FROM edges WHERE dst = ? AND type = ? {_EDGE_ORDER}",
            (node_id, edge_type.value),
        )
        return [GraphEdge(**dict(r)) for r in rows]

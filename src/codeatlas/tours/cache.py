"""Tours are kept beside the index they were built from, so there is one per commit and it
disappears when that index is rebuilt."""

from __future__ import annotations

from pathlib import Path

from pydantic import ValidationError

from codeatlas.core.models import Repository
from codeatlas.index.pipeline import DB_NAME
from codeatlas.index.store import ChunkStore
from codeatlas.tours.build import build_tour
from codeatlas.tours.model import TOUR_VERSION, Tour
from codeatlas.verify.checker import SourceAtCommit

TOUR_NAME = "tour.json"


def tour_from_index(index_dir: Path, repo: Repository) -> Tour:
    """Build the tour of an existing index. Uses no model."""
    with ChunkStore(index_dir / DB_NAME) as store:
        files = list(store.iter_files())
        chunks = list(store.iter_chunks())
        nodes = list(store.iter_nodes())
        edges = list(store.iter_edges())
        commits = list(store.iter_commits())
    source = SourceAtCommit(Path(repo.local_path), repo.indexed_commit)
    return build_tour(repo, files, chunks, nodes, edges, commits, source)


def save_tour(index_dir: Path, tour: Tour) -> Path:
    path = index_dir / TOUR_NAME
    path.write_text(tour.model_dump_json(indent=2), encoding="utf-8", newline="\n")
    return path


def load_tour(index_dir: Path) -> Tour | None:
    """The stored tour, unless there is none or an earlier generator wrote it."""
    try:
        tour = Tour.model_validate_json((index_dir / TOUR_NAME).read_text(encoding="utf-8"))
    except (OSError, ValidationError):
        return None
    return tour if tour.version == TOUR_VERSION else None

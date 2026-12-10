"""Everything the user interface needs from CodeAtlas, with no web framework in sight.

A ``Library`` reads the indexes already under the data directory. It never clones or indexes
anything: which repositories exist is decided on the command line, so a web page cannot make the
server fetch an address of its choosing.
"""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from codeatlas.agent.loop import Agent
from codeatlas.agent.routed import RoutedAnswerer
from codeatlas.agent.router import Route, route_question
from codeatlas.agent.tools import Toolbox
from codeatlas.answer.answerer import Answerer, Progress
from codeatlas.core.models import Answer, Chunk, EdgeType, GraphEdge, GraphNode, Query, Repository
from codeatlas.core.paths import data_home
from codeatlas.index.pipeline import DB_NAME, MANIFEST_NAME
from codeatlas.index.store import SCHEMA_VERSION, ChunkStore
from codeatlas.ingest.git import list_tree
from codeatlas.llm.base import LLM
from codeatlas.llm.factory import build_llm
from codeatlas.retrieve.base import Retriever
from codeatlas.retrieve.expand import ExpansionConfig, GraphExpansionRetriever
from codeatlas.retrieve.factory import RetrieverContext, build_retriever, retriever_entry
from codeatlas.retrieve.filters import check_filters
from codeatlas.retrieve.filters import search as filtered_search
from codeatlas.tours.cache import load_tour, tour_from_index
from codeatlas.tours.model import Tour
from codeatlas.verify.checker import CitationVerifier, SourceAtCommit

Mode = Literal["rag", "agent", "routed"]
CHUNKER = "ast"
MAX_FILE_LINES = 20_000
EVIDENCE_CHUNKS = 8
FLOW_EXPANSION = ExpansionConfig(edge_types=(EdgeType.CALLS,), direction="out", seeds=1, slots=2)

LLMFactory = Callable[[bool], AbstractContextManager[LLM]]  # argument: JSON mode


class NotFound(LookupError):
    """No such repository, file or definition."""


class RepositoryInfo(BaseModel):
    key: str  # "<repository id>@<first 12 characters of the commit>"
    repository_id: str
    commit: str
    url: str | None
    files: int
    chunks: int
    history: bool


@dataclass
class _Opened:
    repo: Repository
    chunks: dict[str, Chunk]
    nodes: list[GraphNode]
    edges: list[GraphEdge]
    files: list[str]  # every file in the commit, indexed or not
    source: SourceAtCommit
    directory: Path  # the index
    retrievers: dict[str, Retriever] = field(default_factory=dict)
    flow_retriever: Retriever | None = None
    tour: Tour | None = None  # built here when none is stored


class Library:
    def __init__(
        self,
        home: Path | None = None,
        *,
        llm_spec: str | None = None,
        llm_factory: LLMFactory | None = None,
        context: RetrieverContext | None = None,
    ) -> None:
        self.home = home or data_home()
        self._llm_factory: LLMFactory = llm_factory or (
            lambda json_mode: build_llm(llm_spec, self.home, json_mode=json_mode)
        )
        self._context = context or RetrieverContext()
        self._opened: dict[str, _Opened] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------ repositories

    def _manifests(self) -> dict[str, tuple[Path, dict[str, Any]]]:
        found: dict[str, tuple[Path, dict[str, Any]]] = {}
        for path in sorted(self.home.glob(f"indexes/*/*/{CHUNKER}/{MANIFEST_NAME}")):
            try:
                manifest = json.loads(path.read_text())
                if manifest.get("schema_version") != SCHEMA_VERSION:
                    continue
                repo = manifest["repository"]
                found[f"{repo['id']}@{repo['indexed_commit'][:12]}"] = (path.parent, manifest)
            except (OSError, ValueError, KeyError, TypeError):
                continue  # a broken index is simply not offered
        return found

    def repositories(self) -> list[RepositoryInfo]:
        return [
            RepositoryInfo(
                key=key,
                repository_id=manifest["repository"]["id"],
                commit=manifest["repository"]["indexed_commit"],
                url=manifest["repository"].get("url"),
                files=manifest["stats"]["files"],
                chunks=manifest["stats"]["chunks"],
                history=bool(manifest.get("history")),
            )
            for key, (_, manifest) in self._manifests().items()
        ]

    def _open(self, key: str) -> _Opened:
        with self._lock:
            if key not in self._opened:
                entry = self._manifests().get(key)  # only keys that were listed are accepted
                if entry is None:
                    raise NotFound(f"no index called {key!r}")
                directory, manifest = entry
                repo = Repository.model_validate(manifest["repository"])
                root = Path(repo.local_path)
                if not root.is_dir():
                    raise NotFound(f"the clone of {repo.id} is missing: {root}")
                with ChunkStore(directory / DB_NAME) as store:
                    chunks = {c.id: c for c in store.iter_chunks()}
                    nodes = list(store.iter_nodes())
                    edges = list(store.iter_edges())
                self._opened[key] = _Opened(
                    repo,
                    chunks,
                    nodes,
                    edges,
                    sorted(e.path for e in list_tree(root, repo.indexed_commit)),
                    SourceAtCommit(root, repo.indexed_commit),
                    directory,
                )
            return self._opened[key]

    # ------------------------------------------------------------------- files

    def files(self, key: str) -> list[str]:
        return self._open(key).files

    def file(self, key: str, path: str) -> dict[str, Any]:
        """A file as committed. Only paths listed in the commit can be read."""
        opened = self._open(key)
        if path not in opened.files:
            raise NotFound(f"no file {path!r} at this commit")
        lines = opened.source.lines(path)
        if lines is None or any("\0" in line for line in lines[:200]):
            raise NotFound(f"{path!r} is not a text file")
        return {
            "path": path,
            "text": "\n".join(lines[:MAX_FILE_LINES]),
            "lines": len(lines),
            "truncated": len(lines) > MAX_FILE_LINES,
        }

    # ------------------------------------------------------------------ search

    def _retriever(self, opened: _Opened, name: str) -> Retriever:
        if name not in opened.retrievers:
            kind, params = retriever_entry(name)
            opened.retrievers[name] = build_retriever(
                kind,
                params,
                opened.chunks.values(),
                replace(self._context, home=self.home, edges=opened.edges),
            )
        return opened.retrievers[name]

    def _flow_retriever(self, opened: _Opened, base: Retriever) -> Retriever:
        if opened.flow_retriever is None:
            opened.flow_retriever = GraphExpansionRetriever(
                base, opened.chunks.values(), opened.edges, FLOW_EXPANSION
            )
        return opened.flow_retriever

    def describe_results(self, key: str, results: list[Any]) -> list[dict[str, Any]]:
        """Retrieval results with the code they point at and how each was found."""
        chunks = self._open(key).chunks
        described = []
        for result in results:
            chunk = chunks[result.chunk_id]
            steps = [
                {
                    "stage": step.stage,
                    "score": step.score,
                    "via": step.via_edge,
                    "from": _short_name(step.from_chunk_id, chunks),
                }
                for step in result.provenance
            ]
            described.append(
                {
                    "rank": result.rank,
                    "file_path": chunk.file_path,
                    "start_line": chunk.start_line,
                    "end_line": chunk.end_line,
                    "name": chunk.qualified_name,
                    "kind": chunk.kind.value,
                    "found_by": steps,
                }
            )
        return described

    def search(
        self,
        key: str,
        text: str,
        k: int = 10,
        retriever: str = "callers",
        filters: dict[str, str] | None = None,
    ) -> list[dict[str, Any]]:
        """Raises ``ValueError`` for an unknown filter (see ``retrieve.filters``)."""
        opened = self._open(key)
        query = Query(text=text, repo_id=opened.repo.id, filters=filters or {})
        check_filters(query.filters)
        results = filtered_search(self._retriever(opened, retriever), opened.chunks, query, k)
        return self.describe_results(key, results)

    # ------------------------------------------------------------------- graph

    def graph(self, key: str) -> tuple[list[GraphNode], list[GraphEdge]]:
        opened = self._open(key)
        return opened.nodes, opened.edges

    # -------------------------------------------------------------------- tour

    def tour(self, key: str) -> Tour:
        """The tour stored by ``codeatlas tour`` (which may have a model's wording), else one
        built now. The server never asks a model to write a tour."""
        opened = self._open(key)
        stored = load_tour(opened.directory)
        if stored is not None:
            return stored
        if opened.tour is None:
            opened.tour = tour_from_index(opened.directory, opened.repo)
        return opened.tour

    # --------------------------------------------------------------------- ask

    def ask(
        self, key: str, question: str, mode: Mode = "rag", progress: Progress | None = None
    ) -> Answer:
        opened = self._open(key)
        retriever = self._retriever(opened, "callers")
        if mode == "rag" and route_question(question).route is Route.FLOW:
            retriever = self._flow_retriever(opened, retriever)
        verifier = CitationVerifier(opened.source, opened.nodes)
        with self._llm_factory(False) as llm:
            answerer = Answerer(
                opened.repo,
                retriever,
                opened.chunks,
                llm,
                verifier,
                opened.source,
                k=EVIDENCE_CHUNKS,
            )
            if mode == "rag":
                return answerer.ask(question, progress)
            with self._llm_factory(True) as agent_llm:
                toolbox = Toolbox(
                    opened.repo,
                    retriever,
                    opened.chunks,
                    opened.nodes,
                    opened.edges,
                    opened.source,
                    line_history=True,
                    search_filters=True,
                )
                agent = Agent(agent_llm, toolbox, verifier)
                if mode == "agent":
                    return agent.ask(question, progress)
                return RoutedAnswerer(answerer, agent, toolbox).ask(question, progress)


def _short_name(chunk_or_node_id: str | None, chunks: dict[str, Chunk]) -> str | None:
    """A readable name for the code a provenance step came from."""
    if chunk_or_node_id is None:
        return None
    if chunk_or_node_id in chunks:
        return chunks[chunk_or_node_id].qualified_name
    match = re.fullmatch(r"[^:]+:[^:]+:(.+)#\d+", chunk_or_node_id)
    return match[1] if match else chunk_or_node_id

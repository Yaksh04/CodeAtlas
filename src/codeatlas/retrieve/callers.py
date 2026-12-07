"""For "who calls X" questions, put the call sites the code graph knows about first.

Search ranks the *definition* of ``X`` highly, because the question names it; the answer is the
code that calls it, which often shares no words with the question. The graph already knows those
callers. Every other kind of question passes through to the base retriever untouched.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from typing import Any

from codeatlas.agent.router import Route, route_question
from codeatlas.core.models import (
    Chunk,
    ChunkKind,
    Confidence,
    EdgeType,
    GraphEdge,
    Provenance,
    Query,
    RetrievalResult,
)
from codeatlas.retrieve.base import Retriever
from codeatlas.retrieve.expand import node_id_for_chunk
from codeatlas.verify.citations import mentioned_symbols

_USES = (EdgeType.CALLS, EdgeType.INHERITS)
_DEFINITIONS = (ChunkKind.FUNCTION, ChunkKind.METHOD, ChunkKind.CLASS)


class CallersRetriever:
    name = "callers"

    def __init__(
        self,
        base: Retriever,
        chunks: Iterable[Chunk],
        edges: Iterable[GraphEdge],
        *,
        reserve: int = 2,
    ) -> None:
        if reserve < 0:
            raise ValueError("reserve must be 0 or more")
        self.base = base
        self.reserve = reserve  # places that always stay with the base ranking
        self._targets: dict[str, tuple[str, str]] = {}  # node id -> (qualified name, file)
        self._in_file: dict[str, list[Chunk]] = defaultdict(list)
        for chunk in sorted(chunks, key=lambda c: (c.file_path, c.start_line, c.id)):
            self._in_file[chunk.file_path].append(chunk)
            node = node_id_for_chunk(chunk)
            if node is not None and chunk.kind in _DEFINITIONS:
                self._targets[node] = (chunk.qualified_name, chunk.file_path)
        self._uses: dict[str, list[GraphEdge]] = defaultdict(list)  # target node -> edges in
        for edge in edges:
            if edge.type in _USES and edge.dst is not None:
                self._uses[edge.dst].append(edge)
        self.embeddings_computed = base.embeddings_computed
        self.stats: dict[str, Any] = {"callers": {"reserve": reserve}, "base": base.stats}

    def _chunk_at(self, path: str, line: int) -> Chunk | None:
        """The smallest chunk holding the line."""
        holding = [c for c in self._in_file.get(path, []) if c.start_line <= line <= c.end_line]
        return min(holding, key=lambda c: (c.end_line - c.start_line, c.id)) if holding else None

    def callers(self, text: str) -> list[tuple[Chunk, GraphEdge]]:
        """Chunks that call or inherit from a name in ``text``; best first, each chunk once."""
        found: dict[str, tuple[Chunk, GraphEdge]] = {}
        for symbol in mentioned_symbols(text):
            targets = {
                node
                for node, (qualified, _) in self._targets.items()
                if qualified == symbol or qualified.endswith(f".{symbol}")
            }
            sites = []
            for edge in (e for node in targets for e in self._uses.get(node, [])):
                chunk = self._chunk_at(edge.evidence_file, edge.evidence_line)
                if chunk is None or node_id_for_chunk(chunk) in targets:  # recursion
                    continue
                sites.append((chunk, edge))
            sites.sort(
                key=lambda s: (
                    s[1].confidence is not Confidence.RESOLVED,
                    s[0].is_test,
                    s[1].evidence_file,
                    s[1].evidence_line,
                    s[1].dst or "",
                )
            )
            for chunk, edge in sites:
                found.setdefault(chunk.id, (chunk, edge))
        return list(found.values())

    def retrieve(self, query: Query, k: int) -> list[RetrievalResult]:
        base = self.base.retrieve(query, k)
        if route_question(query.text).route is not Route.REFERENCES:
            return base
        picked = self.callers(query.text)[: max(0, k - self.reserve)]
        if not picked:
            return base
        score = base[0].score if base else 0.0
        earlier = {r.chunk_id: r.provenance for r in base}
        ordered = [
            RetrievalResult(
                chunk_id=chunk.id,
                score=score,
                rank=1,  # renumbered below
                stage="callers",
                provenance=[
                    *earlier.get(chunk.id, []),
                    Provenance(
                        stage="callers",
                        score=score,
                        via_edge=f"{edge.type.value}:in",
                        from_chunk_id=edge.dst,
                    ),
                ],
            )
            for chunk, edge in picked
        ]
        taken = {r.chunk_id for r in ordered}
        ordered += [r for r in base if r.chunk_id not in taken]
        return [r.model_copy(update={"rank": i}) for i, r in enumerate(ordered[:k], start=1)]

"""Graph expansion: let code that is structurally connected to a good hit enter the results.

Why a fixed number of places instead of mixing scores: a neighbour has no score comparable with
BM25 or cosine similarity. So the base ranking keeps its first ``k - slots`` places untouched
and graph neighbours may take the last ``slots``. That makes the experiment a clean question:
*are neighbours of the top hits better than the base retriever's next-best results?*

Which neighbours: for each of the top ``seeds`` results, its neighbours are ordered by distance,
then confidence, then how highly the base retriever also ranked them (a query-relevance
signal). Seeds take turns, so one heavily-connected function cannot fill every place.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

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
from codeatlas.ingest.graph import module_node_id
from codeatlas.retrieve.base import Retriever


class ExpansionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    edge_types: tuple[EdgeType, ...] = (EdgeType.CALLS, EdgeType.DEFINES)
    direction: Literal["out", "in", "both"] = "both"  # "in": callers, "out": callees
    depth: int = Field(default=1, ge=1, le=3)
    confidences: tuple[Confidence, ...] = (Confidence.RESOLVED,)
    seeds: int = Field(default=5, ge=1)
    slots: int = Field(default=3, ge=0)
    candidates: int = Field(default=50, ge=1)  # how deep the base ranking is read


def node_id_for_chunk(chunk: Chunk) -> str | None:
    """The graph node a chunk belongs to; None for fixed windows, which have no structure."""
    if chunk.kind is ChunkKind.FIXED_WINDOW:
        return None
    if chunk.kind is ChunkKind.MODULE_BLOCK:
        return module_node_id(chunk.repository_id, chunk.file_path)
    return re.sub(r"\.p\d+$", "", chunk.id) if chunk.part_count > 1 else chunk.id


@dataclass(frozen=True)
class Neighbour:
    node_id: str
    distance: int
    confidence: Confidence
    via: str  # "<edge type>:<out|in>" of the last step


class GraphExpansionRetriever:
    name = "graph"

    def __init__(
        self,
        base: Retriever,
        chunks: Iterable[Chunk],
        edges: Iterable[GraphEdge],
        config: ExpansionConfig | None = None,
    ) -> None:
        self.base = base
        self.config = config or ExpansionConfig()
        ordered = sorted(chunks, key=lambda c: (c.file_path, c.start_line, c.part_index, c.id))
        self._node_of: dict[str, str] = {}  # chunk id -> node id
        self._chunk_of: dict[str, str] = {}  # node id -> its first chunk
        for chunk in ordered:
            node = node_id_for_chunk(chunk)
            if node is not None:
                self._node_of[chunk.id] = node
                self._chunk_of.setdefault(node, chunk.id)

        self._adjacent: dict[str, list[tuple[str, Confidence, str]]] = defaultdict(list)
        used = 0
        for edge in edges:
            if (
                edge.dst is None
                or edge.type not in self.config.edge_types
                or edge.confidence not in self.config.confidences
            ):
                continue
            used += 1
            if self.config.direction in ("out", "both"):
                self._adjacent[edge.src].append((edge.dst, edge.confidence, f"{edge.type}:out"))
            if self.config.direction in ("in", "both"):
                self._adjacent[edge.dst].append((edge.src, edge.confidence, f"{edge.type}:in"))

        self.embeddings_computed = base.embeddings_computed
        self.stats: dict[str, Any] = {
            "expansion": self.config.model_dump(mode="json"),
            "edges_used": used,
            "base": base.stats,
        }

    def neighbours(self, node_id: str) -> list[Neighbour]:
        """Breadth first to ``depth``; each node once, at its shortest distance, preferring a
        resolved edge over an ambiguous one."""
        found: dict[str, Neighbour] = {}
        frontier = [node_id]
        for distance in range(1, self.config.depth + 1):
            steps = sorted(
                (step for node in frontier for step in self._adjacent.get(node, [])),
                key=lambda s: (s[1] is not Confidence.RESOLVED, s[0], s[2]),
            )
            frontier = []
            for target, confidence, via in steps:
                if target != node_id and target not in found:
                    found[target] = Neighbour(target, distance, confidence, via)
                    frontier.append(target)
        return list(found.values())

    def retrieve(self, query: Query, k: int) -> list[RetrievalResult]:
        base = self.base.retrieve(query, max(self.config.candidates, k))
        slots = min(self.config.slots, k)
        kept = base[: k - slots]
        kept_ids = {r.chunk_id for r in kept}
        base_rank = {r.chunk_id: r.rank for r in base}

        queues: list[list[tuple[str, Neighbour, RetrievalResult]]] = []
        for seed in base[: self.config.seeds]:
            node = self._node_of.get(seed.chunk_id)
            if node is None:
                continue
            candidates = [
                (self._chunk_of[n.node_id], n, seed)
                for n in self.neighbours(node)
                if n.node_id in self._chunk_of and self._chunk_of[n.node_id] not in kept_ids
            ]
            candidates.sort(
                key=lambda c: (
                    c[1].distance,
                    c[1].confidence is not Confidence.RESOLVED,
                    base_rank.get(c[0], math.inf),
                    c[0],
                )
            )
            queues.append(candidates)

        picked: dict[str, tuple[Neighbour, RetrievalResult]] = {}
        turn = 0
        while len(picked) < slots and any(turn < len(q) for q in queues):
            for queue in queues:
                if len(picked) < slots and turn < len(queue):
                    chunk_id, neighbour, seed = queue[turn]
                    picked.setdefault(chunk_id, (neighbour, seed))
            turn += 1

        by_id = {r.chunk_id: r for r in base}
        ordered = list(kept)
        for chunk_id, (neighbour, seed) in picked.items():
            earlier = by_id[chunk_id].provenance if chunk_id in by_id else []
            step = Provenance(
                stage="graph",
                score=seed.score,
                via_edge=neighbour.via,
                from_chunk_id=seed.chunk_id,
            )
            ordered.append(
                RetrievalResult(
                    chunk_id=chunk_id,
                    score=seed.score,
                    rank=1,  # renumbered below
                    stage="graph",
                    provenance=[*earlier, step],
                )
            )
        taken = {r.chunk_id for r in ordered}
        ordered += [r for r in base if r.chunk_id not in taken]  # unused places
        return [r.model_copy(update={"rank": i}) for i, r in enumerate(ordered[:k], start=1)]

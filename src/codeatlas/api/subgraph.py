"""The part of the code graph worth drawing for one answer, or around one definition.

Every node and edge comes from the stored graph; nothing is inferred for the picture. Edges keep
their confidence and the line that is the evidence for them, so the interface can show both.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from codeatlas.core.models import (
    Citation,
    Confidence,
    EdgeType,
    GraphEdge,
    GraphNode,
    NodeKind,
    VerifiedCitation,
)

MAX_NODES = 40
NEIGHBOURS = 12  # in each direction
SHOWN_TYPES = (EdgeType.CALLS, EdgeType.INHERITS)

Span = Citation | VerifiedCitation


def _innermost(nodes: Sequence[GraphNode], span: Span) -> list[GraphNode]:
    """The definitions a span covers; else the smallest definition around it."""
    here = [n for n in nodes if n.file_path == span.file_path and n.kind is not NodeKind.MODULE]
    inside = [n for n in here if span.start_line <= n.start_line and n.end_line <= span.end_line]
    if inside:
        return inside
    around = [n for n in here if n.start_line <= span.start_line and span.end_line <= n.end_line]
    if around:
        return [min(around, key=lambda n: (n.end_line - n.start_line, n.id))]
    # module-level code: the file itself
    return [n for n in nodes if n.file_path == span.file_path and n.kind is NodeKind.MODULE]


def _overlaps(node: GraphNode, span: Span) -> bool:
    return (
        node.file_path == span.file_path
        and node.start_line <= span.end_line
        and span.start_line <= node.end_line
    )


def _picture(
    nodes: Sequence[GraphNode], edges: Iterable[GraphEdge], marks: dict[str, str]
) -> dict[str, Any]:
    chosen = {n.id for n in nodes}
    best: dict[tuple[str, str, str], GraphEdge] = {}
    for edge in edges:
        if edge.type not in SHOWN_TYPES or edge.dst is None:
            continue
        if edge.src not in chosen or edge.dst not in chosen or edge.src == edge.dst:
            continue
        key = (edge.src, edge.dst, edge.type.value)
        old = best.get(key)
        if old is None or (
            old.confidence is not Confidence.RESOLVED and edge.confidence is Confidence.RESOLVED
        ):
            best[key] = edge
    return {
        "nodes": [
            {
                "id": n.id,
                "name": n.qualified_name,
                "kind": n.kind.value,
                "file_path": n.file_path,
                "start_line": n.start_line,
                "end_line": n.end_line,
                "mark": marks.get(n.id, "related"),
            }
            for n in nodes
        ],
        "edges": [
            {
                "source": src,
                "target": dst,
                "type": kind,
                "confidence": edge.confidence.value,
                "file_path": edge.evidence_file,
                "line": edge.evidence_line,
            }
            for (src, dst, kind), edge in sorted(best.items())
        ],
    }


def answer_graph(
    nodes: Sequence[GraphNode],
    edges: Sequence[GraphEdge],
    evidence: Sequence[Citation],
    citations: Sequence[VerifiedCitation],
) -> dict[str, Any]:
    """Definitions the answer cited (``cited``) or was shown (``shown``), and the edges among
    them. Cited ones are kept first when there are too many."""
    passing = [c for c in citations if c.passed]
    marks: dict[str, str] = {}
    ordered: dict[str, GraphNode] = {}
    for span in passing:
        for node in _innermost(nodes, span):
            if _overlaps(node, span):
                ordered.setdefault(node.id, node)
                marks[node.id] = "cited"
    for shown in evidence:
        for node in _innermost(nodes, shown):
            ordered.setdefault(node.id, node)
            marks.setdefault(node.id, "shown")
    return _picture(list(ordered.values())[:MAX_NODES], edges, marks)


def neighbourhood(
    nodes: Sequence[GraphNode], edges: Sequence[GraphEdge], node_id: str
) -> dict[str, Any] | None:
    """One definition with its callers, callees, bases and subclasses (certain ones first)."""
    by_id = {n.id: n for n in nodes}
    if node_id not in by_id:
        return None

    def ranked(found: Iterable[tuple[GraphEdge, str]]) -> tuple[list[str], int]:
        """The ids to draw, and how many more there are."""
        order = sorted(
            found,
            key=lambda pair: (
                pair[0].confidence is not Confidence.RESOLVED,
                by_id[pair[1]].is_test,
                by_id[pair[1]].qualified_name,
                pair[1],
            ),
        )
        every = list(dict.fromkeys(other for _, other in order))
        return every[:NEIGHBOURS], max(0, len(every) - NEIGHBOURS)

    relevant = [e for e in edges if e.type in SHOWN_TYPES and e.dst is not None]
    into, more_callers = ranked(
        (e, e.src) for e in relevant if e.dst == node_id and e.src != node_id
    )
    out, more_callees = ranked(
        (e, e.dst) for e in relevant if e.src == node_id and e.dst is not None and e.dst != node_id
    )
    chosen = list(dict.fromkeys([node_id, *into, *out]))
    marks = {node_id: "focus"}
    marks.update({other: "caller" for other in into})
    marks.update({other: "callee" for other in out if other not in marks})
    picture = _picture([by_id[i] for i in chosen], relevant, marks)
    picture["not_shown"] = {"callers": more_callers, "callees": more_callees}
    return picture

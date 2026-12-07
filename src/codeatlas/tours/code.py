"""The view of the code graph that tours use: library code and the calls it surely makes.

Only ``resolved`` calls are followed: a walkthrough presents each step as fact, and ambiguous
calls were right in library code only about half the time when labelled.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable, Sequence

from codeatlas.core.models import Confidence, EdgeType, GraphEdge, GraphNode, NodeKind
from codeatlas.verify.checker import SourceAtCommit

MAX_DEPTH = 6
NOT_LIBRARY = frozenset({"docs", "doc", "examples", "example", "tests", "test", "benchmarks"})

_DEFINITION = re.compile(r"^\s*(?:async\s+def|def|class)\b")


def is_library(node: GraphNode) -> bool:
    folders = node.file_path.split("/")[:-1]
    return not node.is_test and not NOT_LIBRARY.intersection(folders)


def short_name(qualified_name: str) -> str:
    return qualified_name.rsplit(".", 1)[-1]


class CallGraph:
    """Library definitions, what each defines, and the calls between them.

    A call to a class is followed into its ``__init__``. Calls made by applying a decorator are
    left out: they happen when the module is loaded, not when the decorated function runs.
    """

    def __init__(
        self,
        nodes: Iterable[GraphNode],
        edges: Sequence[GraphEdge],
        source: SourceAtCommit,
    ) -> None:
        self._source = source
        self.nodes = {n.id: n for n in nodes if is_library(n)}
        self.children: dict[str, list[str]] = defaultdict(list)
        self.bases: dict[str, list[str]] = defaultdict(list)
        found: dict[str, dict[str, int]] = defaultdict(dict)  # caller -> callee -> first line
        for edge in edges:
            if edge.dst not in self.nodes or edge.src not in self.nodes or edge.dst is None:
                continue
            if edge.confidence is not Confidence.RESOLVED:
                continue
            if edge.type is EdgeType.DEFINES:
                self.children[edge.src].append(edge.dst)
            elif edge.type is EdgeType.INHERITS:
                self.bases[edge.src].append(edge.dst)
            elif edge.type is EdgeType.CALLS and edge.src != edge.dst:
                if edge.evidence_line < self.definition_line(edge.src):
                    continue
                lines = found[edge.src]
                lines[edge.dst] = min(edge.evidence_line, lines.get(edge.dst, edge.evidence_line))
        self._calls = {
            src: sorted(((line, dst) for dst, line in targets.items()))
            for src, targets in found.items()
        }
        self._reach: dict[str, frozenset[str]] = {}

    def definition_line(self, node_id: str) -> int:
        """The ``def``/``class`` line: after any decorators."""
        node = self.nodes[node_id]
        if node.kind is NodeKind.MODULE:
            return node.start_line
        lines = self._source.lines(node.file_path) or []
        for number in range(node.start_line, min(node.end_line, len(lines)) + 1):
            if _DEFINITION.match(lines[number - 1]):
                return number
        return node.start_line

    def method(self, class_id: str, name: str) -> str | None:
        """``name`` on the class or, breadth first, on its bases."""
        queue, seen = [class_id], set()
        while queue:
            current = queue.pop(0)
            if current in seen:
                continue
            seen.add(current)
            for child in self.children.get(current, []):
                if short_name(self.nodes[child].qualified_name) == name:
                    return child
            queue.extend(self.bases.get(current, []))
        return None

    def calls(self, node_id: str) -> list[tuple[int, str, str]]:
        """``(line, caller, callee)`` in line order. For a class, the calls of its
        ``__init__``, which is then the caller."""
        caller = node_id
        if self.nodes[node_id].kind is NodeKind.CLASS:
            init = self.method(node_id, "__init__")
            if init is None:
                return []
            caller = init
        return [(line, caller, dst) for line, dst in self._calls.get(caller, []) if dst != node_id]

    def reach(self, node_id: str) -> frozenset[str]:
        """Definitions reachable from here in at most ``MAX_DEPTH`` calls, itself excluded."""
        if node_id not in self._reach:
            seen = {node_id}
            frontier = [node_id]
            for _ in range(MAX_DEPTH):
                frontier = [
                    dst
                    for current in frontier
                    for _, _, dst in self.calls(current)
                    if dst not in seen and not seen.add(dst)  # type: ignore[func-returns-value]
                ]
            self._reach[node_id] = frozenset(seen - {node_id})
        return self._reach[node_id]


def pagerank(
    nodes: Sequence[str],
    weights: dict[tuple[str, str], float],
    *,
    damping: float = 0.85,
    iterations: int = 100,
) -> dict[str, float]:
    """Power iteration on a weighted directed graph; rank flows along each edge's direction.
    Nodes with no outgoing edge share their rank with everyone."""
    ordered = sorted(nodes)
    if not ordered:
        return {}
    known = set(ordered)
    out: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for (source, target), weight in sorted(weights.items()):
        if source in known and target in known and source != target:
            out[source].append((target, weight))
    totals = {source: sum(w for _, w in targets) for source, targets in out.items()}
    count = len(ordered)
    rank = {node: 1.0 / count for node in ordered}
    for _ in range(iterations):
        idle = sum(rank[node] for node in ordered if node not in out)
        base = (1.0 - damping) / count + damping * idle / count
        following = {node: base for node in ordered}
        for source in ordered:
            for target, weight in out.get(source, []):
                following[target] += damping * rank[source] * weight / totals[source]
        rank = following
    return rank

"""Where a reader (or a request) can enter the program.

| kind      | found by                                                                  |
|-----------|---------------------------------------------------------------------------|
| main      | a function called ``main``                                                |
| command   | a decorator ending ``command`` or ``group`` (click, typer, Flask's CLI)   |
| route     | a decorator such as ``app.route`` or ``router.get`` with a ``"/..."`` path |
| script    | a module with an ``if __name__ == "__main__"`` block, or one that runs    |
|           | code at import and that nothing imports                                   |
| api       | a name a top-level package re-exports; for a class its public methods     |

These are textual and structural rules, not knowledge of any framework's behaviour: unusual
ways of registering handlers are missed.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath

from codeatlas.core.models import EdgeType, GraphEdge, NodeKind
from codeatlas.tours.code import CallGraph, short_name
from codeatlas.tours.model import EntryKind
from codeatlas.verify.checker import SourceAtCommit

_DECORATOR = re.compile(
    r"^\s*@\s*(?P<name>[A-Za-z_][\w.]*)\s*(?:\(\s*(?P<quote>[\"'])(?P<first>.*?)(?P=quote))?",
    re.MULTILINE,
)
_ROUTE_VERBS = frozenset({"route", "get", "post", "put", "patch", "delete", "websocket"})
_COMMANDS = frozenset({"command", "group"})
_MAIN_GUARD = re.compile(r"^if\s+__name__\s*==\s*[\"']__main__[\"']", re.MULTILINE)
# when one definition qualifies twice, the more specific reason is kept
_PRIORITY: dict[EntryKind, int] = {"route": 0, "command": 1, "main": 2, "script": 3, "api": 4}


@dataclass(frozen=True)
class EntryPoint:
    node_id: str
    kind: EntryKind
    why: str


def _decorators(graph: CallGraph, source: SourceAtCommit, node_id: str) -> list[tuple[str, str]]:
    """``(name, first string argument or "")`` of every decorator on a definition."""
    node = graph.nodes[node_id]
    lines = source.lines(node.file_path) or []
    head = "\n".join(lines[node.start_line - 1 : graph.definition_line(node_id) - 1])
    return [(m["name"], m["first"] or "") for m in _DECORATOR.finditer(head)]


def _from_decorators(
    graph: CallGraph, source: SourceAtCommit, node_id: str
) -> list[tuple[EntryKind, str]]:
    found: list[tuple[EntryKind, str]] = []
    for name, first in _decorators(graph, source, node_id):
        last = short_name(name)
        if "." in name and last in _ROUTE_VERBS and first.startswith("/"):
            found.append(("route", f"handles the route {first}"))
        elif last in _COMMANDS:
            found.append(("command", f"a command-line command (@{name})"))
    return found


def _public_api(graph: CallGraph, edges: Sequence[GraphEdge]) -> list[EntryPoint]:
    packages = {
        PurePosixPath(n.file_path).parent: n
        for n in graph.nodes.values()
        if n.kind is NodeKind.MODULE and PurePosixPath(n.file_path).name == "__init__.py"
    }
    top = {node.id: node for folder, node in packages.items() if folder.parent not in packages}
    exported: dict[str, str] = {}  # node -> package
    for edge in edges:
        if edge.type is EdgeType.IMPORTS and edge.src in top and edge.dst in graph.nodes:
            exported.setdefault(edge.dst or "", top[edge.src].qualified_name)
    found = []
    for node_id, package in exported.items():
        node = graph.nodes[node_id]
        if node.kind is NodeKind.CLASS:
            names: set[str] = set()
            queue, seen = [node_id], set()
            while queue:  # own methods first, then those of base classes
                current = queue.pop(0)
                if current in seen:
                    continue
                seen.add(current)
                for child in graph.children.get(current, []):
                    method = graph.nodes[child]
                    name = short_name(method.qualified_name)
                    public = name == "__call__" or not name.startswith("_")
                    if method.kind is NodeKind.FUNCTION and public and name not in names:
                        names.add(name)
                        owner = short_name(node.qualified_name)
                        why = f"a method of {owner}, which {package} exports"
                        found.append(EntryPoint(child, "api", why))
                queue.extend(graph.bases.get(current, []))
        elif node.kind is NodeKind.FUNCTION:
            found.append(EntryPoint(node_id, "api", f"exported by the package {package}"))
    return found


def find_entry_points(
    graph: CallGraph, edges: Sequence[GraphEdge], source: SourceAtCommit
) -> list[EntryPoint]:
    """One entry per definition, in a stable order."""
    imported = {
        edge.dst
        for edge in edges
        if edge.type is EdgeType.IMPORTS and edge.src in graph.nodes and edge.dst in graph.nodes
    }
    imported_files = {graph.nodes[i or ""].file_path for i in imported}
    found: list[EntryPoint] = []
    for node_id, node in graph.nodes.items():
        if node.kind is NodeKind.MODULE:
            if not graph.calls(node_id):
                continue
            text = "\n".join(source.lines(node.file_path) or [])
            if _MAIN_GUARD.search(text):
                found.append(EntryPoint(node_id, "script", "runs when the file is executed"))
            elif (
                node.file_path not in imported_files
                and PurePosixPath(node.file_path).name != "__init__.py"
            ):
                found.append(
                    EntryPoint(node_id, "script", "runs code when loaded and nothing imports it")
                )
        elif node.kind is NodeKind.FUNCTION:
            for kind, why in _from_decorators(graph, source, node_id):
                found.append(EntryPoint(node_id, kind, why))
            if short_name(node.qualified_name) == "main":
                found.append(EntryPoint(node_id, "main", "a function called main"))
    found += _public_api(graph, edges)
    best: dict[str, EntryPoint] = {}
    for entry in found:
        old = best.get(entry.node_id)
        if old is None or _PRIORITY[entry.kind] < _PRIORITY[old.kind]:
            best[entry.node_id] = entry
    return [best[node_id] for node_id in sorted(best)]

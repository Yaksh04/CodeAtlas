"""Build the code graph: ``defines``, ``imports``, ``inherits``, ``calls`` and ``tests`` edges.

A ``tests`` edge is derived from a call made by a test function into non-test code; it inherits
that call's confidence.

Resolution is by names only, with no type inference, and every edge says how it was found:

| written as              | how the target is found                                  | confidence |
|-------------------------|----------------------------------------------------------|------------|
| ``f()``                 | enclosing imports, then the module's defs and imports    | resolved   |
| ``mod.f()``, ``C.m()``  | follow the import or class, including re-exports         | resolved   |
| ``self.m()``            | the class and its bases                                  | resolved   |
|                         | ...plus every subclass that overrides ``m``              | ambiguous  |
| ``super().m()``         | the bases only                                           | resolved   |
| ``obj.m()`` (any other) | all methods called ``m``, if there are at most 5         | ambiguous  |
| anything else           | no target; the written name is kept                      | unresolved |

Deliberately conservative: a name bound locally in the function is not looked up globally,
methods that builtin types also have (``get``, ``items``, ``join``...) are never guessed from an
unknown receiver, and calls to builtins produce no edge at all.
"""

from __future__ import annotations

import builtins
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from codeatlas.core.ids import chunk_id
from codeatlas.core.models import (
    ChunkKind,
    Confidence,
    EdgeType,
    GraphEdge,
    GraphNode,
    NodeKind,
    SourceFile,
)
from codeatlas.ingest.symbols import CallSite, ExtractedFile, Symbol

MAX_CANDIDATES = 5
_BUILTINS = frozenset(dir(builtins))
_BUILTIN_METHODS = frozenset(
    name for builtin in (str, bytes, list, dict, set, tuple, int, float) for name in dir(builtin)
)

Target = tuple[Confidence, str | None]  # (confidence, qualified name of the target)
_UNRESOLVED: list[Target] = [(Confidence.UNRESOLVED, None)]


def module_node_id(repo_id: str, file_path: str) -> str:
    return f"{repo_id}:{file_path}"


@dataclass(frozen=True)
class _Definition:
    node: GraphNode
    symbol: Symbol
    module: str


class _Builder:
    def __init__(self, files: Sequence[tuple[SourceFile, ExtractedFile]]) -> None:
        self.files = sorted(files, key=lambda pair: pair[0].path)
        self.modules: dict[str, GraphNode] = {}  # module name -> module node
        self.module_by_path: dict[str, GraphNode] = {}
        self.symbols: dict[str, list[_Definition]] = defaultdict(list)
        self.by_key: dict[tuple[str, str, int], _Definition] = {}  # (path, qname, ordinal)
        self.module_top: dict[str, dict[str, str]] = defaultdict(dict)
        self.members: dict[str, dict[str, str]] = defaultdict(dict)  # class -> name -> qname
        self.imports: dict[str, dict[str, str]] = defaultdict(dict)  # scope -> local -> target
        self.stars: dict[str, list[str]] = defaultdict(list)
        self.methods_by_name: dict[str, list[str]] = defaultdict(list)
        self.bases: dict[str, list[str]] = defaultdict(list)
        self.subclasses: dict[str, set[str]] = defaultdict(set)
        self.edges: dict[tuple[str, str, str, str, int], GraphEdge] = {}
        for source, extracted in self.files:
            self._index_file(source, extracted)

    # ------------------------------------------------------------------ indexes

    def _index_file(self, source: SourceFile, extracted: ExtractedFile) -> None:
        module = extracted.module
        node = GraphNode(
            id=module_node_id(source.repository_id, source.path),
            kind=NodeKind.MODULE,
            qualified_name=module,
            file_path=source.path,
            start_line=1,
            end_line=max(1, source.n_lines),
            is_test=source.is_test,
        )
        self.module_by_path[source.path] = node
        self.modules.setdefault(module, node)

        for symbol in extracted.symbols:
            if symbol.kind is ChunkKind.CLASS:
                kind = NodeKind.CLASS
            elif source.is_test and symbol.name.startswith("test"):
                kind = NodeKind.TEST
            else:
                kind = NodeKind.FUNCTION
            definition = _Definition(
                node=GraphNode(
                    id=chunk_id(
                        source.repository_id, source.path, symbol.qualified_name, symbol.ordinal
                    ),
                    kind=kind,
                    qualified_name=symbol.qualified_name,
                    file_path=source.path,
                    start_line=symbol.start_line,
                    end_line=symbol.end_line,
                    is_test=source.is_test,
                ),
                symbol=symbol,
                module=module,
            )
            first_time = symbol.qualified_name not in self.symbols
            self.symbols[symbol.qualified_name].append(definition)
            self.by_key[(source.path, symbol.qualified_name, symbol.ordinal)] = definition
            parent = symbol.parent_qualified_name
            if parent is None:
                self.module_top[module][symbol.name] = symbol.qualified_name
            else:
                self.members[parent][symbol.name] = symbol.qualified_name
                if symbol.kind is ChunkKind.METHOD and first_time:
                    self.methods_by_name[symbol.name].append(symbol.qualified_name)

        for record in extracted.imports:
            if record.local_name == "*":
                self.stars[record.scope].append(record.target)
            elif "." in record.local_name:  # `import a.b.c` binds the name `a`
                head = record.local_name.split(".")[0]
                self.imports[record.scope].setdefault(head, head)
            else:
                self.imports[record.scope][record.local_name] = record.target

    def _primary(self, qualified_name: str) -> _Definition:
        """The last definition is what Python binds at run time (the real body after
        ``@overload`` stubs, the fallback in ``try/except``)."""
        return self.symbols[qualified_name][-1]

    def _is_class(self, qualified_name: str) -> bool:
        return (
            qualified_name in self.symbols
            and self._primary(qualified_name).symbol.kind is ChunkKind.CLASS
        )

    # ------------------------------------------------------------------ lookups

    def _lookup(self, dotted: str, seen: frozenset[str] = frozenset()) -> str | None:
        """The symbol or module a dotted path names, following re-exports; else None."""
        # Module names drop a leading `src/` (see ids.module_path), but a project whose `src`
        # folder is itself the package imports its code as `src.something`.
        dotted = dotted.removeprefix("src.")
        if dotted in self.symbols or dotted in self.modules:
            return dotted
        parent, _, name = dotted.rpartition(".")
        if not parent or dotted in seen:
            return None
        seen = seen | {dotted}
        owner = self._lookup(parent, seen)
        if owner is None:
            return None
        if owner in self.symbols:
            return self._member(owner, name) if self._is_class(owner) else None
        target = self.imports.get(owner, {}).get(name)
        if target is not None:
            return self._lookup(target, seen)
        for star in self.stars.get(owner, []):
            found = self._lookup(f"{star}.{name}", seen)
            if found is not None:
                return found
        return None

    def _member(self, class_name: str, name: str) -> str | None:
        """``name`` on the class or, breadth first and left to right, on its bases."""
        queue, seen = [class_name], set()
        while queue:
            current = queue.pop(0)
            if current in seen:
                continue
            seen.add(current)
            if name in self.members.get(current, {}):
                return self.members[current][name]
            queue.extend(self.bases.get(current, []))
        return None

    def _overrides(self, class_name: str, name: str) -> list[str]:
        queue, seen, found = list(self.subclasses.get(class_name, ())), set(), []
        while queue:
            current = queue.pop(0)
            if current in seen:
                continue
            seen.add(current)
            if name in self.members.get(current, {}):
                found.append(self.members[current][name])
            queue.extend(self.subclasses.get(current, ()))
        return sorted(found)

    def _symbol_target(self, dotted: str) -> list[Target]:
        found = self._lookup(dotted)
        if found is not None and found in self.symbols:
            return [(Confidence.RESOLVED, found)]
        return _UNRESOLVED

    def _by_method_name(self, name: str, from_test: bool) -> list[Target]:
        if name in _BUILTIN_METHODS or name.startswith("__"):
            return _UNRESOLVED
        candidates = [
            q
            for q in self.methods_by_name.get(name, [])
            if from_test or not self._primary(q).node.is_test
        ]
        if 0 < len(candidates) <= MAX_CANDIDATES:
            return [(Confidence.AMBIGUOUS, q) for q in sorted(candidates)]
        return _UNRESOLVED

    # ------------------------------------------------------------------ calls

    def resolve_call(
        self, call: CallSite, extracted: ExtractedFile, source: SourceFile
    ) -> list[Target]:
        """Targets of one call site. An empty list means "a builtin: record nothing"."""
        module = extracted.module
        caller = self.by_key.get((source.path, call.scope, call.scope_ordinal))
        parts = call.callee.split(".")
        method = parts[-1]
        enclosing_class = None
        if caller is not None:
            if caller.symbol.kind is ChunkKind.CLASS:
                enclosing_class = caller.symbol.qualified_name
            else:
                enclosing_class = caller.symbol.parent_qualified_name

        if call.callee.startswith("?."):
            return self._by_method_name(method, source.is_test)
        if call.callee.startswith("super()."):
            for base in self.bases.get(enclosing_class or "", []):
                found = self._member(base, method)
                if found is not None:
                    return [(Confidence.RESOLVED, found)]
            return _UNRESOLVED

        head, rest = parts[0], parts[1:]
        if head in ("self", "cls") and enclosing_class is not None and rest:
            if len(rest) > 1:  # self.attribute.m(): the attribute's type is unknown
                return self._by_method_name(method, source.is_test)
            found = self._member(enclosing_class, method)
            targets: list[Target] = [(Confidence.RESOLVED, found)] if found else []
            targets += [
                (Confidence.AMBIGUOUS, q)
                for q in self._overrides(enclosing_class, method)
                if q != found
            ]
            return targets or _UNRESOLVED

        scope_imports = self.imports.get(call.scope, {}) if call.scope != module else {}
        local = extracted.local_names.get((call.scope, call.scope_ordinal), frozenset())
        if head in local and head not in scope_imports:
            return self._by_method_name(method, source.is_test) if rest else _UNRESOLVED
        module_imports = self.imports.get(module, {})

        if not rest:
            if head in scope_imports:
                return self._symbol_target(scope_imports[head])
            if head in self.members.get(call.scope, {}):  # in a class body
                return [(Confidence.RESOLVED, self.members[call.scope][head])]
            if head in self.module_top.get(module, {}):
                return [(Confidence.RESOLVED, self.module_top[module][head])]
            if head in module_imports:
                return self._symbol_target(module_imports[head])
            starred = sorted(
                {
                    found
                    for star in self.stars.get(module, [])
                    if (found := self._lookup(f"{star}.{head}")) in self.symbols and found
                }
            )
            if starred:
                confidence = Confidence.RESOLVED if len(starred) == 1 else Confidence.AMBIGUOUS
                return [(confidence, q) for q in starred]
            return [] if head in _BUILTINS else _UNRESOLVED

        imports = {**module_imports, **scope_imports}
        if head in imports:
            return self._symbol_target(".".join([imports[head], *rest]))
        if head in self.module_top.get(module, {}):
            owner = self.module_top[module][head]
            if self._is_class(owner):
                return self._symbol_target(".".join([owner, *rest]))
            return self._by_method_name(method, source.is_test)
        if head in _BUILTINS:
            return []
        return self._by_method_name(method, source.is_test)  # a module variable or unknown

    # ------------------------------------------------------------------ edges

    def _add(
        self,
        edge_type: EdgeType,
        src: str,
        name: str,
        target: Target,
        file_path: str,
        line: int,
    ) -> None:
        confidence, qualified = target
        if qualified is None:
            dst = None
        elif qualified in self.symbols:
            dst = self._primary(qualified).node.id
        else:
            dst = self.modules[qualified].id
        key = (edge_type.value, src, dst or "", name, line)
        self.edges.setdefault(
            key,
            GraphEdge(
                src=src,
                dst=dst,
                dst_name=name,
                type=edge_type,
                confidence=confidence,
                evidence_file=file_path,
                evidence_line=line,
            ),
        )

    def _source_node(self, path: str, scope: str, ordinal: int) -> str:
        definition = self.by_key.get((path, scope, ordinal))
        return definition.node.id if definition else self.module_by_path[path].id

    def _inheritance(self) -> None:
        """Runs before calls: ``self.m()`` needs to know every class's bases."""
        for source, extracted in self.files:
            module = extracted.module
            imports = self.imports.get(module, {})
            for (class_name, ordinal), written in sorted(extracted.class_bases.items()):
                definition = self.by_key[(source.path, class_name, ordinal)]
                for base in written:
                    head, _, rest = base.partition(".")
                    if head in imports:
                        dotted = f"{imports[head]}.{rest}" if rest else imports[head]
                    elif head in self.module_top.get(module, {}):
                        owner = self.module_top[module][head]
                        dotted = f"{owner}.{rest}" if rest else owner
                    elif head in _BUILTINS:
                        continue
                    else:
                        dotted = base
                    found = self._lookup(dotted)
                    if found is not None and self._is_class(found) and found != class_name:
                        self.bases[class_name].append(found)
                        self.subclasses[found].add(class_name)
                        target: Target = (Confidence.RESOLVED, found)
                    else:
                        target = (Confidence.UNRESOLVED, None)
                    self._add(
                        EdgeType.INHERITS,
                        definition.node.id,
                        base,
                        target,
                        source.path,
                        definition.symbol.def_line,
                    )

    def _defines_and_imports(self, source: SourceFile, extracted: ExtractedFile) -> None:
        for symbol in extracted.symbols:
            definition = self.by_key[(source.path, symbol.qualified_name, symbol.ordinal)]
            owner = self.module_by_path[source.path].id
            for candidate in self.symbols.get(symbol.parent_qualified_name or "", []):
                node = candidate.node
                if (
                    node.file_path == source.path
                    and node.start_line <= symbol.start_line <= node.end_line
                ):
                    owner = node.id
            self._add(
                EdgeType.DEFINES,
                owner,
                symbol.qualified_name,
                (Confidence.RESOLVED, symbol.qualified_name),
                source.path,
                symbol.def_line,
            )
            # _add points at the primary definition; a defines edge must name this one.
            key = (
                EdgeType.DEFINES.value,
                owner,
                self._primary(symbol.qualified_name).node.id,
                symbol.qualified_name,
                symbol.def_line,
            )
            self.edges[key] = self.edges[key].model_copy(update={"dst": definition.node.id})

        for record in extracted.imports:
            ordinal = next(
                (
                    s.ordinal
                    for s in extracted.symbols
                    if s.qualified_name == record.scope
                    and s.start_line <= record.line <= s.end_line
                ),
                0,
            )
            found = self._lookup(record.target)
            self._add(
                EdgeType.IMPORTS,
                self._source_node(source.path, record.scope, ordinal),
                record.target,
                (Confidence.RESOLVED, found) if found else (Confidence.UNRESOLVED, None),
                source.path,
                record.line,
            )

    def _test_edges(self, nodes: dict[str, GraphNode]) -> None:
        calls = sorted(
            (e for e in self.edges.values() if e.type is EdgeType.CALLS and e.dst is not None),
            key=lambda e: (e.evidence_file, e.evidence_line, e.dst_name),
        )
        seen: set[tuple[str, str]] = set()  # one edge per (test, target), at its first call
        for call in calls:
            target = nodes[call.dst or ""]
            if nodes[call.src].kind is not NodeKind.TEST or target.is_test:
                continue
            if (call.src, target.id) in seen:
                continue
            seen.add((call.src, target.id))
            edge = call.model_copy(update={"type": EdgeType.TESTS})
            key = (EdgeType.TESTS.value, edge.src, target.id, edge.dst_name, edge.evidence_line)
            self.edges[key] = edge

    def build(self) -> tuple[list[GraphNode], list[GraphEdge]]:
        self._inheritance()
        for source, extracted in self.files:
            self._defines_and_imports(source, extracted)
            for call in extracted.calls:
                src = self._source_node(source.path, call.scope, call.scope_ordinal)
                for target in self.resolve_call(call, extracted, source):
                    self._add(EdgeType.CALLS, src, call.callee, target, source.path, call.line)
        nodes = [*self.module_by_path.values()]
        nodes += [d.node for definitions in self.symbols.values() for d in definitions]
        self._test_edges({n.id: n for n in nodes})
        return (
            sorted(nodes, key=lambda n: n.id),
            sorted(
                self.edges.values(),
                key=lambda e: (
                    e.evidence_file,
                    e.evidence_line,
                    e.type,
                    e.src,
                    e.dst or "",
                    e.dst_name,
                ),
            ),
        )


def build_graph(
    files: Iterable[tuple[SourceFile, ExtractedFile]],
) -> tuple[list[GraphNode], list[GraphEdge]]:
    """Nodes and edges for a whole repository (names can only be resolved with every file)."""
    return _Builder(list(files)).build()

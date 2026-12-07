"""Tree-sitter pass that collects what a file *refers to*: imports, calls, base classes and the
names each function binds locally. The graph builder turns these into edges.

Nothing here guesses what a name means; that is the builder's job, with the whole repository in
view. The walk uses an explicit stack because deeply nested expressions would overflow Python's
recursion limit.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from tree_sitter import Node

from codeatlas.ingest.symbols import CallSite, ImportRecord


@dataclass(frozen=True)
class ScopeRef:
    qualified_name: str
    ordinal: int
    kind: str  # "module" | "class" | "function"


@dataclass
class References:
    imports: list[ImportRecord] = field(default_factory=list)
    calls: list[CallSite] = field(default_factory=list)
    class_bases: dict[tuple[str, int], tuple[str, ...]] = field(default_factory=dict)
    local_names: dict[tuple[str, int], frozenset[str]] = field(default_factory=dict)


def _text(node: Node) -> str:
    return node.text.decode("utf-8", "replace") if node.text is not None else ""


def _dotted(node: Node | None) -> str | None:
    """``a.b.c`` if the expression is purely names and attributes, else None."""
    parts: list[str] = []
    while node is not None and node.type == "attribute":
        attribute = node.child_by_field_name("attribute")
        if attribute is None:
            return None
        parts.append(_text(attribute))
        node = node.child_by_field_name("object")
    if node is None or node.type != "identifier":
        return None
    parts.append(_text(node))
    return ".".join(reversed(parts))


def _callee(function: Node | None) -> str | None:
    if function is None:
        return None
    dotted = _dotted(function)
    if dotted is not None:
        return dotted
    if function.type != "attribute":
        return None  # e.g. handlers[0]() - nothing to name
    attribute = function.child_by_field_name("attribute")
    receiver = function.child_by_field_name("object")
    if attribute is None or receiver is None:
        return None
    if receiver.type == "call":
        inner = receiver.child_by_field_name("function")
        if inner is not None and _text(inner) == "super":
            return f"super().{_text(attribute)}"
    return f"?.{_text(attribute)}"


def _bound_names(target: Node) -> list[str]:
    """Names bound by an assignment-like target; ``a.x = ..`` and ``a[0] = ..`` bind nothing."""
    names: list[str] = []
    stack = [target]
    while stack:
        node = stack.pop()
        if node.type == "identifier":
            names.append(_text(node))
        elif node.type not in ("attribute", "subscript", "type"):
            stack.extend(node.named_children)
    return names


def _parameter_names(parameters: Node) -> list[str]:
    names: list[str] = []
    for parameter in parameters.named_children:
        name = parameter.child_by_field_name("name")
        if name is None:
            if parameter.type == "typed_parameter" and parameter.named_children:
                name = parameter.named_children[0]
            else:
                name = parameter
        names.extend(_bound_names(name))
    return names


def _imports(node: Node, scope: str, module: str, is_package: bool) -> list[ImportRecord]:
    line = node.start_point.row + 1
    prefix = ""
    if node.type == "import_from_statement":
        source = node.child_by_field_name("module_name")
        if source is None:
            return []
        if source.type == "relative_import":
            raw = _text(source)
            level = len(raw) - len(raw.lstrip("."))
            parts = module.split(".") if module else []
            if not is_package:
                parts = parts[:-1]
            parts = parts[: max(0, len(parts) - (level - 1))]
            rest = raw.lstrip(".").strip()
            prefix = ".".join([*parts, rest] if rest else parts)
        else:
            prefix = _text(source)
        if any(child.type == "wildcard_import" for child in node.named_children):
            return [ImportRecord(scope, "*", prefix, line)]

    records = []
    for entry in node.children_by_field_name("name"):
        if entry.type == "aliased_import":
            name_node = entry.child_by_field_name("name")
            alias_node = entry.child_by_field_name("alias")
            if name_node is None or alias_node is None:
                continue
            name, local = _text(name_node), _text(alias_node)
        else:
            name = local = _text(entry)
        target = f"{prefix}.{name}" if prefix else name
        records.append(ImportRecord(scope, local, target, line))
    return records


def collect_references(
    root: Node, module: str, is_package: bool, scopes: Mapping[int, ScopeRef]
) -> References:
    """``scopes`` maps the start byte of every extracted definition to its identity. Code in a
    nested function (not a symbol of its own) belongs to the enclosing symbol."""
    refs = References()
    local: dict[tuple[str, int], set[str]] = {}
    global_names: dict[tuple[str, int], set[str]] = {}

    def bind(scope: ScopeRef, names: list[str]) -> None:
        if scope.kind == "function":
            local.setdefault((scope.qualified_name, scope.ordinal), set()).update(names)

    def call(scope: ScopeRef, callee: str | None, node: Node) -> None:
        if callee is not None:
            refs.calls.append(
                CallSite(scope.qualified_name, scope.ordinal, callee, node.start_point.row + 1)
            )

    stack: list[tuple[Node, ScopeRef]] = [(root, ScopeRef(module, 0, "module"))]
    while stack:
        node, scope = stack.pop()
        kind = node.type

        if kind == "decorated_definition":
            # A decorator is attributed to the definition it decorates.
            definition = node.child_by_field_name("definition")
            decorated = scopes.get(definition.start_byte, scope) if definition else scope
            for child in node.named_children:
                if child.type != "decorator":
                    stack.append((child, scope))
                    continue
                expression = child.named_children[0] if child.named_children else None
                if expression is None:
                    continue
                if expression.type == "call":
                    stack.append((expression, decorated))
                else:  # bare @decorator is still a call
                    call(decorated, _dotted(expression), child)
            continue

        inner = scope
        if kind in ("function_definition", "class_definition"):
            symbol = scopes.get(node.start_byte)
            if symbol is None:  # nested definition: its name is local to the enclosing symbol
                name = node.child_by_field_name("name")
                if name is not None:
                    bind(scope, [_text(name)])
            else:
                inner = symbol
                if kind == "class_definition":
                    superclasses = node.child_by_field_name("superclasses")
                    bases = []
                    for base in superclasses.named_children if superclasses else []:
                        if base.type == "subscript":  # Generic[T]
                            base = base.child_by_field_name("value") or base
                        dotted = _dotted(base)
                        if dotted is not None:
                            bases.append(dotted)
                    refs.class_bases[(symbol.qualified_name, symbol.ordinal)] = tuple(bases)
        elif kind == "call":
            call(scope, _callee(node.child_by_field_name("function")), node)
        elif kind in ("import_statement", "import_from_statement"):
            refs.imports.extend(_imports(node, scope.qualified_name, module, is_package))
            continue
        elif kind in ("parameters", "lambda_parameters"):
            bind(scope, _parameter_names(node))
        elif kind in ("assignment", "augmented_assignment", "for_statement", "for_in_clause"):
            left = node.child_by_field_name("left")
            if left is not None:
                bind(scope, _bound_names(left))
        elif kind == "as_pattern":
            alias = node.child_by_field_name("alias")
            if alias is not None:
                bind(scope, _bound_names(alias))
        elif kind == "named_expression":
            name = node.child_by_field_name("name")
            if name is not None:
                bind(scope, [_text(name)])
        elif kind == "global_statement":
            key = (scope.qualified_name, scope.ordinal)
            global_names.setdefault(key, set()).update(_text(c) for c in node.named_children)

        stack.extend((child, inner) for child in reversed(node.named_children))

    refs.local_names = {
        key: frozenset(names - global_names.get(key, set())) for key, names in local.items()
    }
    refs.calls.sort(key=lambda c: (c.line, c.scope, c.callee))
    refs.imports.sort(key=lambda i: (i.line, i.local_name))
    return refs

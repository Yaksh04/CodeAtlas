"""Language-neutral output of an extractor. No Tree-sitter types may appear here."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace

from codeatlas.core.models import ChunkKind


@dataclass(frozen=True)
class Symbol:
    """A function, method or class found in one file.

    ``start_line``/``end_line`` cover the whole definition including decorators. For classes,
    ``header_end_line`` is the last line before the first nested def (the part that becomes the
    class chunk); for functions it equals ``end_line``.
    """

    name: str
    qualified_name: str
    kind: ChunkKind  # FUNCTION | METHOD | CLASS
    signature: str
    docstring: str | None
    parent_qualified_name: str | None
    start_line: int
    end_line: int
    header_end_line: int
    def_line: int  # the `def`/`class` line (differs from start_line when decorated)
    body_stmt_spans: tuple[tuple[int, int], ...] = ()  # functions only; used for splitting
    ordinal: int = 0  # disambiguates duplicate qualified names within the file


@dataclass(frozen=True)
class ModuleBlock:
    """A run of module-level statements that are not part of any def/class."""

    start_line: int
    end_line: int
    ordinal: int


@dataclass(frozen=True)
class ImportRecord:
    """One imported name. ``scope`` is the enclosing function/class, or the module itself."""

    scope: str
    local_name: str  # the name bound here ("*" for a star import)
    target: str  # absolute dotted path it refers to
    line: int


@dataclass(frozen=True)
class CallSite:
    """A call (or decorator application) written inside ``scope``.

    ``callee`` is the dotted name as written: ``f``, ``a.b.c``, ``super().m``, or ``?.m`` when
    the receiver is an expression whose type cannot be read off the source (``x[0].m()``).
    """

    scope: str
    scope_ordinal: int  # which definition of ``scope`` (0 for the module)
    callee: str
    line: int


@dataclass(frozen=True)
class ExtractedFile:
    module: str  # dotted module path derived from the file path
    symbols: list[Symbol] = field(default_factory=list)
    module_blocks: list[ModuleBlock] = field(default_factory=list)
    has_syntax_errors: bool = False
    imports: list[ImportRecord] = field(default_factory=list)
    calls: list[CallSite] = field(default_factory=list)
    # keyed by (qualified_name, ordinal):
    class_bases: dict[tuple[str, int], tuple[str, ...]] = field(default_factory=dict)
    local_names: dict[tuple[str, int], frozenset[str]] = field(default_factory=dict)


def extracted_to_json(extracted: ExtractedFile) -> str:
    """Stored with the index so an update need not re-parse unchanged files."""
    data = asdict(replace(extracted, class_bases={}, local_names={}))
    # JSON has no tuple keys or sets
    data["class_bases"] = [[*key, list(v)] for key, v in sorted(extracted.class_bases.items())]
    data["local_names"] = [[*key, sorted(v)] for key, v in sorted(extracted.local_names.items())]
    return json.dumps(data)


def extracted_from_json(text: str) -> ExtractedFile:
    data = json.loads(text)
    symbols = [
        Symbol(
            **{
                **s,
                "kind": ChunkKind(s["kind"]),
                "body_stmt_spans": tuple((a, b) for a, b in s["body_stmt_spans"]),
            }
        )
        for s in data["symbols"]
    ]
    return ExtractedFile(
        module=data["module"],
        symbols=symbols,
        module_blocks=[ModuleBlock(**b) for b in data["module_blocks"]],
        has_syntax_errors=data["has_syntax_errors"],
        imports=[ImportRecord(**r) for r in data["imports"]],
        calls=[CallSite(**c) for c in data["calls"]],
        class_bases={(name, n): tuple(v) for name, n, v in data["class_bases"]},
        local_names={(name, n): frozenset(v) for name, n, v in data["local_names"]},
    )

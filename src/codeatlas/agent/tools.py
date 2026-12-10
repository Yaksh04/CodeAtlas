"""The six repository tools. All are read-only and answer from the indexed commit.

Arguments come from a language model that has read repository text, so they are treated as
untrusted: every argument is type-checked, paths are looked up in the commit's file list, and
git is invoked without a shell with the path after ``--``.

Each tool returns a ``ToolResult``: the text the model sees, plus the exact line spans that text
revealed. Only revealed lines may be cited.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from codeatlas.core.models import (
    Chunk,
    Citation,
    Confidence,
    EdgeType,
    GraphEdge,
    GraphNode,
    NodeKind,
    Query,
    Repository,
    ToolResult,
)
from codeatlas.ingest.git import list_tree, run_git
from codeatlas.ingest.history import blame, short_date
from codeatlas.retrieve.base import Retriever
from codeatlas.retrieve.filters import FILTERS, check_filters
from codeatlas.retrieve.filters import search as filtered_search
from codeatlas.verify.checker import SourceAtCommit

SEARCH_RESULTS = 5
SEARCH_LINES = 20  # of each search result
DEFINITIONS = 3
DEFINITION_LINES = 60
REFERENCES = 15
READ_LINES = 120
DIRECTORY_ENTRIES = 80
LOG_ENTRIES = 20
HISTORY_LINES = 60
MESSAGE_CHARS = 400  # of each commit message

TOOL_HELP = f"""- search(query): the {SEARCH_RESULTS} most relevant pieces of code
  (the first {SEARCH_LINES} lines of each).
- go_to_definition(symbol): code of a function, method or class, e.g. "Class.method".
- find_references(symbol): the places that call it (from static analysis; some are guesses).
- read_lines(file, start, end): exact lines of a file, at most {READ_LINES} at a time.
- list_dir(path): files and folders in a directory ("" is the repository root).
- git_log(path, n): the last n commits (at most {LOG_ENTRIES}) that touched a file or folder."""

LINE_HISTORY_HELP = f"""
- line_history(file, start, end): which commit last changed each of these lines (at most
  {HISTORY_LINES}), with date, author and message. To state why or when code changed, cite the
  lines; write commit ids without backticks."""


# replaces the first entry of TOOL_HELP when filters are switched on
_SEARCH_HELP = TOOL_HELP[: TOOL_HELP.index("- go_to_definition")]
FILTERED_SEARCH_HELP = f"""- search(query, path, kind, tests): the {SEARCH_RESULTS} most relevant
  pieces of code (the first {SEARCH_LINES} lines of each). path, kind and tests are optional and
  narrow the search: path is a file or folder; kind is function, method, class or module_block;
  tests is "exclude" or "only".
"""


class ToolError(ValueError):
    """A bad request by the model; reported back to it, never raised to the user."""


def _text(args: Mapping[str, Any], name: str, *, required: bool = True) -> str:
    value = args.get(name, None if required else "")
    if not isinstance(value, str) or (required and not value.strip()):
        raise ToolError(f"{name!r} must be a non-empty string")
    value = value.strip()
    if "\n" in value or "\0" in value or len(value) > 300:
        raise ToolError(f"{name!r} is not a valid value")
    return value


def _number(args: Mapping[str, Any], name: str, default: int | None = None) -> int:
    value = args.get(name, default)
    if isinstance(value, str) and value.strip().isdigit():
        value = int(value)
    if not isinstance(value, int) or isinstance(value, bool):
        raise ToolError(f"{name!r} must be a whole number")
    return value


class Toolbox:
    def __init__(
        self,
        repo: Repository,
        retriever: Retriever,
        chunks: Mapping[str, Chunk],
        nodes: list[GraphNode],
        edges: list[GraphEdge],
        source: SourceAtCommit,
        *,
        line_history: bool = False,  # off keeps earlier experiments' prompts unchanged
        search_filters: bool = False,  # likewise
    ) -> None:
        self.repo = repo
        self.retriever = retriever
        self.chunks = chunks
        self.source = source
        self._nodes = {n.id: n for n in nodes}
        self._calls_to: dict[str, list[GraphEdge]] = {}
        self._bases_of: dict[str, list[str]] = defaultdict(list)
        for edge in edges:
            if edge.type is EdgeType.CALLS and edge.dst is not None:
                self._calls_to.setdefault(edge.dst, []).append(edge)
            if (
                edge.type is EdgeType.INHERITS
                and edge.confidence is Confidence.RESOLVED
                and edge.dst is not None
            ):
                self._bases_of[edge.src].append(edge.dst)
        self._paths: list[str] | None = None
        self._tools: dict[str, tuple[Callable[..., tuple[str, list[Citation], bool]], set[str]]] = {
            "search": (self._search, {"query"}),
            "go_to_definition": (self._definition, {"symbol"}),
            "find_references": (self._references, {"symbol"}),
            "read_lines": (self._read, {"file", "path", "start", "end"}),
            "list_dir": (self._list, {"path"}),
            "git_log": (self._log, {"path", "n"}),
        }
        self.help = TOOL_HELP
        if search_filters:
            self._tools["search"] = (self._search, {"query", *FILTERS})
            self.help = self.help.replace(_SEARCH_HELP, FILTERED_SEARCH_HELP)
        if line_history:
            self._tools["line_history"] = (self._history, {"file", "path", "start", "end"})
            self.help += LINE_HISTORY_HELP

    @property
    def names(self) -> list[str]:
        return list(self._tools)

    def call(self, tool: str, args: Mapping[str, Any]) -> ToolResult:
        started = time.perf_counter()
        spans: list[Citation] = []
        truncated = False
        error = None
        try:
            if tool not in self._tools:
                raise ToolError(f"unknown tool {tool!r}; available: {', '.join(self._tools)}")
            function, allowed = self._tools[tool]
            unknown = set(args) - allowed
            if unknown:
                raise ToolError(f"{tool} does not take {', '.join(sorted(unknown))}")
            output, spans, truncated = function(args)
        except ToolError as problem:
            error = output = str(problem)
        return ToolResult(
            tool=tool,
            args=dict(args),
            ok=error is None,
            output=output,
            spans=spans,
            error=error,
            truncated=truncated,
            latency_ms=round((time.perf_counter() - started) * 1000, 1),
        )

    # ------------------------------------------------------------------ helpers

    def _excerpt(self, path: str, start: int, end: int) -> tuple[str, Citation]:
        """Numbered lines ``start..end`` (clipped to the file) and the span they reveal."""
        lines = self.source.lines(path) or []
        end = min(end, len(lines))
        body = "\n".join(f"{i}| {lines[i - 1]}" for i in range(start, end + 1))
        span = Citation(
            repository_id=self.repo.id,
            commit=self.repo.indexed_commit,
            file_path=path,
            start_line=start,
            end_line=max(start, end),
        )
        return body, span

    def _inherited_definitions(self, symbol: str) -> list[GraphNode]:
        """Find candidates through known bases, without guessing a runtime MRO."""
        owner, _, member = symbol.rpartition(".")
        if not owner:
            return []
        classes = [
            n
            for n in self._nodes.values()
            if n.kind is NodeKind.CLASS
            and (n.qualified_name == owner or n.qualified_name.endswith(f".{owner}"))
        ]
        if not classes:
            return []
        definitions: dict[str, list[GraphNode]] = defaultdict(list)
        for node in self._nodes.values():
            if node.qualified_name.endswith(f".{member}"):
                definitions[node.qualified_name].append(node)
        queue = deque(base for cls in classes for base in self._bases_of.get(cls.id, ()))
        seen = {cls.id for cls in classes}
        found: list[GraphNode] = []
        while queue:
            base = queue.popleft()
            if base in seen:
                continue
            seen.add(base)
            candidates = definitions.get(f"{self._nodes[base].qualified_name}.{member}")
            if candidates:
                found.extend(candidates)
            else:
                queue.extend(self._bases_of.get(base, ()))
        return found

    def _find(self, symbol: str, *, inherited: bool = False) -> list[GraphNode]:
        symbol = symbol.strip().removesuffix("()")
        suffix = f".{symbol}"
        found = [
            n
            for n in self._nodes.values()
            if n.qualified_name == symbol or n.qualified_name.endswith(suffix)
        ]
        if not found and inherited:
            found = self._inherited_definitions(symbol)
        # library code before tests, shorter names first, then position for a stable order
        found.sort(key=lambda n: (n.is_test, len(n.qualified_name), n.file_path, n.start_line))
        if not found:
            raise ToolError(f"no function, class or module named {symbol!r}; try search")
        return found

    def _files(self) -> list[str]:
        if self._paths is None:
            entries = list_tree(Path(self.repo.local_path), self.repo.indexed_commit)
            self._paths = sorted(e.path for e in entries)
        return self._paths

    # ------------------------------------------------------------------ tools

    def _search(self, args: Mapping[str, Any]) -> tuple[str, list[Citation], bool]:
        query = _text(args, "query")
        # an empty or missing filter means no filter
        filters = {
            name: value
            for name in FILTERS
            if args.get(name) not in (None, "") and (value := _text(args, name))
        }
        try:
            check_filters(filters)
        except ValueError as problem:
            raise ToolError(str(problem)) from None
        results = filtered_search(
            self.retriever,
            self.chunks,
            Query(text=query, repo_id=self.repo.id, filters=filters),
            SEARCH_RESULTS,
        )
        blocks, spans, truncated = [], [], False
        for result in results:
            chunk = self.chunks[result.chunk_id]
            end = min(chunk.end_line, chunk.start_line + SEARCH_LINES - 1)
            body, span = self._excerpt(chunk.file_path, chunk.start_line, end)
            more = ""
            if end < chunk.end_line:
                truncated = True
                more = f"\n(continues to line {chunk.end_line}; use read_lines)"
            blocks.append(
                f"=== {chunk.file_path} lines {span.start_line}-{span.end_line} "
                f"({chunk.qualified_name})\n{body}{more}"
            )
            spans.append(span)
        return "\n\n".join(blocks) or "no results", spans, truncated

    def _definition(self, args: Mapping[str, Any]) -> tuple[str, list[Citation], bool]:
        found = self._find(_text(args, "symbol"), inherited=True)
        blocks, spans = [], []
        truncated = len(found) > DEFINITIONS
        for node in found[:DEFINITIONS]:
            end = min(node.end_line, node.start_line + DEFINITION_LINES - 1)
            body, span = self._excerpt(node.file_path, node.start_line, end)
            more = ""
            if end < node.end_line:
                truncated = True
                more = f"\n(continues to line {node.end_line}; use read_lines)"
            blocks.append(
                f"=== {node.file_path} lines {span.start_line}-{span.end_line} "
                f"({node.kind.value} {node.qualified_name})\n{body}{more}"
            )
            spans.append(span)
        if len(found) > DEFINITIONS:
            others = ", ".join(n.qualified_name for n in found[DEFINITIONS : DEFINITIONS + 10])
            blocks.append(f"{len(found) - DEFINITIONS} more definitions, e.g. {others}")
        return "\n\n".join(blocks), spans, truncated

    def _references(self, args: Mapping[str, Any]) -> tuple[str, list[Citation], bool]:
        targets = self._find(_text(args, "symbol"))[:DEFINITIONS]
        edges = [(target, e) for target in targets for e in self._calls_to.get(target.id, [])]
        # library callers and certain edges first
        edges.sort(
            key=lambda pair: (
                self._nodes[pair[1].src].is_test,
                pair[1].confidence.value != "resolved",
                pair[1].evidence_file,
                pair[1].evidence_line,
                pair[0].qualified_name,
            )
        )
        seen: set[tuple[str, int]] = set()
        blocks: list[str] = []
        spans: list[Citation] = []
        for target, edge in edges:
            site = (edge.evidence_file, edge.evidence_line)
            if site in seen:
                continue
            seen.add(site)
            if len(blocks) == REFERENCES:
                break
            body, span = self._excerpt(
                edge.evidence_file, max(1, edge.evidence_line - 1), edge.evidence_line + 1
            )
            blocks.append(
                f"=== {edge.evidence_file} lines {span.start_line}-{span.end_line} "
                f"(in {self._nodes[edge.src].qualified_name}; {edge.confidence.value} call "
                f"to {target.qualified_name})\n{body}"
            )
            spans.append(span)
        if not blocks:
            names = ", ".join(t.qualified_name for t in targets)
            return f"no callers found for {names} (dynamic calls can be missed)", [], False
        total = len({(e.evidence_file, e.evidence_line) for _, e in edges})
        if total > len(blocks):
            blocks.append(f"{total - len(blocks)} further call sites not shown")
        return "\n\n".join(blocks), spans, total > len(spans)

    def _range(self, args: Mapping[str, Any], most: int) -> tuple[str, int, int, bool]:
        """A validated (path, start, stop, truncated) for the tools that take a line range."""
        # Models often reuse `path` from the other tools, so it is accepted for `file`.
        path = _text(args, "file" if "file" in args or "path" not in args else "path")
        start, end = _number(args, "start"), _number(args, "end")
        lines = self.source.lines(path) if path in self._files() else None
        if lines is None:
            raise ToolError(f"no file {path!r} at this commit; check the path with list_dir")
        if not 1 <= start <= end or start > len(lines):
            raise ToolError(f"invalid line range; {path} has {len(lines)} lines")
        stop = min(end, len(lines), start + most - 1)
        return path, start, stop, stop < min(end, len(lines))

    def _read(self, args: Mapping[str, Any]) -> tuple[str, list[Citation], bool]:
        path, start, stop, truncated = self._range(args, READ_LINES)
        body, span = self._excerpt(path, start, stop)
        note = f"\n(only {READ_LINES} lines per call)" if truncated else ""
        return f"=== {path} lines {start}-{stop}\n{body}{note}", [span], truncated

    def _history(self, args: Mapping[str, Any]) -> tuple[str, list[Citation], bool]:
        path, start, stop, truncated = self._range(args, HISTORY_LINES)
        root = Path(self.repo.local_path)
        origins = blame(root, self.repo.indexed_commit, path)[start - 1 : stop]
        body, span = self._excerpt(path, start, stop)
        annotated = [
            f"{origin.sha[:8]} {short_date(origin.time)}  {line}"
            for origin, line in zip(origins, body.split("\n"), strict=True)
        ]
        newest_first = sorted({(o.time, o.sha, o.author) for o in origins}, reverse=True)
        commits = []
        for time_, sha, author in newest_first:
            message = run_git(root, "log", "-1", "--format=%B", sha, "--")
            text = message.decode("utf-8", "replace").strip()[:MESSAGE_CHARS]
            commits.append(f"{sha[:8]} {short_date(time_)} by {author}:\n{text}")
        note = f"\n(only {HISTORY_LINES} lines per call)" if truncated else ""
        output = (
            f"=== {path} lines {start}-{stop}, each with the commit that last changed it\n"
            + "\n".join(annotated)
            + note
            + "\n\nThose commits:\n"
            + "\n\n".join(commits)
        )
        return output, [span], truncated

    def _list(self, args: Mapping[str, Any]) -> tuple[str, list[Citation], bool]:
        path = _text(args, "path", required=False).strip("/")
        if path == ".":
            path = ""
        prefix = f"{path}/" if path else ""
        entries: set[str] = set()
        for file in self._files():
            if file.startswith(prefix):
                head, slash, _ = file[len(prefix) :].partition("/")
                entries.add(head + slash)
        if not entries:
            raise ToolError(f"no directory {path!r} at this commit")
        ordered = sorted(entries, key=lambda e: (not e.endswith("/"), e))
        shown = ordered[:DIRECTORY_ENTRIES]
        return "\n".join(shown), [], len(ordered) > len(shown)

    def _log(self, args: Mapping[str, Any]) -> tuple[str, list[Citation], bool]:
        path = _text(args, "path", required=False).strip("/")
        n = min(max(_number(args, "n", 5), 1), LOG_ENTRIES)
        known = not path or any(f == path or f.startswith(f"{path}/") for f in self._files())
        if not known:
            raise ToolError(f"no file or directory {path!r} at this commit")
        command = [
            "log",
            f"--max-count={n}",
            "--date=short",
            "--format=%h  %ad  %an  %s",  # no e-mail addresses
            self.repo.indexed_commit,
            "--",
        ]
        if path:
            command.append(f":(literal){path}")
        output = run_git(Path(self.repo.local_path), *command).decode("utf-8", "replace").strip()
        return output or "no commits", [], False

"""Mechanical citation checks against the indexed commit.

For each citation, in order:

1. the file exists at the commit,                                    else ``bad_file``
2. the line range is inside the file,                                else ``bad_range``
3. it overlaps lines the model was actually shown,                   else ``outside_evidence``
4. if the sentence names code, at least one of those names appears in the cited lines or in the
   name of a definition that encloses them,                          else ``symbol_missing``

A sentence that names no code passes steps 1-3 as ``location_only``.

What this does NOT show: that the sentence is true. A citation can point at the right function
and still describe it wrongly. These checks catch invented files, lines and symbols.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from pathlib import Path

from codeatlas.core.models import Citation, CitationStatus, GraphNode, VerifiedCitation
from codeatlas.ingest.git import GitReader
from codeatlas.ingest.text import normalize_newlines, split_lines
from codeatlas.verify.citations import ParsedCitation


class SourceAtCommit:
    """Lines of files as committed, read once each from git's object database."""

    def __init__(self, repo_path: Path, commit: str) -> None:
        self._repo_path = repo_path
        self._commit = commit
        self._files: dict[str, list[str] | None] = {}

    def lines(self, file_path: str) -> list[str] | None:
        if file_path not in self._files:
            data = None
            # cat-file reads "<commit>:<path>" one per line, so a newline cannot be in a path.
            if "\n" not in file_path:
                with GitReader(self._repo_path) as reader:
                    data = reader.read(f"{self._commit}:{file_path}")
            self._files[file_path] = (
                None
                if data is None
                else split_lines(normalize_newlines(data.decode("utf-8", "replace")))
            )
        return self._files[file_path]


def _contains_word(text: str, word: str) -> bool:
    return re.search(rf"(?<![A-Za-z0-9_]){re.escape(word)}(?![A-Za-z0-9_])", text) is not None


class CitationVerifier:
    def __init__(self, source: SourceAtCommit, nodes: Iterable[GraphNode] = ()) -> None:
        self._source = source
        self._nodes: dict[str, list[GraphNode]] = {}
        for node in nodes:
            self._nodes.setdefault(node.file_path, []).append(node)

    def _enclosing_names(self, citation: ParsedCitation) -> set[str]:
        """Every part of the qualified names of definitions that contain the cited lines."""
        return {
            part
            for node in self._nodes.get(citation.file_path, [])
            if node.start_line <= citation.start_line and citation.end_line <= node.end_line
            for part in node.qualified_name.split(".")
        }

    def verify(
        self,
        citation: ParsedCitation,
        symbols: Sequence[str],
        evidence: Sequence[Citation] | None = None,
    ) -> VerifiedCitation:
        """``evidence=None`` skips step 3 (used when the model was shown nothing)."""

        def result(status: CitationStatus, found: list[str] | None = None) -> VerifiedCitation:
            return VerifiedCitation(
                file_path=citation.file_path,
                start_line=citation.start_line,
                end_line=citation.end_line,
                status=status,
                found_symbols=found or [],
            )

        lines = self._source.lines(citation.file_path)
        if lines is None:
            return result(CitationStatus.BAD_FILE)
        if not 1 <= citation.start_line <= citation.end_line <= len(lines):
            return result(CitationStatus.BAD_RANGE)
        if evidence is not None and not any(
            e.file_path == citation.file_path
            and citation.start_line <= e.end_line
            and e.start_line <= citation.end_line
            for e in evidence
        ):
            return result(CitationStatus.OUTSIDE_EVIDENCE)
        if not symbols:
            return result(CitationStatus.LOCATION_ONLY)
        cited = "\n".join(lines[citation.start_line - 1 : citation.end_line])
        enclosing = self._enclosing_names(citation)
        found = [s for s in symbols if s in enclosing or _contains_word(cited, s)]
        if not found:
            return result(CitationStatus.SYMBOL_MISSING)
        return result(CitationStatus.VERIFIED, found)

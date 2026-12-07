"""Shared data contracts.

Every other package (ingest, index, retrieve, verify, answer, eval) depends on these types and
on nothing Tree-sitter-specific. Types arrive with the sprint that produces them.

Conventions:
* Line numbers are 1-indexed and inclusive on both ends.
* ``Chunk.id`` is a *stable identity* (see ``core.ids``); ``Chunk.content_hash`` changes when
  the text changes. Incremental indexing diffs on the pair.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ChunkKind(StrEnum):
    FUNCTION = "function"
    METHOD = "method"
    CLASS = "class"  # class header: signature, docstring, class-level statements before 1st method
    MODULE_BLOCK = "module_block"  # a run of module-level statements outside any def/class
    FIXED_WINDOW = "fixed_window"  # baseline chunker only


class QuestionCategory(StrEnum):
    """Fixed taxonomy for eval questions. Changing it later means relabeling datasets."""

    SYMBOL_LOOKUP = "symbol_lookup"
    DEFINITION = "definition"
    REFERENCE = "reference"
    SINGLE_HOP = "single_hop"
    MULTI_HOP = "multi_hop"
    ARCHITECTURE = "architecture"
    CHANGE_IMPACT = "change_impact"
    HISTORY = "history"
    DEBUGGING = "debugging"
    CROSS_FILE = "cross_file"


class Repository(_Frozen):
    id: str
    url: str | None = None
    local_path: str
    default_branch: str | None = None
    indexed_commit: str  # full 40-char SHA


class Commit(_Frozen):
    """One commit's metadata. Author e-mail addresses are deliberately not kept."""

    sha: str
    author: str
    date: str  # commit date, ISO 8601 with its time zone
    subject: str
    message: str
    files: tuple[str, ...] = ()  # paths touched; empty for merge commits


class SourceFile(_Frozen):
    repository_id: str
    path: str  # repo-relative, forward slashes
    language: str
    blob_sha: str
    commit: str
    n_lines: int
    is_test: bool = False


class Chunk(_Frozen):
    id: str
    repository_id: str
    file_path: str
    language: str
    kind: ChunkKind
    symbol_name: str | None = None  # short name, e.g. "route"
    qualified_name: str  # module-qualified, e.g. "flask.sansio.scaffold.Scaffold.route"
    signature: str | None = None
    docstring: str | None = None
    parent_qualified_name: str | None = None
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    content: str
    content_hash: str
    # Oversized symbols are split; every part shares the symbol's qualified_name.
    part_index: int = 0
    part_count: int = 1
    indexed_commit: str
    last_modified_commit: str | None = None  # newest commit among the lines (git blame)
    last_modified_author: str | None = None
    is_test: bool = False

    @model_validator(mode="after")
    def _check_span(self) -> Chunk:
        if self.end_line < self.start_line:
            raise ValueError(f"end_line {self.end_line} < start_line {self.start_line}")
        return self


class Citation(_Frozen):
    repository_id: str
    commit: str
    file_path: str
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)

    @model_validator(mode="after")
    def _check_span(self) -> Citation:
        if self.end_line < self.start_line:
            raise ValueError(f"end_line {self.end_line} < start_line {self.start_line}")
        return self


class Query(_Frozen):
    text: str
    repo_id: str
    category: QuestionCategory | None = None  # eval only; retrievers must not read it
    filters: dict[str, str] = Field(default_factory=dict)


class Provenance(_Frozen):
    """One step in how a result reached the candidate set (basis for retrieval observability)."""

    stage: str  # "bm25" | "dense" | "rrf" | "graph" | "callers" | "rerank"
    score: float
    via_edge: str | None = None  # e.g. "calls" for graph-expanded results
    from_chunk_id: str | None = None


class RetrievalResult(_Frozen):
    chunk_id: str
    score: float
    rank: int = Field(ge=1)
    stage: str  # stage that produced the final score
    provenance: list[Provenance] = Field(default_factory=list)


# ---------------------------------------------------------------- code graph


class NodeKind(StrEnum):
    MODULE = "module"
    CLASS = "class"
    FUNCTION = "function"  # includes methods
    TEST = "test"  # a test function in a test file


class EdgeType(StrEnum):
    DEFINES = "defines"
    IMPORTS = "imports"
    CALLS = "calls"
    INHERITS = "inherits"
    TESTS = "tests"  # a test function calls this (non-test) code


class Confidence(StrEnum):
    """How sure static analysis is. Python is dynamic, so edges are hints, not ground truth."""

    RESOLVED = "resolved"  # one target, found by following names (scope, imports, self, MRO)
    AMBIGUOUS = "ambiguous"  # a plausible target: receiver type unknown, or a subclass override
    UNRESOLVED = "unresolved"  # no target in this repository; only the written name is kept


class GraphNode(_Frozen):
    # Stable identity: "repo:path" for modules, the chunk-id form without a part otherwise.
    id: str
    kind: NodeKind
    qualified_name: str
    file_path: str
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    is_test: bool = False


class GraphEdge(_Frozen):
    src: str
    dst: str | None = None  # None exactly when unresolved
    dst_name: str  # the name as written (or the imported dotted path)
    type: EdgeType
    confidence: Confidence
    evidence_file: str
    evidence_line: int = Field(ge=1)

    @model_validator(mode="after")
    def _check_target(self) -> GraphEdge:
        if (self.dst is None) != (self.confidence is Confidence.UNRESOLVED):
            raise ValueError("an edge has no dst exactly when it is unresolved")
        return self


# ---------------------------------------------------------------- answers


class CitationStatus(StrEnum):
    VERIFIED = "verified"  # lines exist, were shown to the model, and contain a named symbol
    LOCATION_ONLY = "location_only"  # lines exist and were shown; the claim names no symbol
    SYMBOL_MISSING = "symbol_missing"  # none of the symbols the claim names is there
    OUTSIDE_EVIDENCE = "outside_evidence"  # real lines the model was never shown
    BAD_RANGE = "bad_range"
    BAD_FILE = "bad_file"


PASSING_STATUSES = frozenset({CitationStatus.VERIFIED, CitationStatus.LOCATION_ONLY})


class VerifiedCitation(_Frozen):
    # Plain fields, not a Citation: a rejected citation may not be a valid span at all.
    file_path: str
    start_line: int
    end_line: int
    status: CitationStatus
    found_symbols: list[str] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.status in PASSING_STATUSES


class Claim(_Frozen):
    """One sentence of an answer, with the citations attached to it."""

    text: str
    symbols: list[str] = Field(default_factory=list)  # code names the sentence mentions
    citations: list[VerifiedCitation] = Field(default_factory=list)
    needs_support: bool  # it cites something or names code
    supported: bool  # at least one citation passed


class ToolResult(_Frozen):
    """What one agent tool call returned."""

    tool: str
    args: dict[str, Any]
    ok: bool
    output: str  # exactly what the model is shown
    spans: list[Citation] = Field(default_factory=list)  # lines revealed, and so citable
    error: str | None = None
    truncated: bool = False
    latency_ms: float = 0.0


class Answer(_Frozen):
    question: str
    text: str  # what the user sees: failed citations removed, unsupported claims marked
    raw_text: str  # exactly what the model wrote
    abstained: bool
    abstain_reason: str | None = None  # "model" | "unverifiable" | "no_evidence" | "no_answer"
    claims: list[Claim] = Field(default_factory=list)
    evidence: list[Citation] = Field(default_factory=list)  # lines shown to the model
    retrieval: list[RetrievalResult] = Field(default_factory=list)
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: float = 0.0
    cached: bool = False  # True only if every model call came from the cache
    llm_calls: int = 0
    tool_calls: list[ToolResult] = Field(default_factory=list)  # the exploration trace
    route: str | None = None  # set by the router

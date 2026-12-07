"""What a tour is made of. Stored as JSON beside the index and sent to the web page as it is."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

TOUR_VERSION = 1  # bump when the generator changes, so stored tours are rebuilt

EntryKind = Literal["main", "command", "route", "script", "api"]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Ref(_Frozen):
    """Lines of the repository that passed the citation checker."""

    file_path: str
    start_line: int
    end_line: int


class Definition(_Frozen):
    node_id: str
    name: str  # qualified name
    kind: str
    ref: Ref


class Cluster(_Frozen):
    """A group of files that depend on each other more than on the rest."""

    id: int
    name: str
    summary: str  # without a model: what the most central definitions say about themselves
    files: list[str]  # most central first
    key_definitions: list[Definition]
    fingerprint: str  # changes exactly when a member file changes
    narrated: bool = False


class ClusterLink(_Frozen):
    source: int  # the cluster that uses ...
    target: int  # ... this one
    weight: int  # how many imports, calls and base classes cross over


class Step(_Frozen):
    number: int  # from 1, in reading order
    node_id: str
    name: str
    kind: str
    ref: Ref  # the definition
    code: str  # its first lines, as committed
    parent: int | None = None  # the step that calls this one
    call: Ref | None = None  # the line in the parent where it does
    text: str  # one or two sentences about the step
    narrated: bool = False  # True when a model wrote ``text`` and its citation passed


class Walkthrough(_Frozen):
    title: str
    kind: EntryKind
    why: str  # why this is a starting point
    reach: int  # definitions reachable from the start
    steps: list[Step]


class ReadingItem(_Frozen):
    file_path: str
    centrality_rank: int
    commits: int | None = None  # in the year before the indexed commit; None without history
    definitions: list[Definition]
    why: str


class Checks(_Frozen):
    """How the generated citations fared against the checker."""

    steps_proposed: int
    steps_dropped: int  # their definition citation failed
    calls_proposed: int
    calls_dropped: int
    narration_offered: int = 0
    narration_rejected: int = 0


class Tour(_Frozen):
    version: int = TOUR_VERSION
    repository_id: str
    commit: str
    clusters: list[Cluster]
    links: list[ClusterLink]
    walkthroughs: list[Walkthrough]
    reading: list[ReadingItem]
    checks: Checks
    model: str | None = None  # who wrote the narration, if anyone
    notes: list[str] = Field(default_factory=list)

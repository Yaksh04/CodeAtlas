"""Assemble a tour from an index. No model is used: names and descriptions come from the code
itself (``narrate`` can then reword them).

Every location in a tour goes through the same citation checker as an answer. A step whose
definition fails is dropped, with everything it leads to; a failing call line is left out.
"""

from __future__ import annotations

import datetime as dt
import re
import textwrap
from collections.abc import Iterable, Sequence
from pathlib import PurePosixPath

from codeatlas.core.ids import content_hash
from codeatlas.core.models import (
    Chunk,
    Commit,
    GraphEdge,
    GraphNode,
    NodeKind,
    Repository,
    SourceFile,
)
from codeatlas.tours.code import CallGraph, short_name
from codeatlas.tours.entry_points import EntryPoint, find_entry_points
from codeatlas.tours.flows import FlowStep, choose_walkthroughs
from codeatlas.tours.model import (
    Checks,
    Cluster,
    ClusterLink,
    Definition,
    ReadingItem,
    Ref,
    Step,
    Tour,
    Walkthrough,
)
from codeatlas.tours.modules import (
    definition_centrality,
    file_centrality,
    file_weights,
    group_files,
    library_files,
)
from codeatlas.verify.checker import CitationVerifier, SourceAtCommit
from codeatlas.verify.citations import ParsedCitation

EXCERPT_LINES = 40  # of a definition that is cited
SNIPPET_LINES = 6  # shown with a walkthrough step
KEY_DEFINITIONS = 4
READING_ITEMS = 10
CHURN_DAYS = 365

_SENTENCE_END = re.compile(r"(?<=[.!?])\s")
# reStructuredText in docstrings: :meth:`~flask.Flask.run` and ``value``
_ROLE = re.compile(r":[a-z:]+:`(~?)([^`<]+?)(?:\s*<[^`>]*>)?`")
_LITERAL = re.compile(r"``([^`]+)``")


def first_sentence(text: str | None) -> str:
    if not text:
        return ""
    paragraph = " ".join(text.split("\n\n")[0].split())
    paragraph = _ROLE.sub(
        lambda m: f"`{m[2].rsplit('.', 1)[-1] if m[1] else m[2].lstrip('.')}`", paragraph
    )
    paragraph = _LITERAL.sub(r"`\1`", paragraph)
    return _SENTENCE_END.split(paragraph)[0][:240]


class _Writer:
    def __init__(self, graph: CallGraph, chunks: Iterable[Chunk], source: SourceAtCommit) -> None:
        self.graph = graph
        self.source = source
        self.verifier = CitationVerifier(source, graph.nodes.values())
        self.about: dict[tuple[str, str, int], Chunk] = {}  # first part of each definition
        for chunk in chunks:
            if chunk.part_index == 0:
                self.about[(chunk.file_path, chunk.qualified_name, chunk.start_line)] = chunk

    def check(self, ref: Ref, symbol: str | None) -> bool:
        citation = ParsedCitation(ref.file_path, ref.start_line, ref.end_line)
        return self.verifier.verify(citation, [symbol] if symbol else []).passed

    def definition_ref(self, node: GraphNode) -> Ref | None:
        if node.kind is NodeKind.MODULE:  # module-level code: from the first call it makes
            calls = self.graph.calls(node.id)
            start = calls[0][0] if calls else node.start_line
            ref = Ref(
                file_path=node.file_path,
                start_line=start,
                end_line=min(node.end_line, start + EXCERPT_LINES - 1),
            )
            return ref if self.check(ref, None) else None
        ref = Ref(
            file_path=node.file_path,
            start_line=node.start_line,
            end_line=min(node.end_line, node.start_line + EXCERPT_LINES - 1),
        )
        return ref if self.check(ref, short_name(node.qualified_name)) else None

    def snippet(self, node: GraphNode, ref: Ref) -> str:
        """The first lines from the ``def``/``class`` line (decorators are in the citation)."""
        first = ref.start_line
        if node.kind is not NodeKind.MODULE:
            first = self.graph.definition_line(node.id)
        lines = self.source.lines(node.file_path) or []
        last = min(node.end_line, first + SNIPPET_LINES - 1)
        return textwrap.dedent("\n".join(lines[first - 1 : last])).rstrip()

    def docstring_of(self, node: GraphNode) -> str:
        chunk = self.about.get((node.file_path, node.qualified_name, node.start_line))
        return first_sentence(chunk.docstring) if chunk is not None else ""

    def describe(self, node: GraphNode) -> str:
        """What the code says about itself: its docstring's first sentence, else its
        signature."""
        if node.kind is NodeKind.MODULE:
            return f"Code at the top level of `{node.file_path}`."
        said = self.docstring_of(node)
        if said:
            return said
        chunk = self.about.get((node.file_path, node.qualified_name, node.start_line))
        if chunk is not None and chunk.signature:
            return f"`{chunk.signature[:160]}` (no docstring)"
        return f"`{short_name(node.qualified_name)}` (no docstring)"

    def definition(self, node: GraphNode) -> Definition | None:
        ref = self.definition_ref(node)
        if ref is None:
            return None
        return Definition(node_id=node.id, name=node.qualified_name, kind=node.kind.value, ref=ref)


def _title(node: GraphNode) -> str:
    if node.kind is NodeKind.MODULE:
        return f"Running {node.file_path}"
    parts = node.qualified_name.split(".")
    owner = parts[-2] if len(parts) > 1 and parts[-2][:1].isupper() else None
    return f"{owner}.{parts[-1]}" if owner else f"{parts[-1]} ({node.file_path})"


def _walkthrough(
    writer: _Writer, entry: EntryPoint, steps: Sequence[FlowStep], checks: dict[str, int]
) -> Walkthrough | None:
    kept: dict[int, int] = {}  # index among the proposed steps -> step number
    written: list[Step] = []
    for index, flow in enumerate(steps):
        checks["steps_proposed"] += 1
        node = writer.graph.nodes[flow.node_id]
        ref = writer.definition_ref(node)
        if ref is None or (flow.parent is not None and flow.parent not in kept):
            checks["steps_dropped"] += 1
            continue
        call = None
        if flow.caller is not None and flow.line is not None:
            checks["calls_proposed"] += 1
            caller = writer.graph.nodes[flow.caller]
            at = Ref(file_path=caller.file_path, start_line=flow.line, end_line=flow.line)
            if writer.check(at, short_name(node.qualified_name)):
                call = at
            else:
                checks["calls_dropped"] += 1
        kept[index] = len(written) + 1
        written.append(
            Step(
                number=len(written) + 1,
                node_id=node.id,
                name=node.qualified_name,
                kind=node.kind.value,
                ref=ref,
                code=writer.snippet(node, ref),
                parent=None if flow.parent is None else kept[flow.parent],
                call=call,
                text=writer.describe(node),
            )
        )
    if not written:
        return None
    return Walkthrough(
        title=_title(writer.graph.nodes[entry.node_id]),
        kind=entry.kind,
        why=entry.why,
        reach=len(writer.graph.reach(entry.node_id)),
        steps=written,
    )


def _key_definitions(
    writer: _Writer, files: Sequence[str], centrality: dict[str, float], limit: int
) -> list[Definition]:
    here = set(files)
    nodes = sorted(
        (
            n
            for n in writer.graph.nodes.values()
            if n.file_path in here and n.kind is not NodeKind.MODULE
        ),
        key=lambda n: (-centrality.get(n.id, 0.0), n.id),
    )
    found: list[Definition] = []
    for node in nodes:
        definition = writer.definition(node)
        if definition is not None:
            found.append(definition)
        if len(found) == limit:
            break
    return found


def _group_name(files: Sequence[str]) -> str:
    """The folder the files share, and the two most central of them."""
    folders = [PurePosixPath(f).parent.parts for f in files]
    shared: list[str] = []
    for level in zip(*folders, strict=False):
        if len(set(level)) != 1:
            break
        shared.append(level[0])
    stems = []
    for path in files:
        pure = PurePosixPath(path)
        stem = pure.parent.name or pure.stem if pure.stem == "__init__" else pure.stem
        if stem not in stems:
            stems.append(stem)
    lead = ", ".join(stems[:2])
    return f"{'/'.join(shared)}: {lead}" if shared else lead


def _connected(group: Sequence[str], weights: dict[tuple[str, str], int]) -> bool:
    """False for the group of left-over files, none of which uses another."""
    members = set(group)
    return any(user in members and used in members for user, used in weights)


def _group_summary(writer: _Writer, key: Sequence[Definition]) -> str:
    """What the most central definitions say about themselves; else just their names."""
    said = []
    for definition in key[:3]:
        node = writer.graph.nodes[definition.node_id]
        text = writer.docstring_of(node)
        if text:
            said.append(f"`{short_name(definition.name)}`: {text}")
    if said:
        return " ".join(said)
    if not key:
        return "No functions or classes."
    names = ", ".join(f"`{short_name(d.name)}`" for d in key)
    return f"Main definitions: {names}. None of them has a docstring."


def _churn(commits: Sequence[Commit]) -> dict[str, int] | None:
    """Commits touching each file in the year up to the newest commit; None without history."""
    if not commits:
        return None
    dated = [(dt.datetime.fromisoformat(c.date), c) for c in commits]
    since = max(when for when, _ in dated) - dt.timedelta(days=CHURN_DAYS)
    counts: dict[str, int] = {}
    for when, commit in dated:
        if when >= since:
            for path in commit.files:
                counts[path] = counts.get(path, 0) + 1
    return counts


def _reading(
    writer: _Writer,
    centrality: dict[str, float],
    definitions: dict[str, float],
    churn: dict[str, int] | None,
) -> list[ReadingItem]:
    """Files ordered by the average of their two positions: by centrality and by recent
    change. Files without any definition are not worth a first week."""
    with_code = {n.file_path for n in writer.graph.nodes.values() if n.kind is not NodeKind.MODULE}
    files = sorted(with_code, key=lambda p: (-centrality.get(p, 0.0), p))
    central = {path: rank for rank, path in enumerate(files, start=1)}
    combined = dict(central)
    if churn is not None:
        changed = sorted(files, key=lambda p: (-churn.get(p, 0), central[p]))
        combined = {path: central[path] + rank for rank, path in enumerate(changed, start=1)}
    order = sorted(files, key=lambda p: (combined[p], central[p]))[:READING_ITEMS]
    items = []
    for path in order:
        why = f"number {central[path]} of {len(files)} by how much other code relies on it"
        commits = None
        if churn is not None:
            commits = churn.get(path, 0)
            why += f"; changed by {commits} commit(s) in the last year of history"
        items.append(
            ReadingItem(
                file_path=path,
                centrality_rank=central[path],
                commits=commits,
                definitions=_key_definitions(writer, [path], definitions, 3),
                why=why,
            )
        )
    return items


def build_tour(
    repo: Repository,
    files: Iterable[SourceFile],
    chunks: Iterable[Chunk],
    nodes: Sequence[GraphNode],
    edges: Sequence[GraphEdge],
    commits: Sequence[Commit],
    source: SourceAtCommit,
) -> Tour:
    graph = CallGraph(nodes, edges, source)
    writer = _Writer(graph, chunks, source)
    blobs = {f.path: f.blob_sha for f in files}
    weights = file_weights(graph, edges)
    centrality = file_centrality(graph, weights)
    definitions = definition_centrality(graph)

    clusters: list[Cluster] = []
    cluster_of: dict[str, int] = {}
    for number, group in enumerate(group_files(library_files(graph), weights, centrality), 1):
        key = _key_definitions(writer, group, definitions, KEY_DEFINITIONS)
        clusters.append(
            Cluster(
                id=number,
                name=_group_name(group) if _connected(group, weights) else "Other files",
                summary=_group_summary(writer, key),
                files=group,
                key_definitions=key,
                fingerprint=content_hash(
                    "\n".join(f"{path} {blobs.get(path, '')}" for path in sorted(group))
                ),
            )
        )
        cluster_of.update({path: number for path in group})
    crossing: dict[tuple[int, int], int] = {}
    for (user, used), weight in weights.items():
        pair = (cluster_of[user], cluster_of[used])
        if pair[0] != pair[1]:
            crossing[pair] = crossing.get(pair, 0) + weight

    checks = {"steps_proposed": 0, "steps_dropped": 0, "calls_proposed": 0, "calls_dropped": 0}
    walkthroughs = []
    for entry, steps in choose_walkthroughs(graph, find_entry_points(graph, edges, source)):
        walkthrough = _walkthrough(writer, entry, steps, checks)
        if walkthrough is not None:
            walkthroughs.append(walkthrough)

    return Tour(
        repository_id=repo.id,
        commit=repo.indexed_commit,
        clusters=clusters,
        links=[ClusterLink(source=a, target=b, weight=w) for (a, b), w in sorted(crossing.items())],
        walkthroughs=walkthroughs,
        reading=_reading(writer, centrality, definitions, _churn(commits)),
        checks=Checks(**checks),
    )

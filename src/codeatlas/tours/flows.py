"""Choose which walkthroughs to show and which steps each one has.

Two deterministic rules (fixed in docs/sprint8_protocol.md):

* walkthroughs: entry points by *reach*, largest first, skipping those already shown;
* steps: start at the entry point and repeatedly add, among everything called by a chosen step,
  the definition with the largest reach. ``order="breadth"`` instead adds them level by level;
  it exists as the comparison in the evaluation.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from codeatlas.tours.code import MAX_DEPTH, CallGraph
from codeatlas.tours.entry_points import EntryPoint

MAX_WALKTHROUGHS = 8
MAX_STEPS = 10
ALREADY_SHOWN = 0.7

Order = Literal["reach", "breadth"]


@dataclass(frozen=True)
class FlowStep:
    node_id: str
    parent: int | None  # index into the list of steps
    caller: str | None  # the definition the call is written in
    line: int | None  # and the line of the call
    depth: int


def flow_steps(
    graph: CallGraph, start: str, *, order: Order = "reach", limit: int = MAX_STEPS
) -> list[FlowStep]:
    """Up to ``limit`` steps from ``start``, listed depth first in call-line order."""
    chosen = [FlowStep(start, None, None, None, 0)]
    taken = {start}
    while len(chosen) < limit:
        options = [
            FlowStep(dst, index, caller, line, step.depth + 1)
            for index, step in enumerate(chosen)
            if step.depth < MAX_DEPTH
            for line, caller, dst in graph.calls(step.node_id)
            if dst not in taken
        ]
        if not options:
            break
        if order == "reach":
            best = min(
                options,
                key=lambda s: (-len(graph.reach(s.node_id)), s.depth, s.parent, s.line, s.node_id),
            )
        else:
            best = min(options, key=lambda s: (s.depth, s.parent, s.line, s.node_id))
        chosen.append(best)
        taken.add(best.node_id)

    # reading order: each step is followed by what it calls, in the order it calls them
    ordered: list[FlowStep] = []

    def visit(index: int, parent: int | None) -> None:
        step = chosen[index]
        ordered.append(FlowStep(step.node_id, parent, step.caller, step.line, step.depth))
        here = len(ordered) - 1
        children = [i for i, s in enumerate(chosen) if s.parent == index]
        for child in sorted(children, key=lambda i: (chosen[i].line, chosen[i].node_id)):
            visit(child, here)

    visit(0, None)
    return ordered


def choose_walkthroughs(
    graph: CallGraph, entries: Sequence[EntryPoint], *, limit: int = MAX_WALKTHROUGHS
) -> list[tuple[EntryPoint, list[FlowStep]]]:
    ranked = sorted(entries, key=lambda e: (-len(graph.reach(e.node_id)), e.node_id))
    shown: set[str] = set()
    chosen: list[tuple[EntryPoint, list[FlowStep]]] = []
    for entry in ranked:
        if len(chosen) == limit:
            break
        reach = graph.reach(entry.node_id)
        if not reach or entry.node_id in shown:
            continue
        everything = reach | {entry.node_id}
        if len(everything & shown) / len(everything) >= ALREADY_SHOWN:
            continue
        steps = flow_steps(graph, entry.node_id)
        shown.update(step.node_id for step in steps)
        chosen.append((entry, steps))
    return chosen

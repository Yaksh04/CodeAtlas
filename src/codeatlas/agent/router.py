"""Rule-based question router: cheap, explainable, and measured (see sprint5_protocol.md).

The first matching rule wins, in this order: history, references, flow, definition; anything
else is "explain". Each decision names the rule that made it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum


class Route(StrEnum):
    DEFINITION = "definition"  # where is X defined -> one retrieval pass
    REFERENCES = "references"  # who calls / uses X -> call sites from the code graph
    EXPLAIN = "explain"  # what / how about one thing -> one retrieval pass
    FLOW = "flow"  # multi-step behaviour or change impact -> agent
    HISTORY = "history"  # why / who / when it changed -> agent (it has git_log)


@dataclass(frozen=True)
class Decision:
    route: Route
    rule: str


_RULES: tuple[tuple[Route, str, str], ...] = (
    (Route.HISTORY, "why-changed", r"\bwhy (was|were|did|has|have)\b"),
    (Route.HISTORY, "who-changed", r"\bwho (last )?(wrote|modified|changed|added|removed)\b"),
    (Route.HISTORY, "when", r"\bwhen (was|were|did)\b"),
    (
        Route.HISTORY,
        "history-words",
        r"\b(commits?|history|recently|evolved|last (modified|changed)|introduced|"
        r"removed at some point)\b",
    ),
    (
        Route.REFERENCES,
        "who-uses",
        r"\b(who|what|which \w+)( \w+)? (calls?|uses?|invokes?|imports?|inherits?|"
        r"subclass(es)?|extends?|exercises?|references?)\b",
    ),
    (
        Route.REFERENCES,
        "passive-use",
        r"\b(is|are|get|gets)\b[^?]*\b(called|used|invoked|imported|referenced)\b",
    ),
    (
        Route.REFERENCES,
        "usage-words",
        r"\b(callers? of|references? to|usages? of|places (that|where))\b",
    ),
    (
        Route.FLOW,
        "change-impact",
        r"\b(affected|impact(ed)?|break|breaks)\b.*\b(if|when)\b|\bif i (change|rename|remove)\b",
    ),
    (
        Route.FLOW,
        "multi-step",
        r"\b(eventually|ends? up|reach(es)?|walk me through|trace|path from|flow|sequence|"
        r"propagat\w+|travels?|what happens (when|between))\b",
    ),
    (Route.FLOW, "from-to", r"\bfrom\b.+\bto\b"),
    (Route.DEFINITION, "bare-name", r"^\s*[A-Za-z_][\w.]*(\(\))?\s*$"),
    (
        Route.DEFINITION,
        "where-defined",
        r"\bwhere (is|are|can i find|do i find)\b|\bdefinition of\b|"
        r"\b(which|what) (file|module) (implements|defines|contains)\b|"
        r"\bin which (file|module)\b|^\s*(find|locate|show me)\b",
    ),
)
_COMPILED = tuple((route, name, re.compile(pattern, re.I)) for route, name, pattern in _RULES)


def route_question(question: str) -> Decision:
    for route, name, pattern in _COMPILED:
        if pattern.search(question):
            return Decision(route, name)
    return Decision(Route.EXPLAIN, "default")

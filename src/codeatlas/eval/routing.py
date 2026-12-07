"""Routing accuracy: does the router pick the expected route?

Two label sources: ``router_questions.jsonl`` (written for this, before the rules), and the
categories of the retrieval datasets mapped onto routes. See sprint5_protocol.md for why both
are optimistic.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from codeatlas.agent.router import Route, route_question
from codeatlas.core.models import QuestionCategory
from codeatlas.eval.dataset import load_dataset

CATEGORY_ROUTES = {
    QuestionCategory.SYMBOL_LOOKUP: Route.DEFINITION,
    QuestionCategory.DEFINITION: Route.DEFINITION,
    QuestionCategory.REFERENCE: Route.REFERENCES,
    QuestionCategory.SINGLE_HOP: Route.EXPLAIN,
    QuestionCategory.DEBUGGING: Route.EXPLAIN,
    QuestionCategory.MULTI_HOP: Route.FLOW,
    QuestionCategory.CHANGE_IMPACT: Route.FLOW,
    QuestionCategory.CROSS_FILE: Route.FLOW,
    QuestionCategory.HISTORY: Route.HISTORY,
}

Labelled = tuple[str, str, Route]  # id, question, expected route


def load_router_questions(path: Path) -> list[Labelled]:
    records = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    if not records or "_meta" not in records[0]:
        raise ValueError(f"{path}: first line must be a _meta record")
    return [(r["id"], r["question"], Route(r["route"])) for r in records[1:]]


def from_dataset(path: Path) -> list[Labelled]:
    """Answerable questions whose category implies a route."""
    return [
        (q.id, q.question, CATEGORY_ROUTES[q.category])
        for q in load_dataset(path).questions
        if q.answerable and q.category in CATEGORY_ROUTES
    ]


def routing_report(name: str, questions: Iterable[Labelled]) -> str:
    rows = [(i, q, want, route_question(q)) for i, q, want in questions]
    right = sum(want is got.route for _, _, want, got in rows)
    totals = Counter(want for _, _, want, _ in rows)
    hits = Counter(want for _, _, want, got in rows if want is got.route)
    out = [
        f"## {name}: {right}/{len(rows)} correct ({right / len(rows):.3f})",
        "",
        "| expected route | correct | of |",
        "|---|---|---|",
    ]
    out += [f"| {r.value} | {hits[r]} | {totals[r]} |" for r in Route if totals[r]]
    wrong = [row for row in rows if row[2] is not row[3].route]
    if wrong:
        out += ["", "Misrouted:"]
        out += [
            f"- {i} expected {want.value}, got {got.route.value} ({got.rule}): {q}"
            for i, q, want, got in wrong
        ]
    return "\n".join(out) + "\n"

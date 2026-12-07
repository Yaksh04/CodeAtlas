"""Graph edge precision against a hand-checked sample.

Label file (JSONL): a ``_meta`` line, then one record per sampled edge::

    {"stratum": "calls/ambiguous/src/", "src": "...", "dst": "...", "line": 12,
     "correct": false, "note": "receiver is a click.Context"}

``correct`` means the target really can be what that call or base class refers to at run time.
Only precision is measured here: nothing says which true edges are missing.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from codeatlas.core.models import GraphEdge


class EdgeLabel(BaseModel):
    model_config = ConfigDict(extra="forbid")
    stratum: str
    src: str
    dst: str
    line: int
    correct: bool
    note: str | None = None


def load_edge_labels(path: Path) -> tuple[dict[str, Any], list[EdgeLabel]]:
    lines = [x for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    first = json.loads(lines[0]) if lines else {}
    if "_meta" not in first:
        raise ValueError(f"{path}: first line must be a _meta record")
    return first["_meta"], [EdgeLabel.model_validate_json(x) for x in lines[1:]]


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a proportion; sensible even at 0% or 100%."""
    if total == 0:
        return (0.0, 1.0)
    p = successes / total
    centre = p + z * z / (2 * total)
    spread = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    scale = 1 + z * z / total
    return (
        round(max(0.0, (centre - spread) / scale), 3),
        round(min(1.0, (centre + spread) / scale), 3),
    )


def edge_precision(
    labels: Iterable[EdgeLabel], edges: Iterable[GraphEdge]
) -> dict[str, dict[str, Any]]:
    """Per stratum, over the labelled edges that the graph still contains. ``missing`` counts
    labelled edges that have disappeared (a changed builder needs a fresh sample)."""
    present = {(e.src, e.dst, e.evidence_line) for e in edges}
    report: dict[str, dict[str, Any]] = {}
    for label in labels:
        row = report.setdefault(label.stratum, {"checked": 0, "correct": 0, "missing": 0})
        if (label.src, label.dst, label.line) not in present:
            row["missing"] += 1
            continue
        row["checked"] += 1
        row["correct"] += label.correct
    for row in report.values():
        checked = row["checked"]
        row["precision"] = round(row["correct"] / checked, 3) if checked else None
        row["interval_95"] = wilson_interval(row["correct"], checked)
    return report

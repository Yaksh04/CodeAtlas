"""Side-by-side table of finished eval runs: the ablation table.

Runs are only comparable when they were scored on the same questions at the same commit, so
that is checked rather than assumed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from codeatlas.eval.stats import paired_bootstrap


def _table(header: list[str], body: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in body]
    return "\n".join(lines)


def _load(run_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    return config, metrics


def _per_question(run_dir: Path, metric: str) -> dict[str, float]:
    text = (run_dir / "per_question.jsonl").read_text(encoding="utf-8")
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    return {r["id"]: float(r["scores"][metric]) for r in rows}


def _differences(run_dirs: list[Path], names: list[str], metrics: list[str]) -> list[str]:
    """Each run against the first, question by question. ``*`` marks an interval that
    excludes zero."""
    body = []
    for name, run_dir in zip(names[1:], run_dirs[1:], strict=True):
        cells = [name]
        for metric in metrics:
            base = _per_question(run_dirs[0], metric)
            other = _per_question(run_dir, metric)
            diffs = [other[q] - base[q] for q in sorted(base)]
            centre, low, high = paired_bootstrap(diffs)
            mark = " *" if low > 0 or high < 0 else ""
            better, worse = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
            cells.append(f"{centre:+.3f} [{low:+.3f}, {high:+.3f}]{mark} ({better}/{worse})")
        body.append(cells)
    header = ["run", *(f"{m}: change [95% interval] (better/worse)" for m in metrics)]
    return [
        "",
        f"## Difference from {names[0]} (paired bootstrap; * = interval excludes zero)",
        "",
        _table(header, body),
    ]


def comparison_report(run_dirs: list[Path]) -> str:
    runs = [_load(d) for d in run_dirs]
    for key in ("commit", "dataset_sha256"):
        if len({config[key] for config, _ in runs}) > 1:
            raise ValueError(f"runs are not comparable: they differ in {key}")

    names = [config["config"]["name"] for config, _ in runs]
    first = runs[0][1]
    ks = sorted(int(k.split("@")[1]) for k in first["overall"] if k.startswith("recall@"))
    columns = ["mrr", *(f"recall@{k}" for k in ks), f"file_recall@{max(ks)}"]

    overall = [
        [
            name,
            *(f"{metrics['overall'][c]:.3f}" for c in columns),
            f"{metrics['latency_ms']['median']:.1f}",
        ]
        for name, (_, metrics) in zip(names, runs, strict=True)
    ]
    out = [
        "# Ablation comparison",
        f"commit `{runs[0][0]['commit'][:12]}` | dataset `{runs[0][0]['dataset_sha256'][:12]}` "
        f"| {first['overall']['n']} answerable questions",
        "",
        _table(["run", *columns, "median ms"], overall),
    ]
    if len(run_dirs) > 1:
        out += _differences(run_dirs, names, ["mrr", f"recall@{max(ks)}"])
    for metric in ("mrr", f"recall@{max(ks)}"):
        body = [
            [
                category,
                str(first["by_category"][category]["n"]),
                *(f"{metrics['by_category'][category][metric]:.3f}" for _, metrics in runs),
            ]
            for category in first["by_category"]
        ]
        out += [
            "",
            f"## {metric} by question category",
            "",
            _table(["category", "n", *names], body),
        ]
    return "\n".join(out) + "\n"

"""Exploratory sweep of the graph-expansion settings: one setting changed at a time from row 4.

Development set only (see docs/sprint4_protocol.md). Prints each variant against row 3.

Usage:
    python scripts/sweep_graph.py [--results-dir results/sweep]
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path
from typing import Any

from codeatlas.eval.compare import comparison_report
from codeatlas.eval.runner import EvalConfig, run_eval

CONFIGS = Path(__file__).resolve().parent.parent / "configs"

# name -> settings changed relative to row 4
VARIANTS: dict[str, dict[str, Any]] = {
    "depth2": {"depth": 2},
    "calls_only": {"edge_types": ["calls"]},
    "defines_only": {"edge_types": ["defines"]},
    "plus_inherits": {"edge_types": ["calls", "defines", "inherits"]},
    "plus_tests": {"edge_types": ["calls", "defines", "tests"]},
    "plus_ambiguous": {"confidences": ["resolved", "ambiguous"]},
    "slots1": {"slots": 1},
    "slots5": {"slots": 5},
    "incoming": {"direction": "in"},
    "outgoing": {"direction": "out"},
}


def variant(base: EvalConfig, name: str, changes: dict[str, Any]) -> EvalConfig:
    retriever = copy.deepcopy(base.retriever.model_dump())
    retriever["params"].update(changes)
    return EvalConfig.model_validate(
        {**base.model_dump(), "name": f"graph_{name}", "retriever": retriever}
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("results/sweep"))
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]

    row3, base_dir = EvalConfig.load(CONFIGS / "row3_hybrid_ast.yaml")
    row4, _ = EvalConfig.load(CONFIGS / "row4_graph.yaml")
    configs = [row3, row4]
    configs += [variant(row4, name, changes) for name, changes in VARIANTS.items()]
    runs = []
    for cfg in configs:
        cfg = cfg.model_copy(update={"dataset": row4.dataset})  # same questions for all
        runs.append(run_eval(cfg, base_dir, results_root=args.results_dir))
        print(f"done {cfg.name}", flush=True)
    report = comparison_report(runs)
    target = args.results_dir / "sweep.md"
    target.write_text(report, encoding="utf-8")
    print(report)
    print(f"written to {target}")


if __name__ == "__main__":
    main()

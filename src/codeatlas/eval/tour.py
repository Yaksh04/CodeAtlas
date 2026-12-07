"""Tour flow coverage: does a tour show the flows someone listed as the main ones?

Definitions (fixed in docs/sprint8_protocol.md; change only through a reviewed pull request):

* a flow is a set of definitions;
* its **step recall** is the largest share of them found in any one walkthrough;
* it is **recovered** when that is at least 0.5;
* **steps shown anywhere** is the share of all flow definitions that appear in some walkthrough.

Two comparisons say what the numbers are worth: the same walkthroughs filled breadth first, and
simply listing the most central definitions.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from codeatlas.eval.runner import new_run_dir
from codeatlas.index.pipeline import DB_NAME, build_index, index_exists, index_path
from codeatlas.index.store import ChunkStore
from codeatlas.ingest.chunker import get_chunker
from codeatlas.ingest.repo import resolve_repository
from codeatlas.tours.cache import tour_from_index
from codeatlas.tours.code import CallGraph
from codeatlas.tours.flows import flow_steps
from codeatlas.tours.modules import definition_centrality
from codeatlas.verify.checker import SourceAtCommit

RECOVERED = 0.5


class Flow(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    name: str
    steps: list[str] = Field(min_length=2)  # qualified names


def load_flows(path: Path) -> tuple[dict[str, str], list[Flow]]:
    lines = [x for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    meta = json.loads(lines[0])["meta"]
    flows = [Flow.model_validate_json(line) for line in lines[1:]]
    if len({f.id for f in flows}) != len(flows):
        raise ValueError(f"{path}: flow ids repeat")
    return meta, flows


def score_walkthroughs(flows: Sequence[Flow], walkthroughs: Sequence[set[str]]) -> dict[str, Any]:
    everything = set().union(*walkthroughs) if walkthroughs else set()
    per_flow: list[dict[str, Any]] = []
    recalls: list[float] = []
    for flow in flows:
        wanted = set(flow.steps)
        best = max((len(wanted & shown) / len(wanted) for shown in walkthroughs), default=0.0)
        recalls.append(best)
        per_flow.append(
            {
                "id": flow.id,
                "name": flow.name,
                "step_recall": round(best, 4),
                "recovered": best >= RECOVERED,
                "missing_everywhere": sorted(wanted - everything),
            }
        )
    total = sum(len(set(f.steps)) for f in flows)
    anywhere = sum(len(set(f.steps) & everything) for f in flows)
    return {
        "flows": len(flows),
        "recovered": sum(r >= RECOVERED for r in recalls),
        "mean_step_recall": round(sum(recalls) / len(recalls), 4),
        "steps_shown_anywhere": round(anywhere / total, 4),
        "per_flow": per_flow,
    }


def shown_anywhere(flows: Sequence[Flow], names: set[str]) -> float:
    total = sum(len(set(f.steps)) for f in flows)
    return round(sum(len(set(f.steps) & names) for f in flows) / total, 4)


def _report(name: str, metrics: dict[str, Any]) -> str:
    tour, breadth = metrics["tour"], metrics["breadth_first"]
    central = metrics["central"]["steps_shown_anywhere"]
    out = [
        f"# Tour flow coverage: {name}",
        "",
        f"{metrics['walkthroughs']} walkthroughs showing {metrics['definitions_shown']} "
        "definitions.",
        "",
        "| | tour | breadth first | most central list |",
        "|---|---|---|---|",
        f"| flows recovered (of {tour['flows']}) | {tour['recovered']} | "
        f"{breadth['recovered']} | - |",
        f"| mean step recall | {tour['mean_step_recall']:.3f} | "
        f"{breadth['mean_step_recall']:.3f} | - |",
        f"| flow definitions shown anywhere | {tour['steps_shown_anywhere']:.3f} | "
        f"{breadth['steps_shown_anywhere']:.3f} | {central:.3f} |",
        "",
        "| flow | step recall | recovered | never shown |",
        "|---|---|---|---|",
    ]
    for row in tour["per_flow"]:
        missing = ", ".join(f"`{n.rsplit('.', 1)[-1]}`" for n in row["missing_everywhere"]) or "-"
        mark = "yes" if row["recovered"] else "no"
        out.append(f"| {row['id']} {row['name']} | {row['step_recall']:.2f} | {mark} | {missing} |")
    checks = metrics["checks"]
    out += [
        "",
        f"Citation checks: {checks['steps_proposed'] - checks['steps_dropped']} of "
        f"{checks['steps_proposed']} steps and "
        f"{checks['calls_proposed'] - checks['calls_dropped']} of {checks['calls_proposed']} "
        "call lines passed.",
    ]
    return "\n".join(out) + "\n"


def run_tour_eval(
    flows_path: Path, *, home: Path | None = None, results_root: Path | None = None
) -> Path:
    meta, flows = load_flows(flows_path)
    repo = resolve_repository(meta["repo"], meta["commit"], home)
    chunker = get_chunker("ast")
    if not index_exists(repo, chunker, home):
        build_index(repo, chunker, home)
    directory = index_path(repo, chunker, home)
    with ChunkStore(directory / DB_NAME) as store:
        nodes = list(store.iter_nodes())
        edges = list(store.iter_edges())
    graph = CallGraph(nodes, edges, SourceAtCommit(Path(repo.local_path), repo.indexed_commit))
    known = {n.qualified_name for n in graph.nodes.values()}
    unknown = sorted({name for f in flows for name in f.steps} - known)
    if unknown:
        raise ValueError(f"{flows_path.name} names definitions that do not exist: {unknown}")

    tour = tour_from_index(directory, repo)
    walkthroughs = [{s.name for s in w.steps} for w in tour.walkthroughs]
    breadth = [
        {
            graph.nodes[s.node_id].qualified_name
            for s in flow_steps(graph, w.steps[0].node_id, order="breadth")
        }
        for w in tour.walkthroughs
    ]
    shown = {s.node_id for w in tour.walkthroughs for s in w.steps}
    centrality = definition_centrality(graph)
    central = sorted(centrality, key=lambda i: (-centrality[i], i))[: len(shown)]
    metrics = {
        "walkthroughs": len(walkthroughs),
        "definitions_shown": len(shown),
        "tour": score_walkthroughs(flows, walkthroughs),
        "breadth_first": score_walkthroughs(flows, breadth),
        "central": {
            "steps_shown_anywhere": shown_anywhere(
                flows, {graph.nodes[i].qualified_name for i in central}
            )
        },
        "checks": tour.checks.model_dump(),
    }
    out = new_run_dir((results_root or Path("results")) / f"tour-{flows_path.stem}")
    config = {
        "flows": flows_path.name,
        "flows_sha256": hashlib.sha256(flows_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        "repository": repo.id,
        "commit": repo.indexed_commit,
        "tour_version": tour.version,
    }
    for file_name, value in (("config.json", config), ("metrics.json", metrics)):
        (out / file_name).write_text(
            json.dumps(value, indent=2, sort_keys=True), encoding="utf-8", newline="\n"
        )
    (out / "report.md").write_text(_report(flows_path.stem, metrics), encoding="utf-8")
    (out / "tour.json").write_text(tour.model_dump_json(indent=2), encoding="utf-8")
    return out

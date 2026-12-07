"""Draw a random sample of graph edges for manual checking, with the code around each one.

Usage:
    python scripts/sample_edges.py <repo url or path> <commit> [--seed 1]

Label each sampled edge in datasets/flask_edge_labels.jsonl as correct or not: "correct" means
the target really can be what that call (or base class) refers to at run time.
"""

from __future__ import annotations

import argparse
import random
import re
import sys
from pathlib import Path

from codeatlas.core.models import Confidence, EdgeType, GraphEdge
from codeatlas.index.pipeline import build_index, index_exists, open_store
from codeatlas.ingest.chunker import AstChunker
from codeatlas.ingest.repo import resolve_repository
from codeatlas.verify.checker import SourceAtCommit

# how many edges to draw from each stratum
SAMPLE = (
    (EdgeType.CALLS, Confidence.RESOLVED, "", 40),
    (EdgeType.CALLS, Confidence.AMBIGUOUS, "", 30),
    (EdgeType.INHERITS, Confidence.RESOLVED, "", 10),
    # The random draw above is dominated by tests; library code is what retrieval follows.
    # New strata go at the END, so earlier draws (and their labels) do not change.
    (EdgeType.CALLS, Confidence.AMBIGUOUS, "src/", 20),
)


def draw_sample(edges: list[GraphEdge], seed: int) -> list[tuple[str, GraphEdge]]:
    """``(stratum name, edge)`` in sample order; deterministic for a seed and a graph."""
    rng = random.Random(seed)
    drawn = []
    for edge_type, confidence, prefix, count in SAMPLE:
        pool = [
            e
            for e in edges
            if e.type is edge_type
            and e.confidence is confidence
            and e.evidence_file.startswith(prefix)
        ]
        stratum = f"{edge_type.value}/{confidence.value}/{prefix or 'all'}"
        drawn += [(stratum, e) for e in rng.sample(pool, min(count, len(pool)))]
    return drawn


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("commit")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]

    repo = resolve_repository(args.source, args.commit)
    if not index_exists(repo, AstChunker()):
        build_index(repo, AstChunker())
    source = SourceAtCommit(Path(repo.local_path), repo.indexed_commit)
    with open_store(repo, AstChunker()) as store:
        edges = list(store.iter_edges())
        nodes = {n.id: n for n in store.iter_nodes()}

    previous = None
    for number, (stratum, edge) in enumerate(draw_sample(edges, args.seed), start=1):
        if stratum != previous:
            print(f"\n######## {stratum}")
            previous = stratum
        caller, target = nodes[edge.src], nodes[edge.dst or ""]
        lines = source.lines(edge.evidence_file) or []
        head = edge.dst_name.split(".")[0]
        binding = re.compile(
            rf"(\b{re.escape(head)}\b\s*(=[^=]|:)|\bas {re.escape(head)}\b"
            rf"|import .*\b{re.escape(head)}\b|def \w+\(.*\b{re.escape(head)}\b)"
        )
        context = [
            f"    {i}| {lines[i - 1].strip()}"
            for i in range(caller.start_line, edge.evidence_line)
            if head not in ("self", "cls") and binding.search(lines[i - 1])
        ][-2:]
        print(
            f"\n[{number}] {caller.qualified_name}  ->  {target.qualified_name}"
            f"   written `{edge.dst_name}`  {edge.evidence_file}:{edge.evidence_line}"
        )
        print("\n".join(context))
        print(f"    {edge.evidence_line}> {lines[edge.evidence_line - 1].strip()}")


if __name__ == "__main__":
    main()

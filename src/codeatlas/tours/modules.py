"""The architecture map: files, how strongly they use each other, and groups of them.

Files are grouped with Louvain community detection (networkx), seeded so the same graph always
gives the same groups. A small change to the code can still move files between groups.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import networkx as nx

from codeatlas.core.models import Confidence, EdgeType, GraphEdge, NodeKind
from codeatlas.tours.code import CallGraph, pagerank

MAX_GROUPS = 10  # smaller groups are merged into one
_USES = (EdgeType.IMPORTS, EdgeType.CALLS, EdgeType.INHERITS)


def file_weights(graph: CallGraph, edges: Sequence[GraphEdge]) -> dict[tuple[str, str], int]:
    """``(using file, used file) -> number of resolved imports, calls and base classes``."""
    weights: Counter[tuple[str, str]] = Counter()
    for edge in edges:
        if edge.type not in _USES or edge.confidence is not Confidence.RESOLVED:
            continue
        source, target = graph.nodes.get(edge.src), graph.nodes.get(edge.dst or "")
        if source is None or target is None or source.file_path == target.file_path:
            continue
        weights[(source.file_path, target.file_path)] += 1
    return dict(weights)


def library_files(graph: CallGraph) -> list[str]:
    return sorted(n.file_path for n in graph.nodes.values() if n.kind is NodeKind.MODULE)


def file_centrality(graph: CallGraph, weights: dict[tuple[str, str], int]) -> dict[str, float]:
    """PageRank over files: a file that central files use is central."""
    return pagerank(library_files(graph), {k: float(v) for k, v in weights.items()})


def definition_centrality(graph: CallGraph) -> dict[str, float]:
    """PageRank over definitions along the resolved call graph."""
    ids = [i for i, n in graph.nodes.items() if n.kind is not NodeKind.MODULE]
    weights = {(i, dst): 1.0 for i in graph.nodes for _, _, dst in graph.calls(i)}
    return pagerank(ids, weights)


def group_files(
    files: Sequence[str],
    weights: dict[tuple[str, str], int],
    centrality: dict[str, float],
    *,
    seed: int = 0,
) -> list[list[str]]:
    """Groups of files, largest first, each ordered most central first. Files that use nothing
    and are used by nothing, and groups beyond ``MAX_GROUPS``, end up together in the last."""
    network: nx.Graph = nx.Graph()
    network.add_nodes_from(sorted(files))
    undirected: Counter[tuple[str, str]] = Counter()
    for (source, target), weight in weights.items():
        first, second = sorted((source, target))
        undirected[(first, second)] += weight
    for (first, second), weight in sorted(undirected.items()):
        network.add_edge(first, second, weight=weight)
    if not network:
        return []
    found = nx.community.louvain_communities(network, weight="weight", seed=seed)
    groups = sorted((sorted(g) for g in found), key=lambda g: (-len(g), g[0]))
    kept = [g for g in groups if len(g) > 1]
    rest = [path for g in groups if len(g) == 1 for path in g]
    if len(kept) > MAX_GROUPS - 1:
        rest += [path for g in kept[MAX_GROUPS - 1 :] for path in g]
        kept = kept[: MAX_GROUPS - 1]
    if rest:
        kept.append(sorted(rest))
    return [sorted(g, key=lambda p: (-centrality.get(p, 0.0), p)) for g in kept]

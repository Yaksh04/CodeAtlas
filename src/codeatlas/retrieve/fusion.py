"""Reciprocal Rank Fusion: merge ranked lists using positions only.

    score(d) = sum over lists containing d of 1 / (k + rank of d in that list)

Ranks (not raw scores) are used because BM25 scores and cosine similarities are on unrelated
scales. ``k`` (60 in the original paper) damps the advantage of the very top positions.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence


def reciprocal_rank_fusion(
    rankings: Mapping[str, Sequence[str]], k: int = 60
) -> list[tuple[str, float]]:
    """``rankings`` maps a source name to document ids, best first.

    Ties are common (rank 1 in one list scores the same as rank 1 in another), so the rule is
    explicit: the document ranked higher by the earlier-listed source wins, then the next
    source, then the id.
    """
    if k < 0:
        raise ValueError("k must be >= 0")
    ranks: dict[str, list[float]] = {}  # doc -> rank per source, inf when absent
    for position, ranking in enumerate(rankings.values()):
        for rank, doc in enumerate(ranking, start=1):
            per_source = ranks.setdefault(doc, [math.inf] * len(rankings))
            per_source[position] = min(per_source[position], rank)
    scores = {doc: math.fsum(1 / (k + r) for r in rs if r != math.inf) for doc, rs in ranks.items()}
    return sorted(scores.items(), key=lambda item: (-item[1], ranks[item[0]], item[0]))

"""Hybrid retriever: run several retrievers and fuse their rankings with RRF.

Plain RRF can push an exact name off the top: for ``Scaffold.route`` the embedding side ranks a
sibling method first, and two good ranks outvote one perfect one. So when the *whole* query is
a single name, chunks that define it are moved to the front (``pin_exact_names``). Questions
written in words are never affected.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from codeatlas.core.models import Provenance, Query, RetrievalResult
from codeatlas.retrieve.base import Retriever
from codeatlas.retrieve.fusion import reciprocal_rank_fusion

_BARE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")


class HybridRetriever:
    name = "hybrid"

    def __init__(
        self,
        retrievers: Mapping[str, Retriever],
        *,
        rrf_k: int = 60,
        candidates: int = 50,
        pin_exact_names: bool = True,
    ) -> None:
        """``candidates`` is how deep each retriever is asked to go before fusing. The order of
        ``retrievers`` is the tie-break priority (see ``fusion``)."""
        self._retrievers = dict(retrievers)
        self.rrf_k = rrf_k
        self.candidates = candidates
        self.pin_exact_names = pin_exact_names
        self.embeddings_computed = sum(r.embeddings_computed for r in self._retrievers.values())
        self.stats: dict[str, Any] = {
            "rrf_k": rrf_k,
            "candidates": candidates,
            "pin_exact_names": pin_exact_names,
            **{name: r.stats for name, r in self._retrievers.items()},
        }

    def retrieve(self, query: Query, k: int) -> list[RetrievalResult]:
        """Best first. ``score`` is the RRF score, so a pinned result can outrank a higher one."""
        depth = max(self.candidates, k)
        per_source = {
            name: {r.chunk_id: r for r in retriever.retrieve(query, depth)}
            for name, retriever in self._retrievers.items()
        }
        fused = reciprocal_rank_fusion(
            {name: list(results) for name, results in per_source.items()}, k=self.rrf_k
        )
        pinned: set[str] = set()
        if self.pin_exact_names and _BARE_NAME.fullmatch(query.text.strip()):
            pinned = {
                chunk_id
                for results in per_source.values()
                for chunk_id, result in results.items()
                if any(step.stage == "exact_name" for step in result.provenance)
            }
            fused.sort(key=lambda item: item[0] not in pinned)  # stable: keeps RRF order

        output = []
        for rank, (chunk_id, score) in enumerate(fused[:k], start=1):
            provenance = [
                step
                for results in per_source.values()
                if chunk_id in results
                for step in results[chunk_id].provenance
            ]
            provenance.append(Provenance(stage="rrf", score=score))
            if chunk_id in pinned:
                provenance.append(Provenance(stage="name_pin", score=score))
            output.append(
                RetrievalResult(
                    chunk_id=chunk_id, score=score, rank=rank, stage="rrf", provenance=provenance
                )
            )
        return output

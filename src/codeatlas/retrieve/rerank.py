"""Re-ranking: a cross-encoder reads the question and one chunk *together* and scores the pair.

Far more accurate in principle than comparing two separately made embeddings, and far slower,
so it only re-orders a short candidate list produced by another retriever.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field

from codeatlas.core.models import Chunk, Provenance, Query, RetrievalResult
from codeatlas.retrieve.base import Retriever
from codeatlas.retrieve.dense import embedding_text


class RerankerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str
    revision: str
    max_length: int = Field(default=512, ge=16)  # tokens of question + chunk
    batch_size: int = Field(default=16, ge=1)


DEFAULT_RERANKER = RerankerConfig(
    model="BAAI/bge-reranker-base",
    revision="2cfc18c9415c912f9d8155881c133215df768a70",
)


class Reranker(Protocol):
    model_key: str

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        """One relevance score per text; higher is better. Only the order matters."""
        ...


class CrossEncoderReranker:
    """A local sentence-transformers cross-encoder on the CPU, loaded on first use."""

    def __init__(self, config: RerankerConfig) -> None:
        self.config = config
        self.model_key = f"{config.model}@{config.revision}|max_length={config.max_length}"
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:
                raise ImportError(
                    "re-ranking needs the optional extra: pip install -e '.[dense]'"
                ) from exc
            self._model = CrossEncoder(
                self.config.model,
                revision=self.config.revision,
                max_length=self.config.max_length,
                device="cpu",
                trust_remote_code=False,
            )
        return self._model

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        scores = self._load().predict(
            [(query, text) for text in texts],
            batch_size=self.config.batch_size,
            show_progress_bar=False,
        )
        return [float(s) for s in scores]


class RerankRetriever:
    name = "rerank"

    def __init__(
        self,
        base: Retriever,
        chunks: Iterable[Chunk],
        reranker: Reranker,
        *,
        candidates: int = 30,
        include_header: bool = True,
    ) -> None:
        self.base = base
        self.reranker = reranker
        self.candidates = candidates
        self.include_header = include_header
        self._chunks = {c.id: c for c in chunks}
        self.embeddings_computed = base.embeddings_computed
        self.stats: dict[str, Any] = {
            "reranker": reranker.model_key,
            "candidates": candidates,
            "include_header": include_header,
            "base": base.stats,
        }

    def retrieve(self, query: Query, k: int) -> list[RetrievalResult]:
        results = self.base.retrieve(query, max(self.candidates, k))
        scores = self.reranker.score(
            query.text,
            [embedding_text(self._chunks[r.chunk_id], self.include_header) for r in results],
        )

        def order(pair: tuple[RetrievalResult, float]) -> tuple[bool, float, int]:
            result, score = pair
            # An exact-name pin (the query was just a name) survives re-ranking.
            pinned = any(step.stage == "name_pin" for step in result.provenance)
            return (not pinned, 0.0 if pinned else -score, result.rank)

        ranked = sorted(zip(results, scores, strict=True), key=order)[:k]
        return [
            RetrievalResult(
                chunk_id=result.chunk_id,
                score=score,
                rank=rank,
                stage="rerank",
                provenance=[*result.provenance, Provenance(stage="rerank", score=score)],
            )
            for rank, (result, score) in enumerate(ranked, start=1)
        ]

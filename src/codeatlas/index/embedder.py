"""Embedding model interface and its sentence-transformers implementation.

Everything downstream depends on the ``Embedder`` protocol only, so ablations can swap models
(and tests can use a tiny deterministic fake without downloading anything).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field

Vectors = npt.NDArray[np.float32]


class EmbedderConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str
    revision: str  # commit of the model repository; without it a run is not reproducible
    query_prefix: str = ""  # some models expect an instruction in front of queries only
    max_seq_length: int | None = Field(default=None, ge=8)  # None = the model's own default
    batch_size: int = Field(default=32, ge=1)


# Chosen before any dense results were seen: small enough for a CPU, MIT licensed, 512-token
# context, and loads without running custom code from the model repository.
DEFAULT_EMBEDDER = EmbedderConfig(
    model="BAAI/bge-small-en-v1.5",
    revision="5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
    query_prefix="Represent this sentence for searching relevant passages: ",
)


class Embedder(Protocol):
    cache_key: str  # changes whenever the same text would get a different document vector

    def embed_documents(self, texts: Sequence[str]) -> Vectors:
        """``(len(texts), dim)`` L2-normalized float32 vectors."""
        ...

    def embed_query(self, text: str) -> Vectors:
        """One ``(dim,)`` L2-normalized vector."""
        ...

    def count_truncated(self, texts: Sequence[str]) -> int:
        """How many texts are longer than the model reads (their tail is ignored)."""
        ...


class SentenceTransformerEmbedder:
    """Runs a local model on the CPU. The model is loaded on first use."""

    def __init__(self, config: EmbedderConfig) -> None:
        self.config = config
        length = config.max_seq_length or "default"
        self.cache_key = f"{config.model}@{config.revision}|max_seq_length={length}"
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError(
                    "dense retrieval needs the optional extra: pip install -e '.[dense]'"
                ) from exc
            model = SentenceTransformer(
                self.config.model,
                revision=self.config.revision,
                device="cpu",
                trust_remote_code=False,
            )
            if self.config.max_seq_length is not None:
                model.max_seq_length = self.config.max_seq_length
            self._model = model
        return self._model

    def _encode(self, texts: list[str]) -> Vectors:
        vectors = self._load().encode(
            texts,
            batch_size=self.config.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_documents(self, texts: Sequence[str]) -> Vectors:
        return self._encode(list(texts))

    def embed_query(self, text: str) -> Vectors:
        return np.asarray(self._encode([self.config.query_prefix + text])[0], dtype=np.float32)

    def count_truncated(self, texts: Sequence[str]) -> int:
        model = self._load()
        limit = model.max_seq_length
        return sum(
            len(model.tokenizer(text, add_special_tokens=True, verbose=False)["input_ids"]) > limit
            for text in texts
        )

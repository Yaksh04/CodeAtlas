"""Test doubles: no model downloads, no network, fully deterministic."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence

import numpy as np

from codeatlas.index.embedder import EmbedderConfig, Vectors
from codeatlas.llm.base import LLMResponse
from codeatlas.retrieve.tokenize import tokenize


def evidence_reply(*claims: tuple[str, list[str]]) -> str:
    if not claims:
        return json.dumps({"claims": [], "abstain": True})
    return json.dumps({"claims": [{"text": text, "evidence_ids": ids} for text, ids in claims]})


class FakeEmbedder:
    """Bag-of-words hashed into a few dimensions: texts sharing words are similar."""

    def __init__(self, config: EmbedderConfig | None = None, max_tokens: int = 1000) -> None:
        self.cache_key = f"fake:{config.model if config else 'default'}"
        self.max_tokens = max_tokens
        self.documents_embedded: list[str] = []

    def _vector(self, text: str) -> Vectors:
        vector = np.zeros(128, dtype=np.float32)
        for token in tokenize(text, drop_stopwords=True):
            vector[int(hashlib.sha256(token.encode()).hexdigest(), 16) % 128] += 1.0
        norm = np.linalg.norm(vector)
        if norm == 0:
            vector[0], norm = 1.0, 1.0
        return np.asarray(vector / norm, dtype=np.float32)

    def embed_documents(self, texts: Sequence[str]) -> Vectors:
        self.documents_embedded.extend(texts)
        return np.stack([self._vector(t) for t in texts])

    def embed_query(self, text: str) -> Vectors:
        return self._vector(text)

    def count_truncated(self, texts: Sequence[str]) -> int:
        return sum(len(tokenize(t)) > self.max_tokens for t in texts)


class FakeLLM:
    def __init__(self, model_key: str = "fake-llm") -> None:
        self.model_key = model_key
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> LLMResponse:
        self.prompts.append(prompt)
        return LLMResponse(text=f"answer {len(self.prompts)}", input_tokens=3, output_tokens=2)

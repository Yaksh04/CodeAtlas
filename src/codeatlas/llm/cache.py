"""Cache LLM responses by (model, prompt hash): repeated eval runs cost nothing and give the
same text."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from types import TracebackType

from codeatlas.core.ids import content_hash
from codeatlas.llm.base import LLM, LLMResponse


class CachedLLM:
    def __init__(self, inner: LLM, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._inner = inner
        self.model_key = inner.model_key
        self._db = sqlite3.connect(path)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS responses ("
            "model TEXT NOT NULL, prompt_hash TEXT NOT NULL, response TEXT NOT NULL, "
            "PRIMARY KEY (model, prompt_hash))"
        )
        self._db.commit()

    def __enter__(self) -> CachedLLM:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._db.close()

    def generate(self, prompt: str) -> LLMResponse:
        key = (self.model_key, content_hash(prompt))
        row = self._db.execute(
            "SELECT response FROM responses WHERE model = ? AND prompt_hash = ?", key
        ).fetchone()
        if row:
            return LLMResponse.model_validate_json(row[0]).model_copy(update={"cached": True})
        response = self._inner.generate(prompt)  # errors propagate and nothing is cached
        self.store_response(prompt, response)
        return response

    def store_response(self, prompt: str, response: LLMResponse) -> None:
        """Store a response, including an answer repair validated by the calling pipeline."""
        key = (self.model_key, content_hash(prompt))
        self._db.execute(
            "INSERT OR REPLACE INTO responses VALUES (?, ?, ?)", (*key, response.model_dump_json())
        )
        self._db.commit()

    def invalidate(self, prompt: str) -> None:
        """Remove an unusable response without changing other providers/models/prompts."""
        self._db.execute(
            "DELETE FROM responses WHERE model = ? AND prompt_hash = ?",
            (self.model_key, content_hash(prompt)),
        )
        self._db.commit()

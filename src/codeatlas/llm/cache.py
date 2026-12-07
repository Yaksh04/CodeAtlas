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
        self._db.execute(
            "INSERT OR REPLACE INTO responses VALUES (?, ?, ?)", (*key, response.model_dump_json())
        )
        self._db.commit()
        return response

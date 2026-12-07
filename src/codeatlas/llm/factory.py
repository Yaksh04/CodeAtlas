"""``"gemini"`` or ``"gemini:<model>"`` -> a cached LLM. New providers register here."""

from __future__ import annotations

from pathlib import Path

from codeatlas.core.paths import cache_dir
from codeatlas.llm.base import LLM, LLMError
from codeatlas.llm.cache import CachedLLM
from codeatlas.llm.gemini import DEFAULT_MODEL, GeminiLLM

DEFAULT_LLM = f"gemini:{DEFAULT_MODEL}"


def build_llm(
    spec: str = DEFAULT_LLM, home: Path | None = None, *, json_mode: bool = False
) -> CachedLLM:
    provider, _, model = spec.partition(":")
    inner: LLM
    if provider == "gemini":
        inner = GeminiLLM(model or DEFAULT_MODEL, json_mode=json_mode)
    else:
        raise LLMError(f"unknown LLM provider {provider!r} (available: gemini)")
    return CachedLLM(inner, cache_dir(home) / "llm.sqlite")

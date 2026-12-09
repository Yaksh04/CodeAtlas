"""Resolve an explicit provider:model or the environment into a cached LLM."""

from __future__ import annotations

import os
from pathlib import Path

from codeatlas.core.paths import cache_dir
from codeatlas.llm.base import LLM, LLMError
from codeatlas.llm.cache import CachedLLM
from codeatlas.llm.gemini import DEFAULT_MODEL, GeminiLLM
from codeatlas.llm.groq import GroqLLM

DEFAULT_LLM = f"gemini:{DEFAULT_MODEL}"


def build_llm(
    spec: str | None = None, home: Path | None = None, *, json_mode: bool = False
) -> CachedLLM:
    if spec is None:
        spec = os.environ.get("LLM_PROVIDER", "gemini").strip().lower()
    provider, _, model = spec.partition(":")
    inner: LLM
    if provider == "gemini":
        inner = GeminiLLM(model or DEFAULT_MODEL, json_mode=json_mode)
    elif provider == "groq":
        inner = GroqLLM(model or None, json_mode=json_mode)
    else:
        raise LLMError(f"unknown LLM provider {provider!r} (available: gemini, groq)")
    return CachedLLM(inner, cache_dir(home) / "llm.sqlite")

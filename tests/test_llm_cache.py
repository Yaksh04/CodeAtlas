from __future__ import annotations

from pathlib import Path

import pytest

from codeatlas.llm.base import LLMResponse
from codeatlas.llm.cache import CachedLLM

from .fakes import FakeLLM


def test_same_prompt_is_answered_once_even_across_sessions(tmp_path: Path) -> None:
    inner = FakeLLM()
    with CachedLLM(inner, tmp_path / "llm.sqlite") as llm:
        first = llm.generate("hello")
        second = llm.generate("hello")
    with CachedLLM(inner, tmp_path / "llm.sqlite") as llm:
        third = llm.generate("hello")
        other = llm.generate("different")
    assert inner.prompts == ["hello", "different"]
    assert not first.cached and second.cached and third.cached
    assert first.text == second.text == third.text != other.text
    assert second.input_tokens == 3


def test_cache_is_separate_per_model(tmp_path: Path) -> None:
    a, b = FakeLLM("a"), FakeLLM("b")
    with CachedLLM(a, tmp_path / "llm.sqlite") as llm:
        llm.generate("hello")
    with CachedLLM(b, tmp_path / "llm.sqlite") as llm:
        assert not llm.generate("hello").cached


def test_failures_are_not_cached(tmp_path: Path) -> None:
    class Flaky(FakeLLM):
        def generate(self, prompt: str) -> LLMResponse:
            if not self.prompts:
                self.prompts.append(prompt)
                raise RuntimeError("rate limited")
            return super().generate(prompt)

    with CachedLLM(Flaky(), tmp_path / "llm.sqlite") as llm:
        with pytest.raises(RuntimeError):
            llm.generate("hello")
        assert not llm.generate("hello").cached

"""Provider-independent language model interface. Providers live beside this module."""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel, ConfigDict


class LLMError(RuntimeError):
    """The model could not produce an answer (configuration, quota, network, refusal)."""


class LLMResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    finish_reason: str | None = None  # e.g. "MAX_TOKENS" when the answer was cut off
    cached: bool = False  # True when served from the local cache (no cost, no latency)


class LLM(Protocol):
    model_key: str  # provider, model and any setting that changes the output

    def generate(self, prompt: str) -> LLMResponse: ...

"""Google Gemini over its REST ``generateContent`` endpoint (standard library only).

The API key is read from the ``GEMINI_API_KEY`` environment variable, sent in a header (never in
the URL) and never written to logs, errors, caches or result files.
"""

from __future__ import annotations

import json
import os
import re
import ssl
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

from codeatlas.llm.base import LLMError, LLMResponse

API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
KEY_VARIABLE = "GEMINI_API_KEY"
# A fixed model name rather than a "-latest" alias, so runs stay comparable.
DEFAULT_MODEL = "gemini-3.5-flash-lite"
RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
MAX_DELAY_SECONDS = 65.0

Transport = Callable[[str, dict[str, str], bytes, float], tuple[int, bytes]]


def _post(url: str, headers: dict[str, str], body: bytes, timeout: float) -> tuple[int, bytes]:
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def _error_details(raw: bytes) -> tuple[str, float | None]:
    """The API's message and, when it asks for one, the wait before retrying."""
    try:
        error = json.loads(raw)["error"]
        message = f"{error.get('status', '')}: {error.get('message', '')}"[:500]
    except (ValueError, KeyError, TypeError, AttributeError):
        return "unreadable error body", None
    delay = None
    for detail in error.get("details", []):
        match = re.fullmatch(r"([\d.]+)s", str(detail.get("retryDelay", "")))
        if match:
            delay = float(match.group(1))
    return message, delay


class GeminiLLM:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        api_key: str | None = None,
        temperature: float = 0.0,
        max_output_tokens: int = 4096,  # includes the model's hidden "thinking" tokens
        timeout: float = 90.0,
        max_attempts: int = 6,
        transport: Transport = _post,
        sleep: Callable[[float], None] = time.sleep,
        json_mode: bool = False,  # ask the API for a JSON reply (used by the agent)
    ) -> None:
        if not re.fullmatch(r"[A-Za-z0-9._-]+", model):
            raise LLMError(f"invalid model name {model!r}")
        key = api_key or os.environ.get(KEY_VARIABLE)
        if not key:
            raise LLMError(f"set the {KEY_VARIABLE} environment variable to use Gemini")
        self._key = key.strip()
        self.model = model
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.timeout = timeout
        self.max_attempts = max_attempts
        self._transport = transport
        self._sleep = sleep
        self.json_mode = json_mode
        self.model_key = (
            f"gemini:{model}|temperature={temperature}|max_output_tokens={max_output_tokens}"
            + ("|json" if json_mode else "")
        )

    def generate(self, prompt: str) -> LLMResponse:
        url = API_URL.format(model=self.model)
        headers = {"Content-Type": "application/json", "x-goog-api-key": self._key}
        generation: dict[str, Any] = {
            "temperature": self.temperature,
            "maxOutputTokens": self.max_output_tokens,
        }
        if self.json_mode:
            generation["responseMimeType"] = "application/json"
        body = json.dumps(
            {
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": generation,
            }
        ).encode("utf-8")

        for attempt in range(1, self.max_attempts + 1):
            wait = None
            try:
                status, raw = self._transport(url, headers, body, self.timeout)
            except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
                retryable, message = True, f"network error: {error}"
                if isinstance(getattr(error, "reason", None), ssl.SSLCertVerificationError):
                    # Something between us and Google presented an untrusted certificate. The
                    # request (and key) were not sent. Never work around this by not verifying.
                    retryable = False
                    message += " (check for a proxy, antivirus HTTPS scanning or captive portal)"
            else:
                if status == 200:
                    return self._parse(raw)
                detail, wait = _error_details(raw)
                retryable, message = status in RETRY_STATUSES, f"HTTP {status} {detail}"
            if not retryable or attempt == self.max_attempts:
                break
            self._sleep(min(MAX_DELAY_SECONDS, max(wait or 0.0, float(2**attempt))))
        raise LLMError(f"Gemini request failed after {attempt} attempt(s): {message}")

    def _parse(self, raw: bytes) -> LLMResponse:
        data: dict[str, Any] = json.loads(raw)
        candidates = data.get("candidates") or []
        if not candidates:
            feedback = data.get("promptFeedback", {})
            raise LLMError(f"Gemini returned no answer: {feedback}")
        candidate = candidates[0]
        parts = candidate.get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        finish = candidate.get("finishReason")
        # In JSON mode the model sometimes attempts a native function call although none is
        # declared, or spends its whole output limit without writing anything. Those are
        # unusable replies, not failed requests: the agent loop sees an empty reply, counts it
        # and asks again.
        unusable = self.json_mode and finish in ("MALFORMED_FUNCTION_CALL", "MAX_TOKENS")
        if not text and finish != "STOP" and not unusable:
            raise LLMError(f"Gemini returned no text (finishReason={finish})")
        usage = data.get("usageMetadata", {})
        output = usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0)
        return LLMResponse(
            text=text,
            input_tokens=usage.get("promptTokenCount"),
            output_tokens=output,
            finish_reason=finish,
        )

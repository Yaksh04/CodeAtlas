"""Groq chat completions using the official SDK's HTTP transport.

Prompts stay single user messages. JSON mode requests a JSON object, leaving CodeAtlas's
custom tool-call protocol in the prompt rather than registering native API tools.
"""

from __future__ import annotations

import json
import os
import re
import ssl
import time
import urllib.error
from collections.abc import Callable
from typing import Any

from codeatlas.llm.base import LLMError, LLMResponse

API_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-120b"
RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
MAX_DELAY_SECONDS = 65.0

Transport = Callable[[str, dict[str, str], bytes, float], tuple[int, bytes, dict[str, str]]]


def _post(
    url: str, headers: dict[str, str], body: bytes, timeout: float
) -> tuple[int, bytes, dict[str, str]]:
    # Import lazily so existing Gemini installations work before dependencies are updated.
    try:
        from groq import APIConnectionError, APIStatusError, APITimeoutError, Groq
    except ImportError:
        raise LLMError("install project dependencies (pip install -e .) to use Groq") from None

    try:
        # urllib's default user agent is rejected by Cloudflare with HTTP 403 / error 1010.
        # Let the SDK supply its supported HTTP client and headers. CodeAtlas owns retries,
        # so disable SDK retries to avoid multiplying the existing attempt budget.
        with Groq(
            api_key=headers["Authorization"].removeprefix("Bearer "),
            base_url=API_URL.removesuffix("/openai/v1/chat/completions"),
            timeout=timeout,
            max_retries=0,
        ) as client:
            response = client.chat.completions.with_raw_response.create(**json.loads(body))
            return response.status_code, response.read(), dict(response.headers)
    except APIStatusError as error:
        return error.status_code, error.response.content, dict(error.response.headers)
    except APITimeoutError:
        raise TimeoutError("Groq request timed out") from None
    except APIConnectionError as error:
        # Preserve the immediate failure and advice for certificate verification errors.
        cause: BaseException | None = error
        while cause is not None:
            if isinstance(cause, ssl.SSLCertVerificationError):
                raise urllib.error.URLError(cause) from None
            cause = cause.__cause__
        raise urllib.error.URLError(str(error)) from None


def _error_details(raw: bytes) -> str:
    try:
        error = json.loads(raw)["error"]
        detail = f"{error.get('type', '')}: {error.get('message', '')}"
        if error.get("code") == "json_validate_failed":
            failed = error.get("failed_generation")
            state = "empty" if failed == "" else "missing" if failed is None else "present"
            # Report the diagnostic's presence without logging generated text or reasoning.
            detail += f" (code=json_validate_failed; failed_generation={state})"
        return detail
    except (ValueError, KeyError, TypeError, AttributeError):
        return "unreadable error body"


def _retry_delay(headers: dict[str, str]) -> float:
    value = next((v for k, v in headers.items() if k.lower() == "retry-after"), "0")
    try:
        return min(MAX_DELAY_SECONDS, max(0.0, float(value)))
    except ValueError:
        return 0.0


class GroqLLM:
    def __init__(
        self,
        model: str | None = None,
        *,
        api_key: str | None = None,
        temperature: float = 0.0,
        max_output_tokens: int = 4096,
        timeout: float = 90.0,
        max_attempts: int = 6,
        transport: Transport = _post,
        sleep: Callable[[float], None] = time.sleep,
        json_mode: bool = False,
    ) -> None:
        model = model if model is not None else os.environ.get("GROQ_MODEL", DEFAULT_MODEL)
        if not re.fullmatch(r"[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*", model):
            raise LLMError(f"invalid model name {model!r}")
        key = (api_key if api_key is not None else os.environ.get("GROQ_API_KEY", "")).strip()
        if not key:
            raise LLMError("set the GROQ_API_KEY environment variable to use Groq")
        if max_attempts < 1:
            raise LLMError("max_attempts must be at least 1")
        self._key = key
        self.model = model
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.timeout = timeout
        self.max_attempts = max_attempts
        self._transport = transport
        self._sleep = sleep
        self.json_mode = json_mode
        self.model_key = (
            f"groq:{model}|temperature={temperature}|max_output_tokens={max_output_tokens}"
            + ("|json" if json_mode else "")
        )

    def generate(self, prompt: str) -> LLMResponse:
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self._key}"}
        request: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "max_completion_tokens": self.max_output_tokens,
        }
        if self.json_mode:
            request["response_format"] = {"type": "json_object"}
        body = json.dumps(request).encode("utf-8")
        for attempt in range(1, self.max_attempts + 1):
            wait = 0.0
            try:
                status, raw, response_headers = self._transport(
                    API_URL, headers, body, self.timeout
                )
            except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
                retryable, message = True, f"network error: {error}"
                if isinstance(getattr(error, "reason", None), ssl.SSLCertVerificationError):
                    retryable = False
                    message += " (check for a proxy, antivirus HTTPS scanning or captive portal)"
            else:
                if status == 200:
                    return self._parse(raw)
                retryable = status in RETRY_STATUSES
                message = f"HTTP {status} {_error_details(raw)}"
                wait = _retry_delay(response_headers)
            if not retryable or attempt == self.max_attempts:
                break
            self._sleep(min(MAX_DELAY_SECONDS, max(wait, float(2**attempt))))
        message = message.replace(self._key, "[redacted]")[:500]
        raise LLMError(f"Groq request failed after {attempt} attempt(s): {message}")

    def _parse(self, raw: bytes) -> LLMResponse:
        try:
            data = json.loads(raw)
            choices = data.get("choices") or []
            if not choices:
                raise LLMError("Groq returned no answer")
            choice = choices[0]
            message = choice.get("message") or {}
            text = message.get("content") or ""
            if message.get("refusal"):
                raise LLMError("Groq refused the request")
            finish = choice.get("finish_reason")
            # Keep the shared finish reasons and the agent's empty-reply recovery behavior.
            finish = {"stop": "STOP", "length": "MAX_TOKENS"}.get(finish, finish)
            unusable = self.json_mode and finish in ("MAX_TOKENS", "tool_calls")
            if not text and finish != "STOP" and not unusable:
                raise LLMError(f"Groq returned no text (finish_reason={finish})")
            if self.json_mode and text:
                try:
                    value = json.loads(text)
                except ValueError:
                    raise LLMError("Groq returned invalid JSON") from None
                if not isinstance(value, dict):
                    raise LLMError("Groq returned JSON that is not an object")
            usage = data.get("usage") or {}
            return LLMResponse(
                text=text,
                input_tokens=usage.get("prompt_tokens"),
                output_tokens=usage.get("completion_tokens"),
                finish_reason=finish,
            )
        except (ValueError, TypeError, AttributeError, IndexError, KeyError):
            raise LLMError("Groq returned a malformed response") from None

"""The Gemini client against a fake transport: no network, no real key."""

from __future__ import annotations

import json
import ssl
import urllib.error
from pathlib import Path
from typing import Any

import pytest

from codeatlas.llm.base import LLMError
from codeatlas.llm.factory import build_llm
from codeatlas.llm.gemini import DEFAULT_MODEL, GeminiLLM

KEY = "test-key-123"


def ok(text: str = "hello", finish: str = "STOP", **usage: int) -> tuple[int, bytes]:
    body = {
        "candidates": [
            {
                "content": {"parts": [{"text": "hidden", "thought": True}, {"text": text}]},
                "finishReason": finish,
            }
        ],
        "usageMetadata": usage or {"promptTokenCount": 7, "candidatesTokenCount": 2},
    }
    return 200, json.dumps(body).encode()


def err(status: int, message: str = "busy", retry_delay: str | None = None) -> tuple[int, bytes]:
    error: dict[str, Any] = {"code": status, "status": "X", "message": message}
    if retry_delay:
        error["details"] = [{"@type": "google.rpc.RetryInfo", "retryDelay": retry_delay}]
    return status, json.dumps({"error": error}).encode()


class Transport:
    def __init__(self, *replies: tuple[int, bytes] | Exception) -> None:
        self.replies = list(replies)
        self.requests: list[tuple[str, dict[str, str], dict[str, Any]]] = []

    def __call__(
        self, url: str, headers: dict[str, str], body: bytes, timeout: float
    ) -> tuple[int, bytes]:
        self.requests.append((url, headers, json.loads(body)))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def client(transport: Transport, sleeps: list[float] | None = None, **kw: Any) -> GeminiLLM:
    waits = sleeps if sleeps is not None else []
    return GeminiLLM(api_key=KEY, transport=transport, sleep=waits.append, **kw)


def test_request_shape_and_response_parsing() -> None:
    transport = Transport(ok(promptTokenCount=10, candidatesTokenCount=3, thoughtsTokenCount=5))
    response = client(transport).generate("prompt text")
    ((url, headers, body),) = transport.requests
    assert url.endswith(f"/models/{DEFAULT_MODEL}:generateContent")
    assert headers["x-goog-api-key"] == KEY and KEY not in url
    assert body["contents"][0]["parts"][0]["text"] == "prompt text"
    assert body["generationConfig"] == {"temperature": 0.0, "maxOutputTokens": 4096}
    assert response.text == "hello"  # thinking parts are dropped
    assert (response.input_tokens, response.output_tokens) == (10, 8)
    assert response.finish_reason == "STOP"


def test_retries_transient_failures_and_honours_requested_delay() -> None:
    sleeps: list[float] = []
    transport = Transport(
        err(503), err(429, retry_delay="37s"), urllib.error.URLError("reset"), ok()
    )
    assert client(transport, sleeps).generate("p").text == "hello"
    assert sleeps == [2.0, 37.0, 8.0]


def test_gives_up_after_max_attempts() -> None:
    sleeps: list[float] = []
    transport = Transport(err(503), err(503), err(503))
    with pytest.raises(LLMError, match=r"after 3 attempt\(s\): HTTP 503"):
        client(transport, sleeps, max_attempts=3).generate("p")
    assert len(transport.requests) == 3 and len(sleeps) == 2


def test_client_errors_are_not_retried_and_do_not_leak_the_key() -> None:
    transport = Transport(err(400, "API key not valid"))
    with pytest.raises(LLMError) as caught:
        client(transport).generate("p")
    assert len(transport.requests) == 1
    assert "API key not valid" in str(caught.value) and KEY not in str(caught.value)


def test_untrusted_certificate_fails_at_once_with_advice() -> None:
    error = urllib.error.URLError(ssl.SSLCertVerificationError("self-signed certificate"))
    sleeps: list[float] = []
    transport = Transport(error, ok())
    with pytest.raises(LLMError, match="HTTPS scanning"):
        client(transport, sleeps).generate("p")
    assert len(transport.requests) == 1 and sleeps == []


def test_unreadable_error_body() -> None:
    with pytest.raises(LLMError, match="unreadable"):
        client(Transport((401, b"<html>"))).generate("p")


def test_empty_or_blocked_responses_are_errors() -> None:
    blocked = (200, json.dumps({"promptFeedback": {"blockReason": "SAFETY"}}).encode())
    with pytest.raises(LLMError, match="SAFETY"):
        client(Transport(blocked)).generate("p")
    with pytest.raises(LLMError, match="MAX_TOKENS"):
        client(Transport(ok("", finish="MAX_TOKENS"))).generate("p")
    assert client(Transport(ok("cut", finish="MAX_TOKENS"))).generate("p").finish_reason == (
        "MAX_TOKENS"
    )


@pytest.mark.parametrize("finish", ["MALFORMED_FUNCTION_CALL", "MAX_TOKENS"])
def test_unusable_reply_is_empty_in_json_mode_only(finish: str) -> None:
    reply = ok("", finish=finish)
    response = client(Transport(reply), json_mode=True).generate("p")
    assert (response.text, response.finish_reason) == ("", finish)
    with pytest.raises(LLMError, match=finish):
        client(Transport(reply)).generate("p")


def test_other_empty_replies_are_errors_in_json_mode_too() -> None:
    with pytest.raises(LLMError, match="SAFETY"):
        client(Transport(ok("", finish="SAFETY")), json_mode=True).generate("p")


def test_key_comes_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        GeminiLLM()
    monkeypatch.setenv("GEMINI_API_KEY", " from-env \n")
    transport = Transport(ok())
    GeminiLLM(transport=transport).generate("p")
    assert transport.requests[0][1]["x-goog-api-key"] == "from-env"


def test_model_name_is_validated_and_settings_change_the_cache_key() -> None:
    with pytest.raises(LLMError):
        GeminiLLM("../x?y", api_key=KEY)
    a = GeminiLLM(api_key=KEY)
    b = GeminiLLM(api_key=KEY, max_output_tokens=10)
    assert a.model_key != b.model_key and KEY not in a.model_key


def test_factory(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", KEY)
    with build_llm("gemini:gemini-x", tmp_path) as llm:
        assert llm.model_key.startswith("gemini:gemini-x|")
    with build_llm("gemini", tmp_path) as llm:
        assert DEFAULT_MODEL in llm.model_key
    with pytest.raises(LLMError, match="unknown LLM provider"):
        build_llm("other:model", tmp_path)
    assert KEY.encode() not in (tmp_path / "cache" / "llm.sqlite").read_bytes()

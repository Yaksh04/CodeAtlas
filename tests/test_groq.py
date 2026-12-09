"""Groq's real adapter and factory against fake HTTP responses; no key or network needed."""

from __future__ import annotations

import json
import ssl
import urllib.error
from pathlib import Path
from typing import Any

import groq
import httpx
import pytest

from codeatlas.cli import build_parser
from codeatlas.llm.base import LLMError
from codeatlas.llm.cache import CachedLLM
from codeatlas.llm.factory import build_llm
from codeatlas.llm.gemini import DEFAULT_MODEL as GEMINI_MODEL
from codeatlas.llm.groq import API_URL, DEFAULT_MODEL, GroqLLM

from .fakes import FakeLLM

KEY = "test-groq-key"
Reply = tuple[int, bytes, dict[str, str]]


def ok(text: str | None = "hello", finish: str = "stop", **usage: int) -> Reply:
    return (
        200,
        json.dumps(
            {
                "choices": [{"message": {"content": text}, "finish_reason": finish}],
                "usage": usage or {"prompt_tokens": 7, "completion_tokens": 2},
            }
        ).encode(),
        {},
    )


def err(status: int, message: str = "busy", **headers: str) -> Reply:
    return status, json.dumps({"error": {"type": "error", "message": message}}).encode(), headers


class Transport:
    def __init__(self, *replies: Reply | Exception) -> None:
        self.replies = list(replies)
        self.requests: list[tuple[str, dict[str, str], dict[str, Any], float]] = []

    def __call__(self, url: str, headers: dict[str, str], body: bytes, timeout: float) -> Reply:
        self.requests.append((url, headers, json.loads(body), timeout))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def client(transport: Transport, sleeps: list[float] | None = None, **kw: Any) -> GroqLLM:
    waits = sleeps if sleeps is not None else []
    return GroqLLM(api_key=KEY, transport=transport, sleep=waits.append, **kw)


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("LLM_PROVIDER", "GROQ_MODEL", "GROQ_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize("json_mode", [False, True])
def test_request_preserves_prompt_and_custom_json_protocol(json_mode: bool) -> None:
    text = '{"tool":"search","args":{"query":"a"}}' if json_mode else "hello"
    transport = Transport(ok(text, prompt_tokens=10, completion_tokens=3))
    response = client(transport, json_mode=json_mode).generate("Original prompt: λ\nJSON:")
    ((url, headers, body, timeout),) = transport.requests
    assert url == API_URL and KEY not in url
    assert headers["Authorization"] == f"Bearer {KEY}"
    assert body["model"] == DEFAULT_MODEL and timeout == 90.0
    assert body["messages"] == [{"role": "user", "content": "Original prompt: λ\nJSON:"}]
    assert body["temperature"] == 0.0 and body["max_completion_tokens"] == 4096
    assert body.get("response_format") == ({"type": "json_object"} if json_mode else None)
    assert "tools" not in body and "tool_choice" not in body
    assert response.text == text and response.finish_reason == "STOP"
    assert (response.input_tokens, response.output_tokens, response.cached) == (10, 3, False)


def test_default_http_transport_sends_headers_and_preserves_retry_after(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[httpx.Request] = []
    sdk = groq.Groq
    options: list[dict[str, Any]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert str(request.url) == API_URL and request.method == "POST"
        assert request.headers["Authorization"] == f"Bearer {KEY}"
        assert request.headers["User-Agent"].startswith("Groq/Python")
        assert not request.headers["User-Agent"].startswith("Python-urllib")
        assert json.loads(request.content)["messages"] == [{"role": "user", "content": "p"}]
        if len(requests) == 1:
            status, raw, headers = err(429, **{"Retry-After": "37"})
            return httpx.Response(status, content=raw, headers=headers)
        return httpx.Response(200, content=ok()[1], headers={"Content-Type": "application/json"})

    def sdk_client(**kwargs: Any) -> groq.Groq:
        options.append(kwargs)
        return sdk(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(respond)))

    monkeypatch.setattr(groq, "Groq", sdk_client)
    sleeps: list[float] = []
    assert GroqLLM(api_key=KEY, timeout=12, sleep=sleeps.append).generate("p").text == "hello"
    assert sleeps == [37] and len(requests) == 2
    assert all(o["max_retries"] == 0 and o["timeout"] == 12 for o in options)


def test_retries_transient_failures_with_bounded_retry_after() -> None:
    sleeps: list[float] = []
    transport = Transport(
        err(503),
        err(429, **{"Retry-After": "37"}),
        urllib.error.URLError("reset"),
        err(429, **{"retry-after": "999"}),
        ok(),
    )
    assert client(transport, sleeps).generate("p").text == "hello"
    assert sleeps == [2.0, 37.0, 8.0, 65.0]


def test_retry_limit_and_invalid_retry_header() -> None:
    sleeps: list[float] = []
    transport = Transport(err(429, **{"retry-after": "bad"}), err(503), err(500))
    with pytest.raises(LLMError, match=r"after 3 attempt\(s\): HTTP 500"):
        client(transport, sleeps, max_attempts=3).generate("p")
    assert sleeps == [2.0, 4.0]


@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_permanent_errors_do_not_retry_or_leak_keys(status: int) -> None:
    transport = Transport(err(status, f"invalid key {KEY}"))
    with pytest.raises(LLMError, match=f"HTTP {status}") as caught:
        client(transport).generate("p")
    assert len(transport.requests) == 1 and KEY not in str(caught.value)


def test_certificate_errors_fail_without_retry() -> None:
    transport = Transport(urllib.error.URLError(ssl.SSLCertVerificationError("untrusted")))
    sleeps: list[float] = []
    with pytest.raises(LLMError, match="HTTPS scanning"):
        client(transport, sleeps).generate("p")
    assert sleeps == []


@pytest.mark.parametrize("exception", [TimeoutError, ConnectionError, urllib.error.URLError])
def test_network_errors_retry_and_redact_keys(exception: type[Exception]) -> None:
    transport = Transport(exception(KEY), exception(KEY))
    with pytest.raises(LLMError, match="network error") as caught:
        client(transport, max_attempts=2).generate("p")
    assert KEY not in str(caught.value)


@pytest.mark.parametrize(
    "raw",
    [
        b"<html>",
        b"[]",
        b'{"choices":[null]}',
        b'{"choices":{"unexpected":{}}}',
        b'{"choices":[{"message":{"content":123}}]}',
    ],
)
def test_malformed_success_is_an_llm_error(raw: bytes) -> None:
    with pytest.raises(LLMError, match="malformed"):
        client(Transport((200, raw, {}))).generate("p")


def test_empty_refused_and_unreadable_errors() -> None:
    for reply, match in [
        ((200, b'{"choices":[]}', {}), "no answer"),
        (ok(None, "content_filter"), "no text"),
        ((200, b'{"choices":[{"message":{"refusal":"blocked"}}]}', {}), "refused"),
        ((401, b"<html>", {}), "unreadable"),
    ]:
        with pytest.raises(LLMError, match=match):
            client(Transport(reply)).generate("p")


def test_truncation_and_empty_json_reply_recovery() -> None:
    assert client(Transport(ok("cut", "length"))).generate("p").finish_reason == "MAX_TOKENS"
    for finish in ("length", "tool_calls"):
        assert client(Transport(ok(None, finish)), json_mode=True).generate("p").text == ""
        with pytest.raises(LLMError, match="no text"):
            client(Transport(ok(None, finish))).generate("p")


def test_missing_usage_stays_unknown() -> None:
    raw = b'{"choices":[{"message":{"content":"hi"},"finish_reason":"stop"}]}'
    response = client(Transport((200, raw, {}))).generate("p")
    assert response.input_tokens is response.output_tokens is None


def test_environment_configuration_and_explicit_model(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (None, "  "):
        with pytest.raises(LLMError, match="GROQ_API_KEY"):
            GroqLLM(api_key=key)
    monkeypatch.setenv("GROQ_API_KEY", " from-env \n")
    monkeypatch.setenv("GROQ_MODEL", "org/custom-model")
    transport = Transport(ok())
    llm = GroqLLM(transport=transport)
    llm.generate("p")
    assert transport.requests[0][1]["Authorization"] == "Bearer from-env"
    assert llm.model == "org/custom-model"
    assert GroqLLM("explicit").model == "explicit"


def test_validation_and_cache_settings() -> None:
    for model in ("", "x?y", "x\ny"):
        with pytest.raises(LLMError, match="model"):
            GroqLLM(model, api_key=KEY)
    with pytest.raises(LLMError, match="max_attempts"):
        GroqLLM(api_key=KEY, max_attempts=0)
    models = [
        client(Transport(), **kw)
        for kw in (
            {},
            {"model": "other"},
            {"temperature": 0.5},
            {"max_output_tokens": 10},
            {"json_mode": True},
        )
    ]
    assert len({m.model_key for m in models}) == len(models)
    assert all(KEY not in m.model_key for m in models)


def test_factory_selection_is_resolved_at_call_time(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")
    monkeypatch.setenv("GROQ_API_KEY", KEY)
    with build_llm(home=tmp_path) as llm:
        assert llm.model_key.startswith(f"gemini:{GEMINI_MODEL}|")
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    with build_llm(home=tmp_path, json_mode=True) as llm:
        assert llm.model_key.startswith(f"groq:{DEFAULT_MODEL}|") and llm.model_key.endswith(
            "|json"
        )
    monkeypatch.setenv("GROQ_MODEL", "custom")
    for spec, expected in [
        (None, "groq:custom|"),
        ("groq", "groq:custom|"),
        ("groq:explicit", "groq:explicit|"),
        ("gemini", "gemini:"),
    ]:
        with build_llm(spec, tmp_path) as llm:
            assert llm.model_key.startswith(expected)
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    with build_llm(home=tmp_path) as llm:
        assert llm.model_key.startswith("gemini:")
    monkeypatch.setenv("LLM_PROVIDER", "invalid")
    with pytest.raises(LLMError, match="available: gemini, groq"):
        build_llm(home=tmp_path)


def test_cli_defaults_defer_to_environment_and_allow_overrides() -> None:
    parser = build_parser()
    for args in (["ask", "repo", "q"], ["serve"], ["tour", "repo"]):
        assert parser.parse_args(args).model is None
        assert parser.parse_args([*args, "--model", "groq:custom"]).model == "groq:custom"
    assert parser.parse_args(["eval-faithfulness"]).judge is None


def test_cache_roundtrip_and_provider_isolation(tmp_path: Path) -> None:
    transport = Transport(err(401), ok(), ok('{"answer":"hello"}'))
    path = tmp_path / "llm.sqlite"
    with CachedLLM(FakeLLM(f"gemini:{GEMINI_MODEL}"), path) as llm:
        llm.generate("p")
    with CachedLLM(client(transport), path) as llm:
        with pytest.raises(LLMError):
            llm.generate("p")
        first = llm.generate("p")
    with CachedLLM(client(transport), path) as llm:
        cached = llm.generate("p")
        assert cached.cached and cached.input_tokens == first.input_tokens
        assert cached.output_tokens == first.output_tokens and cached.finish_reason == "STOP"
    with CachedLLM(client(transport, json_mode=True), path) as llm:
        assert not llm.generate("p").cached
    assert len(transport.requests) == 3
    assert KEY.encode() not in path.read_bytes()

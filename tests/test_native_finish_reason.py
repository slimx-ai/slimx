"""Blocking generation must preserve explicit finish evidence, even for valid-looking text."""
import asyncio

import httpx
import pytest

from slimx import Message
from slimx.low import ChatRequest
from slimx.providers.anthropic import AnthropicProvider
from slimx.providers.anthropic_async import AnthropicAsyncProvider
from slimx.providers.google import GoogleProvider
from slimx.providers.google_async import GoogleAsyncProvider


def _chat(monkeypatch, asynchronous, provider, async_provider, data):
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=data))
    request = ChatRequest(model="test", messages=[Message.user("Return JSON.")])
    if asynchronous:
        client = httpx.AsyncClient(transport=transport)
        monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: client)
        return asyncio.run(async_provider(api_key="test").achat(request))
    client = httpx.Client(transport=transport)
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: client)
    return provider(api_key="test").chat(request)


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("reason, expected", [
    ("max_tokens", "length"), ("end_turn", "stop"), ("stop_sequence", "stop"),
    ("tool_use", "tool_calls"), ("pause_turn", None), ("refusal", None), ([], None), (None, None),
])
def test_anthropic_finish_evidence(monkeypatch, asynchronous, reason, expected):
    data = {"content": [{"type": "text", "text": "{}"}], "usage": {"output_tokens": 1}}
    if reason is not None:
        data["stop_reason"] = reason
    result = _chat(monkeypatch, asynchronous, AnthropicProvider, AnthropicAsyncProvider, data)
    assert result.finish_reason == expected
    assert result.raw == data and result.text == "{}" and result.usage.completion_tokens == 1


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("reason, expected", [
    ("MAX_TOKENS", "length"), ("STOP", "stop"), ("SAFETY", None), ([], None), (None, None),
])
def test_google_finish_follows_the_returned_candidate(monkeypatch, asynchronous, reason, expected):
    first = {"content": {"parts": [{"text": "{}"}]}}
    if reason is not None:
        first["finishReason"] = reason
    other = {"finishReason": "STOP" if reason == "MAX_TOKENS" else "MAX_TOKENS"}
    data = {"candidates": [first, other], "usageMetadata": {"candidatesTokenCount": 1}}
    result = _chat(monkeypatch, asynchronous, GoogleProvider, GoogleAsyncProvider, data)
    assert result.finish_reason == expected
    assert result.raw == data and result.text == "{}" and result.usage.completion_tokens == 1


def test_google_blocked_prompt_has_no_finish_reason(monkeypatch):
    data = {"promptFeedback": {"blockReason": "SAFETY"}}
    result = _chat(monkeypatch, False, GoogleProvider, GoogleAsyncProvider, data)
    assert result.finish_reason is None and not result.text

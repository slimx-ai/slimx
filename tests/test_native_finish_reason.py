"""Blocking and streamed generation must preserve explicit finish evidence, even for valid-looking text."""
import asyncio
import json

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


def _events(monkeypatch, asynchronous, provider, async_provider, frames, **extra):
    body = "".join("data: " + json.dumps(frame) + "\n\n" for frame in frames)
    transport = httpx.MockTransport(lambda request: httpx.Response(200, text=body))
    request = ChatRequest(model="test", messages=[Message.user("Return JSON.")], extra=extra)
    with monkeypatch.context() as patched:
        if asynchronous:
            client = httpx.AsyncClient(transport=transport)
            patched.setattr(httpx, "AsyncClient", lambda **kwargs: client)

            async def collect():
                return [event async for event in async_provider(api_key="test").astream(request)]

            return asyncio.run(collect())
        client = httpx.Client(transport=transport)
        patched.setattr(httpx, "Client", lambda **kwargs: client)
        return list(provider(api_key="test").stream(request))


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("reason, expected", [
    ("max_tokens", "length"), ("end_turn", "stop"), ("tool_use", "tool_calls"), ("pause_turn", None),
])
def test_anthropic_stream_requires_message_stop(monkeypatch, asynchronous, reason, expected):
    delta = {"type": "message_delta", "delta": {"stop_reason": reason}, "usage": {"output_tokens": 1}}
    frames = [{"type": "content_block_delta", "delta": {"type": "text_delta", "text": "{}"}}, delta]
    events = _events(monkeypatch, asynchronous, AnthropicProvider, AnthropicAsyncProvider, frames)
    assert not any(e.usage_complete for e in events)
    assert events[-1].finish_reason is None
    repeated = {**delta, "delta": {"stop_reason": "end_turn"}} if reason == "max_tokens" else delta
    frames.extend([repeated, {"type": "message_stop"}])
    events = _events(monkeypatch, asynchronous, AnthropicProvider, AnthropicAsyncProvider, frames)
    assert events[-1].type == "done" and events[-1].raw is None
    assert events[-1].finish_reason == expected
    assert sum(e.usage_complete for e in events) == 1
    assert not any(e.finish_reason for e in events[:-1])


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("reason, expected", [("MAX_TOKENS", "length"), ("STOP", "stop"), ("SAFETY", None)])
def test_google_stream_correlates_split_finish_with_text(monkeypatch, asynchronous, reason, expected):
    first = {"index": 0, "finishReason": reason}
    other = {"index": 1, "finishReason": "STOP" if reason == "MAX_TOKENS" else "MAX_TOKENS"}
    frames = [
        {"candidates": [{"index": 0, "content": {"parts": [{"text": "{}"}]}}]},
        {"candidates": [other, first]},
        {"candidates": [{"index": 0, "finishReason": "STOP"} if reason == "MAX_TOKENS" else first]},
        {"usageMetadata": {"candidatesTokenCount": 1}},
    ]
    events = _events(
        monkeypatch, asynchronous, GoogleProvider, GoogleAsyncProvider, frames, generationConfig={"candidateCount": 2}
    )
    assert events[-1].type == "done" and events[-1].raw is None
    assert events[-1].finish_reason == expected
    assert sum(e.usage_complete for e in events) == 1
    assert not any(e.finish_reason for e in events[:-1])


@pytest.mark.parametrize("asynchronous", [False, True])
def test_google_stream_never_borrows_another_candidates_finish(monkeypatch, asynchronous):
    frames = [
        {"candidates": [{"index": 0, "content": {"parts": [{"text": "{}"}]}}]},
        {"candidates": [{"index": 1, "finishReason": "STOP"}], "usageMetadata": {"candidatesTokenCount": 1}},
    ]
    events = _events(monkeypatch, asynchronous, GoogleProvider, GoogleAsyncProvider, frames)
    assert not any(e.usage_complete for e in events)
    assert events[-1].finish_reason is None


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("index, expected", [(None, "stop"), (1, "length")])
def test_google_stream_correlates_same_frame_content(monkeypatch, asynchronous, index, expected):
    first = {"content": {"parts": [{"text": "{}"}]}, "finishReason": "STOP"}
    second = {"finishReason": "MAX_TOKENS"}
    if index is not None:
        first.update(index=index, finishReason="MAX_TOKENS")
        second.update(index=0, finishReason="STOP")
    frames = [{"candidates": [first, second], "usageMetadata": {"candidatesTokenCount": 1}}]
    events = _events(monkeypatch, asynchronous, GoogleProvider, GoogleAsyncProvider, frames)
    assert events[-1].finish_reason == expected
    assert sum(e.usage_complete for e in events) == 1

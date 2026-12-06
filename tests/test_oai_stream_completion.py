"""OpenAI-compatible streaming fixtures; no model, credentials or runtime required."""
import asyncio
import json
from typing import Any

import httpx
import pytest

from slimx import allm, llm
from slimx.errors import ProviderResponseError


def stream_body(*chunks, done=True):
    body = b"".join(b"data: " + json.dumps(chunk).encode() + b"\n\n" for chunk in chunks)
    return body + (b"data: [DONE]\n\n" if done else b"")


def mock_transport(monkeypatch, body):
    requests = []

    def send(client, request):
        requests.append(request)
        return httpx.Response(200, content=body)

    async def asend(client, request):
        return send(client, request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", send)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", asend)
    return requests


def consume(model, asynchronous, events):
    async def run():
        async for event in model.astream("fixture"):
            events.append(event)

    if asynchronous:
        asyncio.run(run())
    else:
        events.extend(model.stream("fixture"))


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("provider", ["oai", "openai"])
@pytest.mark.parametrize("finish_reason", ["stop", "length", "tool_calls"])
def test_serialized_stream_and_original_terminal_frames(monkeypatch, asynchronous, provider, finish_reason):
    terminal = {"id": "chatcmpl-fixture", "model": "native-model", "choices": [
        {"index": 0, "delta": {}, "finish_reason": finish_reason},
    ]}
    usage = {"id": "chatcmpl-fixture", "model": "native-model", "choices": [],
             "usage": {"prompt_tokens": 30, "completion_tokens": 12, "total_tokens": 42}}
    body = stream_body(
        {"choices": [{"delta": {"reasoning_content": "reasoning stays separate"}}]},
        {"choices": [{"delta": {"content": "answer"}}]}, terminal, usage,
    )
    requests = mock_transport(monkeypatch, body)
    model = (allm if asynchronous else llm)(
        f"{provider}:native-model", max_tokens=128, temperature=0, retries=0,
        provider_kwargs={"base_url": "http://fixture.invalid/v1", "api_key": "fixture"},
        completion_options={"reasoning_effort": "none", "stream_options": {"include_usage": True}},
    )
    events = []
    consume(model, asynchronous, events)
    assert len(requests) == 1
    payload = json.loads(requests[0].content)
    assert requests[0].url.path == "/v1/chat/completions"
    assert payload["model"] == "native-model" and payload["temperature"] == 0
    assert payload["max_tokens" if provider == "oai" else "max_completion_tokens"] == 128
    assert payload["reasoning_effort"] == "none"
    assert payload["stream_options"] == {"include_usage": True}
    assert payload == model.inspect("fixture", stream=True).payload
    assert "".join(event.text or "" for event in events) == "answer"
    assert events[-1].type == "done"
    assert events[-1].raw == {"done": True, "completion_chunks": [terminal], "usage_chunk": usage}
    assert events[-2].usage_complete is True
    assert events[-2].usage.total_tokens == 42


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("tail", [b"", b"data: {bad json}\n\n", b'data: {"error":{"message":"failed"}}\n\n'])
def test_incomplete_stream_keeps_partial_usage_without_done_or_tool(monkeypatch, asynchronous, tail):
    body = stream_body({"choices": [{"index": 0, "delta": {
        "content": "partial", "tool_calls": [
            {"index": 0, "id": "call_fixture", "function": {"name": "inspect", "arguments": "{}"}},
        ]}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 2}}, done=False) + tail
    requests = mock_transport(monkeypatch, body)
    model = (allm if asynchronous else llm)("oai:native-model", retries=3,
        provider_kwargs={"base_url": "http://fixture.invalid/v1"})
    events = []
    with pytest.raises(ProviderResponseError) as caught:
        consume(model, asynchronous, events)
    assert caught.value.termination_confirmed is False
    assert caught.value.partial_result.text == "partial"
    assert caught.value.partial_result.usage.completion_tokens == 2
    assert len(requests) == 1
    assert not any(event.type in {"done", "tool_call"} or event.usage_complete for event in events)


@pytest.mark.parametrize("asynchronous", [False, True])
def test_stream_options_are_omitted_from_blocking_chat_and_json(monkeypatch, asynchronous):
    requests = mock_transport(monkeypatch, json.dumps({"choices": [{
        "message": {"content": "{}"}, "finish_reason": "stop",
    }]}).encode())
    model: Any = (allm if asynchronous else llm)("oai:native-model", retries=0,
        provider_kwargs={"base_url": "http://fixture.invalid/v1"},
        completion_options={"stream_options": {"include_usage": False}})
    if asynchronous:
        asyncio.run(model("fixture"))
        asyncio.run(model.json("fixture", schema={"type": "object"}))
    else:
        model("fixture")
        model.json("fixture", schema={"type": "object"})
    assert len(requests) == 2
    assert all("stream_options" not in json.loads(request.content) for request in requests)
    assert "stream_options" not in model.inspect("fixture").payload
    assert model.inspect("fixture", stream=True).payload["stream_options"] == {"include_usage": False}


@pytest.mark.parametrize("options", [{"unknown": True}, {"include_usage": 1}, {"include_usage": "true"}, []])
def test_invalid_stream_options_fail_before_transport(options):
    with pytest.raises(ValueError, match="stream_options"):
        llm("oai:fixture", provider_kwargs={"base_url": "http://fixture.invalid/v1"},
            completion_options={"stream_options": options})

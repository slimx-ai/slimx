"""Blocking and streamed generation must preserve explicit finish evidence, even for valid-looking text."""
import asyncio
import json
import threading

import httpx
import pytest

from slimx import Message
from slimx.errors import RequestCancelled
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


def _events(monkeypatch, asynchronous, provider, async_provider, frames, *, cancel=None, **extra):
    body = "".join("data: " + json.dumps(frame) + "\n\n" for frame in frames)
    def respond(request):
        if cancel is not None:
            cancel.set()
        return httpx.Response(200, text=body)

    transport = httpx.MockTransport(respond)
    request = ChatRequest(model="test", messages=[Message.user("Return JSON.")], extra=extra, cancel_event=cancel)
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
    second: dict[str, int | str] = {"finishReason": "MAX_TOKENS"}
    if index is not None:
        first.update(index=index, finishReason="MAX_TOKENS")
        second.update(index=0, finishReason="STOP")
    frames = [{"candidates": [first, second], "usageMetadata": {"candidatesTokenCount": 1}}]
    events = _events(monkeypatch, asynchronous, GoogleProvider, GoogleAsyncProvider, frames)
    assert events[-1].finish_reason == expected
    assert sum(e.usage_complete for e in events) == 1


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("case", ["anonymous", "sparse", "two", "same", "late", "tool", "invalid"])
def test_google_stream_requires_proof_for_every_returned_candidate(monkeypatch, asynchronous, case):
    text = {"parts": [{"text": "{}"}]}
    call = {"parts": [{"functionCall": {"name": "example", "args": {}}}]}
    usage = {"usageMetadata": {"candidatesTokenCount": 1}}
    start = {"candidates": [{"index": 0, "content": text}]}
    stop = {"index": 0, "finishReason": "STOP"}
    other = {"index": 1, "content": text}
    unindexed = {"finishReason": "MAX_TOKENS"}
    sparse = {"candidates": [{"index": 1, "finishReason": "STOP"}, unindexed]}
    frames = {
        "anonymous": [{"candidates": [start["candidates"][0], unindexed]}, usage],
        "sparse": [start, sparse, usage],
        "two": [start, sparse, usage],
        "same": [{"candidates": [other, stop], **usage}],
        "late": [{"candidates": [stop], **usage}, {"candidates": [other]}],
        "tool": [{"candidates": [stop], **usage}, {"candidates": [{"index": 1, "content": call}]}],
        "invalid": [{"candidates": [{"index": False, "content": text}, stop]}, usage],
    }[case]
    config = {"candidateCount": 2 if case == "two" else 1}
    events = _events(monkeypatch, asynchronous, GoogleProvider, GoogleAsyncProvider, frames, generationConfig=config)
    assert any(e.type in ("text_delta", "tool_call") for e in events)
    assert any(e.usage and e.usage.completion_tokens == 1 for e in events)
    assert not any(e.usage_complete for e in events)
    assert events[-1].finish_reason is None
    with pytest.raises(RequestCancelled):
        _events(monkeypatch, asynchronous, GoogleProvider, GoogleAsyncProvider, frames,
                cancel=threading.Event(), generationConfig=config)


@pytest.mark.parametrize("asynchronous", [False, True])
def test_google_stream_finalizes_once_after_all_candidates(monkeypatch, asynchronous):
    usage = {"usageMetadata": {"candidatesTokenCount": 2}}
    stop = {"index": 0, "finishReason": "STOP"}
    cutoff = {"index": 1, "finishReason": "MAX_TOKENS"}
    frames = [
        {"candidates": [stop], **usage},
        {"candidates": [{"index": 1, "content": {"parts": [{"text": "{}"}]}}]},
        {"candidates": [cutoff, stop], **usage},
        {"candidates": [stop, cutoff], **usage},
    ]
    events = _events(monkeypatch, asynchronous, GoogleProvider, GoogleAsyncProvider, frames,
                     cancel=threading.Event(), generationConfig={"candidateCount": 2})
    assert events[0].usage and not events[0].usage_complete
    assert sum(e.usage_complete for e in events) == 1
    assert events[-1].finish_reason == "length"
    # Usage before any terminal record alone cannot prove the final usage.
    early = _events(monkeypatch, asynchronous, GoogleProvider, GoogleAsyncProvider,
                    [usage, {"candidates": [stop]}])
    assert not any(e.usage_complete for e in early)

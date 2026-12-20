"""Private provider progress is never text, a tool call or evidence of completion."""
from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from slimx import allm, llm
from slimx.providers._openai_responses import ResponsesStreamTranslator
from slimx.providers.anthropic import _StreamDecoder


def test_private_progress_has_no_content_or_raw_payload():
    for decoder, frame in (
        (_StreamDecoder(), {"type": "content_block_delta",
                            "delta": {"type": "thinking_delta", "thinking": "private"}}),
        (ResponsesStreamTranslator(), {"type": "response.reasoning_summary_text.delta",
                                       "delta": "private"}),
    ):
        [activity] = decoder.feed(frame)
        assert activity.type == "activity"
        assert activity.text is activity.raw is activity.thinking is None
        assert decoder.feed({}) == []


@pytest.mark.parametrize("asynchronous", [False, True])
def test_google_thought_is_not_part_of_the_answer(monkeypatch, asynchronous):
    data = {"candidates": [{"content": {"parts": [
        {"thought": True, "text": "private"}, {"text": "answer"}
    ]}, "finishReason": "STOP"}]}

    def send(self, request):
        return httpx.Response(200, content=f"data: {json.dumps(data)}\n\n".encode())

    async def asend(self, request):
        return send(self, request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", send)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", asend)
    model = "google:gemini-3.5-flash"
    options = {"api_key": "test-key"}

    async def collect():
        client = allm(model, provider_kwargs=options)
        return [event async for event in client.astream("fixture")]

    events = (asyncio.run(collect()) if asynchronous
              else list(llm(model, provider_kwargs=options).stream("fixture")))
    assert [event.type for event in events] == ["activity", "text_delta", "done"]
    assert "".join(event.text or "" for event in events) == "answer"
    assert "private" not in repr(events)


@pytest.mark.parametrize("status", ["response.failed", "response.completed"])
def test_responses_terminal_frame_omits_repeated_reasoning(status):
    events = ResponsesStreamTranslator().feed({
        "type": status, "response": {"id": "test", "output": [{
            "type": "reasoning", "content": ["private"], "summary": ["private"],
            "encrypted_content": "private",
        }]},
    })
    assert events[-1].raw["response"]["id"] == "test"
    assert "private" not in repr(events)

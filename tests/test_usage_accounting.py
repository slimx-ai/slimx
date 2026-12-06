"""Returned usage survives normalization and streaming without requested-token estimates."""

from slimx.providers.anthropic import _StreamDecoder, _parse_response
from slimx.providers.google import _parse_usage
from slimx.providers._openai_responses import _responses_usage
from slimx.types import Result, StreamEvent, Usage


def test_openai_usage_keeps_cache_reasoning_and_reported_cost():
    usage = Usage.from_openai({
        "prompt_tokens": 30, "completion_tokens": 20, "total_tokens": 50,
        "prompt_tokens_details": {"cached_tokens": 10},
        "completion_tokens_details": {"reasoning_tokens": 12},
        "prompt_cache_hit_tokens": 10, "prompt_cache_miss_tokens": 20, "cost": 0.125,
    })
    assert usage.cached_input_tokens == 10
    assert usage.reasoning_tokens == 12
    assert usage.completion_tokens == 20  # Includes reasoning, not 32.
    record = Result("ok", usage=usage).to_record().to_dict()
    assert record["response"]["usage"]["provider_reported_cost"] == 0.125
    assert record["response"]["usage"]["cache_hit_input_tokens"] == 10


def test_missing_or_malformed_optional_usage_does_not_invent_zero_or_break_response():
    assert Usage.from_openai({"prompt_tokens_details": 7}).cached_input_tokens is None
    assert _parse_usage({"usageMetadata": {"candidatesTokenCount": 3, "thoughtsTokenCount": None}}).completion_tokens == 3
    assert Usage.from_openai({}).total_tokens is None


def test_anthropic_stream_carries_cumulative_meters_not_deltas():
    decoder = _StreamDecoder()
    start = decoder.feed({"type": "message_start", "message": {"usage": {
        "input_tokens": 10, "output_tokens": 0, "cache_read_input_tokens": 100,
        "cache_creation_input_tokens": 20,
    }}})[0]
    partial = decoder.feed({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 8}})[0]
    assert partial.usage_complete is False
    final = decoder.feed({"type": "message_stop"})[0]
    assert final.usage is not None
    assert start.type == final.type == "usage"
    assert start.usage_complete is False and final.usage_complete is True
    assert final.usage.prompt_tokens == 10
    assert final.usage.output_tokens == 8
    assert final.usage.cache_read_tokens == 100
    assert final.usage.cache_write_tokens == 20
    assert _parse_response({"usage": {"cache_read_input_tokens": 100}}).usage.cache_read_tokens == 100


def test_google_reasoning_is_included_in_output_once_and_cache_is_preserved():
    usage = _parse_usage({"usageMetadata": {"promptTokenCount": 100,
        "candidatesTokenCount": 20, "thoughtsTokenCount": 30,
        "totalTokenCount": 150, "cachedContentTokenCount": 80}})
    assert usage.completion_tokens == 50
    assert usage.reasoning_tokens == 30
    assert usage.cached_input_tokens == 80
    assert usage.total_tokens == 150


def test_responses_usage_and_snapshot_are_normalized():
    usage = _responses_usage({"input_tokens": 10, "output_tokens": 20,
        "input_tokens_details": {"cached_tokens": 5},
        "output_tokens_details": {"reasoning_tokens": 12}})
    event = StreamEvent.usage_update(usage, complete=True)
    assert event.usage is not None
    assert event.usage.cached_input_tokens == 5
    assert event.usage.reasoning_tokens == 12
    assert event.usage_complete is True


def test_openai_usage_is_partial_until_terminal_marker(monkeypatch):
    import json
    from slimx.errors import ProviderResponseError
    from slimx.low import ChatRequest
    from slimx.providers.openai import OpenAIProvider
    from tests.test_openai_provider import FakeStreamResponse, make_client

    chunk = b"data: " + json.dumps({
        "choices": [{"delta": {"content": "partial"}, "finish_reason": None}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
    }).encode() + b"\n\n"
    for terminal in (False, True):
        final_chunk = b'data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":1}}\n\n'
        chunks = [chunk] + ([final_chunk, b"data: [DONE]\n\n"] if terminal else [])
        monkeypatch.setattr("slimx.providers.openai.httpx.Client",
                            make_client(FakeStreamResponse(chunks=chunks)))
        events = []
        try:
            events.extend(OpenAIProvider(api_key="fixture").stream(ChatRequest(model="m", messages=[])))
        except ProviderResponseError as exc:
            assert not terminal and not exc.termination_confirmed
        else:
            assert terminal
        snapshots = [event for event in events if event.type == "usage"]
        assert snapshots[0].usage_complete is False
        assert snapshots[-1].usage_complete is terminal


def test_failed_response_retains_returned_usage():
    from slimx.providers._openai_responses import ResponsesStreamTranslator

    events = ResponsesStreamTranslator().feed({
        "type": "response.failed",
        "response": {"usage": {"input_tokens": 10, "output_tokens": 3, "total_tokens": 13},
                     "error": {"message": "failed"}},
    })
    assert [event.type for event in events] == ["usage", "error"]
    usage = events[0].usage
    assert usage is not None and usage.total_tokens == 13


def test_stream_event_image_positional_constructor_is_preserved():
    from slimx.types import GeneratedImage

    image = GeneratedImage(data=b"fixture", mime_type="image/png")
    event = StreamEvent("image_completed", None, None, None, None, image)
    assert event.image is image and event.usage is None


def test_openai_sync_and_async_cancelled_usage_remains_partial(monkeypatch):
    import asyncio
    import json
    from slimx.errors import RequestCancelled
    from slimx.low import ChatRequest
    from slimx.providers.openai import OpenAIProvider
    from slimx.providers.openai_async import OpenAIAsyncProvider

    chunk = b"data: " + json.dumps({
        "choices": [{"delta": {"content": "partial"}, "finish_reason": None}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 2},
    }).encode() + b"\n\n"

    class Response:
        status_code = 200
        def __enter__(self): return self
        def __exit__(self, *args): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        def iter_bytes(self):
            yield chunk
            raise RequestCancelled()
        async def aiter_bytes(self):
            yield chunk
            raise RequestCancelled()

    class Client(Response):
        def __init__(self, **kwargs): pass
        def stream(self, *args, **kwargs): return Response()

    monkeypatch.setattr("slimx.providers.openai.httpx.Client", Client)
    monkeypatch.setattr("slimx.providers.openai_async.httpx.AsyncClient", Client)
    for asynchronous in (False, True):
        snapshots = []
        request = ChatRequest(model="fixture", messages=[])
        async def consume():
            async for event in OpenAIAsyncProvider(api_key="fixture").astream(request):
                snapshots.append(event)
        try:
            if asynchronous:
                asyncio.run(consume())
            else:
                for event in OpenAIProvider(api_key="fixture").stream(request):
                    snapshots.append(event)
        except RequestCancelled:
            pass
        else:
            raise AssertionError("Cancellation was swallowed")
        usage = next(event for event in snapshots if event.type == "usage")
        assert usage.usage is not None and usage.usage.completion_tokens == 2
        assert usage.usage_complete is False


def test_anthropic_completion_does_not_promote_early_usage():
    decoder = _StreamDecoder()
    initial = decoder.feed({"type": "message_start", "message": {
        "usage": {"input_tokens": 10, "output_tokens": 0}}})[0]
    assert initial.usage_complete is False
    assert decoder.feed({"type": "message_stop"}) == []
    partial = decoder.feed({"type": "message_delta", "delta": {"stop_reason": "end_turn"},
                            "usage": {}})[0]
    assert partial.usage_complete is False
    assert decoder.feed({"type": "message_stop"}) == []


def test_terminal_ollama_usage_precedes_content():
    from slimx.providers.ollama import _stream_events

    events = _stream_events({"done": True, "message": {"content": "last"},
                             "prompt_eval_count": 10, "eval_count": 3})
    assert [event.type for event in events] == ["usage", "text_delta"]
    assert events[0].usage_complete is True


def test_openai_individual_choice_cannot_settle_aggregate_usage(monkeypatch):
    from slimx.low import ChatRequest
    from slimx.providers.openai import OpenAIProvider
    from tests.test_openai_provider import FakeStreamResponse, make_client, _sse

    chunks = _sse(
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
         "usage": {"prompt_tokens": 10, "completion_tokens": 2}},
        {"choices": [{"index": 1, "delta": {"content": "more"}, "finish_reason": None}]},
    )
    monkeypatch.setattr("slimx.providers.openai.httpx.Client",
                        make_client(FakeStreamResponse(chunks=chunks)))
    events = list(OpenAIProvider(api_key="fixture").stream(
        ChatRequest(model="fixture", messages=[], extra={"n": 2})))
    assert not any(event.usage_complete for event in events)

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
    final = decoder.feed({"type": "message_delta", "usage": {"output_tokens": 8}})[0]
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
    assert event.usage.cached_input_tokens == 5
    assert event.usage.reasoning_tokens == 12
    assert event.usage_complete is True

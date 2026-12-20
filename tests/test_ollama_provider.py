from __future__ import annotations

import asyncio
import json

import pytest

from slimx.errors import ProviderResponseError

from slimx import Message, tool
from slimx.low import ChatRequest
from slimx.providers.ollama import OllamaProvider
from slimx.providers.ollama_async import OllamaAsyncProvider


@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


def _make_client(chunks, captured):
    class FakeResponse:
        status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        def iter_bytes(self):
            yield from chunks

        async def aiter_bytes(self):
            for c in chunks:
                yield c

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        def stream(self, method, url, *, json):
            captured["json"] = json
            captured.setdefault("calls", []).append(json)
            captured["url"] = url
            return FakeResponse()

    return FakeClient


def test_ollama_chat_streams_and_maps_max_tokens(monkeypatch):
    captured = {}

    class FakeResponse:
        status_code = 200
        text = ""

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def iter_bytes(self):
            yield b'{"message":{"content":"Hello "}}\n'
            yield b'{"message":{"content":"there"}}\n'
            yield b'{"done":true,"prompt_eval_count":3,"eval_count":2}\n'

    class FakeClient:
        def __init__(self, *, timeout):
            captured["timeout"] = timeout

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def stream(self, method, url, *, json):
            captured["method"] = method
            captured["url"] = url
            captured["json"] = json
            return FakeResponse()

    monkeypatch.setattr("slimx.providers.ollama.httpx.Client", FakeClient)

    provider = OllamaProvider("http://ollama.local")
    result = provider.chat(
        ChatRequest(
            model="llama3.2:3b",
            messages=[Message.user("Hi")],
            temperature=0.2,
            max_tokens=42,
        ),
        timeout=123,
    )

    assert result.text == "Hello there"
    assert result.usage.prompt_tokens == 3
    assert result.usage.completion_tokens == 2
    assert captured["method"] == "POST"
    assert captured["url"] == "http://ollama.local/api/chat"
    assert captured["json"]["stream"] is True
    assert captured["json"]["options"]["temperature"] == 0.2
    assert captured["json"]["options"]["num_predict"] == 42


def test_ollama_sends_tools_and_parses_tool_calls(monkeypatch):
    captured = {}
    chunks = [
        b'{"message":{"role":"assistant","content":"",'
        b'"tool_calls":[{"function":{"name":"add","arguments":{"a":2,"b":3}}}]}}\n',
        b'{"done":true,"prompt_eval_count":5,"eval_count":3}\n',
    ]
    monkeypatch.setattr("slimx.providers.ollama.httpx.Client", _make_client(chunks, captured))

    provider = OllamaProvider("http://ollama.local")
    res = provider.chat(
        ChatRequest(model="llama3.2:3b", messages=[Message.user("What is 2+3?")]), tools=[add]
    )

    assert len(res.tool_calls) == 1
    call = res.tool_calls[0]
    assert call.name == "add"
    assert call.arguments == {"a": 2, "b": 3}

    tool_def = captured["json"]["tools"][0]
    assert tool_def["type"] == "function"
    assert tool_def["function"]["name"] == "add"
    assert "a" in tool_def["function"]["parameters"]["properties"]


def test_ollama_maps_tool_loop_messages(monkeypatch):
    captured = {}
    chunks = [b'{"message":{"content":"5"},"done":true}\n']
    monkeypatch.setattr("slimx.providers.ollama.httpx.Client", _make_client(chunks, captured))

    OllamaProvider("http://x").chat(
        ChatRequest(
            model="m",
            messages=[
                Message.user("What is 2+3?"),
                Message.assistant(
                    "",
                    tool_calls=[
                        {"id": "add", "type": "function",
                         "function": {"name": "add", "arguments": '{"a":2,"b":3}'}}
                    ],
                ),
                Message.tool("5", tool_call_id="add", tool_name="add"),
            ],
        ),
        tools=[add],
    )

    messages = captured["json"]["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "tool"]
    assert messages[1]["tool_calls"][0]["function"]["name"] == "add"
    assert messages[1]["tool_calls"][0]["function"]["arguments"] == {"a": 2, "b": 3}
    assert messages[2]["tool_name"] == "add"
    assert messages[2]["content"] == "5"


def test_ollama_json_mode_maps_to_format(monkeypatch):
    captured = {}
    chunks = [b'{"message":{"content":"{}"},"done":true}\n']
    monkeypatch.setattr("slimx.providers.ollama.httpx.Client", _make_client(chunks, captured))

    OllamaProvider("http://x").chat(
        ChatRequest(model="m", messages=[Message.user("json")], response_format="json_object")
    )
    assert captured["json"]["format"] == "json"


def test_ollama_async_parses_tool_calls(monkeypatch):
    captured = {}
    chunks = [
        b'{"message":{"tool_calls":[{"function":{"name":"add","arguments":{"a":1,"b":1}}}]}}\n',
        b'{"done":true}\n',
    ]
    monkeypatch.setattr("slimx.providers.ollama_async.httpx.AsyncClient", _make_client(chunks, captured))

    provider = OllamaAsyncProvider("http://x")
    res = asyncio.run(
        provider.achat(ChatRequest(model="m", messages=[Message.user("1+1?")]), tools=[add])
    )
    assert res.tool_calls[0].name == "add"
    assert res.tool_calls[0].arguments == {"a": 1, "b": 1}


_DONE_LINE = (
    b'{"message":{"role":"assistant","content":""},"done":true,"done_reason":"stop",'
    b'"prompt_eval_count":3,"eval_count":2}\n'
)
_STREAM_ENDINGS = {
    # The runtime's final line arrives: the `done` event carries it as the completion record.
    "completed": (
        [b'{"message":{"content":"Hi"}}\n', _DONE_LINE],
        ["text_delta", "done"],
        {
            "message": {"role": "assistant", "content": ""},
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 3,
            "eval_count": 2,
        },
    ),
    # Cut short: the stream still ends in one `done`, with no completion record.
    "cut short": ([b'{"message":{"content":"Hi"}}\n'], ["text_delta", "done"], None),
    # A failure after the response started is a line of its own, never silently dropped.
    "runtime error": (
        [b'{"message":{"content":"Hi"}}\n', b'{"error":"CUDA error: out of memory"}\n'],
        ["text_delta", "error", "done"],
        None,
    ),
}


def _stream_sync(monkeypatch, chunks):
    monkeypatch.setattr("slimx.providers.ollama.httpx.Client", _make_client(chunks, {}))
    req = ChatRequest(model="m", messages=[Message.user("hi")])
    return list(OllamaProvider("http://x").stream(req))


def _stream_async(monkeypatch, chunks):
    monkeypatch.setattr("slimx.providers.ollama_async.httpx.AsyncClient", _make_client(chunks, {}))
    req = ChatRequest(model="m", messages=[Message.user("hi")])

    async def collect():
        return [event async for event in OllamaAsyncProvider("http://x").astream(req)]

    return asyncio.run(collect())


def test_ollama_stream_requires_completion_and_distinguishes_terminal_error(monkeypatch):
    for collect in (_stream_sync, _stream_async):
        for ending, (chunks, types, completion) in _STREAM_ENDINGS.items():
            if completion is not None:
                events = collect(monkeypatch, chunks)
                assert [event.type for event in events if event.type != "usage"] == types
                if "eval_count" in completion:
                    usage = next(event for event in events if event.type == "usage")
                    assert usage.usage is not None
                    assert usage.usage.completion_tokens == completion["eval_count"]
                    assert usage.usage_complete is True
                assert events[-1].raw == completion
            else:
                with pytest.raises(ProviderResponseError) as failed:
                    collect(monkeypatch, chunks)
                assert failed.value.termination_confirmed is (ending == "runtime error")
                assert failed.value.partial_result.raw == (
                    {"error": "CUDA error: out of memory"} if ending == "runtime error" else {}
                )


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("ending", ["cut short", "runtime error"])
def test_ollama_blocking_keeps_partial_text_but_never_returns_incomplete_source(
    monkeypatch, asynchronous, ending,
):
    chunks = _STREAM_ENDINGS[ending][0]
    client = "AsyncClient" if asynchronous else "Client"
    module = "ollama_async" if asynchronous else "ollama"
    monkeypatch.setattr(f"slimx.providers.{module}.httpx.{client}", _make_client(chunks, {}))
    req = ChatRequest(model="m", messages=[Message.user("hi")])
    with pytest.raises(ProviderResponseError) as failed:
        if asynchronous:
            asyncio.run(OllamaAsyncProvider("http://x").achat(req))
        else:
            OllamaProvider("http://x").chat(req)
    assert failed.value.partial_result.text == "Hi"
    assert failed.value.termination_confirmed is (ending == "runtime error")


@pytest.mark.parametrize("reason, expected", [
    ("stop", "stop"), ("length", "length"), ("future", None), ([], None), (None, None),
])
def test_ollama_blocking_preserves_only_known_terminal_reasons(monkeypatch, reason, expected):
    frame = {"done": True, "prompt_eval_count": 0}
    if reason is not None:
        frame["done_reason"] = reason
    content = '{"ok":' if reason == "length" else '{"ok":true}'
    chunks = [json.dumps({"message": {"content": content}}).encode() + b"\n",
              json.dumps(frame).encode() + b"\n"]
    client = _make_client(chunks, {})
    monkeypatch.setattr("httpx.Client", client)
    monkeypatch.setattr("httpx.AsyncClient", client)
    req = ChatRequest(model="m", messages=[Message.user("hi")], response_format="json_object")
    for result in (OllamaProvider().chat(req), asyncio.run(OllamaAsyncProvider().achat(req))):
        assert result.finish_reason == expected
        assert result.raw == frame
        assert result.text == content
        assert result.usage.prompt_tokens == 0
        assert result.usage.completion_tokens is None


def test_ollama_stream_keeps_tool_calls_and_stops_at_the_final_line(monkeypatch):
    chunks = [
        b'{"message":{"tool_calls":[{"function":{"name":"add","arguments":{"a":1,"b":1}}}]}}\n',
        _DONE_LINE,
        b'{"message":{"content":"after the end"}}\n',
    ]
    for collect in (_stream_sync, _stream_async):
        events = collect(monkeypatch, chunks)
        assert [event.type for event in events] == ["tool_call", "usage", "done"], collect.__name__
        call = events[0].tool_call
        assert call is not None and call.arguments == {"a": 1, "b": 1}
        assert events[-1].raw["done_reason"] == "stop"


def test_ollama_capabilities_now_advertise_tools_and_json():
    from slimx.providers import describe_provider

    info = describe_provider("ollama")
    assert info["tools"] is True
    assert info["structured_output"] is True


def test_model_request_context_reaches_every_ollama_http_body():
    import json
    import httpx
    from slimx import llm, allm
    from tests.conformance.contract import transport_installed

    bodies = []

    def respond(request):
        body = json.loads(request.content)
        bodies.append(body)
        text = '{}' if len(body["messages"]) > 2 else 'first proposal'
        frame = {"message": {"content": text}, "done": True, "done_reason": "stop"}
        return httpx.Response(200, content=json.dumps(frame).encode() + b'\n')

    options = {"num_ctx": 16384, "truncate": False, "shift": False}
    kwargs = {"completion_options": options, "max_tokens": 4096, "retries": 0}

    async def exercise_async():
        model = allm("ollama:test", **kwargs)
        await model("chat")
        _ = [event async for event in model.astream("stream")]
        await model.json("plan", schema={"type": "object"}, repair=1)

    with transport_installed(httpx.MockTransport(respond)):
        model = llm("ollama:test", **kwargs)
        model("chat")
        list(model.stream("stream"))
        model.json("plan", schema={"type": "object"}, repair=1)
        asyncio.run(exercise_async())
    assert len(bodies) == 8
    for body in bodies:
        assert body["options"] == {"num_ctx": 16384, "num_predict": 4096}
        assert body["truncate"] is False and body["shift"] is False


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("tail", [
    b'{"done":tr',
    b'{"message":{"content":"source\xff"}}\n{"done":true}\n',
    b'{"message":42}\n{"done":true}\n',
    b'{"message":{"content":42}}\n{"done":true}\n',
    b'{"message":{"tool_calls":[42]}}\n{"done":true}\n',
    b'{"error":42}\n',
    b'{"eval_count":"bad","done":true}\n',
    b'not-json\n{"done":true}\n',
    b'[]\n{"done":true}\n',
])
def test_malformed_frames_cannot_silently_complete_source(monkeypatch, asynchronous, tail):
    chunks = [b'{"message":{"content":"partial source"}}\n', tail]
    module = "slimx.providers.ollama_async" if asynchronous else "slimx.providers.ollama"
    monkeypatch.setattr(module + (".httpx.AsyncClient" if asynchronous else ".httpx.Client"), _make_client(chunks, {}))
    request = ChatRequest(model="test", messages=[Message.user("build")])
    provider = OllamaAsyncProvider("http://local") if asynchronous else OllamaProvider("http://local")
    with pytest.raises(ProviderResponseError) as caught:
        if asynchronous:
            async def call():
                return await provider.achat(request)
            asyncio.run(call())
        else:
            provider.chat(request)
    assert caught.value.termination_confirmed is False
    assert caught.value.partial_result.text == "partial source"


def test_incomplete_json_never_enters_a_repair_turn(monkeypatch):
    from slimx import llm
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}

    captured = {}
    chunks = [b'{"message":{"content":"{broken"}}\n']
    monkeypatch.setattr("slimx.providers.ollama.httpx.Client", _make_client(chunks, captured))
    with pytest.raises(ProviderResponseError):
        llm("ollama:test").json("return JSON", schema=schema, repair=2)
    assert len(captured["calls"]) == 1


@pytest.mark.parametrize("collect", [_stream_sync, _stream_async])
def test_thinking_is_live_only_and_mixed_frames_keep_answer_and_receipt(monkeypatch, collect):
    events = collect(monkeypatch, [
        b'{"message":{"thinking":"live-only","content":""},"done":false}\n',
        b'{"message":{"thinking":""}}\n',
        b'{"message":{"thinking":" + more","content":"answer"},"done":true,'
        b'"done_reason":"stop","eval_count":7}\n',
    ])
    assert [e.type for e in events] == [
        "thinking_delta", "thinking_delta", "usage", "text_delta", "done",
    ]
    assert [e.thinking for e in events[:2]] == ["live-only", " + more"]
    assert "".join(e.text or "" for e in events) == "answer"
    assert all(e.raw is None for e in events[:2])
    assert "live-only" not in repr(events) and " + more" not in repr(events)
    assert events[2].usage.completion_tokens == 7
    assert events[-1].raw == {
        "message": {"content": "answer"}, "done": True, "done_reason": "stop", "eval_count": 7,
    }


@pytest.mark.parametrize("collect", [_stream_sync, _stream_async])
def test_thinking_never_proves_completion_or_comes_from_embedded_tags(monkeypatch, collect):
    with pytest.raises(ProviderResponseError) as caught:
        collect(monkeypatch, [b'{"message":{"thinking":"live-only"}}\n'])
    assert not caught.value.termination_confirmed
    assert caught.value.partial_result.text == ""
    with pytest.raises(ProviderResponseError) as caught:
        collect(monkeypatch, [b'{"message":{"thinking":"live-only"},"error":"failed"}\n'])
    assert caught.value.termination_confirmed
    assert "live-only" not in repr(caught.value.partial_result.raw)
    events = collect(monkeypatch, [
        b'{"message":{"content":"<think>literal</think>","reasoning_content":"private","reasoning":"private"}}\n',
        b'{"message":{"thinking":""},"done":true}\n',
    ])
    assert [e.type for e in events] == ["activity", "text_delta", "done"]
    assert events[0].text is events[0].thinking is events[0].raw is None
    assert events[1].text == "<think>literal</think>"
    assert "private" not in repr(events)


def test_blocking_calls_keep_only_the_fact_of_observed_thinking(monkeypatch):
    client = _make_client([
        b'{"message":{"thinking":"live-only"}}\n',
        b'{"message":{"content":""},"done":true,"done_reason":"length"}\n',
    ], {})
    monkeypatch.setattr("httpx.Client", client)
    monkeypatch.setattr("httpx.AsyncClient", client)
    req = ChatRequest(model="m", messages=[Message.user("hi")])
    for result in (OllamaProvider().chat(req), asyncio.run(OllamaAsyncProvider().achat(req))):
        assert result.finish_reason == "length" and not result.text
        assert result.trace.get("thinking_observed") is True
        assert "live-only" not in repr(result.to_record().to_dict())

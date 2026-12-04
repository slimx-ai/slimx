"""Provider-bound evidence: inspect the serialized HTTP body, without live calls."""
import json
import asyncio

import httpx
import pytest

from slimx import llm, allm


@pytest.mark.parametrize("operation", ["chat", "json", "repair", "stream"])
def test_ollama_generation_options_reach_transport(monkeypatch, operation):
    bodies = []
    original = httpx.Client

    def handle(request):
        bodies.append(json.loads(request.content))
        content = "bad json" if operation == "repair" and len(bodies) == 1 else '{"ok": true}'
        return httpx.Response(200, json={"message": {"content": content}, "done": True})

    monkeypatch.setattr(httpx, "Client", lambda **kw: original(transport=httpx.MockTransport(handle), **kw))
    model = llm("ollama:any-model", temperature=0, max_tokens=321, retries=0,
                provider_kwargs={"seed": 0, "num_thread": 4, "top_p": 0, "top_k": 0,
                                 "think": False, "stop": ["END"]},
                completion_options={"num_ctx": 8192, "truncate": False, "shift": False})
    if operation in {"json", "repair"}:
        model.json("hi", schema={"type": "object"}, repair=int(operation == "repair"))
    elif operation == "stream":
        list(model.stream("hi"))
    else:
        model("hi")
    assert len(bodies) == (2 if operation == "repair" else 1)
    for body in bodies:
        assert body["options"] == {"temperature": 0, "num_predict": 321, "num_ctx": 8192,
                                   "seed": 0, "num_thread": 4, "top_p": 0, "top_k": 0,
                                   "stop": ["END"]}
        assert body["think"] is False
        assert body["truncate"] is False and body["shift"] is False
        assert (body.get("format") == "json") == (operation in {"json", "repair"})


def test_openai_zero_options_reach_transport(monkeypatch):
    bodies = []
    original = httpx.Client

    def handle(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setattr(httpx, "Client", lambda **kw: original(transport=httpx.MockTransport(handle), **kw))
    llm("openai:any-model", temperature=0, max_tokens=321, retries=0,
        provider_kwargs={"api_key": "fixture", "top_p": 0, "seed": 0})("hi")
    assert bodies[0]["top_p"] == 0
    assert bodies[0]["seed"] == 0
    assert bodies[0]["temperature"] == 0
    assert bodies[0]["max_completion_tokens"] == 321
    assert "max_tokens" not in bodies[0]


def test_unknown_option_refused_without_disclosing_value():
    with pytest.raises(ValueError, match="Unsupported") as error:
        llm("ollama:any-model", provider_kwargs={"secret_unknown": "do-not-print"})
    assert "do-not-print" not in str(error.value)


@pytest.mark.parametrize("provider,options,expected,response", [
    ("anthropic", {"top_p": 0, "top_k": 0, "stop_sequences": [],
                   "thinking": {"type": "disabled"}},
     {"top_p": 0, "top_k": 0, "stop_sequences": [], "thinking": {"type": "disabled"}},
     {"content": [{"type": "text", "text": "ok"}]}),
    ("google", {"generationConfig": {"topP": 0, "topK": 0, "seed": 0,
              "thinkingConfig": {"thinkingBudget": 0, "includeThoughts": False}}},
     {"generationConfig": {"topP": 0, "topK": 0, "seed": 0, "temperature": 0,
       "maxOutputTokens": 321, "thinkingConfig": {"thinkingBudget": 0, "includeThoughts": False}}},
     {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}),
    ("oai", {"thinking": {"type": "disabled"}, "reasoning_effort": "none", "stop": []},
     {"thinking": {"type": "disabled"}, "reasoning_effort": "none", "stop": [], "max_tokens": 321},
     {"choices": [{"message": {"content": "ok"}}]}),
])
@pytest.mark.parametrize("asynchronous", [False, True])
def test_native_cloud_shapes(monkeypatch, provider, options, expected, response, asynchronous):
    bodies, timeouts = [], []
    original, original_async = httpx.Client, httpx.AsyncClient

    def handle(request):
        bodies.append(json.loads(request.content))
        timeouts.append(request.extensions["timeout"])
        return httpx.Response(200, json=response)

    transport = httpx.MockTransport(handle)
    monkeypatch.setattr(httpx, "Client", lambda **kw: original(transport=transport, **kw))
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original_async(transport=transport, **kw))
    factory = allm if asynchronous else llm
    model = factory(f"{provider}:capable-model", temperature=0, max_tokens=321, retries=0,
                    timeout=0, provider_kwargs={"api_key": "fixture", "base_url": "https://fixture.invalid", **options})
    if asynchronous:
        from slimx.high.api import AsyncModel
        assert isinstance(model, AsyncModel)
        asyncio.run(model("hi"))
    else:
        model("hi")
    assert len(bodies) == 1
    for key, value in expected.items():
        assert bodies[0][key] == value
    assert timeouts[0]["read"] == 0


@pytest.mark.parametrize("operation", ["chat", "json", "repair", "stream"])
def test_async_ollama_call_overrides_and_defaults(monkeypatch, operation):
    bodies = []
    original = httpx.AsyncClient

    def handle(request):
        bodies.append(json.loads(request.content))
        content = "invalid" if operation == "repair" and len(bodies) == 1 else '{"ok": true}'
        return httpx.Response(200, json={"message": {"content": content}, "done": True})

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(transport=httpx.MockTransport(handle), **kw))
    model = allm("ollama:any-model", retries=0, provider_kwargs={"seed": 42, "think": True})

    async def run():
        if operation in {"json", "repair"}:
            await model.json("hi", schema={"type": "object"}, repair=int(operation == "repair"), seed=0, think=False)
        elif operation == "stream":
            async for _ in model.astream("hi", seed=0, think=False):
                pass
        else:
            await model("hi", seed=0, think=False)

    asyncio.run(run())
    for body in bodies:
        assert body["options"] == {"seed": 0}
        assert body["think"] is False
    default = llm("ollama:any-model").inspect("hi").payload
    assert "options" not in default and "think" not in default


@pytest.mark.parametrize("provider,option", [
    ("openai", {"num_thread": 4}), ("anthropic", {"seed": 0}),
    ("google", {"top_p": 0}), ("ollama", {"reasoning_effort": "low"}),
    ("ollama", {"options": {"unrecognized": False}}),
    ("google", {"generationConfig": {"unknown": True}}),
])
def test_no_cross_provider_translation_or_arbitrary_forwarding(provider, option):
    with pytest.raises(ValueError, match="Unsupported"):
        llm(f"{provider}:any-model", provider_kwargs={"api_key": "fixture", **option})


def test_retry_zero_does_not_retry_failed_transport(monkeypatch):
    calls = []
    original = httpx.Client

    def handle(request):
        calls.append(request)
        return httpx.Response(500, text="fixture failure")

    monkeypatch.setattr(httpx, "Client", lambda **kw: original(transport=httpx.MockTransport(handle), **kw))
    with pytest.raises(Exception, match="500"):
        llm("oai:any-model", retries=0, provider_kwargs={"api_key": "fixture", "base_url": "https://fixture.invalid"})("hi")
    assert len(calls) == 1


def test_nested_overrides_preserve_other_generation_settings():
    model = llm("google:capable-model", provider_kwargs={"api_key": "fixture", "generationConfig": {"seed": 0, "topP": 0.1}})
    assert model.inspect("hi", generationConfig={"topK": 0}).payload["generationConfig"] == {"seed": 0, "topP": 0.1, "topK": 0}


def test_compatible_endpoint_keeps_selected_output_field_with_effective_allowance():
    model = llm("oai:capable-model", max_tokens=4096, provider_kwargs={
        "base_url": "https://fixture.invalid", "max_completion_tokens": 512})
    body = model.inspect("hi").payload
    assert body["max_completion_tokens"] == 4096
    assert "max_tokens" not in body


def test_hosted_image_accepts_supported_subset_and_discloses_unavailable_options(monkeypatch):
    from slimx import ImageGenerationOptions
    bodies = []
    original = httpx.Client

    def handle(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"output": []})

    monkeypatch.setattr(httpx, "Client", lambda **kw: original(transport=httpx.MockTransport(handle), **kw))
    llm("openai:capable-model", retries=0, provider_kwargs={"api_key": "fixture", "top_p": 0})(
        "draw", image_generation=ImageGenerationOptions())
    assert bodies[0]["top_p"] == 0
    model = llm("openai:capable-model", provider_kwargs={"api_key": "fixture", "seed": 0})
    with pytest.raises(ValueError, match="Unsupported"):
        model("draw", image_generation=ImageGenerationOptions())
    with pytest.raises(ValueError, match="unavailable"):
        model.generate_image("draw")
    assert len(bodies) == 1

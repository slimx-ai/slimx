# High-level API

The high-level API is optimized for quick productivity:

- `llm("provider:model")`
- `model(prompt)`
- `model.stream(prompt)`
- `model.json(prompt, schema=...)`

High-level calls still return normalized `Result` objects with text, usage, tool calls, parsed data, and trace metadata.


## Effective generation settings

Pass generation defaults in `completion_options` (or the legacy `provider_kwargs` channel).
Connection fields stay in `provider_kwargs`. Built-in transports reject unknown option names
before HTTP; error messages omit unknown keys and values. Call-time generation overrides win,
`None` means absent, and `0`, `False` and empty stop lists survive. Leaves of `options` and
`generationConfig` merge; thinking and format objects replace as a unit.

```python
model = llm("ollama:your-model", temperature=0, max_tokens=1024,
            completion_options={"seed": 0, "num_thread": 4, "think": False})
print(model.inspect("Hello").payload)  # serialized settings; no network request
```

| Transport | Native settings supported by the high-level boundary |
| --- | --- |
| Ollama | `num_ctx`, `num_predict`, `num_thread`, `seed`, sampling and repetition options, `stop`, `think`, `format`, `keep_alive`, `truncate`, `shift`; generation options can be nested under `options` |
| OpenAI | `top_p`, `seed`, `stop`, `reasoning_effort`, `response_format`, `max_completion_tokens`, frequency/presence penalties |
| OAI compatible | OpenAI-shaped settings plus `top_k` and `thinking`; the actual server must support them |
| Anthropic | `top_p`, `top_k`, `stop_sequences`, `thinking`, `output_config` |
| Google | Native `generationConfig`: sampling, seed, `maxOutputTokens`, `stopSequences`, `thinkingConfig` and response MIME/schema fields |

Common `temperature` and `max_tokens` remain explicit model/request fields. An explicit common
field wins over its native alias. OpenAI serializes output as `max_completion_tokens`, compatible
servers retain `max_tokens`, Ollama uses `options.num_predict`, and Google uses
`generationConfig.maxOutputTokens`. These are allowances, never consumed-token counts.

`json(schema=...)` owns the output format on every repair attempt; it overrides profile format
fields. It retains other generation controls. `text_completion_options` gives host applications
one provider-owned policy for complete text files (no stop constraints or JSON format).
Hosted image Chat accepts `top_p` from these options; incompatible Chat controls fail explicitly.
Standalone image generation refuses completion options, and image editing accepts the same
bounded Responses subset. No cross-endpoint reasoning translation is inferred.

`timeout` and `retries` configure the client, not the JSON body. `timeout=None` uses the transport
default; zero remains zero. `retries=0` permits one attempt. `inspect()` and the selected provider's
`build_request(request, ...)` expose the effective URL and serialized body for host diagnostics;
inspection does not establish that a request was sent or that the provider consumed its limit.

The allowlist describes transport support, not every model's capabilities. Model-specific
restrictions produce provider errors rather than silently altered requests. Ollama thinking
strings are passed unchanged because their supported names are model-defined. Seed forwarding
does not guarantee repeatable output. See the native references:
[Ollama](https://docs.ollama.com/api/chat),
[OpenAI](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create),
[Anthropic](https://platform.claude.com/docs/en/api/messages/create), and
[Google](https://ai.google.dev/api/generate-content).

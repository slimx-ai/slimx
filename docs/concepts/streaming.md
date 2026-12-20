# Streaming Event Contract

SlimX normalizes provider streaming into `StreamEvent` records.

Event types:

- `text_delta`
- `thinking_delta`
- `activity`
- `tool_call`
- `done`
- `error`
- `usage`
- `image_started`, `image_partial`, `image_completed`

```python
for event in model.stream("Tell a short story."):
    if event.type == "text_delta":
        print(event.text, end="", flush=True)
```

## Progress before the answer

For both `stream` and `astream`, append only `text_delta.text` to an answer.
Ollama's native `message.thinking` yields a separate `thinking_delta` with
`event.thinking` for live display. A mixed frame emits progress before its answer.
An `activity` event means the provider reported work without displayable text.
For example, OpenAI-compatible private reasoning, Anthropic thinking deltas and
Google parts marked as thoughts signal activity only. SlimX never interprets
tags in the answer, times a pause to infer thinking or changes the request.

Both events indicate liveness. Neither carries answer text, raw frames or
completion evidence. Reset an idle watchdog on progress, and keep measuring
time to answer until actual text arrives. Discard display text on first answer,
Stop, error or end. Never serialize, record, log or feed it back to a model.
A blocking Ollama result can record `trace["thinking_observed"]` as true without
keeping display text. A text-only provider needs no changes.

## Completion and cancellation

Successful streams end with a `done` event. Completion is distinct from usage: a `usage`
event carries cumulative reported counters, and `usage_complete` marks final counters;
neither an early counter nor a disconnected HTTP request proves remote termination.

Ollama requires its final `"done": true` record and exposes it on `done.raw`. Missing or
malformed completion raises `ProviderResponseError` with termination unconfirmed; a native
Ollama error frame confirms a failed request ended. No failed stream emits a success `done`.

For plain HTTP Ollama, cancellation signals the server on the request's own connection.
Sync and async clients allow up to 1.5 seconds for its reply. A matching scheduler or runner
cancellation response sets `RequestCancelled.termination_confirmed` to true. This records
a stopped request, with `provider_execution_completed` false. A disconnect alone leaves
termination unconfirmed.

OpenAI and `oai` Chat Completions require the explicit SSE `[DONE]` marker. The resulting
`done.raw` is a SlimX envelope containing `done: true`, `completion_chunks` (provider chunks
carrying choice finish reasons with private deltas removed), and `usage_chunk` (the original final
aggregate usage-only chunk, or `None`). These frames retain provider response IDs and model
names without inventing a combined provider response. Missing fields remain missing;
`length` is an output limit, not a complete-answer claim. An individual finished choice
cannot settle a disconnected multi-choice stream.

Request counters with `completion_options={"stream_options": {"include_usage": True}}`
on OpenAI or compatible servers that support that option. It is included only in streaming
requests, so the same model can also perform ordinary Chat and JSON calls. Omitted usage
remains unknown. EOF, malformed content/tool deltas or JSON, or an error frame before `[DONE]` raises
`ProviderResponseError` with retained partial text and usage and termination unconfirmed.
Cancellation still raises `RequestCancelled`; neither case automatically retries or emits
completed tool calls. Other providers retain their native event/error contracts.

# Changelog

## Unreleased

- Blocking Anthropic and Google calls now normalize explicit output cutoffs to `Result.finish_reason="length"` in both sync and async clients. Normal stops map to `"stop"`, Anthropic tool use maps to `"tool_calls"`, and unknown reasons remain unset. Google uses the candidate that supplied the content.

- Sync and async streams report live progress with `thinking_delta` for Ollama's native display channel and content-free `activity` for private provider signals. Only `text_delta` carries an answer. Marked Google thoughts stay out of answer text. Ollama keeps the observation flag on blocking calls and removes display text from raw frames.

- A cancelled plain HTTP Ollama request now leaves its read side open for up to 1.5 seconds to receive a cancellation acknowledgement. Only a recognized reply on that request sets `RequestCancelled.termination_confirmed`. A silent disconnect or timeout still leaves termination unknown.

- Blocking Ollama calls now expose terminal `stop` and `length` in `Result.finish_reason` for both sync and async clients. Other reasons remain available in `raw`.

## v1.7.8 (2026-12-09; source candidate)

- An Ollama timeout raises `ProviderTimeoutError` instead of a plain `ProviderError`, in `chat`, `stream`, `achat` and `astream`. The error keeps its message and its chained `httpx` cause, and is still a `ProviderError`.
- `ProviderTimeoutError` is transient under the one retry policy, so a blocking Ollama `chat`/`achat` that times out is now retried like every other provider's timeout: up to `retries` more sends (default 2), each starting generation over; the timed-out attempt's partial text is discarded. A caller that must not resend passes `retries=0`. Streams are never retried, so for `stream`/`astream` only the exception type changes.
- Retain 1.7.7 completion, cancellation and partial-output behavior; a request cancelled during a read still raises `RequestCancelled`, not a timeout. A cancel during the new retry backoff raises `RequestCancelled`, chained from the timeout.

## v1.7.7 (2026-12-06; source candidate)

- OpenAI-compatible streaming requires `[DONE]`; premature EOF, malformed frames and in-stream errors retain partial output and usage with termination unconfirmed. Completed tool calls and success events are not emitted for incomplete responses. Sync and async share the same state parser and cancellation-race rules.
- Preserve original finish-reason and aggregate-usage frames in `done.raw`, without claiming that an output-limit termination is a complete answer. Explicit `stream_options.include_usage` is validated and sent only for streaming Chat Completions.
- Reuse existing `oai` request, structured-output and tool-call handling for llama.cpp. No new provider, runtime manager or model-specific reasoning translation is introduced.

## v1.7.6 (2026-12-04; source candidate)

- Preserve provider cache, reasoning and reported-cost meters in normalized Usage and call records. Reasoning remains part of completion tokens; Anthropic cache read/write meters are separate from its uncached input. Missing counters remain unknown.
- Emit cumulative StreamEvent(type="usage") snapshots for reported stream usage, with usage_complete distinguishing partial from final counters. Usage events do not prove provider termination, replace a done record, or add requested token allowances to consumption. Synchronous and asynchronous parsers agree; providers that omit usage remain unknown.
- Retain 1.7.5 request configuration and existing cancellation, retry and completion behavior.

## v1.7.5 (2026-12-04; source candidate)

- Bounded generation settings reach native serialized requests across Chat, stream, JSON and repair, synchronously and asynchronously. Legacy provider_kwargs generation defaults are preserved; unknown options fail before HTTP without exposing their values.
- Preserve zero, false and absent values, including timeout zero. OpenAI output allowances use max_completion_tokens; Ollama forwards sampling, seed, thread count and native thinking controls. No model-name sampling suppression.
- Provider-specific option and text-output policy lives in providers/options.py. Model restrictions remain destination-validated, and seed forwarding is not a determinism guarantee. Usage accounting and retry execution are unchanged.

## v1.7.4 (2026-12-03)

- Ollama chat, JSON and streams require a valid completion record. Malformed frames and missing completion raise `ProviderResponseError` with termination unconfirmed; runtime error frames confirm a failed request ended. Blocking partial output is retained, and incomplete JSON cannot enter a repair turn. Sync and async behavior agree.
- Confirmed runtime errors survive a cancellation race. Native parallel retains each failed slot’s exception and partial result for inspection, without making it eligible as a successful answer, winner or judge input.

## v1.7.3 (unreleased)

- Per-call `cancel_event` stops new calls, retries, repairs and automatic tools, and interrupts built-in HTTP transports for chat, JSON and streams (sync and async). `RequestCancelled` distinguishes an unsent request from an interrupted request with an unconfirmed remote outcome. Ollama retains partial text; a received completion record and usage survive a cancellation race. Native parallel forwards the same signal to each slot.

## v1.7.2 (unreleased)

- Ollama supports bounded per-call context through model completion options `num_ctx`, `truncate` and `shift` across chat, streaming and structured repairs. Sync and async chat propagate runtime error frames. `json_system_prompt` exposes the structured system message for input accounting.

## v1.7.1 (unreleased)

- OpenAI-compatible chat completions support explicit, validated `completion_options` for thinking, reasoning effort, stop sequences and response format. Structured calls always request JSON.
- Final text parts preserve whitespace on non-streaming chat completions. Reasoning and refusal parts are excluded from the final text. Unknown mixed content fails closed. Known non-streaming OpenAI-compatible finish reasons are available on the result.

## v1.7.0 (2026-11-16)

### Fixed

- **An Ollama stream no longer drops a runtime error.** Ollama reports a failure that happens
  after a streamed response has started as an `{"error": ...}` NDJSON line.
  `OllamaProvider.stream()` and `OllamaAsyncProvider.astream()` skipped that line, so a stream
  that failed part-way ended like one that completed. The line now becomes an `error` event
  carrying the runtime's text, and the stream still ends in exactly one `done` event.
- **`OllamaEngine.pull_or_prepare_model` keeps the engine's failure reason.** A pull that
  Ollama refuses reports why in one of two shapes, and both were discarded: an unknown tag
  fails on HTTP 200 with an `{"error": ...}` NDJSON line, which became an empty-status
  `PullEvent`; an invalid model name is refused with HTTP 400 and a JSON body that
  `raise_for_status()` never read. A caller could only guess why a pull failed.

### Added

- **The `done` event of an Ollama stream carries the runtime's completion record.** Ollama ends
  a stream with a final line (`"done": true`, with `done_reason` and the token counts), and
  `chat()` already returns that line as `Result.raw`. The stream's `done` event now carries it as
  `raw` too. A stream that ended without it, because the connection closed or the runtime failed,
  ends with a `done` event whose `raw` is `None`, so a caller can tell a completed stream from a
  cut-short one. Sync and async streams share one line mapper.
- **`PullEvent.error`** (optional, `None` on every ordinary progress frame). Set, with
  `status == ""`, when the engine reports a failure mid-stream. `to_dict()` omits the key on
  ordinary frames, so existing progress framing is unchanged. It is unsanitized engine text,
  bounded to 2,000 characters plus a truncation ellipsis; a caller that shows it to a user owns
  safe presentation, including credentials whose recognizable shape was cut by that bound.
  A non-2xx refusal still raises `httpx.HTTPStatusError`, now with the engine's reason in its
  message when an unencoded body has one. Diagnostic read/transport failures fall back to the
  original status error and retain its request/response. The `/api/pull` request explicitly
  sends `Accept-Encoding: identity` so a cooperating engine can return a readable diagnostic.
  This request does not guarantee the response encoding: actually encoded failure bodies are
  still declined before consumption or decompression. Successful compressed streams continue
  to decode as before. At most 64 KiB of identity-encoded bytes are retained;
  transport consumption may include one crossing raw chunk, which is not appended. Length
  metadata is not trusted. Failure-body reads still have no read-time bound; successful
  streaming and its pre-existing unbounded NDJSON line buffer are unchanged.

## v1.6.2 (2026-07-06)

### Changed

- **`parallel()` reuses the model-string parser.** `Parallel` now derives the
  provider prefix through the same `_parse_model` helper as `llm()`, replacing two
  inline copies of the split logic. `ParallelItem.provider` now always matches the
  provider actually resolved for the call (whitespace around the prefix is stripped).

## v1.6.1 (2026-07-04)

### Fixed

- **`parse_json` tolerates markdown-fenced JSON.** Structured output no longer fails
  when a model (notably Anthropic) wraps its JSON reply in markdown code fences.

## v1.6.0 (2026-07-04)

### Added

- **`parallel()` cooperative cancellation.** Pass a `threading.Event` as
  `cancel_event` (to the constructor or per call). Once set, no new model call
  starts — pending items return `cancelled=True` with an explanatory `error` — and
  judge synthesis is skipped. An in-flight provider request is not aborted mid-HTTP.

### Fixed

- **Anthropic: omit sampling parameters for models that reject them**, instead of
  failing the request.

## v1.5.0 (2026-06-22)

### Added — OpenAI Responses image tool, image editing, image stream events

- **OpenAI Responses API hosted image-generation tool.** A text model (e.g.
  `gpt-5.5`) can now generate real image bytes inline. OpenAI-shaped providers route
  to `/responses` automatically whenever a call carries an `image_generation` config
  (`ChatRequest.image_generation` or an `ImageEditRequest`); plain text/function-tool
  chat stays on `/chat/completions` — fully backward compatible. See
  `docs/concepts/image-generation.md`.
  - New `ImageGenerationOptions` (size/quality/output_format/background/
    output_compression/partial_images/action/force) maps onto the tool object;
    `force` sets `tool_choice` so the model must call the tool.
  - `image_generation_call` outputs are decoded exactly once into `GeneratedImage`
    bytes; text + image outputs in one response are both captured.
- **First-class image editing.** `Model.edit_image(image, instruction, …)` /
  `AsyncModel.edit_image` (+ `Provider.edit_image`/`aedit_image`, `ImageEditRequest`,
  `ImageInput`). Sends the source as an `input_image` and forces the image tool;
  operates on the supplied bytes (durable — survives provider state expiry). Supports
  multiple source images and an optional `previous_response_id` optimization.
- **Normalized image stream events.** `StreamEvent` gains `image_started`,
  `image_partial` (transient base64 preview), and `image_completed` (final
  `GeneratedImage`), surfaced from the Responses SSE stream.
- **Expanded `GeneratedImage`.** Adds `width`/`height`, `provider`/`model`,
  `operation`, `provider_response_id`/`provider_call_id`, `revised_prompt`,
  `source_ids`, `output_index`, `metadata`, and `suggested_extension`. MIME is
  sniffed from the bytes; `content.image_dimensions()` reads header dimensions.
- **Capabilities.** `ProviderCapabilities` adds `image_edit`, `hosted_image_tool`,
  `image_partial_streaming`, and an `image_in` alias; `describe_provider()` reports
  them. The `oai` OpenAI-compatible provider does **not** advertise the hosted image
  tool.

### Compatibility

- Existing `/chat/completions` text/streaming/vision and `/images/generations`
  behaviour is unchanged. New public symbols: `ImageGenerationOptions`, `ImageInput`,
  `ImageEditRequest`.

## v1.4.0 (2026-06-18)

### Added — Local hardware awareness & model recommendations

- **`slimx.local` subpackage (opt-in, stdlib-only, no new dependencies).** A small,
  inspectable layer for local-first GPU/CPU awareness, importable independently of
  provider code. Importing `slimx` does not import it, and it adds nothing beyond the
  existing `httpx` dependency (heavy probes shell out lazily).
  - `hardware.detect()` returns a normalized `HardwareProfile` — OS/arch, CPU RAM, GPUs
    (vendor, name, VRAM total/free, driver), Docker-GPU availability, and a recommended
    runtime. Probes `nvidia-smi`, `rocm-smi`, and Apple Silicon; best-effort and never
    raises (a missing tool yields an empty result).
  - `engines/` defines an `InferenceEngine` abstraction with an `OllamaEngine` that
    reports installed/reachable status, lists local models, and exposes per-model runtime
    placement — fully on GPU, split, or CPU-only — from Ollama's `/api/ps` (`size` vs
    `size_vram`). It can also stream `/api/pull` progress.
  - `catalog.py` (bundled `data/local_models.json`) plus `recommend()` bucket local models
    into `recommended` / `possible` / `not_recommended` for a task, scored on **free** VRAM
    (with a rough KV-cache estimate and a CPU-offload fallback), each with a plain-English
    `why`, `estimated_speed`, and `risk`.
- **CLI.** `slimx doctor --hardware [--json]` adds a local CPU/GPU snapshot and recommended
  runtime; new `slimx models recommend [--task T] [--json]` and `slimx models local [--json]`.
  The existing `slimx models <provider>` behaviour is unchanged.

## v1.3.0 (2026-06-05)

### Added — Multimodal (input + image output)

- **Content parts.** Messages can now carry non-text `parts` alongside `content`.
  New `image()`, `document()`, and `audio()` helpers build parts from a path,
  bytes, file-like object, `data:` URI, or `http(s)://` URL (remote URLs are
  passed through, not downloaded, unless `fetch=True`). MIME type is inferred
  from extension or magic bytes. `Message.user(...)` accepts `images=` /
  `documents=` / `audio=` / `parts=`, and `Message` gains `parts`,
  `content_parts()`, and `is_multimodal()`.
- **All four providers serialize natively** (sync + async, shared mapping):
  OpenAI/`oai` (`image_url` / `file` / `input_audio`), Anthropic (`image` /
  `document` blocks, base64 or URL source), Google (`inlineData` / `fileData`),
  Ollama (message-level `images[]` base64 array).
- **Image-generation output.** New `ImageRequest` and `Model.generate_image()` /
  `inspect_image()` (sync + async). OpenAI is wired to the Images endpoint
  (`/images/generations`); Gemini routes through `generateContent`. Results land
  on `Result.images: list[GeneratedImage]`, and Gemini inline image parts are
  parsed there during ordinary calls too. `oai` truthfully declares
  `image_out=False` (compatible servers rarely expose the endpoint).
- **Truthful capabilities.** `ProviderCapabilities` gains `vision`, `documents`,
  `audio_in`, `image_out`. Sending an undeclared modality raises the new
  `UnsupportedModalityError` (a non-transient `ProviderError`) instead of
  silently dropping media.
- **Inspect/record stay readable.** `inspect().pretty()` and `CallRecord` elide
  large base64 blobs to a short placeholder; the request actually sent keeps the
  real bytes.
- **Contract + conformance.** Provider Contract clause 8 (multimodal) added;
  conformance suite's `check_modalities` enforces both directions across every
  built-in provider, sync and async.
- High-level API threads `images=` / `documents=` / `audio=` / `parts=` through
  `__call__`, `stream`, `json`, and `inspect` (and the async mirrors).

Capability matrix: OpenAI — vision, documents, audio_in, image_out; `oai` —
vision, documents, audio_in; Anthropic — vision, documents; Google — vision,
documents, audio_in, image_out; Ollama — vision (vision-capable models).

### Improved (code-review follow-ups)

- **Multi-turn input.** `Model`/`AsyncModel` `__call__`, `stream`, `json`, and
  `inspect` now accept `str | Sequence[Message]`, so conversation history no longer
  requires dropping to the low-level `ChatRequest` API.
- **Single source of truth for env config.** `from_env(**overrides)` now reads each
  provider's env vars (added to Google and `oai`), and the `providers/_defaults.py`
  factories simply delegate to it — removing the duplicated env handling the factories
  previously carried.

Note: as with tools, actual behavior depends on the chosen model being
multimodal (e.g. `gpt-4o`, `gemini-2.5-flash`, `llava`).

## v1.2.0 (2026-06-04)

### Added — Ollama provider
- **Tool calling** (sync + async): tool definitions are sent to `/api/chat`, returned
  `message.tool_calls` are parsed into `ToolCall`s (streamed too), and the auto-tool-loop
  messages are translated to Ollama's shape (`{"function": {...}}` tool calls and
  `{"role": "tool", "tool_name": …}` results). `capabilities.tools` is now `True`.
- **Structured output**: `.json(...)` now maps to Ollama's native `format: "json"`;
  `capabilities.structured_output` is `True`.
- Shared request/response mapping factored into `ollama.py` and reused by the async
  provider (no sync/async drift). Tool-call support also surfaces in streaming.

Note: actual tool/JSON behavior depends on the pulled model (e.g. `llama3.2`, `qwen2.5`).

## v1.1.0 (2026-06-04)

### Added — Anthropic provider
- **Native token streaming** (sync + async): real Server-Sent-Events parsing of the
  Messages API — incremental `text_delta`s and streamed `tool_use` calls (reassembled
  from `input_json_delta` fragments) — replacing the previous single-shot wrapper.
  `capabilities.streaming` / `async_streaming` are now `True`.
- **`extra` passthrough**: Anthropic-specific request fields (`top_p`, `stop_sequences`,
  `tool_choice`, `metadata`, prompt caching, beta fields, …) flow through
  `ChatRequest.extra`.
- **Model discovery**: `AnthropicProvider.list_models()` (via `/v1/models`), so
  `slimx models anthropic` / `slimx doctor` work for Anthropic.
- Request inspection reflects the stream flag for Anthropic.

## v1.0.0 (2026-06-04)

First stable release. The public API and the Provider Contract are now covered by
semantic versioning — breaking changes will only land in a new major version.

### Changed
- Marked **Production/Stable** and committed to semver for the public surface (top-level
  exports + `slimx.low` + the conformance-tested Provider Contract).
- Shipped a PEP 561 `py.typed` marker so downstream type checkers see SlimX's types.

The 0.7–0.11 line built up to this: bug-fixed core, Anthropic tools, provider conformance
suite + capability introspection, the Gemini `thoughtSignature` fix, parallel/ensemble
execution (all/race/compare/judge), full inspectability (inspect mode, trace hooks,
reproducible call records), the `slimx` CLI + model discovery, and structured-output
repair. See the entries below for details.

## v0.11.0 (2026-06-04)

### Added
- **Structured-output repair:** `.json(prompt, schema=..., repair=N)` re-prompts the
  model with the parse/validation error and asks it to fix its output, up to `N` times.
  `repair=0` (default) keeps the existing fail-fast behavior. No new dependency.
- **Parallel `compare` and `judge` modes:**
  - `parallel(models, mode="compare")` returns a readable side-by-side of every answer in
    `text`.
  - `parallel(models, mode="judge", judge="provider:model")` runs the candidates, then a
    judge model picks or synthesizes the best answer (`text`/`winner`). The candidates are
    always preserved in `results` (also `ParallelResult.candidates`).

## v0.10.0 (2026-06-04)

### Added — CLI & model discovery
- **`slimx` command-line tool** (no extra dependencies):
  - `slimx doctor [provider] [--probe]` — report which keys/base URLs are configured,
    probe local servers (ollama, oai) and list their models; `--probe` also checks cloud
    providers. The fast answer to "why isn't my model working?".
  - `slimx models <provider>` — list the models a provider/server exposes.
  - `slimx providers` — registered providers with capabilities.
  - `slimx version`.
- **Model discovery in code:** `list_models(provider, **kwargs)` (top-level), backed by
  `Provider.list_models()` — implemented for `openai`/`oai` (`/models`) and `ollama`
  (`/api/tags`). `describe_provider` is now exported at the top level too.

## v0.9.0 (2026-06-04)

### Added — inspectability
- **Inspect mode (dry-run):** `Model.inspect(prompt, stream=False)` /
  `Client.inspect(req)` return an `InspectedRequest` — the exact method, URL, headers
  (secrets redacted), and JSON payload SlimX would send, without making the call.
  `build_request()` is implemented on every provider (sync + async).
- **Trace hooks:** `Client(provider, hooks=...)` and `llm(model, hooks=...)` accept
  `before_call` / `after_call` callbacks for bring-your-own observability. `after_call`
  receives the trace on success or `{ok: False, error}` on failure; a hook that raises is
  swallowed and never breaks the call.
- **Reproducible call records:** `Result.to_record()` builds a `CallRecord`
  (request snapshot, response, usage, trace, SlimX version) with `.save(path)` /
  `CallRecord.load(path)`. The Client now attaches a request snapshot to every `Result`
  as `result.request`.
- New public exports: `InspectedRequest`, `CallRecord`.

## v0.8.0 (2026-06-03)

### Added
- **Parallel (ensemble) execution**: `parallel(models, mode="all" | "race")` fans one
  prompt out to multiple models concurrently and returns an inspectable
  `ParallelResult` (`results`, `errors`, `winner`, `text`, `trace`). `all` returns
  every result; `race` returns the first success and abandons the rest. Failures are
  surfaced in `errors` (never swallowed) and each result keeps its raw provider
  response. Tools/streaming/judge modes are intentionally out of scope for v1.
  Exposed at the top level: `parallel`, `Parallel`, `ParallelResult`, `ParallelItem`.
- `RELEASING.md`: a repeatable, tag-based release checklist.
- Architecture overview (`ARCHITECTURE.md` + `docs/concepts/architecture.md`) with
  mermaid diagrams; mkdocs now renders mermaid via `pymdownx.superfences`.

## v0.7.2 (2026-06-03)

### Fixed
- **Gemini tool calling (3.x):** the Google provider now captures the
  `thoughtSignature` that Gemini attaches to function-call parts and replays it on
  the next turn. Previously the auto tool loop dropped it, so multi-step tool calls
  against `gemini-3.x` failed with `400 ... Function call is missing a
  thought_signature`. Carried generically through a new `ToolCall.extra` field, so
  it round-trips through the Client tool loop and is only ever sent back to the
  originating provider.

## v0.7.1 (2026-06-03)

### Added
- **Provider conformance suite** (`tests/conformance/`): a reusable set of
  contract checks plus a reference `FakeConformantProvider`, run against every
  built-in provider fully offline via `httpx.MockTransport` (sync + async). This
  is the mechanism that guarantees every provider behaves identically; third-party
  plugins can reuse the same checks to claim conformance.
- **Capability introspection**: `slimx.providers.describe_provider(name,
  async_mode=False)` reports a provider's declared capabilities with no API key
  or running server required; `Model.capabilities` / `AsyncModel.capabilities`
  expose the selected provider's `ProviderCapabilities`.
- Provider documentation: a full `concepts/providers.md` (native vs
  OpenAI-compatible), a new `concepts/openai-compatible.md` (vLLM, llama.cpp,
  LM Studio, Ollama `/v1` recipes + troubleshooting), and runnable
  `examples/oai_{vllm,llamacpp,lmstudio,ollama_v1}.py`.

### Changed
- Corrected the provider-capabilities docs to reflect Anthropic tool support and
  its streaming wrapper. Test suite 57 -> 74.

## v0.7.0 (2026-06-03)

### Fixed
- `schema_for()` now resolves string annotations (PEP 563 / `from __future__ import
  annotations`); previously every field on such dataclasses collapsed to `"string"`,
  corrupting `.json(schema=...)` prompts.
- OpenAI/OAI streaming tool calls are reassembled by `index` instead of `id`, so a
  single streamed call is no longer fragmented into multiple broken calls.
- Sync streaming error paths (OpenAI, Google) now read the response body before
  raising, instead of raising `httpx.ResponseNotRead` and masking the real error.
- `retry()` only retries *transient* failures (rate limits, timeouts, transport
  errors); auth/schema/tool errors now fail fast. Sync and async share one policy.
- `Optional` / `X | None` (PEP 604) fields are correctly treated as nullable.
- NDJSON parsing skips malformed lines instead of aborting the whole Ollama stream.

### Added
- Anthropic tool/function calling: tool definitions, `tool_use` parsing, and
  auto-tool-loop message mapping (sync + async). `capabilities.tools` is now `True`.
- `coerce_dataclass()` recurses into nested dataclasses and `List`/`Dict` fields and
  applies best-effort scalar coercion (e.g. `"3"` -> `3`).
- Shared `providers/_openai_shape.py` so the sync and async OpenAI providers can't drift.

### Changed
- Removed the dead `slimx.low.providers` compatibility shim.
- Expanded the test suite (30 -> 57 tests) covering all of the above.

## v0.4.0 (2026-01-03)

- Multi-provider support (OpenAI, Anthropic, Ollama)
- Provider registry + plugin loading via entry points
- Sync + async clients and streaming
- Tool calling + optional auto tool loop (sync + async)
- Structured JSON output parsing (dataclasses)
- MkDocs docs scaffold + GitHub Actions CI/docs/publish

## v0.5.0 (2026-06-03)

- Added built-in Google Gemini provider support.
- Added synchronous and asynchronous Google provider implementations.
- Added Google Gemini streaming support.
- Added Google Gemini structured JSON output mapping.
- Added Google Gemini tool/function-call mapping.
- Added Google provider tests with fake HTTP clients.
- Added Google Gemini quickstart example.
- Updated provider documentation to include Google Gemini.

## v0.5.1 (2026-06-03)

- Fix Ollama provider code–read Ollama error before raising. 


## v0.6.0

- Added `oai:` provider for OpenAI-compatible `/v1/chat/completions` servers.
- Added sync and async OAI provider wrappers.
- Added OAI provider registration through the built-in provider registry.
- Added OAI tests for registration, environment variables, provider kwargs, and Chat Completions payloads.
- Added OAI quickstart example.
- Updated README with native vs OpenAI-compatible provider guidance.

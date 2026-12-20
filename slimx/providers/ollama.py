# slimx/providers/ollama.py

import json
import os
import re

from ._cancellation import CancelSignal, cancellable_client

import httpx
from typing import Any, Dict, Iterable, List, Optional, Sequence

from ..content import ImagePart, TextPart, guard_modalities, to_base64
from ..errors import ProviderError, ProviderResponseError, ProviderTimeoutError, RequestCancelled
from ..messages import Message
from ..tooling import ToolSpec
from ..types import InspectedRequest, Result, StreamEvent, ToolCall, Usage
from ..utils.ndjson import NDJSONDecodeError, iter_ndjson
from ._stream_progress import take_private_activity
from .base import Provider, ProviderCapabilities
from .options import OLLAMA_OPTIONS


class OllamaProvider(Provider):
    name = "ollama"
    capabilities = ProviderCapabilities(
        tools=True,
        structured_output=True,
        streaming=True,
        vision=True,
    )

    def __init__(self, base_url: str = "http://localhost:11434"):
        self.base_url = base_url.rstrip("/")

    @classmethod
    def from_env(cls, **overrides):
        """Build from env (`OLLAMA_BASE_URL`); kwargs win. Single source of truth
        for Ollama env configuration; the factory delegates here."""
        base_url = overrides.get("base_url") or os.environ.get(
            "OLLAMA_BASE_URL", "http://localhost:11434"
        )
        return cls(base_url=base_url)

    def list_models(self, *, timeout: Optional[float] = None) -> list:
        url = f"{self.base_url}/api/tags"
        with httpx.Client(timeout=_timeout(timeout)) as client:
            response = client.get(url)
        if response.status_code >= 400:
            raise ProviderError(f"Ollama error {response.status_code}: {_read_response_text(response)}")
        data = response.json()
        return [m.get("name") for m in (data.get("models") or []) if m.get("name")]

    def build_request(self, req, *, tools: Sequence[ToolSpec] = (), stream: bool = False):
        return InspectedRequest(
            provider=self.name,
            method="POST",
            url=f"{self.base_url}/api/chat",
            headers={"Content-Type": "application/json"},
            payload=_payload(req, stream=stream, tools=tools),
        )

    def chat(self, req, *, tools: Sequence[ToolSpec] = (), timeout=None):
        payload = _payload(req, stream=True, tools=tools)
        url = f"{self.base_url}/api/chat"
        signal = CancelSignal(url)
        text_parts: List[str] = []
        raw_tool_calls: List[Dict[str, Any]] = []
        data: Dict[str, Any] = {}
        thinking_observed = False

        try:
            with cancellable_client(req, httpx.Client(timeout=_timeout(timeout)), cancel_signal=signal) as client:
                with client.stream("POST", url, json=payload) as response:
                    if response.status_code != 200:
                        body = _read_response_text(response)
                        raise _http_error(signal, response.status_code, body)

                    for obj in iter_ndjson(response.iter_bytes(), strict=True):
                        _validate_response_frame(obj)
                        if obj.get("error"):
                            _check_cancel_reply(signal, obj)
                            raise _response_failure(obj, text_parts, raw_tool_calls)
                        progress = _take_progress(obj)
                        if progress is not None and progress.type == "thinking_delta":
                            thinking_observed = True
                        data = obj
                        message = obj.get("message") or {}
                        chunk = message.get("content") or ""
                        if chunk:
                            text_parts.append(chunk)
                        raw_tool_calls.extend(message.get("tool_calls") or [])

                        if obj.get("done") is True:
                            break

        except RequestCancelled as exc:
            exc.partial_result = Result(text="".join(text_parts), raw=data, usage=Usage(
                prompt_tokens=data.get("prompt_eval_count"), completion_tokens=data.get("eval_count")))
            raise

        except NDJSONDecodeError as exc:
            raise _response_failure(data, text_parts, raw_tool_calls) from exc

        except httpx.TimeoutException as e:
            raise ProviderTimeoutError(_timeout_message(req.model, url, streaming=False)) from e

        if data.get("done") is not True and (event := getattr(req, "cancel_event", None)) is not None and event.is_set():
            exc = RequestCancelled()
            exc.partial_result = Result(text="".join(text_parts), raw=data)
            raise exc
        return _blocking_result(data, text_parts, raw_tool_calls, thinking_observed=thinking_observed)

    def stream(
        self,
        req,
        *,
        tools: Sequence[ToolSpec] = (),
        timeout=None,
    ) -> Iterable[StreamEvent]:
        payload = _payload(req, stream=True, tools=tools)
        url = f"{self.base_url}/api/chat"
        signal = CancelSignal(url)
        completion: Optional[Dict[str, Any]] = None

        try:
            with cancellable_client(req, httpx.Client(timeout=_timeout(timeout)), cancel_signal=signal) as client:
                with client.stream("POST", url, json=payload) as response:
                    if response.status_code != 200:
                        body = _read_response_text(response)
                        raise _http_error(signal, response.status_code, body)

                    for obj in iter_ndjson(response.iter_bytes(), strict=True):
                        _validate_response_frame(obj)
                        if obj.get("error"):
                            _check_cancel_reply(signal, obj)
                            raise _response_failure(obj)
                        yield from _stream_events(obj)
                        if obj.get("done") is True:
                            completion = obj
                            break

        except NDJSONDecodeError as exc:
            raise _response_failure({}) from exc

        except httpx.TimeoutException as e:
            raise ProviderTimeoutError(_timeout_message(req.model, url, streaming=True)) from e

        if completion is None and (event := getattr(req, "cancel_event", None)) is not None and event.is_set():
            raise RequestCancelled()
        if completion is None:
            raise _response_failure({})
        yield StreamEvent.done(raw=completion)


# --------------------------------------------------------------------------
# Shared request/response mapping (also used by the async provider).
# --------------------------------------------------------------------------

def _blocking_result(
    raw: Dict[str, Any], text: Sequence[str], calls: Sequence[Dict[str, Any]], *, thinking_observed: bool,
) -> Result:
    if raw.get("done") is not True:
        raise _response_failure(raw, text, calls)
    reason = raw.get("done_reason")
    return Result(
        text="".join(text),
        raw=raw,
        trace={"thinking_observed": True} if thinking_observed else {},
        usage=Usage(prompt_tokens=raw.get("prompt_eval_count"), completion_tokens=raw.get("eval_count")),
        tool_calls=_parse_tool_calls(calls),
        finish_reason=reason if reason in ("stop", "length") else None,
    )


def _take_progress(obj: Dict[str, Any]) -> Optional[StreamEvent]:
    """Consume only Ollama's native display channel. Do not retain it in raw frames."""
    message = obj.get("message") or {}
    thinking = message.pop("thinking", None)
    private_activity = take_private_activity(message)
    if isinstance(thinking, str) and thinking:
        return StreamEvent.thinking_delta(thinking)
    if private_activity:
        return StreamEvent.activity()
    return None


def _stream_events(obj: Dict[str, Any]) -> List[StreamEvent]:
    """The stream events one line of Ollama's ``/api/chat`` stream maps to.

    Ollama reports a failure that happens after the response has started as a line of its own,
    ``{"error": "..."}``, raises ProviderResponseError. Its final line (``"done": true``,
    with ``done_reason`` and the token counts) is the runtime's completion record. Only a
    completed stream yields ``done``; missing completion raises with termination unconfirmed.
    """
    message = obj.get("message") or {}
    events: List[StreamEvent] = []
    progress = _take_progress(obj)
    if progress is not None:
        events.append(progress)
    if obj.get("done") is True and (obj.get("prompt_eval_count") is not None or obj.get("eval_count") is not None):
        events.append(StreamEvent.usage_update(Usage(
            prompt_tokens=obj.get("prompt_eval_count"), completion_tokens=obj.get("eval_count")
        ), complete=True))
    chunk = message.get("content") or ""
    if chunk:
        events.append(StreamEvent.text_delta(chunk, raw=obj))
    for call in _parse_tool_calls(message.get("tool_calls") or []):
        events.append(StreamEvent.tool(call, raw=obj))
    return events


def _check_cancel_reply(signal, obj, status=200):
    # Ollama's scheduler reports 499. During inference its runner reports a Go
    # context error via HTTP 500 or an NDJSON error frame after headers.
    if not signal.sent or not isinstance(obj, dict) or set(obj) != {"error"}:
        return
    error = obj["error"]
    if (status == 499 and error == "request canceled") or (
        status in (200, 500) and isinstance(error, str) and re.fullmatch(
            r'(?:error reading llama-server (?:chat )?response: |'
            r'Post "http://127\.0\.0\.1:[0-9]{1,5}/(?:completion|v1/chat/completions)": )?context canceled',
            error,
        )
    ):
        raise RequestCancelled(termination_confirmed=True)


def _http_error(signal, status, body):
    if status in (499, 500) and len(body) <= 256:
        try:
            obj = json.loads(body)
        except ValueError:
            pass
        else:
            _check_cancel_reply(signal, obj, status)
    return ProviderError(f"Ollama error {status}: {body}")


def _read_response_text(response: httpx.Response) -> str:
    try:
        return response.read().decode("utf-8", errors="replace")
    except Exception:
        return ""


def _timeout(timeout: Optional[float]) -> httpx.Timeout:
    if timeout is None:
        return httpx.Timeout(None, connect=10.0)
    return httpx.Timeout(timeout, connect=min(float(timeout), 10.0))


def _timeout_message(model: str, url: str, *, streaming: bool) -> str:
    kind = "stream" if streaming else "request"
    return (
        f"Ollama {kind} timed out for model {model!r} at {url}. "
        "Try warming the model with `ollama run`, using a smaller model, "
        "reducing max_tokens/context, or increasing the SlimX timeout."
    )


def _tools_payload(tools: Sequence[ToolSpec]) -> List[Dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
            },
        }
        for t in tools
    ]


def _safe_json_loads(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except Exception:
        return value


def _ollama_user_message(message: Message) -> Dict[str, Any]:
    """Ollama carries images as a message-level ``images`` array of bare base64
    strings (no ``data:`` prefix); text stays in ``content``."""
    text_chunks: List[str] = []
    images: List[str] = []
    for p in message.content_parts():
        if isinstance(p, TextPart):
            text_chunks.append(p.text)
        elif isinstance(p, ImagePart):
            images.append(p.url if (p.url and p.data is None) else to_base64(p.data or b""))
    msg: Dict[str, Any] = {"role": "user", "content": "".join(text_chunks)}
    if images:
        msg["images"] = images
    return msg


def _validate_response_frame(obj: Dict[str, Any]) -> None:
    """Reject malformed consumed fields before they can become source or terminal evidence."""
    def invalid() -> None:
        raise NDJSONDecodeError("Invalid Ollama response frame.")

    if "error" in obj and (not isinstance(obj["error"], str) or not obj["error"].strip()):
        invalid()
    if "done" in obj and not isinstance(obj["done"], bool):
        invalid()
    for key in ("prompt_eval_count", "eval_count"):
        if key in obj and (type(obj[key]) is not int or obj[key] < 0):
            invalid()
    if "message" not in obj:
        return
    message = obj["message"]
    if not isinstance(message, dict):
        invalid()
    if "content" in message and not isinstance(message["content"], str):
        invalid()
    if "tool_calls" in message:
        calls = message["tool_calls"]
        if not isinstance(calls, list):
            invalid()
        for call in calls:
            if not isinstance(call, dict) or not isinstance(call.get("function"), dict):
                invalid()
            function = call["function"]
            if not isinstance(function.get("name"), str) or not function["name"]:
                invalid()
            if "arguments" in function and not isinstance(function["arguments"], (dict, str)):
                invalid()


def _response_failure(
    raw: Dict[str, Any], text: Sequence[str] = (), calls: Sequence[Dict[str, Any]] = (),
) -> ProviderResponseError:
    _take_progress(raw)
    reported = raw.get("error")
    return ProviderResponseError(
        f"Ollama error: {reported}" if reported else "Ollama response ended without a completion record.",
        partial_result=Result(
            text="".join(text), raw=raw, tool_calls=_parse_tool_calls(calls),
            usage=Usage(prompt_tokens=raw.get("prompt_eval_count"), completion_tokens=raw.get("eval_count")),
        ),
        termination_confirmed=bool(reported),
    )


def _messages_to_ollama(messages: Sequence[Message]) -> List[Dict[str, Any]]:
    """Convert SlimX messages to Ollama's /api/chat shape.

    Ollama tool calls use ``{"function": {"name", "arguments": <object>}}`` and tool
    results are ``{"role": "tool", "content": ..., "tool_name": ...}`` — different from
    the OpenAI-style dicts the SlimX auto-tool-loop stores, so they are translated here.
    """
    out: List[Dict[str, Any]] = []
    for m in messages:
        if m.role in ("system", "user"):
            if m.role == "user" and m.is_multimodal():
                out.append(_ollama_user_message(m))
            else:
                out.append({"role": m.role, "content": m.content})
        elif m.role == "assistant":
            msg: Dict[str, Any] = {"role": "assistant", "content": m.content or ""}
            tool_calls = []
            for tc in m.tool_calls or []:
                fn = tc.get("function") or {}
                name = fn.get("name") or tc.get("name") or ""
                raw_args = fn.get("arguments")
                if raw_args is None:
                    raw_args = tc.get("arguments") or {}
                args = _safe_json_loads(raw_args) if isinstance(raw_args, str) else raw_args
                if not isinstance(args, dict):
                    args = {}
                tool_calls.append({"function": {"name": name, "arguments": args}})
            if tool_calls:
                msg["tool_calls"] = tool_calls
            out.append(msg)
        elif m.role == "tool":
            out.append(
                {"role": "tool", "content": m.content, "tool_name": m.tool_name or m.tool_call_id or ""}
            )
        elif m.content:
            out.append({"role": "user", "content": m.content})
    return out


def _parse_tool_calls(raw: Sequence[Dict[str, Any]]) -> List[ToolCall]:
    calls: List[ToolCall] = []
    for tc in raw or []:
        fn = tc.get("function") or {}
        name = fn.get("name") or ""
        args = fn.get("arguments")
        if isinstance(args, str):
            args = _safe_json_loads(args)
        if not isinstance(args, dict):
            args = {}
        calls.append(ToolCall(id=str(tc.get("id") or name), name=str(name), arguments=args))
    return calls


def _payload(req, *, stream: bool, tools: Sequence[ToolSpec] = ()) -> Dict[str, Any]:
    guard_modalities(req.messages, OllamaProvider.capabilities, OllamaProvider.name)
    payload: Dict[str, Any] = {
        "model": req.model,
        "messages": _messages_to_ollama(req.messages),
        "stream": stream,
    }

    if tools:
        payload["tools"] = _tools_payload(tools)

    # Map SlimX JSON mode to Ollama's native structured-output `format`.
    if req.response_format == "json_object":
        payload["format"] = "json"

    options: Dict[str, Any] = {}
    if req.temperature is not None:
        options["temperature"] = req.temperature
    if req.max_tokens is not None:
        options["num_predict"] = req.max_tokens

    if req.extra:
        extra_options = req.extra.get("options")
        if isinstance(extra_options, dict):
            options.update(extra_options)
        # Explicit `format`/`keep_alive` in extra win over the JSON-mode default.
        for key in OLLAMA_OPTIONS:
            if key in req.extra:
                options[key] = req.extra[key]
        for key in ("format", "keep_alive", "truncate", "shift", "think"):
            if key in req.extra:
                payload[key] = req.extra[key]

    # Explicit common request fields win over native aliases.
    if req.temperature is not None:
        options["temperature"] = req.temperature
    if req.max_tokens is not None:
        options["num_predict"] = req.max_tokens
    if options:
        payload["options"] = options

    return payload

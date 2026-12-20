"""Shared helpers for providers that speak the OpenAI Chat Completions shape.

Both the sync and async OpenAI providers (and, by inheritance, the ``oai``
OpenAI-compatible providers) build on these helpers so request building,
response parsing, streaming tool-call accumulation, and error mapping live in
exactly one place. Keeping this logic shared is what prevents the sync and
async paths from silently drifting apart.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Sequence

from ..errors import ProviderAuthError, ProviderError, ProviderRateLimitError, ProviderResponseError
from ..tooling import ToolSpec
from ..types import GeneratedImage, Result, StreamEvent, ToolCall, Usage
from ._stream_progress import take_private_activity


def tools_payload(tools: Sequence[ToolSpec]) -> List[Dict[str, Any]]:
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


def build_payload(
    req,
    tools: Sequence[ToolSpec],
    *,
    stream: bool = False,
    caps: Any = None,
    provider: str = "openai",
) -> Dict[str, Any]:
    if caps is not None:
        from ..content import guard_modalities

        guard_modalities(req.messages, caps, provider)
    payload = req.to_dict()
    if provider == "openai" and req.max_tokens is not None:
        payload.pop("max_tokens", None)
        payload["max_completion_tokens"] = req.max_tokens
    elif provider == "oai" and "max_completion_tokens" in payload:
        # A compatible endpoint's explicit native output field is a caller choice.
        # The common allowance still wins in value; never send two competing limits.
        payload.pop("max_tokens", None)
        if req.max_tokens is not None:
            payload["max_completion_tokens"] = req.max_tokens
    if tools:
        payload["tools"] = tools_payload(tools)
    if payload.get("response_format") == "json_object":
        payload["response_format"] = {"type": "json_object"}
    if stream:
        payload["stream"] = True
    else:
        # A model may share defaults across chat and stream calls. This option is
        # only accepted by Chat Completions when streaming is requested.
        payload.pop("stream_options", None)
    return payload


def raise_for_status(status_code: int, body: str, *, provider: str = "OpenAI") -> None:
    if status_code == 401:
        raise ProviderAuthError(body)
    if status_code == 429:
        raise ProviderRateLimitError(body)
    if status_code >= 400:
        raise ProviderError(f"{provider} error {status_code}: {body}")


def parse_image_response(data: Dict[str, Any]) -> Result:
    """Parse the OpenAI Images endpoint (`/images/generations`) into a Result.

    Each item carries either inline `b64_json` bytes or a hosted `url`. Usage is
    left default (the images endpoint reports a different token shape than chat);
    the full body is preserved on `raw`.
    """
    import base64

    images: List[GeneratedImage] = []
    for item in data.get("data") or []:
        b64 = item.get("b64_json")
        url = item.get("url")
        blob: Optional[bytes] = None
        if isinstance(b64, str):
            try:
                blob = base64.b64decode(b64)
            except Exception:
                blob = None
        mime = item.get("output_format")
        mime = f"image/{mime}" if isinstance(mime, str) else "image/png"
        images.append(
            GeneratedImage(mime_type=mime, data=blob, url=url if blob is None else None)
        )
    return Result(text="", raw=data, images=images)


def parse_chat_response(data: Dict[str, Any]) -> Result:
    choice = data["choices"][0]
    msg = choice["message"]
    content = msg.get("content")
    text = content if isinstance(content, str) else ""
    if isinstance(content, list):
        parts = []
        for part in content:
            if not isinstance(part, dict):
                break
            if part.get("type") in {"reasoning", "thinking", "refusal"}:
                continue
            if part.get("type") not in {"text", "output_text"} or not isinstance(part.get("text"), str):
                break
            parts.append(part["text"])
        else:
            text = "".join(parts)
    tool_calls: List[ToolCall] = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        args = fn.get("arguments") or "{}"
        try:
            args_obj = json.loads(args) if isinstance(args, str) else args
        except Exception:
            args_obj = {}
        tool_calls.append(ToolCall(id=tc.get("id", ""), name=fn.get("name", ""), arguments=args_obj))
    usage = Usage.from_openai(data.get("usage") or {})
    reason = choice.get("finish_reason")
    known_reasons = ("stop", "length", "tool_calls", "function_call", "content_filter", "insufficient_system_resource")
    return Result(text=text, raw=data, usage=usage, tool_calls=tool_calls,
                  finish_reason=reason if reason in known_reasons else None)


class StreamToolAccumulator:
    """Reassembles streamed OpenAI tool-call deltas.

    OpenAI streams the ``id`` and ``name`` of a tool call only in its first
    delta; every delta carries ``index``. Accumulating by ``index`` (not by
    ``id``) is what keeps a single call's argument fragments together.
    """

    def __init__(self) -> None:
        self._slots: Dict[Any, Dict[str, Any]] = {}

    def add(self, delta_tool_calls: Optional[Sequence[Dict[str, Any]]]) -> None:
        for tc in delta_tool_calls or []:
            index = tc.get("index", 0)
            fn = tc.get("function") or {}
            slot = self._slots.setdefault(index, {"id": None, "name": None, "args": ""})
            if tc.get("id"):
                slot["id"] = tc["id"]
            if fn.get("name"):
                slot["name"] = fn["name"]
            if fn.get("arguments"):
                slot["args"] += fn["arguments"]

    def events(self) -> List[StreamEvent]:
        out: List[StreamEvent] = []
        for index, slot in self._slots.items():
            try:
                args_obj = json.loads(slot["args"] or "{}")
            except Exception:
                args_obj = {}
            out.append(
                StreamEvent.tool(
                    ToolCall(
                        id=slot["id"] or str(index),
                        name=slot["name"] or "",
                        arguments=args_obj,
                    ),
                    raw=slot,
                )
            )
        return out


class ChatStreamState:
    """Shared OpenAI/oai stream accounting; only [DONE] confirms completion.

    Completion and aggregate usage are separate provider frames. Keep them intact
    in the done envelope rather than manufacturing a provider response from them.
    """

    def __init__(self) -> None:
        self.tools = StreamToolAccumulator()
        self.text: List[str] = []
        self.usage: Optional[Usage] = None
        self.usage_chunk: Optional[Dict[str, Any]] = None
        self.completions: Dict[int, Dict[str, Any]] = {}
        self.last_chunk: Optional[Dict[str, Any]] = None

    def partial_result(self) -> Result:
        return Result(text="".join(self.text), raw=self.last_chunk, usage=self.usage or Usage())

    def failure(self) -> ProviderResponseError:
        return ProviderResponseError(
            "Chat Completions stream ended without a valid [DONE] completion record",
            partial_result=self.partial_result(), termination_confirmed=False,
        )

    def _validate_delta(self, delta: Any) -> None:
        if delta is None:
            return
        if not isinstance(delta, dict):
            raise self.failure()
        content = delta.get("content")
        if content is not None and not isinstance(content, str):
            raise self.failure()
        calls = delta.get("tool_calls")
        if calls is None:
            return
        if not isinstance(calls, list):
            raise self.failure()
        for call in calls:
            if not isinstance(call, dict):
                raise self.failure()
            index = call.get("index", 0)
            if type(index) is not int or index < 0:
                raise self.failure()
            if call.get("id") is not None and not isinstance(call["id"], str):
                raise self.failure()
            function = call.get("function")
            if function is None:
                continue
            if not isinstance(function, dict):
                raise self.failure()
            for key in ("name", "arguments"):
                if function.get(key) is not None and not isinstance(function[key], str):
                    raise self.failure()

    def feed(self, obj: Any) -> List[StreamEvent]:
        if not isinstance(obj, dict):
            raise self.failure()
        # A compatible server may send private reasoning alongside an answer or finish.
        # Strip it before retaining even a partial frame. Never interpret answer text.
        activity = False
        choices = obj.get("choices")
        if isinstance(choices, list):
            for choice in choices:
                delta = choice.get("delta") if isinstance(choice, dict) else None
                if isinstance(delta, dict) and take_private_activity(delta):
                    activity = True
        self.last_chunk = obj
        if obj.get("error"):
            # An error-shaped data frame alone is not aggregate termination
            # evidence, and must never be silently discarded as successful EOF.
            raise self.failure()
        if choices is not None and (not isinstance(choices, list)
                                    or any(not isinstance(choice, dict) for choice in choices)):
            raise self.failure()
        if choices:
            for choice in choices:
                self._validate_delta(choice.get("delta"))
            self.usage_chunk = None
            for choice in choices:
                index = choice.get("index", 0)
                if type(index) is int and index >= 0:
                    reason = choice.get("finish_reason")
                    if isinstance(reason, str) and reason:
                        self.completions[index] = obj
                    else:
                        self.completions.pop(index, None)
        events: List[StreamEvent] = [StreamEvent.activity()] if activity else []
        if isinstance(obj.get("usage"), dict):
            self.usage = Usage.from_openai(obj["usage"])
            self.usage_chunk = obj if choices == [] else None
            events.append(StreamEvent.usage_update(self.usage))
        event = text_delta_from_chunk(obj, self.tools)
        if event is not None:
            self.text.append(event.text or "")
            events.append(event)
        return events

    def finish(self) -> List[StreamEvent]:
        """Called only after receiving the stream's explicit [DONE] marker."""
        events: List[StreamEvent] = []
        if self.usage is not None and self.usage_chunk is not None:
            events.append(StreamEvent.usage_update(self.usage, complete=True))
        events.extend(self.tools.events())
        chunks: List[Dict[str, Any]] = []
        for chunk in self.completions.values():
            if chunk not in chunks:
                chunks.append(chunk)
        events.append(StreamEvent.done(raw={
            "done": True, "completion_chunks": chunks, "usage_chunk": self.usage_chunk,
        }))
        return events


def text_delta_from_chunk(obj: Dict[str, Any], acc: StreamToolAccumulator) -> Optional[StreamEvent]:
    """Process one decoded SSE chunk.

    Feeds any tool-call deltas into ``acc`` and returns a text-delta event when
    the chunk carried content, otherwise ``None``.
    """
    delta = (obj.get("choices") or [{}])[0].get("delta", {}) or {}
    acc.add(delta.get("tool_calls"))
    content = delta.get("content")
    if content:
        return StreamEvent.text_delta(content, raw=obj)
    return None

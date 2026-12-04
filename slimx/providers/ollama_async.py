# slimx/providers/ollama_async.py

import os

from ._cancellation import cancellable_async_client

import httpx
from typing import Any, Dict, List, Optional, Sequence

from ..errors import ProviderError, RequestCancelled
from ..tooling import ToolSpec
from ..types import InspectedRequest, Result, StreamEvent, Usage
from ..utils.ndjson import NDJSONDecodeError, aiter_ndjson
from .base import Provider, ProviderCapabilities
from .ollama import _validate_response_frame, _response_failure, _parse_tool_calls, _payload, _stream_events, _timeout, _timeout_message


class OllamaAsyncProvider(Provider):
    name = "ollama"
    capabilities = ProviderCapabilities(
        tools=True,
        structured_output=True,
        streaming=True,
        async_chat=True,
        async_streaming=True,
        vision=True,
    )

    def __init__(self, base_url: str = "http://localhost:11434"):
        self.base_url = base_url.rstrip("/")

    @classmethod
    def from_env(cls, **overrides):
        """Build from env (`OLLAMA_BASE_URL`); kwargs win."""
        base_url = overrides.get("base_url") or os.environ.get(
            "OLLAMA_BASE_URL", "http://localhost:11434"
        )
        return cls(base_url=base_url)

    def chat(self, req, *, tools: Sequence[ToolSpec] = (), timeout=None):
        raise NotImplementedError

    def stream(self, req, *, tools: Sequence[ToolSpec] = (), timeout=None):
        raise NotImplementedError

    def build_request(self, req, *, tools: Sequence[ToolSpec] = (), stream: bool = False):
        return InspectedRequest(
            provider=self.name,
            method="POST",
            url=f"{self.base_url}/api/chat",
            headers={"Content-Type": "application/json"},
            payload=_payload(req, stream=stream, tools=tools),
        )

    async def achat(self, req, *, tools: Sequence[ToolSpec] = (), timeout=None):
        payload = _payload(req, stream=True, tools=tools)
        url = f"{self.base_url}/api/chat"
        text_parts: List[str] = []
        raw_tool_calls: List[Dict[str, Any]] = []
        data: Dict[str, Any] = {}

        try:
            async with cancellable_async_client(req, httpx.AsyncClient(timeout=_timeout(timeout))) as client:
                async with client.stream("POST", url, json=payload) as response:
                    if response.status_code >= 400:
                        body = await _aread_response_text(response)
                        raise ProviderError(f"Ollama error {response.status_code}: {body}")

                    async for obj in aiter_ndjson(response.aiter_bytes(), strict=True):
                        _validate_response_frame(obj)
                        if obj.get("error"):
                            raise _response_failure(obj, text_parts, raw_tool_calls)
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
            raise ProviderError(_timeout_message(req.model, url, streaming=False)) from e

        if data.get("done") is not True and (event := getattr(req, "cancel_event", None)) is not None and event.is_set():
            exc = RequestCancelled()
            exc.partial_result = Result(text="".join(text_parts), raw=data)
            raise exc
        usage = Usage(
            prompt_tokens=data.get("prompt_eval_count"),
            completion_tokens=data.get("eval_count"),
        )
        if data.get("done") is not True:
            raise _response_failure(data, text_parts, raw_tool_calls)
        return Result(
            text="".join(text_parts),
            raw=data,
            usage=usage,
            tool_calls=_parse_tool_calls(raw_tool_calls),
        )

    async def astream(self, req, *, tools: Sequence[ToolSpec] = (), timeout=None):
        payload = _payload(req, stream=True, tools=tools)
        url = f"{self.base_url}/api/chat"
        completion: Optional[Dict[str, Any]] = None

        try:
            async with cancellable_async_client(req, httpx.AsyncClient(timeout=_timeout(timeout))) as client:
                async with client.stream("POST", url, json=payload) as response:
                    if response.status_code >= 400:
                        body = await _aread_response_text(response)
                        raise ProviderError(f"Ollama error {response.status_code}: {body}")

                    async for obj in aiter_ndjson(response.aiter_bytes(), strict=True):
                        _validate_response_frame(obj)
                        if obj.get("error"):
                            raise _response_failure(obj)
                        for event in _stream_events(obj):
                            yield event
                        if obj.get("done") is True:
                            completion = obj
                            break

        except NDJSONDecodeError as exc:
            raise _response_failure({}) from exc

        except httpx.TimeoutException as e:
            raise ProviderError(_timeout_message(req.model, url, streaming=True)) from e

        if completion is None and (event := getattr(req, "cancel_event", None)) is not None and event.is_set():
            raise RequestCancelled()
        if completion is None:
            raise _response_failure({})
        if completion.get("prompt_eval_count") is not None or completion.get("eval_count") is not None:
            yield StreamEvent.usage_update(Usage(prompt_tokens=completion.get("prompt_eval_count"), completion_tokens=completion.get("eval_count")), complete=True)
        yield StreamEvent.done(raw=completion)


async def _aread_response_text(response: httpx.Response) -> str:
    try:
        return (await response.aread()).decode("utf-8", errors="replace")
    except Exception:
        return ""

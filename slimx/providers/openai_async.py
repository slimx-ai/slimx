import json
import os
from typing import Dict, Optional, Sequence

from ._cancellation import check_stream_cancelled, cancellable_async_client

import httpx

from ..errors import ProviderAuthError
from ..low.types import ImageEditRequest, ImageRequest
from ..tooling import ToolSpec
from ..types import InspectedRequest, StreamEvent, Usage, redact_headers
from ..utils.sse_async import aiter_sse_data
from ._openai_responses import (
    ResponsesStreamTranslator,
    build_edit_payload,
    build_responses_payload,
    operation_for_options,
    parse_responses_response,
)
from ._openai_shape import (
    StreamToolAccumulator,
    build_payload,
    parse_chat_response,
    parse_image_response,
    raise_for_status,
    text_delta_from_chunk,
)
from .base import Provider, ProviderCapabilities

RESPONSES_DEFAULT_TIMEOUT = 120.0


class OpenAIAsyncProvider(Provider):
    name = "openai"
    capabilities = ProviderCapabilities(
        tools=True,
        structured_output=True,
        streaming=True,
        async_chat=True,
        async_streaming=True,
        vision=True,
        documents=True,
        audio_in=True,
        image_out=True,
        image_edit=True,
        hosted_image_tool=True,
        image_partial_streaming=True,
    )

    def __init__(self, api_key: str, base_url: str = "https://api.openai.com/v1"):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")

    @classmethod
    def from_env(cls, **overrides):
        """Build from env vars (`OPENAI_API_KEY`, `OPENAI_BASE_URL`); kwargs win."""
        api_key = overrides.get("api_key") or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ProviderAuthError("OPENAI_API_KEY is not set")
        base_url = overrides.get("base_url") or os.environ.get(
            "OPENAI_BASE_URL", "https://api.openai.com/v1"
        )
        return cls(api_key=api_key, base_url=base_url)

    def _headers(self) -> Dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

    def build_request(self, req, *, tools: Sequence[ToolSpec] = (), stream: bool = False):
        return InspectedRequest(
            provider=self.name,
            method="POST",
            url=f"{self.base_url}/chat/completions",
            headers=redact_headers(self._headers()),
            payload=build_payload(req, tools, stream=stream, caps=self.capabilities, provider=self.name),
        )

    def build_image_request(self, req: ImageRequest) -> InspectedRequest:
        return InspectedRequest(
            provider=self.name,
            method="POST",
            url=f"{self.base_url}/images/generations",
            headers=redact_headers(self._headers()),
            payload=req.to_dict(),
        )

    async def agenerate_image(self, req: ImageRequest, *, timeout: Optional[float] = None):
        url = f"{self.base_url}/images/generations"
        async with cancellable_async_client(req, httpx.AsyncClient(timeout=timeout if timeout is not None else 60.0)) as c:
            r = await c.post(url, headers=self._headers(), json=req.to_dict())
        raise_for_status(r.status_code, r.text)
        return parse_image_response(r.json())

    async def aedit_image(self, req: ImageEditRequest, *, timeout: Optional[float] = None):
        payload = build_edit_payload(req)
        url = f"{self.base_url}/responses"
        async with cancellable_async_client(req, httpx.AsyncClient(timeout=timeout if timeout is not None else RESPONSES_DEFAULT_TIMEOUT)) as c:
            r = await c.post(url, headers=self._headers(), json=payload)
        raise_for_status(r.status_code, r.text)
        return parse_responses_response(
            r.json(), provider=self.name, model=req.model, operation="edit"
        )

    def chat(self, req, *, tools: Sequence[ToolSpec] = (), timeout: Optional[float] = None):
        raise NotImplementedError

    def stream(self, req, *, tools: Sequence[ToolSpec] = (), timeout: Optional[float] = None):
        raise NotImplementedError

    async def achat(self, req, *, tools: Sequence[ToolSpec] = (), timeout: Optional[float] = None):
        if getattr(req, "image_generation", None) is not None:
            payload = build_responses_payload(req, tools, caps=self.capabilities, provider=self.name)
            url = f"{self.base_url}/responses"
            async with cancellable_async_client(req, httpx.AsyncClient(timeout=timeout if timeout is not None else RESPONSES_DEFAULT_TIMEOUT)) as c:
                r = await c.post(url, headers=self._headers(), json=payload)
            raise_for_status(r.status_code, r.text)
            return parse_responses_response(
                r.json(),
                provider=self.name,
                model=req.model,
                operation=operation_for_options(req.image_generation),
            )
        payload = build_payload(req, tools, caps=self.capabilities, provider=self.name)
        url = f"{self.base_url}/chat/completions"
        async with cancellable_async_client(req, httpx.AsyncClient(timeout=timeout if timeout is not None else 30.0)) as c:
            r = await c.post(url, headers=self._headers(), json=payload)
        raise_for_status(r.status_code, r.text)
        return parse_chat_response(r.json())

    async def astream(self, req, *, tools: Sequence[ToolSpec] = (), timeout: Optional[float] = None):
        if getattr(req, "image_generation", None) is not None:
            async for event in self._aresponses_stream(req, tools, timeout):
                yield event
            return
        payload = build_payload(req, tools, stream=True, caps=self.capabilities, provider=self.name)
        url = f"{self.base_url}/chat/completions"
        acc = StreamToolAccumulator()
        completed = False
        latest_usage = None
        final_usage = False
        async with cancellable_async_client(req, httpx.AsyncClient(timeout=timeout)) as c:
            async with c.stream("POST", url, headers=self._headers(), json=payload) as r:
                if r.status_code >= 400:
                    body = (await r.aread()).decode("utf-8", errors="replace")
                    raise_for_status(r.status_code, body)
                async for chunk in aiter_sse_data(r.aiter_bytes()):
                    if chunk == "[DONE]":
                        completed = True
                        if latest_usage is not None and final_usage:
                            yield StreamEvent.usage_update(latest_usage, complete=True)
                        break
                    try:
                        obj = json.loads(chunk)
                    except Exception:
                        continue
                    if obj.get("choices"):
                        final_usage = False
                    if isinstance(obj.get("usage"), dict):
                        latest_usage = Usage.from_openai(obj["usage"])
                        choices = obj.get("choices")
                        # The aggregate usage-only frame covers every choice. A completed
                        # individual choice does not settle another still generating choice.
                        final_usage = choices == []
                        yield StreamEvent.usage_update(latest_usage)
                    event = text_delta_from_chunk(obj, acc)
                    if event is not None:
                        yield event
        check_stream_cancelled(req, completed)
        for event in acc.events():
            yield event
        yield StreamEvent.done()

    async def _aresponses_stream(self, req, tools, timeout):
        payload = build_responses_payload(
            req, tools, stream=True, caps=self.capabilities, provider=self.name
        )
        url = f"{self.base_url}/responses"
        completed = False
        translator = ResponsesStreamTranslator(
            provider=self.name, model=req.model, operation=operation_for_options(req.image_generation)
        )
        async with cancellable_async_client(req, httpx.AsyncClient(timeout=timeout)) as c:
            async with c.stream("POST", url, headers=self._headers(), json=payload) as r:
                if r.status_code >= 400:
                    body = (await r.aread()).decode("utf-8", errors="replace")
                    raise_for_status(r.status_code, body)
                async for chunk in aiter_sse_data(r.aiter_bytes()):
                    if chunk == "[DONE]":
                        completed = True
                        break
                    try:
                        obj = json.loads(chunk)
                    except Exception:
                        continue
                    completed = completed or obj.get("type") in ("response.completed", "response.incomplete")
                    for event in translator.feed(obj):
                        yield event
        check_stream_cancelled(req, completed)
        for event in translator.finish():
            yield event

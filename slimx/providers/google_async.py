# slimx/providers/google_async.py
from __future__ import annotations

import json
import os
from typing import Optional, Sequence

from ._cancellation import check_stream_cancelled, cancellable_async_client

import httpx

from ..errors import ProviderAuthError
from ..low.types import ChatRequest, ImageRequest
from ..messages import Message
from ..tooling import ToolSpec
from ..types import InspectedRequest, Result, StreamEvent, redact_headers
from ..utils.sse_async import aiter_sse_data
from .base import Provider, ProviderCapabilities
from .google import (
    DEFAULT_GOOGLE_BASE_URL,
    _extract_text_parts,
    _extract_tool_calls,
    _model_path,
    _parse_response,
    _parse_usage,
    _payload,
    _take_thoughts,
    _raise_for_status,
)


class GoogleAsyncProvider(Provider):
    name = "google"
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
    )

    def __init__(
        self,
        api_key: str,
        base_url: str = DEFAULT_GOOGLE_BASE_URL,
    ):
        if not api_key:
            raise ProviderAuthError("GOOGLE_API_KEY or GEMINI_API_KEY is not set")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")

    @classmethod
    def from_env(cls, **overrides):
        """Build from env (`GOOGLE_API_KEY`/`GEMINI_API_KEY`, `GOOGLE_BASE_URL`); kwargs win."""
        api_key = (
            overrides.get("api_key")
            or os.environ.get("GOOGLE_API_KEY")
            or os.environ.get("GEMINI_API_KEY")
        )
        if not api_key:
            raise ProviderAuthError("GOOGLE_API_KEY or GEMINI_API_KEY is not set")
        base_url = overrides.get("base_url") or os.environ.get(
            "GOOGLE_BASE_URL", DEFAULT_GOOGLE_BASE_URL
        )
        return cls(api_key=api_key, base_url=base_url)

    def _headers(self) -> dict[str, str]:
        return {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }

    def build_request(
        self,
        req: ChatRequest,
        *,
        tools: Sequence[ToolSpec] = (),
        stream: bool = False,
    ) -> InspectedRequest:
        verb = "streamGenerateContent?alt=sse" if stream else "generateContent"
        return InspectedRequest(
            provider=self.name,
            method="POST",
            url=f"{self.base_url}/{_model_path(req.model)}:{verb}",
            headers=redact_headers(self._headers()),
            payload=_payload(req, tools=tools),
        )

    def chat(
        self,
        req: ChatRequest,
        *,
        tools: Sequence[ToolSpec] = (),
        timeout: Optional[float] = None,
    ) -> Result:
        raise NotImplementedError

    def stream(
        self,
        req: ChatRequest,
        *,
        tools: Sequence[ToolSpec] = (),
        timeout: Optional[float] = None,
    ):
        raise NotImplementedError

    async def achat(
        self,
        req: ChatRequest,
        *,
        tools: Sequence[ToolSpec] = (),
        timeout: Optional[float] = None,
    ) -> Result:
        payload = _payload(req, tools=tools)
        url = f"{self.base_url}/{_model_path(req.model)}:generateContent"

        async with cancellable_async_client(req, httpx.AsyncClient(timeout=timeout if timeout is not None else 30.0)) as client:
            response = await client.post(url, headers=self._headers(), json=payload)

        _raise_for_status(response.status_code, response.text)
        return _parse_response(response.json())

    async def agenerate_image(self, req: ImageRequest, *, timeout: Optional[float] = None) -> Result:
        chat_req = ChatRequest(
            model=req.model,
            messages=[Message.user(req.prompt)],
            extra=req.extra,
        )
        return await self.achat(chat_req, timeout=timeout)

    async def astream(
        self,
        req: ChatRequest,
        *,
        tools: Sequence[ToolSpec] = (),
        timeout: Optional[float] = None,
    ):
        payload = _payload(req, tools=tools)
        url = f"{self.base_url}/{_model_path(req.model)}:streamGenerateContent?alt=sse"
        completed = False
        finished = set()
        expected = payload.get("generationConfig", {}).get("candidateCount", 1)

        async with cancellable_async_client(req, httpx.AsyncClient(timeout=timeout if timeout is not None else 30.0)) as client:
            async with client.stream("POST", url, headers=self._headers(), json=payload) as response:
                body = ""
                if response.status_code >= 400:
                    raw = await response.aread()
                    body = raw.decode("utf-8", errors="replace")
                _raise_for_status(response.status_code, body)

                async for chunk in aiter_sse_data(response.aiter_bytes()):
                    if not chunk or chunk == "[DONE]":
                        continue

                    try:
                        data = json.loads(chunk)
                    except Exception:
                        continue

                    finished.update(c.get("index", 0) for c in data.get("candidates", []) if c.get("finishReason"))
                    completed = type(expected) is int and expected > 0 and sum(type(i) is int and 0 <= i < expected for i in finished) == expected
                    if isinstance(data.get("usageMetadata"), dict):
                        yield StreamEvent.usage_update(_parse_usage(data), complete=completed)
                    if _take_thoughts(data):
                        yield StreamEvent.activity()
                    for text in _extract_text_parts(data):
                        yield StreamEvent.text_delta(text, raw=data)

                    for tool_call in _extract_tool_calls(data):
                        yield StreamEvent.tool(tool_call, raw=data)

        check_stream_cancelled(req, completed)
        yield StreamEvent.done()
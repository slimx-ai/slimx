"""Ollama timeouts are typed and transient; real loopback transport, no inference.

The server speaks Ollama's ``/api/chat`` NDJSON: it records each request, writes and
flushes one content frame, then stalls past the client timeout until the client hangs
up or the test tears it down. A test can ask it to stall only the first request and
complete the later ones.
"""
import asyncio
import json
import select
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

import slimx.utils.retry as retry_module
from slimx import allm, llm
from slimx.errors import ProviderError, ProviderTimeoutError, RequestCancelled
from slimx.low import ChatRequest
from slimx.messages import Message
from slimx.providers.ollama import OllamaProvider
from slimx.providers.ollama_async import OllamaAsyncProvider

CLIENT_TIMEOUT = 0.25
FRAME = b'{"message":{"content":"partial"},"done":false}\n'
COMPLETE = (
    b'{"message":{"content":"complete"},"done":false}\n'
    b'{"message":{"content":""},"done":true,"prompt_eval_count":1,"eval_count":1}\n'
)


@pytest.fixture
def stalling_server():
    calls: list = []
    entered = threading.Event()
    stop = threading.Event()
    state = SimpleNamespace(stall_only_first=False, frame=FRAME)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            calls.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()
            if state.stall_only_first and len(calls) > 1:
                self.wfile.write(COMPLETE)
                return
            self.wfile.write(state.frame)
            self.wfile.flush()
            entered.set()
            # Stall until the client disconnects or the test tears the server down.
            while not stop.is_set() and not select.select([self.connection], [], [], 0.02)[0]:
                pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    try:
        yield SimpleNamespace(
            base_url=f"http://127.0.0.1:{server.server_port}", calls=calls, entered=entered, state=state,
        )
    finally:
        stop.set()
        server.shutdown()
        server.server_close()
        thread.join(2)


@pytest.fixture
def no_backoff(monkeypatch):
    """Record the retry helper's backoff delays instead of sleeping through them."""
    delays: list = []

    async def asleep(delay):
        delays.append(delay)

    monkeypatch.setattr(retry_module, "time", SimpleNamespace(sleep=delays.append, monotonic=time.monotonic))
    monkeypatch.setattr(retry_module, "asyncio", SimpleNamespace(sleep=asleep))
    return delays


def _request(cancel_event=None) -> ChatRequest:
    return ChatRequest(model="fixture", messages=[Message.user("test")], cancel_event=cancel_event)


def _drive(base_url: str, operation: str, asynchronous: bool, events: list, *, timeout: float, cancel=None):
    req = _request(cancel)
    if not asynchronous:
        provider = OllamaProvider(base_url=base_url)
        if operation == "chat":
            return provider.chat(req, timeout=timeout)
        for event in provider.stream(req, timeout=timeout):
            events.append(event)
        return None

    aprovider = OllamaAsyncProvider(base_url=base_url)

    async def run():
        if operation == "chat":
            return await aprovider.achat(req, timeout=timeout)
        async for event in aprovider.astream(req, timeout=timeout):
            events.append(event)
        return None

    return asyncio.run(run())


def _assert_typed_timeout(exc: BaseException, operation: str, cause: type) -> None:
    assert type(exc) is ProviderTimeoutError
    assert isinstance(exc, ProviderError)
    assert isinstance(exc.__cause__, cause)
    kind = "request" if operation == "chat" else "stream"
    assert str(exc).startswith(f"Ollama {kind} timed out for model 'fixture'")


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("operation", ["chat", "stream"])
def test_stalled_read_raises_typed_timeout(stalling_server, operation, asynchronous):
    events: list = []
    with pytest.raises(ProviderError) as caught:
        _drive(stalling_server.base_url, operation, asynchronous, events, timeout=CLIENT_TIMEOUT)

    _assert_typed_timeout(caught.value, operation, httpx.ReadTimeout)
    assert len(stalling_server.calls) == 1
    if operation == "stream":
        # The flushed frame reached the caller before the timeout; no completion was claimed.
        assert [e.type for e in events] == ["text_delta"]
        assert events[0].text == "partial"
    else:
        # A blocking timeout does not carry the text received before it.
        assert not hasattr(caught.value, "partial_result")


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("operation", ["chat", "stream"])
def test_cancellation_during_stalled_read_is_not_a_timeout(stalling_server, operation, asynchronous):
    cancel = threading.Event()

    def cancel_once_stalled():
        if stalling_server.entered.wait(3):
            time.sleep(0.05)  # let the first frame reach the client
        cancel.set()

    canceller = threading.Thread(target=cancel_once_stalled)
    canceller.start()
    started = time.monotonic()
    try:
        with pytest.raises(ProviderError) as caught:
            _drive(stalling_server.base_url, operation, asynchronous, [], timeout=5.0, cancel=cancel)
    finally:
        canceller.join(5)

    assert type(caught.value) is RequestCancelled
    assert time.monotonic() - started < 2  # interrupted well before the 5 s read timeout
    assert len(stalling_server.calls) == 1


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("retries,expected_sends", [(0, 1), (None, 3)])
def test_blocking_timeout_is_retried_by_the_one_policy(stalling_server, no_backoff, asynchronous, retries, expected_sends):
    kwargs: dict = {"provider_kwargs": {"base_url": stalling_server.base_url}, "timeout": CLIENT_TIMEOUT}
    if retries is not None:
        kwargs["retries"] = retries
    model: Any = (allm if asynchronous else llm)("ollama:fixture", **kwargs)

    with pytest.raises(ProviderError) as caught:
        if asynchronous:
            asyncio.run(model("test"))
        else:
            model("test")

    _assert_typed_timeout(caught.value, "chat", httpx.ReadTimeout)
    assert len(stalling_server.calls) == expected_sends
    assert no_backoff == [0.5, 1.0][: expected_sends - 1]


@pytest.mark.parametrize("asynchronous", [False, True])
def test_retry_after_a_timeout_returns_only_the_later_attempt(stalling_server, no_backoff, asynchronous):
    stalling_server.state.stall_only_first = True
    model: Any = (allm if asynchronous else llm)(
        "ollama:fixture", provider_kwargs={"base_url": stalling_server.base_url}, timeout=CLIENT_TIMEOUT,
    )

    result = asyncio.run(model("test")) if asynchronous else model("test")

    # The timed-out attempt's "partial" is discarded; the resend starts generation over.
    assert result.text == "complete"
    assert len(stalling_server.calls) == 2
    assert stalling_server.calls[0] == stalling_server.calls[1]
    assert no_backoff == [0.5]


@pytest.mark.parametrize("asynchronous", [False, True])
def test_stream_timeout_is_never_resent(stalling_server, no_backoff, asynchronous):
    model: Any = (allm if asynchronous else llm)(
        "ollama:fixture", provider_kwargs={"base_url": stalling_server.base_url}, timeout=CLIENT_TIMEOUT,
    )
    events: list = []

    async def consume():
        async for event in model.astream("test"):
            events.append(event)

    with pytest.raises(ProviderError) as caught:
        if asynchronous:
            asyncio.run(consume())
        else:
            events.extend(model.stream("test"))

    _assert_typed_timeout(caught.value, "stream", httpx.ReadTimeout)
    assert len(stalling_server.calls) == 1
    assert no_backoff == []


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("operation", ["chat", "stream"])
def test_connect_timeout_raises_typed_timeout(monkeypatch, operation, asynchronous):
    def refuse(request):
        raise httpx.ConnectTimeout("scripted connect timeout", request=request)

    transport = httpx.MockTransport(refuse)
    real_sync, real_async = httpx.Client, httpx.AsyncClient
    monkeypatch.setattr(httpx, "Client", lambda *a, **kw: real_sync(*a, **{**kw, "transport": transport}))
    monkeypatch.setattr(httpx, "AsyncClient", lambda *a, **kw: real_async(*a, **{**kw, "transport": transport}))

    events: list = []
    with pytest.raises(ProviderError) as caught:
        _drive("http://ollama.invalid", operation, asynchronous, events, timeout=CLIENT_TIMEOUT)

    _assert_typed_timeout(caught.value, operation, httpx.ConnectTimeout)
    assert events == []


@pytest.mark.parametrize("asynchronous", [False, True])
def test_stop_on_first_thinking_frame_does_not_retry_or_complete(stalling_server, asynchronous):
    stalling_server.state.frame = b'{"message":{"thinking":"live"}}\n'
    cancel = threading.Event()

    class StopOnProgress(list):
        def append(self, event):
            super().append(event)
            cancel.set()

    events = StopOnProgress()
    with pytest.raises(RequestCancelled):
        _drive(stalling_server.base_url, "stream", asynchronous, events, timeout=CLIENT_TIMEOUT, cancel=cancel)
    assert [event.type for event in events] == ["thinking_delta"]
    assert len(stalling_server.calls) == 1

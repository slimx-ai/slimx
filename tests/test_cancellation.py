"""Real loopback transport interruption; no provider credentials or inference."""
import asyncio
import json
import select
import threading
import time
from typing import Any
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest
from slimx import llm, allm
from slimx.errors import RequestCancelled


@pytest.mark.parametrize('asynchronous', [False, True])
@pytest.mark.parametrize('provider,phase', [('ollama', p) for p in ['headers', 'inference', 'stream']] + [(p, 'stream') for p in ['openai', 'anthropic', 'google']])
def test_cancel_interrupts_owned_request_and_server_work(asynchronous, provider, phase):
    entered, terminated, cancel = (threading.Event() for _ in range(3))
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            calls.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
            if phase != 'headers':
                self.send_response(200)
                self.end_headers()
                self.wfile.write({
                    'ollama': b'{"message":{"content":"partial"},"done":false}\n',
                    'openai': b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n',
                    'anthropic': b'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"partial"}}\n\n',
                    'google': b'data: {"candidates":[{"content":{"parts":[{"text":"partial"}]}}]}\n\n',
                }[provider])
                self.wfile.flush()
            entered.set()
            # This deterministic provider does work until its own request disconnects.
            # Client closure by itself is not a termination receipt in the product.
            while not select.select([self.connection], [], [], 0.02)[0]:
                pass
            assert self.connection.recv(1) == b''
            terminated.set()

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    model: Any = (allm if asynchronous else llm)(
        f'{provider}:fixture', provider_kwargs={'base_url': f'http://127.0.0.1:{server.server_port}', **({'api_key': 'synthetic'} if provider != 'ollama' else {})},
        retries=3, timeout=30,
    )
    errors = []
    chunks = []

    async def acall():
        if phase == 'stream':
            async for event in model.astream('test', cancel_event=cancel):
                chunks.append(event)
        else:
            await model('test', cancel_event=cancel)

    def call():
        try:
            if asynchronous:
                asyncio.run(acall())
            elif phase == 'stream':
                chunks.extend(model.stream('test', cancel_event=cancel))
            else:
                model('test', cancel_event=cancel)
        except Exception as exc:
            errors.append(exc)

    worker = threading.Thread(target=call)
    worker.start()
    try:
        assert entered.wait(3)
        if phase != 'headers':
            time.sleep(0.05)  # let the first body fragment reach the client
        started = time.monotonic()
        cancel.set()
        worker.join(2)
        assert not worker.is_alive()
        assert terminated.wait(1)
        assert time.monotonic() - started < 2
        assert len(calls) == 1  # cancellation never enters transport retry
        assert 'cancel_event' not in calls[0]
        assert len(errors) == 1 and isinstance(errors[0], RequestCancelled)
        assert errors[0].provider_execution_started is True
        assert not errors[0].termination_confirmed
        if phase == 'inference':
            assert errors[0].partial_result is not None
            assert errors[0].partial_result.text == 'partial'
        if phase == 'stream':
            assert chunks
    finally:
        cancel.set()
        server.shutdown()
        server.server_close()
        worker.join(2)
        thread.join(2)


def test_cancel_before_dispatch_and_completion_race(monkeypatch):
    event = threading.Event()
    event.set()
    model = llm('ollama:fixture', retries=3)
    with pytest.raises(RequestCancelled) as caught:
        model.json('test', schema={'type': 'object'}, repair=2, cancel_event=event)
    assert caught.value.provider_execution_started is False

    def transport(self, request):
        event.set()  # a real terminal record wins over a simultaneous local cancel
        return httpx.Response(200, content=b'{"message":{"content":"{}"},"done":true,"eval_count":3}\n')

    monkeypatch.setattr(httpx.HTTPTransport, 'handle_request', transport)
    event.clear()
    result = model.json('test', schema={'type': 'object'}, repair=2, cancel_event=event)
    assert result.data == {} and result.usage.completion_tokens == 3


def test_cancel_between_completed_response_and_repair_keeps_usage(monkeypatch):
    event = threading.Event()
    calls = []

    def transport(self, request):
        calls.append(request.url.path)
        event.set()
        return httpx.Response(200, content=b'{"message":{"content":"not json"},"done":true,"eval_count":3}\n')

    monkeypatch.setattr(httpx.HTTPTransport, 'handle_request', transport)
    with pytest.raises(RequestCancelled) as caught:
        llm('ollama:fixture').json('test', schema={'type': 'object'}, repair=2, cancel_event=event)
    assert calls == ['/api/chat']
    assert caught.value.provider_execution_started
    assert caught.value.provider_execution_completed
    assert caught.value.partial_result is not None
    assert caught.value.partial_result.usage.completion_tokens == 3


def test_cancel_during_retry_backoff_preserves_unknown_send():
    from slimx.utils.retry import retry

    event = threading.Event()
    calls = []

    def fail():
        calls.append(1)
        event.set()
        raise httpx.ReadError('scripted lost response')

    with pytest.raises(RequestCancelled) as caught:
        retry(fail, retries=3, base_delay=5, cancel_event=event)
    assert calls == [1]
    assert caught.value.provider_execution_started
    assert not caught.value.provider_execution_completed


@pytest.mark.parametrize("provider", ["openai", "google"])
@pytest.mark.parametrize("asynchronous", [False, True])
def test_one_finished_candidate_does_not_confirm_all(monkeypatch, provider, asynchronous):
    from slimx.low.types import ChatRequest
    from slimx.messages import Message

    cancel = threading.Event()
    body = {
        "openai": b'data: {"choices":[{"index":0,"delta":{"content":"first"},"finish_reason":"stop"}]}\n\n',
        "google": b'data: {"candidates":[{"index":0,"content":{"parts":[{"text":"first"}]},"finishReason":"STOP"}]}\n\n',
    }[provider]

    def reply(*args):
        cancel.set()
        return httpx.Response(200, content=body)

    async def areply(*args):
        return reply(*args)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", reply)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", areply)
    model: Any = (allm if asynchronous else llm)(f"{provider}:fixture", provider_kwargs={"api_key":"synthetic"})
    options = {"n": 2} if provider == "openai" else {"generationConfig": {"candidateCount": 2}}

    request = ChatRequest(model="fixture", messages=[Message.user("test")], extra=options, cancel_event=cancel)

    async def consume():
        return [event async for event in model._client.astream(request)]

    with pytest.raises(RequestCancelled):
        if asynchronous:
            asyncio.run(consume())
        else:
            list(model._client.stream(request))


@pytest.mark.parametrize("asynchronous", [False, True])
def test_terminal_error_record_survives_cancellation_race(asynchronous):
    from types import SimpleNamespace
    import httpx
    from slimx.errors import ProviderResponseError
    from slimx.providers._cancellation import cancellable_async_client, cancellable_client
    from slimx.types import Result

    event = threading.Event()
    error = ProviderResponseError("Ollama error: CUDA error", partial_result=Result(text="partial"), termination_confirmed=True)
    async def run():
        async with cancellable_async_client(SimpleNamespace(cancel_event=event), httpx.AsyncClient()):
            event.set()
            raise error

    with pytest.raises(ProviderResponseError) as caught:
        if asynchronous:
            asyncio.run(run())
        else:
            with cancellable_client(SimpleNamespace(cancel_event=event), httpx.Client()):
                event.set()
                raise error
    assert caught.value is error
    assert caught.value.partial_result.text == "partial"


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("phase", ["load", "prompt", "stream", "wrong_reply", "silence", "redirect"])
def test_ollama_acknowledges_this_cancellation(asynchronous, phase):
    """The runtime only answers once it observes the FIN on the original connection."""
    cancel = threading.Event()
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            calls.append(self.rfile.read(int(self.headers["Content-Length"])))
            if phase == "stream":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"message":{"content":"partial"},"done":false}\n')
            cancel.set()
            self.connection.settimeout(3)
            assert self.connection.recv(1) == b""
            if phase == "silence":
                finished.wait(5)
                return
            if phase == "redirect":
                self.send_response(302)
                self.end_headers()
                self.wfile.write(b'{"error":"context canceled"}')
                return
            if phase == "wrong_reply":
                self.send_response(499)
                self.end_headers()
                self.wfile.write(b'{"error":"unrelated request canceled"}')
                return
            if phase != "stream":
                self.send_response(499 if phase == "load" else 500)
                self.end_headers()
            self.wfile.write(b'{"error":"request canceled"}\n' if phase == "load"
                             else b'{"error":"context canceled"}\n')

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        thread.start()
        finished = threading.Event()
        model: Any = (allm if asynchronous else llm)(
            "ollama:fixture", provider_kwargs={"base_url": f"http://127.0.0.1:{server.server_port}"},
            retries=2, timeout=5,
        )
        events = []

        async def run():
            if phase == "stream":
                async for event in model.astream("test", cancel_event=cancel):
                    events.append(event)
            else:
                await model.json("test", schema={"type": "object"}, repair=2, cancel_event=cancel)

        started = time.monotonic()
        try:
            with pytest.raises(RequestCancelled) as caught:
                if asynchronous:
                    asyncio.run(run())
                elif phase == "stream":
                    events.extend(model.stream("test", cancel_event=cancel))
                else:
                    model.json("test", schema={"type": "object"}, repair=2, cancel_event=cancel)
            assert caught.value.termination_confirmed == (phase in ("load", "prompt", "stream"))
            if phase == "silence":
                assert time.monotonic() - started < 3
            assert caught.value.provider_execution_started
            assert not caught.value.provider_execution_completed
            assert len(calls) == 1
            if phase == "stream":
                assert [e.type for e in events] == ["text_delta"]
        finally:
            finished.set()
            server.shutdown()
            thread.join(2)


@pytest.mark.parametrize("asynchronous", [False, True])
def test_buffered_error_without_stop_signal_cannot_confirm_cancellation(monkeypatch, asynchronous):
    cancel = threading.Event()

    def reply(*args):
        cancel.set()
        return httpx.Response(499, json={"error": "request canceled"})

    async def areply(*args):
        return reply(*args)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", reply)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", areply)
    with pytest.raises(RequestCancelled) as caught:
        if asynchronous:
            asyncio.run(allm("ollama:fixture")("test", cancel_event=cancel))
        else:
            llm("ollama:fixture")("test", cancel_event=cancel)
    assert not caught.value.termination_confirmed

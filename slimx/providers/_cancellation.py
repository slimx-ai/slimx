"""Per-request HTTP interruption. A disconnect never proves remote termination.

Clients here are owned by one provider call, never a shared connection pool. HTTPX's trace
extension exposes that connection's socket before response headers arrive. Shutdown wakes a
blocked synchronous read; closing an HTTPX client alone does not reliably do that. Async calls
cancel their own task and let HTTPX unwind its transport. Neither path retries cancellation.
"""
from contextlib import contextmanager, asynccontextmanager
import asyncio
import socket
import threading

from ..errors import ProviderResponseError, RequestCancelled


def check_cancelled(event):
    if event is not None and event.is_set():
        raise RequestCancelled(dispatched=False)


def check_stream_cancelled(req, completed):
    """Clean transport EOF is not completion when cancellation interrupted a stream."""
    event = getattr(req, "cancel_event", None)
    if not completed and event is not None and event.is_set():
        raise RequestCancelled()


@contextmanager
def cancellable_client(req, client):
    event = getattr(req, "cancel_event", None)
    with client:
        if event is None:
            yield client
            return
        check_cancelled(event)
        stop = threading.Event()
        lock = threading.Lock()
        connection = [None]
        dispatched = [False]

        def trace(name, info):
            with lock:
                if name.endswith(("connect_tcp.complete", "connect_unix_socket.complete", "start_tls.complete")):
                    connection[0] = info["return_value"].get_extra_info("socket")
                if name.endswith("send_request_headers.started"):
                    if event.is_set():
                        raise RequestCancelled(dispatched=dispatched[0])
                    dispatched[0] = True

        def attach(request):
            check_cancelled(event)
            request.extensions["trace"] = trace

        def watch():
            while not stop.wait(0.05):
                if event.is_set():
                    with lock:
                        if connection[0] is not None:
                            try:
                                connection[0].shutdown(socket.SHUT_RDWR)
                            except OSError:
                                pass
                    # Keep watching until cleanup: cancellation can race connect/TLS.

        client.event_hooks["request"].append(attach)
        worker = threading.Thread(target=watch, daemon=True, name="slimx-request-cancel")
        worker.start()
        try:
            yield client
        except Exception as exc:
            terminal_error = isinstance(exc, ProviderResponseError) and exc.termination_confirmed
            if event.is_set() and not isinstance(exc, RequestCancelled) and not terminal_error:
                raise RequestCancelled(dispatched=dispatched[0]) from exc
            raise
        finally:
            stop.set()
            worker.join()


@asynccontextmanager
async def cancellable_async_client(req, client):
    event = getattr(req, "cancel_event", None)
    async with client:
        if event is None:
            yield client
            return
        check_cancelled(event)
        owner = asyncio.current_task()
        assert owner is not None
        interrupted = False

        async def watch():
            nonlocal interrupted
            while True:
                await asyncio.sleep(0.05)
                if event.is_set():
                    interrupted = True
                    owner.cancel()
                    return

        monitor = asyncio.create_task(watch())
        try:
            yield client
        except asyncio.CancelledError as exc:
            if interrupted:
                raise RequestCancelled() from exc
            raise
        except Exception as exc:
            # Buffered response parsing can fail before the monitor next runs.
            # Match the synchronous transport's cancellation/terminal race rule.
            terminal_error = isinstance(exc, ProviderResponseError) and exc.termination_confirmed
            if event.is_set() and not isinstance(exc, RequestCancelled) and not terminal_error:
                raise RequestCancelled() from exc
            raise
        finally:
            monitor.cancel()
            try:
                await monitor
            except asyncio.CancelledError:
                pass

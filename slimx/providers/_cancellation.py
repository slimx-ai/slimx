"""Per-request HTTP interruption. A disconnect never proves remote termination.

Clients here are owned by one provider call, never a shared connection pool. HTTPX's trace
extension exposes that connection's socket before response headers arrive. Shutdown wakes a
blocked synchronous read. For servers that can acknowledge a stop on the same plain HTTP/1.1
request, half-close the write side first and bound the read grace. Silence proves nothing.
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


_REPLY_GRACE = 1.5


class CancelSignal:
    """One HTTP request. A set caller event alone cannot establish that a FIN was sent."""

    def __init__(self, url):
        self.enabled = url.startswith("http://")
        self._lock = threading.Lock()
        self._sent = False

    def send(self, connection):
        if not self.enabled or connection is None:
            return False
        with self._lock:
            try:
                connection.shutdown(socket.SHUT_WR)
            except (AttributeError, OSError):
                return False
            self._sent = True
            return True

    @property
    def sent(self):
        with self._lock:
            return self._sent


@contextmanager
def cancellable_client(req, client, *, cancel_signal=None):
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
        sent = threading.Event()

        def trace(name, info):
            with lock:
                if name.endswith(("connect_tcp.complete", "connect_unix_socket.complete", "start_tls.complete")):
                    connection[0] = info["return_value"].get_extra_info("socket")
                if name.endswith("send_request_headers.started"):
                    if event.is_set():
                        raise RequestCancelled(dispatched=dispatched[0])
                    dispatched[0] = True
                if name == "http11.send_request_body.complete":
                    sent.set()

        def attach(request):
            check_cancelled(event)
            request.extensions["trace"] = trace

        def watch():
            while not stop.wait(0.05):
                if not event.is_set():
                    continue
                with lock:
                    drain = cancel_signal and sent.is_set() and cancel_signal.send(connection[0])
                if drain and stop.wait(_REPLY_GRACE):
                    return
                # Cancellation may race connect/TLS. Keep watching until cleanup.
                while not stop.is_set():
                    with lock:
                        if connection[0] is not None:
                            try:
                                connection[0].shutdown(socket.SHUT_RDWR)
                            except OSError:
                                pass
                    stop.wait(0.05)
                return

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
async def cancellable_async_client(req, client, *, cancel_signal=None):
    event = getattr(req, "cancel_event", None)
    async with client:
        if event is None:
            yield client
            return
        check_cancelled(event)
        owner = asyncio.current_task()
        assert owner is not None
        interrupted = False
        connection = None
        sent = False

        if cancel_signal and cancel_signal.enabled:
            async def trace(name, info):
                nonlocal connection, sent
                if name.endswith("connect_tcp.complete"):
                    connection = info["return_value"].get_extra_info("socket")
                if name == "http11.send_request_body.complete":
                    sent = True

            async def attach(request):
                request.extensions["trace"] = trace

            client.event_hooks["request"].append(attach)

        async def watch():
            nonlocal interrupted
            while True:
                await asyncio.sleep(0.05)
                if event.is_set():
                    if sent and cancel_signal and cancel_signal.send(connection):
                        await asyncio.sleep(_REPLY_GRACE)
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

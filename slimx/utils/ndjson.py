"""NDJSON (newline-delimited JSON) stream parsing.

Malformed lines are skipped rather than aborting the whole stream: a single bad
frame from a provider should not kill an otherwise-valid response. Providers that require
complete ordered output use strict=True to reject malformed or non-object frames.
"""

import json


class NDJSONDecodeError(ValueError):
    """A strict response contained a malformed frame."""


def _loads(line: str, strict: bool = False):
    try:
        obj = json.loads(line)
        if strict and not isinstance(obj, dict):
            raise ValueError("expected an object")
        return obj
    except (ValueError, TypeError) as exc:
        if strict:
            raise NDJSONDecodeError("Invalid NDJSON response frame.") from exc
        return None


def iter_ndjson(byte_iter, *, strict=False):
    buf = b""
    for chunk in byte_iter:
        buf += chunk
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            s = line.strip()
            if not s:
                continue
            obj = _loads(s.decode("utf-8", errors="replace"), strict=strict)
            if obj is not None:
                yield obj
    tail = buf.strip()
    if tail:
        obj = _loads(tail.decode("utf-8", errors="replace"), strict=strict)
        if obj is not None:
            yield obj


async def aiter_ndjson(byte_iter, *, strict=False):
    buf = b""
    async for chunk in byte_iter:
        buf += chunk
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            s = line.strip()
            if not s:
                continue
            obj = _loads(s.decode("utf-8", errors="replace"), strict=strict)
            if obj is not None:
                yield obj
    tail = buf.strip()
    if tail:
        obj = _loads(tail.decode("utf-8", errors="replace"), strict=strict)
        if obj is not None:
            yield obj

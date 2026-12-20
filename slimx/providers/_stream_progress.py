"""Remove private deltas before a provider frame can become raw or partial evidence."""

from __future__ import annotations

from typing import Any


def take_private_activity(delta: dict[str, Any]) -> bool:
    """Return liveness only. Never return private text or infer activity from an empty field."""
    active = False
    for key in ("reasoning_content", "reasoning", "thinking", "thinking_content"):
        value = delta.pop(key, None)
        if isinstance(value, str) and value:
            active = True
    details = delta.pop("reasoning_details", None)
    if isinstance(details, list):
        for part in details:
            if isinstance(part, dict) and any(
                isinstance(part.get(key), str) and part[key] for key in ("text", "summary", "data")
            ):
                active = True
    return active

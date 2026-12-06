"""Bounded generation options for the built-in transports, independent of model names.

These are wire capabilities, not a promise that every model accepts every value. The
destination remains authoritative for model-specific restrictions; never silently drop
an explicitly requested setting or infer a capability from a model-name prefix.
"""
from copy import deepcopy
from collections.abc import Mapping
import math
from typing import Any


OLLAMA_OPTIONS = frozenset({
    "num_ctx", "num_predict", "num_thread", "seed", "temperature", "top_p", "top_k",
    "min_p", "repeat_last_n", "repeat_penalty", "presence_penalty", "frequency_penalty",
    "mirostat", "mirostat_tau", "mirostat_eta", "stop",
})
GOOGLE_CONFIG = frozenset({
    "temperature", "topP", "topK", "seed", "maxOutputTokens", "stopSequences",
    "thinkingConfig", "responseMimeType", "responseSchema", "responseJsonSchema",
})
OPTION_KEYS = {
    "ollama": OLLAMA_OPTIONS | {"options", "think", "format", "keep_alive", "truncate", "shift"},
    "openai": frozenset({"top_p", "seed", "stop", "reasoning_effort", "response_format",
                         "max_completion_tokens", "frequency_penalty", "presence_penalty", "stream_options"}),
    "oai": frozenset({"top_p", "top_k", "seed", "stop", "thinking", "reasoning_effort",
                      "response_format", "max_completion_tokens", "frequency_penalty", "presence_penalty", "stream_options"}),
    "anthropic": frozenset({"top_p", "top_k", "stop_sequences", "thinking", "output_config"}),
    "google": frozenset({"generationConfig"}),
}
CONNECTION_KEYS = {
    "ollama": frozenset({"base_url"}),
    "openai": frozenset({"base_url", "api_key"}),
    "oai": frozenset({"base_url", "api_key"}),
    "google": frozenset({"base_url", "api_key"}),
    "anthropic": frozenset({"base_url", "api_key", "version"}),
}


def _mapping(value: Any, keys: Any, label: str) -> dict:
    if not isinstance(value, Mapping) or set(value) - keys:
        # Never echo unknown keys or values: callers sometimes put secrets here.
        raise ValueError(f"Unsupported {label} option")
    return {k: v for k, v in value.items() if v is not None}


def _stops(value: Any) -> None:
    values = [value] if isinstance(value, str) else value
    if (not isinstance(values, list) or len(values) > 16
            or not all(isinstance(s, str) and 0 < len(s.encode()) <= 512 for s in values)):
        raise ValueError("Invalid stop sequences")


def _values(options: Mapping) -> None:
    for key, value in options.items():
        if key in {"temperature", "top_p", "topP", "min_p", "repeat_penalty",
                   "presence_penalty", "frequency_penalty", "mirostat_tau", "mirostat_eta"}:
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"Invalid {key}: expected a finite number")
        if key in {"seed", "num_ctx", "num_predict", "num_thread", "top_k", "topK",
                   "max_completion_tokens", "maxOutputTokens", "repeat_last_n", "mirostat"}:
            if type(value) is not int:
                raise ValueError(f"Invalid {key}: expected an integer")
        if key in {"num_ctx", "max_completion_tokens", "maxOutputTokens"} and value < 1:
            raise ValueError(f"Invalid {key}: expected a positive integer")
        if key in {"stop", "stop_sequences", "stopSequences"}:
            _stops(value)
        if key in {"truncate", "shift"} and type(value) is not bool:
            raise ValueError(f"Invalid {key}: expected a boolean")


def chat_completion_options(provider: str, options: Mapping | None) -> dict:
    """Validate native option names and shapes without translating their semantics."""
    if options is None:
        return {}
    result = _mapping(options, OPTION_KEYS.get(provider, ()), f"{provider} completion")
    _values(result)
    if "options" in result:
        result["options"] = _mapping(result["options"], OLLAMA_OPTIONS, "Ollama generation")
        _values(result["options"])
    if "think" in result and not (type(result["think"]) is bool or (isinstance(result["think"], str) and 0 < len(result["think"].encode()) <= 128)):
        raise ValueError("Invalid Ollama think control")
    if "format" in result and not (result["format"] in ("", "json") or isinstance(result["format"], dict)):
        raise ValueError("Invalid Ollama format")
    if "keep_alive" in result and type(result["keep_alive"]) not in (int, float, str):
        raise ValueError("Invalid Ollama keep_alive")
    if "thinking" in result:
        keys = {"type"} if provider == "oai" else {"type", "budget_tokens", "display"}
        thinking = _mapping(result["thinking"], keys, "thinking")
        kinds = ("enabled", "disabled") if provider == "oai" else ("enabled", "disabled", "adaptive")
        if thinking.get("type") not in kinds:
            raise ValueError("Invalid thinking type")
        if "budget_tokens" in thinking and (type(thinking["budget_tokens"]) is not int or thinking["budget_tokens"] < 0):
            raise ValueError("Invalid thinking budget_tokens")
        result["thinking"] = thinking
    if "reasoning_effort" in result and result["reasoning_effort"] not in ("none", "minimal", "low", "medium", "high", "xhigh", "max"):
        raise ValueError("Invalid reasoning_effort")
    if "stream_options" in result:
        stream = _mapping(result["stream_options"], {"include_usage"}, "stream_options")
        if "include_usage" in stream and type(stream["include_usage"]) is not bool:
            raise ValueError("Invalid stream_options include_usage")
        result["stream_options"] = stream
    if "response_format" in result:
        fmt = _mapping(result["response_format"], {"type", "json_schema"}, "response_format")
        if fmt.get("type") not in ("text", "json_object", "json_schema"):
            raise ValueError("Invalid response_format")
        result["response_format"] = fmt
    if "output_config" in result:
        result["output_config"] = _mapping(result["output_config"], {"effort", "format"}, "output_config")
    if "generationConfig" in result:
        config = _mapping(result["generationConfig"], GOOGLE_CONFIG, "Google generationConfig")
        _values(config)
        if "thinkingConfig" in config:
            thinking = _mapping(config["thinkingConfig"], {"thinkingBudget", "thinkingLevel", "includeThoughts"}, "Google thinkingConfig")
            if "thinkingBudget" in thinking and type(thinking["thinkingBudget"]) is not int:
                raise ValueError("Invalid thinkingBudget")
            if "includeThoughts" in thinking and type(thinking["includeThoughts"]) is not bool:
                raise ValueError("Invalid includeThoughts")
            config["thinkingConfig"] = thinking
        result["generationConfig"] = config
    return deepcopy(result)


def split_options(provider: str, provider_kwargs: Mapping | None, completion_options: Mapping | None):
    """Keep connection settings out of the body; legacy generation defaults still work."""
    kwargs = dict(provider_kwargs or {})
    if provider not in OPTION_KEYS:
        return kwargs, chat_completion_options(provider, completion_options)
    connection = {k: kwargs.pop(k) for k in CONNECTION_KEYS[provider] if k in kwargs}
    options = chat_completion_options(provider, kwargs)
    return connection, merge_options(options, chat_completion_options(provider, completion_options))


def text_completion_options(provider: str, options: Mapping | None) -> dict:
    """An operation producing a complete text file owns its format and stop policy."""
    result = chat_completion_options(provider, options)
    result.pop("stop", None)
    result.pop("stop_sequences", None)
    if provider in {"openai", "oai"}:
        result["response_format"] = {"type": "text"}
    elif provider == "ollama":
        result["format"] = ""
        if "options" in result:
            result["options"].pop("stop", None)
    elif provider == "google" and "generationConfig" in result:
        for key in ("stopSequences", "responseMimeType", "responseSchema", "responseJsonSchema"):
            result["generationConfig"].pop(key, None)
    elif provider == "anthropic" and "output_config" in result:
        result["output_config"].pop("format", None)
    return result


def merge_options(defaults: Mapping, overrides: Mapping) -> dict:
    """Merge generation-map leaves; semantic objects (thinking/format) replace as a unit."""
    result = {**defaults, **overrides}
    for key in ("options", "generationConfig"):
        if key in overrides and key in defaults:
            result[key] = {**defaults[key], **overrides[key]}
    return deepcopy(result)


def responses_options(options: Mapping) -> dict:
    # Only same-semantics options supported by the hosted-image Responses endpoint.
    return _mapping(options, {"top_p"}, "Responses image endpoint")

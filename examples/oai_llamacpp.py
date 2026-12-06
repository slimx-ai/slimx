"""Call a llama.cpp server through SlimX's OpenAI-compatible (`oai:`) provider.

Start the llama.cpp server first, for example:

    llama-server -m ./models/your-model.gguf --port 8080

llama.cpp's server exposes an OpenAI-compatible `/v1/chat/completions` endpoint.
Use the served model ID from `/v1/models` after `oai:`. Runtime context capacity,
GPU placement and template configuration are server responsibilities.
"""

from slimx import llm


def main() -> None:
    model = llm(
        "oai:local-model",
        provider_kwargs={
            "base_url": "http://localhost:8080/v1",
            "api_key": "EMPTY",
        },
        timeout=120,
        # Supported by llama.cpp b13024; verify the active template's behavior.
        completion_options={
            "reasoning_effort": "none",
            "stream_options": {"include_usage": True},
        },
    )

    result = model("Explain GGUF models in one paragraph.")
    print(result.text)


if __name__ == "__main__":
    main()

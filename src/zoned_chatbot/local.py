"""Models that run on this computer, in Ollama."""

import httpx

from .config import OLLAMA_URL

# Room for five passages, the instructions and the answer. Ollama silently drops the
# start of anything longer, so a full window is treated as an error.
CONTEXT = 16384
MAX_ANSWER = 2048


def chat(model: str, system: str, messages: list[dict], schema: dict) -> str:
    """One reply, as JSON text that fits the schema."""
    reply = httpx.post(
        OLLAMA_URL.removesuffix("/v1") + "/api/chat",
        json={
            "model": model,
            "stream": False,
            "think": False,
            "format": schema,
            "keep_alive": "10m",
            "messages": [{"role": "system", "content": system}, *messages],
            "options": {
                "num_ctx": CONTEXT,
                "num_predict": MAX_ANSWER,
                "temperature": 0,
                # Some models default to a penalty for repeating words, which would
                # stop them copying a quote
                "presence_penalty": 0,
            },
        },
        timeout=600,
    )
    reply.raise_for_status()
    body = reply.json()
    if body["done_reason"] != "stop":
        raise RuntimeError(f"the answer stopped early: {body['done_reason']}")
    if body["prompt_eval_count"] + MAX_ANSWER > CONTEXT:
        raise RuntimeError("the passages are too long for the local model")
    return body["message"]["content"]

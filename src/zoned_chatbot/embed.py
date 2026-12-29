from openai import OpenAI

from .config import EMBED_DIM, EMBED_LOCAL, EMBED_MODEL, OLLAMA_URL

# Ollama speaks OpenAI's protocol. It ignores the key, so never send it the real one.
_client = OpenAI(base_url=OLLAMA_URL, api_key="ollama") if EMBED_LOCAL else OpenAI()

# Local models are trained with a prefix that marks a text as a question or a passage
_QUERY = {
    "qwen3-embedding:0.6b": "Instruct: Given a web search query, retrieve relevant "
    "passages that answer the query\nQuery: ",
    "embeddinggemma": "task: search result | query: ",
}
_PASSAGE = {"embeddinggemma": "title: none | text: "}


def _embed(texts: list[str]) -> list[list[float]]:
    out: list[list[float]] = []

    for i in range(0, len(texts), 100):
        resp = _client.embeddings.create(model=EMBED_MODEL, input=texts[i : i + 100])
        out.extend(d.embedding for d in resp.data)

    if any(len(v) != EMBED_DIM for v in out):
        raise ValueError(f"{EMBED_MODEL} didn't return vectors of size {EMBED_DIM}")
    return out


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Vectors for passages that will be searched."""
    prefix = _PASSAGE.get(EMBED_MODEL, "")
    return _embed([prefix + t for t in texts])


def embed_query(text: str) -> list[float]:
    """The vector for a question. Not interchangeable with a passage's."""
    return _embed([_QUERY.get(EMBED_MODEL, "") + text])[0]

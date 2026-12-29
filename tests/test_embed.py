import importlib
from types import SimpleNamespace

import pytest

from zoned_chatbot import config, embed


@pytest.fixture
def use(monkeypatch):
    """Reload the settings with another embedding model, and put them back after."""

    def _use(model: str):
        monkeypatch.setenv("EMBED_MODEL", model)
        importlib.reload(config)
        return importlib.reload(embed)

    yield _use
    monkeypatch.undo()
    importlib.reload(config)
    importlib.reload(embed)


def fake(module, monkeypatch, size: int) -> list[str]:
    sent: list[str] = []

    def create(model, input):
        sent.extend(input)
        return SimpleNamespace(
            data=[SimpleNamespace(embedding=[0.0] * size)] * len(input)
        )

    client = SimpleNamespace(embeddings=SimpleNamespace(create=create))
    monkeypatch.setattr(module, "_client", client)
    return sent


def test_openai_gets_the_text_unchanged(use, monkeypatch):
    module = use("text-embedding-3-small")
    sent = fake(module, monkeypatch, 1536)
    module.embed_texts(["a passage"])
    module.embed_query("a question")
    assert sent == ["a passage", "a question"]


def test_local_model_marks_questions_and_never_gets_the_openai_key(use, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "real-key")
    module = use("qwen3-embedding:0.6b")
    assert module._client.api_key != "real-key"
    assert "localhost" in str(module._client.base_url)

    sent = fake(module, monkeypatch, 1024)
    module.embed_texts(["a passage"])
    module.embed_query("a question")
    assert sent[0] == "a passage"
    assert sent[1].startswith("Instruct:") and sent[1].endswith("Query: a question")


def test_wrong_vector_size_is_an_error(use, monkeypatch):
    module = use("qwen3-embedding:0.6b")
    fake(module, monkeypatch, 1536)
    with pytest.raises(ValueError, match="1024"):
        module.embed_query("a question")


def test_unknown_model_is_an_error(use):
    with pytest.raises(ValueError, match="EMBED_MODEL"):
        use("no-such-model")

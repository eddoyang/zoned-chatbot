from types import SimpleNamespace

from zoned_chatbot.pipelines import ask as ask_module
from zoned_chatbot.pipelines.ask import ask, mark_pages


def test_page_markers_go_where_the_page_begins():
    hit = {"content": "one two", "page": 7, "page_breaks": [[8, 4]]}
    assert mark_pages(hit) == "[p.7] one [p.8] two"


def test_several_page_breaks_keep_their_positions():
    hit = {"content": "one two three", "page": 7, "page_breaks": [[8, 4], [9, 8]]}
    assert mark_pages(hit) == "[p.7] one [p.8] two [p.9] three"


def test_ask_sends_marked_excerpts_and_joins_text_blocks(monkeypatch):
    sent = {}

    def create(**kwargs):
        sent.update(kwargs)
        return SimpleNamespace(
            content=[
                SimpleNamespace(type="text", text="Twenty "),
                SimpleNamespace(type="other"),
                SimpleNamespace(type="text", text="days."),
            ]
        )

    fake = SimpleNamespace(messages=SimpleNamespace(create=create))
    monkeypatch.setattr(ask_module, "client", fake)
    hit = {
        "title": "Handbook",
        "filename": "handbook.pdf",
        "content": "Leave is twenty days.",
        "page": 3,
        "page_breaks": [],
    }

    answer = ask("How much leave?", hits=[hit])

    assert answer.text == "Twenty days."
    assert answer.hits == [hit]
    prompt = sent["messages"][0]["content"]
    assert "[Handbook | handbook.pdf]\n[p.3] Leave is twenty days." in prompt
    assert prompt.endswith("Question: How much leave?")

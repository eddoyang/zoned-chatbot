import json
from types import SimpleNamespace

import pytest

from zoned_chatbot.config import EARLIER_QUESTIONS
from zoned_chatbot.pipelines import followup
from zoned_chatbot.pipelines.followup import stand_alone


@pytest.fixture
def claude(monkeypatch):
    monkeypatch.setattr(followup, "REWRITE_MODEL", "claude-test")

    def reply(question, stop="end_turn"):
        sent = []

        def create(**kwargs):
            sent.append(kwargs)
            block = SimpleNamespace(
                type="text", text=json.dumps({"question": question})
            )
            return SimpleNamespace(content=[block], stop_reason=stop)

        fake = SimpleNamespace(messages=SimpleNamespace(create=create))
        monkeypatch.setattr(followup, "client", fake)
        return sent

    return reply


def test_first_question_is_untouched_and_costs_nothing(claude):
    sent = claude("something else")
    assert stand_alone("What were 2026 sales?", []) == "What were 2026 sales?"
    assert sent == []


def test_follow_up_is_rewritten_from_the_latest_questions(claude):
    sent = claude(" What were 2025 sales? ")
    earlier = [f"Question {n}" for n in range(EARLIER_QUESTIONS + 3)]
    assert stand_alone("what about 2025?", earlier) == "What were 2025 sales?"
    data = json.loads(sent[0]["messages"][0]["content"])
    assert data["earlier_questions"] == earlier[-EARLIER_QUESTIONS:]
    assert data["new_question"] == "what about 2025?"


def test_empty_rewrite_keeps_what_was_typed(claude):
    claude("  ")
    assert stand_alone("what about 2025?", ["Sales in 2026?"]) == "what about 2025?"


def test_cut_off_rewrite_is_an_error(claude):
    claude("What were", stop="max_tokens")
    with pytest.raises(RuntimeError, match="stopped early"):
        stand_alone("what about 2025?", ["Sales in 2026?"])


def test_a_local_model_can_rewrite(monkeypatch):
    monkeypatch.setattr(followup, "REWRITE_MODEL", "qwen3.5:9b")
    full = json.dumps({"question": "What were 2025 sales? "})
    monkeypatch.setattr(followup, "chat", lambda *_: full)
    assert stand_alone("what about 2025?", ["Q"]) == "What were 2025 sales?"


def test_a_local_rewrite_that_loses_a_name_is_not_used(monkeypatch):
    monkeypatch.setattr(followup, "REWRITE_MODEL", "qwen3.5:9b")
    full = json.dumps({"question": "What model does the RAG paper use?"})
    monkeypatch.setattr(followup, "chat", lambda *_: full)
    question = "What model does the OctoTools paper use?"
    assert stand_alone(question, ["What does the RAG paper do?"]) == question

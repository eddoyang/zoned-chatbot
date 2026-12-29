import json
from types import SimpleNamespace

import pytest

from zoned_chatbot.pipelines import ask as ask_module
from zoned_chatbot.pipelines.ask import REFUSAL, ask, show

HIT = {
    "title": "Handbook",
    "filename": "handbook.pdf",
    "context": "Handbook\nLeave",
    "content": "Leave is twenty days. It resets in May.",
    "page": 3,
    "page_breaks": [],
}


def text(value: str, *cited: tuple[int, str]) -> SimpleNamespace:
    citations = [
        SimpleNamespace(
            document_index=0, start_block_index=i, end_block_index=i + 1, cited_text=t
        )
        for i, t in cited
    ]
    return SimpleNamespace(type="text", text=value, citations=citations or None)


def verdicts(*values: str) -> SimpleNamespace:
    found = [
        {"segment": i, "reason": f"because {v}", "verdict": v}
        for i, v in enumerate(values)
    ]
    return text(json.dumps({"segments": found}))


@pytest.fixture
def claude(monkeypatch):
    """Queue up replies; returns the requests that were sent."""

    def queue(*replies, stop="end_turn"):
        sent = []
        waiting = list(replies)

        def create(**kwargs):
            sent.append(kwargs)
            return SimpleNamespace(content=waiting.pop(0), stop_reason=stop)

        fake = SimpleNamespace(messages=SimpleNamespace(create=create))
        monkeypatch.setattr(ask_module, "client", fake)
        return sent

    return queue


def test_supported_answer_gets_numbered_sources_with_pages(claude):
    sent = claude(
        [
            text("You get "),
            text("twenty days", (0, "Leave is twenty days.")),
            text(".\n"),
            text("It resets in May.", (1, "It resets in May.")),
        ],
        [verdicts("no_claim", "supported", "no_claim", "supported")],
    )

    answer = ask("How much leave?", hits=[HIT])

    assert answer.text == "You get twenty days[1].\nIt resets in May.[2]"
    assert '[1] handbook.pdf, p.3: "Leave is twenty days."' in show(answer)
    assert "Unverified" not in show(answer)
    assert sent[0]["messages"][0]["content"][-1]["text"] == "Question: How much leave?"


def test_unsupported_claim_is_marked_with_the_reason(claude):
    claude(
        [text("Leave is thirty days.", (0, "Leave is twenty days."))],
        [verdicts("unsupported")],
    )
    answer = ask("How much leave?", hits=[HIT])
    assert answer.text == "Leave is thirty days.[1] [unverified]"
    assert "because unsupported" in show(answer)


def test_uncited_sentence_is_unverified_even_if_the_checker_agrees(claude):
    claude(
        [
            text("Leave is twenty days.", (0, "Leave is twenty days.")),
            text(" That is four weeks."),
            text(" The office shuts in July."),
        ],
        [verdicts("supported", "supported", "supported")],
    )
    answer = ask("How much leave?", hits=[HIT])
    # The second sentence can lean on the citation beside it. The third can't.
    assert answer.text == (
        "Leave is twenty days.[1] That is four weeks."
        " The office shuts in July. [unverified]"
    )


def test_cited_claim_the_checker_waves_through_is_unverified(claude):
    claude(
        [text("Leave is thirty days.", (0, "Leave is twenty days."))],
        [verdicts("no_claim")],
    )
    assert ask("How much leave?", hits=[HIT]).text.endswith("[unverified]")


def test_uncited_answer_gets_one_more_try(claude):
    sent = claude(
        [text("Leave is twenty days.")],
        [text("Leave is twenty days.", (0, "Leave is twenty days."))],
        [verdicts("supported")],
    )
    answer = ask("How much leave?", hits=[HIT])
    assert answer.text == "Leave is twenty days.[1]"
    assert [m["role"] for m in sent[1]["messages"]] == ["user", "assistant", "user"]


def test_a_citation_counts_for_the_rest_of_its_sentence(claude):
    claude(
        [
            text("Leave is twenty days", (0, "Leave is twenty days.")),
            text(", or 4.0 weeks."),
        ],
        [verdicts("supported", "supported")],
    )
    assert "unverified" not in ask("How much leave?", hits=[HIT]).text


def test_answer_with_no_citations_is_never_shown(claude):
    sent = claude([text("Paris is the capital.")], [text("It's Paris.")])
    answer = ask("What is the capital of France?", hits=[HIT])
    assert answer.refused
    assert "Paris" not in show(answer)
    assert "Paris" in answer.raw
    assert len(sent) == 2


def test_refusal_marker_is_removed_from_a_partial_answer(claude):
    claude(
        [
            text("Leave is twenty days.", (0, "Leave is twenty days.")),
            text(f"\n\nPay isn't covered.\n\n{REFUSAL} (for pay)"),
        ],
        [verdicts("supported", "no_claim")],
    )
    answer = ask("How much leave and pay?", hits=[HIT])
    assert not answer.refused
    assert answer.text == "Leave is twenty days.[1]\n\nPay isn't covered."


def test_segment_the_checker_skipped_is_unverified(claude):
    claude([text("Leave is twenty days.", (0, "Leave is twenty days."))], [verdicts()])
    assert ask("How much leave?", hits=[HIT]).text.endswith("[unverified]")


def test_refusal_skips_the_checker_and_shows_the_closest_passage(claude):
    sent = claude([text(REFUSAL)])
    answer = ask("Who is the CEO?", hits=[HIT])
    assert answer.refused
    assert len(sent) == 1
    assert REFUSAL not in show(answer)
    assert "handbook.pdf, p.3" in show(answer)


def test_irrelevant_hits_are_refused_without_calling_claude(claude):
    sent = claude()
    assert ask("Capital of France?", hits=[HIT | {"rerank_score": 0.01}]).refused
    assert ask("Anything?", hits=[]).refused
    assert sent == []


def test_cut_off_answer_is_an_error_not_an_answer(claude):
    claude([text("Leave is")], stop="max_tokens")
    with pytest.raises(RuntimeError, match="stopped early"):
        ask("How much leave?", hits=[HIT])

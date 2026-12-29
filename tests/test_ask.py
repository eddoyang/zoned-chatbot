import json
from types import SimpleNamespace

import pytest

from zoned_chatbot.grounding import verify as verify_module
from zoned_chatbot.pipelines import ask as ask_module
from zoned_chatbot.pipelines.ask import REFUSAL, ask
from zoned_chatbot.scripts import show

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

    monkeypatch.setattr(ask_module, "ANSWER_MODEL", "claude-test")
    monkeypatch.setattr(verify_module, "CHECK_MODEL", "claude-test")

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


@pytest.fixture
def local(monkeypatch, claude):
    """Answer with a local model. Claude still checks the claims."""

    def reply(*claims, verdict=(), then=()):
        monkeypatch.setattr(ask_module, "ANSWER_MODEL", "qwen3.5:9b")
        found = [
            dict(zip(("text", "passage", "quote"), c, strict=True)) for c in claims
        ]
        prompts = []
        replies = [found, *then]

        def chat(model, system, messages, schema):
            prompts.append(messages[-1]["content"])
            return json.dumps({"claims": replies.pop(0) if then else found})

        monkeypatch.setattr(ask_module, "chat", chat)
        return prompts, claude([verdicts(*verdict)])

    return reply


def test_local_answer_is_cited_from_our_own_text(local):
    prompts, _ = local(
        ("You get twenty days.", 1, "twenty  days"),
        ("It resets in May.", 1, "It resets in May."),
        verdict=["supported", "supported"],
    )
    answer = ask("How much leave?", hits=[HIT])
    assert answer.text == "You get twenty days.[1] It resets in May.[2]"
    assert answer.sources[0].quote == "Leave is twenty days."
    assert '<passage number="1" file="handbook.pdf">' in prompts[0]


def test_local_claim_with_a_made_up_quote_is_unverified(local):
    local(
        ("You get twenty days.", 1, "Leave is twenty days."),
        ("You can carry over ten.", 1, "Ten days carry over."),
        verdict=["supported", "unsupported"],
    )
    answer = ask("How much leave?", hits=[HIT])
    assert answer.text.endswith("You can carry over ten. [unverified]")
    assert len(answer.sources) == 1


def test_local_answer_with_no_real_quote_is_never_shown(local):
    _, sent = local(("Paris.", 1, "Paris is the capital."))
    assert ask("Capital of France?", hits=[HIT]).refused
    assert sent == []


def test_repeated_local_claim_is_shown_once_with_both_sources(local):
    local(
        ("You get twenty days.", 1, "Leave is twenty days."),
        ("You get twenty days.", 1, "It resets in May."),
        verdict=["supported"],
    )
    assert ask("How much leave?", hits=[HIT]).text == "You get twenty days.[1][2]"


def test_local_model_gets_one_more_try_at_a_quote(local):
    good = {"text": "You get twenty days.", "passage": 1, "quote": "twenty days"}
    prompts, _ = local(
        ("You get twenty days.", 1, "Leave: 20 days"),
        verdict=["supported"],
        then=[[good]],
    )
    assert ask("How much leave?", hits=[HIT]).text == "You get twenty days.[1]"
    assert "The quote is not in that passage" in prompts[1]


def test_local_refusal_is_not_asked_again(local):
    prompts, _ = local((REFUSAL, 0, ""))
    assert ask("Who is the CEO?", hits=[HIT]).refused
    assert len(prompts) == 1


def test_local_figure_missing_from_its_quote_is_asked_about(local):
    prompts, sent = local(
        ("Leave is 800 hours.", 1, "Leave is twenty days."),
        then=[[{"text": REFUSAL, "passage": 0, "quote": ""}]],
    )
    assert ask("How much leave?", hits=[HIT]).refused
    assert "does not contain 800" in prompts[1]
    assert sent == []


def test_years_and_figures_from_the_question_need_no_quote(local):
    prompts, _ = local(
        ("In 2026, the 16 offices shut in May.", 1, "It resets in May."),
        verdict=["unsupported"],
    )
    ask("When do the 16 offices shut?", hits=[HIT])
    assert len(prompts) == 1


def test_local_figure_that_no_quote_contains_is_never_shown(local):
    _, sent = local(("Leave is 800 hours.", 1, "Leave is twenty days."))
    assert ask("How much leave?", hits=[HIT]).refused
    assert sent == []


def test_local_calculation_is_left_to_the_checker(local):
    local(
        ("That is 160 hours, calculated from the days.", 1, "Leave is twenty days."),
        verdict=["supported"],
    )
    assert not ask("How much leave?", hits=[HIT]).refused


def test_a_figure_can_be_spelled_out_in_the_quote(local):
    hit = HIT | {"content": "There were nine claims."}
    prompts, _ = local(
        ("There were 9 claims.", 1, "There were nine claims."), verdict=["supported"]
    )
    assert ask("How many claims?", hits=[hit]).text == "There were 9 claims.[1]"
    assert len(prompts) == 1


def test_local_checker_sees_only_the_cited_passages(claude, monkeypatch):
    sent = claude([text("Leave is twenty days.", (0, "Leave is twenty days."))])
    prompts = []

    def chat(model, system, messages, schema):
        prompts.append(json.loads(messages[0]["content"]))
        found = [{"segment": 0, "reason": "no", "verdict": "unsupported"}]
        return json.dumps({"segments": found})

    monkeypatch.setattr(verify_module, "CHECK_MODEL", "qwen3.5:9b")
    monkeypatch.setattr(verify_module, "chat", chat)
    other = HIT | {"filename": "other.pdf"}
    answer = ask("How much leave?", hits=[HIT, other])
    assert answer.text.endswith("[unverified]")
    assert [s["file"] for s in prompts[0]["sources"]] == ["handbook.pdf"]
    assert len(sent) == 1


def test_a_date_from_a_table_header_needs_no_quote(local):
    prompts, _ = local(
        ("In the year ended January 25, 2026, it reset.", 1, "It resets in May."),
        verdict=["supported"],
    )
    assert not ask("When does it reset?", hits=[HIT]).refused
    assert len(prompts) == 1


def test_local_figure_elsewhere_in_the_passage_goes_to_the_checker(local):
    hit = HIT | {"content": "Leave is 20 days. It resets in May."}
    prompts, _ = local(
        ("Leave is 20 days.", 1, "It resets in May."), verdict=["unsupported"]
    )
    assert ask("How much leave?", hits=[hit]).text.endswith("[unverified]")
    assert len(prompts) == 2


def test_switching_to_claude_covers_the_answer_and_the_check(claude, monkeypatch):
    monkeypatch.setattr(ask_module, "ANSWER_MODEL", "qwen3.5:9b")
    monkeypatch.setattr(verify_module, "CHECK_MODEL", "qwen3.5:9b")
    sent = claude(
        [text("Leave is twenty days.", (0, "Leave is twenty days."))],
        [verdicts("supported")],
    )
    answer = ask("How much leave?", hits=[HIT], claude=True)
    assert answer.text == "Leave is twenty days.[1]"
    assert [s["model"] for s in sent] == [
        ask_module.CLAUDE_ANSWER_MODEL,
        ask_module.CLAUDE_CHECK_MODEL,
    ]

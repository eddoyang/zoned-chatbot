from types import SimpleNamespace

import pytest

from zoned_chatbot.grounding.cite import document, find_quote, pieces, resolve


@pytest.fixture
def hit() -> dict:
    """A paragraph that crosses from page 7 to 8, then a table on page 8."""
    text = (
        "Sales rose. They kept\nrising all year.\n\n| Item | 2026 |\n| R&D | 18,497 |"
    )
    return {
        "content": text,
        "context": "Report 2026",
        "title": "Report",
        "filename": "report.pdf",
        "page": 7,
        "page_breaks": [[8, text.index("kept")]],
    }


def raw(start: int, end: int, text: str) -> SimpleNamespace:
    return SimpleNamespace(
        document_index=0, start_block_index=start, end_block_index=end, cited_text=text
    )


def test_pieces_split_at_sentences_rows_and_page_breaks(hit):
    found = [(hit["content"][p.start : p.end], p.page) for p in pieces(hit)]
    assert found == [
        ("Sales rose.", 7),
        ("They", 7),
        ("kept", 8),
        ("rising all year.", 8),
        ("| Item | 2026 |", 8),
        ("| R&D | 18,497 |", 8),
    ]


def test_document_blocks_line_up_with_pieces(hit):
    doc = document(hit)
    blocks = [b["text"] for b in doc["source"]["content"]]
    assert blocks == [hit["content"][p.start : p.end] for p in pieces(hit)]
    assert all(blocks)
    assert doc["citations"] == {"enabled": True}
    assert "Report 2026" in doc["context"]


def test_a_table_row_is_cited_on_its_own_page(hit):
    c = resolve(raw(5, 6, "| R&D | 18,497 |"), [hit])
    assert (c.quote, c.pages) == ("| R&D | 18,497 |", "p.8")


def test_a_quote_across_a_page_break_gives_both_pages(hit):
    c = resolve(raw(1, 4, "Theykeptrising all year."), [hit])
    assert c.quote == "They kept\nrising all year."
    assert c.pages == "pp.7-8"


def test_citations_that_dont_match_our_text_are_rejected(hit):
    with pytest.raises(ValueError, match="doesn't match"):
        resolve(raw(0, 1, "Sales fell."), [hit])
    with pytest.raises(ValueError, match="points at nothing"):
        resolve(raw(9, 10, "Sales rose."), [hit])


def test_the_same_passage_from_overlapping_chunks_is_one_source(hit):
    first = resolve(raw(0, 1, "Sales rose."), [hit, hit])
    again = raw(0, 1, "Sales rose.")
    again.document_index = 1
    assert resolve(again, [hit, hit]) == first


def test_a_copied_quote_is_found_and_widened_to_whole_rows(hit):
    c = find_quote("R&D |  18,497", 0, [hit])
    assert (c.quote, c.pages) == ("| R&D | 18,497 |", "p.8")
    c = find_quote("They kept rising", 0, [hit])
    assert (c.quote, c.pages) == ("They kept\nrising all year.", "pp.7-8")


@pytest.mark.parametrize(
    ("quote", "index"),
    [("Sales fell.", 0), ("", 0), ("Sales rose.", 1), ("Sales rose.", -1)],
)
def test_a_quote_that_isnt_in_the_passage_is_no_citation(hit, quote, index):
    assert find_quote(quote, index, [hit]) is None


def test_a_quote_may_lose_its_quotation_marks_but_not_its_words(hit):
    hit = hit | {"content": """"size": "str (default: 'tiny')." """, "page_breaks": []}
    c = find_quote("size: str (default: \u2018tiny\u2019).", 0, [hit])
    assert c.quote == """"size": "str (default: 'tiny').\""""
    assert find_quote("size: str (default: small).", 0, [hit]) is None


def test_a_bare_number_is_no_citation(hit):
    hit = hit | {"content": "Electricity use\n\n1,000\n\n800", "page_breaks": []}
    assert find_quote("1,000", 0, [hit]) is None

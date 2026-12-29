from zoned_chatbot.config import CHUNK_OVERLAP, CHUNK_TOKENS
from zoned_chatbot.ingestion.chunk import _tokens, chunk
from zoned_chatbot.ingestion.parse import Block, ParsedDoc, page_at


def make_doc(*parts: tuple[str, str]) -> ParsedDoc:
    """A one-page document from (kind, text) pairs."""
    blocks, offset = [], 0
    for kind, text in parts:
        blocks.append(Block(kind, offset, offset + len(text)))
        offset += len(text) + 2
    return ParsedDoc("\n\n".join(text for _, text in parts), blocks, [(0, 1)], 1)


def test_chunks_are_exact_slices_and_cover_everything(parsed):
    chunks = chunk(parsed, "sample")
    reached = 0
    for c in chunks:
        assert parsed.text[c.char_start : c.char_end] == c.content
        assert _tokens(c.content) <= CHUNK_TOKENS + CHUNK_OVERLAP + 10
        assert not parsed.text[reached : c.char_start].strip(), "text was skipped"
        reached = max(reached, c.char_end)
    assert reached == len(parsed.text)


def test_table_keeps_its_figures_units_and_page(parsed):
    hit = next(c for c in chunk(parsed, "sample") if "18,497" in c.content)
    assert "(In millions)" in hit.content
    assert "| Item | 2026 |" in hit.content
    assert hit.chunk_type == "table"
    assert page_at(parsed, parsed.text.index("18,497")) == 3


def test_split_table_carries_its_header_in_context(parsed):
    chunks = chunk(parsed, "sample")
    hit = next(c for c in chunks if "| Region 399 |" in c.content)
    assert "| Region | Sales |" not in hit.content
    assert "| Region | Sales |" in hit.context
    assert hit.heading == "Long table"


def test_short_sections_share_a_chunk():
    doc = make_doc(
        ("heading", "Scope"),
        ("prose", "All staff."),
        ("heading", "Leave"),
        ("prose", "Twenty days."),
    )
    [only] = chunk(doc, "Handbook")
    assert only.content == doc.text
    assert only.context == "Handbook\nScope"


def test_long_section_ends_at_the_next_heading():
    doc = make_doc(
        ("heading", "Scope"),
        ("prose", "This covers all staff. " * 60),
        ("heading", "Leave"),
        ("prose", "Twenty days."),
    )
    first, second = chunk(doc, "Handbook")
    assert first.heading == "Scope"
    assert second.heading == "Leave"
    assert second.content == "Leave\n\nTwenty days."


def test_small_trailing_paragraph_is_repeated_in_the_next_chunk():
    long = "This covers all staff. " * 140
    doc = make_doc(("prose", long), ("prose", "Bridge."), ("prose", long))
    first, second = chunk(doc, "Handbook")
    assert first.content.endswith("Bridge.")
    assert second.content.startswith("Bridge.")


def test_empty_document_has_no_chunks():
    assert chunk(ParsedDoc("", [], [], 0), "Empty") == []

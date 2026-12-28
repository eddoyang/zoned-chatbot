from docling_core.types.doc import (
    BoundingBox,
    DocItemLabel,
    DoclingDocument,
    ProvenanceItem,
    TableCell,
    TableData,
)

from zoned_chatbot.ask import mark_pages
from zoned_chatbot.chunk import _tokens, chunk
from zoned_chatbot.config import CHUNK_OVERLAP, CHUNK_TOKENS
from zoned_chatbot.ingest import readable_title
from zoned_chatbot.parse import from_docling, page_at


def prov(page: int, span: tuple[int, int] = (0, 1)) -> ProvenanceItem:
    box = BoundingBox(l=0, t=0, r=1, b=1)
    return ProvenanceItem(page_no=page, bbox=box, charspan=span)


def table(rows: list[list[str]]) -> TableData:
    cells = [
        TableCell(
            text=text,
            start_row_offset_idx=i,
            end_row_offset_idx=i + 1,
            start_col_offset_idx=j,
            end_col_offset_idx=j + 1,
            column_header=i == 0,
        )
        for i, row in enumerate(rows)
        for j, text in enumerate(row)
    ]
    return TableData(table_cells=cells, num_rows=len(rows), num_cols=len(rows[0]))


def sample():
    doc = DoclingDocument(name="sample")
    text = DocItemLabel.TEXT
    doc.add_heading("Employees", prov=prov(1))
    doc.add_text(text, "We had 42,000 employees. " * 60, prov=prov(1))
    # One paragraph that starts on page 1 and carries on to page 2
    split = doc.add_text(text, "Ends here. Starts here.", prov=prov(1, (0, 10)))
    split.prov.append(prov(2, (11, 23)))
    doc.add_heading("Income", prov=prov(3))
    doc.add_text(text, "(In millions)", prov=prov(3))
    doc.add_table(
        table([["Item", "2026"], ["Research and development", "18,497"]]), prov=prov(3)
    )
    doc.add_heading("Long table", prov=prov(4))
    rows = [["Region", "Sales"], *([f"Region {i}", str(i)] for i in range(400))]
    doc.add_table(table(rows), prov=prov(4))
    doc.add_text(text, "Unbroken" * 2000, prov=prov(5))
    return from_docling(doc)


def test_chunks_are_exact_slices_and_cover_everything():
    parsed = sample()
    chunks = chunk(parsed, "sample")
    reached = 0
    for c in chunks:
        assert parsed.text[c.char_start : c.char_end] == c.content
        assert _tokens(c.content) <= CHUNK_TOKENS + CHUNK_OVERLAP + 10
        assert not parsed.text[reached : c.char_start].strip(), "text was skipped"
        reached = max(reached, c.char_end)
    assert reached == len(parsed.text)


def test_table_keeps_its_figures_units_and_page():
    parsed = sample()
    hit = next(c for c in chunk(parsed, "sample") if "18,497" in c.content)
    assert "(In millions)" in hit.content
    assert "| Item | 2026 |" in hit.content
    assert hit.chunk_type == "table"
    assert page_at(parsed, parsed.text.index("18,497")) == 3


def test_split_table_carries_its_header_in_context():
    chunks = chunk(sample(), "sample")
    hit = next(c for c in chunks if "| Region 399 |" in c.content)
    assert "| Region | Sales |" not in hit.content
    assert "| Region | Sales |" in hit.context
    assert hit.heading == "Long table"


def test_paragraph_across_a_page_break_maps_to_both_pages():
    parsed = sample()
    assert page_at(parsed, parsed.text.index("Ends here")) == 1
    assert page_at(parsed, parsed.text.index("Starts here")) == 2


def test_page_markers_go_where_the_page_begins():
    hit = {"content": "one two", "page": 7, "page_breaks": [[8, 4]]}
    assert mark_pages(hit) == "[p.7] one [p.8] two"


def test_titles_are_searchable():
    assert readable_title("nvda_10k_fy2026") == "nvda 10k fiscal year 2026"

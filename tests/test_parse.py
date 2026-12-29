from docling_core.types.doc import DoclingDocument, TableCell, TableData

from zoned_chatbot.ingestion.parse import ParsedDoc, from_docling, page_at


def test_paragraph_across_a_page_break_maps_to_both_pages(parsed):
    assert page_at(parsed, parsed.text.index("Ends here")) == 1
    assert page_at(parsed, parsed.text.index("Starts here")) == 2


def test_page_at_boundaries():
    doc = ParsedDoc("x" * 30, [], [(5, 1), (20, 2)], 2)
    assert page_at(doc, 4) is None
    assert page_at(doc, 5) == 1
    assert page_at(doc, 19) == 1
    assert page_at(doc, 20) == 2


def test_blocks_are_exact_slices(parsed):
    headings = [
        parsed.text[b.start : b.end] for b in parsed.blocks if b.kind == "heading"
    ]
    assert headings == ["Employees", "Income", "Long table"]


def test_merged_cells_repeat_in_headers_but_not_in_data():
    def wide(text: str, row: int, header: bool) -> TableCell:
        return TableCell(
            text=text,
            start_row_offset_idx=row,
            end_row_offset_idx=row + 1,
            start_col_offset_idx=0,
            end_col_offset_idx=2,
            col_span=2,
            column_header=header,
        )

    cells = [wide("Year", 0, True), wide("Total 500", 1, False)]
    doc = DoclingDocument(name="merged")
    doc.add_table(TableData(table_cells=cells, num_rows=2, num_cols=2))

    parsed = from_docling(doc)
    assert parsed.text == "| Year | Year |\n| Total 500 |  |"
    assert parsed.blocks[0].header == "| Year | Year |"

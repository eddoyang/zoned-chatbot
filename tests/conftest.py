import pytest
from docling_core.types.doc import (
    BoundingBox,
    DocItemLabel,
    DoclingDocument,
    ProvenanceItem,
    TableCell,
    TableData,
)

from zoned_chatbot.ingestion.parse import ParsedDoc, from_docling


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


@pytest.fixture
def parsed() -> ParsedDoc:
    """A small document with headings, tables and a page-crossing paragraph."""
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

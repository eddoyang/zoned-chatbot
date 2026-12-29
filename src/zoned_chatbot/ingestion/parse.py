import hashlib
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc import DoclingDocument, SectionHeaderItem, TableItem
from docling_core.types.doc.document import TextItem

from ..config import PARSE_CACHE


@dataclass
class Block:
    """One paragraph, heading or table. text[start:end] is its exact content."""

    kind: str  # prose | heading | table
    start: int
    end: int
    header: str = ""  # tables only: the header rows


@dataclass
class ParsedDoc:
    text: str
    blocks: list[Block]
    page_starts: list[tuple[int, int]]  # (char_offset, page_no) ascending
    page_count: int


def _converter() -> DocumentConverter:
    opts = PdfPipelineOptions()
    opts.do_ocr = False
    opts.do_table_structure = True

    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
    )


def _load(path: Path) -> DoclingDocument:
    """Docling is slow, so keep its output. Delete data/parsed to parse afresh."""
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    cached = PARSE_CACHE / f"{digest}.json"

    if cached.exists():
        return DoclingDocument.load_from_json(cached)

    doc = _converter().convert(str(path)).document

    # Write then rename, so an interrupted save never looks like a good one.
    PARSE_CACHE.mkdir(parents=True, exist_ok=True)
    tmp = cached.with_suffix(".tmp")
    doc.save_as_json(tmp)
    tmp.replace(cached)
    return doc


def _table(item: TableItem) -> tuple[str, str]:
    """Compact Markdown rows, plus the header rows on their own."""
    lines: list[str] = []
    header: list[str] = []

    for i, row in enumerate(item.data.grid):
        cells = []
        for j, cell in enumerate(row):
            # A merged cell repeats across the grid. Repeat it in headers, where
            # each column needs its label, but keep only the first copy in data.
            first = cell.start_row_offset_idx == i and cell.start_col_offset_idx == j
            text = cell.text if first or cell.column_header else ""
            cells.append(" ".join(text.split()))

        if not any(cells):
            continue

        line = "| " + " | ".join(cells) + " |"
        lines.append(line)
        if len(header) == len(lines) - 1 and any(c.column_header for c in row):
            header.append(line)

    return "\n".join(lines), "\n".join(header)


def from_docling(doc: DoclingDocument) -> ParsedDoc:
    parts: list[str] = []
    blocks: list[Block] = []
    page_starts: list[tuple[int, int]] = []
    offset = 0

    # iterate_items walks text and tables in reading order and leaves out running
    # headers and footers. traverse_pictures keeps the text inside charts.
    for item, _ in doc.iterate_items(traverse_pictures=True):
        header = ""

        if isinstance(item, TableItem):
            kind = "table"
            text, header = _table(item)
        elif isinstance(item, TextItem):
            kind = "heading" if isinstance(item, SectionHeaderItem) else "prose"
            text = (item.text or "").strip()
        else:
            continue

        if not text:
            continue

        # A paragraph that runs over a page break has one prov entry per page.
        for i, prov in enumerate(item.prov):
            if not page_starts or prov.page_no > page_starts[-1][1]:
                inside = min(prov.charspan[0], len(text) - 1) if i else 0
                page_starts.append((offset + inside, prov.page_no))

        parts.append(text)
        blocks.append(Block(kind, offset, offset + len(text), header))
        offset += len(text) + 2

    return ParsedDoc("\n\n".join(parts), blocks, page_starts, len(doc.pages))


def parse(path: Path) -> ParsedDoc:
    return from_docling(_load(path))


def page_at(parsed: ParsedDoc, char_offset: int) -> int | None:
    i = bisect_right(parsed.page_starts, char_offset, key=lambda s: s[0])
    return parsed.page_starts[i - 1][1] if i else None

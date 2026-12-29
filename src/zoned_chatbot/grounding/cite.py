import re
from dataclasses import dataclass, field
from itertools import pairwise

# Table rows and lines end at a newline, prose at a sentence. Splitting "U.S. " in
# two does no harm: neighbouring pieces can be cited together.
_BREAK = re.compile(r"\n+|(?<=[.!?])\s+")


@dataclass(frozen=True)
class Piece:
    """The smallest passage that can be cited: content[start:end], on one page."""

    start: int
    end: int
    page: int | None


@dataclass(frozen=True)
class Citation:
    # Which retrieved chunk, from 0. Not compared, because chunks overlap and the
    # same passage cited from two of them is still one source.
    hit: int = field(compare=False)
    filename: str
    title: str
    page: int | None
    page_end: int | None
    quote: str  # cut from our stored text, never typed by the model

    @property
    def pages(self) -> str:
        if self.page == self.page_end:
            return f"p.{self.page}"
        return f"pp.{self.page}-{self.page_end}"


def pieces(hit: dict) -> list[Piece]:
    """Split a chunk at lines, sentences and page breaks, so each has one page."""
    text = hit["content"]
    pages = {0: hit["page"]} | {offset: page for page, offset in hit["page_breaks"]}
    cuts = sorted({0, len(text), *pages, *(m.end() for m in _BREAK.finditer(text))})

    out: list[Piece] = []
    page = hit["page"]
    for start, end in pairwise(cuts):
        page = pages.get(start, page)
        part = text[start:end]
        if part.strip():
            left = start + len(part) - len(part.lstrip())
            out.append(Piece(left, start + len(part.rstrip()), page))
    return out


def document(hit: dict) -> dict:
    """One chunk as a citable document. Claude sees the context but can't cite it."""
    text = hit["content"]
    return {
        "type": "document",
        "source": {
            "type": "content",
            "content": [
                {"type": "text", "text": text[p.start : p.end]} for p in pieces(hit)
            ],
        },
        "title": hit["title"],
        "context": f"File: {hit['filename']}\n{hit['context']}",
        "citations": {"enabled": True},
    }


def resolve(raw, hits: list[dict]) -> Citation:
    """Turn the API's citation into a passage and page from our own text."""
    hit = hits[raw.document_index]
    cited = pieces(hit)[raw.start_block_index : raw.end_block_index]
    if not cited:
        raise ValueError(f"citation points at nothing in {hit['filename']}")

    quote = hit["content"][cited[0].start : cited[-1].end]
    if "".join(quote.split()) != "".join(raw.cited_text.split()):
        raise ValueError(f"citation doesn't match the text of {hit['filename']}")

    return Citation(
        hit=raw.document_index,
        filename=hit["filename"],
        title=hit["title"],
        page=cited[0].page,
        page_end=cited[-1].page,
        quote=quote,
    )

import re
from dataclasses import dataclass, replace

import tiktoken

from ..config import CHUNK_OVERLAP, CHUNK_TOKENS
from .parse import Block, ParsedDoc, page_at

_enc = tiktoken.get_encoding("cl100k_base")


@dataclass
class Chunk:
    index: int
    content: str  # always exactly parsed.text[char_start:char_end]
    char_start: int
    char_end: int
    page: int | None
    heading: str | None
    chunk_type: str  # prose | table
    context: str  # searched and embedded with content, never quoted


def _tokens(text: str) -> int:
    return len(_enc.encode(text, disallowed_special=()))


def _split(text: str, block: Block) -> list[Block]:
    """Cut an oversized block between rows (tables) or sentences (prose)."""
    if _tokens(text[block.start : block.end]) <= CHUNK_TOKENS:
        return [block]

    body = text[block.start : block.end]
    pattern = r"\n" if block.kind == "table" else r"(?<=[.!?])\s+|\n"
    cuts = [m.end() for m in re.finditer(pattern, body)] + [len(body)]

    out: list[Block] = []
    start = 0
    while start < len(body):
        end = start
        for cut in cuts:
            if cut <= start:
                continue
            if _tokens(body[start:cut]) > CHUNK_TOKENS:
                break
            end = cut

        if end == start:  # one row or sentence is too long by itself
            end = min(start + CHUNK_TOKENS * 4, len(body))
            while _tokens(body[start:end]) > CHUNK_TOKENS:
                end = start + (end - start) // 2

        # Later pieces of a table no longer contain its header rows.
        header = block.header if start else ""
        out.append(
            replace(
                block, start=block.start + start, end=block.start + end, header=header
            )
        )
        start = end

    return out


def _overlap(text: str, blocks: list[Block]) -> list[Block]:
    """The last few blocks, to repeat at the start of the next chunk."""
    keep: list[Block] = []
    for b in reversed(blocks[1:]):
        if b.kind == "table" or _tokens(text[b.start : blocks[-1].end]) > CHUNK_OVERLAP:
            break
        keep.insert(0, b)
    return keep


def chunk(parsed: ParsedDoc, title: str) -> list[Chunk]:
    """Pack whole blocks into chunks, starting a new one at a heading when possible."""
    text = parsed.text
    out: list[Chunk] = []
    current: list[Block] = []
    heading: str | None = None  # section in force at the start of `current`

    def emit() -> None:
        start, end = current[0].start, current[-1].end
        # A chunk opening with headings belongs to the last of them.
        section = heading
        for b in current:
            if b.kind != "heading":
                break
            section = text[b.start : b.end]

        carried = "" if current[0].kind != "table" else current[0].header
        # Only a continued table lacks its header in the chunk's own text.
        if carried and text[start:end].startswith(carried):
            carried = ""

        out.append(
            Chunk(
                index=len(out),
                content=text[start:end],
                char_start=start,
                char_end=end,
                page=page_at(parsed, start),
                heading=section,
                chunk_type="table"
                if any(b.kind == "table" for b in current)
                else "prose",
                context="\n".join(p for p in (title, section, carried) if p),
            )
        )

    def advance(done: list[Block]) -> None:
        nonlocal heading
        for b in done:
            if b.kind == "heading":
                heading = text[b.start : b.end]

    for block in (piece for b in parsed.blocks for piece in _split(text, b)):
        if current:
            size = _tokens(text[current[0].start : block.end])
            so_far = _tokens(text[current[0].start : current[-1].end])
            # Break at a heading once there is enough to stand alone, so short
            # sections share a chunk instead of becoming fragments.
            new_section = (
                block.kind == "heading"
                and current[-1].kind != "heading"
                and so_far >= CHUNK_TOKENS // 4
            )

            if size > CHUNK_TOKENS or new_section:
                emit()
                # The overlap may take a chunk slightly past CHUNK_TOKENS. That's
                # deliberate: it keeps "(In millions)" attached to its table.
                keep = [] if new_section else _overlap(text, current)
                advance(current[: len(current) - len(keep)])
                current = keep

        current.append(block)

    if current:
        emit()

    return out

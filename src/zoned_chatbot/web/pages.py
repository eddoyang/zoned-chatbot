"""Pictures of PDF pages, and where a quote sits on them."""

import io
import threading
import unicodedata
from pathlib import Path

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c

SCALE = 2  # 144 dots per inch: sharp on most screens without huge files
MIN_MATCH = 20  # letters and digits; anything shorter could match by chance

# PDFium must not be used from two threads at once, and FastAPI uses several.
PDFIUM = threading.Lock()


def render(path: Path, page: int) -> bytes:
    """One page as a PNG. Pages count from 1. Raises IndexError if it doesn't exist."""
    with PDFIUM, pdfium.PdfDocument(path) as pdf:
        if not 1 <= page <= len(pdf):
            raise IndexError(page)
        image = pdf[page - 1].render(scale=SCALE).to_pil()

    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


def _letters(text: str) -> str:
    """Only letters and digits, because spacing and table bars differ from the PDF."""
    folded = unicodedata.normalize("NFKC", text).lower()
    return "".join(c for c in folded if c.isalnum())


def locate(path: Path, page: int, quote: str) -> list[list[float]]:
    """Boxes around a quote, as [left, top, width, height] fractions of the page.

    Empty when the quote can't be found. A quote that runs onto the next page gets
    boxes for the part on this one.
    """
    wanted = _letters(quote)
    with PDFIUM, pdfium.PdfDocument(path) as pdf:
        if not 1 <= page <= len(pdf):
            return []
        sheet = pdf[page - 1]
        if sheet.get_rotation():
            return []
        text = sheet.get_textpage()

        found, index = [], []  # index[i] is the PDF's position for found[i]
        for i in range(text.count_chars()):
            for c in _letters(chr(pdfium_c.FPDFText_GetUnicode(text, i))):
                found.append(c)
                index.append(i)
        have = "".join(found)

        # The longest start of the quote that is on this page
        low, high = 0, len(wanted)
        while low < high:
            middle = (low + high + 1) // 2
            low, high = (middle, high) if wanted[:middle] in have else (low, middle - 1)
        if low < min(MIN_MATCH, len(wanted)) or not low:
            return []

        start = have.index(wanted[:low])
        first, last = index[start], index[start + low - 1]

        left, bottom, right, top = sheet.get_cropbox()
        width, height = right - left, top - bottom
        boxes = []
        for i in range(text.count_rects(first, last - first + 1)):
            x0, y0, x1, y1 = text.get_rect(i)
            boxes.append(
                [
                    (x0 - left) / width,
                    (top - y1) / height,
                    (x1 - x0) / width,
                    (y1 - y0) / height,
                ]
            )
        return boxes

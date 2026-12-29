import json

import pytest
from docling_core.types.doc import BoundingBox, DoclingDocument, ProvenanceItem, Size

from zoned_chatbot.grounding.cite import find_quote
from zoned_chatbot.ingestion import charts
from zoned_chatbot.ingestion.parse import ParsedDoc


@pytest.fixture
def pdf(monkeypatch, tmp_path):
    """A page with a chart, a photo and a small logo."""
    doc = DoclingDocument(name="report")
    doc.add_page(page_no=2, size=Size(width=100, height=100))
    for side in (50, 40, 5):
        box = BoundingBox(l=0, t=0, r=side, b=side)
        doc.add_picture(prov=ProvenanceItem(page_no=2, bbox=box, charspan=(0, 0)))

    path = tmp_path / "report.pdf"
    path.write_bytes(b"pdf")
    monkeypatch.setattr(charts, "CHART_MODEL", "qwen3.5:9b")
    monkeypatch.setattr(charts, "load", lambda _: doc)
    monkeypatch.setattr(charts, "_crop", lambda *_: b"image")
    monkeypatch.setattr(charts, "charts_file", lambda *_: tmp_path / "charts.json")
    return path


def replies(monkeypatch, *items):
    waiting = list(items)
    sent = []

    def chat(model, system, messages, schema):
        sent.append(messages[0])
        reply = waiting.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return json.dumps({"is_chart": bool(reply), "description": reply})

    monkeypatch.setattr(charts, "chat", chat)
    return sent


def test_only_charts_are_kept_and_logos_are_never_sent(pdf, monkeypatch):
    sent = replies(monkeypatch, "Sales: 5 in 2026.", "")
    assert charts.describe(pdf) == [{"page": 2, "description": "Sales: 5 in 2026."}]
    assert len(sent) == 2
    assert sent[0]["images"]


def test_a_stopped_run_carries_on_where_it_was(pdf, monkeypatch):
    replies(monkeypatch, "Sales: 5 in 2026.", KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        charts.describe(pdf)
    sent = replies(monkeypatch, "")
    assert len(charts.describe(pdf)) == 1
    assert len(sent) == 1


def test_a_chart_the_model_cant_finish_is_left_out(pdf, monkeypatch):
    replies(monkeypatch, RuntimeError("too long"), "Sales: 5 in 2026.")
    assert len(charts.describe(pdf)) == 1


def test_a_chart_is_cited_as_a_description_on_its_page():
    parsed = ParsedDoc("x" * 30, [], [(0, 1), (20, 2)], 2)
    found = [{"page": 2, "description": "Sales: 5 in 2026."}]
    [chunk] = charts.chart_chunks(found, parsed, "Report", 7)
    assert (chunk.index, chunk.page, chunk.chunk_type) == (7, 2, "chart")
    assert "not a quote" in chunk.context

    hit = {
        "content": chunk.content,
        "context": chunk.context,
        "chunk_type": chunk.chunk_type,
        "page": chunk.page,
        "page_breaks": [],
        "title": "Report",
        "filename": "report.pdf",
    }
    cite = find_quote("Sales: 5 in 2026.", 0, [hit])
    assert cite.chart
    assert cite.pages == "p.2"

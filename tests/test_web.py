from pathlib import Path

import psycopg
import pytest
from fastapi.testclient import TestClient

from zoned_chatbot.grounding.cite import Citation
from zoned_chatbot.pipelines.ask import Answer, Segment
from zoned_chatbot.web import app as web
from zoned_chatbot.web.pages import locate

PDFS = Path(__file__).resolve().parents[1] / "corpus_gen"
HANDBOOK = PDFS / "01_employee_handbook.pdf"
QUOTE = "Full-time employees receive 20 days of paid time off per calendar year"
HIT = {"doc_id": 5, "filename": HANDBOOK.name, "page": 1}


def page_with(quote: str) -> int:
    return next(n for n in range(1, 30) if locate(HANDBOOK, n, quote))


@pytest.fixture
def client(monkeypatch):
    """The app without its database, reranker or Claude."""
    row = {"id": 5, "filename": HANDBOOK.name, "page_count": 9}
    monkeypatch.setattr(web, "CORPUS_ROOT", PDFS)
    monkeypatch.setattr(web, "_query", lambda sql, params=None: [row])
    monkeypatch.setattr(web, "retrieve", lambda question, k, doc_ids: [HIT])
    return TestClient(web.app, base_url="http://localhost")


def test_page_and_its_files_load(client):
    assert "Ask a question" in client.get("/").text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/style.css").status_code == 200


def test_documents_are_listed_by_name(client):
    expected = [{"id": 5, "name": "01_employee_handbook", "pages": 9}]
    assert client.get("/api/documents").json() == expected


def test_answer_links_each_part_to_its_source(client, monkeypatch):
    page = page_with(QUOTE)
    cite = Citation(0, HANDBOOK.name, "handbook", page, page, QUOTE)
    segments = [
        Segment("You get 20 days.", [cite], "supported"),
        Segment(" Everyone loves it.", [], "unsupported", "No source says so."),
    ]
    monkeypatch.setattr(web, "ask", lambda q, hits: Answer(hits, segments))

    result = client.post("/api/ask", json={"question": "How much leave?"}).json()

    assert not result["refused"]
    assert [p["sources"] for p in result["parts"]] == [[1], []]
    assert [p["verified"] for p in result["parts"]] == [True, False]
    [source] = result["sources"]
    assert (source["document"], source["page"]) == (5, page)
    assert source["boxes"]


def test_refusal_offers_the_closest_pages(client, monkeypatch):
    monkeypatch.setattr(web, "ask", lambda q, hits: Answer(hits, refused=True))
    result = client.post("/api/ask", json={"question": "Capital of France?"}).json()
    assert result["refused"]
    assert result["closest"] == [
        {"document": 5, "name": "01_employee_handbook", "page": 1}
    ]


def test_chosen_documents_limit_the_search(client, monkeypatch):
    seen = []
    monkeypatch.setattr(web, "ask", lambda q, hits: Answer(hits, refused=True))
    monkeypatch.setattr(web, "retrieve", lambda q, k, doc_ids: seen.append(doc_ids))
    monkeypatch.setattr(web, "to_json", lambda answer: {})
    client.post("/api/ask", json={"question": "Leave?", "documents": [5]})
    client.post("/api/ask", json={"question": "Leave?"})
    assert seen == [[5], None]


@pytest.mark.parametrize("question", ["", "   ", "x" * 2001])
def test_empty_or_huge_questions_are_rejected(client, question):
    assert client.post("/api/ask", json={"question": question}).status_code == 422


def test_stopped_database_gives_a_useful_message(client, monkeypatch):
    def stopped(*args, **kwargs):
        raise psycopg.OperationalError("connection refused")

    monkeypatch.setattr(web, "_query", stopped)
    response = client.get("/api/documents")
    assert response.status_code == 503
    assert "database is not running" in response.json()["detail"]
    assert "refused" not in response.text


def test_page_image(client):
    response = client.get("/api/documents/5/pages/1")
    assert response.headers["content-type"] == "image/png"
    assert response.content.startswith(b"\x89PNG")
    assert client.get("/api/documents/5/pages/999").status_code == 404
    assert client.get("/api/documents/5/pages/0").status_code == 404


def test_files_outside_the_corpus_are_never_served(client, monkeypatch):
    row = {"filename": "../pyproject.toml"}
    monkeypatch.setattr(web, "_query", lambda sql, params=None: [row])
    assert client.get("/api/documents/5/pages/1").status_code == 404


def test_other_hosts_are_refused(client):
    headers = {"host": "example.com"}
    assert client.get("/", headers=headers).status_code == 400


def test_highlight_is_a_small_part_of_the_right_page():
    page = page_with(QUOTE)
    boxes = locate(HANDBOOK, page, QUOTE)
    assert all(0 <= v <= 1 for box in boxes for v in box)
    assert sum(w * h for _, _, w, h in boxes) < 0.1
    assert locate(HANDBOOK, page, "This sentence is not in the handbook.") == []
    assert locate(HANDBOOK, 999, QUOTE) == []


def test_quotes_are_tidied_for_reading():
    assert web._readable("Sales  rose   again.") == "Sales rose again."
    assert web._readable("| Revenue | $ 215,938 |  | 65 % |") == (
        "Revenue   $ 215,938   65 %"
    )

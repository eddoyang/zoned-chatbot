import time
from pathlib import Path

import psycopg
import pytest
from fastapi.testclient import TestClient

from zoned_chatbot.grounding.cite import Citation
from zoned_chatbot.pipelines.ask import Answer, Segment
from zoned_chatbot.web import app as web
from zoned_chatbot.web import library
from zoned_chatbot.web.errors import explain
from zoned_chatbot.web.library import Uploads, safe_name
from zoned_chatbot.web.pages import locate

PDFS = Path(__file__).resolve().parent / "pdfs"
HANDBOOK = PDFS / "01_employee_handbook.pdf"
QUOTE = "Full-time employees receive 20 days of paid time off per calendar year"
HIT = {"doc_id": 5, "filename": HANDBOOK.name, "page": 1}


def page_with(quote: str) -> int:
    return next(n for n in range(1, 30) if locate(HANDBOOK, n, quote))


DOC = {
    "id": 5,
    "filename": HANDBOOK.name,
    "page_count": 9,
    "content_hash": "abc",
    "collection_id": 1,
    "locked": True,
}
COLLECTIONS = {
    1: {"id": 1, "name": "Evaluation", "locked": True},
    2: {"id": 2, "name": "Work", "locked": False},
}


@pytest.fixture
def client(monkeypatch, tmp_path):
    """The app without its database, reranker or Claude."""

    def query(sql, params=None):
        if "FROM collections WHERE id" in sql:
            found = COLLECTIONS.get(params["id"])
            return [found] if found else []
        if sql == library.SQL_DOCUMENTS:
            return [DOC] if params["collection"] == 1 else []
        if sql == library.SQL_FIND:
            return [DOC] if 5 in params["ids"] else []
        return []

    monkeypatch.setattr(library, "query", query)
    monkeypatch.setattr(library, "CORPUS_ROOTS", (tmp_path / "corpus", PDFS))
    monkeypatch.setattr(library, "UPLOADS", tmp_path)
    monkeypatch.setattr(web, "UPLOADS", tmp_path)
    monkeypatch.setattr(web, "uploads", Uploads())
    monkeypatch.setattr(library, "uploads", web.uploads)
    monkeypatch.setattr(web, "retrieve", lambda question, k, doc_ids: [HIT])
    return TestClient(web.app, base_url="http://localhost")


def send(client, content: bytes, name="report.pdf", place=2, kind="application/pdf"):
    return client.post(
        f"/api/collections/{place}/documents",
        params={"name": name},
        content=content,
        headers={"content-type": kind},
    )


def test_page_and_its_files_load(client):
    page = client.get("/").text
    assert "Ask a question" in page
    assert "Nothing is sent anywhere" in page and "OpenAI" not in page
    assert "{{" not in page
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/style.css").status_code == 200


def test_documents_are_listed_by_name(client):
    result = client.get("/api/collections/1/documents").json()
    assert result == {
        "documents": [{"id": 5, "name": "01_employee_handbook", "pages": 9}],
        "uploads": [],
    }
    assert client.get("/api/collections/99/documents").status_code == 404


def test_answer_links_each_part_to_its_source(client, monkeypatch):
    page = page_with(QUOTE)
    cite = Citation(0, HANDBOOK.name, "handbook", page, page, QUOTE)
    segments = [
        Segment("You get 20 days.", [cite], "supported"),
        Segment(" Everyone loves it.", [], "unsupported", "No source says so."),
    ]
    monkeypatch.setattr(
        web, "ask", lambda q, hits, claude=False: Answer(hits, segments)
    )

    result = client.post(
        "/api/ask", json={"question": "How much leave?", "collection": 1}
    ).json()

    assert not result["refused"]
    assert [p["sources"] for p in result["parts"]] == [[1], []]
    assert [p["verified"] for p in result["parts"]] == [True, False]
    [source] = result["sources"]
    assert (source["document"], source["page"]) == (5, page)
    assert source["boxes"]


def test_refusal_offers_the_closest_pages(client, monkeypatch):
    monkeypatch.setattr(
        web, "ask", lambda q, hits, claude=False: Answer(hits, refused=True)
    )
    body = {"question": "Capital of France?", "collection": 1}
    result = client.post("/api/ask", json=body).json()
    assert result["refused"]
    assert result["closest"] == [
        {"document": 5, "name": "01_employee_handbook", "page": 1, "last": 9}
    ]


def test_search_stays_inside_the_collection(client, monkeypatch):
    seen = []
    monkeypatch.setattr(
        web, "ask", lambda q, hits, claude=False: Answer([], refused=True)
    )
    monkeypatch.setattr(web, "retrieve", lambda q, k, doc_ids: seen.append(doc_ids))

    def ask(collection, documents=()):
        body = {"question": "Leave?", "collection": collection}
        return client.post("/api/ask", json=body | {"documents": [*documents]})

    assert ask(1).status_code == 200
    assert ask(1, [5, 77]).status_code == 200
    assert seen == [[5], [5]]
    assert ask(1, [77]).status_code == 409  # someone else's document
    assert ask(2).status_code == 409  # nothing in it yet
    assert ask(99).status_code == 404
    assert len(seen) == 2


def test_follow_up_is_searched_and_answered_in_full(client, monkeypatch):
    full = "How much leave do part-time staff get?"
    seen = []
    monkeypatch.setattr(
        web, "stand_alone", lambda q, earlier: seen.append(earlier) or full
    )
    monkeypatch.setattr(web, "retrieve", lambda q, k, doc_ids: seen.append(q) or [HIT])
    monkeypatch.setattr(
        web,
        "ask",
        lambda q, hits, claude=False: seen.append(q) or Answer(hits, refused=True),
    )
    body = {"question": "And part-time?", "collection": 1, "earlier": ["Leave?"]}
    assert client.post("/api/ask", json=body).json()["question"] == full
    assert seen == [["Leave?"], full, full]


@pytest.mark.parametrize("question", ["", "   ", "x" * 2001])
def test_empty_or_huge_questions_are_rejected(client, question):
    body = {"question": question, "collection": 1}
    assert client.post("/api/ask", json=body).status_code == 422


def test_stopped_database_gives_a_useful_message(client, monkeypatch):
    def stopped(*args, **kwargs):
        raise psycopg.OperationalError("connection refused")

    monkeypatch.setattr(library, "query", stopped)
    response = client.get("/api/collections")
    assert response.status_code == 503
    assert "database is not running" in response.json()["detail"]
    assert "refused" not in response.text


def test_page_image(client):
    response = client.get("/api/documents/5/pages/1")
    assert response.headers["content-type"] == "image/png"
    assert response.content.startswith(b"\x89PNG")
    assert client.get("/api/documents/5/pages/999").status_code == 404
    assert client.get("/api/documents/5/pages/0").status_code == 404


@pytest.mark.parametrize("locked", [True, False])
def test_files_outside_their_folder_are_never_served(client, monkeypatch, locked):
    doc = DOC | {"filename": "../pyproject.toml", "locked": locked}
    monkeypatch.setattr(library, "query", lambda sql, params=None: [doc])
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


def test_upload_is_saved_and_queued(client, tmp_path):
    response = send(client, HANDBOOK.read_bytes(), name="My report.pdf")
    assert response.status_code == 202
    assert (tmp_path / "2" / "My report.pdf").read_bytes() == HANDBOOK.read_bytes()
    [waiting] = client.get("/api/collections/2/documents").json()["uploads"]
    assert (waiting["name"], waiting["state"]) == ("My report", "waiting")
    assert send(client, HANDBOOK.read_bytes(), "My report.pdf").status_code == 409


def test_unusable_files_are_refused_and_leave_nothing_behind(client, tmp_path):
    scan = PDFS / "09_scanned_calibration_certificates.pdf"
    assert "no readable text" in send(client, scan.read_bytes()).json()["detail"]
    assert "can't be opened" in send(client, b"not a pdf").json()["detail"]
    assert send(client, b"", kind="text/plain").status_code == 415
    assert not [p for p in tmp_path.rglob("*") if p.is_file()]


def test_huge_uploads_are_refused(client, monkeypatch, tmp_path):
    monkeypatch.setattr(web, "MAX_UPLOAD", 10)
    assert send(client, HANDBOOK.read_bytes()).status_code == 413
    assert not [p for p in tmp_path.rglob("*") if p.is_file()]


def test_collections_can_be_renamed(client, monkeypatch):
    fake = library.query

    def query(sql, params=None):
        if not sql.startswith("UPDATE collections"):
            return fake(sql, params)
        if params["name"] == "Taken":
            raise psycopg.errors.UniqueViolation
        return [params]

    monkeypatch.setattr(library, "query", query)

    def rename(name, place=2):
        return client.patch(f"/api/collections/{place}", json={"name": name})

    assert rename("  Case   notes ").json() == {"id": 2, "name": "Case notes"}
    assert "already a collection" in rename("Taken").json()["detail"]
    assert rename("   ").status_code == 422
    assert rename("Anything", place=99).status_code == 404


def test_evaluation_set_cannot_be_changed_from_the_app(client):
    assert send(client, HANDBOOK.read_bytes(), place=1).status_code == 403
    assert client.delete("/api/documents/5").status_code == 403
    assert client.delete("/api/collections/1").status_code == 403
    renamed = client.patch("/api/collections/1", json={"name": "Mine"})
    assert renamed.status_code == 403
    assert HANDBOOK.exists()


@pytest.mark.parametrize(
    ("given", "saved"),
    [
        ("report.pdf", "report.pdf"),
        ("../../etc/passwd", "passwd.pdf"),
        ("C:\\files\\Plan (final).PDF", "Plan (final).pdf"),
        ("..pdf", "document.pdf"),
        (".hidden.pdf", "hidden.pdf"),
        ("a:b*c?.pdf", "a_b_c_.pdf"),
        ("r\u00e9sum\u00e9.pdf", "r\u00e9sum\u00e9.pdf"),
    ],
)
def test_file_names_are_made_safe(given, saved):
    assert safe_name(given) == saved


def wait_until(done) -> None:
    end = time.monotonic() + 5
    while not done():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.01)


def test_failed_reads_are_reported_and_the_queue_carries_on(client, monkeypatch):
    replies = {"bad": "This one failed.", "good": ""}
    monkeypatch.setattr(web.uploads, "_read", lambda item: replies[item.path.stem])
    send(client, HANDBOOK.read_bytes(), "bad.pdf")
    send(client, HANDBOOK.read_bytes(), "good.pdf")
    web.uploads.start()

    def listed():
        return client.get("/api/collections/2/documents").json()["uploads"]

    wait_until(lambda: [u["state"] for u in listed()] == ["failed"])
    [failed] = listed()
    assert (failed["name"], failed["message"]) == ("bad", "This one failed.")
    client.delete(f"/api/uploads/{failed['id']}")
    assert listed() == []


def test_unfinished_uploads_are_picked_up_again(client, monkeypatch, tmp_path):
    for place, name in (("2", "waiting.pdf"), ("2", "done.pdf"), ("9", "orphan.pdf")):
        (tmp_path / place).mkdir(exist_ok=True)
        (tmp_path / place / name).write_bytes(b"")

    def query(sql, params=None):
        if "FROM documents" in sql:
            return [{"collection_id": 2, "filename": "done.pdf"}]
        return [{"id": 2}]

    monkeypatch.setattr(library, "query", query)
    web.uploads.resume()
    assert [u["name"] for u in web.uploads.list(2)] == ["waiting"]
    assert web.uploads.list(9) == []


def test_note_follows_the_models_that_are_set(client, monkeypatch):
    assert "Nothing is sent anywhere" in web.where_text_goes()
    monkeypatch.setattr(web.config, "CHECK_MODEL", "claude-test")
    assert "Anthropic" in web.where_text_goes()  # Claude still checks
    monkeypatch.setattr(web.config, "EMBED_LOCAL", False)
    assert "OpenAI" in web.where_text_goes()


def test_claude_answers_only_when_it_is_picked(client, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "key")
    used = []

    def ask(question, hits, claude):
        used.append(claude)
        return Answer(hits, refused=True)

    monkeypatch.setattr(web, "ask", ask)
    body = {"question": "How many?", "collection": 1}
    client.post("/api/ask", json=body)
    client.post("/api/ask", json=body | {"claude": True})
    assert used == [False, True]
    assert "Anthropic" in web.where_text_goes(claude=True)


def test_claude_needs_a_key(client, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    assert 'value="claude" disabled' in client.get("/").text
    body = {"question": "How many?", "collection": 1, "claude": True}
    reply = client.post("/api/ask", json=body)
    assert reply.status_code == 409
    assert "ANTHROPIC_API_KEY" in reply.json()["detail"]


def test_no_switch_when_the_settings_already_use_claude(client, monkeypatch):
    assert 'class="writer" hidden' not in client.get("/").text
    monkeypatch.setattr(web.config, "ANSWER_MODEL", "claude-test")
    assert 'class="writer" hidden' in client.get("/").text


def test_wrong_database_is_explained():
    error = psycopg.errors.DataException("different vector dimensions 1536 and 1024")
    status, text = explain(error)
    assert status == 503 and "different search model" in text


def test_a_chart_description_is_never_presented_as_a_quote(client, monkeypatch):
    text = "United States: about 40 models in 2024."
    cite = Citation(0, HANDBOOK.name, "handbook", 1, 1, text, chart=True)
    monkeypatch.setattr(
        web,
        "ask",
        lambda q, hits, claude=False: Answer(
            hits, [Segment("40.", [cite], "supported")]
        ),
    )
    body = {"question": "How many?", "collection": 1}
    [source] = client.post("/api/ask", json=body).json()["sources"]
    assert source["chart"] is True
    assert source["boxes"] == []

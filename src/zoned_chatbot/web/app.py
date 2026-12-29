"""The web app: one page, and the three requests it makes."""

import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import anthropic
import openai
import psycopg
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from psycopg.rows import dict_row
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from ..config import CORPUS_ROOT, DATABASE_URL, TOP_K
from ..pipelines.ask import Answer, ask
from ..retrieval.retrieve import retrieve
from .pages import locate, render

log = logging.getLogger("uvicorn.error")
STATIC = Path(__file__).parent / "static"

SQL_DOCUMENTS = """
    SELECT id, filename, page_count FROM documents ORDER BY filename
"""

SQL_FILENAME = """
    SELECT filename FROM documents WHERE id = %(id)s
"""

# The reranker is one model in memory, so answer one question at a time.
_ASKING = threading.Lock()


def _warm_up() -> None:
    """Load the reranker early, so the first question isn't slow."""
    from ..retrieval.rerank import score

    with _ASKING:
        score("ready?", ["ready"])
    log.info("Search model loaded")


@asynccontextmanager
async def lifespan(app: FastAPI):
    threading.Thread(target=_warm_up, daemon=True).start()
    yield


app = FastAPI(title="Zoned", lifespan=lifespan)

# There are no accounts, so only answer requests addressed to this computer. This
# also stops other websites reaching the app through a domain that points here.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
app.mount("/static", StaticFiles(directory=STATIC), name="static")


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    documents: list[int] = []  # ids to search; empty means all


def _problem(request: Request, exc: Exception) -> JSONResponse:
    """Say what went wrong in words that help. The details go to the terminal."""
    log.error("%s failed", request.url.path, exc_info=exc)
    if isinstance(exc, psycopg.OperationalError):
        status, text = 503, "The database is not running. Start it, then try again."
    elif isinstance(exc, (anthropic.AuthenticationError, openai.AuthenticationError)):
        status, text = 502, "An API key was rejected. Check the keys in your .env file."
    elif isinstance(exc, (anthropic.APIConnectionError, openai.APIConnectionError)):
        status, text = 502, "Could not reach the AI service. Check your connection."
    elif isinstance(exc, (anthropic.APIError, openai.APIError)):
        status, text = 502, "The AI service returned an error. Try again in a minute."
    else:
        status, text = 500, "Something went wrong. The terminal shows the details."
    return JSONResponse({"detail": text}, status)


for kind in (
    psycopg.OperationalError,
    anthropic.APIError,
    openai.APIError,
    RuntimeError,
    ValueError,
):
    app.add_exception_handler(kind, _problem)


def _query(sql: str, params: dict | None = None) -> list[dict]:
    with psycopg.connect(DATABASE_URL, row_factory=dict_row) as conn:
        return conn.execute(sql, params).fetchall()


def _pdf(filename: str) -> Path | None:
    """The PDF on disk, if it's still there and inside the corpus folder."""
    path = (CORPUS_ROOT / filename).resolve()
    inside = path.is_relative_to(CORPUS_ROOT.resolve())
    return path if inside and path.is_file() else None


def _readable(quote: str) -> str:
    """Drop the bars from table rows, and the odd gaps PDFs leave between words."""
    lines = []
    for line in quote.splitlines():
        if line.startswith("| ") and line.endswith(" |"):
            cells = [c.strip() for c in line.strip("|").split(" | ")]
            lines.append("   ".join(c for c in cells if c))
        else:
            lines.append(" ".join(line.split()))
    return "\n".join(lines).strip()


def to_json(answer: Answer) -> dict:
    sources = []
    for c in answer.sources:
        path = _pdf(c.filename)
        sources.append(
            {
                "document": answer.hits[c.hit]["doc_id"],
                "name": Path(c.filename).stem,
                "page": c.page,
                "pages": c.pages,
                "quote": _readable(c.quote),
                "boxes": locate(path, c.page, c.quote) if path else [],
            }
        )

    numbers = {c: n for n, c in enumerate(answer.sources, 1)}
    parts = [
        {
            "text": s.text,
            "sources": [numbers[c] for c in dict.fromkeys(s.citations)],
            "verified": s.verdict != "unsupported",
        }
        for s in answer.segments
    ]

    closest = []
    if answer.refused:
        seen = {(h["doc_id"], h["filename"], h["page"]): None for h in answer.hits}
        closest = [
            {"document": doc_id, "name": Path(filename).stem, "page": page}
            for doc_id, filename, page in list(seen)[:3]
        ]

    return {
        "refused": answer.refused,
        "parts": parts,
        "sources": sources,
        "closest": closest,
    }


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/documents")
def documents() -> list[dict]:
    return [
        {
            "id": d["id"],
            "name": Path(d["filename"]).stem,
            "pages": d["page_count"],
        }
        for d in _query(SQL_DOCUMENTS)
    ]


@app.get("/api/documents/{doc_id}/pages/{page}")
def page_image(doc_id: int, page: int) -> Response:
    found = _query(SQL_FILENAME, {"id": doc_id})
    path = _pdf(found[0]["filename"]) if found else None
    if path is None:
        raise HTTPException(404, "This PDF is no longer in the corpus folder.")
    try:
        image = render(path, page)
    except IndexError:
        raise HTTPException(404, "This page doesn't exist.") from None
    return Response(image, media_type="image/png")


@app.post("/api/ask")
def ask_question(body: Question) -> dict:
    question = body.question.strip()
    if not question:
        raise HTTPException(422, "Type a question first.")
    with _ASKING:
        hits = retrieve(question, k=TOP_K, doc_ids=body.documents or None)
        answer = ask(question, hits)
    return to_json(answer)


def main() -> None:
    uvicorn.run(app, host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()

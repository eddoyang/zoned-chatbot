"""The web app: one page, and the three requests it makes."""

import logging
import os
import tempfile
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .. import config
from ..config import TOP_K, UPLOADS
from ..pipelines.ask import Answer, ask
from ..pipelines.followup import stand_alone
from ..retrieval.retrieve import retrieve
from . import library
from .errors import KNOWN, explain
from .library import Refused, uploads
from .pages import locate, render

log = logging.getLogger("uvicorn.error")
STATIC = Path(__file__).parent / "static"
MAX_UPLOAD = 200 * 1024 * 1024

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
    uploads.start()
    try:
        uploads.resume()
    except KNOWN as exc:
        log.error("Could not check for unfinished uploads: %s", explain(exc)[1])
    yield
    uploads.stop()


app = FastAPI(title="Zoned", lifespan=lifespan)

# There are no accounts, so only answer requests addressed to this computer. This
# also stops other websites reaching the app through a domain that points here.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
app.mount("/static", StaticFiles(directory=STATIC), name="static")


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    collection: int
    documents: list[int] = []  # ids to search; empty means the whole collection
    # Earlier questions in full, oldest first, to make sense of a follow-up. Answers
    # are never sent back, so they can't become a source.
    earlier: list[Annotated[str, Field(max_length=10_000)]] = Field([], max_length=50)
    claude: bool = False  # Claude writes and checks this answer, not the local model


class CollectionName(BaseModel):
    name: str = Field(min_length=1, max_length=60)


def _problem(request: Request, exc: Exception) -> JSONResponse:
    log.error("%s failed", request.url.path, exc_info=exc)
    status, text = explain(exc)
    return JSONResponse({"detail": text}, status)


for kind in KNOWN:
    app.add_exception_handler(kind, _problem)


@app.exception_handler(Refused)
def _refused(request: Request, exc: Refused) -> JSONResponse:
    return JSONResponse({"detail": exc.message}, exc.status)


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
    docs = library.find(list({h["doc_id"] for h in answer.hits}))

    def place(hit: dict, page: int) -> dict:
        doc = docs.get(hit["doc_id"], {})
        return {
            "document": hit["doc_id"],
            "name": Path(hit["filename"]).stem,
            "page": page,
            "last": doc.get("page_count") or page,
        }

    sources = []
    for c in answer.sources:
        hit = answer.hits[c.hit]
        doc = docs.get(hit["doc_id"])
        path = library.pdf_path(doc) if doc else None
        sources.append(
            place(hit, c.page)
            | {
                "pages": c.pages,
                "quote": _readable(c.quote),
                "chart": c.chart,
                "boxes": locate(path, c.page, c.quote) if path and not c.chart else [],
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
        pages = {(h["doc_id"], h["page"]): h for h in reversed(answer.hits)}
        closest = [place(h, h["page"]) for h in reversed(pages.values())][:3]

    return {
        "refused": answer.refused,
        "parts": parts,
        "sources": sources,
        "closest": closest,
    }


def can_switch() -> bool:
    """Whether the page offers Claude. Not if the settings already use it."""
    return not config.ANSWER_MODEL.startswith("claude-")


def where_text_goes(claude: bool = False) -> str:
    """Which services see the documents, going by the models that are used."""
    models = (config.ANSWER_MODEL, config.CHECK_MODEL, config.REWRITE_MODEL)
    claude = claude or any(m.startswith("claude-") for m in models)
    if config.EMBED_LOCAL and not claude:
        return (
            "Nothing is sent anywhere. PDF files, their text, your questions and the "
            "answers all stay on this computer."
        )

    out = ["PDF files stay on this computer."]
    if not config.EMBED_LOCAL:
        out.append(
            "Their text is sent to OpenAI when you add them, and so are your questions."
        )
    if claude:
        out.append(
            "Your questions, and the passages found for each one, are sent to "
            "Anthropic."
        )
    return " ".join(out)


@app.get("/", include_in_schema=False)
def index() -> HTMLResponse:
    page = (STATIC / "index.html").read_text(encoding="utf-8")
    values = {
        "where": where_text_goes(),
        "where-claude": where_text_goes(claude=True),
        "switch": "" if can_switch() else "hidden",
        "claude": '<option value="claude">Claude (faster)</option>'
        if os.environ.get("ANTHROPIC_API_KEY")
        else '<option value="claude" disabled>Claude, needs a key in .env</option>',
    }
    for name, value in values.items():
        page = page.replace("{{" + name + "}}", value)
    return HTMLResponse(page)


@app.get("/api/collections")
def list_collections() -> list[dict]:
    return library.query(library.SQL_COLLECTIONS)


@app.post("/api/collections", status_code=201)
def create_collection(body: CollectionName) -> dict:
    return library.create_collection(body.name)


@app.patch("/api/collections/{collection_id}")
def rename_collection(collection_id: int, body: CollectionName) -> dict:
    return library.rename_collection(collection_id, body.name)


@app.delete("/api/collections/{collection_id}", status_code=204)
def delete_collection(collection_id: int) -> None:
    library.delete_collection(collection_id)


@app.get("/api/collections/{collection_id}/documents")
def list_documents(collection_id: int) -> dict:
    library.collection(collection_id)
    # Uploads first, so one that finishes in between is in at least one list
    waiting = uploads.list(collection_id)
    rows = library.query(library.SQL_DOCUMENTS, {"collection": collection_id})
    documents = [
        {"id": d["id"], "name": Path(d["filename"]).stem, "pages": d["page_count"]}
        for d in rows
    ]
    done = {d["name"] for d in documents}
    waiting = [u for u in waiting if u["name"] not in done]
    return {"documents": documents, "uploads": waiting}


@app.post("/api/collections/{collection_id}/documents", status_code=202)
async def upload_document(collection_id: int, name: str, request: Request) -> dict:
    """The body is the PDF itself. Reading it happens later, in the background."""
    # Browsers let any website send plain bodies here, but not this type
    if request.headers.get("content-type") != "application/pdf":
        raise Refused(415, "Only PDF files can be added.")
    await run_in_threadpool(library.editable, collection_id)

    # Write to a temporary file first, so a broken upload never looks finished
    UPLOADS.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=UPLOADS, suffix=".part", delete=False) as f:
        received = Path(f.name)
        try:
            size = 0
            async for block in request.stream():
                size += len(block)
                if size > MAX_UPLOAD:
                    raise Refused(413, "This file is larger than 200 MB.")
                f.write(block)
            f.flush()
            return await run_in_threadpool(uploads.add, collection_id, name, received)
        finally:
            received.unlink(missing_ok=True)


@app.delete("/api/uploads/{upload_id}", status_code=204)
def dismiss_upload(upload_id: int) -> None:
    uploads.dismiss(upload_id)


@app.delete("/api/documents/{doc_id}", status_code=204)
def delete_document(doc_id: int) -> None:
    library.delete_document(doc_id)


@app.get("/api/documents/{doc_id}/pages/{page}")
def page_image(doc_id: int, page: int) -> Response:
    doc = library.find([doc_id]).get(doc_id)
    path = library.pdf_path(doc) if doc else None
    if path is None:
        raise HTTPException(404, "This PDF is no longer available.")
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

    if body.claude and not os.environ.get("ANTHROPIC_API_KEY"):
        raise HTTPException(409, "To use Claude, add ANTHROPIC_API_KEY to .env.")

    library.collection(body.collection)
    rows = library.query(library.SQL_DOCUMENTS, {"collection": body.collection})
    ids = [d["id"] for d in rows]
    if not ids:
        raise HTTPException(409, "Add a document to this collection first.")
    if body.documents:
        # Only ever this collection's documents, whatever the request says
        ids = [i for i in ids if i in body.documents]
        if not ids:
            raise HTTPException(409, "Those documents are no longer here.")

    question = stand_alone(question, body.earlier)
    with _ASKING:
        hits = retrieve(question, k=TOP_K, doc_ids=ids)
        answer = ask(question, hits, claude=body.claude)
    return {"question": question} | to_json(answer)


def main() -> None:
    uvicorn.run(app, host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()

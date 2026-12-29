"""Collections, the PDFs in them, and the queue of uploads waiting to be read."""

import hashlib
import itertools
import json
import logging
import queue
import re
import shutil
import subprocess
import sys
import threading
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import psycopg
import pypdfium2 as pdfium
from psycopg.rows import dict_row

from ..config import CORPUS_ROOTS, DATABASE_URL, UPLOADS
from ..ingestion.cache import forget
from .pages import PDFIUM

log = logging.getLogger("uvicorn.error")

SQL_COLLECTIONS = """
    SELECT k.id, k.name, k.locked, count(d.id) AS documents
    FROM collections k
    LEFT JOIN documents d ON d.collection_id = k.id
    GROUP BY k.id
    ORDER BY k.locked, k.name
"""

SQL_DOCUMENTS = """
    SELECT id, filename, page_count FROM documents
    WHERE collection_id = %(collection)s
    ORDER BY filename
"""

SQL_FIND = """
    SELECT d.id, d.filename, d.page_count, d.content_hash, d.collection_id, k.locked
    FROM documents d
    JOIN collections k ON k.id = d.collection_id
    WHERE d.id = ANY(%(ids)s)
"""


class Refused(Exception):
    """The request can't be done. The message is for the person using the app."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def query(sql: str, params: dict | None = None) -> list[dict]:
    with psycopg.connect(DATABASE_URL, row_factory=dict_row) as conn:
        cur = conn.execute(sql, params)
        return cur.fetchall() if cur.description else []


# Collections


def collection(collection_id: int) -> dict:
    rows = query(
        "SELECT id, name, locked FROM collections WHERE id = %(id)s",
        {"id": collection_id},
    )
    if not rows:
        raise Refused(404, "This collection no longer exists.")
    return rows[0]


def editable(collection_id: int) -> dict:
    found = collection(collection_id)
    if found["locked"]:
        raise Refused(403, f"{found['name']} can't be changed from the app.")
    return found


def _save_name(sql: str, name: str, **params) -> dict:
    name = " ".join(name.split())
    if not name:
        raise Refused(422, "Give the collection a name.")
    try:
        rows = query(sql, params | {"name": name})
    except psycopg.errors.UniqueViolation:
        raise Refused(409, f"There is already a collection called {name}.") from None
    if not rows:
        raise Refused(404, "This collection no longer exists.")
    return rows[0]


def create_collection(name: str) -> dict:
    return _save_name(
        "INSERT INTO collections (name) VALUES (%(name)s) RETURNING id, name", name
    )


def rename_collection(collection_id: int, name: str) -> dict:
    editable(collection_id)
    return _save_name(
        "UPDATE collections SET name = %(name)s WHERE id = %(id)s RETURNING id, name",
        name,
        id=collection_id,
    )


def delete_collection(collection_id: int) -> None:
    editable(collection_id)
    if uploads.busy(collection_id):
        raise Refused(409, "Wait until its documents have finished being added.")
    hashes = query(
        "SELECT content_hash FROM documents WHERE collection_id = %(id)s",
        {"id": collection_id},
    )
    # Deleting the collection deletes its documents, chunks and pages too
    query("DELETE FROM collections WHERE id = %(id)s", {"id": collection_id})
    uploads.forget(collection_id)
    shutil.rmtree(UPLOADS / str(collection_id), ignore_errors=True)
    for row in hashes:
        _drop_cache(row["content_hash"])


# Documents


def pdf_path(doc: dict) -> Path | None:
    """The PDF on disk, if it's still there and inside its own folder."""
    uploaded = UPLOADS / str(doc["collection_id"])
    for folder in CORPUS_ROOTS if doc["locked"] else (uploaded,):
        path = (folder / doc["filename"]).resolve()
        if path.is_relative_to(folder.resolve()) and path.is_file():
            return path
    return None


def find(ids: list[int]) -> dict[int, dict]:
    return {d["id"]: d for d in query(SQL_FIND, {"ids": ids})}


def delete_document(doc_id: int) -> None:
    doc = find([doc_id]).get(doc_id)
    if doc is None:
        raise Refused(404, "This document has already been removed.")
    editable(doc["collection_id"])
    path = pdf_path(doc)
    query("DELETE FROM documents WHERE id = %(id)s", {"id": doc_id})
    if path:
        path.unlink(missing_ok=True)
    _drop_cache(doc["content_hash"])


def _drop_cache(content_hash: str) -> None:
    """A removed PDF's text shouldn't stay behind, unless another copy needs it."""
    used = query(
        "SELECT 1 FROM documents WHERE content_hash = %(hash)s LIMIT 1",
        {"hash": content_hash},
    )
    if not used:
        forget(content_hash)


# Uploads


def safe_name(name: str) -> str:
    """A plain file name: no folders, no hidden files, nothing odd."""
    stem = re.split(r"[/\\]", unicodedata.normalize("NFC", name))[-1]
    stem = re.sub(r"\.pdf$", "", stem, flags=re.IGNORECASE)
    stem = re.sub(r"[^\w .()-]", "_", stem).strip(" .")[:120]
    return f"{stem or 'document'}.pdf"


def check_pdf(path: Path) -> None:
    """Catch files that can't work now, not after minutes of reading."""
    try:
        with PDFIUM, pdfium.PdfDocument(path) as pdf:
            for i in range(len(pdf)):
                if pdf[i].get_textpage().get_text_range().strip():
                    return
    except pdfium.PdfiumError:
        raise Refused(
            422, "This file can't be opened. It may be damaged or need a password."
        ) from None
    raise Refused(
        422, "This PDF has no readable text. It may be a scan, which can't be used yet."
    )


@dataclass
class Upload:
    id: int
    collection: int
    path: Path
    state: str = "waiting"  # waiting | reading | failed
    message: str = ""


class Uploads:
    """Reads uploads one at a time. A finished one becomes a document and goes."""

    def __init__(self) -> None:
        self._items: dict[int, Upload] = {}
        self._ids = itertools.count(1)
        self._lock = threading.Lock()
        self._queue: queue.Queue[Upload] = queue.Queue()
        self._process: subprocess.Popen | None = None
        self._stopping = False

    def start(self) -> None:
        self._stopping = False
        threading.Thread(target=self._work, daemon=True).start()

    def stop(self) -> None:
        """Give up the current file but keep it, so resume() picks it up again."""
        self._stopping = True
        if self._process:
            self._process.terminate()

    def resume(self) -> None:
        """Queue PDFs that were still waiting when the app last stopped."""
        done = {
            (d["collection_id"], d["filename"])
            for d in query("SELECT collection_id, filename FROM documents")
        }
        known = {k["id"] for k in query("SELECT id FROM collections WHERE NOT locked")}
        for path in sorted(UPLOADS.glob("*/*.pdf")):
            if not path.parent.name.isdecimal():
                continue
            place = int(path.parent.name)
            if place in known and (place, path.name) not in done:
                self._add(place, path)

    def add(self, collection_id: int, name: str, received: Path) -> dict:
        """Check a received file, move it into place and queue it."""
        check_pdf(received)
        digest = hashlib.sha256(received.read_bytes()).hexdigest()
        same = query(
            "SELECT filename FROM documents "
            "WHERE collection_id = %(id)s AND content_hash = %(hash)s",
            {"id": collection_id, "hash": digest},
        )
        if same:
            raise Refused(409, f"This PDF is already here as {same[0]['filename']}.")

        path = UPLOADS / str(collection_id) / safe_name(name)
        with self._lock:
            if path.exists():
                raise Refused(
                    409, f"{path.name} is already here. Remove it first to replace it."
                )
            path.parent.mkdir(parents=True, exist_ok=True)
            received.replace(path)
        return self.describe(self._add(collection_id, path))

    def _add(self, collection_id: int, path: Path) -> Upload:
        with self._lock:
            item = Upload(next(self._ids), collection_id, path)
            self._items[item.id] = item
        self._queue.put(item)
        return item

    @staticmethod
    def describe(item: Upload) -> dict:
        return {
            "id": item.id,
            "name": item.path.stem,
            "state": item.state,
            "message": item.message,
        }

    def list(self, collection_id: int) -> list[dict]:
        with self._lock:
            return [
                self.describe(i)
                for i in self._items.values()
                if i.collection == collection_id
            ]

    def busy(self, collection_id: int) -> bool:
        return any(i["state"] != "failed" for i in self.list(collection_id))

    def dismiss(self, upload_id: int) -> None:
        with self._lock:
            item = self._items.get(upload_id)
            if item and item.state == "failed":
                del self._items[upload_id]

    def forget(self, collection_id: int) -> None:
        with self._lock:
            self._items = {
                i: u for i, u in self._items.items() if u.collection != collection_id
            }

    def _work(self) -> None:
        while True:
            item = self._queue.get()
            item.state = "reading"
            try:
                message = self._read(item)
            except Exception:  # keep the queue going whatever happens
                log.exception("Reading %s failed", item.path.name)
                message = "Something went wrong. The terminal shows the details."

            if self._stopping:
                return
            if message and not self._exists(item):
                # Delete the file, so it isn't tried again and can be re-uploaded
                item.path.unlink(missing_ok=True)
                item.message, item.state = message, "failed"
            else:
                with self._lock:
                    self._items.pop(item.id, None)

    @staticmethod
    def _exists(item: Upload) -> bool:
        try:
            rows = query(
                "SELECT 1 FROM documents "
                "WHERE collection_id = %(id)s AND filename = %(name)s",
                {"id": item.collection, "name": item.path.name},
            )
        except psycopg.Error:
            return False
        return bool(rows)

    def _read(self, item: Upload) -> str:
        """Read it in a new process. Returns what went wrong, or nothing if it worked."""
        log.info("Reading %s", item.path.name)
        self._process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "zoned_chatbot.scripts",
                str(item.collection),
                str(item.path),
            ],
            stdout=subprocess.PIPE,
            text=True,
            # Ctrl+C in the terminal should reach the app, which then stops this
            start_new_session=True,
        )
        output, _ = self._process.communicate()
        lines = output.strip().splitlines()
        if self._process.returncode or not lines:
            return "Reading this PDF stopped unexpectedly. It may be too large."
        reply = json.loads(lines[-1])
        return "" if reply["ok"] else reply["message"]


uploads = Uploads()

"""Reads one uploaded PDF, in a process of its own.

Docling needs a lot of memory and time. Apart from the app, it can't slow down
questions, and the memory is given back when it finishes.

Usage: python -m zoned_chatbot.web.worker COLLECTION_ID PATH
The last line printed is JSON: {"ok": true} or {"ok": false, "message": "..."}
"""

import json
import sys
import traceback
from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from ..config import DATABASE_URL
from ..pipelines.ingest import ingest_one
from .errors import explain


def main() -> None:
    collection_id, path = int(sys.argv[1]), Path(sys.argv[2])
    try:
        with psycopg.connect(
            DATABASE_URL, autocommit=True, row_factory=dict_row
        ) as conn:
            register_vector(conn)
            result = ingest_one(conn, path, path.parent, collection_id=collection_id)
        ok = result.status in ("ingested", "replaced", "skipped", "renamed")
        message = "" if ok else f"Could not add this document: {result.detail}."
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        ok, message = False, explain(exc)[1]

    print(json.dumps({"ok": ok, "message": message}))


if __name__ == "__main__":
    main()

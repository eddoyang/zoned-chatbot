"""Every command that starts Zoned.

uv run zoned-app                    # the web app, at http://127.0.0.1:8000
uv run zoned-chatbot "QUESTION"     # ask one question in the terminal
uv run zoned-ingest corpus          # add a folder of PDFs, or one PDF
uv run zoned-ingest --list          # show what's been added

pyproject.toml gives each function its command name. Each one imports what it needs
when it runs, so the app doesn't load the PDF reader, which takes a lot of memory.
"""

import argparse
import json
import sys
import traceback
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .pipelines.ask import Answer
    from .pipelines.ingest import Result

SQL_LIST = """
    SELECT d.id, k.name AS collection, d.filename, d.page_count,
            count(c.id) AS chunks, min(c.page) AS lo, max(c.page) AS hi
    FROM documents d
    JOIN collections k ON k.id = d.collection_id
    LEFT JOIN chunks c ON c.doc_id = d.id
    GROUP BY d.id, k.id
    ORDER BY k.id, d.filename
"""


def app() -> None:
    """zoned-app"""
    import uvicorn

    from .web.app import app as web_app

    uvicorn.run(web_app, host="127.0.0.1", port=8000)


def ask() -> None:
    """zoned-chatbot"""
    from .pipelines.ask import ask as answer

    print(show(answer(" ".join(sys.argv[1:]))))


def show(answer: "Answer") -> str:
    """The answer, then the passages to check it against."""
    lines = [answer.text]

    if answer.refused:
        if answer.hits:
            lines += ["", "Closest passages found:"]
            for h in answer.hits[:3]:
                preview = " ".join(h["content"].split())[:100]
                lines.append(f"  {h['filename']}, p.{h['page']}: {preview}...")
        return "\n".join(lines)

    if answer.sources:
        lines += ["", "Sources:"]
        for n, c in enumerate(answer.sources, 1):
            quote = " ".join(c.quote.split())
            quote = quote if len(quote) <= 300 else quote[:300] + "..."
            if c.chart:
                lines.append(
                    f"  [{n}] {c.filename}, {c.pages}, described from a chart: {quote}"
                )
            else:
                lines.append(f'  [{n}] {c.filename}, {c.pages}: "{quote}"')

    doubts = [s for s in answer.segments if s.verdict == "unsupported"]
    if doubts:
        lines += ["", "Unverified, so check these yourself:"]
        lines += [f'  "{s.text.strip()}" - {s.reason}' for s in doubts]
    return "\n".join(lines)


def ingest() -> None:
    """zoned-ingest"""
    ap = argparse.ArgumentParser(prog="zoned-ingest")
    ap.add_argument("path", nargs="?", type=Path, help="PDF or directory")
    ap.add_argument(
        "--replace",
        action="store_true",
        help="re-ingest documents whose content has changed",
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="drop the evaluation set and re-ingest it from scratch",
    )
    ap.add_argument("--list", action="store_true", help="show what's ingested")
    args = ap.parse_args()

    if args.list:
        list_docs()
        return

    if args.path is None:
        ap.error("path is required unless --list")

    if args.force and not args.path.is_dir():
        ap.error("--force only applies to a directory")

    from .pipelines.ingest import connect, ingest_dir, ingest_one

    if args.path.is_dir():
        summarize(ingest_dir(args.path, replace=args.replace, force=args.force))
    else:
        root = args.path.resolve().parent
        with connect() as conn:
            result = ingest_one(conn, args.path, root, replace=args.replace)

        print(f"{result.status:9} {result.rel} {result.detail}")


def summarize(results: "list[Result]") -> None:
    counts = Counter(r.status for r in results)
    print("  ·  ".join(f"{status} {n}" for status, n in sorted(counts.items())))

    if counts["failed"]:
        sys.exit(1)


def list_docs() -> None:
    import psycopg
    from psycopg.rows import dict_row

    from .config import DATABASE_URL

    with psycopg.connect(DATABASE_URL, row_factory=dict_row) as conn:
        rows = conn.execute(SQL_LIST).fetchall()

    if not rows:
        print("No documents ingested")
        return

    print(
        f"{'id':>4}  {'collection':<16} {'filename':<32} "
        f"{'pages':>6} {'chunks':>7} {'lo':>4} {'hi':>5}"
    )
    for r in rows:
        print(
            f"{r['id']:>4}  {r['collection']:<16} {r['filename']:<32} "
            f"{r['page_count'] or 0:>6} "
            f"{r['chunks']:>7} {r['lo'] or 0:>4} {r['hi'] or 0:>5}"
        )


def read_upload() -> None:
    """Read one uploaded PDF. The app runs this itself, in a process of its own.

    Reading a PDF needs a lot of memory and time. Apart from the app, it can't slow
    down questions, and the memory is given back when it finishes.

    Usage: python -m zoned_chatbot.scripts COLLECTION_ID PATH
    The last line printed is JSON: {"ok": true} or {"ok": false, "message": "..."}
    """
    from .pipelines.ingest import connect, ingest_one
    from .web.errors import explain

    collection_id, path = int(sys.argv[1]), Path(sys.argv[2])
    try:
        with connect() as conn:
            result = ingest_one(conn, path, path.parent, collection_id=collection_id)
        ok = result.status in ("ingested", "replaced", "skipped", "renamed")
        message = "" if ok else f"Could not add this document: {result.detail}."
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        ok, message = False, explain(exc)[1]

    print(json.dumps({"ok": ok, "message": message}))


# Only the app runs this file directly. The commands above have their own names.
if __name__ == "__main__":
    read_upload()

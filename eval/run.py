"""Score Zoned against the golden set.

uv run python eval/run.py NAME                       # full run, saved to eval/runs/
uv run python eval/run.py phase4/NAME                # the same, in a phase's folder
uv run python eval/run.py NAME --mode hybrid         # switch off later steps
uv run python eval/run.py NAME --retrieval-only      # skip answers: quick, nearly free
uv run python eval/run.py NAME --golden FILE         # use another golden set
uv run python eval/run.py NAME --hits RUN.json       # reuse a run's passages, no search
uv run python eval/run.py NAME --hits RUN.json --top 3   # and only the best 3 of them
uv run python eval/run.py --compare OLD.json NEW.json

Modes: dense (Phase 2's method), hybrid (+ keywords), rerank (+ reranker, default).
Citations are checked by code and a second model, and refusals are counted.
Whether an answer is *right* still needs hand grading with grade.py --run FILE.
"""

import argparse
import json
import statistics
import time
from dataclasses import asdict
from pathlib import Path

import psycopg
from psycopg.rows import dict_row

from zoned_chatbot import config
from zoned_chatbot.pipelines.ask import ask
from zoned_chatbot.pipelines.followup import stand_alone
from zoned_chatbot.retrieval.retrieve import MODES, retrieve

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "eval/runs"
GOLDEN = ROOT / "eval/golden_set.jsonl"
SETTINGS = (
    "EMBED_MODEL",
    "ANSWER_MODEL",
    "CHECK_MODEL",
    "REWRITE_MODEL",
    "MIN_RERANK",
    "RERANK_MODEL",
    "CHUNK_TOKENS",
    "CHUNK_OVERLAP",
    "TOP_K",
    "POOL_SIZE",
    "RERANK_POOL",
)


def checks(row: dict) -> dict[str, bool]:
    """What can be scored without judging the answer."""
    hits = row.get("hits") or []
    docs = set(row["expected_docs"] or [])

    def has_page(h: dict) -> bool:
        # Older runs recorded only the page a chunk starts on
        pages = h.get("pages") or [h["page"]]
        return h["doc"] in docs and row["expected_page"] in pages

    out = {
        "right doc first": bool(hits) and hits[0]["doc"] in docs,
        "right doc in top k": any(h["doc"] in docs for h in hits),
    }
    # The synthetic golden set doesn't record pages
    if row["expected_page"] is not None:
        out["right page in top k"] = any(has_page(h) for h in hits)
    return out


def load(path: Path) -> dict[str, dict]:
    """Answerable rows by id, judged against the golden set as it is now."""
    data = json.loads(path.read_text())
    rows, source = data, GOLDEN
    if isinstance(data, dict):
        rows = data["results"]
        source = ROOT / data["config"].get("golden", GOLDEN)
    gold = {r["id"]: r for r in golden(source)}
    return {
        r["id"]: r
        | {k: gold[r["id"]].get(k) for k in ("expected_docs", "expected_page")}
        for r in rows
        if r["type"] != "refusal" and r["id"] in gold
    }


def golden(path: Path) -> list[dict]:
    lines = path.read_text().splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    return [r for r in rows if r["type"] != "expected_fail"]


def summarize(path: Path) -> None:
    scored = [checks(r) for r in load(path).values()]
    for name in ("right doc first", "right doc in top k", "right page in top k"):
        found = [s[name] for s in scored if name in s]
        if found:
            print(f"  {name:<22} {sum(found)}/{len(found)}")

    rows = json.loads(path.read_text())["results"]
    for r in rows:
        if "searched_for" in r:
            print(f"  {r['id']}: {r['question']!r} -> {r['searched_for']!r}")
    if "refused" not in rows[0]:
        return

    unanswerable = [r["refused"] for r in rows if r["type"] == "refusal"]
    answerable = [r["refused"] for r in rows if r["type"] != "refusal"]
    print(f"  {'correctly refused':<22} {sum(unanswerable)}/{len(unanswerable)}")
    print(f"  {'wrongly refused':<22} {sum(answerable)}/{len(answerable)}")

    if "seconds" in rows[0]:
        waits = [r["seconds"] for r in rows]
        print(f"  {'seconds to answer':<22} {statistics.median(waits):.0f} median")

    claims = [
        (r["id"], s) for r in rows for s in r["segments"] if s["verdict"] != "no_claim"
    ]
    # A claim can also rest on a citation elsewhere in its sentence
    cited = sum(bool(s["citations"]) or s["verdict"] == "supported" for _, s in claims)
    print(f"  {'claims cited':<22} {cited}/{len(claims)}")
    doubts = [(i, s) for i, s in claims if s["verdict"] == "unsupported"]
    print(f"  {'claims supported':<22} {len(claims) - len(doubts)}/{len(claims)}")
    for i, s in doubts:
        print(f"    {i}: {s['text'].strip()[:90]!r}\n      {s['reason']}")


def compare(old: Path, new: Path) -> None:
    a, b = load(old), load(new)
    shared = [i for i in a if i in b]
    if not shared:
        raise SystemExit("These runs have no questions in common.")
    print(f"{old.stem} -> {new.stem}, {len(shared)} answerable questions\n")

    for name in checks(a[shared[0]]):
        was = {i for i in shared if checks(a[i])[name]}
        now = {i for i in shared if checks(b[i])[name]}
        print(f"{name:<22} {len(was)} -> {len(now)}")
        if now - was:
            print(f"    better: {', '.join(sorted(now - was))}")
        if was - now:
            print(f"    worse:  {', '.join(sorted(was - now))}")


SQL_SAVED = """
    SELECT c.id, c.content, c.context, c.page, c.chunk_type, d.title, d.filename,
           ARRAY(
               SELECT ARRAY[p.page, p.char_start - c.char_start]
               FROM pages p
               WHERE p.doc_id = c.doc_id
                 AND p.char_start > c.char_start AND p.char_start < c.char_end
               ORDER BY p.char_start
           ) AS page_breaks
    FROM chunks c
    JOIN documents d ON d.id = c.doc_id
    WHERE c.id = ANY(%(ids)s)
"""


def saved_hits(path: Path, top: int) -> dict[str, list[dict]]:
    """The passages an earlier run found, so answers are compared on the same ones."""
    data = json.loads(path.read_text())
    if data["config"]["embed_model"] != config.EMBED_MODEL:
        raise SystemExit(f"{path.name} used {data['config']['embed_model']}")

    out = {}
    with psycopg.connect(config.DATABASE_URL, row_factory=dict_row) as conn:
        for r in data["results"]:
            old = r["hits"][:top]
            ids = [h["chunk_id"] for h in old]
            found = {c["id"]: c for c in conn.execute(SQL_SAVED, {"ids": ids})}
            for h in old:
                chunk = found.get(h["chunk_id"])
                if not chunk or (chunk["filename"], chunk["page"]) != (
                    h["doc"],
                    h["page"],
                ):
                    raise SystemExit(f"{path.name} doesn't match this database")
            out[r["id"]] = [h | found[h["chunk_id"]] for h in old]
    return out


def run(
    name: str,
    mode: str,
    retrieval_only: bool,
    source: Path,
    hits_from: Path | None = None,
    top: int = config.TOP_K,
) -> None:
    source = source.resolve()
    rows = golden(source)
    out_path = RUNS / f"{name}.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} already exists. Pick a new name.")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    partial = RUNS / f"{name}.partial.json"

    settings = {s.lower(): getattr(config, s) for s in SETTINGS}
    settings |= {
        "mode": mode,
        "retrieval_only": retrieval_only,
        "golden": str(source.relative_to(ROOT)),
    }

    saved = None
    if hits_from:
        saved = saved_hits(hits_from, top)
        settings |= {"hits_from": hits_from.name, "top_k": top}

    out: list[dict] = []
    for n, r in enumerate(rows, 1):
        rec = {
            "id": r["id"],
            "type": r["type"],
            "question": r["question"],
            "expected": r.get("expected_answer"),
            "expected_docs": r.get("expected_docs"),
            "expected_page": r.get("expected_page"),
        }

        try:
            question = stand_alone(r["question"], r.get("earlier", []))
            if r.get("earlier"):
                rec["earlier"], rec["searched_for"] = r["earlier"], question
            hits = saved[r["id"]] if saved else retrieve(question, mode=mode)
            rec["hits"] = [
                {
                    "doc": h["filename"],
                    "page": h["page"],
                    "pages": [h["page"], *(p for p, _ in h["page_breaks"])],
                    "distance": round(h["distance"], 4),
                    "dense_rank": h["dense_rank"],
                    "sparse_rank": h["sparse_rank"],
                    "rerank_score": h.get("rerank_score"),
                    "chunk_id": h["id"],
                }
                for h in hits
            ]
            if not retrieval_only:
                start = time.monotonic()
                answer = ask(question, hits)
                rec["seconds"] = round(time.monotonic() - start, 1)
                rec["answer"] = answer.text
                rec["refused"] = answer.refused
                rec["raw"] = answer.raw
                rec["segments"] = [asdict(s) for s in answer.segments]
        except Exception as exc:  # noqa: BLE001
            rec["error"] = f"{type(exc).__name__}: {exc}"
            print(f"failed {r['id']}: {rec['error']}")

        out.append(rec)
        partial.write_text(json.dumps({"config": settings, "results": out}, indent=2))
        print(f"\r{n}/{len(rows)}", end="", flush=True)

    print()
    errors = sum("error" in r for r in out)
    if errors:
        raise SystemExit(f"{errors}/{len(out)} questions failed. Left in {partial}")

    partial.rename(out_path)
    print(f"saved {out_path.relative_to(ROOT)}")
    summarize(out_path)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("name", nargs="?", help="name for this run")
    ap.add_argument("--mode", choices=MODES, default="rerank")
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--golden", type=Path, default=GOLDEN, help="golden set to use")
    ap.add_argument("--hits", type=Path, metavar="RUN", help="reuse its passages")
    ap.add_argument("--top", type=int, default=config.TOP_K, help="with --hits")
    ap.add_argument("--compare", nargs=2, type=Path, metavar=("OLD", "NEW"))
    args = ap.parse_args()

    if args.compare:
        compare(*args.compare)
    elif args.name:
        run(
            args.name,
            args.mode,
            args.retrieval_only,
            args.golden,
            args.hits,
            args.top,
        )
    else:
        ap.error("give the run a name, or use --compare")


if __name__ == "__main__":
    main()

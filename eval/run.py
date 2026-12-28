"""Score Zoned against the golden set.

uv run python eval/run.py NAME                       # full run, saved to eval/runs/
uv run python eval/run.py NAME --mode hybrid         # switch off later steps
uv run python eval/run.py NAME --retrieval-only      # skip Claude: quick and nearly free
uv run python eval/run.py --compare OLD.json NEW.json

Modes: dense (Phase 2's method), hybrid (+ keywords), rerank (+ reranker, default).
Whether an answer is *right* still needs hand grading with grade.py --run FILE.
"""

import argparse
import json
from pathlib import Path

from zoned_chatbot import config
from zoned_chatbot.ask import ask
from zoned_chatbot.retrieve import MODES, retrieve

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "eval/runs"
GOLDEN = ROOT / "eval/golden_set.jsonl"
SETTINGS = (
    "EMBED_MODEL",
    "ANSWER_MODEL",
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

    return {
        "right doc first": bool(hits) and hits[0]["doc"] in docs,
        "right doc in top k": any(h["doc"] in docs for h in hits),
        "right page in top k": any(has_page(h) for h in hits),
    }


def load(path: Path) -> dict[str, dict]:
    """Answerable rows by id, judged against the current golden set."""
    data = json.loads(path.read_text())
    rows = data["results"] if isinstance(data, dict) else data
    gold = {r["id"]: r for r in golden()}
    return {
        r["id"]: r
        | {k: gold[r["id"]].get(k) for k in ("expected_docs", "expected_page")}
        for r in rows
        if r["type"] != "refusal" and r["id"] in gold
    }


def golden() -> list[dict]:
    lines = GOLDEN.read_text().splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    return [r for r in rows if r["type"] != "expected_fail"]


def summarize(path: Path) -> None:
    scored = [checks(r) for r in load(path).values()]
    for name in scored[0]:
        print(f"  {name:<22} {sum(s[name] for s in scored)}/{len(scored)}")


def compare(old: Path, new: Path) -> None:
    a, b = load(old), load(new)
    shared = [i for i in a if i in b]
    print(f"{old.stem} -> {new.stem}, {len(shared)} answerable questions\n")

    for name in checks(a[shared[0]]):
        was = {i for i in shared if checks(a[i])[name]}
        now = {i for i in shared if checks(b[i])[name]}
        print(f"{name:<22} {len(was)} -> {len(now)}")
        if now - was:
            print(f"    better: {', '.join(sorted(now - was))}")
        if was - now:
            print(f"    worse:  {', '.join(sorted(was - now))}")


def run(name: str, mode: str, retrieval_only: bool) -> None:
    out_path = RUNS / f"{name}.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} already exists. Pick a new name.")
    RUNS.mkdir(parents=True, exist_ok=True)
    partial = RUNS / f"{name}.partial.json"

    settings = {s.lower(): getattr(config, s) for s in SETTINGS}
    settings |= {"mode": mode, "retrieval_only": retrieval_only}

    out: list[dict] = []
    rows = golden()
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
            hits = retrieve(r["question"], mode=mode)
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
                rec["answer"] = ask(r["question"], hits).text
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
    ap.add_argument("--compare", nargs=2, type=Path, metavar=("OLD", "NEW"))
    args = ap.parse_args()

    if args.compare:
        compare(*args.compare)
    elif args.name:
        run(args.name, args.mode, args.retrieval_only)
    else:
        ap.error("give the run a name, or use --compare")


if __name__ == "__main__":
    main()

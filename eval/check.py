"""Test a claim checker on answers that were already saved.

uv run python eval/check.py NAME RUN.json     # saved to eval/runs/NAME.json

Every cited claim that Claude's checker supported is checked again as it was, and once
more with one figure changed. A good checker supports the first and not the second.
Set CHECK_MODEL to choose the checker.
"""

import argparse
import json
import re
import statistics
import time
from pathlib import Path

from anthropic import Anthropic
from run import ROOT, RUNS, saved_hits

from zoned_chatbot import config
from zoned_chatbot.grounding.cite import Citation
from zoned_chatbot.grounding.verify import verify

_NUMBER = re.compile(r"(?<![\w.,-])\d[\d,]*(?:\.\d+)?(?![\w-])")


def changed(text: str) -> str | None:
    """The claim with its last figure altered. None if it has no figure."""
    figures = list(_NUMBER.finditer(text))
    if not figures:
        return None
    m = figures[-1]
    old = m.group()
    digit = str((int(old[0]) % 9) + 1)  # 215,938 becomes 315,938
    return text[: m.start()] + digit + old[1:] + text[m.end() :]


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("name")
    ap.add_argument("run", type=Path)
    args = ap.parse_args()
    out_path = RUNS / f"{args.name}.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} already exists. Pick a new name.")

    data = json.loads(args.run.read_text())
    hits = saved_hits(args.run, config.TOP_K)
    client = None
    if config.CHECK_MODEL.startswith("claude-"):
        client = Anthropic()
    out, waits = [], []

    for n, r in enumerate(data["results"], 1):
        segments = [
            (s["text"], [Citation(**c) for c in s["citations"]], s["verdict"])
            for s in r["segments"]
            if s["text"].strip()
        ]
        if not segments:
            continue

        # One pass as it was, then one with every figure changed
        for false in (False, True):
            texts = [
                ((changed(t) if false and v == "supported" else None) or t, c)
                for t, c, v in segments
            ]
            start = time.monotonic()
            verdicts = verify(client, r["question"], texts, hits[r["id"]])
            waits.append(time.monotonic() - start)
            for (old, _, v), (text, _), (verdict, reason) in zip(
                segments, texts, verdicts, strict=True
            ):
                if v == "supported" and (not false or text != old):
                    out.append(
                        {
                            "id": r["id"],
                            "text": text,
                            "true": not false,
                            "verdict": verdict,
                            "reason": reason,
                        }
                    )
        print(f"\r{n}/{len(data['results'])}", end="", flush=True)

    print()
    settings = {
        "check_model": config.CHECK_MODEL,
        "run": str(args.run.resolve().relative_to(ROOT)),
        "median_seconds": round(statistics.median(waits), 1),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"config": settings, "results": out}, indent=2))
    for true, label in ((True, "true claims kept"), (False, "false claims caught")):
        rows = [r for r in out if r["true"] is true]
        wrong = [r for r in rows if (r["verdict"] == "supported") is not true]
        print(f"  {label:<22} {len(rows) - len(wrong)}/{len(rows)}")
        for r in wrong:
            print(f"    {r['id']}: {r['text'].strip()[:100]!r}\n      {r['reason']}")
    print(f"  {'seconds per check':<22} {settings['median_seconds']} median")


if __name__ == "__main__":
    main()

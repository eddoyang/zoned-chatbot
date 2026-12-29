from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(
    not (ROOT / "corpus_eval").is_dir(),
    reason="corpus_eval/ is gitignored, absent in CI",
)
def test_corpus_exists():
    pdfs = list((ROOT / "corpus_eval").glob("*.pdf"))
    assert len(pdfs) >= 6, f"expected 6+ PDFs, found {len(pdfs)}"


@pytest.mark.parametrize("name", ["golden_set.jsonl", "golden_tricky.jsonl"])
def test_golden_set_is_valid_jsonl(name):
    import json

    path = ROOT / "eval" / name

    if path.stat().st_size == 0:
        return  # set not written

    for i, line in enumerate(path.read_text().splitlines(), 1):
        if line.strip():
            try:
                json.loads(line)
            except json.JSONDecodeError as e:
                raise AssertionError(f"line {i} is not valid JSON: {e}") from e

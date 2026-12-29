import pytest

from zoned_chatbot.pipelines.ingest import Result, readable_title, summarize


@pytest.mark.parametrize(
    ("stem", "title"),
    [
        ("nvda_10k_fy2026", "nvda 10k fiscal year 2026"),
        ("annual-report-FY2025", "annual report fiscal year 2025"),
        ("rag_lewis", "rag lewis"),
    ],
)
def test_titles_are_searchable(stem, title):
    assert readable_title(stem) == title


def test_summary_exits_with_an_error_only_when_something_failed(capsys):
    summarize([Result("a.pdf", "ingested"), Result("b.pdf", "skipped")])
    assert "ingested 1" in capsys.readouterr().out

    with pytest.raises(SystemExit) as exc:
        summarize([Result("a.pdf", "ingested"), Result("b.pdf", "failed")])
    assert exc.value.code == 1

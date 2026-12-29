import pytest

from zoned_chatbot.pipelines.ingest import readable_title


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

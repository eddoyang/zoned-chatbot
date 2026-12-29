"""Kept apart from parse.py, which takes seconds to import."""

import re
from pathlib import Path

from ..config import CHART_CACHE, PARSE_CACHE


def cache_file(content_hash: str) -> Path:
    return PARSE_CACHE / f"{content_hash}.json"


def charts_file(content_hash: str, model: str) -> Path:
    return CHART_CACHE / f"{content_hash}.{re.sub(r'[^\w.-]', '-', model)}.json"


def forget(content_hash: str) -> None:
    """Delete everything kept from a PDF."""
    for path in (
        cache_file(content_hash),
        *CHART_CACHE.glob(f"{content_hash}.*.json"),
    ):
        path.unlink(missing_ok=True)

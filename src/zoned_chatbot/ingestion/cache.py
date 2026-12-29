"""Kept apart from parse.py, which takes seconds to import."""

from pathlib import Path

from ..config import PARSE_CACHE


def cache_file(content_hash: str) -> Path:
    return PARSE_CACHE / f"{content_hash}.json"

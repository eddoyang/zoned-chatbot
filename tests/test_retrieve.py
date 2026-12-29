import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from zoned_chatbot.config import RERANK_POOL
from zoned_chatbot.retrieval import retrieve as retrieve_module
from zoned_chatbot.retrieval.retrieve import retrieve


@pytest.fixture
def cursor(monkeypatch):
    """Stands in for the database, returning three hits in fused order."""
    conn = MagicMock()
    connect = MagicMock()
    connect.return_value.__enter__.return_value = conn
    cur = conn.cursor.return_value.__enter__.return_value
    cur.fetchall.return_value = [
        {"id": i, "context": "Title", "content": f"text {i}"} for i in (1, 2, 3)
    ]
    cur.execute.return_value = [{"id": 7}, {"id": 8}]  # the evaluation set
    monkeypatch.setattr(retrieve_module.psycopg, "connect", connect)
    monkeypatch.setattr(retrieve_module, "register_vector", lambda conn: None)
    monkeypatch.setattr(retrieve_module, "embed_query", lambda text: [0.0, 1.0])
    return cur


def query_params(cur) -> dict:
    return cur.execute.call_args.args[1]


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError, match="mode must be one of"):
        retrieve("question", mode="sparse")


def test_rerank_reorders_a_wider_pool_then_keeps_k(cursor, monkeypatch):
    def score(question, passages):
        assert passages[0] == "Title\n\ntext 1"
        return [0.1, 0.9, 0.5]

    # Replaces the real module, so the model is never loaded.
    fake = SimpleNamespace(score=score)
    monkeypatch.setitem(sys.modules, "zoned_chatbot.retrieval.rerank", fake)

    hits = retrieve("question", k=2)

    assert [h["id"] for h in hits] == [2, 3]
    assert query_params(cursor)["k"] == RERANK_POOL


@pytest.mark.parametrize(("mode", "sparse"), [("dense", False), ("hybrid", True)])
def test_lower_modes_keep_the_database_order(cursor, mode, sparse):
    hits = retrieve("question", k=2, mode=mode)

    assert [h["id"] for h in hits] == [1, 2]
    assert query_params(cursor)["use_sparse"] is sparse
    assert query_params(cursor)["k"] == 2


def test_searches_the_evaluation_set_unless_told_otherwise(cursor):
    retrieve("question", mode="dense")
    assert query_params(cursor)["doc_ids"] == [7, 8]
    retrieve("question", mode="dense", doc_ids=[3])
    assert query_params(cursor)["doc_ids"] == [3]


def test_no_documents_means_no_hits_and_no_search(cursor):
    assert retrieve("question", doc_ids=[]) == []
    cursor.execute.assert_not_called()

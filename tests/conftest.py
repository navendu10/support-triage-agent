"""Shared test setup."""

from unittest.mock import patch

import pytest
from fakes import DRAFT, REFUND, FakeChatModel, FakeRetrieverFactory, doc, new_graph
from langsmith import tracing_context


@pytest.fixture(autouse=True)
def no_langsmith_tracing():
    """Turn LangSmith tracing off in every test.

    config.py loads .env, which may set LANGSMITH_TRACING=true. Without this,
    @traceable functions like rag.answer() would send real traces from tests.
    Tests that need tracing "on" open tracing_context(enabled=True) themselves.
    """
    with tracing_context(enabled=False):
        yield


@pytest.fixture(autouse=True)
def outbox(tmp_path, monkeypatch):
    """Send finalize's records to a temp file, so no test writes data/outbox.jsonl.

    Returns the temp path; tests read it to count the records written.
    """
    from triage import nodes
    path = tmp_path / "outbox.jsonl"
    monkeypatch.setattr(nodes, "OUTBOX", path)
    return path


@pytest.fixture
def ticket_env(tmp_path):
    """Tickets on a temp SQLite file, with a fake model and retriever (no network).

    Yields {"db": path, "model": FakeChatModel, "holder": {"graph": graph}}.
    Replace holder["graph"] to simulate a restart; set model.classification to
    change what the "model" answers. The default is a risky refund request.
    """
    from triage import nodes, tickets
    db = tmp_path / "tickets.db"
    graph, conn = new_graph(db)
    holder = {"graph": graph}
    model = FakeChatModel(REFUND, reply=DRAFT)
    retriever = FakeRetrieverFactory({"REFUND": [doc("REFUND__get_refund.md")],
                                      "ORDER": [doc("ORDER__track_order.md", "ORDER")]})
    with patch.object(tickets, "get_ticket_graph", lambda: holder["graph"]), \
         patch.object(nodes, "get_chat_model", return_value=model), \
         patch.object(nodes, "get_retriever", retriever):
        yield {"db": db, "model": model, "holder": holder}
    conn.close()

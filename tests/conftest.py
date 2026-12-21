"""Shared test setup."""

import pytest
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

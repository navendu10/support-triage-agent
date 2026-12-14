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

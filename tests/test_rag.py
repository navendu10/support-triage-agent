"""rag.answer() (used by `ask`) now runs the graph; check it keeps the Week 1 result shape."""

from unittest.mock import patch

from triage import rag


def test_answer_runs_graph_as_ask_and_returns_week1_shape():
    final_state = {"reply": "Hello\nShopNest Support", "sources": ["REFUND__get_refund.md"]}
    with patch.object(rag, "run", return_value=final_state) as fake_run:
        result = rag.answer("Where is my refund?")

    fake_run.assert_called_once_with("Where is my refund?", run_name="ask")  # one trace named "ask"
    assert result == {"answer": "Hello\nShopNest Support", "sources": ["REFUND__get_refund.md"],
                      "needs_review": False}


def test_answer_handoff_has_no_sources():
    with patch.object(rag, "run", return_value={"reply": "A human will follow up."}):
        assert rag.answer("Let me talk to a person")["sources"] == []

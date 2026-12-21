"""Human review end to end: submit, pause, resume, persistence and the outbox.

Each test gets its own temporary SQLite file instead of triage.db, plus the
fake model and retriever (no network). The autouse `outbox` fixture in
conftest.py points the outbox at a temp file.
"""

import json
import sqlite3
from unittest.mock import patch

import pytest
from fakes import FakeChatModel, FakeRetrieverFactory, doc
from langgraph.checkpoint.sqlite import SqliteSaver

from triage import graph as graph_module
from triage import nodes, tickets
from triage.schemas import Classification

REFUND = Classification(category="REFUND", intent="get_refund", reason="Wants a refund.")
TRACK = Classification(category="ORDER", intent="track_order", reason="Wants tracking.")
DRAFT = "Your refund is on its way.\nShopNest Support"


def new_graph(db_path):
    """A brand-new compiled graph on the given SQLite file, as a new process would build."""
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    return build(conn), conn


def build(conn):
    return graph_module.build_graph(checkpointer=SqliteSaver(conn))


@pytest.fixture
def env(tmp_path):
    """Patch in fakes and a temp ticket database; yields helpers for the test."""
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


def records(outbox):
    if not outbox.exists():
        return []
    return [json.loads(line) for line in outbox.read_text(encoding="utf-8").splitlines()]


def test_risky_ticket_pauses_with_draft_and_records_nothing(env, outbox):
    ticket = tickets.submit("I want my money back")
    assert ticket["status"] == "pending_review" and ticket["waiting_for_review"] is True
    assert ticket["risk_reasons"] == ["refund request"]
    assert ticket["reply"] == DRAFT
    assert records(outbox) == []  # nothing is sent before a human decides


def test_approve_sends_the_draft(env, outbox):
    tid = tickets.submit("I want my money back")["ticket_id"]
    ticket = tickets.review(tid, "approve")
    assert ticket["status"] == "sent" and ticket["waiting_for_review"] is False
    [record] = records(outbox)
    assert record["ticket_id"] == tid and record["status"] == "sent" and record["reply"] == DRAFT
    assert record["category"] == "REFUND" and record["intent"] == "get_refund"
    assert record["risk_reasons"] == ["refund request"] and record["timestamp"]


def test_edit_sends_the_new_text(env, outbox):
    tid = tickets.submit("I want my money back")["ticket_id"]
    ticket = tickets.review(tid, "edit", "We have refunded you today.\nShopNest Support")
    assert ticket["status"] == "edited_and_sent" and ticket["decision"] == "edit"
    [record] = records(outbox)
    assert record["reply"] == "We have refunded you today.\nShopNest Support"


def test_reject_records_no_reply(env, outbox):
    tid = tickets.submit("I want my money back")["ticket_id"]
    assert tickets.review(tid, "reject")["status"] == "rejected"
    [record] = records(outbox)
    assert record["status"] == "rejected" and record["reply"] is None


def test_resume_works_from_a_new_graph_on_the_same_file(env, outbox):
    """Persistence: the paused ticket survives in SQLite, like after a restart."""
    tid = tickets.submit("I want my money back")["ticket_id"]
    second_graph, conn = new_graph(env["db"])  # a different object, same file
    assert second_graph is not env["holder"]["graph"]
    env["holder"]["graph"] = second_graph
    try:
        assert tickets.review(tid, "approve")["status"] == "sent"
    finally:
        conn.close()
    assert len(records(outbox)) == 1


def test_one_outbox_line_per_ticket_even_after_resume(env, outbox):
    """human_review re-runs from its first line on resume; nothing may be recorded twice."""
    first = tickets.submit("I want my money back")["ticket_id"]
    second = tickets.submit("Refund please")["ticket_id"]
    tickets.review(first, "approve")
    tickets.review(second, "edit", "Edited.\nShopNest Support")
    ids = [r["ticket_id"] for r in records(outbox)]
    assert sorted(ids) == sorted([first, second])


def test_submit_makes_two_model_calls_and_review_none(env):
    tid = tickets.submit("I want my money back")["ticket_id"]
    assert env["model"].calls == 2  # classify + draft_reply
    tickets.review(tid, "approve")
    assert env["model"].calls == 2  # unchanged: review never calls the model


def test_safe_ticket_is_sent_without_review(env, outbox):
    env["model"].classification = TRACK
    ticket = tickets.submit("Where is my parcel?")
    assert ticket["status"] == "sent" and ticket["risky"] is False
    assert [r["status"] for r in records(outbox)] == ["sent"]


def test_handoff_ticket_is_handed_off(env, outbox):
    env["model"].classification = Classification(category="CONTACT", intent="contact_human_agent",
                                                 reason="Wants a person.")
    ticket = tickets.submit("Let me talk to a person")
    assert ticket["status"] == "handed_off"
    assert [r["status"] for r in records(outbox)] == ["handed_off"]


def test_review_errors(env):
    with pytest.raises(tickets.TicketNotFound):
        tickets.review("nope1234", "approve")
    env["model"].classification = TRACK
    sent = tickets.submit("Where is my parcel?")["ticket_id"]
    with pytest.raises(tickets.NotWaitingForReview):
        tickets.review(sent, "approve")
    env["model"].classification = REFUND
    paused = tickets.submit("I want my money back")["ticket_id"]
    with pytest.raises(ValueError):
        tickets.review(paused, "edit")  # edit needs text
    with pytest.raises(ValueError):
        tickets.review(paused, "maybe")


def test_throwaway_runs_never_write_the_outbox(outbox):
    """ask / triage use graph.run(): no ticket_id, so finalize records nothing."""
    model = FakeChatModel(TRACK, reply="Tracking info.\nShopNest Support")
    retriever = FakeRetrieverFactory({"ORDER": [doc("ORDER__track_order.md", "ORDER")]})
    with patch.object(nodes, "get_chat_model", return_value=model), \
         patch.object(nodes, "get_retriever", retriever):
        state = graph_module.run("Where is my parcel?", run_name="ask")
    assert state["status"] == "sent"  # the run did reach finalize
    assert not outbox.exists()

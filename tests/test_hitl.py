"""Human review end to end: submit, pause, resume, persistence and the outbox.

The `ticket_env` fixture (conftest.py) gives each test its own temporary SQLite
file instead of triage.db, plus the fake model and retriever (no network). The
autouse `outbox` fixture points the outbox at a temp file.
"""

import json
from unittest.mock import patch

import pytest
from fakes import DRAFT, REFUND, TRACK, FakeChatModel, FakeRetrieverFactory, doc, new_graph

from triage import graph as graph_module
from triage import nodes, tickets
from triage.schemas import Classification


def records(outbox):
    if not outbox.exists():
        return []
    return [json.loads(line) for line in outbox.read_text(encoding="utf-8").splitlines()]


def test_risky_ticket_pauses_with_draft_and_records_nothing(ticket_env, outbox):
    ticket = tickets.submit("I want my money back")
    assert ticket["status"] == "pending_review" and ticket["waiting_for_review"] is True
    assert ticket["risk_reasons"] == ["refund request"]
    assert ticket["reply"] == DRAFT
    assert records(outbox) == []  # nothing is sent before a human decides


def test_approve_sends_the_draft(ticket_env, outbox):
    tid = tickets.submit("I want my money back")["ticket_id"]
    ticket = tickets.review(tid, "approve")
    assert ticket["status"] == "sent" and ticket["waiting_for_review"] is False
    [record] = records(outbox)
    assert record["ticket_id"] == tid and record["status"] == "sent" and record["reply"] == DRAFT
    assert record["category"] == "REFUND" and record["intent"] == "get_refund"
    assert record["risk_reasons"] == ["refund request"] and record["timestamp"]


def test_edit_sends_the_new_text(ticket_env, outbox):
    tid = tickets.submit("I want my money back")["ticket_id"]
    ticket = tickets.review(tid, "edit", "We have refunded you today.\nShopNest Support")
    assert ticket["status"] == "edited_and_sent" and ticket["decision"] == "edit"
    [record] = records(outbox)
    assert record["reply"] == "We have refunded you today.\nShopNest Support"


def test_reject_records_no_reply(ticket_env, outbox):
    tid = tickets.submit("I want my money back")["ticket_id"]
    assert tickets.review(tid, "reject")["status"] == "rejected"
    [record] = records(outbox)
    assert record["status"] == "rejected" and record["reply"] is None


def test_resume_works_from_a_new_graph_on_the_same_file(ticket_env, outbox):
    """Persistence: the paused ticket survives in SQLite, like after a restart."""
    tid = tickets.submit("I want my money back")["ticket_id"]
    second_graph, conn = new_graph(ticket_env["db"])  # a different object, same file
    assert second_graph is not ticket_env["holder"]["graph"]
    ticket_env["holder"]["graph"] = second_graph
    try:
        assert tickets.review(tid, "approve")["status"] == "sent"
    finally:
        conn.close()
    assert len(records(outbox)) == 1


def test_one_outbox_line_per_ticket_even_after_resume(ticket_env, outbox):
    """human_review re-runs from its first line on resume; nothing may be recorded twice."""
    first = tickets.submit("I want my money back")["ticket_id"]
    second = tickets.submit("Refund please")["ticket_id"]
    tickets.review(first, "approve")
    tickets.review(second, "edit", "Edited.\nShopNest Support")
    ids = [r["ticket_id"] for r in records(outbox)]
    assert sorted(ids) == sorted([first, second])


def test_submit_makes_two_model_calls_and_review_none(ticket_env):
    tid = tickets.submit("I want my money back")["ticket_id"]
    assert ticket_env["model"].calls == 2  # classify + draft_reply
    tickets.review(tid, "approve")
    assert ticket_env["model"].calls == 2  # unchanged: review never calls the model


def test_safe_ticket_is_sent_without_review(ticket_env, outbox):
    ticket_env["model"].classification = TRACK
    ticket = tickets.submit("Where is my parcel?")
    assert ticket["status"] == "sent" and ticket["risky"] is False
    assert [r["status"] for r in records(outbox)] == ["sent"]


def test_handoff_ticket_is_handed_off(ticket_env, outbox):
    ticket_env["model"].classification = Classification(category="CONTACT", intent="contact_human_agent",
                                                 reason="Wants a person.")
    ticket = tickets.submit("Let me talk to a person")
    assert ticket["status"] == "handed_off"
    assert [r["status"] for r in records(outbox)] == ["handed_off"]


def test_review_errors(ticket_env):
    with pytest.raises(tickets.TicketNotFound):
        tickets.review("nope1234", "approve")
    ticket_env["model"].classification = TRACK
    sent = tickets.submit("Where is my parcel?")["ticket_id"]
    with pytest.raises(tickets.NotWaitingForReview):
        tickets.review(sent, "approve")
    ticket_env["model"].classification = REFUND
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


def test_list_pending_newest_first_and_drops_reviewed(ticket_env):
    first = tickets.submit("I want my money back")["ticket_id"]
    second = tickets.submit("Refund please")["ticket_id"]
    ticket_env["model"].classification = TRACK
    tickets.submit("Where is my parcel?")  # sent straight away: not pending
    assert [t["ticket_id"] for t in tickets.list_pending()] == [second, first]
    tickets.review(second, "reject")
    assert [t["ticket_id"] for t in tickets.list_pending()] == [first]
    assert len(tickets.list_tickets()) == 3


def test_get_unknown_ticket_raises(ticket_env):
    with pytest.raises(tickets.TicketNotFound):
        tickets.get("nope1234")

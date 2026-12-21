"""Real support tickets: submit a message, then review it if it was paused.

Each ticket is one LangGraph thread saved in triage.db, and its ticket_id IS the
thread_id. So a ticket submitted today can be reviewed tomorrow, from another
process, as long as the same database file is used.
The CLI (and later the API) call these functions; they never touch the graph directly.
"""

import uuid

from langgraph.types import Command

from triage.graph import get_ticket_graph, thread_config

ACTIONS = ("approve", "edit", "reject")
PENDING = "pending_review"


class TicketNotFound(Exception):
    """No ticket with this id exists in triage.db."""


class NotWaitingForReview(Exception):
    """The ticket exists but is not paused at human_review (e.g. already sent)."""


def new_ticket_id() -> str:
    """A short random id, e.g. '3f9a1c2e': easy to type, and 8 hex digits is plenty here."""
    return uuid.uuid4().hex[:8]


def _view(ticket_id: str) -> dict:
    """The ticket's saved state as a plain dict, plus whether it waits for review."""
    snapshot = get_ticket_graph().get_state({"configurable": {"thread_id": ticket_id}})
    if not snapshot.values:
        raise TicketNotFound(ticket_id)
    values = snapshot.values
    # snapshot.next lists the node(s) that would run next; a paused ticket waits at human_review.
    waiting = "human_review" in snapshot.next
    return {
        "ticket_id": ticket_id,
        "status": PENDING if waiting else values.get("status"),
        "waiting_for_review": waiting,
        "message": values.get("message"),
        "category": values.get("category"),
        "intent": values.get("intent"),
        "risky": values.get("risky", False),
        "risk_reasons": values.get("risk_reasons", []),
        "reply": values.get("reply"),
        "decision": values.get("decision"),
    }


def submit(message: str) -> dict:
    """Run a new ticket through the graph. Risky tickets stop at human_review."""
    ticket_id = new_ticket_id()
    get_ticket_graph().invoke({"message": message, "ticket_id": ticket_id},
                              config=thread_config(ticket_id, "submit"))
    return _view(ticket_id)


def review(ticket_id: str, action: str, text: str | None = None) -> dict:
    """Resume a paused ticket with the reviewer's decision. No model calls."""
    if action not in ACTIONS:
        raise ValueError(f"action must be one of {', '.join(ACTIONS)}")
    if action == "edit" and not text:
        raise ValueError("action 'edit' needs --text with the new reply")
    # Check before resuming: resuming a finished ticket would silently do nothing.
    if not _view(ticket_id)["waiting_for_review"]:
        raise NotWaitingForReview(ticket_id)
    # Command(resume=...) continues the paused run: inside human_review,
    # interrupt() now returns this dict.
    get_ticket_graph().invoke(Command(resume={"action": action, "text": text}),
                              config=thread_config(ticket_id, "review"))
    return _view(ticket_id)

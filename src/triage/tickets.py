"""Real support tickets: submit a message, then review it if it was paused.

Each ticket is one LangGraph thread saved in triage.db, and its ticket_id IS the
thread_id. So a ticket submitted today can be reviewed tomorrow, from another
process, as long as the same database file is used.
The CLI and the API both call these functions; they never touch the graph directly.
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


def get(ticket_id: str) -> dict:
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
    return get(ticket_id)


def review(ticket_id: str, action: str, text: str | None = None) -> dict:
    """Resume a paused ticket with the reviewer's decision. No model calls."""
    if action not in ACTIONS:
        raise ValueError(f"action must be one of {', '.join(ACTIONS)}")
    if action == "edit" and not text:
        raise ValueError("action 'edit' needs --text with the new reply")
    # Check before resuming: resuming a finished ticket would silently do nothing.
    if not get(ticket_id)["waiting_for_review"]:
        raise NotWaitingForReview(ticket_id)
    # Command(resume=...) continues the paused run: inside human_review,
    # interrupt() now returns this dict.
    get_ticket_graph().invoke(Command(resume={"action": action, "text": text}),
                              config=thread_config(ticket_id, "review"))
    return get(ticket_id)


def ticket_ids() -> list[str]:
    """Every ticket id in triage.db, newest first.

    The checkpointer stores many checkpoints per ticket (one after each node);
    listing them all and keeping each thread_id once gives the tickets.
    Fine for a demo; a real system would keep a separate tickets table.
    """
    checkpoints = get_ticket_graph().checkpointer.list(None)  # None = all threads
    ids = (c.config["configurable"]["thread_id"] for c in checkpoints)
    return list(dict.fromkeys(ids))  # unique, keeping the first (newest) position


def list_tickets(status: str | None = None) -> list[dict]:
    """All tickets, or only those with the given status (e.g. "pending_review")."""
    tickets = [get(tid) for tid in ticket_ids()]
    return [t for t in tickets if status is None or t["status"] == status]


def list_pending() -> list[dict]:
    """Tickets paused at human_review, waiting for a person."""
    return list_tickets(PENDING)

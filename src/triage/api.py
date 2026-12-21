"""A small HTTP API over the same ticket functions the CLI uses.

Run from the project root (Windows):
  .venv\\Scripts\\python -m uvicorn triage.api:app --reload
then open http://127.0.0.1:8000/docs for interactive docs.

Local demo only: there is no authentication. See docs/human-review.md.
"""

from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, model_validator

from triage import tickets

app = FastAPI(title="ShopNest support triage",
              description="Submit customer messages; risky replies wait for human review.")


# --- Request and response shapes ---------------------------------------------
# Pydantic checks every request: a bad body gets a 422 with details, before
# any of our code (or the model) runs.

class TicketIn(BaseModel):
    message: str = Field(min_length=1, description="The customer's message.")


class ReviewIn(BaseModel):
    action: Literal["approve", "edit", "reject"]
    text: str | None = Field(default=None, description="The new reply; required when action is edit.")

    @model_validator(mode="after")
    def edit_needs_text(self):
        if self.action == "edit" and not self.text:
            raise ValueError("action 'edit' needs text")  # FastAPI turns this into a 422
        return self


class Ticket(BaseModel):
    ticket_id: str
    status: str | None  # "pending_review", "sent", "edited_and_sent", "rejected" or "handed_off"
    waiting_for_review: bool
    message: str | None
    category: str | None
    intent: str | None
    risky: bool
    risk_reasons: list[str]
    reply: str | None
    decision: str | None


# --- Endpoints ------------------------------------------------------------------
# Plain `def` (not `async def`): the graph and SQLite are blocking code, so
# FastAPI runs these in worker threads and the server stays responsive.

def _get_or_404(ticket_id: str) -> dict:
    try:
        return tickets.get(ticket_id)
    except tickets.TicketNotFound:
        raise HTTPException(status_code=404, detail=f"No ticket with id {ticket_id}.")


@app.post("/tickets", response_model=Ticket, status_code=201)
def create_ticket(body: TicketIn):
    """Triage a message (1-2 model calls). Risky tickets come back as pending_review."""
    return tickets.submit(body.message)


@app.get("/tickets", response_model=list[Ticket])
def list_tickets(status: str | None = None):
    """All tickets, newest first; e.g. ?status=pending_review for the review queue."""
    return tickets.list_tickets(status)


@app.get("/tickets/{ticket_id}", response_model=Ticket)
def get_ticket(ticket_id: str):
    return _get_or_404(ticket_id)


@app.post("/tickets/{ticket_id}/review", response_model=Ticket)
def review_ticket(ticket_id: str, body: ReviewIn):
    """Approve, edit or reject a paused ticket (no model calls)."""
    _get_or_404(ticket_id)
    try:
        return tickets.review(ticket_id, body.action, body.text)
    except tickets.NotWaitingForReview:
        # 409 Conflict: the request is valid, but the ticket's state doesn't allow it.
        raise HTTPException(status_code=409, detail=f"Ticket {ticket_id} is not waiting for review.")

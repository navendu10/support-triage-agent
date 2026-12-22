"""The shared state that flows through the LangGraph triage workflow.

LangGraph passes this dict from node to node. Each node returns only the keys
it changes, and LangGraph merges them in (newer value replaces older value).
total=False means a key may be missing until the node that writes it has run.
"""

from dataclasses import dataclass
from typing import TypedDict

from langchain_core.documents import Document


class TriageState(TypedDict, total=False):
    # Input: the customer's message. Set by the caller (CLI), never changed.
    message: str
    # Input: set by tickets.submit (and is also the checkpointer's thread_id).
    # Missing for throwaway runs (ask / triage), so finalize records nothing.
    ticket_id: str

    # Written by classify -------------------------------------------------
    category: str                # final category (one of the KB categories, or OTHER)
    intent: str | None           # one of the 27 KB intents, or None
    reason: str                  # the model's one-sentence explanation
    model_category: str          # the category exactly as the model returned it
    category_overridden: bool    # True if classify replaced model_category with the intent's KB category
    angry: bool                  # the model's "very angry or abusive" flag (read by risk_check)

    # Written by the first node on the chosen branch (retrieve or handoff) --
    route: str                   # "retrieve" or "handoff": the path actually taken

    # Written by retrieve (handoff sets them to empty) ----------------------
    docs: list[Document]         # the retrieved KB chunks
    sources: list[str]           # their article file names, unique, in rank order

    # Written by draft_reply or handoff; human_review replaces it on "edit" --
    reply: str                   # the answer to send to the customer

    # Written by risk_check -------------------------------------------------
    risky: bool                  # True means a human must review before sending
    risk_reasons: list[str]      # why, e.g. ["refund request", "legal threat: lawyer"]

    # Written by human_review -----------------------------------------------
    decision: str                # "approve", "edit" or "reject"

    # Written by finalize -----------------------------------------------------
    # "sent", "edited_and_sent", "rejected" or "handed_off". A ticket paused at
    # human_review has no status yet; callers report it as "pending_review".
    status: str


@dataclass
class TriageContext:
    """Run-time settings that are not part of the state (LangGraph "context").

    Passed with graph.invoke(..., context=TriageContext(...)); nodes read it
    from runtime.context. Not saved in checkpoints, so a resumed review run
    does not need it (draft_reply has already run by then).
    """
    draft_prompt: str = "baseline"  # a key of prompts.DRAFT_PROMPTS

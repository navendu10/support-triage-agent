"""The shared state that flows through the LangGraph triage workflow.

LangGraph passes this dict from node to node. Each node returns only the keys
it changes, and LangGraph merges them in (newer value replaces older value).
total=False means a key may be missing until the node that writes it has run.
"""

from typing import TypedDict

from langchain_core.documents import Document


class TriageState(TypedDict, total=False):
    # Input: the customer's message. Set by the caller (CLI), never changed.
    message: str

    # Written by classify -------------------------------------------------
    category: str                # final category (one of the KB categories, or OTHER)
    intent: str | None           # one of the 27 KB intents, or None
    reason: str                  # the model's one-sentence explanation
    model_category: str          # the category exactly as the model returned it
    category_overridden: bool    # True if classify replaced model_category with the intent's KB category

    # Written by the first node on the chosen branch (retrieve or handoff) --
    route: str                   # "retrieve" or "handoff": the path actually taken

    # Written by retrieve (handoff sets them to empty) ----------------------
    docs: list[Document]         # the retrieved KB chunks
    sources: list[str]           # their article file names, unique, in rank order

    # Written by draft_reply or handoff -----------------------------------
    reply: str                   # the final answer to send to the customer

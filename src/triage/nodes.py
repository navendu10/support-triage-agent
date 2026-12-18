"""The nodes (steps) of the triage graph.

Each node is a plain function: it receives the current state and returns a
dict with ONLY the fields it changes. LangGraph merges that dict into the state.
Models and retrievers come from config.py / retriever.py (tests patch them).
"""

from triage import kb
from triage.config import get_chat_model
from triage.prompts import ANSWER_PROMPT, HANDOFF_REPLY, classify_prompt, format_context
from triage.retriever import get_retriever
from triage.schemas import OTHER, Classification
from triage.state import TriageState


def classify(state: TriageState) -> dict:
    """One model call: decide category, intent and reason (structured output)."""
    # with_structured_output makes the model return a Classification object
    # (validated by Pydantic) instead of free text.
    model = get_chat_model().with_structured_output(Classification)
    result: Classification = model.invoke(classify_prompt().format_messages(message=state["message"]))

    category, intent, overridden = result.category, result.intent, False
    if category == OTHER:
        # Unrelated to the store: ignore any intent so the message goes to a human.
        intent = None
    elif intent is not None and kb.category_of(intent) != category:
        # The model picked e.g. category ORDER but intent get_refund. Trust the
        # intent and use its KB category, so the retrieval filter matches the
        # articles for that intent. Flag it so evaluations can count overrides.
        category, overridden = kb.category_of(intent), True

    return {
        "category": category,
        "intent": intent,
        "reason": result.reason,
        "model_category": result.category,
        "category_overridden": overridden,
    }


def retrieve(state: TriageState) -> dict:
    """Top 3 KB chunks from the predicted category; unfiltered search as fallback."""
    docs = get_retriever(k=3, category=state["category"]).invoke(state["message"])
    if not docs:
        # The filter found nothing (e.g. an unknown category): search everything.
        docs = get_retriever(k=3).invoke(state["message"])
    sources = list(dict.fromkeys(d.metadata["source"] for d in docs))  # unique, in rank order
    return {"route": "retrieve", "docs": docs, "sources": sources}


def draft_reply(state: TriageState) -> dict:
    """One model call: write the answer from the retrieved chunks (Week 1 prompt)."""
    messages = ANSWER_PROMPT.format_messages(context=format_context(state["docs"]),
                                             message=state["message"])
    reply = get_chat_model().invoke(messages)
    # .text joins the text parts (Gemini 3.x returns a list of content blocks).
    return {"reply": reply.text}


def handoff(state: TriageState) -> dict:
    """No model call: a fixed reply saying a human agent will follow up."""
    return {"route": "handoff", "docs": [], "sources": [], "reply": HANDOFF_REPLY}

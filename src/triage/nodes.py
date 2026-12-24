"""The nodes (steps) of the triage graph.

Each node is a plain function: it receives the current state and returns a
dict with ONLY the fields it changes. LangGraph merges that dict into the state.
Models and retrievers come from config.py / retriever.py (tests patch them).
"""

import json
import re
from datetime import datetime, timezone

from langchain.tools import tool
from langgraph.runtime import Runtime
from langgraph.types import interrupt

from triage import kb
from triage.config import get_chat_model
from triage.prompts import DRAFT_PROMPTS, HANDOFF_REPLY, classify_prompt, format_context
from triage.retriever import get_retriever
from triage.schemas import OTHER, Classification
from triage.data import ROOT
from triage.state import TriageContext, TriageState

# --- Risk rules (used by risk_check) -----------------------------------------
# All in one place so they are easy to read and change. Any match means a
# human must approve the reply before it is sent.
RISKY_INTENTS = {"get_refund": "refund request"}  # intent -> reason shown to the reviewer
LEGAL_WORDS = ("lawyer", "sue", "court", "chargeback", "legal action")
# \b = word boundary, so "sue" matches "I will sue" but not "issue".
LEGAL_PATTERN = re.compile(r"\b(" + "|".join(re.escape(w) for w in LEGAL_WORDS) + r")\b",
                           re.IGNORECASE)
ANGRY_REASON = "angry or abusive tone"

# Where finalize records finished tickets: one JSON object per line (gitignored).
OUTBOX = ROOT / "data" / "outbox.jsonl"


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
        "angry": result.angry,
    }


def retrieve(state: TriageState) -> dict:
    """Top 3 KB chunks from the predicted category; unfiltered search as fallback."""
    docs = get_retriever(k=3, category=state["category"]).invoke(state["message"])
    if not docs:
        # The filter found nothing (e.g. an unknown category): search everything.
        docs = get_retriever(k=3).invoke(state["message"])
    sources = list(dict.fromkeys(d.metadata["source"] for d in docs))  # unique, in rank order
    return {"route": "retrieve", "docs": docs, "sources": sources}


def draft_reply(state: TriageState, runtime: Runtime[TriageContext] | None = None) -> dict:
    """One model call: write the answer from the retrieved chunks.

    LangGraph passes `runtime`; runtime.context says which prompt to use. With no
    context (ask, triage, submit) it is the Week 1 "baseline" prompt.
    """
    context = runtime.context if runtime and runtime.context else TriageContext()
    prompt = DRAFT_PROMPTS[context.draft_prompt]
    messages = prompt.format_messages(context=format_context(state["docs"]),
                                      message=state["message"])
    reply = get_chat_model().invoke(messages)
    # .text joins the text parts (Gemini 3.x returns a list of content blocks).
    return {"reply": reply.text}


def handoff(state: TriageState) -> dict:
    """No model call: a fixed reply saying a human agent will follow up."""
    return {"route": "handoff", "docs": [], "sources": [], "reply": HANDOFF_REPLY}


def risk_check(state: TriageState) -> dict:
    """No model call: apply the risk rules at the top of this file."""
    reasons = []
    if state.get("intent") in RISKY_INTENTS:
        reasons.append(RISKY_INTENTS[state["intent"]])
    # dict.fromkeys keeps each word once, in the order it first appears.
    for word in dict.fromkeys(m.lower() for m in LEGAL_PATTERN.findall(state["message"])):
        reasons.append(f"legal threat: {word}")
    if state.get("angry"):
        reasons.append(ANGRY_REASON)
    return {"risky": bool(reasons), "risk_reasons": reasons}


def human_review(state: TriageState) -> dict:
    """Pause the graph until a person approves, edits or rejects the draft.

    IMPORTANT: when the run is resumed with Command(resume=...), LangGraph runs
    this node again FROM ITS FIRST LINE; the second time, interrupt() returns
    the resume value instead of pausing. So nothing with a side effect (writing
    a file, sending an email) may come before interrupt(): it would happen twice.
    """
    answer = interrupt({  # the payload the reviewer sees; must be JSON-serialisable
        "ticket_id": state.get("ticket_id"),
        "message": state["message"],
        "category": state.get("category"),
        "intent": state.get("intent"),
        "reply": state.get("reply"),
        "risk_reasons": state.get("risk_reasons", []),
    })
    # Everything below runs only after the human has answered.
    action = answer.get("action")
    if action == "edit":
        if not answer.get("text"):
            raise ValueError("action 'edit' needs the new reply text")
        return {"decision": "edit", "reply": answer["text"]}
    if action in ("approve", "reject"):
        return {"decision": action}
    raise ValueError(f"unknown review action: {action!r}")


@tool
def create_support_record(ticket_id: str, status: str, category: str | None, intent: str | None,
                          risk_reasons: list[str], reply: str | None) -> str:
    """Record one finished support ticket by appending a JSON line to the outbox."""
    # A stand-in for a real helpdesk API. As a LangChain tool it shows up in
    # LangSmith with its inputs, and an agent could call it the same way later.
    record = {
        "ticket_id": ticket_id, "status": status, "category": category, "intent": intent,
        "risk_reasons": risk_reasons, "reply": reply,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    OUTBOX.parent.mkdir(parents=True, exist_ok=True)
    with OUTBOX.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return f"recorded {ticket_id} as {status}"


def finalize(state: TriageState) -> dict:
    """No model call: decide the final status and record the ticket in the outbox."""
    if state.get("route") == "handoff":
        status = "handed_off"
    elif state.get("decision") == "reject":
        status = "rejected"
    elif state.get("decision") == "edit":
        status = "edited_and_sent"
    else:
        status = "sent"  # approved by a human, or not risky so no review was needed

    # Throwaway runs (ask / triage) have no ticket_id: they must not create records.
    if state.get("ticket_id"):
        create_support_record.invoke({
            "ticket_id": state["ticket_id"],
            "status": status,
            "category": state.get("category"),
            "intent": state.get("intent"),
            "risk_reasons": state.get("risk_reasons", []),
            "reply": None if status == "rejected" else state.get("reply"),  # nothing was sent
        })
    return {"status": status}

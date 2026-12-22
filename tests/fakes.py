"""Fake model and retriever for tests (no network, they count calls), plus shared helpers."""

import sqlite3

from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langgraph.checkpoint.sqlite import SqliteSaver

from triage.schemas import Classification

# Classifications and a draft reused by the ticket tests.
REFUND = Classification(category="REFUND", intent="get_refund", reason="Wants a refund.")
TRACK = Classification(category="ORDER", intent="track_order", reason="Wants tracking.")
DRAFT = "Your refund is on its way.\nShopNest Support"


class FakeChatModel:
    """Stands in for get_chat_model(). Counts every model call in .calls."""

    def __init__(self, classification: Classification, reply: str = "Here is help.\nShopNest Support",
                 verdict=None):
        self.classification = classification
        self.reply = reply
        self.verdict = verdict  # what the LLM judge returns (a JudgeVerdict)
        self.calls = 0
        self.prompts = []  # the messages each call received

    def with_structured_output(self, schema):
        parent = self

        class _Structured:
            def invoke(self, messages):
                parent.calls += 1
                parent.prompts.append(messages)
                # The judge asks for a JudgeVerdict; classify asks for a Classification.
                return parent.verdict if schema.__name__ == "JudgeVerdict" else parent.classification

        return _Structured()

    def invoke(self, messages):
        self.calls += 1
        self.prompts.append(messages)
        return AIMessage(content=self.reply)


def doc(source: str, category: str = "REFUND", text: str = "Refunds take 5-7 days.") -> Document:
    return Document(page_content=text, metadata={"source": source, "category": category,
                                                 "intent": source.split("__")[-1][:-3]})


class FakeRetrieverFactory:
    """Stands in for get_retriever(k, category). Records each (k, category) asked for.

    results maps a category (or None for unfiltered) to the docs to return.
    """

    def __init__(self, results: dict):
        self.results = results
        self.requests = []

    def __call__(self, k: int = 3, category: str | None = None):
        self.requests.append(category)
        docs = self.results.get(category, [])

        class _Retriever:
            def invoke(self, message):
                return docs

        return _Retriever()


def new_graph(db_path):
    """A brand-new compiled graph on the given SQLite file, as a new process would build."""
    from triage.graph import build_graph
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    return build_graph(checkpointer=SqliteSaver(conn)), conn

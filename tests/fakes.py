"""Fake model and retriever for tests: no network, and they count calls."""

from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from triage.schemas import Classification


class FakeChatModel:
    """Stands in for get_chat_model(). Counts every model call in .calls."""

    def __init__(self, classification: Classification, reply: str = "Here is help.\nShopNest Support"):
        self.classification = classification
        self.reply = reply
        self.calls = 0
        self.prompts = []  # the messages each call received

    def with_structured_output(self, schema):
        parent = self

        class _Structured:
            def invoke(self, messages):
                parent.calls += 1
                parent.prompts.append(messages)
                return parent.classification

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

"""Tests for rag.answer() with a fake retriever and a fake chat model."""

from unittest.mock import MagicMock

from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langsmith.run_helpers import is_traceable_function

from triage import rag


def test_answer_is_traceable_so_one_ask_is_one_trace():
    # @traceable(name="ask") makes answer() the parent run, with the retriever
    # and model calls nested inside it (instead of two separate traces).
    assert is_traceable_function(rag.answer)


def make_doc(source: str, text: str = "Refunds take 5-7 days.") -> Document:
    return Document(page_content=text, metadata={"source": source, "intent": "x", "category": "Y"})


def test_answer_calls_model_once_and_returns_sources():
    retriever = MagicMock()
    retriever.invoke.return_value = [
        make_doc("REFUND__track_refund.md"),
        make_doc("REFUND__track_refund.md"),   # same article twice
        make_doc("REFUND__get_refund.md"),
    ]
    model = MagicMock()
    model.invoke.return_value = AIMessage(content="Your refund is on its way.\nShopNest Support")

    result = rag.answer("Where is my refund?", retriever=retriever, model=model)

    assert model.invoke.call_count == 1
    assert result["answer"].endswith("ShopNest Support")
    assert result["sources"] == ["REFUND__track_refund.md", "REFUND__get_refund.md"]


def test_prompt_contains_rules_and_context():
    retriever = MagicMock()
    retriever.invoke.return_value = [make_doc("A.md", "ARTICLE TEXT")]
    model = MagicMock()
    model.invoke.return_value = AIMessage(content="ok")

    rag.answer("hi", retriever=retriever, model=model)

    messages = model.invoke.call_args.args[0]
    system = messages[0].content
    assert "ARTICLE TEXT" in system
    assert "120 words" in system and "human agent" in system and "ShopNest Support" in system
    assert messages[-1].content == "hi"

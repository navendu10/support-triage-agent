"""Each node on its own, with a fake model and a fake retriever (no network)."""

from unittest.mock import patch

from fakes import FakeChatModel, FakeRetrieverFactory, doc
from langchain_core.messages import AIMessage

from triage import nodes
from triage.prompts import HANDOFF_REPLY
from triage.schemas import Classification


def run_classify(classification):
    model = FakeChatModel(classification)
    with patch.object(nodes, "get_chat_model", return_value=model):
        update = nodes.classify({"message": "I want my money back"})
    return update, model


def test_classify_returns_only_its_fields():
    update, model = run_classify(Classification(category="REFUND", intent="get_refund", reason="Refund."))
    assert update == {"category": "REFUND", "intent": "get_refund", "reason": "Refund.",
                      "model_category": "REFUND", "category_overridden": False, "angry": False}
    assert model.calls == 1
    # The prompt lists the KB intents with their descriptions.
    assert "get_refund (REFUND)" in model.prompts[0][0].content


def test_classify_overrides_category_that_disagrees_with_intent():
    update, _ = run_classify(Classification(category="ORDER", intent="get_refund", reason="Refund."))
    assert update["category"] == "REFUND"            # from get_refund's KB article
    assert update["model_category"] == "ORDER"       # what the model actually said
    assert update["category_overridden"] is True


def test_classify_other_drops_intent():
    update, _ = run_classify(Classification(category="OTHER", intent="get_refund", reason="Off topic."))
    assert update["category"] == "OTHER" and update["intent"] is None
    assert update["category_overridden"] is False


def test_retrieve_uses_category_filter():
    fake = FakeRetrieverFactory({"REFUND": [doc("REFUND__get_refund.md"), doc("REFUND__get_refund.md"),
                                            doc("REFUND__track_refund.md")]})
    with patch.object(nodes, "get_retriever", fake):
        update = nodes.retrieve({"message": "refund?", "category": "REFUND"})
    assert fake.requests == ["REFUND"]
    assert update["route"] == "retrieve"
    assert len(update["docs"]) == 3
    assert update["sources"] == ["REFUND__get_refund.md", "REFUND__track_refund.md"]


def test_retrieve_falls_back_to_unfiltered_search_when_filter_finds_nothing():
    fake = FakeRetrieverFactory({"PAYMENT": [], None: [doc("ORDER__track_order.md", "ORDER")]})
    with patch.object(nodes, "get_retriever", fake):
        update = nodes.retrieve({"message": "where is it?", "category": "PAYMENT"})
    assert fake.requests == ["PAYMENT", None]       # filtered first, then unfiltered
    assert update["sources"] == ["ORDER__track_order.md"]


def test_draft_reply_uses_shared_prompt_and_one_call():
    model = FakeChatModel(None, reply="Your refund is on its way.\nShopNest Support")
    state = {"message": "refund?", "docs": [doc("REFUND__get_refund.md", text="ARTICLE TEXT")]}
    with patch.object(nodes, "get_chat_model", return_value=model):
        update = nodes.draft_reply(state)
    assert update == {"reply": "Your refund is on its way.\nShopNest Support"}
    assert model.calls == 1
    system = model.prompts[0][0].content
    assert "ARTICLE TEXT" in system and "120 words" in system


def test_draft_reply_handles_gemini_content_blocks():
    model = FakeChatModel(None)
    model.invoke = lambda messages: AIMessage(content=[{"type": "text", "text": "Hi"}])
    with patch.object(nodes, "get_chat_model", return_value=model):
        assert nodes.draft_reply({"message": "x", "docs": []}) == {"reply": "Hi"}


def test_handoff_makes_no_model_call():
    with patch.object(nodes, "get_chat_model") as get_model:
        update = nodes.handoff({"message": "let me talk to a person"})
    get_model.assert_not_called()
    assert update == {"route": "handoff", "docs": [], "sources": [], "reply": HANDOFF_REPLY}
    assert update["reply"].endswith("ShopNest Support")

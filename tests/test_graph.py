"""The routing rule (no model) and the whole graph end to end with fakes."""

from unittest.mock import patch

import pytest
from fakes import FakeChatModel, FakeRetrieverFactory, doc

from triage import graph as graph_module
from triage import nodes
from triage.prompts import HANDOFF_REPLY
from triage.schemas import Classification

# --- route_after_classify: a pure function, no model -------------------------


@pytest.mark.parametrize("state, expected", [
    ({"category": "OTHER", "intent": None}, "handoff"),
    ({"category": "CONTACT", "intent": "contact_human_agent"}, "handoff"),
    ({"category": "REFUND", "intent": "get_refund"}, "retrieve"),
])
def test_route_after_classify(state, expected):
    assert graph_module.route_after_classify(state) == expected


# --- the compiled graph, end to end -----------------------------------------


def run_graph(classification, retriever_results=None):
    model = FakeChatModel(classification, reply="Your refund is on its way.\nShopNest Support")
    retriever = FakeRetrieverFactory(retriever_results or {})
    with patch.object(nodes, "get_chat_model", return_value=model), \
         patch.object(nodes, "get_retriever", retriever):
        state = graph_module.run("I want my money back for order 123")
    return state, model


def test_retrieve_path_end_to_end():
    state, model = run_graph(
        Classification(category="REFUND", intent="get_refund", reason="Wants a refund."),
        {"REFUND": [doc("REFUND__get_refund.md")]},
    )
    assert state["route"] == "retrieve"
    assert state["category"] == "REFUND" and state["intent"] == "get_refund"
    assert state["sources"] == ["REFUND__get_refund.md"]
    assert state["reply"].endswith("ShopNest Support")


def test_handoff_path_end_to_end():
    state, model = run_graph(Classification(category="OTHER", intent=None, reason="About the weather."))
    assert state["route"] == "handoff"
    assert state["reply"] == HANDOFF_REPLY
    assert state["sources"] == []


def test_model_call_counts_per_path():
    """Handoff = 1 call (classify only). Retrieve = 2 calls (classify + draft_reply)."""
    _, handoff_model = run_graph(
        Classification(category="CONTACT", intent="contact_human_agent", reason="Wants a person."))
    _, retrieve_model = run_graph(
        Classification(category="REFUND", intent="get_refund", reason="Refund."),
        {"REFUND": [doc("REFUND__get_refund.md")]})
    assert handoff_model.calls == 1
    assert retrieve_model.calls == 2


def test_override_is_visible_in_final_state():
    state, _ = run_graph(
        Classification(category="ORDER", intent="get_refund", reason="Refund."),
        {"REFUND": [doc("REFUND__get_refund.md")]})
    assert state["category"] == "REFUND" and state["model_category"] == "ORDER"
    assert state["category_overridden"] is True

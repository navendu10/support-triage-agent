"""risk_check (plain code, no model) and the routing rule after it."""

import pytest

from triage import graph as graph_module
from triage import nodes


def check(message, intent="track_order", angry=False):
    return nodes.risk_check({"message": message, "intent": intent, "angry": angry})


def test_refund_intent_is_risky():
    result = check("Where is my money?", intent="get_refund")
    assert result == {"risky": True, "risk_reasons": ["refund request"]}


@pytest.mark.parametrize("word", ["lawyer", "sue", "court", "chargeback", "legal action"])
def test_each_legal_word_is_risky(word):
    result = check(f"Fix this or there will be a {word} involved.")
    assert result == {"risky": True, "risk_reasons": [f"legal threat: {word}"]}


def test_legal_words_ignore_case_and_are_listed_once():
    result = check("My LAWYER says I can Sue you. My lawyer is serious.")
    assert result["risk_reasons"] == ["legal threat: lawyer", "legal threat: sue"]


def test_legal_words_must_be_whole_words():
    # "issue" contains "sue", "courtesy" contains "court": neither is a threat.
    assert check("I have an issue with your courtesy call.")["risky"] is False


def test_angry_is_risky():
    assert check("Where is my parcel?!", angry=True) == {"risky": True,
                                                       "risk_reasons": [nodes.ANGRY_REASON]}


def test_all_rules_combine():
    result = check("Refund me or I go to court", intent="get_refund", angry=True)
    assert result["risk_reasons"] == ["refund request", "legal threat: court", nodes.ANGRY_REASON]


def test_ordinary_message_is_not_risky():
    assert check("How do I track my order?") == {"risky": False, "risk_reasons": []}


@pytest.mark.parametrize("risky, expected", [(True, "human_review"), (False, "finalize")])
def test_route_after_risk_check(risky, expected):
    assert graph_module.route_after_risk_check({"risky": risky}) == expected

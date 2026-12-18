"""The Classification schema must match the knowledge base in data/kb/."""

import pytest
from pydantic import ValidationError

from triage import kb
from triage.schemas import CATEGORIES, INTENTS, OTHER, Classification


def test_literals_match_the_kb():
    assert set(CATEGORIES) == set(kb.categories()) | {OTHER}
    assert len(CATEGORIES) == 12          # 11 Bitext categories + OTHER
    assert set(INTENTS) == set(kb.intents())
    assert len(INTENTS) == 27


def test_valid_and_invalid_values():
    ok = Classification(category="REFUND", intent="get_refund", reason="Wants money back.")
    assert ok.intent == "get_refund"
    assert Classification(category=OTHER, intent=None, reason="Off topic.").intent is None

    with pytest.raises(ValidationError):
        Classification(category="WEATHER", intent=None, reason="x")
    with pytest.raises(ValidationError):
        Classification(category="REFUND", intent="make_coffee", reason="x")

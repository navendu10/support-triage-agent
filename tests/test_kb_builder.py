"""Tests for article rendering and placeholder replacement (no embeddings, no network)."""

from triage import kb_builder
from triage.retriever import parse_article


def test_store_placeholders_replaced_customer_placeholders_kept():
    text = ("Call {{Customer Support Phone Number}} during {{Customer Support Hours}} "
            "or visit {{Website URL}} about order {{Order Number}}.")
    out = kb_builder.fill_store_details(text)
    assert kb_builder.STORE_DETAILS["{{Customer Support Phone Number}}"] in out
    assert kb_builder.STORE_DETAILS["{{Website URL}}"] in out
    assert "{{Customer Support Hours}}" not in out
    assert "{{Order Number}}" in out  # per-customer placeholder stays


def test_example_candidates_skip_dev_and_holdout_messages():
    import pandas as pd
    instructions = pd.Series(["Track my order", "track MY order ", "Where is my parcel?", "Need my invoice"])
    excluded = {"where is my parcel?"}  # e.g. a dev message, already normalised
    out = list(kb_builder.example_candidates(instructions, excluded))
    assert out == ["Track my order", "Need my invoice"]  # dev match and duplicate removed


def test_article_examples_section_is_optional():
    without = kb_builder.render_article("ORDER", "track_order", ["a", "b", "c"])
    with_ex = kb_builder.render_article("ORDER", "track_order", ["a", "b", "c"], ["q1", "q2"])
    assert "Example customer questions" not in without
    assert "## Example customer questions" in with_ex and "- q1" in with_ex


def test_article_has_expected_fields(tmp_path):
    text = kb_builder.render_article("REFUND", "track_refund", ["A1 {{Website URL}}", "A2", "A3"])
    path = tmp_path / "REFUND__track_refund.md"
    path.write_text(text, encoding="utf-8")

    meta, title, body = parse_article(path)
    assert meta == {"category": "REFUND", "intent": "track_refund"}
    assert title == "Tracking a refund"
    assert "**When customers ask this:**" in body
    assert body.count("### Answer ") == 3
    assert "{{Website URL}}" not in body

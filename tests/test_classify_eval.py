"""eval-classify metrics, with the classify node faked (no model, no network)."""

import json
import sys
from unittest.mock import patch

import pandas as pd
from langsmith.run_helpers import is_traceable_function

from triage.data import ROOT

sys.path.insert(0, str(ROOT))  # evals/ lives at the project root
from evals import classify_eval  # noqa: E402

DEV = pd.DataFrame({
    "instruction": ["refund please", "where is my parcel", "cancel it", "hello?"],
    "category": ["REFUND", "ORDER", "ORDER", "CONTACT"],
    "intent": ["get_refund", "track_order", "cancel_order", "contact_customer_service"],
})

# What the fake classify node returns for each message.
FAKE_OUTPUTS = {
    # correct
    "refund please": {"category": "REFUND", "intent": "get_refund", "model_category": "REFUND",
                      "category_overridden": False},
    # model said PAYMENT, override fixed it to ORDER: raw wrong, final right
    "where is my parcel": {"category": "ORDER", "intent": "track_order", "model_category": "PAYMENT",
                           "category_overridden": True},
    # right category, wrong intent
    "cancel it": {"category": "ORDER", "intent": "change_order", "model_category": "ORDER",
                  "category_overridden": False},
}


def fake_classify(state):
    if state["message"] not in FAKE_OUTPUTS:
        raise RuntimeError("quota exhausted")  # simulate one failed call
    return {**FAKE_OUTPUTS[state["message"]], "reason": "r"}


def test_classify_one_is_one_trace():
    assert is_traceable_function(classify_eval.classify_one)


def test_metrics_and_saved_json(tmp_path):
    with patch.object(classify_eval, "load_split", return_value=DEV), \
         patch.object(classify_eval.nodes, "classify", fake_classify), \
         patch.object(classify_eval, "RESULTS_DIR", tmp_path):
        summary = classify_eval.run(n=4, out_name="test.json")

    assert summary["category_accuracy_raw"] == 0.5     # 2 of 4 (refund, cancel)
    assert summary["category_accuracy_final"] == 0.75  # 3 of 4 (override fixed one)
    assert summary["intent_accuracy"] == 0.5           # 2 of 4
    assert summary["category_overrides"] == 1
    assert summary["errors"] == 1
    assert summary["top_intent_confusions"] == {"cancel_order -> change_order": 1}

    assert summary["sampling"] == "round-robin by intent, alphabetical, seed 42"
    assert summary["n_intents_covered"] == 4
    assert summary["intents_covered"] == sorted(DEV["intent"])

    saved = json.loads((tmp_path / "test.json").read_text(encoding="utf-8"))
    for key in ["category_accuracy_raw", "category_accuracy_final", "category_overrides",
                "sampling", "n_intents_covered", "intents_covered"]:
        assert saved[key] == summary[key]

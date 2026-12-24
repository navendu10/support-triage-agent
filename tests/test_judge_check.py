"""evals/judge_check.py: exporting examples for hand labels and scoring agreement."""

import json
import sys

import pandas as pd
import pytest

from triage.data import ROOT

sys.path.insert(0, str(ROOT))  # evals/ lives at the project root
from evals import judge_check  # noqa: E402

INTENTS = ["cancel_order", "change_order", "check_invoice", "complaint", "create_account",
           "delete_account", "delivery_period", "edit_account", "get_invoice", "get_refund",
           "payment_issue", "place_order", "recover_password", "review", "track_order"]


def judged_row(i, intent):
    return {"id": f"ex-{i:02d}", "message": f"message {i}", "expected": {"expected_intent": intent},
            "outputs": {"reply": f"reply {i}", "articles": ["article A", "article B"]},
            "scores": {"grounded": i % 2, "uses_customer_details": 1},
            "comments": {"grounded": f"g{i}", "uses_customer_details": f"u{i}"}}


@pytest.fixture
def results_dir(tmp_path, monkeypatch):
    """A finished experiment: 15 judged examples plus 2 handoffs (not judged)."""
    rows = [judged_row(i, intent) for i, intent in enumerate(INTENTS)]
    rows += [{"id": f"handoff-{i}", "message": "a person", "expected": {"expected_intent": None},
              "outputs": {"reply": "A human will follow up."},
              "scores": {"grounded": None, "uses_customer_details": None}, "comments": {}}
             for i in range(2)]
    (tmp_path / "baseline-v1.json").write_text(json.dumps({"examples": rows}), encoding="utf-8")
    monkeypatch.setattr(judge_check, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(judge_check, "AGREEMENT_JSON", tmp_path / "agreement.json")
    return tmp_path


def test_spread_is_even_and_covers_both_ends():
    picks = judge_check.spread(list(range(15)), 10)
    assert len(picks) == 10 and len(set(picks)) == 10
    assert picks[0] == 0 and picks[-1] == 14  # first and last intents both included
    assert judge_check.spread([1, 2, 3], 10) == [1, 2, 3]


def test_export_picks_10_judged_examples_across_intents(results_dir):
    path, n = judge_check.export("baseline-v1", path=results_dir / "judge_check.csv")
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert n == 10 and len(df) == 10
    assert not df.id.str.startswith("handoff").any()  # only judged examples
    assert df.expected_intent.nunique() == 10
    # Not just the first 10 in order: picks span from the first intent to the last.
    assert df.expected_intent.iloc[0] == "cancel_order" and df.expected_intent.iloc[-1] == "track_order"
    assert "change_order" not in set(df.expected_intent)  # every other early row is skipped
    assert set(df.judge_grounded) <= {"true", "false"}
    assert (df.my_grounded == "").all() and (df.my_uses_customer_details == "").all()
    assert "article A" in df.articles[0] and df.judge_grounded_reason[0].startswith("g")


def test_export_refuses_to_overwrite_your_labels(results_dir):
    path = results_dir / "judge_check.csv"
    judge_check.export("baseline-v1", path=path)
    judge_check.export("baseline-v1", path=path)  # no labels yet: fine to redo
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df.loc[0, "my_grounded"] = "true"
    df.to_csv(path, index=False)
    with pytest.raises(FileExistsError):
        judge_check.export("baseline-v1", path=path)
    judge_check.export("baseline-v1", path=path, force=True)


def label(path, grounded, details):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df["my_grounded"], df["my_uses_customer_details"] = grounded, details
    df.to_csv(path, index=False)
    return df


def test_score_counts_agreement_and_both_kinds_of_disagreement(results_dir):
    path, _ = judge_check.export("baseline-v1", path=results_dir / "judge_check.csv")
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    # Agree with the judge everywhere, except flip the first two grounded labels.
    grounded = df.judge_grounded.tolist()
    flipped = {"true": "false", "false": "true"}
    grounded[0], grounded[1] = flipped[grounded[0]], flipped[grounded[1]]
    df = label(path, grounded, ["TRUE"] * 10)  # case does not matter
    summary = judge_check.score(path)
    assert summary["n"] == 10
    assert summary["grounded"]["agreement"] == 0.8 and summary["grounded"]["agree"] == 8
    disagreements = summary["grounded"]["judge_true_you_false"] + summary["grounded"]["judge_false_you_true"]
    assert sorted(disagreements) == sorted(df.id[:2])
    assert summary["uses_customer_details"]["agreement"] == 1.0


def test_score_refuses_missing_labels(results_dir):
    path, _ = judge_check.export("baseline-v1", path=results_dir / "judge_check.csv")
    label(path, ["true"] * 9 + [""], ["false"] * 10)
    with pytest.raises(ValueError) as err:
        judge_check.score(path)
    assert "my_grounded" in str(err.value)


def test_cli_judge_check_commands(results_dir, monkeypatch, capsys):
    from triage import cli
    path = results_dir / "judge_check.csv"
    monkeypatch.setattr(judge_check, "JUDGE_CHECK_CSV", path)
    cli.main(["judge-check-export", "--experiment", "baseline-v1"])
    assert "10 examples" in capsys.readouterr().out
    with pytest.raises(SystemExit) as err:  # no labels yet
        cli.main(["judge-check-score"])
    assert "my_grounded" in str(err.value)
    label(path, pd.read_csv(path, dtype=str).judge_grounded.str.lower(), ["true"] * 10)
    cli.main(["judge-check-score"])
    assert "grounded" in capsys.readouterr().out
    assert json.loads((results_dir / "agreement.json").read_text())["grounded"]["agreement"] == 1.0

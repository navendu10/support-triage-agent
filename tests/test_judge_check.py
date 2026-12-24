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
    assert (df.note == "").all()  # optional, e.g. to explain a corrected label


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
    saved = json.loads((results_dir / "judge_check_agreement.json").read_text())
    assert saved["grounded"]["agreement"] == 1.0 and saved["judge_from"] == "the CSV"


# --- a second round after the judge changed -------------------------------------------

def test_export_excludes_ids_used_in_an_earlier_round(results_dir):
    round1, _ = judge_check.export("baseline-v1", path=results_dir / "judge_check.csv")
    round2, n = judge_check.export("baseline-v1", path=results_dir / "round2.csv",
                                   exclude=[round1])
    ids1 = set(pd.read_csv(round1, dtype=str).id)
    ids2 = set(pd.read_csv(round2, dtype=str).id)
    assert n == 5 and len(ids2) == 5  # 15 judged - 10 already used
    assert not ids1 & ids2
    with pytest.raises(ValueError) as err:  # nothing left to pick
        judge_check.export("baseline-v1", path=results_dir / "round3.csv", exclude=[round1, round2])
    assert "after excluding" in str(err.value)


def write_rejudged(results_dir, flip_ids):
    """A re-judged copy of baseline-v1 where grounded is flipped for flip_ids."""
    data = json.loads((results_dir / "baseline-v1.json").read_text(encoding="utf-8"))
    for r in data["examples"]:
        if r["id"] in flip_ids:
            r["scores"]["grounded"] = 1 - r["scores"]["grounded"]
    (results_dir / "baseline-v1-judge2.json").write_text(json.dumps(data), encoding="utf-8")


def test_score_can_take_the_judge_verdicts_from_another_experiment(results_dir):
    path, _ = judge_check.export("baseline-v1", path=results_dir / "judge_check.csv")
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    label(path, df.judge_grounded, df.judge_uses_customer_details)  # agree with judge v1
    assert judge_check.score(path)["grounded"]["agreement"] == 1.0
    write_rejudged(results_dir, flip_ids=set(df.id[:3]))
    summary = judge_check.score(path, experiment="baseline-v1-judge2")
    assert summary["judge_from"] == "baseline-v1-judge2"
    assert summary["grounded"]["agree"] == 7  # same labels, new verdicts on 3 rows
    assert summary["uses_customer_details"]["agreement"] == 1.0


def test_score_against_an_experiment_needs_every_id_judged(results_dir):
    path, _ = judge_check.export("baseline-v1", path=results_dir / "judge_check.csv")
    label(path, ["true"] * 10, ["true"] * 10)
    data = json.loads((results_dir / "baseline-v1.json").read_text(encoding="utf-8"))
    data["examples"] = data["examples"][1:]  # ex-00 is missing
    (results_dir / "other.json").write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError) as err:
        judge_check.score(path, experiment="other")
    assert "ex-00" in str(err.value)


def test_cli_second_round_options(results_dir, capsys):
    from triage import cli
    round1, round2 = results_dir / "judge_check.csv", results_dir / "round2.csv"
    cli.main(["judge-check-export", "--experiment", "baseline-v1", "--out", str(round1)])
    cli.main(["judge-check-export", "--experiment", "baseline-v1", "--out", str(round2),
              "--exclude", str(round1)])
    assert "5 examples" in capsys.readouterr().out
    for path in (round1, round2):
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        label(path, df.judge_grounded, df.judge_uses_customer_details)
    cli.main(["judge-check-score", "--path", str(round2)])
    assert json.loads((results_dir / "round2_agreement.json").read_text())["n"] == 5
    write_rejudged(results_dir, flip_ids={"ex-00"})
    cli.main(["judge-check-score", "--path", str(round1), "--experiment", "baseline-v1-judge2"])
    out = capsys.readouterr().out
    assert "baseline-v1-judge2" in out and "ex-00" in out
    saved = json.loads((results_dir / "judge_check_vs_baseline-v1-judge2_agreement.json").read_text())
    assert saved["grounded"]["agree"] == 9


def test_relative_paths_count_from_the_project_root():
    assert judge_check.resolve("evals/judge_check.csv") == ROOT / "evals" / "judge_check.csv"

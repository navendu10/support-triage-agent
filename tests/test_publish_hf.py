"""scripts/publish_hf_dataset.py with a fake HfApi: nothing is published."""

import sys
from unittest.mock import patch

import pytest

from triage.data import ROOT

sys.path.insert(0, str(ROOT))  # evals/ and scripts/ live at the project root
from evals import build_eval_set as bes  # noqa: E402
from scripts import publish_hf_dataset as hf  # noqa: E402


@pytest.fixture
def labelled_df():
    df = bes.build_rows()
    df["should_escalate"] = ["true" if i % 2 else "false" for i in range(len(df))]
    return df


def test_publish_refuses_unlabelled_rows(tmp_path):
    with patch.object(hf, "load_eval_set", lambda: bes.build_rows()), \
         pytest.raises(SystemExit) as err:
        hf.main(["someone/eval", "--dry-run"])
    assert "Not published" in str(err.value)


def test_dry_run_prints_card_and_uploads_nothing(labelled_df, capsys):
    df = labelled_df
    with patch.object(hf, "load_eval_set", lambda: df), \
         patch.object(hf, "publish", side_effect=AssertionError("must not upload")):
        hf.main(["someone/eval", "--dry-run"])
    card = capsys.readouterr().out
    for text in ["license: cdla-sharing-1.0", "Bitext", "should_escalate",
                 "assigned by hand", "expected_route", "32 customer-support messages"]:
        assert text in card


def test_publish_uploads_csv_and_card_as_public_dataset(labelled_df):
    df = labelled_df
    recorded = {}

    class FakeHfApi:
        def __init__(self, token):
            recorded["token"] = token

        def create_repo(self, repo_id, **kwargs):
            recorded["repo"] = (repo_id, kwargs)

        def create_commit(self, repo_id, operations, **kwargs):
            recorded["files"] = [op.path_in_repo for op in operations]

    with patch("huggingface_hub.HfApi", FakeHfApi):
        url = hf.publish("someone/eval", df, token="hf_test")
    assert url == "https://huggingface.co/datasets/someone/eval"
    assert recorded["repo"] == ("someone/eval", {"repo_type": "dataset", "private": False,
                                                 "exist_ok": True})
    assert recorded["files"] == ["eval_set.csv", "README.md"]
    assert recorded["token"] == "hf_test"


def test_missing_token_stops_before_uploading(labelled_df, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with patch.object(hf, "load_eval_set", lambda: labelled_df), \
         patch.object(hf, "load_dotenv", lambda *a: None), \
         patch.object(hf, "publish", side_effect=AssertionError("must not upload")), \
         pytest.raises(SystemExit) as err:
        hf.main(["someone/eval"])
    assert "HF_TOKEN is not set" in str(err.value)

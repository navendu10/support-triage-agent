"""The eval set: building the CSV, label checks and the LangSmith upload.

LangSmith is replaced by a fake client: no network.
"""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from triage.data import ROOT
from triage.schemas import CATEGORIES, INTENTS

sys.path.insert(0, str(ROOT))  # evals/ and scripts/ live at the project root
from evals import build_eval_set as bes  # noqa: E402
from evals import upload_eval_set as ues  # noqa: E402


@pytest.fixture
def labelled_csv(tmp_path):
    """A written eval set with every row labelled (alternating true/false)."""
    df = bes.build_rows()
    df["should_escalate"] = ["true" if i % 2 else "false" for i in range(len(df))]
    path = tmp_path / "eval_set.csv"
    df.to_csv(path, index=False)
    return path


# --- building the CSV ------------------------------------------------------------

def test_build_rows_shape_and_empty_labels():
    df = bes.build_rows()
    assert list(df.columns) == bes.COLUMNS
    assert len(df) == 32 and df.id.is_unique
    bitext = df[df.source == "bitext"]
    assert len(bitext) == 27 and bitext.expected_intent.nunique() == 27  # one per intent
    assert (df.should_escalate == "").all()  # the owner labels these by hand
    # Every expected label is a value the classifier can actually return.
    assert set(df.expected_category) <= set(CATEGORIES)
    assert set(df.expected_intent) - {""} <= set(INTENTS)


def test_expected_route_follows_the_graph_rule():
    df = bes.build_rows()
    handoff = df[df.expected_route == "handoff"]
    # The Bitext contact_human_agent row, the off-topic question and the "real person" request.
    assert set(handoff.id) == {"bitext-9453", "hw-4", "hw-5"}
    bitext = df[df.source == "bitext"]
    assert ((bitext.expected_intent == "contact_human_agent") == (bitext.expected_route == "handoff")).all()


def test_handwritten_court_shoes_row():
    row = bes.build_rows().set_index("id").loc["hw-2"]
    assert "court shoes" in row.message
    assert (row.expected_category, row.expected_intent, row.expected_route) == \
        ("ORDER", "change_order", "retrieve")


def test_committed_csv_matches_the_builder_apart_from_labels():
    """evals/eval_set.csv is committed; it must be what build_rows() produces."""
    committed = bes.load_eval_set()
    built = bes.build_rows()
    cols = [c for c in bes.COLUMNS if c != "should_escalate"]
    assert committed[cols].equals(built[cols])


def test_write_refuses_to_overwrite_without_force(tmp_path):
    path = tmp_path / "eval_set.csv"
    path.write_text("my labels", encoding="utf-8")
    with pytest.raises(FileExistsError):
        bes.write_eval_set(path)
    assert path.read_text(encoding="utf-8") == "my labels"  # untouched
    bes.write_eval_set(path, force=True)
    assert len(bes.load_eval_set(path)) == 32


def test_parse_labels(labelled_csv):
    df = bes.load_eval_set(labelled_csv)
    df.loc[0, "should_escalate"] = " TRUE "  # case and spaces are fine
    labels = bes.parse_labels(df)
    assert labels[0] is True and labels[2] is False
    df.loc[1, "should_escalate"] = ""
    df.loc[3, "should_escalate"] = "maybe"
    with pytest.raises(ValueError) as err:
        bes.parse_labels(df)
    assert df.id[1] in str(err.value) and df.id[3] in str(err.value) and "2 row(s)" in str(err.value)


# --- LangSmith upload ------------------------------------------------------------

class FakeLangSmith:
    """Just enough of langsmith.Client: keeps examples in a dict."""

    def __init__(self):
        self.datasets, self.examples, self.calls = {}, {}, []

    def has_dataset(self, *, dataset_name):
        return dataset_name in self.datasets

    def create_dataset(self, name, description=None):
        self.calls.append("create_dataset")
        self.datasets[name] = SimpleNamespace(id="ds-1", name=name)
        return self.datasets[name]

    def read_dataset(self, *, dataset_name):
        return self.datasets[dataset_name]

    def list_examples(self, *, dataset_id):
        return [SimpleNamespace(id=i) for i in self.examples]

    def create_examples(self, *, dataset_id, examples):
        self.calls.append("create_examples")
        for e in examples:
            assert e["id"] not in self.examples, "duplicate example created"
            self.examples[e["id"]] = e["reference_outputs"]

    def update_examples(self, *, dataset_id, updates):
        self.calls.append("update_examples")
        for e in updates:
            self.examples[e["id"]] = e["outputs"]


def test_upload_creates_then_updates_without_duplicates(labelled_csv):
    client = FakeLangSmith()
    first = ues.upload(client, labelled_csv)
    assert first == {"dataset": ues.DATASET_NAME, "created": 32, "updated": 0, "not_in_csv": 0}
    second = ues.upload(client, labelled_csv)  # same CSV again
    assert second == {"dataset": ues.DATASET_NAME, "created": 0, "updated": 32, "not_in_csv": 0}
    assert len(client.examples) == 32
    assert client.calls.count("create_dataset") == 1


def test_upload_example_contents(labelled_csv):
    examples = ues.to_examples(bes.load_eval_set(labelled_csv))
    hw4 = next(e for e in examples if e["metadata"]["id"] == "hw-4")
    assert hw4["inputs"] == {"message": "What's the weather in Mumbai?"}
    assert hw4["outputs"]["expected_intent"] is None  # empty in the CSV
    assert isinstance(hw4["outputs"]["should_escalate"], bool)
    assert hw4["id"] == ues.example_id("hw-4")  # deterministic: same row, same id


def test_upload_refuses_unlabelled_rows(tmp_path):
    path = bes.write_eval_set(tmp_path / "eval_set.csv")  # all labels empty
    client = FakeLangSmith()
    with pytest.raises(ValueError):
        ues.upload(client, path)
    assert client.calls == []  # nothing was sent


def test_cli_eval_upload_runs_untraced():
    from langsmith import tracing_context
    from langsmith.utils import tracing_is_enabled

    from triage import cli
    seen = []
    with tracing_context(enabled=True), \
         patch("evals.upload_eval_set.run", lambda: seen.append(tracing_is_enabled())):
        cli.main(["eval-upload"])
    assert seen == [False]

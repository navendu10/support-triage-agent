"""Tests for the data split. Uses a small fake dataset: no files, no network."""

import pandas as pd

from triage import data


def fake_raw(n_intents: int = 30, rows_per_intent: int = 40) -> pd.DataFrame:
    rows = [
        {"instruction": f"msg {i} {j}", "category": f"CAT{i % 5}", "intent": f"intent_{i}",
         "response": "r", "flags": "B"}
        for i in range(n_intents) for j in range(rows_per_intent)
    ]
    df = pd.DataFrame(rows)
    df.insert(0, "row_id", range(len(df)))
    return df


def test_split_is_reproducible():
    raw = fake_raw()
    h1, d1 = data.make_splits(raw)
    h2, d2 = data.make_splits(raw)
    assert list(h1["row_id"]) == list(h2["row_id"])
    assert list(d1["row_id"]) == list(d2["row_id"])


def test_split_sizes_and_stratification():
    raw = fake_raw()
    holdout, dev = data.make_splits(raw)
    assert len(holdout) == data.HOLDOUT_SIZE and len(dev) == data.DEV_SIZE
    # 300 rows over 30 intents -> exactly 10 per intent
    assert set(holdout["intent"].value_counts()) == {10}


def test_no_overlap_between_splits_and_build_set():
    raw = fake_raw()
    holdout, dev = data.make_splits(raw)
    build = data.build_set(raw, holdout, dev)
    h, d, b = set(holdout["row_id"]), set(dev["row_id"]), set(build["row_id"])
    assert not (h & d) and not (h & b) and not (d & b)
    assert len(h) + len(d) + len(b) == len(raw)  # nothing lost


def test_build_set_uses_row_ids_from_split_files(tmp_path):
    """The build set is defined by the saved row_ids, not by re-running the split."""
    raw = fake_raw()
    holdout, dev = data.make_splits(raw)
    holdout.to_csv(tmp_path / "h.csv", index=False)
    dev.to_csv(tmp_path / "d.csv", index=False)

    # Drop one row from the saved holdout file: that row must now be in the build set.
    saved_holdout = pd.read_csv(tmp_path / "h.csv").iloc[1:]
    removed_id = holdout["row_id"].iloc[0]
    build = data.build_set(raw, saved_holdout, pd.read_csv(tmp_path / "d.csv"))
    assert removed_id in set(build["row_id"])
    assert len(build) == len(raw) - len(saved_holdout) - len(dev)


# --- eval_sample: evaluation rows spread across intents ----------------------


def sorted_by_intent(n_intents: int = 27, rows_per_intent: int = 11) -> pd.DataFrame:
    """Like dev.csv: rows grouped by intent, so head(n) would cover few intents."""
    return fake_raw(n_intents, rows_per_intent)


def test_eval_sample_27_covers_every_intent_once_and_is_reproducible():
    dev = sorted_by_intent()
    assert dev.head(27)["intent"].nunique() == 3  # the old "first N" problem

    first = data.eval_sample(dev, 27)
    again = data.eval_sample(dev, 27)
    assert first["intent"].nunique() == 27
    assert set(first["intent"].value_counts()) == {1}
    assert list(first["row_id"]) == list(again["row_id"])  # same seed -> same rows, same order


def test_eval_sample_54_gives_two_per_intent_and_large_n_returns_all():
    dev = sorted_by_intent()
    assert set(data.eval_sample(dev, 54)["intent"].value_counts()) == {2}
    assert len(data.eval_sample(dev, 10_000)) == len(dev)  # no error when n > rows


def test_eval_sample_27_on_real_dev_split_covers_all_27_intents():
    dev = data.load_split("dev")  # committed file, no network
    assert data.eval_sample(dev, 27)["intent"].nunique() == 27

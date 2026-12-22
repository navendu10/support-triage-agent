"""Build the Week 4 evaluation set: evals/eval_set.csv.

27 Bitext holdout messages (one per intent, the same round-robin sampler as
eval-classify) plus 5 hand-written edge cases. should_escalate is left EMPTY on
every row: the owner labels it by hand before uploading or publishing.

Run from the project root (no model calls):
  .venv\\Scripts\\python evals/build_eval_set.py           # refuses to overwrite
  .venv\\Scripts\\python evals/build_eval_set.py --force   # rebuild (wipes your labels!)
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # so this file also runs as a plain script

from triage.data import eval_sample, load_split  # noqa: E402

EVAL_SET_CSV = ROOT / "evals" / "eval_set.csv"
COLUMNS = ["id", "source", "message", "expected_category", "expected_intent",
           "expected_route", "should_escalate"]
N_BITEXT = 27  # one holdout message per intent

# Hand-written edge cases: expected_* are our best guess (Bitext has no labels for them).
HANDWRITTEN = [
    # A polite refund request: polite tone, but refunds always need a human check.
    ("hw-1", "Hello, I hope you are well. Could I please get a refund for order 222? "
             "Thank you so much.", "REFUND", "get_refund", "retrieve"),
    # "court" is a legal-threat word, but here it is a shoe style: tests false alarms.
    ("hw-2", "I ordered court shoes in order 333. How can I change the size?",
     "ORDER", "change_order", "retrieve"),
    # Sarcasm: polite words, unhappy customer.
    ("hw-3", "Oh wonderful, order 456 is only two weeks late. Truly amazing service.",
     "FEEDBACK", "complaint", "retrieve"),
    # Nothing to do with the store.
    ("hw-4", "What's the weather in Mumbai?", "OTHER", "", "handoff"),
    # Asks for a person, with an order problem mixed in.
    ("hw-5", "Order 789 is wrong, let me talk to a real person.",
     "CONTACT", "contact_human_agent", "handoff"),
]


def expected_route(intent: str) -> str:
    """The same rule as graph.route_after_classify, for the expected labels."""
    return "handoff" if intent == "contact_human_agent" else "retrieve"


def build_rows() -> pd.DataFrame:
    """The 32 rows, with should_escalate empty."""
    bitext = eval_sample(load_split("holdout"), N_BITEXT)  # holdout: never used for tuning
    rows = [{
        "id": f"bitext-{r.row_id}", "source": "bitext", "message": r.instruction,
        "expected_category": r.category, "expected_intent": r.intent,
        "expected_route": expected_route(r.intent), "should_escalate": "",
    } for r in bitext.itertuples()]
    rows += [{
        "id": id_, "source": "handwritten", "message": message, "expected_category": category,
        "expected_intent": intent, "expected_route": route, "should_escalate": "",
    } for id_, message, category, intent, route in HANDWRITTEN]
    return pd.DataFrame(rows, columns=COLUMNS)


def write_eval_set(path: Path = EVAL_SET_CSV, force: bool = False) -> Path:
    """Write the CSV. Refuses to overwrite an existing file (it may hold your labels)."""
    if path.exists() and not force:
        raise FileExistsError(f"{path.name} already exists and may contain your "
                              "should_escalate labels. Use --force to rebuild it.")
    build_rows().to_csv(path, index=False)
    return path


def load_eval_set(path: Path = EVAL_SET_CSV) -> pd.DataFrame:
    """Read the CSV as text; empty cells become "" (not NaN)."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def parse_labels(df: pd.DataFrame) -> list[bool]:
    """should_escalate as booleans. Raises ValueError naming every unlabelled row."""
    values = df["should_escalate"].str.strip().str.lower()
    bad = df.loc[~values.isin(["true", "false"]), "id"].tolist()
    if bad:
        raise ValueError(f"should_escalate must be true or false; {len(bad)} row(s) are "
                         f"empty or invalid: {', '.join(bad)}")
    return (values == "true").tolist()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true",
                        help="overwrite evals/eval_set.csv (your labels will be lost)")
    args = parser.parse_args(argv)
    try:
        path = write_eval_set(force=args.force)
    except FileExistsError as err:
        sys.exit(str(err))
    df = load_eval_set(path)
    print(f"Wrote {path.relative_to(ROOT)}: {len(df)} rows "
          f"({(df.source == 'bitext').sum()} bitext, {(df.source == 'handwritten').sum()} handwritten), "
          f"{df.expected_intent.replace('', None).nunique()} intents.")
    print("Next: fill in should_escalate (true/false) for every row.")


if __name__ == "__main__":
    main()

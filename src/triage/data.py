"""Load the Bitext dataset and split it into holdout, dev and build sets.

- holdout (300): the final exam. Never used to build the KB or to tune anything.
- dev (300): used while developing, e.g. to measure retrieval.
- build: every other row. Only this set may be used to build the knowledge base.

The holdout and dev files are saved with a `row_id` (the row's position in the
original CSV). The build set is defined as "every row_id not in those files",
so it is always exactly the complement, even if the split code changes later.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_CSV = ROOT / "data" / "raw" / "bitext.csv"
SPLITS_DIR = ROOT / "data" / "splits"
HOLDOUT_CSV = SPLITS_DIR / "holdout.csv"
DEV_CSV = SPLITS_DIR / "dev.csv"

SEED = 42
HOLDOUT_SIZE = 300
DEV_SIZE = 300


def load_raw(path: Path = RAW_CSV) -> pd.DataFrame:
    """Read the raw Bitext CSV and add a row_id column (original row index)."""
    if not Path(path).exists():
        raise FileNotFoundError(
            f"{path} not found. Download it first with:\n"
            "  .venv\\Scripts\\python scripts/check_setup.py"
        )
    df = pd.read_csv(path)
    df.insert(0, "row_id", range(len(df)))
    return df


def stratified_sample(df: pd.DataFrame, n: int, seed: int = SEED) -> pd.DataFrame:
    """Pick n rows with (as near as possible) the same number per intent.

    How: shuffle with a fixed seed, number the rows within each intent
    (0, 1, 2, ...), then take rows in order of that number. So every intent
    gives its 1st row, then every intent its 2nd row, and so on, until n rows.
    """
    shuffled = df.sample(frac=1, random_state=seed)
    rank = shuffled.groupby("intent").cumcount()
    # A stable sort keeps the shuffled order between rows with the same rank.
    ordered = shuffled.assign(_rank=rank).sort_values("_rank", kind="stable")
    return ordered.head(n).drop(columns="_rank").sort_values("row_id")


EVAL_SAMPLING = "round-robin by intent, alphabetical, seed 42"


def eval_sample(df: pd.DataFrame, n: int, seed: int = SEED) -> pd.DataFrame:
    """Pick n evaluation rows spread evenly across intents.

    Why: dev.csv is sorted by row_id, and Bitext rows are grouped by intent, so
    "the first 30 rows" covers only 3 of the 27 intents.

    How: shuffle rows within each intent (fixed seed), then go round the intents
    in alphabetical order taking one row each time: 1st row of every intent,
    then 2nd row of every intent, ... So n=27 gives one message per intent and
    n=54 gives two. The same n and seed always give the same rows.
    (stratified_sample above is similar, but it made the committed split files,
    so it must not change.)
    """
    shuffled = df.sample(frac=1, random_state=seed)
    rank = shuffled.groupby("intent").cumcount()  # 0 for each intent's 1st row, 1 for its 2nd, ...
    ordered = shuffled.assign(_rank=rank).sort_values(["_rank", "intent"], kind="stable")
    return ordered.head(n).drop(columns="_rank")


def make_splits(df: pd.DataFrame, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (holdout, dev). Dev is drawn only from rows not in holdout."""
    holdout = stratified_sample(df, HOLDOUT_SIZE, seed)
    remaining = df[~df["row_id"].isin(holdout["row_id"])]
    dev = stratified_sample(remaining, DEV_SIZE, seed)
    return holdout, dev


def build_set(raw: pd.DataFrame, holdout: pd.DataFrame, dev: pd.DataFrame) -> pd.DataFrame:
    """All rows whose row_id is in neither the holdout nor the dev file."""
    excluded = set(holdout["row_id"]) | set(dev["row_id"])
    return raw[~raw["row_id"].isin(excluded)]


def load_split(name: str) -> pd.DataFrame:
    """Load a saved split: 'holdout' or 'dev'."""
    path = {"holdout": HOLDOUT_CSV, "dev": DEV_CSV}[name]
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: .venv\\Scripts\\python -m triage.cli split")
    return pd.read_csv(path)


def load_build_set() -> pd.DataFrame:
    """The build set, from the raw CSV minus the saved holdout and dev rows."""
    return build_set(load_raw(), load_split("holdout"), load_split("dev"))


def run_split() -> None:
    """CLI entry point: create the splits, save them, print counts."""
    raw = load_raw()
    holdout, dev = make_splits(raw)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    holdout.to_csv(HOLDOUT_CSV, index=False)
    dev.to_csv(DEV_CSV, index=False)
    build = build_set(raw, holdout, dev)

    counts = pd.DataFrame({
        "holdout": holdout["category"].value_counts(),
        "dev": dev["category"].value_counts(),
        "build": build["category"].value_counts(),
    }).fillna(0).astype(int)
    print(counts.to_string())
    print(f"\nTotal: holdout={len(holdout)}, dev={len(dev)}, build={len(build)}")
    print(f"Saved {HOLDOUT_CSV.relative_to(ROOT)} and {DEV_CSV.relative_to(ROOT)}")

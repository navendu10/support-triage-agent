"""Check the LLM judge against your own labels.

1. Export 10 judged examples from a finished experiment (no model calls):
     .venv\\Scripts\\python -m triage.cli judge-check-export --experiment baseline-v1
2. Open evals/judge_check.csv and fill my_grounded and my_uses_customer_details
   with true or false, using the same definitions as the judge (see JUDGE_PROMPTS).
   The note column is optional, e.g. to explain a corrected label.
3. Compute how often you and the judge agree:
     .venv\\Scripts\\python -m triage.cli judge-check-score

After the judge prompt changed (eval-rejudge writes baseline-v1-judge2.json):
  Your round-1 labels against the new judge, same rows, no new labelling:
     judge-check-score --experiment baseline-v1-judge2
  A second round on NEW examples (the honest, out-of-sample check):
     judge-check-export --experiment baseline-v1-judge2 --exclude evals/judge_check.csv --out evals/judge_check_round2.csv
     judge-check-score --path evals/judge_check_round2.csv
"""

import json
from pathlib import Path

import pandas as pd

from triage.data import ROOT

RESULTS_DIR = ROOT / "evals" / "results"
JUDGE_CHECK_CSV = ROOT / "evals" / "judge_check.csv"
METRICS = ("grounded", "uses_customer_details")
N_EXAMPLES = 10


def bool_text(score) -> str:
    return "true" if score else "false"


def resolve(path) -> Path:
    """A path typed on the command line: relative paths count from the project root."""
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def load_results(experiment: str) -> dict:
    return json.loads((RESULTS_DIR / f"{experiment}.json").read_text(encoding="utf-8"))


def is_judged(row: dict) -> bool:
    """The judge actually scored it: a drafted reply and no judge error."""
    return all(row["scores"].get(m) is not None for m in METRICS)


def labelled_ids(paths) -> set:
    """Ids already in earlier judge-check files, so a new round uses fresh examples."""
    ids = set()
    for path in paths or []:
        ids |= set(pd.read_csv(resolve(path), dtype=str, keep_default_na=False)["id"])
    return ids


def spread(rows: list, n: int) -> list:
    """n rows evenly spaced through the list (all of them if there are fewer).

    The rows are in eval-set order, which goes round-robin through the intents
    alphabetically, so evenly spaced picks cover the whole intent list, not just
    the first few intents.
    """
    if len(rows) <= n:
        return rows
    return [rows[round(i * (len(rows) - 1) / (n - 1))] for i in range(n)]


def export(experiment: str, path=None, n: int = N_EXAMPLES, force: bool = False,
           exclude=None):
    """Write n judged examples with the judge's verdicts and empty columns for yours.

    exclude: earlier judge-check CSVs whose ids must not be picked again.
    """
    path = resolve(path) if path else JUDGE_CHECK_CSV  # looked up now, not at import
    if path.exists() and not force:
        existing = pd.read_csv(path, dtype=str, keep_default_na=False)
        if (existing[[f"my_{m}" for m in METRICS]] != "").any().any():
            raise FileExistsError(f"{path.name} already has your labels. Use --force to replace it.")
    used = labelled_ids(exclude)
    judged = [r for r in load_results(experiment)["examples"] if is_judged(r) and r["id"] not in used]
    if not judged:
        raise ValueError(f"no judged examples left in {experiment}.json"
                         + (" after excluding earlier ones" if used else ""))
    rows = [{
        "id": r["id"],
        "expected_intent": r["expected"].get("expected_intent") or "",
        "message": r["message"],
        "reply": r["outputs"].get("reply") or "",
        "articles": "\n\n---\n\n".join(r["outputs"].get("articles") or []),
        "judge_grounded": bool_text(r["scores"]["grounded"]),
        "judge_grounded_reason": r["comments"].get("grounded", ""),
        "judge_uses_customer_details": bool_text(r["scores"]["uses_customer_details"]),
        "judge_uses_customer_details_reason": r["comments"].get("uses_customer_details", ""),
        "my_grounded": "",
        "my_uses_customer_details": "",
        "note": "",
    } for r in spread(judged, n)]
    pd.DataFrame(rows).to_csv(path, index=False)
    return path, len(rows)


def score(path=None, experiment: str | None = None) -> dict:
    """Agreement between the judge and your labels, per metric.

    experiment: take the judge's verdicts from that results file instead of the
    CSV (e.g. a re-judged run), keeping your labels. Same rows, new judge.
    """
    path = resolve(path) if path else JUDGE_CHECK_CSV
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if experiment:
        by_id = {r["id"]: r for r in load_results(experiment)["examples"]}
        missing = [i for i in df["id"] if i not in by_id or not is_judged(by_id[i])]
        if missing:
            raise ValueError(f"not judged in {experiment}.json: {', '.join(missing)}")
        for m in METRICS:
            df[f"judge_{m}"] = [bool_text(by_id[i]["scores"][m]) for i in df["id"]]
    summary = {"file": path.name, "judge_from": experiment or "the CSV", "n": len(df)}
    for m in METRICS:
        mine = df[f"my_{m}"].str.strip().str.lower()
        bad = df.loc[~mine.isin(["true", "false"]), "id"].tolist()
        if bad:
            raise ValueError(f"my_{m} must be true or false; missing or invalid for: {', '.join(bad)}")
        judge = df[f"judge_{m}"].str.lower()
        agree = mine == judge
        summary[m] = {
            "agreement": round(float(agree.mean()), 3),
            "agree": int(agree.sum()),
            # The two ways to disagree tell different stories about the judge.
            "judge_true_you_false": df.loc[(judge == "true") & (mine == "false"), "id"].tolist(),
            "judge_false_you_true": df.loc[(judge == "false") & (mine == "true"), "id"].tolist(),
        }
    return summary


def agreement_path(csv_path: Path, experiment: str | None) -> Path:
    """judge_check.csv -> judge_check_agreement.json; one file per (CSV, judge) pair."""
    suffix = f"_vs_{experiment}" if experiment else ""
    return RESULTS_DIR / f"{csv_path.stem}{suffix}_agreement.json"


def run_export(experiment: str, force: bool = False, out=None, exclude=None) -> None:
    path, n = export(experiment, path=out, force=force, exclude=exclude)
    print(f"Wrote {path} with {n} examples from {experiment}.")
    print("Next: fill my_grounded and my_uses_customer_details (true/false), "
          "then run judge-check-score.")


def run_score(path=None, experiment: str | None = None) -> None:
    csv_path = resolve(path) if path else JUDGE_CHECK_CSV
    summary = score(csv_path, experiment)
    out = agreement_path(csv_path, experiment)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Judge ({summary['judge_from']}) vs your labels in {summary['file']} "
          f"({summary['n']} examples)")
    for m in METRICS:
        s = summary[m]
        print(f"  {m:<24} {s['agreement']:.0%} agree ({s['agree']}/{summary['n']})")
        if s["judge_true_you_false"]:
            print(f"      judge said true, you said false: {', '.join(s['judge_true_you_false'])}")
        if s["judge_false_you_true"]:
            print(f"      judge said false, you said true: {', '.join(s['judge_false_you_true'])}")
    print(f"Saved {out}")

"""Check the LLM judge against your own labels.

1. Export 10 judged examples from a finished experiment (no model calls):
     .venv\\Scripts\\python -m triage.cli judge-check-export --experiment baseline-v1
2. Open evals/judge_check.csv and fill my_grounded and my_uses_customer_details
   with true or false, using the same definitions as the judge (see JUDGE_PROMPT).
3. Compute how often you and the judge agree:
     .venv\\Scripts\\python -m triage.cli judge-check-score
"""

import json

import pandas as pd

from triage.data import ROOT

RESULTS_DIR = ROOT / "evals" / "results"
JUDGE_CHECK_CSV = ROOT / "evals" / "judge_check.csv"
AGREEMENT_JSON = RESULTS_DIR / "judge_check_agreement.json"
METRICS = ("grounded", "uses_customer_details")
N_EXAMPLES = 10


def bool_text(score) -> str:
    return "true" if score else "false"


def spread(rows: list, n: int) -> list:
    """n rows evenly spaced through the list (all of them if there are fewer).

    The rows are in eval-set order, which goes round-robin through the intents
    alphabetically, so evenly spaced picks cover the whole intent list, not just
    the first few intents.
    """
    if len(rows) <= n:
        return rows
    return [rows[round(i * (len(rows) - 1) / (n - 1))] for i in range(n)]


def export(experiment: str, path=None, n: int = N_EXAMPLES, force: bool = False):
    """Write n judged examples with the judge's verdicts and empty columns for yours."""
    path = path or JUDGE_CHECK_CSV  # looked up now, not when the module loads
    if path.exists() and not force:
        existing = pd.read_csv(path, dtype=str, keep_default_na=False)
        if (existing[[f"my_{m}" for m in METRICS]] != "").any().any():
            raise FileExistsError(f"{path.name} already has your labels. Use --force to replace it.")
    result = json.loads((RESULTS_DIR / f"{experiment}.json").read_text(encoding="utf-8"))
    # Only examples the judge actually scored (drafted replies, no judge error).
    judged = [r for r in result["examples"] if all(r["scores"].get(m) is not None for m in METRICS)]
    if not judged:
        raise ValueError(f"no judged examples in {experiment}.json")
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
    } for r in spread(judged, n)]
    pd.DataFrame(rows).to_csv(path, index=False)
    return path, len(rows)


def score(path=None) -> dict:
    """Agreement between the judge and your labels, per metric."""
    path = path or JUDGE_CHECK_CSV
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    summary = {"n": len(df)}
    for m in METRICS:
        mine = df[f"my_{m}"].str.strip().str.lower()
        bad = df.loc[~mine.isin(["true", "false"]), "id"].tolist()
        if bad:
            raise ValueError(f"my_{m} must be true or false; missing or invalid for: {', '.join(bad)}")
        judge = df[f"judge_{m}"].str.lower()
        agree = mine == judge
        summary[m] = {
            "agreement": round(agree.mean(), 3),
            "agree": int(agree.sum()),
            # The two ways to disagree tell different stories about the judge.
            "judge_true_you_false": df.loc[(judge == "true") & (mine == "false"), "id"].tolist(),
            "judge_false_you_true": df.loc[(judge == "false") & (mine == "true"), "id"].tolist(),
        }
    return summary


def run_export(experiment: str, force: bool = False) -> None:
    path, n = export(experiment, force=force)
    print(f"Wrote {path} with {n} examples from {experiment}.")
    print("Next: fill my_grounded and my_uses_customer_details (true/false), "
          "then run judge-check-score.")


def run_score() -> None:
    summary = score()
    AGREEMENT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Judge vs your labels ({summary['n']} examples)")
    for m in METRICS:
        s = summary[m]
        print(f"  {m:<24} {s['agreement']:.0%} agree ({s['agree']}/{summary['n']})")
        if s["judge_true_you_false"]:
            print(f"      judge said true, you said false: {', '.join(s['judge_true_you_false'])}")
        if s["judge_false_you_true"]:
            print(f"      judge said false, you said true: {', '.join(s['judge_false_you_true'])}")
    print(f"Saved {AGREEMENT_JSON}")

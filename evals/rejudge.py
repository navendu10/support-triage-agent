"""Re-run ONLY the LLM judge on a saved experiment, with the current judge prompt.

Run through the CLI (test with --limit 3 first; Gemini quota is tight):
  .venv\\Scripts\\python -m triage.cli eval-rejudge --experiment baseline-v1 --limit 3
  .venv\\Scripts\\python -m triage.cli eval-rejudge --experiment baseline-v1

Why: the judge prompt changed (v1 -> v2) but the replies did not. Re-judging the
saved replies costs 1 call per drafted reply, instead of 3 calls per example for a
fresh eval-run, and keeps the replies identical, so any change in the scores
comes from the judge alone.

Reads evals/results/<experiment>.json and writes evals/results/<experiment>-judge2.json.
The other scores (category, intent, route, escalation) are copied unchanged.
Results stay local: no new LangSmith experiment is created (the judge calls are
still traced, because eval-rejudge is a traced command).
"""

import copy
import json
from datetime import datetime, timezone

from evals.run_eval import (RESULTS_DIR, check_experiment_name, judge, print_summary,
                            summarize)
from triage.prompts import JUDGE_VERSION

JUDGE_KEYS = ("grounded", "uses_customer_details")
SUFFIX = "-judge2"  # the file name says which judge graded it (v2)


def rejudge(experiment: str, limit: int | None = None, force: bool = False) -> dict:
    """Judge every drafted reply in a saved experiment again and save a new results file."""
    check_experiment_name(experiment)
    source = json.loads((RESULTS_DIR / f"{experiment}.json").read_text(encoding="utf-8"))
    out_name = f"{experiment}{SUFFIX}"
    out_path = RESULTS_DIR / f"{out_name}.json"
    if out_path.exists() and not force:
        raise FileExistsError(f"{out_path.name} already exists. Use --force to replace it.")

    rows = copy.deepcopy(source["examples"])  # never change the source results
    drafted = [r for r in rows if r["outputs"].get("route") == "retrieve"]
    if limit:
        # A smoke test: keep only the first N drafted replies, like eval-run --limit.
        drafted = drafted[:limit]
        rows = drafted
    print(f"Re-judging {len(drafted)} drafted repl{'y' if len(drafted) == 1 else 'ies'} "
          f"one at a time (1 judge call each)...")
    for row in drafted:
        # Same evaluator as eval-run, on the saved message, reply and articles.
        for r in judge({"message": row["message"]}, row["outputs"])["results"]:
            row["scores"][r["key"]], row["comments"][r["key"]] = r["score"], r["comment"]

    result = {
        **source,
        "experiment": out_name,
        "rejudged_from": experiment,
        "judge_prompt": JUDGE_VERSION,
        "rejudged_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "limit": limit if limit else source.get("limit"),
        "n": len(rows),
        "summary": summarize(rows),
        "examples": rows,
    }
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print_summary(result)
    print(f"\nSaved {out_path}")
    return result

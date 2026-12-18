"""Classification evaluation: how often does the classify node get it right?

Runs ONLY the classify node (one chat model call per message) on N dev messages
spread across intents (see triage.data.eval_sample), one at a time
(concurrency 1) to respect the Gemini free tier. At the rate limit in config.py
(6 calls/minute), --n 27 (one message per intent) takes about 5 minutes.

Run: .venv\\Scripts\\python -m triage.cli eval-classify --n 27 --out classify_baseline.json
"""

import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from langsmith import traceable

from triage import nodes
from triage.config import DEFAULT_CHAT_MODEL
from triage.data import EVAL_SAMPLING, eval_sample, load_split

RESULTS_DIR = Path(__file__).resolve().parent / "results"


# @traceable makes each message ONE LangSmith trace named "classify-eval", with
# the model call nested inside. The expected labels are arguments, so they show
# up in the trace inputs next to the model's answer for easy comparison.
@traceable(name="classify-eval")
def classify_one(message: str, expected_category: str, expected_intent: str) -> dict:
    return nodes.classify({"message": message})


def run(n: int = 30, out_name: str = "classify_latest.json") -> dict:
    # Spread across intents: n=27 tests every intent once (dev.csv is grouped by intent).
    dev = eval_sample(load_split("dev"), n)
    print(f"Classifying {len(dev)} dev messages one at a time (about {len(dev) / 6:.0f} min)...")

    raw_ok = final_ok = intent_ok = overrides = errors = 0
    confusions = Counter()
    for i, row in enumerate(dev.itertuples(), start=1):
        try:
            out = classify_one(row.instruction, row.category, row.intent)
        except Exception as exc:  # e.g. quota exhausted: count it and keep going
            errors += 1
            print(f"  [{i}/{len(dev)}] ERROR {type(exc).__name__}: {exc}")
            continue
        raw_ok += out["model_category"] == row.category
        final_ok += out["category"] == row.category
        intent_ok += out["intent"] == row.intent
        overrides += out["category_overridden"]
        if out["intent"] != row.intent:
            confusions[f"{row.intent} -> {out['intent']}"] += 1
        print(f"  [{i}/{len(dev)}] expected {row.intent:<26} got {out['intent']}")

    total = len(dev)
    summary = {
        "n": total,
        "category_accuracy_raw": round(raw_ok / total, 3),     # model's own category
        "category_accuracy_final": round(final_ok / total, 3),  # after the intent override
        "intent_accuracy": round(intent_ok / total, 3),
        "category_overrides": overrides,
        "errors": errors,  # counted as wrong in every accuracy
        "top_intent_confusions": dict(confusions.most_common(5)),
        "sampling": EVAL_SAMPLING,
        "n_intents_covered": int(dev["intent"].nunique()),  # int(): numpy ints are not JSON
        "intents_covered": sorted(dev["intent"].unique()),
        "chat_model": os.getenv("CHAT_MODEL") or DEFAULT_CHAT_MODEL,
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    print(f"\nCategory accuracy (raw model output): {summary['category_accuracy_raw']:.1%}")
    print(f"Category accuracy (final, after override): {summary['category_accuracy_final']:.1%}")
    print(f"Intent accuracy: {summary['intent_accuracy']:.1%}")
    print(f"Category overrides: {overrides}   Errors: {errors}")
    print("\nMost common intent confusions (expected -> predicted):")
    for pair, count in confusions.most_common(5):
        print(f"  {count:3d}  {pair}")

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / out_name
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path.relative_to(RESULTS_DIR.parent.parent)}")
    return summary

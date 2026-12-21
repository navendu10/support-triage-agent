# Evaluation

How the agent is measured on the dev split, and the current results. (Moved here from the
README.) Retrieval details and its experiment: [retrieval.md](retrieval.md).

## Results at a glance
| What | Messages | Result | Details |
|---|---|---|---|
| Retrieval hit@1 / hit@3 | all 300 dev | 0.897 / 0.963 | [retrieval.md](retrieval.md#retrieval-results-all-300-dev-messages-no-llm-calls) |
| Category / intent accuracy | 27 dev (one per intent) | 0.963 / 0.852 | [below](#classification-results-dev-27-messages-one-per-intent) |

## Evaluation sample
Both `eval-classify` and `eval-retrieval` pick their N dev messages round-robin across
intents (alphabetical order, seed 42; see `eval_sample` in [data.py](../src/triage/data.py)):
`--n 27` tests one message per intent, `--n 54` two. The results JSON records the sampling
method and the intents covered. The Week 1 retrieval numbers are unaffected: they used all
300 dev messages, which this method also selects.

**Why: the sampling fix.** An earlier classification run took the first 30 rows of
`dev.csv`. That file is grouped by intent, so those 30 rows covered only 3 of the 27
intents (and the first 100 rows only 9), which made the accuracy meaningless for the other
intents. Round-robin sampling fixed this; the 27-message run below replaces that run.

## Classification results (dev, 27 messages: one per intent)
```powershell
.venv\Scripts\python -m triage.cli eval-classify --n 27 --out classify_baseline.json   # ~5 min
```

| Metric | Value |
|---|---|
| Category accuracy, raw model output | 0.963 (26/27) |
| Category accuracy, final (after override) | 0.963 (26/27) |
| Intent accuracy | 0.852 (23/27) |
| Category overrides | 0 |

Model: `gemini-3.5-flash-lite`. The 4 intent errors are between similar intents:
`check_invoice ↔ get_invoice` (one each way), `change_shipping_address → set_up_shipping_address`
and `review → contact_customer_service`; only the last one is also a category error
(FEEDBACK vs CONTACT). With one message per intent, each message is worth 3.7 points, so
treat this as a first baseline.
Full results: [evals/results/classify_baseline.json](../evals/results/classify_baseline.json).

This run was made before the `angry` field was added to the classification (Week 3); the
category and intent questions are unchanged.

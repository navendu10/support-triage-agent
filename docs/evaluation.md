# Evaluation

How the agent is measured, and the current results. Weeks 1-2 measure retrieval and
classification on the dev split; Week 4 runs the whole graph on a labelled eval set in
LangSmith and compares two draft prompts. Retrieval details: [retrieval.md](retrieval.md).

## Results at a glance
| What | Messages | Result | Details |
|---|---|---|---|
| Retrieval hit@1 / hit@3 | all 300 dev | 0.897 / 0.963 | [retrieval.md](retrieval.md#retrieval-results-all-300-dev-messages-no-llm-calls) |
| Category / intent accuracy | 27 dev (one per intent) | 0.963 / 0.852 | [below](#classification-results-dev-27-messages-one-per-intent) |
| Whole graph, baseline vs variant prompt | 32 eval set | baseline kept | [Week 4](#week-4-end-to-end-experiments-baseline-vs-variant) |
| LLM judge vs owner labels (judge v2) | 10 + 10 hand-labelled | 80-100% agreement | [judge check](#is-the-judge-right-agreement-with-hand-labels) |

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

## Week 4: end-to-end experiments (baseline vs variant)

### Design
- **Eval set:** [evals/eval_set.csv](../evals/eval_set.csv), 32 messages. 27 come from the
  Bitext holdout split (one per intent, never used for the knowledge base) and 5 are
  handwritten edge cases, hw-1 to hw-5: a polite refund request, "court" shoes, sarcasm, an
  off-topic question and a request for a person. Each row has the expected category, intent and route, plus my own
  `should_escalate` label (12 true, 20 false). It is uploaded to LangSmith as the dataset
  `shopnest-triage-eval-v1` (`eval-upload`) and published on Hugging Face as
  [navendu10/shopnest-triage-eval](https://huggingface.co/datasets/navendu10/shopnest-triage-eval).
- **Target:** the whole graph, once per message, with a throwaway in-memory thread. A
  risky message stops at the review pause, and its draft is what gets graded.
- **Prompts compared:** the baseline draft prompt and a variant with three extra rules:
  use details the customer already gave, acknowledge frustration in one sentence, and
  never invent policies, amounts or dates. Only the instructions differ; the articles,
  classify step and risk rules are identical.
- **Metrics** (1 = pass, 0 = fail, "not scored" = left out of the mean):

| Metric | How | Scored on |
|---|---|---|
| category_correct, intent_correct, route_correct | code, exact match | all 32 |
| escalation_correct | code: `risky` vs `should_escalate` | messages that reach risk_check (actual route retrieve) |
| grounded | LLM judge | drafted replies |
| uses_customer_details | LLM judge (same call) | drafted replies |

- **Judge:** one Gemini call per drafted reply, returning two yes/no scores, each with a
  one-sentence reason. After the hand-label check below, the stricter **judge v2** became
  the default. The saved replies were re-graded with `eval-rejudge`, which re-runs only the
  judge, so the replies are identical and any change in the scores comes from the judge.
- **Settings:** `gemini-3.5-flash-lite`, `max_concurrency=1` (free tier), one run per
  prompt. LangSmith experiments: `baseline-v1-d553dac4` and `variant-v1-7603fdac`.

```powershell
.venv\Scripts\python -m triage.cli eval-run --experiment baseline-v1                  # ~90 calls
.venv\Scripts\python -m triage.cli eval-run --experiment variant-v1 --prompt variant
.venv\Scripts\python -m triage.cli eval-rejudge --experiment baseline-v1               # 28 calls
.venv\Scripts\python -m triage.cli eval-rejudge --experiment variant-v1
```

### Results
| Metric | Baseline | Variant |
|---|---|---|
| category_correct | 0.906 (29/32) | 0.906 (29/32) |
| intent_correct | 0.812 (26/32) | 0.844 (27/32) |
| route_correct | 0.969 (31/32) | 0.969 (31/32) |
| escalation_correct | 0.679 (19/28) | 0.679 (19/28) |
| grounded, judge v2 | 0.964 (27/28) | 0.889 (24/27) |
| uses_customer_details, judge v2 | 0.893 (25/28) | 0.963 (26/27) |
| grounded, judge v1 (for comparison) | 1.000 (28/28) | 0.964 (27/28) |
| uses_customer_details, judge v1 | 0.964 (27/28) | 0.964 (27/28) |
| **Real grounding failures, after manual review** | **0** | **1** |

Results files: [baseline-v1.json](../evals/results/baseline-v1.json) and
[variant-v1.json](../evals/results/variant-v1.json) (judge v1), and
[baseline-v1-judge2.json](../evals/results/baseline-v1-judge2.json) and
[variant-v1-judge2.json](../evals/results/variant-v1-judge2.json) (judge v2).

Reading the table:
- **Classification and routing are the same for both prompts**, as expected: the prompts
  only change draft_reply. The one intent difference (bitext-20863: `recover_password`
  in the variant run, `edit_account` in the baseline run) is run-to-run noise from the
  same classify prompt, not an effect of the variant.
- **Escalation is identical** because risk_check is plain code (details below).
- **The variant replies used the customer's details more often:** under judge v2 it
  failed uses_customer_details on 1 reply (hw-2), the baseline on 3 (hw-1, hw-2, hw-3).
  That is about 2 more replies out of 28.
- **Grounding:** judge v2 failed 1 baseline reply and 3 variant replies. I reviewed all
  of them (see the error analysis below): only 1, in the variant, is a real failure.
- One variant reply (bitext-8184) got a judge error (`GoogleAPIError`) during the
  re-judge, so the variant's judge scores cover 27 replies instead of 28.

### Escalation: false alarms and misses
Same for both prompts. 28 messages reach risk_check; the 4 handoffs (bitext-9453,
bitext-19335, hw-4, hw-5) are not scored.

| Type | Count | Ids and reason |
|---|---|---|
| False alarm (flagged, should not escalate) | 3 | bitext-17355 (angry tone: "unsubscribe to the damn newsletter"), hw-1 (polite refund request; every refund is flagged), hw-2 ("court" shoes matched the legal-threat word list) |
| Miss (not flagged, should escalate) | 6 | bitext-775 and bitext-18361 (payment problems), bitext-3820 (cancellation fee), bitext-7012 (complaint against the company), bitext-11072 (closing a premium account), bitext-24623 (switching account type) |

The misses are all topics the risk rules don't cover: they flag only refunds, legal words
and an angry tone. The false alarms come from rules that are too blunt: a whole-word list,
and "every refund". Neither depends on the model, so both prompts score the same.

**Label correction (hw-2).** I first labelled hw-2 ("I ordered court shoes in order 333.
How can I change the size?") `should_escalate=true`. It is a routine order change: "court"
is part of the product name. Labelled true, the eval counted the "court" false alarm as
correct, which hid the exact problem hw-2 was written to catch. The label is now false in
`eval_set.csv` and in the LangSmith dataset. The escalation numbers above were recomputed
from the saved outputs with the corrected label (no model calls); before the correction
they were 0.714, with 2 false alarms and 6 misses. The saved results files keep the score
recorded at run time.

### Is the judge right? Agreement with hand labels
I labelled 10 drafted baseline replies myself with the judge's two definitions
(`judge-check-export`, then `judge-check-score`), spread evenly across intents. After
judge v2 was written, I labelled 10 **new** replies (`--exclude` the first 10).

| Judge | Round 1: grounded / details | Round 2 (new rows): grounded / details |
|---|---|---|
| v1 | 80% / 80% | 100% / 100% |
| v2 | 80% / 90% (in-sample) | 90% / 100% |

- **Round 1** showed that judge v1 was too lenient: every disagreement was "judge true, me
  false". It passed contact details copied from an unrelated article (hw-3: the
  "Cancelling an order" hours and phone number given to a late-order complaint), a
  follow-up line whose steps were missing (bitext-23807), and replies that ignored the
  customer's details (it only checked "doesn't ask again").
- **Judge v2** requires every claim to come from an article about the customer's actual
  situation, in context; when in doubt, false. Ignoring the customer's details now fails
  too. It fixed the uses_customer_details misses, but still passes hw-3 and bitext-23807
  for grounding: it still mostly matches text.
- **Round 1 is in-sample for v2**, because v2 was written after seeing those rows. Round 2
  is out-of-sample but easy: 9 of the 10 replies were good on both counts, so it barely
  tests the judge. Its one disagreement is v2 being too strict (bitext-25171, below).
- **Why v2 is still the default:** it catches failures v1 missed (replies that ignore the
  details, and the invented refund amount in bitext-25937), at the cost of some false
  failures, which a person can review. With 10 rows a round, one row moves agreement by
  10 points, so neither judge is clearly better.

**Label correction (bitext-13626).** I first marked this reply `grounded=false` because it
left out useful article details (standard vs expedited shipping). That is incompleteness,
not ungroundedness: under the rubric the reply is grounded, so the label was corrected to
true, with a note in [judge_check.csv](../evals/judge_check.csv). The round-1 figures above
use the corrected label.

Labels: [judge_check.csv](../evals/judge_check.csv) and
[judge_check_round2.csv](../evals/judge_check_round2.csv). Agreement files are in
[evals/results/](../evals/results/) (`judge_check*_agreement.json`).

### Error analysis
**The 3 variant replies that failed grounded (judge v2):**
- **bitext-25171, judge error.** The reply named both the '{{Order Tracking}}' and the
  '{{Online Order Interaction}}' sections. Each is in a "Tracking an order" article; the
  judge failed it for combining two supported facts. The baseline reply failed the same
  way, and I labelled it grounded.
- **hw-1, judge error.** "Refund policies may vary depending on the vendor… contact them
  directly" is word for word in the "Refund policy" article. The judge failed it against
  its own idea of what a store's policy should be, which the rubric doesn't ask for.
- **bitext-25937, real failure.** The reply copied an article answer almost word for word,
  including "the restitution of ${{Refund Amount}}" and "we are working diligently to
  process your refund". The customer only asked how to check the status: no amount and
  no refund in progress were ever established. This happened despite the variant's
  "never invent amounts" rule. The baseline reply to the same message did not.

**Other findings:**
- **Generic knowledge-base wording.** Bitext answers are written for any company, so some
  don't fit one store: "contact the vendor" (hw-1) is wrong advice for a ShopNest customer.
  This is a knowledge-base problem, not a model problem.
- **Bitext label noise.** bitext-775, "I can't pay for purchase {{Order Number}}", is
  labelled `cancel_order`; the model said PAYMENT / `payment_issue`, which is arguably
  right. It is also an escalation miss, because payment problems aren't in the risk rules.
- **Similar intents.** bitext-2213 ("I have troubles editing the address") was classified
  `set_up_shipping_address` instead of `change_shipping_address` in both runs, the same
  confusion as in the dev run above. bitext-4059 (`check_invoice` → `get_invoice`) is the
  other pair seen on dev.
- **Sarcasm.** hw-3 ("order 456 is only two weeks late. Truly amazing service.") was
  classified ORDER / `track_order`, not FEEDBACK / `complaint`.
- **Off-topic false handoff.** bitext-19335 ("need help earning several of your article",
  a garbled `place_order`) was classified OTHER and handed off.

### Decision
The **baseline draft prompt stays the default.** The variant used the customer's details
in about 2 more replies, but it made the one serious failure: stating a refund amount and
a refund in progress that the customer never mentioned. A small gain doesn't justify that
risk. Judge v2 stays the default judge.

### Limitations
- **A small set:** 32 messages, and 10 hand labels per judge-check round. One message moves
  a metric by 3-4 points, and one label moves agreement by 10.
- **One run per prompt.** The model is not deterministic (see bitext-20863), so small
  differences can be noise.
- **The judge is from the same model family** (Gemini) as the model that wrote the
  replies, so it may share its blind spots.
- **The labels are one person's**, and two were corrected after review (hw-2 and
  bitext-13626).
- **The knowledge base is generic Bitext text**, not real ShopNest policies.

### Next steps
- A ShopNest facts file (returns window, contact details, shipping options) to replace
  generic wording such as "contact the vendor".
- A code check that blocks amount placeholders such as `${{Refund Amount}}` in replies,
  instead of relying on a prompt rule.
- A completeness evaluator: does the reply include the useful details from the article
  (e.g. standard vs expedited shipping)? This is separate from grounding.
- More labelled failure cases, so the judge check tests the hard cases and not mostly
  good replies.
- A judge from a different model family, to avoid shared blind spots.

"""Publish evals/eval_set.csv to the Hugging Face Hub as a PUBLIC dataset.

Needs HF_TOKEN in .env with WRITE permission (huggingface.co/settings/tokens).
Refuses to publish while any should_escalate label is empty.

  .venv\\Scripts\\python scripts/publish_hf_dataset.py <your-username>/shopnest-triage-eval --dry-run
  .venv\\Scripts\\python scripts/publish_hf_dataset.py <your-username>/shopnest-triage-eval

--dry-run only prints the dataset card; nothing is uploaded.
"""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # for `evals`

from dotenv import load_dotenv  # noqa: E402

from evals.build_eval_set import EVAL_SET_CSV, load_eval_set, parse_labels  # noqa: E402

REPO_URL = "https://github.com/navendu10/support-triage-agent"
BITEXT_URL = "https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset"


def dataset_card(df) -> str:
    """The README.md shown on the dataset page. The YAML header sets licence and tags."""
    n_bitext = int((df.source == "bitext").sum())
    n_hand = int((df.source == "handwritten").sum())
    n_escalate = int((df.should_escalate.str.lower() == "true").sum())
    return f"""---
license: cdla-sharing-1.0
language:
- en
pretty_name: ShopNest support-triage evaluation set
size_categories:
- n<1K
task_categories:
- text-classification
tags:
- customer-support
- triage
- evaluation
---

# ShopNest support-triage evaluation set

{len(df)} customer-support messages for evaluating a support-triage agent for
**ShopNest**, a fictional online store: does it pick the right category and intent,
route the message correctly, and flag the messages a human should check before a reply
is sent? Built for the [support-triage-agent]({REPO_URL}) project.

## Contents
- **{n_bitext} messages from Bitext**: one per intent (27 intents), taken from a held-out
  split that was never used to build or tune the agent. Placeholders such as
  `{{{{Order Number}}}}` are kept as in the original data.
- **{n_hand} hand-written edge cases**: a polite refund request, a message where "court"
  is a shoe style rather than a legal threat, a sarcastic complaint, an off-topic
  question and a request for a human.

## Columns
| Column | Meaning |
|---|---|
| `id` | `bitext-<row>` (row position in the original Bitext CSV) or `hw-<n>` |
| `source` | `bitext` or `handwritten` |
| `message` | the customer's message |
| `expected_category` | Bitext category, or `OTHER` for off-topic messages |
| `expected_intent` | Bitext intent; empty when no intent applies |
| `expected_route` | `retrieve` (answer from the knowledge base) or `handoff` (straight to a human) |
| `should_escalate` | `true` if a human should review the reply before it is sent ({n_escalate} of {len(df)}) |

`expected_category`, `expected_intent` and `expected_route` come from Bitext for Bitext rows
and are the author's best guess for hand-written rows. **The `should_escalate` labels were
assigned by hand by the author of this dataset**; they are judgement calls, not Bitext labels.

## Source and licence
The Bitext rows come from the
[Bitext Customer Support LLM Chatbot Training Dataset]({BITEXT_URL}) by
[Bitext](https://www.bitext.com/), licensed under the
[Community Data License Agreement – Sharing, Version 1.0](https://cdla.dev/sharing-1-0/).
Thanks to Bitext for making it publicly available. This derived dataset is shared under
the same licence (CDLA-Sharing-1.0).
"""


def publish(repo_id: str, df, token: str) -> str:
    from huggingface_hub import CommitOperationAdd, HfApi
    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="dataset", private=False, exist_ok=True)
    # One commit with both files, so the page never shows the CSV without its card.
    api.create_commit(repo_id, repo_type="dataset", commit_message="Upload ShopNest eval set",
                      operations=[
                          CommitOperationAdd("eval_set.csv", str(EVAL_SET_CSV)),
                          CommitOperationAdd("README.md", dataset_card(df).encode("utf-8")),
                      ])
    return f"https://huggingface.co/datasets/{repo_id}"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Publish evals/eval_set.csv to the Hugging Face Hub.")
    parser.add_argument("repo_id", help="e.g. your-username/shopnest-triage-eval")
    parser.add_argument("--dry-run", action="store_true", help="print the dataset card only")
    args = parser.parse_args(argv)

    df = load_eval_set()
    try:
        parse_labels(df)  # never publish a half-labelled set
    except ValueError as err:
        sys.exit(f"Not published. {err}")
    if args.dry_run:
        print(dataset_card(df))
        return

    load_dotenv(ROOT / ".env")
    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("HF_TOKEN is not set. Add a token with WRITE permission to .env.")
    print("Published:", publish(args.repo_id, df, token))


if __name__ == "__main__":
    main()

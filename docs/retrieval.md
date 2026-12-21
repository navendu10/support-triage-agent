# Knowledge base and retrieval

How the knowledge base is built from the Bitext dataset, how it is searched, and how well
retrieval works. (Built in Week 1; moved here from the README.)

## Data
The **Bitext Customer Support LLM Chatbot Training Dataset** by [Bitext](https://www.bitext.com/)
([on Hugging Face](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset),
licence [CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/)) has 26,872 rows with columns
`flags`, `instruction`, `category`, `intent` and `response`, across 11 categories (ACCOUNT,
CANCEL, CONTACT, DELIVERY, FEEDBACK, INVOICE, ORDER, PAYMENT, REFUND, SHIPPING, SUBSCRIPTION).
It is downloaded to `data/raw/`, which is not committed.

## Commands
```powershell
.venv\Scripts\python -m triage.cli split           # holdout/dev splits -> data/splits/
.venv\Scripts\python -m triage.cli build-kb        # 27 articles -> data/kb/ (no LLM calls)
.venv\Scripts\python -m triage.cli index           # chunk + embed -> chroma_db/
.venv\Scripts\python -m triage.cli eval-retrieval --n 300 --out retrieval_baseline.json
.venv\Scripts\python -m triage.cli ask "I want my money back for order 123"   # see note below
```
Since Week 2, `ask` runs the LangGraph workflow, so it makes 2 Gemini calls (classify + reply),
or 1 when the message is handed off to a human. Since Week 3, a risky message (e.g. a refund
request) is shown as a draft that would need human review; `ask` never creates a ticket.
`build-kb` leaves out example customer questions by default; add `--with-examples` to
experiment with them. `eval-retrieval` writes to `evals/results/retrieval_latest.json`
(gitignored) unless you pass `--out`.

## Data splits
- **holdout** (300 messages): stratified by intent (11–12 per intent) with seed 42.
  It is the final test set: never used to build the knowledge base or to tune anything.
- **dev** (300 messages): drawn the same way from the remaining rows; used while developing.
- **build** (26,272 messages): every row whose `row_id` is in neither file. Only this set
  is used to build the knowledge base.

Both split files include `row_id` (the row's position in the original dataset) and are
committed. That way everyone uses exactly the same test messages, even if the dataset
or the split code changes. They are small (~200 KB each), and the dataset's
CDLA-Sharing-1.0 licence allows sharing with credit to Bitext (see [Data](#data)).

## Knowledge base
One markdown article per intent (`data/kb/<CATEGORY>__<intent>.md`) with:
- category and intent as front-matter, a title and a one-line description;
- 3 representative answers: the Bitext responses closest to the intent's average
  embedding (the most typical answers; "shortest" tends to pick vague one-liners);
- with `--with-examples` (an experiment, off by default): 5 example customer questions
  picked the same way, skipping any message that matches a dev or holdout message
  (ignoring case).

Store-level placeholders (company name, support phone, hours, website, email, login and
recovery URLs, live chat, currency, store location) are replaced with fictional
**ShopNest** details from one dictionary at the top of
[kb_builder.py](../src/triage/kb_builder.py). Per-customer placeholders such as
`{{Order Number}}` are left unchanged.

Articles are split into 800-character chunks with 100 characters of overlap, because the
embedding model only reads ~256 tokens (~1,000 characters) of each text.

## Retrieval results (all 300 dev messages, no LLM calls)
| Knowledge base | hit@1 | hit@3 | Chunks |
|---|---|---|---|
| **Baseline (answers only, default)** | 0.897 | 0.963 | 102 |
| v2 (+ 5 example questions) | 0.910 | 0.957 | 117 |

The example questions gave no clear gain: hit@1 rose by 4 messages and hit@3 fell by 2,
so the simpler baseline is the default. A likely reason is that the chosen examples were
near-duplicates of each other (e.g. "see status of purchase {{Order Number}}" five
times), so they added little new wording. hit@3 is already above 95% because Bitext
messages are generated from templates and closely resemble the knowledge base, so this
test has little room to show gains; the harder evaluation comes in Week 4.
Full results: [evals/results/](../evals/results/). How the evaluation messages are
sampled: [evaluation.md](evaluation.md).

## Ideas to try later
- Keep only the best chunk per article, so the top 3 results come from 3 different
  articles. In several misses, all 3 chunks came from the same wrong article.
- Choose diverse example questions (e.g. spread out across the intent's messages)
  instead of the 5 most typical ones.

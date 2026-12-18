# support-triage-agent

A portfolio project that triages customer messages for a fictional online
store, built with **LangChain**, **LangGraph** and **LangSmith** in Python.

## Goal
Given a customer message, the agent works out what it is about (category and
intent, e.g. `REFUND / get_refund`), looks up relevant knowledge-base articles,
and drafts a reply or routes it to a human. LangSmith is used to trace each run
and to evaluate triage accuracy.

## Data
This project uses the **Bitext Customer Support LLM Chatbot Training Dataset**
by [Bitext](https://www.bitext.com/), available on Hugging Face at
[bitext/Bitext-customer-support-llm-chatbot-training-dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset).
It is licensed under the
[Community Data License Agreement – Sharing, Version 1.0 (CDLA-Sharing-1.0)](https://cdla.dev/sharing-1-0/).
Thanks to Bitext for making it publicly available.

The dataset has 26,872 rows with columns `flags`, `instruction`, `category`,
`intent` and `response`, across 11 categories (ACCOUNT, CANCEL, CONTACT,
DELIVERY, FEEDBACK, INVOICE, ORDER, PAYMENT, REFUND, SHIPPING, SUBSCRIPTION).
It is downloaded to `data/raw/`, which is not committed.

## Models
| Role | Model | Why |
|---|---|---|
| Chat / reasoning | Gemini `gemini-3.5-flash-lite` (free tier) | Free, fast, and the most generous free quota of Gemini's Flash models. |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (local) | Small (~90 MB), fast on CPU, widely used; runs locally so there are no costs or rate limits. |

All models are created in [src/triage/config.py](src/triage/config.py). The
chat provider can be switched (e.g. to Groq, Ollama or Hugging Face Inference
Providers) by changing `CHAT_MODEL` in `.env`. Calls are rate-limited to stay
under free-tier limits and retried with backoff.

## Setup (Windows, Python 3.11+)
```powershell
git clone https://github.com/navendu10/support-triage-agent.git
cd support-triage-agent
py -3.12 -m venv .venv

# CPU-only PyTorch first (much smaller than the default CUDA build)
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -e ".[dev]"

copy .env.example .env      # then fill in your keys
.venv\Scripts\python scripts/check_setup.py
.venv\Scripts\python -m pytest
```
On macOS/Linux use `python3 -m venv .venv` and `.venv/bin/python`.

Keys needed: `GOOGLE_API_KEY` ([AI Studio](https://aistudio.google.com/apikey)),
`LANGSMITH_API_KEY` ([LangSmith](https://smith.langchain.com)), and optionally
`HF_TOKEN` (the dataset is public, but a token avoids anonymous rate limits).

## Layout
```
src/triage/   application code (config.py creates all models)
scripts/      one-off scripts (check_setup.py)
data/raw/     downloaded dataset (gitignored)
data/splits/  holdout.csv and dev.csv (committed)
data/kb/      knowledge-base articles, one per intent (committed)
evals/        evaluations; results in evals/results/
tests/        pytest tests (model calls are mocked)
docs/         architecture.md (generated graph diagram) and notes
```

## Week 1: knowledge base and retrieval

### Commands
```powershell
.venv\Scripts\python -m triage.cli split           # holdout/dev splits -> data/splits/
.venv\Scripts\python -m triage.cli build-kb        # 27 articles -> data/kb/ (no LLM calls)
.venv\Scripts\python -m triage.cli index           # chunk + embed -> chroma_db/
.venv\Scripts\python -m triage.cli eval-retrieval --n 300 --out retrieval_baseline.json
.venv\Scripts\python -m triage.cli ask "I want my money back for order 123"   # see note below
```
Since Week 2, `ask` runs the LangGraph workflow, so it makes 2 Gemini calls (classify + reply),
or 1 when the message is handed off to a human.
`build-kb` leaves out example customer questions by default; add `--with-examples` to
experiment with them. `eval-retrieval` writes to `evals/results/retrieval_latest.json`
(gitignored) unless you pass `--out`.

### Data splits
- **holdout** (300 messages): stratified by intent (11–12 per intent) with seed 42.
  It is the final test set: never used to build the knowledge base or to tune anything.
- **dev** (300 messages): drawn the same way from the remaining rows; used while developing.
- **build** (26,272 messages): every row whose `row_id` is in neither file. Only this set
  is used to build the knowledge base.

Both split files include `row_id` (the row's position in the original dataset) and are
committed. That way everyone uses exactly the same test messages, even if the dataset
or the split code changes. They are small (~200 KB each), and the dataset's
CDLA-Sharing-1.0 licence allows sharing with credit to Bitext (see [Data](#data)).

### Knowledge base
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
[kb_builder.py](src/triage/kb_builder.py). Per-customer placeholders such as
`{{Order Number}}` are left unchanged.

Articles are split into 800-character chunks with 100 characters of overlap, because the
embedding model only reads ~256 tokens (~1,000 characters) of each text.

### Retrieval results (all 300 dev messages, no LLM calls)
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
Full results: [evals/results/](evals/results/).

### Ideas to try later
- Keep only the best chunk per article, so the top 3 results come from 3 different
  articles. In several misses, all 3 chunks came from the same wrong article.
- Choose diverse example questions (e.g. spread out across the intent's messages)
  instead of the 5 most typical ones.

## Week 2: LangGraph workflow

Each message goes through a small LangGraph `StateGraph`. The model first classifies it.
A plain Python rule then decides whether to answer from the knowledge base or hand it to a
human. See [docs/architecture.md](docs/architecture.md) for the generated diagram.

```mermaid
graph TD;
	__start__([START]) --> classify;
	classify -.->|OTHER or contact_human_agent| handoff;
	classify -.->|everything else| retrieve;
	retrieve --> draft_reply;
	draft_reply --> __end__([END]);
	handoff --> __end__;
```

| Node | What it does | Model calls |
|---|---|---|
| `classify` | Structured output (`Classification`: category, intent, reason). If the category disagrees with the intent, the intent's KB category wins and `category_overridden` is set. | 1 |
| `retrieve` | Top 3 chunks filtered to the predicted category; unfiltered if the filter finds nothing. | 0 |
| `draft_reply` | Answers only from the retrieved articles (the Week 1 prompt). | 1 |
| `handoff` | Fixed "a human agent will follow up" reply. | 0 |

The allowed categories and intents are read from the knowledge base articles, so the schema
always matches `data/kb/`. The state passed between nodes is defined in
[state.py](src/triage/state.py).

### Commands
```powershell
.venv\Scripts\python -m triage.cli triage "I want my money back for order 123"   # shows every step
.venv\Scripts\python -m triage.cli eval-classify --n 27 --out classify_baseline.json   # ~5 min
.venv\Scripts\python -m triage.cli export-graph       # regenerate docs/architecture.md
```
`triage` prints the category, intent, reason, route, sources and reply, and is one LangSmith trace.
`eval-classify` runs only the `classify` node, one message at a time (rate-limited to 6
calls/minute), as one LangSmith trace per message. Without `--out` it writes
`evals/results/classify_latest.json` (gitignored).

**Evaluation sample.** Both `eval-classify` and `eval-retrieval` pick their N dev messages
round-robin across intents (alphabetical order, seed 42; see `eval_sample` in
[data.py](src/triage/data.py)): `--n 27` tests one message per intent, `--n 54` two.
The results JSON records the sampling method and the intents covered. The Week 1 retrieval
numbers are unaffected: they used all 300 dev messages, which this method also selects.

### Classification results (dev, 27 messages: one per intent)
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
treat this as a first baseline. An earlier run took the first 30 rows of `dev.csv`, which is
grouped by intent, so it covered only 3 of the 27 intents; this run replaces it.
Full results: [evals/results/classify_baseline.json](evals/results/classify_baseline.json).

## Licence
Code: MIT (see [LICENSE](LICENSE)). Data: CDLA-Sharing-1.0, © Bitext.

# support-triage-agent

[![tests](https://github.com/navendu10/support-triage-agent/actions/workflows/tests.yml/badge.svg)](https://github.com/navendu10/support-triage-agent/actions/workflows/tests.yml) · **[Demo video (2½ min)](https://youtu.be/reyrlAponig)**

A support-triage agent for **ShopNest**, a fictional online store, built with LangChain,
LangGraph and LangSmith in Python. It reads a customer message, works out its category and
intent (e.g. `REFUND / get_refund`), finds the relevant knowledge-base articles and drafts a
reply, or hands the message to a human. Risky drafts (refunds, legal threats, angry
customers) pause for a person to approve, edit or reject them, and paused tickets are saved,
so they can be reviewed later from the CLI or an HTTP API. Every run is traced in LangSmith.

## Architecture
Full diagram: [docs/architecture.md](docs/architecture.md) (generated from the code).
- **classify**: one model call returns category, intent, a reason and an "angry" flag.
- **route**: off-topic messages or requests for a person go to a fixed **handoff** reply;
  everything else goes to **retrieve** (top 3 chunks from the predicted category).
- **draft_reply**: a second model call answers only from the retrieved articles.
- **risk_check** (plain code): refund requests, legal-threat words or an angry tone send
  the draft to **human_review**, which pauses the run with `interrupt()`.
- **finalize**: sets the status (sent, edited_and_sent, rejected, handed_off) and records
  real tickets with a LangChain tool. Tickets persist in SQLite, keyed by `thread_id`.

## Features
- Knowledge base and retrieval from the Bitext dataset: [docs/retrieval.md](docs/retrieval.md)
- LangGraph workflow with routing: [docs/workflow.md](docs/workflow.md)
- Human review, persistence and a FastAPI app: [docs/human-review.md](docs/human-review.md)
- Evaluation: dev-split metrics and LangSmith experiments: [docs/evaluation.md](docs/evaluation.md)

## Key results
| What | Messages | Result | Details |
|---|---|---|---|
| Retrieval hit@1 / hit@3 | 300 dev | 0.897 / 0.963 | [retrieval.md](docs/retrieval.md#retrieval-results-all-300-dev-messages-no-llm-calls) |
| Category / intent accuracy | 27 dev (one per intent) | 0.963 / 0.852 | [evaluation.md](docs/evaluation.md#classification-results-dev-27-messages-one-per-intent) |
| Baseline vs variant draft prompt, whole graph | 32 eval set | 0 vs 1 real grounding failures; baseline kept | [evaluation.md](docs/evaluation.md#week-4-end-to-end-experiments-baseline-vs-variant) |

## Tech stack
| Tool | Why |
|---|---|
| LangChain | Prompts, structured output, the retriever and the `@tool` that records tickets. |
| LangGraph | The workflow as a graph: routing, `interrupt()` for human review, checkpoints. |
| LangSmith | One trace per run; a ticket's submit and review are grouped as a thread. |
| Gemini `gemini-3.5-flash-lite` | Free tier chat model; switch provider with `CHAT_MODEL` in `.env`. |
| Local Hugging Face embeddings | `all-MiniLM-L6-v2` runs on CPU: no cost, no rate limits. |
| Chroma | Local vector store for the knowledge-base chunks, with category filters. |
| FastAPI | A small HTTP API for submitting and reviewing tickets. |

All models are created in [src/triage/config.py](src/triage/config.py), rate-limited to
stay under free-tier limits and retried with backoff.

## Quick start (Windows, Python 3.11+)
```powershell
git clone https://github.com/navendu10/support-triage-agent.git
cd support-triage-agent
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -e ".[dev]"
copy .env.example .env      # add GOOGLE_API_KEY and LANGSMITH_API_KEY (HF_TOKEN optional)
.venv\Scripts\python scripts/check_setup.py
.venv\Scripts\python -m pytest
```
CPU-only PyTorch is installed first because the default CUDA build is several GB.
Keys: [AI Studio](https://aistudio.google.com/apikey), [LangSmith](https://smith.langchain.com).
On macOS/Linux use `python3 -m venv .venv` and `.venv/bin/python`.

| Command (`.venv\Scripts\python -m ...`) | What it does |
|---|---|
| `triage.cli build-kb` then `triage.cli index` | Build the knowledge base and the Chroma index |
| `triage.cli triage "<message>"` | Run the graph once and show every step (nothing saved) |
| `triage.cli submit "<message>"` / `pending` / `status <id>` | Create and inspect tickets |
| `triage.cli review <id> --action approve\|edit\|reject` | Human review ([details](docs/human-review.md)) |
| `uvicorn triage.api:app --reload` | HTTP API; docs at http://127.0.0.1:8000/docs |
| `triage.cli eval-retrieval --n 300` / `eval-classify --n 27` | Evaluations ([details](docs/evaluation.md)) |
| `triage.cli eval-run --experiment <name> [--prompt variant]` | LangSmith experiment on the eval set ([details](docs/evaluation.md#week-4-end-to-end-experiments-baseline-vs-variant)) |

## Data and licence
This project uses the **Bitext Customer Support LLM Chatbot Training Dataset** by
[Bitext](https://www.bitext.com/), available on Hugging Face at
[bitext/Bitext-customer-support-llm-chatbot-training-dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset),
licensed under the
[Community Data License Agreement – Sharing, Version 1.0 (CDLA-Sharing-1.0)](https://cdla.dev/sharing-1-0/).
Thanks to Bitext for making it publicly available.

The labelled eval set (32 messages) is on Hugging Face as [navendu10/shopnest-triage-eval](https://huggingface.co/datasets/navendu10/shopnest-triage-eval)
(CDLA-Sharing-1.0, as it is derived from the Bitext dataset).

Code: MIT (see [LICENSE](LICENSE)). Data: CDLA-Sharing-1.0, © Bitext.

## Contributors
1. **Navendu Vyas** ([@navendu10](https://github.com/navendu10)): author and maintainer.
2. [Claude Code](https://claude.com/claude-code) (Anthropic): AI pair programmer.

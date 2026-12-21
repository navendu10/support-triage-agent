# LangGraph workflow

Each message goes through a small LangGraph `StateGraph`. The model first classifies it.
A plain Python rule then decides whether to answer from the knowledge base or hand it to a
human. Since Week 3, drafted replies also pass a risk check, and risky ones wait for a
person (see [human-review.md](human-review.md)). The generated diagram is in
[architecture.md](architecture.md). (Built in Week 2; moved here from the README.)

```mermaid
graph TD;
	__start__([START]) --> classify;
	classify -.->|OTHER or contact_human_agent| handoff;
	classify -.->|everything else| retrieve;
	retrieve --> draft_reply;
	draft_reply --> risk_check;
	risk_check -.->|risky| human_review;
	risk_check -.->|not risky| finalize;
	human_review --> finalize;
	handoff --> finalize;
	finalize --> __end__([END]);
```

| Node | What it does | Model calls |
|---|---|---|
| `classify` | Structured output (`Classification`: category, intent, reason, angry). If the category disagrees with the intent, the intent's KB category wins and `category_overridden` is set. | 1 |
| `retrieve` | Top 3 chunks filtered to the predicted category; unfiltered if the filter finds nothing. | 0 |
| `draft_reply` | Answers only from the retrieved articles (the Week 1 prompt). | 1 |
| `handoff` | Fixed "a human agent will follow up" reply. | 0 |
| `risk_check` | Flags refund requests, legal-threat words and an angry tone (Week 3). | 0 |
| `human_review` | Pauses with `interrupt()` until a person approves, edits or rejects (Week 3). | 0 |
| `finalize` | Sets the final status and records real tickets in the outbox (Week 3). | 0 |

The allowed categories and intents are read from the knowledge base articles, so the schema
always matches `data/kb/`. The state passed between nodes is defined in
[state.py](../src/triage/state.py).

## Commands
```powershell
.venv\Scripts\python -m triage.cli triage "I want my money back for order 123"   # shows every step
.venv\Scripts\python -m triage.cli eval-classify --n 27 --out classify_baseline.json   # ~5 min
.venv\Scripts\python -m triage.cli export-graph       # regenerate docs/architecture.md
```
`triage` prints the category, intent, reason, route, sources, risk and reply, and is one
LangSmith trace. It is a throwaway run: a risky message shows `pending_review` with the draft,
but nothing is saved (use `submit` for a real ticket).
`eval-classify` runs only the `classify` node, one message at a time (rate-limited to 6
calls/minute), as one LangSmith trace per message. Without `--out` it writes
`evals/results/classify_latest.json` (gitignored). Results: [evaluation.md](evaluation.md).

## Code layout
```
src/triage/   application code (config.py creates all models; graph.py, nodes.py, api.py)
scripts/      one-off scripts (check_setup.py)
data/raw/     downloaded dataset (gitignored)
data/splits/  holdout.csv and dev.csv (committed)
data/kb/      knowledge-base articles, one per intent (committed)
evals/        evaluations; results in evals/results/
tests/        pytest tests (model calls are mocked)
docs/         architecture.md (generated graph diagram) and these notes
```

## Models
| Role | Model | Why |
|---|---|---|
| Chat / reasoning | Gemini `gemini-3.5-flash-lite` (free tier) | Free, fast, and the most generous free quota of Gemini's Flash models. |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (local) | Small (~90 MB), fast on CPU, widely used; runs locally so there are no costs or rate limits. |

All models are created in [src/triage/config.py](../src/triage/config.py). The
chat provider can be switched (e.g. to Groq, Ollama or Hugging Face Inference
Providers) by changing `CHAT_MODEL` in `.env`. Calls are rate-limited to stay
under free-tier limits and retried with backoff.

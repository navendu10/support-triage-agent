"""Command line entry point.

Run from the project root:
  .venv\\Scripts\\python -m triage.cli split
  .venv\\Scripts\\python -m triage.cli build-kb
  .venv\\Scripts\\python -m triage.cli index
  .venv\\Scripts\\python -m triage.cli ask "Where is my refund?"
  .venv\\Scripts\\python -m triage.cli triage "Where is my refund?"
  .venv\\Scripts\\python -m triage.cli eval-retrieval --n 100
  .venv\\Scripts\\python -m triage.cli eval-classify --n 30 --out classify_baseline.json
  .venv\\Scripts\\python -m triage.cli export-graph
"""

import argparse
import sys

from langsmith import tracing_context

from triage.data import ROOT

# Commands we WANT in LangSmith: they call the chat model, and each run is one trace.
TRACED_COMMANDS = {"ask", "triage", "eval-classify"}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="triage", description="ShopNest support triage")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("split", help="create holdout/dev splits in data/splits/")
    kb = sub.add_parser("build-kb", help="write KB articles to data/kb/ (no LLM calls)")
    # BooleanOptionalAction gives both --with-examples and --no-with-examples.
    kb.add_argument("--with-examples", action=argparse.BooleanOptionalAction, default=False,
                    help="experiment: add 5 example customer questions per article (default: off)")
    sub.add_parser("index", help="rebuild the Chroma index from data/kb/")
    ask = sub.add_parser("ask", help="answer one message via the graph (1-2 chat model calls)")
    ask.add_argument("message")
    tri = sub.add_parser("triage", help="run the graph and show every step (1-2 chat model calls)")
    tri.add_argument("message")
    ev = sub.add_parser("eval-retrieval", help="measure hit@1 / hit@3 on dev (no LLM calls)")
    ev.add_argument("--n", type=int, default=100, help="number of dev messages, spread across intents (default 100)")
    ev.add_argument("--out", default="retrieval_latest.json",
                    help="file name in evals/results/ (default retrieval_latest.json)")
    ec = sub.add_parser("eval-classify", help="classify-node accuracy on dev (N chat model calls)")
    ec.add_argument("--n", type=int, default=30, help="number of dev messages, spread across intents (27 = one per intent; default 30)")
    ec.add_argument("--out", default="classify_latest.json",
                    help="file name in evals/results/ (default classify_latest.json)")
    sub.add_parser("export-graph", help="write the graph diagram to docs/architecture.md")

    args = parser.parse_args(argv)

    if args.command in TRACED_COMMANDS:
        run_command(args)
    else:
        # Tracing off for the offline commands. LangSmith otherwise records one
        # trace per retriever search, so `eval-retrieval --n 300` alone would use
        # 300 of the free 5,000 traces/month, and these traces tell us nothing
        # the printed results don't. This overrides LANGSMITH_TRACING=true.
        with tracing_context(enabled=False):
            run_command(args)


def run_command(args: argparse.Namespace) -> None:
    # Imports are inside each branch so e.g. `split` doesn't load the embedding model.
    if args.command == "split":
        from triage.data import run_split
        run_split()
    elif args.command == "build-kb":
        from triage.kb_builder import build_kb
        build_kb(with_examples=args.with_examples)
    elif args.command == "index":
        from triage.retriever import build_index
        build_index()
    elif args.command == "ask":
        from triage.rag import answer
        result = answer(args.message)
        print(result["answer"])
        print("\nSources:", ", ".join(result["sources"]) or "(none)")
    elif args.command == "triage":
        from triage.graph import run
        print_triage(run(args.message, run_name="triage"))
    elif args.command == "eval-retrieval":
        sys.path.insert(0, str(ROOT))  # evals/ lives at the project root, outside src/
        from evals.retrieval_eval import run
        run(n=args.n, out_name=args.out)
    elif args.command == "eval-classify":
        sys.path.insert(0, str(ROOT))
        from evals.classify_eval import run
        run(n=args.n, out_name=args.out)
    elif args.command == "export-graph":
        from triage.graph import export_architecture
        path = export_architecture()
        print(f"Wrote {path.relative_to(ROOT)}")


def print_triage(state: dict) -> None:
    """Show each step's result, then the reply."""
    category = state.get("category")
    if state.get("category_overridden"):
        category += f"  (model said {state['model_category']}; overridden by the intent's KB category)"
    print(f"Category: {category}")
    print(f"Intent:   {state.get('intent')}")
    print(f"Reason:   {state.get('reason')}")
    print(f"Route:    {state.get('route')}")
    print(f"Sources:  {', '.join(state.get('sources') or []) or '(none)'}")
    print(f"\nReply:\n{state.get('reply')}")


if __name__ == "__main__":
    main()

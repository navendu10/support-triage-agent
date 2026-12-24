"""Command line entry point.

Run from the project root:
  .venv\\Scripts\\python -m triage.cli split
  .venv\\Scripts\\python -m triage.cli build-kb
  .venv\\Scripts\\python -m triage.cli index
  .venv\\Scripts\\python -m triage.cli ask "Where is my refund?"
  .venv\\Scripts\\python -m triage.cli triage "Where is my refund?"
  .venv\\Scripts\\python -m triage.cli submit "I want a refund or I call my lawyer"
  .venv\\Scripts\\python -m triage.cli pending
  .venv\\Scripts\\python -m triage.cli status 3f9a1c2e
  .venv\\Scripts\\python -m triage.cli review 3f9a1c2e --action approve
  .venv\\Scripts\\python -m triage.cli eval-retrieval --n 100
  .venv\\Scripts\\python -m triage.cli eval-classify --n 30 --out classify_baseline.json
  .venv\\Scripts\\python -m triage.cli export-graph
  .venv\\Scripts\\python -m triage.cli eval-upload
  .venv\\Scripts\\python -m triage.cli eval-run --experiment baseline-v1 --limit 3
  .venv\\Scripts\\python -m triage.cli eval-run --experiment variant-v1 --prompt variant
  .venv\\Scripts\\python -m triage.cli judge-check-export --experiment baseline-v1
  .venv\\Scripts\\python -m triage.cli judge-check-score
  .venv\\Scripts\\python -m triage.cli eval-rejudge --experiment baseline-v1 --limit 3
  .venv\\Scripts\\python -m triage.cli judge-check-export --experiment baseline-v1-judge2 --exclude evals/judge_check.csv --out evals/judge_check_round2.csv
  .venv\\Scripts\\python -m triage.cli judge-check-score --path evals/judge_check_round2.csv
"""

import argparse
import sys

from dotenv import load_dotenv
from langsmith import tracing_context

from triage.data import ROOT

# Commands we WANT in LangSmith: they call the chat model, and each run is one trace.
TRACED_COMMANDS = {"ask", "triage", "eval-classify", "submit", "review", "eval-run",
                   "eval-rejudge"}


def main(argv: list[str] | None = None) -> None:
    # Load .env first, for EVERY command. Some commands (e.g. eval-upload) never
    # import config.py, which is where .env was loaded before; without this they
    # had no LANGSMITH_API_KEY / LANGSMITH_ENDPOINT and hit the wrong server.
    load_dotenv(ROOT / ".env")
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
    sm = sub.add_parser("submit", help="create a ticket; risky ones wait for review (1-2 chat model calls)")
    sm.add_argument("message")
    st = sub.add_parser("status", help="show a ticket's saved state (no model calls)")
    st.add_argument("ticket_id")
    sub.add_parser("pending", help="list tickets waiting for review (no model calls)")
    rv = sub.add_parser("review", help="approve, edit or reject a paused ticket (no model calls)")
    rv.add_argument("ticket_id")
    rv.add_argument("--action", required=True, choices=["approve", "edit", "reject"])
    rv.add_argument("--text", help="the new reply (required with --action edit)")
    ev = sub.add_parser("eval-retrieval", help="measure hit@1 / hit@3 on dev (no LLM calls)")
    ev.add_argument("--n", type=int, default=100, help="number of dev messages, spread across intents (default 100)")
    ev.add_argument("--out", default="retrieval_latest.json",
                    help="file name in evals/results/ (default retrieval_latest.json)")
    ec = sub.add_parser("eval-classify", help="classify-node accuracy on dev (N chat model calls)")
    ec.add_argument("--n", type=int, default=30, help="number of dev messages, spread across intents (27 = one per intent; default 30)")
    ec.add_argument("--out", default="classify_latest.json",
                    help="file name in evals/results/ (default classify_latest.json)")
    sub.add_parser("eval-upload", help="upload evals/eval_set.csv to LangSmith (no model calls)")
    er = sub.add_parser("eval-run", help="run an experiment on the LangSmith eval set "
                                          "(~3 chat model calls per example)")
    er.add_argument("--experiment", required=True,
                    help="experiment name; results go to evals/results/<name>.json")
    er.add_argument("--limit", type=int, help="only the first N examples (try 3 first)")
    er.add_argument("--prompt", choices=["baseline", "variant"], default="baseline",
                    help="draft prompt to test (default baseline)")
    rj = sub.add_parser("eval-rejudge", help="re-run only the judge on a saved experiment "
                                             "(1 chat model call per drafted reply)")
    rj.add_argument("--experiment", required=True,
                    help="saved experiment; writes evals/results/<name>-judge2.json")
    rj.add_argument("--limit", type=int, help="only the first N drafted replies (try 3 first)")
    rj.add_argument("--force", action="store_true", help="replace an existing -judge2 file")
    jx = sub.add_parser("judge-check-export",
                        help="write 10 judged examples to evals/judge_check.csv for your labels")
    jx.add_argument("--experiment", required=True, help="a finished eval-run experiment name")
    jx.add_argument("--force", action="store_true", help="replace a file that already has labels")
    jx.add_argument("--out", help="CSV to write (default evals/judge_check.csv)")
    jx.add_argument("--exclude", action="append",
                    help="an earlier judge-check CSV whose ids to skip (can be repeated)")
    js = sub.add_parser("judge-check-score", help="agreement between the judge and your labels")
    js.add_argument("--path", help="labelled CSV to score (default evals/judge_check.csv)")
    js.add_argument("--experiment",
                    help="take the judge's verdicts from this results file instead of the CSV")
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
        if result.get("needs_review"):
            print("(Draft only: this message is risky and would need human review. "
                  "Use `submit` to create a real ticket.)\n")
        print(result["answer"])
        print("\nSources:", ", ".join(result["sources"]) or "(none)")
    elif args.command == "triage":
        from triage.graph import run
        print_triage(run(args.message, run_name="triage"))
    elif args.command == "submit":
        from triage.tickets import submit
        print_ticket(submit(args.message))
    elif args.command == "status":
        from triage.tickets import TicketNotFound, get
        try:
            ticket = get(args.ticket_id)
        except TicketNotFound:
            sys.exit(f"No ticket with id {args.ticket_id}.")
        print(f"Message:  {ticket['message']}")
        print(f"Waiting for review: {'yes' if ticket['waiting_for_review'] else 'no'}")
        print_ticket(ticket)
    elif args.command == "pending":
        from triage.tickets import list_pending
        pending = list_pending()
        if not pending:
            print("No tickets are waiting for review.")
        for t in pending:
            print(f"{t['ticket_id']}  {t['intent'] or t['category']:<24}  {', '.join(t['risk_reasons'])}")
    elif args.command == "review":
        from triage.tickets import NotWaitingForReview, TicketNotFound, review
        try:
            print_ticket(review(args.ticket_id, args.action, args.text))
        except TicketNotFound:
            sys.exit(f"No ticket with id {args.ticket_id}.")
        except NotWaitingForReview:
            sys.exit(f"Ticket {args.ticket_id} is not waiting for review.")
        except ValueError as err:
            sys.exit(str(err))
    elif args.command == "eval-retrieval":
        sys.path.insert(0, str(ROOT))  # evals/ lives at the project root, outside src/
        from evals.retrieval_eval import run
        run(n=args.n, out_name=args.out)
    elif args.command == "eval-classify":
        sys.path.insert(0, str(ROOT))
        from evals.classify_eval import run
        run(n=args.n, out_name=args.out)
    elif args.command == "eval-upload":
        sys.path.insert(0, str(ROOT))
        from evals.upload_eval_set import run
        run()
    elif args.command == "eval-run":
        sys.path.insert(0, str(ROOT))
        from evals.run_eval import run
        try:
            run(args.experiment, limit=args.limit, prompt=args.prompt)
        except ValueError as err:  # bad experiment name
            sys.exit(str(err))
    elif args.command == "eval-rejudge":
        sys.path.insert(0, str(ROOT))
        from evals.rejudge import rejudge
        try:
            rejudge(args.experiment, limit=args.limit, force=args.force)
        except (FileExistsError, FileNotFoundError, ValueError) as err:
            sys.exit(str(err))
    elif args.command in ("judge-check-export", "judge-check-score"):
        sys.path.insert(0, str(ROOT))
        from evals.judge_check import run_export, run_score
        try:
            if args.command == "judge-check-export":
                run_export(args.experiment, force=args.force, out=args.out, exclude=args.exclude)
            else:
                run_score(args.path, experiment=args.experiment)
        except (FileExistsError, FileNotFoundError, ValueError) as err:
            sys.exit(str(err))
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
    print(f"Risky:    {state.get('risky', False)}  {', '.join(state.get('risk_reasons') or [])}")
    if "__interrupt__" in state:  # the run paused at human_review
        print("Status:   pending_review (throwaway run: nothing is saved; use `submit` for a ticket)")
        print(f"\nDraft reply:\n{state.get('reply')}")
    else:
        print(f"Status:   {state.get('status')}")
        print(f"\nReply:\n{state.get('reply')}")


def print_ticket(ticket: dict) -> None:
    """Show a ticket after submit or review."""
    print(f"Ticket:   {ticket['ticket_id']}")
    print(f"Category: {ticket['category']}")
    print(f"Intent:   {ticket['intent']}")
    print(f"Risky:    {ticket['risky']}  {', '.join(ticket['risk_reasons'])}")
    print(f"Status:   {ticket['status']}")
    if ticket["waiting_for_review"]:
        print(f"\nDraft reply (waiting for review):\n{ticket['reply']}")
        print(f"\nNext: review {ticket['ticket_id']} --action approve|edit|reject [--text \"...\"]")
    elif ticket["status"] == "rejected":
        print("\nNo reply was sent.")
    else:
        print(f"\nReply:\n{ticket['reply']}")


if __name__ == "__main__":
    main()

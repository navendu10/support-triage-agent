r"""The LangGraph triage workflow.

    START -> classify -> (route_after_classify)
               -> retrieve -> draft_reply -> risk_check -> (route_after_risk_check)
                                                  -> human_review (pauses) -> finalize -> END
                                                  \-> finalize -> END
               \-> handoff -> finalize -> END

Every node reads the shared TriageState and returns the fields it changes.
human_review pauses the run with interrupt(); a checkpointer saves the paused
state so a later process can resume it (see get_ticket_graph).
"""

import sqlite3
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Literal

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from triage import nodes
from triage.data import ROOT
from triage.schemas import OTHER
from triage.state import TriageContext, TriageState

ARCHITECTURE_MD = ROOT / "docs" / "architecture.md"
TICKETS_DB = ROOT / "triage.db"  # SQLite file holding every ticket's checkpoints (gitignored)

# One sentence per node, used for docs/architecture.md (see export_architecture).
NODE_DESCRIPTIONS = {
    "classify": "Asks the chat model (structured output) for category, intent and a one-sentence reason; "
                "if the category disagrees with the intent, the intent's KB category wins and "
                "`category_overridden` is set; if the category is `OTHER`, the intent is cleared.",
    "retrieve": "Finds the 3 most similar knowledge-base chunks within the predicted category, "
                "falling back to an unfiltered search if the filter returns nothing.",
    "draft_reply": "Asks the chat model to answer using only the retrieved articles (the Week 1 "
                   "prompt; experiments can pick the Week 4 variant through the run-time context).",
    "handoff": "Returns a fixed reply saying a human agent will follow up; no model call.",
    "risk_check": "Plain code, no model call: flags refund requests, legal-threat words "
                  "(whole words, any case) and an angry tone, and lists the reasons.",
    "human_review": "Pauses the run with `interrupt()` until a person approves, edits or "
                    "rejects the draft; resumed later with `Command(resume=...)`.",
    "finalize": "Sets the final status (sent, edited_and_sent, rejected or handed_off) and, for "
                "real tickets, records it with the `create_support_record` tool.",
}


# Appended to docs/architecture.md: how a run can stop and continue later.
PAUSE_AND_RESUME = [
    "## Pausing for a human: interrupt, checkpointer and thread_id",
    "",
    "- **`interrupt(payload)`** (in `human_review`) stops the run and hands `payload` "
    "(ticket id, message, category, intent, draft reply, risk reasons) to the caller. "
    "The run is not finished: it is waiting.",
    "- **Checkpointer**: after every node LangGraph saves the whole state as a checkpoint. "
    "Tickets use `SqliteSaver` on `triage.db`, so a paused ticket survives a restart and can "
    "be resumed by another process (e.g. submitted from the CLI, reviewed through the API). `ask` and `triage` use "
    "an in-memory checkpointer that is thrown away.",
    "- **`thread_id`**: the key a run's checkpoints are saved under. Each ticket's id is its "
    "`thread_id`, so `Command(resume={\"action\": ...})` with the same id continues exactly "
    "that ticket. On resume, `human_review` runs again from its first line and `interrupt()` "
    "returns the reviewer's answer, which is why nothing with side effects comes before it.",
    "- The same `thread_id` is sent as LangSmith metadata, so a ticket's `submit` and "
    "`review` traces appear together in LangSmith's **Threads** view.",
    "",
    "Commands and an example session: [human-review.md](human-review.md).",
]


def route_after_classify(state: TriageState) -> Literal["retrieve", "handoff"]:
    """Pure routing rule (no model): which node runs after classify.

    A conditional edge can only choose the next node, not change state, so the
    chosen node itself records `route`.
    """
    if state.get("category") == OTHER or state.get("intent") == "contact_human_agent":
        return "handoff"
    return "retrieve"


def route_after_risk_check(state: TriageState) -> Literal["human_review", "finalize"]:
    """Pure routing rule (no model): risky drafts wait for a human."""
    return "human_review" if state.get("risky") else "finalize"


def build_graph(checkpointer=None):
    """Wire the nodes together and compile the graph.

    interrupt() needs a checkpointer: it is where the paused state is saved.
    """
    # context_schema: run-time settings (e.g. which draft prompt) kept out of the state.
    builder = StateGraph(TriageState, context_schema=TriageContext)
    builder.add_node("classify", nodes.classify)
    builder.add_node("retrieve", nodes.retrieve)
    builder.add_node("draft_reply", nodes.draft_reply)
    builder.add_node("handoff", nodes.handoff)
    builder.add_node("risk_check", nodes.risk_check)
    builder.add_node("human_review", nodes.human_review)
    builder.add_node("finalize", nodes.finalize)

    builder.add_edge(START, "classify")
    # The list names the possible targets, so the diagram can draw both branches.
    builder.add_conditional_edges("classify", route_after_classify, ["retrieve", "handoff"])
    builder.add_edge("retrieve", "draft_reply")
    builder.add_edge("draft_reply", "risk_check")
    builder.add_conditional_edges("risk_check", route_after_risk_check, ["human_review", "finalize"])
    builder.add_edge("human_review", "finalize")
    builder.add_edge("handoff", "finalize")
    builder.add_edge("finalize", END)
    return builder.compile(checkpointer=checkpointer)


# For throwaway runs (ask / triage): checkpoints live in memory and vanish
# when the process ends. Compiled once when the module is imported.
graph = build_graph(checkpointer=InMemorySaver())


@lru_cache(maxsize=1)
def get_ticket_graph():
    """The graph for real tickets, saving checkpoints to triage.db.

    Opened on first use (not at import) so tests and export-graph never create
    the file. check_same_thread=False lets FastAPI use the connection from its
    worker threads.
    """
    conn = sqlite3.connect(str(TICKETS_DB), check_same_thread=False)
    return build_graph(checkpointer=SqliteSaver(conn))


def thread_config(thread_id: str, run_name: str) -> dict:
    """Run config for one ticket.

    configurable.thread_id tells the checkpointer which saved run to load or
    continue. The same id in metadata lets LangSmith group the "submit" and
    "review" traces of one ticket in its Threads view (LangGraph passes the
    metadata on to every nested run).
    """
    return {"configurable": {"thread_id": thread_id},
            "metadata": {"thread_id": thread_id},
            "run_name": run_name}


def run(message: str, run_name: str = "triage", draft_prompt: str = "baseline") -> TriageState:
    """Run the whole graph on one message and return the final state.

    A throwaway run: no ticket_id, so finalize records nothing. A risky message
    stops at human_review; the returned state then has an "__interrupt__" key.
    run_name is the name of the single LangSmith trace for this run.
    draft_prompt picks the draft prompt ("baseline" or "variant", for experiments).
    """
    return graph.invoke({"message": message}, config=thread_config(uuid.uuid4().hex, run_name),
                        context=TriageContext(draft_prompt=draft_prompt))


def export_architecture(path: Path = ARCHITECTURE_MD) -> Path:
    """Write docs/architecture.md: the Mermaid diagram plus one sentence per node."""
    mermaid = graph.get_graph().draw_mermaid()  # text only: no network needed
    lines = [
        "# Architecture: LangGraph triage workflow",
        "",
        "Generated by `.venv\\Scripts\\python -m triage.cli export-graph`. Do not edit by hand.",
        "",
        "```mermaid",
        mermaid.strip(),
        "```",
        "",
        "Dashed arrows are conditional edges (plain Python rules, no model):",
        "",
        "- `route_after_classify`: messages with category `OTHER` or intent "
        "`contact_human_agent` go to `handoff`; all others go to `retrieve`.",
        "- `route_after_risk_check`: risky drafts go to `human_review`; the rest go "
        "straight to `finalize`.",
        "",
        "## Nodes",
        "",
    ]
    lines += [f"- **{name}**: {text}" for name, text in NODE_DESCRIPTIONS.items()]
    lines += ["", *PAUSE_AND_RESUME]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path

"""Week 1 entry point, kept so the `ask` command still works.

answer() now runs the Week 2 LangGraph workflow (classify -> retrieve ->
draft_reply, or classify -> handoff) and returns the Week 1 result shape.
That means ask makes 2 model calls (classify + draft), or 1 on the handoff path.
The prompt it used to hold now lives in prompts.py.
"""

from triage.graph import run


def answer(message: str) -> dict:
    """Return {"answer": str, "sources": [article file names]}.

    The graph run is one LangSmith trace named "ask", with every step nested inside.
    """
    state = run(message, run_name="ask")
    return {"answer": state["reply"], "sources": state.get("sources", [])}

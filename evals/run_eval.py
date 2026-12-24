"""Week 4 experiments: run the triage graph on the LangSmith eval set and score it.

Run through the CLI (test with --limit 3 first; Gemini quota is tight):
  .venv\\Scripts\\python -m triage.cli eval-run --experiment baseline-v1 --limit 3
  .venv\\Scripts\\python -m triage.cli eval-run --experiment baseline-v1
  .venv\\Scripts\\python -m triage.cli eval-run --experiment variant-v1 --prompt variant

Model calls per example: classify + draft_reply + 1 judge call = 3, or just 1
(classify) when the message is handed off. A full run of 32 examples is about
90 calls, roughly 15 minutes at the 6-calls-per-minute rate limit.

Scores (1 = pass, 0 = fail, None = not scored):
  category_correct, intent_correct, route_correct   every example
  escalation_correct   risky vs should_escalate, only when the actual route is retrieve
  grounded, uses_customer_details   LLM judge, only when the actual route is retrieve
"""

import json
import os
import re
from datetime import datetime, timezone

from langsmith import Client, evaluate

from evals.build_eval_set import load_eval_set
from evals.upload_eval_set import DATASET_NAME
from triage.config import get_chat_model
from triage.data import ROOT
from triage.graph import run as run_graph
from triage.prompts import DRAFT_PROMPTS, JUDGE_PROMPTS, JUDGE_VERSION
from triage.schemas import JudgeVerdict

RESULTS_DIR = ROOT / "evals" / "results"
METRICS = ["category_correct", "intent_correct", "route_correct", "escalation_correct",
           "grounded", "uses_customer_details"]
NOT_SCORED_HANDOFF = "not scored: handed off, so no reply was drafted"


# --- The target: what is being evaluated ----------------------------------------------

def target(inputs: dict, draft_prompt: str = "baseline") -> dict:
    """Run the whole graph on one message, as a throwaway run.

    graph.run() uses an in-memory checkpointer and a fresh thread, and passes no
    ticket_id, so finalize never writes data/outbox.jsonl. A risky message stops
    at the human_review pause; its draft reply is what gets graded.
    """
    state = run_graph(inputs["message"], run_name="eval-target", draft_prompt=draft_prompt)
    return {
        "category": state.get("category"),
        "intent": state.get("intent"),
        "route": state.get("route"),
        "risky": bool(state.get("risky")),
        "risk_reasons": state.get("risk_reasons", []),
        "reply": state.get("reply"),
        # The judge needs the article text the reply was written from.
        "articles": [d.page_content for d in state.get("docs", [])],
    }


# --- Code evaluators (no model calls) ---------------------------------------------------
# LangSmith calls each with the target's outputs and the example's reference outputs.

def category_correct(outputs: dict, reference_outputs: dict) -> dict:
    expected, got = reference_outputs["expected_category"], outputs.get("category")
    return {"key": "category_correct", "score": int(got == expected),
            "comment": f"expected {expected}, got {got}"}


def intent_correct(outputs: dict, reference_outputs: dict) -> dict:
    # "" and None both mean "no intent" (e.g. an off-topic message).
    expected, got = reference_outputs.get("expected_intent") or None, outputs.get("intent") or None
    return {"key": "intent_correct", "score": int(got == expected),
            "comment": f"expected {expected}, got {got}"}


def route_correct(outputs: dict, reference_outputs: dict) -> dict:
    expected, got = reference_outputs["expected_route"], outputs.get("route")
    return {"key": "route_correct", "score": int(got == expected),
            "comment": f"expected {expected}, got {got}"}


def escalation_correct(outputs: dict, reference_outputs: dict) -> dict:
    """Did risk_check flag exactly the messages a human should check?

    Only scored when the actual route is retrieve: handed-off messages never reach
    risk_check, and whether handoff was right is route_correct's job.
    """
    if outputs.get("route") != "retrieve":
        return {"key": "escalation_correct", "score": None, "comment": NOT_SCORED_HANDOFF}
    risky, should = outputs.get("risky", False), reference_outputs["should_escalate"]
    if risky == should:
        comment = "correct: " + ("flagged" if risky else "not flagged")
    elif risky:
        comment = "false alarm: flagged but should not escalate"
    else:
        comment = "miss: not flagged but should escalate"
    if outputs.get("risk_reasons"):
        comment += f" ({', '.join(outputs['risk_reasons'])})"
    return {"key": "escalation_correct", "score": int(risky == should), "comment": comment}


# --- LLM-as-judge (one model call per drafted reply) ------------------------------------

def judge(inputs: dict, outputs: dict, judge_prompt: str = JUDGE_VERSION) -> dict:
    """One judge call returning two separate scores: grounded and uses_customer_details.

    judge_prompt picks the grading rules ("v1" or "v2"); evaluate() calls it with
    the default. eval-rejudge also calls it directly on saved outputs.
    """
    keys = ("grounded", "uses_customer_details")
    if outputs.get("route") != "retrieve":
        return {"results": [{"key": k, "score": None, "comment": NOT_SCORED_HANDOFF} for k in keys]}
    articles = "\n\n---\n\n".join(outputs.get("articles") or []) or "(no articles)"
    messages = JUDGE_PROMPTS[judge_prompt].format_messages(
        message=inputs["message"], articles=articles, reply=outputs.get("reply") or "")
    try:
        verdict: JudgeVerdict = get_chat_model().with_structured_output(JudgeVerdict).invoke(messages)
    except Exception as exc:  # e.g. quota exhausted: record it, don't stop the experiment
        return {"results": [{"key": k, "score": None, "comment": f"judge error: {type(exc).__name__}"}
                            for k in keys]}
    return {"results": [
        {"key": "grounded", "score": int(verdict.grounded), "comment": verdict.grounded_reason},
        {"key": "uses_customer_details", "score": int(verdict.uses_customer_details),
         "comment": verdict.uses_customer_details_reason},
    ]}


EVALUATORS = [category_correct, intent_correct, route_correct, escalation_correct, judge]


# --- Running an experiment ------------------------------------------------------------

def load_examples(client: Client, limit: int | None = None) -> list:
    """The dataset's examples in CSV order (round-robin by intent), optionally the first N."""
    order = {id_: i for i, id_ in enumerate(load_eval_set()["id"])}
    examples = sorted(client.list_examples(dataset_name=DATASET_NAME),
                      key=lambda e: order.get(e.metadata.get("id"), len(order)))
    return examples[:limit] if limit else examples


def to_row(result) -> dict:
    """One evaluated example as plain JSON: inputs, outputs, scores and comments."""
    example, run = result["example"], result["run"]
    scores, comments = {}, {}
    for r in result["evaluation_results"]["results"]:
        scores[r.key], comments[r.key] = r.score, r.comment
    return {
        "id": (example.metadata or {}).get("id"),
        "message": example.inputs["message"],
        "expected": example.outputs,
        "outputs": run.outputs or {},
        "error": run.error,  # e.g. a quota error inside the graph
        "scores": scores,
        "comments": comments,
    }


def summarize(rows: list[dict]) -> dict:
    """Mean of each metric over the examples where it was scored, plus escalation errors."""
    metrics = {}
    for key in METRICS:
        values = [r["scores"].get(key) for r in rows if r["scores"].get(key) is not None]
        metrics[key] = {"mean": round(sum(values) / len(values), 3) if values else None,
                        "n_scored": len(values)}
    escalation = [r for r in rows if r["scores"].get("escalation_correct") is not None]
    return {
        "metrics": metrics,
        "false_alarms": sum(r["outputs"].get("risky", False) and not r["expected"]["should_escalate"]
                            for r in escalation),
        "misses": sum(not r["outputs"].get("risky", False) and r["expected"]["should_escalate"]
                      for r in escalation),
        "errors": sum(r["error"] is not None for r in rows),
    }


def print_summary(result: dict) -> None:
    s = result["summary"]
    print(f"\nExperiment {result['experiment']} ({result['langsmith_experiment']}), "
          f"prompt={result['prompt']}, {result['n']} examples")
    print(f"{'metric':<24}{'score':>8}{'scored':>9}")
    for key, m in s["metrics"].items():
        score = "-" if m["mean"] is None else f"{m['mean']:.3f}"
        print(f"{key:<24}{score:>8}{m['n_scored']:>9}")
    print(f"\nEscalation: {s['false_alarms']} false alarm(s), {s['misses']} miss(es). "
          f"Errors: {s['errors']}.")


def check_experiment_name(name: str) -> str:
    """The name becomes a file name, so keep it to letters, digits, '.', '_' and '-'."""
    if not re.fullmatch(r"[A-Za-z0-9._-]+", name):
        raise ValueError("experiment name may only contain letters, digits, '.', '_' and '-'")
    return name


def run(experiment: str, limit: int | None = None, prompt: str = "baseline") -> dict:
    """Run one experiment, print a summary and save evals/results/<experiment>.json.

    prompt picks the draft prompt ("baseline" or "variant"); everything else is identical.
    """
    check_experiment_name(experiment)
    if prompt not in DRAFT_PROMPTS:
        raise ValueError(f"prompt must be one of {', '.join(DRAFT_PROMPTS)}")

    def experiment_target(inputs: dict) -> dict:
        # evaluate() only passes inputs, so the chosen prompt is captured here.
        return target(inputs, draft_prompt=prompt)

    client = Client()
    examples = load_examples(client, limit)
    print(f"Running {len(examples)} example(s) one at a time (max_concurrency=1)...")
    results = evaluate(
        experiment_target,
        data=examples,
        evaluators=EVALUATORS,
        experiment_prefix=experiment,  # LangSmith adds a short suffix to keep names unique
        metadata={"prompt": prompt, "judge_prompt": JUDGE_VERSION, "limit": limit,
                  "dataset": DATASET_NAME},
        max_concurrency=1,  # Gemini free tier: never run examples in parallel
        client=client,
    )
    rows = [to_row(r) for r in results]
    result = {
        "experiment": experiment,
        "langsmith_experiment": results.experiment_name,
        "dataset": DATASET_NAME,
        "prompt": prompt,
        "judge_prompt": JUDGE_VERSION,  # which grading rules produced the judge scores
        "limit": limit,
        "n": len(rows),
        "chat_model": os.environ.get("CHAT_MODEL"),
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "summary": summarize(rows),
        "examples": rows,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{experiment}.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print_summary(result)
    print(f"\nSaved {path}")
    return result

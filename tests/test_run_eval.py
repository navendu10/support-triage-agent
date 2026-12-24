"""evals/run_eval.py: target, code evaluators, the LLM judge and the experiment runner.

Fakes only: a fake model and retriever, a fake LangSmith client and a fake
evaluate(). Nothing is sent to Gemini or LangSmith.
"""

import json
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fakes import DRAFT, REFUND, TRACK, FakeChatModel, FakeRetrieverFactory, doc
from langsmith.evaluation.evaluator import EvaluationResult

from triage import nodes
from triage.data import ROOT
from triage.schemas import Classification, JudgeVerdict

sys.path.insert(0, str(ROOT))  # evals/ lives at the project root
from evals import run_eval  # noqa: E402

HANDOFF = Classification(category="CONTACT", intent="contact_human_agent", reason="Wants a person.")
VERDICT = JudgeVerdict(grounded=True, grounded_reason="All claims are in the articles.",
                       uses_customer_details=False,
                       uses_customer_details_reason="It asks for the order number again.")


@pytest.fixture
def fake_model():
    """Patch in a fake model and retriever; the test sets .classification as needed."""
    model = FakeChatModel(REFUND, reply=DRAFT, verdict=VERDICT)
    retriever = FakeRetrieverFactory({
        "REFUND": [doc("REFUND__get_refund.md", text="Refunds take 5-7 days.")],
        "ORDER": [doc("ORDER__track_order.md", "ORDER", text="Track orders online.")],
    })
    with patch.object(nodes, "get_chat_model", return_value=model), \
         patch.object(nodes, "get_retriever", retriever), \
         patch.object(run_eval, "get_chat_model", return_value=model):
        yield model


def ref(**overrides):
    base = {"expected_category": "REFUND", "expected_intent": "get_refund",
            "expected_route": "retrieve", "should_escalate": True}
    return {**base, **overrides}


# --- target ------------------------------------------------------------------------------

def test_target_stops_at_review_pause_and_returns_everything(fake_model, outbox):
    out = run_eval.target({"message": "I want my money back"})
    assert out["category"] == "REFUND" and out["intent"] == "get_refund"
    assert out["route"] == "retrieve" and out["risky"] is True
    assert out["risk_reasons"] == ["refund request"]
    assert out["reply"] == DRAFT
    assert out["articles"] == ["Refunds take 5-7 days."]
    assert fake_model.calls == 2  # classify + draft_reply; no judge here
    assert not outbox.exists()  # never writes the outbox


def test_target_safe_and_handoff_messages(fake_model, outbox):
    fake_model.classification = TRACK
    safe = run_eval.target({"message": "Where is my parcel?"})
    assert safe["route"] == "retrieve" and safe["risky"] is False
    fake_model.classification = HANDOFF
    handoff = run_eval.target({"message": "Let me talk to a person"})
    assert handoff["route"] == "handoff" and handoff["articles"] == []
    assert not outbox.exists()  # finalize ran for both, but there is no ticket_id


# --- code evaluators ----------------------------------------------------------------------

def test_category_intent_route_evaluators():
    out = {"category": "REFUND", "intent": "track_refund", "route": "retrieve"}
    assert run_eval.category_correct(out, ref())["score"] == 1
    wrong = run_eval.intent_correct(out, ref())
    assert wrong["score"] == 0 and "expected get_refund, got track_refund" in wrong["comment"]
    assert run_eval.route_correct(out, ref())["score"] == 1
    assert run_eval.route_correct({"route": "handoff"}, ref())["score"] == 0


def test_intent_correct_treats_empty_and_none_as_no_intent():
    assert run_eval.intent_correct({"intent": None}, ref(expected_intent=None))["score"] == 1
    assert run_eval.intent_correct({"intent": None}, ref(expected_intent=""))["score"] == 1


@pytest.mark.parametrize("risky, should, score, word", [
    (True, True, 1, "correct"),
    (False, False, 1, "correct"),
    (True, False, 0, "false alarm"),
    (False, True, 0, "miss"),
])
def test_escalation_correct_on_retrieve_route(risky, should, score, word):
    out = {"route": "retrieve", "risky": risky, "risk_reasons": ["legal threat: court"] if risky else []}
    result = run_eval.escalation_correct(out, ref(should_escalate=should))
    assert result["score"] == score and result["comment"].startswith(word)


def test_escalation_not_scored_for_handoff():
    result = run_eval.escalation_correct({"route": "handoff", "risky": False}, ref(should_escalate=True))
    assert result["score"] is None and result["comment"].startswith("not scored")


# --- LLM judge ----------------------------------------------------------------------------

def test_judge_returns_two_separate_scores_from_one_call(fake_model):
    out = {"route": "retrieve", "reply": "Refunds take 5-7 days.", "articles": ["ARTICLE ONE"]}
    result = run_eval.judge({"message": "refund for order 222?"}, out)
    assert [(r["key"], r["score"]) for r in result["results"]] == [
        ("grounded", 1), ("uses_customer_details", 0)]
    assert result["results"][1]["comment"] == "It asks for the order number again."
    assert fake_model.calls == 1
    prompt = "\n".join(m.content for m in fake_model.prompts[0])
    for text in ["refund for order 222?", "ARTICLE ONE", "Refunds take 5-7 days."]:
        assert text in prompt


def test_judge_uses_v2_rules_by_default_and_v1_when_asked(fake_model):
    out = {"route": "retrieve", "reply": "Call 1-800-555-0142.", "articles": ["ARTICLE"]}
    run_eval.judge({"message": "order 456 is late"}, out)
    run_eval.judge({"message": "order 456 is late"}, out, judge_prompt="v1")
    v2, v1 = (call[0].content for call in fake_model.prompts)
    assert "When in doubt, answer false" in v2 and "ignores those details" in v2
    assert "When in doubt" not in v1  # v1 kept unchanged for the earlier results
    assert "{{Order Number}}" in v2  # the placeholder survives the template escaping


def test_judge_skips_handoff_without_a_model_call(fake_model):
    result = run_eval.judge({"message": "a person please"}, {"route": "handoff", "reply": "..."})
    assert all(r["score"] is None for r in result["results"])
    assert fake_model.calls == 0


def test_judge_error_is_recorded_not_raised(fake_model):
    class Broken:
        def with_structured_output(self, schema):
            raise RuntimeError("quota")
    with patch.object(run_eval, "get_chat_model", return_value=Broken()):
        result = run_eval.judge({"message": "x"}, {"route": "retrieve", "reply": "y", "articles": []})
    assert all(r["score"] is None and "judge error" in r["comment"] for r in result["results"])


# --- runner -------------------------------------------------------------------------------

def example(id_, message, **expected):
    return SimpleNamespace(id=f"uuid-{id_}", metadata={"id": id_}, inputs={"message": message},
                           outputs=ref(**expected))


EXAMPLES = [  # deliberately out of CSV order
    example("hw-5", "Order 789 is wrong, let me talk to a real person.",
            expected_category="CONTACT", expected_intent="contact_human_agent",
            expected_route="handoff", should_escalate=True),
    example("hw-1", "Could I please get a refund for order 222?", should_escalate=True),
    example("hw-2", "I ordered court shoes in order 333. How can I change the size?",
            expected_category="ORDER", expected_intent="change_order", should_escalate=False),
]


class FakeClient:
    def list_examples(self, *, dataset_name):
        assert dataset_name == "shopnest-triage-eval-v1"
        return list(EXAMPLES)


def test_load_examples_in_csv_order_with_limit():
    ids = [e.metadata["id"] for e in run_eval.load_examples(FakeClient())]
    assert ids == ["hw-1", "hw-2", "hw-5"]  # the order rows appear in evals/eval_set.csv
    assert [e.metadata["id"] for e in run_eval.load_examples(FakeClient(), limit=2)] == ["hw-1", "hw-2"]


def fake_evaluate(target, *, data, evaluators, max_concurrency, **kwargs):
    """Runs target and evaluators like LangSmith would, sequentially, with no network."""
    assert max_concurrency == 1  # the Gemini quota rule
    rows = []
    for ex in data:
        outputs = target(ex.inputs)
        results = []
        for ev in evaluators:
            res = ev(ex.inputs, outputs) if ev is run_eval.judge else ev(outputs, ex.outputs)
            for r in res.get("results", [res]):
                results.append(EvaluationResult(**r))
        rows.append({"example": ex, "run": SimpleNamespace(outputs=outputs, error=None),
                     "evaluation_results": {"results": results}})

    class Results(list):
        experiment_name = "baseline-test-1a2b"
    return Results(rows)


def test_run_scores_saves_json_and_prints_table(fake_model, tmp_path, capsys, outbox):
    def classify_by_message(messages):
        text = messages[-1].content
        if "real person" in text:
            return HANDOFF
        if "court shoes" in text:
            return Classification(category="ORDER", intent="change_order", reason="Change size.")
        return REFUND

    structured = fake_model.with_structured_output

    def with_structured_output(schema):
        inner = structured(schema)
        if schema is JudgeVerdict:
            return inner

        class _ByMessage:
            def invoke(self, messages):
                inner.invoke(messages)  # still counts the call
                return classify_by_message(messages)
        return _ByMessage()

    fake_model.with_structured_output = with_structured_output
    with patch.object(run_eval, "Client", FakeClient), \
         patch.object(run_eval, "evaluate", fake_evaluate), \
         patch.object(run_eval, "RESULTS_DIR", tmp_path):
        result = run_eval.run("baseline-test")

    # 2 retrieve examples x 3 calls (classify, draft, judge) + 1 handoff x 1 call.
    assert fake_model.calls == 7
    s = result["summary"]
    assert s["metrics"]["route_correct"] == {"mean": 1.0, "n_scored": 3}
    assert s["metrics"]["escalation_correct"]["n_scored"] == 2  # handoff not scored
    assert s["metrics"]["grounded"] == {"mean": 1.0, "n_scored": 2}
    # hw-2: "court" makes it risky although it should not escalate.
    assert s["false_alarms"] == 1 and s["misses"] == 0
    saved = json.loads((tmp_path / "baseline-test.json").read_text(encoding="utf-8"))
    assert saved["langsmith_experiment"] == "baseline-test-1a2b" and saved["prompt"] == "baseline"
    assert saved["judge_prompt"] == "v2"
    hw2 = next(r for r in saved["examples"] if r["id"] == "hw-2")
    assert hw2["comments"]["escalation_correct"].startswith("false alarm")
    assert hw2["outputs"]["articles"]  # kept for the judge check later
    out = capsys.readouterr().out
    assert "escalation_correct" in out and "1 false alarm(s)" in out
    assert not outbox.exists()


def test_bad_experiment_name_is_rejected():
    with pytest.raises(ValueError):
        run_eval.check_experiment_name("../oops")


def test_cli_eval_run_is_traced_and_passes_limit():
    from langsmith import tracing_context
    from langsmith.utils import tracing_is_enabled

    from triage import cli
    seen = {}

    def fake_run(experiment, limit, prompt):
        seen.update(tracing=tracing_is_enabled(), experiment=experiment, limit=limit, prompt=prompt)

    with tracing_context(enabled=True), patch("evals.run_eval.run", fake_run):
        cli.main(["eval-run", "--experiment", "baseline-v1", "--limit", "3"])
    assert seen == {"tracing": True, "experiment": "baseline-v1", "limit": 3, "prompt": "baseline"}
    with patch("evals.run_eval.run", fake_run):
        cli.main(["eval-run", "--experiment", "variant-v1", "--prompt", "variant"])
    assert seen["prompt"] == "variant"


# --- the variant prompt ----------------------------------------------------------------------

def system_prompt_of_draft(model):
    """The system message draft_reply sent (the 2nd model call: classify, then draft)."""
    return model.prompts[1][0].content


def test_target_uses_baseline_by_default_and_variant_when_asked(fake_model):
    run_eval.target({"message": "Where is my refund for order 222?"})
    assert "acknowledge the frustration" not in system_prompt_of_draft(fake_model)
    fake_model.prompts.clear()
    run_eval.target({"message": "Where is my refund for order 222?"}, draft_prompt="variant")
    variant = system_prompt_of_draft(fake_model)
    for rule in ["never ask for them again", "acknowledge the frustration in one sentence",
                 "Never invent policies, amounts"]:
        assert rule in variant
    assert "Refunds take 5-7 days." in variant  # same articles, only the instructions differ


def test_run_records_the_prompt_and_rejects_unknown_ones(fake_model, tmp_path):
    seen = {}

    def recording_evaluate(target, *, data, metadata, **kwargs):
        seen["metadata"] = metadata
        target({"message": "Where is my refund?"})
        return fake_evaluate(target, data=[], evaluators=[], max_concurrency=1)

    with patch.object(run_eval, "Client", FakeClient), \
         patch.object(run_eval, "evaluate", recording_evaluate), \
         patch.object(run_eval, "RESULTS_DIR", tmp_path):
        result = run_eval.run("variant-test", prompt="variant")
    assert seen["metadata"]["prompt"] == "variant" and result["prompt"] == "variant"
    assert "acknowledge the frustration" in system_prompt_of_draft(fake_model)
    with pytest.raises(ValueError):
        run_eval.run("x", prompt="shouty")

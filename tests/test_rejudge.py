"""evals/rejudge.py: re-run only the judge on a saved experiment.

Fakes only: the judge's model is a FakeChatModel, so nothing is sent to Gemini.
"""

import json
import sys
from unittest.mock import patch

import pytest
from fakes import REFUND, FakeChatModel

from triage.data import ROOT
from triage.schemas import JudgeVerdict

sys.path.insert(0, str(ROOT))  # evals/ lives at the project root
from evals import rejudge, run_eval  # noqa: E402

STRICT = JudgeVerdict(grounded=False, grounded_reason="Contact details come from another article.",
                      uses_customer_details=False,
                      uses_customer_details_reason="It ignores order 456.")


def saved_row(id_, route="retrieve"):
    """One example as eval-run saved it, graded by judge v1 (all passes)."""
    drafted = route == "retrieve"
    return {
        "id": id_, "message": f"message {id_}",
        "expected": {"expected_intent": "track_order", "should_escalate": False},
        "outputs": {"route": route, "risky": False, "reply": f"reply {id_}",
                    "articles": [f"article for {id_}"] if drafted else []},
        "error": None,
        "scores": {"category_correct": 1, "intent_correct": 0, "route_correct": 1,
                   "escalation_correct": 1 if drafted else None,
                   "grounded": 1 if drafted else None,
                   "uses_customer_details": 1 if drafted else None},
        "comments": {"grounded": "v1 reason" if drafted else run_eval.NOT_SCORED_HANDOFF,
                     "uses_customer_details": "v1 reason" if drafted else run_eval.NOT_SCORED_HANDOFF},
    }


@pytest.fixture
def results_dir(tmp_path):
    """baseline-v1.json with 3 drafted replies and 1 handoff, and a fake judge model."""
    rows = [saved_row("a"), saved_row("b"), saved_row("handoff", route="handoff"), saved_row("c")]
    source = {"experiment": "baseline-v1", "langsmith_experiment": "baseline-v1-1a2b",
              "prompt": "baseline", "limit": None, "n": 4, "summary": {}, "examples": rows}
    (tmp_path / "baseline-v1.json").write_text(json.dumps(source), encoding="utf-8")
    model = FakeChatModel(REFUND, verdict=STRICT)
    with patch.object(rejudge, "RESULTS_DIR", tmp_path), \
         patch.object(run_eval, "get_chat_model", return_value=model):
        yield tmp_path, model


def test_rejudge_scores_only_drafted_replies_and_keeps_the_rest(results_dir, capsys):
    tmp_path, model = results_dir
    before = (tmp_path / "baseline-v1.json").read_text(encoding="utf-8")
    result = rejudge.rejudge("baseline-v1")

    assert model.calls == 3  # one judge call per drafted reply, none for the handoff
    by_id = {r["id"]: r for r in result["examples"]}
    for id_ in "abc":
        assert by_id[id_]["scores"]["grounded"] == 0
        assert by_id[id_]["comments"]["uses_customer_details"] == "It ignores order 456."
        assert by_id[id_]["scores"]["intent_correct"] == 0  # other scores copied unchanged
    assert by_id["handoff"]["scores"]["grounded"] is None
    assert result["summary"]["metrics"]["grounded"] == {"mean": 0.0, "n_scored": 3}
    assert result["summary"]["metrics"]["route_correct"] == {"mean": 1.0, "n_scored": 4}

    saved = json.loads((tmp_path / "baseline-v1-judge2.json").read_text(encoding="utf-8"))
    assert saved["experiment"] == "baseline-v1-judge2" and saved["rejudged_from"] == "baseline-v1"
    assert saved["judge_prompt"] == "v2" and saved["langsmith_experiment"] == "baseline-v1-1a2b"
    assert (tmp_path / "baseline-v1.json").read_text(encoding="utf-8") == before  # source untouched
    assert "grounded" in capsys.readouterr().out


def test_rejudge_sends_the_saved_message_reply_and_articles_with_v2_rules(results_dir):
    tmp_path, model = results_dir
    rejudge.rejudge("baseline-v1", limit=1)
    system, human = (m.content for m in model.prompts[0])
    assert "When in doubt, answer false" in system  # v2 rules
    for text in ["message a", "reply a", "article for a"]:
        assert text in human


def test_rejudge_limit_keeps_only_the_first_n_drafted_replies(results_dir):
    tmp_path, model = results_dir
    result = rejudge.rejudge("baseline-v1", limit=2)
    assert model.calls == 2
    assert [r["id"] for r in result["examples"]] == ["a", "b"] and result["n"] == 2
    assert result["limit"] == 2


def test_rejudge_refuses_to_overwrite_unless_forced(results_dir):
    tmp_path, model = results_dir
    rejudge.rejudge("baseline-v1", limit=1)
    with pytest.raises(FileExistsError):
        rejudge.rejudge("baseline-v1", limit=1)
    assert model.calls == 1  # refused before any model call
    rejudge.rejudge("baseline-v1", limit=1, force=True)
    assert model.calls == 2


def test_rejudge_rejects_bad_names_and_missing_files(results_dir):
    with pytest.raises(ValueError):
        rejudge.rejudge("../oops")
    with pytest.raises(FileNotFoundError):
        rejudge.rejudge("never-run")


def test_cli_eval_rejudge_is_traced_and_passes_options():
    from langsmith import tracing_context
    from langsmith.utils import tracing_is_enabled

    from triage import cli
    seen = {}

    def fake_rejudge(experiment, limit, force):
        seen.update(tracing=tracing_is_enabled(), experiment=experiment, limit=limit, force=force)

    with tracing_context(enabled=True), patch("evals.rejudge.rejudge", fake_rejudge):
        cli.main(["eval-rejudge", "--experiment", "baseline-v1", "--limit", "3"])
    assert seen == {"tracing": True, "experiment": "baseline-v1", "limit": 3, "force": False}

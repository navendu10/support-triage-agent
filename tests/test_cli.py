"""CLI tracing tests: offline commands must not send LangSmith traces; ask must.

The real work is replaced by fakes that record whether tracing was on at the
moment they ran. Each test first turns tracing on with tracing_context(enabled=True),
like LANGSMITH_TRACING=true in .env would, then checks what the CLI does with it.
(We don't set the env var: langsmith caches env lookups, so that is unreliable.)
No models, files or network are used.
"""

import sys
from unittest.mock import patch

import pytest
from langsmith import tracing_context
from langsmith.utils import tracing_is_enabled

from triage import cli


def test_eval_retrieval_runs_with_tracing_disabled():
    seen = {}

    def fake_run(n, out_name):
        seen["tracing"] = tracing_is_enabled()
        seen["n"] = n

    sys.path.insert(0, str(cli.ROOT))  # so `evals` can be imported here too
    with tracing_context(enabled=True), patch("evals.retrieval_eval.run", fake_run):
        cli.main(["eval-retrieval", "--n", "5"])

    assert seen == {"tracing": False, "n": 5}


def test_build_commands_run_with_tracing_disabled():
    seen = []
    record = lambda *a, **k: seen.append(tracing_is_enabled())  # noqa: E731
    with tracing_context(enabled=True), \
         patch("triage.data.run_split", record), \
         patch("triage.kb_builder.build_kb", record), \
         patch("triage.retriever.build_index", record), \
         patch("triage.graph.export_architecture", lambda: seen.append(tracing_is_enabled()) or cli.ROOT):
        for command in ["split", "build-kb", "index", "export-graph"]:
            cli.main([command])
    assert seen == [False, False, False, False]


def test_triage_keeps_tracing_on_and_prints_every_field(capsys):
    seen = {}

    def fake_run(message, run_name):
        seen["tracing"], seen["run_name"] = tracing_is_enabled(), run_name
        return {"category": "REFUND", "intent": "get_refund", "reason": "Wants money back.",
                "model_category": "ORDER", "category_overridden": True, "route": "retrieve",
                "sources": ["REFUND__get_refund.md"], "reply": "Sure.\nShopNest Support"}

    with tracing_context(enabled=True), patch("triage.graph.run", fake_run):
        cli.main(["triage", "refund please"])

    assert seen == {"tracing": True, "run_name": "triage"}
    out = capsys.readouterr().out
    for text in ["REFUND", "model said ORDER", "get_refund", "Wants money back.", "retrieve",
                 "REFUND__get_refund.md", "ShopNest Support"]:
        assert text in out


def test_eval_classify_keeps_tracing_on():
    seen = {}

    def fake_run(n, out_name):
        seen.update(tracing=tracing_is_enabled(), n=n, out=out_name)

    sys.path.insert(0, str(cli.ROOT))
    with tracing_context(enabled=True), patch("evals.classify_eval.run", fake_run):
        cli.main(["eval-classify", "--n", "3", "--out", "classify_baseline.json"])
    assert seen == {"tracing": True, "n": 3, "out": "classify_baseline.json"}


def test_ask_keeps_tracing_on(capsys):
    seen = {}

    def fake_answer(message):
        seen["tracing"] = tracing_is_enabled()
        return {"answer": "ok", "sources": ["A.md"]}

    with tracing_context(enabled=True), patch("triage.rag.answer", fake_answer):
        cli.main(["ask", "hi"])
    assert seen["tracing"] is True


TICKET = {"ticket_id": "abc12345", "category": "REFUND", "intent": "get_refund", "risky": True,
          "risk_reasons": ["refund request"], "status": "pending_review",
          "waiting_for_review": True, "reply": "Draft.\nShopNest Support"}


def test_submit_keeps_tracing_on_and_prints_pending_ticket(capsys):
    seen = {}

    def fake_submit(message):
        seen["tracing"] = tracing_is_enabled()
        return TICKET

    with tracing_context(enabled=True), patch("triage.tickets.submit", fake_submit):
        cli.main(["submit", "refund or I call my lawyer"])
    assert seen["tracing"] is True
    out = capsys.readouterr().out
    for text in ["abc12345", "get_refund", "refund request", "pending_review", "Draft."]:
        assert text in out


def test_review_passes_action_and_text(capsys):
    seen = {}

    def fake_review(ticket_id, action, text):
        seen.update(tracing=tracing_is_enabled(), args=(ticket_id, action, text))
        return {**TICKET, "status": "edited_and_sent", "waiting_for_review": False, "reply": text}

    with tracing_context(enabled=True), patch("triage.tickets.review", fake_review):
        cli.main(["review", "abc12345", "--action", "edit", "--text", "New reply"])
    assert seen == {"tracing": True, "args": ("abc12345", "edit", "New reply")}
    assert "edited_and_sent" in capsys.readouterr().out


def test_review_unknown_ticket_exits_with_message():
    from triage.tickets import TicketNotFound

    def fake_review(ticket_id, action, text):
        raise TicketNotFound(ticket_id)

    with patch("triage.tickets.review", fake_review), pytest.raises(SystemExit) as exit_info:
        cli.main(["review", "nope1234", "--action", "approve"])
    assert "No ticket with id nope1234" in str(exit_info.value)


def test_triage_shows_pending_review_for_risky_message(capsys):
    state = {"category": "REFUND", "intent": "get_refund", "route": "retrieve", "risky": True,
             "risk_reasons": ["refund request"], "reply": "Draft.", "__interrupt__": ["..."]}
    with patch("triage.graph.run", lambda message, run_name: state):
        cli.main(["triage", "refund please"])
    out = capsys.readouterr().out
    assert "pending_review" in out and "Draft reply" in out


def test_status_and_pending_run_without_tracing(capsys):
    seen = []

    def fake_get(ticket_id):
        seen.append(tracing_is_enabled())
        return {**TICKET, "message": "refund or I call my lawyer"}

    def fake_pending():
        seen.append(tracing_is_enabled())
        return [TICKET]

    with tracing_context(enabled=True), patch("triage.tickets.get", fake_get), \
         patch("triage.tickets.list_pending", fake_pending):
        cli.main(["status", "abc12345"])
        cli.main(["pending"])
    assert seen == [False, False]  # no model calls, so nothing worth tracing
    out = capsys.readouterr().out
    assert "Waiting for review: yes" in out and "refund or I call my lawyer" in out
    assert "abc12345  get_refund" in out


def test_pending_with_empty_queue(capsys):
    with patch("triage.tickets.list_pending", lambda: []):
        cli.main(["pending"])
    assert "No tickets are waiting" in capsys.readouterr().out


def test_every_command_loads_dotenv_first():
    """eval-upload never imports config.py, so the CLI itself must load .env."""
    order = []
    with patch.object(cli, "load_dotenv", lambda path: order.append(("dotenv", path))), \
         patch("evals.upload_eval_set.run", lambda: order.append(("upload", None))):
        sys.path.insert(0, str(cli.ROOT))
        cli.main(["eval-upload"])
    assert order == [("dotenv", cli.ROOT / ".env"), ("upload", None)]

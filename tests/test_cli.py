"""CLI tracing tests: offline commands must not send LangSmith traces; ask must.

The real work is replaced by fakes that record whether tracing was on at the
moment they ran. Each test first turns tracing on with tracing_context(enabled=True),
like LANGSMITH_TRACING=true in .env would, then checks what the CLI does with it.
(We don't set the env var: langsmith caches env lookups, so that is unreliable.)
No models, files or network are used.
"""

import sys
from unittest.mock import patch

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

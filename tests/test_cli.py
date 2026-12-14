"""CLI tracing tests: offline commands must not send LangSmith traces; ask must.

The real work is replaced by fakes that record whether tracing was on at the
moment they ran. No models, files or network are used.
"""

import sys
from unittest.mock import patch

from langsmith.utils import tracing_is_enabled

from triage import cli


def test_eval_retrieval_runs_with_tracing_disabled(monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")  # as in a real .env
    seen = {}

    def fake_run(n, out_name):
        seen["tracing"] = tracing_is_enabled()
        seen["n"] = n

    sys.path.insert(0, str(cli.ROOT))  # so `evals` can be imported here too
    with patch("evals.retrieval_eval.run", fake_run):
        cli.main(["eval-retrieval", "--n", "5"])

    assert seen == {"tracing": False, "n": 5}


def test_build_commands_run_with_tracing_disabled(monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    seen = []
    record = lambda *a, **k: seen.append(tracing_is_enabled())  # noqa: E731
    with patch("triage.data.run_split", record), \
         patch("triage.kb_builder.build_kb", record), \
         patch("triage.retriever.build_index", record):
        for command in ["split", "build-kb", "index"]:
            cli.main([command])
    assert seen == [False, False, False]


def test_ask_keeps_tracing_on(monkeypatch, capsys):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    seen = {}

    def fake_answer(message):
        seen["tracing"] = tracing_is_enabled()
        return {"answer": "ok", "sources": ["A.md"]}

    with patch("triage.rag.answer", fake_answer):
        cli.main(["ask", "hi"])
    assert seen["tracing"] is True

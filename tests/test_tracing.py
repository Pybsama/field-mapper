"""Tracing tests with the real LangFuse SDK and an in-memory exporter. No network."""
import json
import uuid

import pytest
from langfuse import Langfuse
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from utils import tracing
from utils.llm import LLMError, generate_structured

TOOL = {"name": "emit", "description": "d", "input_schema": {"type": "object"}}
GOOD = {"fields": [{"field_name": "secret_column"}]}


class Fake:
    name, model = "huggingface", "org/model"
    last_usage = {"input": 1200, "output": 340}
    last_finish_reason = "tool_calls"

    def __init__(self, outcome=GOOD):
        self.outcome = outcome

    def generate_structured(self, system, user, tool):
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for key in ("HF_TOKEN", "USER_NAME", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY",
                "LANGFUSE_HOST", "LANGFUSE_BASE_URL", "LANGFUSE_CAPTURE_CONTENT"):
        monkeypatch.delenv(key, raising=False)
    tracing._token_name.cache_clear()


@pytest.fixture
def spans(monkeypatch):
    exporter = InMemorySpanExporter()
    client = Langfuse(public_key=f"pk-{uuid.uuid4().hex}", secret_key="sk-test",
                      host="http://127.0.0.1:9", span_exporter=exporter)
    monkeypatch.setattr(tracing, "get_client", lambda: client)

    def finished():
        client.flush()
        return [dict(s.attributes) | {"trace_id": s.context.trace_id} for s in exporter.get_finished_spans()]

    return finished


def test_off_without_keys():
    assert tracing.status() == "off" and tracing.get_client() is None
    assert generate_structured("s", "u", TOOL, provider=Fake()) == GOOD


def test_records_metadata_but_no_content(monkeypatch, spans):
    monkeypatch.setenv("USER_NAME", "alex")
    generate_structured("system text", "prompt text", TOOL, provider=Fake(),
                        run=tracing.Run(task="data_dictionary", session_id="s1"))
    (span,) = spans()
    assert json.loads(span["langfuse.observation.usage_details"]) == {"input": 1200, "output": 340}
    assert span["user.id"] == "alex" and span["session.id"] == "s1"
    assert "project:field-mapper" in span["langfuse.trace.tags"]
    sent = json.dumps(span, default=str)
    assert "prompt text" not in sent and "secret_column" not in sent


def test_content_is_opt_in(monkeypatch, spans):
    monkeypatch.setenv("LANGFUSE_CAPTURE_CONTENT", "true")
    generate_structured("system text", "prompt text", TOOL, provider=Fake())
    sent = json.dumps(spans()[0], default=str)
    assert "prompt text" in sent and "secret_column" in sent


def test_batches_of_one_run_share_a_trace(spans):
    run = tracing.Run(task="data_dictionary")
    generate_structured("s", "u", TOOL, provider=Fake(), run=run)
    generate_structured("s", "u", TOOL, provider=Fake(), run=run)
    generate_structured("s", "u", TOOL, provider=Fake(), run=tracing.Run(task="data_dictionary"))
    first, second, other = (s["trace_id"] for s in spans())
    assert first == second != other


@pytest.mark.parametrize("outcome", [LLMError("API error: echoed request"), {"fields": "bad"}])
def test_failures_are_marked(spans, outcome):
    with pytest.raises(LLMError):
        generate_structured("s", "u", TOOL, provider=Fake(outcome))
    (span,) = spans()
    assert span["langfuse.observation.level"] == "ERROR"
    assert "echoed request" not in span["langfuse.observation.status_message"]


def test_tracing_failure_does_not_break_the_call(monkeypatch):
    class Broken:
        def __getattr__(self, name):
            raise RuntimeError("langfuse down")

        def __bool__(self):
            return True

    monkeypatch.setattr(tracing, "get_client", lambda: Broken())
    assert generate_structured("s", "u", TOOL, provider=Fake()) == GOOD
    tracing.score_run(tracing.Run(task="t"), dropped_fields=0)


def test_user_id(monkeypatch):
    import huggingface_hub

    assert tracing.user_id() == "unknown"
    monkeypatch.setattr(huggingface_hub.HfApi, "whoami",
                        lambda self, token: {"auth": {"accessToken": {"displayName": "fieldmapper-sam"}}})
    monkeypatch.setenv("HF_TOKEN", "test")
    assert tracing.user_id() == "fieldmapper-sam"
    monkeypatch.setenv("USER_NAME", "alex")
    assert tracing.user_id() == "alex"

"""Provider layer tests. No network and no tokens."""
import json
from types import SimpleNamespace

import httpx2
import pytest
from huggingface_hub.errors import HfHubHTTPError

import utils.llm as llm
from utils.llm import LLMError, generate_structured, get_provider

TOOL = {"name": "emit", "description": "d", "input_schema": {"type": "object"}}
GOOD = {"fields": [{"field_name": "a"}]}


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for key in ("LLM_PROVIDER", "LLM_MODEL", "LLM_REASONING_EFFORT", "HF_TOKEN", "HF_BILL_TO",
                "ANTHROPIC_API_KEY", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY",
                "LANGFUSE_HOST", "LANGFUSE_BASE_URL", "LANGFUSE_CAPTURE_CONTENT", "USER_NAME"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(llm.time, "sleep", lambda _: None)


class Fake:
    name = model = "fake"

    def __init__(self, *outcomes):
        self.outcomes, self.calls = list(outcomes), 0

    def generate_structured(self, system, user, tool):
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def test_returns_fields():
    assert generate_structured("s", "u", TOOL, provider=Fake(GOOD)) == GOOD


def test_retries_only_retryable_errors():
    flaky = Fake(LLMError("timeout", retryable=True), GOOD)
    assert generate_structured("s", "u", TOOL, provider=flaky) == GOOD
    fatal = Fake(LLMError("bad key"), GOOD)
    with pytest.raises(LLMError, match="bad key"):
        generate_structured("s", "u", TOOL, provider=fatal)
    assert fatal.calls == 1


@pytest.mark.parametrize("bad", [{}, {"fields": "x"}, {"fields": [{"name": "a"}]}, []])
def test_rejects_unexpected_shape(bad):
    with pytest.raises(LLMError, match="unexpected shape"):
        generate_structured("s", "u", TOOL, provider=Fake(bad))


def test_default_is_huggingface_and_needs_token(monkeypatch):
    with pytest.raises(LLMError, match="HF_TOKEN"):
        get_provider()
    monkeypatch.setenv("HF_TOKEN", "test")
    provider = get_provider()
    assert (provider.name, provider.model) == ("huggingface", "deepseek-ai/DeepSeek-V4.1-Flash")
    assert provider.reasoning_effort == "high"


def test_provider_and_model_from_env(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("LLM_MODEL", "some-model")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    assert get_provider().model == "some-model"
    monkeypatch.setenv("LLM_PROVIDER", "nope")
    with pytest.raises(LLMError, match="Unknown LLM_PROVIDER"):
        get_provider()


def hf_provider(monkeypatch, reply):
    monkeypatch.setenv("HF_TOKEN", "test")
    provider = get_provider()

    def chat_completion(**kwargs):
        assert kwargs["tool_choice"]["function"]["name"] == "emit"
        if isinstance(reply, Exception):
            raise reply
        call = SimpleNamespace(function=SimpleNamespace(name="emit", arguments=reply))
        message = SimpleNamespace(tool_calls=[call])
        choice = SimpleNamespace(message=message, finish_reason="length")
        return SimpleNamespace(choices=[choice], usage=None)

    provider.client = SimpleNamespace(chat_completion=chat_completion)
    return provider


def test_huggingface_parses_tool_call(monkeypatch):
    provider = hf_provider(monkeypatch, json.dumps(GOOD))
    assert generate_structured("s", "u", TOOL, provider=provider) == GOOD


def test_huggingface_truncated_json(monkeypatch):
    provider = hf_provider(monkeypatch, '{"fields": [')
    with pytest.raises(LLMError, match="token limit"):
        generate_structured("s", "u", TOOL, provider=provider)


def test_huggingface_no_credits_message(monkeypatch):
    response = httpx2.Response(402, request=httpx2.Request("POST", "https://example.invalid"))
    provider = hf_provider(monkeypatch, HfHubHTTPError("payment required", response=response))
    with pytest.raises(LLMError, match="no Inference Providers credits") as error:
        generate_structured("s", "u", TOOL, provider=provider)
    assert not error.value.retryable

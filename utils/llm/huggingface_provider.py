"""Hugging Face Inference Providers, via the router."""
import json
import logging
import os

from huggingface_hub import InferenceClient
from huggingface_hub.errors import HfHubHTTPError, InferenceTimeoutError

from utils.llm.base import MAX_TOKENS_HINT, LLMError

logger = logging.getLogger(__name__)

# High effort adds reasoning tokens to the output, so leave generous headroom.
MAX_TOKENS = 16000

STATUS_MESSAGES = {
    401: "Hugging Face rejected the token. Check HF_TOKEN.",
    402: (
        "This Hugging Face account has no Inference Providers credits. Free accounts include "
        "none: use a PRO account, buy credits, or ask the project owner for a token."
    ),
    403: "This token isn't allowed to call Inference Providers. Check its permissions.",
    429: "Hugging Face rate limit reached. Wait a moment and try again.",
}


class HuggingFaceProvider:
    name = "huggingface"
    default_model = "deepseek-ai/DeepSeek-V4.1-Flash"

    def __init__(self, model: str | None = None):
        # Require the variable rather than falling back to a saved `hf auth login`,
        # so nobody is billed without having configured a token for this app.
        token = os.environ.get("HF_TOKEN")
        if not token:
            raise LLMError("HF_TOKEN is not set. Add it to a `.env` file or export it in your shell.")
        self.model = model or self.default_model
        self.reasoning_effort = os.environ.get("LLM_REASONING_EFFORT") or "high"
        self.client = InferenceClient(
            model=self.model, token=token, timeout=180,
            bill_to=os.environ.get("HF_BILL_TO") or None,
        )

    def generate_structured(self, system: str, user: str, tool: dict) -> dict:
        function = {
            "name": tool["name"],
            "description": tool["description"],
            "parameters": tool["input_schema"],
        }
        self.last_usage = self.last_finish_reason = None
        try:
            response = self.client.chat_completion(
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": user}],
                tools=[{"type": "function", "function": function}],
                tool_choice={"type": "function", "function": {"name": tool["name"]}},
                max_tokens=MAX_TOKENS,
                extra_body={"reasoning_effort": self.reasoning_effort},
            )
        except InferenceTimeoutError as e:
            raise LLMError("The request to Hugging Face timed out.", retryable=True) from e
        except HfHubHTTPError as e:
            status = e.response.status_code
            message = STATUS_MESSAGES.get(status, f"Hugging Face API error (HTTP {status}).")
            logger.warning("Hugging Face error %s: %s", status, e)
            raise LLMError(message, retryable=status >= 500) from e
        except OSError as e:  # the HTTP client's connection errors
            raise LLMError("Could not reach Hugging Face.", retryable=True) from e

        choice = response.choices[0]
        self.last_finish_reason = choice.finish_reason
        if response.usage:
            self.last_usage = {"input": response.usage.prompt_tokens,
                               "output": response.usage.completion_tokens}
            logger.info("tokens in=%s out=%s", response.usage.prompt_tokens,
                        response.usage.completion_tokens)
        hint = f" {MAX_TOKENS_HINT}" if choice.finish_reason == "length" else ""
        for call in choice.message.tool_calls or []:
            if call.function.name != tool["name"]:
                continue
            arguments = call.function.arguments
            try:
                return json.loads(arguments) if isinstance(arguments, str) else arguments
            except json.JSONDecodeError as e:
                raise LLMError(f"The model returned invalid JSON.{hint}") from e
        raise LLMError(f"The model did not return the expected structured output.{hint}")

"""Anthropic API."""
import logging
import os

import anthropic

from utils.llm.base import MAX_TOKENS_HINT, LLMError

logger = logging.getLogger(__name__)

MAX_TOKENS = 4096


class AnthropicProvider:
    name = "anthropic"
    default_model = "claude-haiku-4-5-20251001"

    def __init__(self, model: str | None = None):
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise LLMError(
                "ANTHROPIC_API_KEY is not set. Add it to a `.env` file or export it in your shell."
            )
        self.model = model or self.default_model
        # Retries are handled by utils.llm.generate_structured.
        self.client = anthropic.Anthropic(api_key=api_key, timeout=90.0, max_retries=0)

    def generate_structured(self, system: str, user: str, tool: dict) -> dict:
        self.last_usage = self.last_finish_reason = None
        try:
            with self.client.messages.stream(
                model=self.model,
                max_tokens=MAX_TOKENS,
                system=system,
                messages=[{"role": "user", "content": user}],
                tools=[tool],
                tool_choice={"type": "tool", "name": tool["name"]},
            ) as stream:
                for _ in stream:
                    pass
                response = stream.get_final_message()
        except anthropic.AuthenticationError as e:
            raise LLMError("Invalid API key. Check ANTHROPIC_API_KEY.") from e
        except anthropic.RateLimitError as e:
            raise LLMError("Rate limit reached. Wait a moment and try again.") from e
        except anthropic.APIConnectionError as e:  # includes timeouts
            raise LLMError("Could not reach the Anthropic API.", retryable=True) from e
        except anthropic.APIError as e:
            raise LLMError(f"API error: {e}") from e

        self.last_finish_reason = response.stop_reason
        self.last_usage = {"input": response.usage.input_tokens,
                           "output": response.usage.output_tokens}
        logger.info("tokens in=%s out=%s", response.usage.input_tokens, response.usage.output_tokens)
        for block in response.content:
            if block.type == "tool_use" and block.name == tool["name"]:
                return block.input
        hint = f" {MAX_TOKENS_HINT}" if response.stop_reason == "max_tokens" else ""
        raise LLMError(f"The model did not return the expected structured output.{hint}")

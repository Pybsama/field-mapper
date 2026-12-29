"""Model providers behind one interface. No UI code here; see utils/llm_ui.py.

Configured by environment variables:
    LLM_PROVIDER          huggingface (default) or anthropic
    LLM_MODEL             overrides the provider's default model
    LLM_REASONING_EFFORT  huggingface only: none, low, high (default) or max
    HF_TOKEN              required for huggingface
    HF_BILL_TO            optional, bills a Hugging Face organization
    ANTHROPIC_API_KEY     required for anthropic

Calls are traced to LangFuse when configured; see utils/tracing.py.
"""
import logging
import os
import time

from utils import tracing
from utils.llm.anthropic_provider import AnthropicProvider
from utils.llm.base import LLMError
from utils.llm.huggingface_provider import HuggingFaceProvider

__all__ = ["LLMError", "generate_structured", "get_provider"]

logger = logging.getLogger(__name__)

DEFAULT_PROVIDER = "huggingface"
PROVIDERS = {p.name: p for p in (HuggingFaceProvider, AnthropicProvider)}
RETRY_WAIT_SECONDS = 20


def get_provider():
    """Build the configured provider. Raises LLMError if it isn't usable."""
    name = (os.environ.get("LLM_PROVIDER") or DEFAULT_PROVIDER).strip().lower()
    if name not in PROVIDERS:
        raise LLMError(f"Unknown LLM_PROVIDER {name!r}. Use one of: {', '.join(PROVIDERS)}.")
    return PROVIDERS[name](model=os.environ.get("LLM_MODEL") or None)


def generate_structured(system: str, user: str, tool: dict, provider=None, attempts: int = 2,
                        run: tracing.Run | None = None) -> dict:
    """Force the model to call `tool` and return the arguments as a dict.

    `tool` is {"name", "description", "input_schema"}. The result always has a
    "fields" list of dicts that each carry a "field_name". Timeouts and
    connection errors are retried; everything else raises LLMError at once.
    Each attempt is traced; calls that share a `run` share a trace.
    """
    provider = provider or get_provider()
    run = run or tracing.Run(task=tool["name"])
    for attempt in range(1, attempts + 1):
        start = time.perf_counter()
        generation = tracing.Generation(run, provider, tool, system, user, attempt)
        result = error = None
        try:
            result = provider.generate_structured(system, user, tool)
            _check_shape(result)
            break
        except LLMError as e:
            error = str(e)
            if not e.retryable or attempt == attempts:
                raise
            logger.warning("attempt %d failed, retrying: %s", attempt, e)
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
            raise
        finally:
            generation.end(output=result, usage=getattr(provider, "last_usage", None),
                           finish_reason=getattr(provider, "last_finish_reason", None), error=error)
        time.sleep(RETRY_WAIT_SECONDS * attempt)

    logger.info("%s/%s %s done in %.1fs", provider.name, provider.model, tool["name"],
                time.perf_counter() - start)
    return result


def _check_shape(result):
    fields = result.get("fields") if isinstance(result, dict) else None
    if not isinstance(fields, list) or not all(
        isinstance(f, dict) and isinstance(f.get("field_name"), str) for f in fields
    ):
        raise LLMError("The model returned output in an unexpected shape. Try again.")

"""LangFuse tracing for model calls. No UI code here.

Off unless LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY and LANGFUSE_HOST are set.
Nothing in this module raises: a tracing problem must never break a model call.

By default only counts and metadata are sent. Prompts and outputs, which hold
sample values from the dataset, need LANGFUSE_CAPTURE_CONTENT=true.
"""
import hashlib
import json
import logging
import os
import uuid
from dataclasses import dataclass, field
from functools import lru_cache

logger = logging.getLogger(__name__)

PROJECT = "field-mapper"
TASK_FAMILY = "field_profiling"
TIMEOUT_SECONDS = 5


@dataclass(frozen=True)
class Run:
    """One Dictionary or Assessment run. Its batches share a trace."""
    task: str
    session_id: str | None = None
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex)


def _keys() -> tuple[str, str, str] | None:
    public = os.environ.get("LANGFUSE_PUBLIC_KEY")
    secret = os.environ.get("LANGFUSE_SECRET_KEY")
    host = os.environ.get("LANGFUSE_HOST") or os.environ.get("LANGFUSE_BASE_URL")
    return (public, secret, host) if public and secret and host else None


@lru_cache(maxsize=4)
def _client(public: str, secret: str, host: str):
    try:
        from langfuse import Langfuse

        client = Langfuse(public_key=public, secret_key=secret, host=host, timeout=TIMEOUT_SECONDS)
        if client.auth_check():
            return client
        logger.warning("LangFuse rejected the keys; tracing is off until the app restarts.")
    except Exception as e:
        logger.warning("LangFuse is unavailable; tracing is off until the app restarts: %s", e)
    return None


def get_client():
    keys = _keys()
    return _client(*keys) if keys else None


def status() -> str:
    """"off" (no keys), "on", or "failed" (keys set but LangFuse didn't accept them)."""
    if not _keys():
        return "off"
    return "on" if get_client() else "failed"


def capture_content() -> bool:
    return os.environ.get("LANGFUSE_CAPTURE_CONTENT", "").strip().lower() in ("1", "true", "yes")


@lru_cache(maxsize=4)
def _token_name(token: str) -> str | None:
    try:
        from huggingface_hub import HfApi

        return HfApi().whoami(token=token)["auth"]["accessToken"]["displayName"]
    except Exception as e:
        logger.warning("Could not read the Hugging Face token's name: %s", type(e).__name__)
        return None


def user_id() -> str:
    """USER_NAME, else the Hugging Face token's name, else "unknown"."""
    name = (os.environ.get("USER_NAME") or "").strip()
    if name:
        return name
    token = os.environ.get("HF_TOKEN")
    return (_token_name(token) if token else None) or "unknown"


def prompt_version(system: str, tool: dict) -> str:
    return hashlib.sha256((system + json.dumps(tool, sort_keys=True)).encode()).hexdigest()[:8]


class Generation:
    """One model call attempt. Create it before the call and end() it after."""

    def __init__(self, run: Run, provider, tool: dict, system: str, user: str, attempt: int):
        self._open = []
        self._span = None
        self._client = get_client()
        if not self._client:
            return
        try:
            from langfuse import propagate_attributes

            effort = getattr(provider, "reasoning_effort", None)
            observation = self._client.start_as_current_observation(
                as_type="generation",
                name=tool["name"],
                trace_context={"trace_id": self._client.create_trace_id(seed=run.run_id)},
                model=provider.model,
                model_parameters={"reasoning_effort": effort} if effort else None,
                input={"system": system, "user": user} if capture_content() else None,
                metadata={"attempt": attempt, "prompt_chars": len(system) + len(user),
                          "prompt_version": prompt_version(system, tool)},
            )
            self._span = observation.__enter__()
            self._open.append(observation)
            attributes = propagate_attributes(
                user_id=user_id() if provider.name == "huggingface"
                else os.environ.get("USER_NAME") or "unknown",
                session_id=run.session_id,
                trace_name=f"{PROJECT}/{run.task}",
                tags=[f"project:{PROJECT}", f"task:{run.task}", f"family:{TASK_FAMILY}",
                      f"provider:{provider.name}"],
                metadata={"project": PROJECT, "task": run.task, "task_family": TASK_FAMILY},
            )
            attributes.__enter__()
            self._open.append(attributes)
        except Exception as e:
            logger.warning("LangFuse could not start a generation: %s", e)

    def end(self, output=None, usage: dict | None = None, finish_reason: str | None = None,
            error: str | None = None):
        if self._span is not None:
            try:
                content = capture_content()
                update = {"usage_details": usage,
                          "output": output if content else None}
                if finish_reason:
                    update["metadata"] = {"finish_reason": finish_reason}
                if isinstance(output, dict) and isinstance(output.get("fields"), list):
                    update.setdefault("metadata", {})["fields_returned"] = len(output["fields"])
                if error:
                    # Text after the first colon can echo the request, so drop it unless opted in.
                    update.update(level="ERROR",
                                  status_message=(error if content else error.split(":")[0])[:500])
                self._span.update(**update)
            except Exception as e:
                logger.warning("LangFuse could not update a generation: %s", e)
        while self._open:
            try:
                self._open.pop().__exit__(None, None, None)
            except Exception as e:
                logger.warning("LangFuse could not close a generation: %s", e)
        if self._client:
            try:
                self._client.flush()
            except Exception as e:
                logger.warning("LangFuse flush failed: %s", e)


def score_run(run: Run, **counts: int):
    """Attach quality counts to a finished run's trace."""
    client = get_client()
    if not client:
        return
    try:
        trace_id = client.create_trace_id(seed=run.run_id)
        for name, value in counts.items():
            client.create_score(trace_id=trace_id, name=name, value=float(value), data_type="NUMERIC")
        client.flush()
    except Exception as e:
        logger.warning("LangFuse could not record scores: %s", e)

"""Streamlit wrappers around utils.llm, shared by the AI pages."""
import uuid

import streamlit as st

from utils import tracing
from utils.llm import LLMError, generate_structured, get_provider

_CHECK_TOOL = {
    "name": "emit_check",
    "description": "Return one entry to confirm the connection works.",
    "input_schema": {
        "type": "object",
        "properties": {
            "fields": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"field_name": {"type": "string"}},
                    "required": ["field_name"],
                },
            }
        },
        "required": ["fields"],
    },
}


def _session_id() -> str:
    return st.session_state.setdefault("_trace_session", uuid.uuid4().hex)


def new_run(task: str) -> tracing.Run:
    return tracing.Run(task=task, session_id=_session_id())


def provider_status():
    """Show which provider and model will be called, with an on-demand check."""
    try:
        provider = get_provider()
    except LLMError as e:
        st.warning(str(e))
        return

    st.caption(f"Model calls use **{provider.name}** · `{provider.model}` and are billed to your key.")
    state = tracing.status()
    if state == "on":
        what = "prompts and replies" if tracing.capture_content() else "counts and metadata only"
        st.caption(f"Calls are recorded in LangFuse ({what}) as **{tracing.user_id()}**.")
    elif state == "failed":
        st.caption("LangFuse keys are set but LangFuse didn't accept them, so calls are not recorded.")
    if st.button("Check connection", help="Makes one small, billed model call."):
        try:
            with st.spinner("Checking…"):
                generate_structured("Call the tool.", "Return one entry with field_name 'ok'.",
                                    _CHECK_TOOL, provider=provider, attempts=1,
                                    run=new_run("connection_check"))
            st.success("Connection works.")
        except LLMError as e:
            st.error(str(e))


def run_batch(system: str, prompt: str, tool: dict, pending_keys: list[str],
              run: tracing.Run) -> list[dict]:
    """Return the model's fields for one batch.

    On failure, show the error, drop the pending run (so a rerun doesn't repeat
    a billed call) and stop the page.
    """
    try:
        return generate_structured(system, prompt, tool, run=run)["fields"]
    except LLMError as e:
        for key in pending_keys:
            st.session_state.pop(key, None)
        st.error(str(e))
        st.stop()

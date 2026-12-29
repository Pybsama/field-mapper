import json
import pandas as pd
import streamlit as st

from utils.profiler import profile_dataframe
from utils.llm_ui import new_run, provider_status, run_batch
from utils.tracing import score_run
from utils.output_classifier import classify_output

DICT_BATCH_SIZE = 8
from utils.prompt_builder import (
    DICTIONARY_SYSTEM,
    DICTIONARY_TOOL,
    build_dictionary_prompt,
    reconcile_fields,
)

from dotenv import load_dotenv
load_dotenv()

st.set_page_config(page_title="Data Dictionary — FieldMapper", layout="wide")
st.title("Data Dictionary")
provider_status()

if "df" not in st.session_state:
    st.warning("No dataset loaded. Go to the **Upload** page first.")
    st.stop()

df = st.session_state["df"]
filename = st.session_state["filename"]
stem = filename.rsplit(".", 1)[0]
dataset_context = st.session_state.get("dataset_context", "")

st.caption(f"Dataset: **{filename}** — {len(df):,} rows × {len(df.columns)} columns")

# --- one-batch-per-rerun pipeline -------------------------------------------
if st.session_state.get("_dict_pending"):
    profiles = st.session_state["_dict_profiles"]
    idx = st.session_state["_dict_idx"]
    batches = [profiles[i:i + DICT_BATCH_SIZE] for i in range(0, len(profiles), DICT_BATCH_SIZE)]

    if idx < len(batches):
        batch = batches[idx]
        with st.spinner(f"Generating dictionary… batch {idx+1}/{len(batches)}"):
            prompt = build_dictionary_prompt(batch, table_name=stem, dataset_context=dataset_context)
            print(f"[dict] batch {idx+1}/{len(batches)} — {len(prompt)} chars")
            fields = run_batch(
                DICTIONARY_SYSTEM, prompt, DICTIONARY_TOOL,
                ["_dict_pending", "_dict_idx", "_dict_results", "_dict_profiles"],
                run=st.session_state["_dict_run"],
            )
            st.session_state["_dict_results"].extend(fields)
            st.session_state["_dict_idx"] += 1
        st.rerun()
    else:
        fields = st.session_state.pop("_dict_results")
        st.session_state.pop("_dict_pending", None)
        st.session_state.pop("_dict_idx", None)
        type_by_field = {p["field_name"]: p["inferred_type"] for p in profiles}
        st.session_state.pop("_dict_profiles", None)

        missing, extra = reconcile_fields(profiles, fields)
        if missing:
            st.error(f"The model did not return {len(missing)} field(s): {', '.join(missing)}. Re-run.")
        if extra:
            st.warning(f"The model returned field(s) not in the dataset: {', '.join(extra)}.")

        for row in fields:
            row["inferred_type"] = type_by_field.get(row.get("field_name"), "")

        st.session_state["dictionary_flags"] = classify_output(fields, profiles)
        score_run(
            st.session_state.pop("_dict_run"),
            dropped_fields=len(missing), invented_fields=len(extra),
            flagged_fields=sum(f.flagged for f in st.session_state["dictionary_flags"].values()),
        )
        st.session_state["dictionary_result"] = fields
        st.rerun()

if st.button("Generate Dictionary", type="primary"):
    profiles = profile_dataframe(df)
    print(f"[dict] profiler done — {len(profiles)} fields")
    st.session_state["_dict_pending"] = True
    st.session_state["_dict_run"] = new_run("data_dictionary")
    st.session_state["_dict_idx"] = 0
    st.session_state["_dict_results"] = []
    st.session_state["_dict_profiles"] = profiles
    st.rerun()

if "dictionary_result" in st.session_state:
    result = st.session_state["dictionary_result"]
    result_flags = st.session_state.get("dictionary_flags", {})
    result_df = pd.DataFrame(result)

    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            "Download CSV",
            data=result_df.to_csv(index=False),
            file_name=f"{stem}_dictionary.csv",
            mime="text/csv",
        )
    with col2:
        st.download_button(
            "Download JSON",
            data=json.dumps(result, indent=2),
            file_name=f"{stem}_dictionary.json",
            mime="application/json",
        )

    st.divider()

    PROVENANCE_BADGE = {
        "source":   "🟢 source",
        "pipeline": "⚙️ pipeline",
        "unknown":  "❓ unknown",
    }
    CONFIDENCE_BADGE = {
        "high":   "",
        "medium": " · ⚠️ medium confidence",
        "low":    " · ⚠️ low confidence",
    }

    for row in result:
        flag = result_flags.get(row.get("field_name", ""))
        col_name, col_type = st.columns([3, 1])
        with col_name:
            if flag and flag.flagged:
                # Deliberately generic — the uploader may be the source of
                # the issue, so specifics stay server-side (see
                # utils/output_classifier.py logger.warning).
                st.markdown(
                    f"**{row.get('field_name', '')}** ⚠️",
                    help="Automated analysis has limited confidence in this field and it has been flagged for review.",
                )
            else:
                st.markdown(f"**{row.get('field_name', '')}**")
        with col_type:
            st.caption(row.get("inferred_type", ""))
        st.write(row.get("description", ""))
        prov = PROVENANCE_BADGE.get(row.get("provenance"), row.get("provenance", ""))
        conf = CONFIDENCE_BADGE.get(row.get("confidence"), "")
        st.caption(f"{prov}{conf}")
        st.divider()

    st.caption("AI-generated output. Human review recommended before use in production.")

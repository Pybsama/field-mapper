import streamlit as st
from pathlib import Path

st.set_page_config(page_title="FieldMapper", layout="wide")


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

st.title("FieldMapper")
st.caption("AI-powered field profiling and relationship discovery for city transportation datasets. ")


st.markdown(
    "City transportation data often arrives with cryptic column names, partial content, missing "
    "documentation, and no clear link to the datasets you already have. Upload a "
    "CSV or JSON file, and AI drafts a data dictionary, assesses each field, and "
    "suggests how your data fits together. You can spot problems and plan your "
    "joins before ingestion, with no database to set up."
)

SVG = Path(__file__).parent.parent / "assets" / "stages.svg"
st.image(str(SVG), width=680)


if st.button("Get started", type="primary"):
    st.switch_page("pages/0_Upload.py")
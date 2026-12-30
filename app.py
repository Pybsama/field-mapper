
import streamlit as st

pg = st.navigation([
    st.Page("pages/landing.py", title="FieldMapper", url_path="", default=True, icon=":material/data_table:"),
    st.Page("pages/0_Upload.py", title="Get Started"),
    st.Page("pages/1_Data_Dictionary.py"),
    st.Page("pages/2_Data_Assessment.py"),
    st.Page("pages/3_Relationship_Analysis.py"),
    st.Page("pages/4_Report.py"),
])
pg.run()
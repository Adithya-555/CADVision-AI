from pathlib import Path
import subprocess
import sys
import json

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs" / "final_results" / "TestCase2"
CSV_PATH = OUTPUT_DIR / "component_report.csv"
JSON_PATH = OUTPUT_DIR / "component_report.json"

st.set_page_config(
    page_title="CADVision AI",
    page_icon="🔍",
    layout="wide"
)

st.title("CADVision AI")
st.caption("AI-assisted CAD and real-world component inspection")

# Sidebar
st.sidebar.title("Inspection Controls")
st.sidebar.write("Test Case: TestCase2")

if st.sidebar.button("Run Inspection", type="primary", width="stretch"):
    with st.spinner("Running component registration and inspection..."):
        try:
            registration = subprocess.run(
                [sys.executable, str(ROOT / "register_testcase2.py")],
                cwd=ROOT,
                capture_output=True,
                text=True
            )

            if registration.returncode != 0:
                st.error("Registration failed.")
                st.code(registration.stderr)
                st.stop()

            pipeline = subprocess.run(
                [sys.executable, str(ROOT / "final_pipeline.py")],
                cwd=ROOT,
                capture_output=True,
                text=True
            )

            if pipeline.returncode != 0:
                st.error("Inspection pipeline failed.")
                st.code(pipeline.stderr)
                st.stop()

            st.success("Inspection completed successfully!")
            st.rerun()

        except Exception as error:
            st.error(f"Error running inspection: {error}")

# Load report
if not CSV_PATH.exists():
    st.warning("No inspection report found. Run the inspection from the sidebar.")
    st.stop()

try:
    df = pd.read_csv(CSV_PATH)
except Exception as error:
    st.error(f"Could not load component report: {error}")
    st.stop()

# Summary metrics
st.subheader("Inspection Summary")

total = len(df)
status_counts = df["status"].value_counts()

visually_aligned = int(status_counts.get("VISUALLY_ALIGNED", 0))
review_required = int(status_counts.get("REVIEW_REQUIRED", 0))
low_support = int(status_counts.get("LOW_MASK_SUPPORT", 0))
not_evaluable = int(status_counts.get("NOT_EVALUABLE_NO_MASK", 0))

c1, c2, c3, c4, c5 = st.columns(5)

c1.metric("Total Components", total)
c2.metric("Visually Aligned", visually_aligned)
c3.metric("Review Required", review_required)
c4.metric("Low Mask Support", low_support)
c5.metric("Not Evaluable", not_evaluable)

st.divider()

# Image comparison
st.subheader("Visual Inspection")

image_col1, image_col2 = st.columns(2)

with image_col1:
    image_path = OUTPUT_DIR / "real_annotated.jpg"
    if image_path.exists():
        st.image(str(image_path), caption="Real Image — Annotated", width="stretch")
    else:
        st.info("Real annotated image not found.")

with image_col2:
    image_path = OUTPUT_DIR / "cad_annotated.jpg"
    if image_path.exists():
        st.image(str(image_path), caption="CAD Image — Annotated", width="stretch")
    else:
        st.info("CAD annotated image not found.")

# Overlay comparison
with st.expander("View Registration Overlays"):
    overlay_col1, overlay_col2 = st.columns(2)

    with overlay_col1:
        path = OUTPUT_DIR / "real_overlay.jpg"
        if path.exists():
            st.image(str(path), caption="Real Image Overlay", width="stretch")

    with overlay_col2:
        path = OUTPUT_DIR / "cad_overlay.jpg"
        if path.exists():
            st.image(str(path), caption="CAD Image Overlay", width="stretch")

st.divider()

# Component report
st.subheader("Component Verification Report")

available_statuses = ["All"] + sorted(df["status"].dropna().unique().tolist())
selected_status = st.selectbox("Filter by inspection status", available_statuses)

filtered_df = df.copy()

if selected_status != "All":
    filtered_df = filtered_df[filtered_df["status"] == selected_status]

st.dataframe(filtered_df, width="stretch", hide_index=True)

st.caption(
    "Statuses are inspection signals. In particular, an absent candidate "
    "or low mask support should be reviewed before making a final decision."
)

# Status chart
st.subheader("Component Status Distribution")

chart_data = (
    df["status"]
    .value_counts()
    .rename_axis("Status")
    .reset_index(name="Components")
)

st.bar_chart(chart_data.set_index("Status"))

# Downloads
st.divider()
st.subheader("Download Inspection Reports")

download_col1, download_col2 = st.columns(2)

with download_col1:
    st.download_button(
        "Download CSV Report",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="cadvision_component_report.csv",
        mime="text/csv",
        width="stretch"
    )

with download_col2:
    if JSON_PATH.exists():
        json_data = JSON_PATH.read_bytes()
        st.download_button(
            "Download JSON Report",
            data=json_data,
            file_name="cadvision_component_report.json",
            mime="application/json",
            width="stretch"
        )

st.divider()
st.caption("CADVision AI | Component Presence Inspection")

import json
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from schema import CATEGORY, ID, NUMERIC
from scoring import score

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "artifacts/model.joblib"
METRICS = ROOT / "artifacts/metrics.json"
SAMPLE = ROOT / "data/sample_batch.csv"
@st.cache_resource
def load_model(path, version):
    return joblib.load(path)
@st.cache_data
def load_metrics(path, version):
    return json.loads(path.read_text())
@st.cache_data
def load_sample(path, version):
    return pd.read_csv(path, dtype={ID: "string"})
from schema import CAPACITY
st.set_page_config(page_title="PlatePlan", layout="wide")
st.title("PlatePlan")
st.caption("How much should the canteen cook?")
if not all(path.exists() for path in (MODEL, METRICS, SAMPLE)):
    st.error("Run generate_data.py and train_model.py before starting the app.")
    st.stop()
model = load_model(MODEL, MODEL.stat().st_mtime_ns)
metrics = load_metrics(METRICS, METRICS.stat().st_mtime_ns)
buffer = metrics["buffer"]
single, batch, evaluation = st.tabs(["Plan one lunch", "Batch plan", "Evaluation"])
with single:
    with st.form("lunch"):
        row = {ID: st.text_input("Service ID", "LUNCH-DEMO")}
        for column, (label, lo, hi, default) in NUMERIC.items():
            row[column] = st.number_input(label, lo, hi, default)
        for column, choices in CATEGORY.items():
            row[column] = st.selectbox(column.title(), choices)
        submitted = st.form_submit_button("Plan portions")
        if submitted:
            try:
                 result = score(pd.DataFrame([row]), model, buffer).iloc[0]
                 st.metric("Forecast demand", f"{result.forecast:.1f} portions")
                 st.metric("Cook", f"{result.cook_portions} portions")
                 st.caption(f"Buffer: {buffer} | Kitchen capacity: {CAPACITY}")
            except ValueError as exc:
                 st.error(str(exc))

with batch:
    st.write("Provide one row per weekday lunch service.")
    upload = st.file_uploader("Upload lunch plans CSV", type="csv")
    use_sample = st.checkbox("Score the built-in batch", value=True)
    if upload is not None or use_sample:
        try:
            frame = (pd.read_csv(upload, dtype={ID: "string"})
                                                  if upload is not None else
                                                  load_sample(SAMPLE, SAMPLE.stat().st_mtime_ns))
            plan = score(frame, model, buffer)
            st.dataframe(plan, hide_index=True)
            st.download_button("Download cooking plan", plan.to_csv(index=False),
                               "cooking_plan.csv", "text/csv")
        except (ValueError, UnicodeError) as exc:
            st.error(str(exc))
with evaluation:
    st.write(f"Selected model: {metrics['model']} | Buffer: {buffer} portions")
    st.metric("Holdout MAE", f"{metrics['test_mae']:.2f} portions")
    st.dataframe(pd.DataFrame({
        "Selected buffer": metrics["selected_policy"],"Zero buffer": metrics["zero_buffer"],
        }))
"""Recalculate model metrics from saved prediction files."""
import subprocess
from importlib.metadata import version

import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix

from data_access import ROOT, TICKERS, demo_predictions, load_predictions, metrics
from style import load_css

st.set_page_config(page_title="Model verification", layout="wide")
load_css()

ticker = st.sidebar.selectbox("Stock", TICKERS)
st.title("Model verification")

frames = load_predictions(ticker)
is_demo = not frames
if is_demo:
    frames = demo_predictions()
    st.warning("DEMO DATA: no saved predictions found. These random values are "
               "not research results.")

first = next(iter(frames.values()))
same = all(df[["date", "fold", "y_true"]].equals(first[["date", "fold", "y_true"]])
           for df in frames.values())
if not same:
    st.error("Models use different test dates, folds or labels, so they cannot be compared.")
    st.stop()

table = pd.DataFrame({name: metrics(df) for name, df in frames.items()}).T
st.subheader("Metrics recalculated from predictions")
st.dataframe(table.style.format("{:.3f}"))
st.caption(f"Always-UP baseline accuracy on the same days: {first.y_true.mean():.3f}.")

model = st.selectbox("Inspect model", list(frames))
df = frames[model]
left, right = st.columns(2)
with left:
    st.subheader("Confusion matrix")
    st.table(pd.DataFrame(confusion_matrix(df.y_true, df.y_pred, labels=[1, 0]),
                          index=["Actual UP", "Actual DOWN"],
                          columns=["Predicted UP", "Predicted DOWN"]))
with right:
    wrong = df[df.y_true != df.y_pred]
    st.subheader(f"Incorrect predictions ({len(wrong)})")
    st.dataframe(wrong[["date", "fold", "y_true", "p_up"]], hide_index=True)

st.subheader("Evaluation metadata")
try:
    commit = subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
except (OSError, subprocess.CalledProcessError):
    commit = "unknown"
st.write(f"Test period: {df.date.min():%d %b %Y} to {df.date.max():%d %b %Y}, "
         f"{len(df)} days, {df.fold.nunique()} folds")
st.write(f"Current code commit: {commit}. scikit-learn {version('scikit-learn')}, "
         f"pandas {version('pandas')}")
st.info("Not recorded yet: training date ranges, random seed and the commit that "
        "produced the predictions. This page does not verify leakage safety.")
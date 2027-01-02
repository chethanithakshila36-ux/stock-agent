"""Recalculate model metrics from saved prediction files."""
import subprocess
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix,
                             f1_score, matthews_corrcoef, precision_score,
                             recall_score, roc_auc_score)

from style import load_css

ROOT = Path(__file__).resolve().parents[2]
MODELS = {"naive": "Naive", "arima": "ARIMA", "rf": "Random Forest",
          "lstm": "LSTM", "gru": "GRU"}
COLUMNS = ["date", "fold", "y_true", "p_up", "y_pred"]

st.set_page_config(page_title="Model verification", layout="wide")
load_css()


def demo_predictions() -> dict:
    """Random made-up predictions. NOT research results."""
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2026-06-01", periods=120)
    y_true = rng.integers(0, 2, len(dates))
    frames = {}
    for name in ("Random Forest", "LSTM", "GRU"):
        p_up = np.clip(0.5 + rng.normal(0, 0.12, len(dates)), 0, 1)
        frames[name] = pd.DataFrame({
            "date": dates, "fold": np.arange(len(dates)) // 40, "y_true": y_true,
            "p_up": p_up, "y_pred": (p_up > 0.5).astype(int)})
    return frames


def load_predictions(ticker: str) -> dict:
    frames = {}
    for key, name in MODELS.items():
        path = ROOT / "outputs" / "predictions" / f"{key}_{ticker}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path, parse_dates=["date"])
        missing = set(COLUMNS) - set(df.columns)
        if missing or df.empty or df[COLUMNS].isna().any().any() or df.date.duplicated().any():
            st.error(f"{path.name} skipped: empty, missing values or columns, or duplicate dates.")
            continue
        frames[name] = df.sort_values("date").reset_index(drop=True)
    return frames


def metrics(df: pd.DataFrame) -> dict:
    y, pred, p = df.y_true, df.y_pred, df.p_up
    return {"Accuracy": accuracy_score(y, pred),
            "Precision": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred, zero_division=0),
            "F1": f1_score(y, pred, zero_division=0),
            "MCC": matthews_corrcoef(y, pred),
            "AUC": roc_auc_score(y, p) if y.nunique() == 2 else np.nan,
            "Brier": brier_score_loss(y, p)}


ticker = st.sidebar.selectbox("Stock", ["JKH", "COMB", "SAMP", "LIOC", "MELS"])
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
up_share = first.y_true.mean()
guess = "UP" if up_share >= 0.5 else "NOT UP"
st.caption(f"Best constant guess on the same days (chosen with hindsight): "
           f"always {guess}, accuracy {max(up_share, 1 - up_share):.3f}.")

model = st.selectbox("Inspect model", list(frames))
df = frames[model]
left, right = st.columns(2)
with left:
    st.subheader("Confusion matrix")
    st.table(pd.DataFrame(confusion_matrix(df.y_true, df.y_pred, labels=[1, 0]),
                        index=["Actual UP", "Actual NOT UP"],
                        columns=["Predicted UP", "Predicted NOT UP"]))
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

"""Load saved prediction files, demo data and metrics for the dashboard pages.

Rule: nothing here may call a Streamlit command when the file is imported,
so every page can import it safely.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             brier_score_loss, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score)

# This file is in app/, so parents[1] is the project folder (stock-agent).
ROOT = Path(__file__).resolve().parents[1]
TICKERS = ["JKH", "COMB", "SAMP", "LIOC", "MELS"]
MODELS = {"naive": "Naive", "arima": "ARIMA", "rf": "Random Forest",
          "lstm": "LSTM", "gru": "GRU"}
COLUMNS = ["date", "fold", "y_true", "p_up", "y_pred"]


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
    """Read outputs/predictions/{model}_{ticker}.csv files that exist and are valid."""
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
            "Balanced accuracy": balanced_accuracy_score(y, pred),
            "Precision": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred, zero_division=0),
            "F1": f1_score(y, pred, zero_division=0),
            "MCC": matthews_corrcoef(y, pred),
            "AUC": roc_auc_score(y, p) if y.nunique() == 2 else np.nan,
            "Brier": brier_score_loss(y, p)}


def baseline_metrics(df: pd.DataFrame) -> dict:
    """Metrics of two simple reference strategies on the same test days.

    Best constant guess: always predict the more common direction. It uses the
    test labels, so it is a hindsight reference that a model should beat.
    Persistence: predict that today's direction repeats yesterday's actual
    direction (known at time t). It needs one earlier day, so it has one row less.
    AUC and Brier need probabilities, so they are left empty for baselines.
    """
    y = df["y_true"].reset_index(drop=True)
    constant = pd.DataFrame({"y_true": y, "y_pred": int(y.mean() >= 0.5)})
    persistence = pd.DataFrame({"y_true": y.iloc[1:].reset_index(drop=True),
                                "y_pred": y.iloc[:-1].reset_index(drop=True)})
    out = {}
    for name, frame in {"Best constant guess": constant,
                        "Persistence (yesterday's direction)": persistence}.items():
        t, p = frame.y_true, frame.y_pred
        out[name] = {"Test days": len(frame),
                     "Accuracy": accuracy_score(t, p),
                     "Balanced accuracy": balanced_accuracy_score(t, p),
                     "Precision": precision_score(t, p, zero_division=0),
                     "Recall": recall_score(t, p, zero_division=0),
                     "F1": f1_score(t, p, zero_division=0),
                     "MCC": matthews_corrcoef(t, p),
                     "AUC": np.nan, "Brier": np.nan}
    return out
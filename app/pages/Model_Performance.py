"""Compare the models on the same test days, next to simple baselines."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data_access import (TICKERS, baseline_metrics, demo_predictions,
                         load_predictions, metrics)
from style import (BASELINE_COLOUR, MODEL_COLOURS, load_css, metric_card,
                   set_plotly_template)

st.set_page_config(page_title="Model performance", layout="wide")
load_css()
set_plotly_template()

ticker = st.sidebar.selectbox("Stock", TICKERS)
st.title("Model performance")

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

n_days = len(first)
models_table = pd.DataFrame({name: metrics(df) for name, df in frames.items()}).T
models_table.insert(0, "Test days", [len(df) for df in frames.values()])
table = pd.concat([models_table, pd.DataFrame(baseline_metrics(first)).T])
table["Accuracy minus constant guess"] = (
    table["Accuracy"] - table.loc["Best constant guess", "Accuracy"])

metric_names = ["Accuracy", "Balanced accuracy", "Precision", "Recall",
                "F1", "MCC", "AUC", "Brier"]
metric = st.sidebar.selectbox("Metric for the chart", metric_names)

# Best model for the chosen metric (Brier score: lower is better)
only_models = table.loc[list(frames), metric].dropna()
best = only_models.idxmin() if metric == "Brier" else only_models.idxmax()

c1, c2, c3 = st.columns(3)
with c1:
    metric_card("Test period", f"{first.date.min():%d %b %Y} to {first.date.max():%d %b %Y}")
with c2:
    metric_card("Test days / folds", f"{n_days} / {first.fold.nunique()}")
with c3:
    suffix = " (demo)" if is_demo else ""
    metric_card(f"Best model by {metric}{suffix}", f"{best}: {only_models[best]:.3f}")

margin = 1.96 * np.sqrt(0.25 / n_days) * 100
st.caption(f"With {n_days} test days, differences smaller than about "
           f"{margin:.1f} percentage points can happen by chance alone. "
           "Being best on one metric is not proof that a model is better.")

st.subheader("All metrics")
fmt = {c: "{:.3f}" for c in table.columns}
fmt["Test days"] = "{:.0f}"
fmt["Accuracy minus constant guess"] = "{:+.3f}"
st.dataframe(table.style.format(fmt, na_rep="n/a"))

st.subheader(f"{metric} by model")
chart = table[metric].dropna()
colours = [MODEL_COLOURS.get(name, BASELINE_COLOUR) for name in chart.index]
fig = go.Figure(go.Bar(x=list(chart.index), y=chart.values, marker_color=colours,
                       text=[f"{v:.3f}" for v in chart.values], textposition="outside"))
if metric in ("Accuracy", "Balanced accuracy", "AUC"):
    fig.add_hline(y=0.5, line_dash="dot", annotation_text="chance level (0.5)")
if metric not in ("MCC", "Brier"):
    fig.update_yaxes(range=[0, 1])
fig.update_layout(title=f"{metric} on the same {n_days} test days",
                  yaxis_title=metric, showlegend=False)
st.plotly_chart(fig)

st.subheader("Stability across folds")
by_fold = pd.DataFrame({
    name: df.assign(correct=(df.y_true == df.y_pred)).groupby("fold")["correct"].mean()
    for name, df in frames.items()})
by_fold.index.name = "Fold"
st.dataframe(by_fold.style.format("{:.3f}"))
st.caption("Accuracy inside each walk-forward fold. Large swings between folds "
           "mean a result is not stable.")

st.info("Not shown yet: coverage (needs agent decisions), significance tests "
        "(Member A) and regime-level results.")
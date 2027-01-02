"""Long-only backtest of saved predictions. Nothing is retrained here."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.extend([str(ROOT), str(ROOT / "app")])

from style import load_css, metric_card, set_plotly_template  # noqa: E402
from src.evaluation.backtest import COST_BPS, backtest, summary  # noqa: E402

MODELS = {"naive": "Naive", "majority": "Majority", "arima": "ARIMA",
          "rf": "Random Forest", "lstm": "LSTM", "gru": "GRU"}

st.set_page_config(page_title="Backtest and risk", layout="wide")
load_css()
set_plotly_template()


def read(path):
    return pd.read_csv(path) if path.exists() else None


with st.sidebar:
    ticker = st.selectbox("Stock", ["JKH", "COMB", "SAMP", "LIOC", "MELS"])
    horizon = st.selectbox("Horizon (trading days)", [1, 5, 10])
    cost_percent = st.slider("Cost per side (%)", 0.0, 2.0, COST_BPS / 100, 0.01)

st.title("Backtest and risk")
st.caption("Buy when the model says UP, otherwise hold cash. The position is "
           "reviewed once every horizon.")

prices = read(ROOT / "data" / "processed" / f"{ticker}_close.csv")
suffix = "" if horizon == 1 else f"_h{horizon}"
predictions = {}
for key, name in MODELS.items():
    table = read(ROOT / "outputs" / "predictions" / f"{key}_{ticker}{suffix}.csv")
    if table is not None and not table.empty:
        predictions[name] = table

if prices is None or not predictions:
    st.warning("No price file or no saved predictions for this choice yet.")
    st.stop()

model = st.selectbox("Model", list(predictions))
results = {name: backtest(table, prices, horizon, cost_percent * 100)
           for name, table in predictions.items()}
result, numbers = results[model], summary(results[model])


def percent(value):
    return f"{value:.1%}"


def ratio(value):
    return "n/a" if np.isnan(value) else f"{value:.2f}"


rows = [("Total return", percent, "total_return", "buyhold_return"),
        ("Sharpe ratio", ratio, "sharpe", "buyhold_sharpe"),
        ("Max drawdown", percent, "max_drawdown", "buyhold_max_drawdown")]
for column, (label, show, mine, hold) in zip(st.columns(3), rows):
    with column:
        metric_card(label, show(numbers[mine]))
        st.caption(f"Buy and hold: {show(numbers[hold])}")
st.write(f"Trades: {numbers['trades']}. Days invested: "
         f"{percent(numbers['days_invested'])}.")

dates = pd.to_datetime(result.date)
curves = {model: result.equity, "Buy and hold": result.buyhold_equity}

fig = go.Figure([go.Scatter(x=dates, y=values, name=name)
                 for name, values in curves.items()])
fig.update_layout(title="Value of Rs. 1 invested", yaxis_title="Rs.", height=420)
st.plotly_chart(fig, theme=None)

falls = go.Figure()
for name, values in curves.items():
    peak = np.maximum(values.cummax(), 1.0)
    falls.add_trace(go.Scatter(x=dates, y=values / peak - 1, name=name))
falls.update_layout(title="Drawdown from the highest value so far",
                    yaxis_tickformat=".0%", height=320)
st.plotly_chart(falls, theme=None)

st.subheader("All models for this stock and horizon")
comparison = {}
for name, table in results.items():
    s = summary(table)
    comparison[name] = {"Total return": percent(s["total_return"]),
                        "Sharpe": ratio(s["sharpe"]),
                        "Max drawdown": percent(s["max_drawdown"]),
                        "Trades": s["trades"],
                        "Days invested": percent(s["days_invested"])}
st.dataframe(pd.DataFrame(comparison).T)

st.info(f"Test period {result.date.iloc[0]} to {result.date.iloc[-1]}. "
        "Limits: trades happen at the same close that gives the signal, which "
        "is optimistic. No cost is charged for selling at the end, dividends "
        "are not counted and cash earns nothing.")

"""Overview page (skeleton). All values are demonstration data."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from style import (DECISION_COLOURS, colombo_now, load_css, market_status,
                   metric_card, set_plotly_template)

sys.path.append(str(Path(__file__).resolve().parents[1]))  # project root
from src.agent.decision import decide

st.set_page_config(page_title="CSE Direction Agent", layout="wide")
load_css()
set_plotly_template()


@st.cache_data
def demo_prices() -> pd.DataFrame:
    """Synthetic random walk. NOT real CSE prices."""
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2026-01-01", "2026-11-30")
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.012, len(dates))))
    return pd.DataFrame({"date": dates, "close": close})


with st.sidebar:
    ticker = st.selectbox("Stock", ["JKH", "COMB", "SAMP", "LIOC", "MELS"])
    horizon = st.selectbox("Horizon (trading days)", [1, 5, 10])
    st.subheader("Demo model outputs")
    st.caption("Made-up values to try the agent rules. No model is running.")
    demo_p_up = {
        "Random Forest": st.slider("Random Forest P(up)", 0.0, 1.0, 0.64, 0.01),
        "LSTM": st.slider("LSTM P(up)", 0.0, 1.0, 0.60, 0.01),
        "GRU": st.slider("GRU P(up)", 0.0, 1.0, 0.58, 0.01),
    }

now = colombo_now()
st.title("CSE stock direction dashboard")
st.caption(f"{now:%d %b %Y, %H:%M} Sri Lanka time. Market: {market_status(now)} "
           "(scheduled hours; holiday list incomplete)")
st.warning("DEMO DATA: these values are not real CSE prices or research results.")

prices = demo_prices()
# Fixed made-up validation losses, only for this demonstration
demo_loss = {"Random Forest": 0.680, "LSTM": 0.690, "GRU": 0.692}
result = decide(demo_p_up, demo_loss, baseline_loss=0.693)
decision = result.decision

col1, col2, col3 = st.columns(3)
with col1:
    metric_card(f"{ticker} last close (demo)", f"Rs. {prices.close.iloc[-1]:,.2f}")
with col2:
    metric_card(f"{horizon}-day decision (demo)", decision,
                DECISION_COLOURS[decision])
with col3:
    metric_card("Accuracy vs naive baseline", "Not evaluated yet")

chart_col, agent_col = st.columns([2, 1])
with chart_col:
    fig = go.Figure(go.Scatter(x=prices.date, y=prices.close, name="Close"))
    fig.update_layout(title="Closing price (demo)", xaxis_title="Date",
                      yaxis_title="Price (Rs.)", height=420)
    st.plotly_chart(fig, theme=None)
    st.caption("A synthetic series used only to test the layout.")

with agent_col:
    st.markdown(
        '<div class="card agent"><div class="card-label">AI Agent Co-Pilot (demo)</div>'
        f'<div class="card-value" style="color:{DECISION_COLOURS[decision]}">'
        f'{decision}</div>Status: demo inputs, no model connected<br>'
        f'Confidence: {result.confidence:.0%}<br>'
        f'Uncertainty (model disagreement): {result.uncertainty:.3f}<br>'
        f'Selected model: {result.selected_model}</div>', unsafe_allow_html=True)
    if result.abstain_reason:
        st.warning(result.abstain_reason)
    with st.expander("Reasoning trace", expanded=True):
        st.caption("DEMO: made-up model outputs and validation losses, not research results.")
        for number, step in enumerate(result.trace, start=1):
            st.write(f"{number}. {step}")

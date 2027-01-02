"""Buy-and-hold risk numbers and a smoke test of the page."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.evaluation.backtest import backtest, risk, summary

ROOT = Path(__file__).resolve().parents[1]


def test_risk_matches_hand_calculation():
    sharpe, drawdown = risk([1.1, 0.88, 0.99])
    r = np.array([0.1, -0.2, 0.125])
    assert sharpe == pytest.approx(r.mean() / r.std(ddof=1) * np.sqrt(240))
    assert drawdown == pytest.approx(-0.2)


def test_summary_reports_buy_and_hold_risk():
    prices = pd.DataFrame({"date": ["d1", "d2", "d3", "d4"],
                           "close": [100.0, 110.0, 88.0, 99.0]})
    preds = pd.DataFrame({"date": ["d1", "d2", "d3"], "decision": "UP"})
    numbers = summary(backtest(preds, prices, cost_bps=0))
    assert numbers["buyhold_max_drawdown"] == pytest.approx(-0.2)
    # Always invested with no cost is the same as buy and hold
    assert numbers["sharpe"] == pytest.approx(numbers["buyhold_sharpe"])


@pytest.mark.skipif(not (ROOT / "data/processed/JKH_close.csv").exists(),
                    reason="needs local price data")
def test_page_runs_and_cost_changes_result():
    from streamlit.testing.v1 import AppTest

    page = AppTest.from_file(str(ROOT / "app/pages/Backtest_and_Risk.py"),
                             default_timeout=60).run()
    assert not page.exception
    before = page.dataframe[0].value.copy()
    page.sidebar.slider[0].set_value(0.0).run()
    assert not page.exception
    assert not page.dataframe[0].value.equals(before)

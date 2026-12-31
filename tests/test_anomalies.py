import numpy as np
import pandas as pd

from src.diagnostics.anomalies import anomaly_table


def make_prices():
    returns = np.random.default_rng(42).normal(0, 0.01, 600)
    returns[400] = 0.20
    dates = pd.date_range("2020-01-01", periods=600).strftime("%Y-%m-%d")
    return pd.DataFrame({"date": dates, "close": 100 * np.exp(np.cumsum(returns))})


def test_big_jump_is_flagged():
    df = make_prices()
    table = anomaly_table(df).set_index("date")
    assert table.is_anomaly[df.date[400]]
    assert table.is_anomaly.mean() < 0.10


def test_future_prices_do_not_change_past_rows():
    df = make_prices()
    changed = df.copy()
    changed.loc[450:, "close"] *= np.linspace(1, 3, 150)
    before = anomaly_table(df)
    past = before.date < df.date[450]
    pd.testing.assert_frame_equal(before[past], anomaly_table(changed)[past])

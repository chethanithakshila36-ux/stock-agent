import numpy as np
import pandas as pd

from src.diagnostics.stationarity import rolling_stationarity


def make_prices(n=400):
    rng = np.random.default_rng(42)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    dates = pd.date_range("2020-01-01", periods=n).strftime("%Y-%m-%d")
    return pd.DataFrame({"date": dates, "close": close})


def test_random_returns_look_stationary():
    result = rolling_stationarity(make_prices())
    assert (result.adf_p < 0.05).all()


def test_future_prices_do_not_change_past_rows():
    df = make_prices()
    changed = df.copy()
    changed.loc[293:, "close"] *= 2
    before = rolling_stationarity(df)
    after = rolling_stationarity(changed)
    past = before.window_end <= df.date[292]
    pd.testing.assert_frame_equal(before[past], after[past])

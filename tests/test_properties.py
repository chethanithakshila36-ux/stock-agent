import numpy as np
import pandas as pd

from src.diagnostics.properties import arch_p, hurst, property_tables


def noise(n=2000):
    return np.random.default_rng(42).normal(0, 0.01, n)


def test_hurst_separates_random_trending_and_reverting():
    e = noise()
    assert 0.45 < hurst(e) < 0.55
    assert hurst(e[1:] + 0.8 * e[:-1]) > 0.55
    assert hurst(e[1:] - 0.8 * e[:-1]) < 0.45


def test_arch_detects_volatility_clusters():
    e = noise()
    clustered = e * np.tile(np.repeat([1, 5], 100), 10)
    assert arch_p(clustered) < 0.01


def test_future_prices_do_not_change_past_rows():
    close = 100 * np.exp(np.cumsum(noise(400)))
    dates = pd.date_range("2020-01-01", periods=400).strftime("%Y-%m-%d")
    df = pd.DataFrame({"date": dates, "close": close})
    changed = df.copy()
    changed.loc[293:, "close"] *= 2
    before, before_lags = property_tables(df)
    after, after_lags = property_tables(changed)
    past = before.window_end <= df.date[292]
    past_lags = before_lags.window_end <= df.date[292]
    pd.testing.assert_frame_equal(before[past], after[past])
    pd.testing.assert_frame_equal(before_lags[past_lags], after_lags[past_lags])

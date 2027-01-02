import numpy as np

from src.diagnostics.correlation import lag_table, seasonal_strength


def noise(n=1000):
    return np.random.default_rng(42).normal(0, 0.01, n)


def test_weekly_pattern_raises_seasonal_strength():
    weekly = np.tile([0.03, 0, 0, 0, -0.03], 200)
    assert seasonal_strength(noise() + weekly) > 0.6
    assert seasonal_strength(noise()) < 0.4


def test_lag_one_dependence_is_found():
    e = noise()
    table = lag_table(e[1:] + 0.8 * e[:-1])
    assert table.lag.tolist() == list(range(1, 21))
    assert table.significant.iloc[0] and table.acf.iloc[0] > 0.3

"""ARIMA baseline tests. Synthetic prices only."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from src.evaluation.arima import Arima
from src.evaluation.runner import run_walk_forward

WINDOWS = {"train": 100, "val": 30, "test": 20, "step": 20}


def make_close(phi=0.5, n=220):
    """Prices whose returns follow AR(1), so there is a signal to find."""
    rng = np.random.default_rng(42)
    r = np.zeros(n)
    for i in range(1, n):
        r[i] = phi * r[i - 1] + rng.normal(0, 0.01)
    dates = pd.date_range("2020-01-01", periods=n).strftime("%Y-%m-%d")
    return pd.Series(100 * np.exp(np.cumsum(r)), index=dates)


def run(close, horizon):
    cache = {}
    return run_walk_forward(
        close, lambda: Arima(close, horizon, cache), horizon, WINDOWS)


@pytest.mark.parametrize("horizon", [1, 5])
def test_forecast_matches_statsmodels(horizon):
    close = make_close()
    model = Arima(close, horizon)
    train = close.iloc[20:120]
    model.fit(train, None, None, None)
    day = close.index[150]
    p_up = model.predict_proba(close.loc[[day]])[0]
    history = model.returns.loc[model.start:day].to_numpy()
    mean = model.result.apply(history).forecast(horizon).sum()
    # The sign and size of the forecast must agree with statsmodels
    assert (p_up > 0.5) == (mean > 0)
    if horizon == 1:
        var = model.result.apply(history).get_forecast(1).var_pred_mean[0]
        assert p_up == pytest.approx(norm.cdf(mean / np.sqrt(var)), abs=1e-6)


# Both directions, so that a one-day leak cannot hide
@pytest.mark.parametrize("factor", [0.5, 2])
def test_future_prices_do_not_change_past_predictions(factor):
    close = make_close()
    table = run(close, 1)
    cut = table.date[30]
    changed = close.copy()
    changed.loc[cut:] *= factor
    again = run(changed, 1)
    pd.testing.assert_series_equal(table.p_up[table.date < cut],
                                   again.p_up[again.date < cut])


def test_finds_a_real_signal():
    table = run(make_close(), 1)
    assert table.p_up.between(0, 1).all()
    assert (table.y_pred == table.y_true).mean() > 0.55

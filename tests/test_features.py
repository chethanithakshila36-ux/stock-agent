"""Leakage and label tests for the features. Uses synthetic prices."""
import numpy as np
import pandas as pd
import pytest

from src.models.features import build_features, make_features


@pytest.fixture
def close():
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2025-01-01", periods=100)
    return pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 100))), index=dates)


def test_future_prices_do_not_change_past_features(close):
    changed = close.copy()
    changed.iloc[60:] *= 3
    cut = close.index[59]
    pd.testing.assert_frame_equal(
        make_features(close).loc[:cut], make_features(changed).loc[:cut])


@pytest.mark.parametrize("horizon", [1, 5, 10])
def test_labels_match_future_direction(close, horizon):
    X, y = build_features(close, horizon)
    assert X.index.equals(y.index)
    assert y.index[-1] == close.index[-1 - horizon]
    for day in y.index:
        i = close.index.get_loc(day)
        assert y[day] == int(close.iloc[i + horizon] > close.iloc[i])


def test_unsorted_dates_are_rejected(close):
    with pytest.raises(ValueError):
        make_features(close.iloc[::-1])

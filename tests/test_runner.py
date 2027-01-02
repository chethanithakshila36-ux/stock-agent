"""Walk-forward runner and baseline tests. Synthetic prices only."""
import numpy as np
import pandas as pd
import pytest

from src.evaluation.baselines import MajorityClass, Naive
from src.evaluation.runner import run_walk_forward, save_metrics
from src.models.features import build_features

WINDOWS = {"train": 100, "val": 30, "test": 20, "step": 20}


def make_close():
    rng = np.random.default_rng(42)
    dates = pd.date_range("2020-01-01", periods=300).strftime("%Y-%m-%d")
    return pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 300))), index=dates)


def factories(close, horizon):
    return {"majority": MajorityClass, "naive": lambda: Naive(close, horizon)}


@pytest.mark.parametrize("horizon", [1, 5, 10])
def test_labels_and_test_days(horizon):
    close = make_close()
    table = run_walk_forward(close, MajorityClass, horizon, WINDOWS)
    assert table.date.is_unique
    for row in table.itertuples():
        i = close.index.get_loc(row.date)
        assert row.y_true == int(close.iloc[i + horizon] > close.iloc[i])


def test_baselines_match_hand_calculation():
    close = make_close()
    _, y = build_features(close, 1)
    majority = run_walk_forward(close, MajorityClass, 1, WINDOWS)
    assert majority.p_up[0] == pytest.approx(y.iloc[:100].mean())
    naive = run_walk_forward(close, lambda: Naive(close, 5), 5, WINDOWS)
    i = close.index.get_loc(naive.date[0])
    assert naive.y_pred[0] == int(close.iloc[i] > close.iloc[i - 5])


# Both directions: a one-day leak shows up when the next day's move flips
@pytest.mark.parametrize("factor", [0.5, 2])
@pytest.mark.parametrize("name", ["majority", "naive"])
def test_future_prices_do_not_change_past_predictions(name, factor):
    close = make_close()
    table = run_walk_forward(close, factories(close, 1)[name], 1, WINDOWS)
    cut = table.date[50]
    changed = close.copy()
    changed.loc[cut:] *= factor
    again = run_walk_forward(changed, factories(changed, 1)[name], 1, WINDOWS)
    pd.testing.assert_series_equal(table.p_up[table.date < cut],
                                   again.p_up[again.date < cut])


def test_metrics_rows_are_replaced_not_repeated(tmp_path):
    path = tmp_path / "metrics.csv"
    row = {"model": "naive", "ticker": "JKH", "horizon": 1, "accuracy": 0.5}
    save_metrics([row], path)
    save_metrics([{**row, "accuracy": 0.6}], path)
    assert pd.read_csv(path).accuracy.tolist() == [0.6]

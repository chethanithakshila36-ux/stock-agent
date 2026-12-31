import numpy as np
import pandas as pd

from src.diagnostics.regimes import regime_labels


def make_prices():
    rng = np.random.default_rng(42)
    size = np.tile(np.repeat([0.005, 0.03], 100), 4)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 1, 800) * size))
    dates = pd.date_range("2020-01-01", periods=800).strftime("%Y-%m-%d")
    return pd.DataFrame({"date": dates, "close": close})


def test_volatile_days_have_bigger_moves():
    df = make_prices()
    moves = np.log(df.close).diff().abs()
    merged = df.assign(move=moves).merge(regime_labels(df), on="date")
    means = merged.groupby("regime").move.mean()
    assert means["volatile"] > 2 * means["calm"]


def test_future_prices_do_not_change_past_labels():
    df = make_prices()
    changed = df.copy()
    changed.loc[600:, "close"] *= np.linspace(1, 3, 200)
    before = regime_labels(df)
    after = regime_labels(changed)
    past = before.date < df.date[600]
    pd.testing.assert_frame_equal(before[past], after[past])

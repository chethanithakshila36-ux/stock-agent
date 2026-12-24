"""Leakage-safe features built from the closing price only."""
import numpy as np
import pandas as pd


def make_features(close: pd.Series) -> pd.DataFrame:
    """Features for each day t, using prices up to and including day t."""
    if not (close.index.is_monotonic_increasing and close.index.is_unique):
        raise ValueError("Dates must be sorted ascending with no duplicates.")
    if close.isna().any() or (close <= 0).any():
        raise ValueError("Close prices must be positive with no missing values.")

    returns = np.log(close / close.shift(1))
    X = pd.DataFrame(index=close.index)
    X["ret_0"] = returns
    for lag in range(1, 5):
        X[f"ret_lag_{lag}"] = returns.shift(lag)
    for window in (5, 20):
        X[f"ret_mean_{window}"] = returns.rolling(window).mean()
        X[f"volatility_{window}"] = returns.rolling(window).std()
    X["price_vs_ma_10"] = close / close.rolling(10).mean() - 1
    return X.dropna()  # the first 20 days do not have enough history


def build_features(close: pd.Series, horizon: int = 1):
    """Return X, y where y = 1 if close(t + horizon) > close(t).

    The last `horizon` days are dropped because their outcome is unknown.
    """
    if horizon < 1:
        raise ValueError("horizon must be 1 or more.")
    X = make_features(close)
    future = close.shift(-horizon)
    known = future.loc[X.index].notna()
    X = X[known]
    y = (future.loc[X.index] > close.loc[X.index]).astype(int).rename("y")
    return X, y

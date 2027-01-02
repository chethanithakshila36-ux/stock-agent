"""Seasonal strength (STL) and autocorrelation (ACF, PACF) of returns."""
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf, pacf


def seasonal_strength(returns, period=5):
    """0 means no weekly pattern, 1 means a very strong one."""
    parts = STL(returns, period=period).fit()
    total = np.var(parts.seasonal + parts.resid)
    return max(0.0, 1 - np.var(parts.resid) / total)


def lag_table(returns, nlags=20):
    """ACF and PACF for lags 1..nlags, with an approximate 95% limit."""
    limit = 1.96 / np.sqrt(len(returns))
    a = acf(returns, nlags=nlags, fft=True)[1:]
    p = pacf(returns, nlags=nlags)[1:]
    return pd.DataFrame({"lag": range(1, nlags + 1), "acf": a, "pacf": p,
                         "significant": np.abs(a) > limit})

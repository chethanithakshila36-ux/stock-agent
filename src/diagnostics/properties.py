"""Build the rolling property table: stationarity, Hurst and ARCH."""
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import het_arch

from src.diagnostics.stationarity import TICKERS, rolling_stationarity


def hurst(returns, max_lag=20):
    """Slope of log(std of k-day return sums) against log(k).

    About 0.5 is a random walk, above 0.5 trending, below 0.5 mean reverting.
    """
    path = np.cumsum(returns)
    lags = np.arange(1, max_lag + 1)
    spread = [np.std(path[lag:] - path[:-lag]) for lag in lags]
    return np.polyfit(np.log(lags), np.log(spread), 1)[0]


def arch_p(returns, nlags=5):
    """p-value of Engle's test. Below 0.05 means volatility clusters."""
    return het_arch(returns - returns.mean(), nlags=nlags,
                    result_object=False)[1]


def property_table(df, window=250, step=21):
    """One row per window. Each window uses only returns up to window_end."""
    table = rolling_stationarity(df, window, step)
    returns = np.log(df["close"]).diff().iloc[1:].to_numpy()
    ends = range(window, len(returns) + 1, step)
    table["hurst"] = [hurst(returns[end - window:end]) for end in ends]
    table["arch_p"] = [arch_p(returns[end - window:end]) for end in ends]
    return table


if __name__ == "__main__":
    out = Path("outputs/properties")
    out.mkdir(parents=True, exist_ok=True)
    for ticker in TICKERS:
        data = pd.read_csv(f"data/processed/{ticker}_close.csv")
        table = property_table(data)
        table.to_csv(out / f"{ticker}.csv", index=False)
        print(f"{ticker}: mean Hurst {table.hurst.mean():.2f}, "
              f"ARCH effect {(table.arch_p < 0.05).mean():.0%}")

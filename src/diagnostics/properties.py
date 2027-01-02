"""Build the rolling property tables for every stock."""
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import het_arch

from src.diagnostics.correlation import lag_table, seasonal_strength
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


def property_tables(df, window=250, step=21):
    """Return (properties, lags). Each window uses only data up to window_end."""
    table = rolling_stationarity(df, window, step)
    returns = np.log(df["close"]).diff().iloc[1:].to_numpy()
    ends = range(window, len(returns) + 1, step)
    parts = [returns[end - window:end] for end in ends]
    lags = [lag_table(part) for part in parts]
    table["hurst"] = [hurst(part) for part in parts]
    table["seasonal_strength"] = [seasonal_strength(part) for part in parts]
    table["acf_lag1"] = [t.acf.iloc[0] for t in lags]
    table["arch_p"] = [arch_p(part) for part in parts]
    for t, day in zip(lags, table.window_end):
        t.insert(0, "window_end", day)
    return table, pd.concat(lags, ignore_index=True)


if __name__ == "__main__":
    out = Path("outputs/properties")
    out.mkdir(parents=True, exist_ok=True)
    for ticker in TICKERS:
        data = pd.read_csv(f"data/processed/{ticker}_close.csv")
        table, lags = property_tables(data)
        regimes = Path(f"outputs/regimes/{ticker}.csv")
        if regimes.exists():  # keep the column that regimes.py adds
            labels = pd.read_csv(regimes).set_index("date").regime
            table["regime"] = table.window_end.map(labels)
        table.to_csv(out / f"{ticker}.csv", index=False)
        lags.to_csv(out / f"{ticker}_acf.csv", index=False)
        print(f"{ticker}: seasonal {table.seasonal_strength.mean():.2f}, "
              f"lag-1 ACF {table.acf_lag1.mean():.2f}, "
              f"lag 1 significant {lags[lags.lag == 1].significant.mean():.0%}")

"""Rolling ADF and KPSS tests on daily log returns."""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.stattools import adfuller, kpss

TICKERS = ["JKH", "COMB", "SAMP", "LIOC", "MELS"]


def rolling_stationarity(df, window=250, step=21):
    """One row per window. Each window uses only returns up to window_end."""
    returns = np.log(df["close"]).diff().iloc[1:]
    dates = df["date"].iloc[1:]
    rows = []
    for end in range(window, len(returns) + 1, step):
        part = returns.iloc[end - window:end].to_numpy()
        with warnings.catch_warnings():
            # KPSS p-values are capped to the range 0.01 to 0.10
            warnings.simplefilter("ignore", InterpolationWarning)
            kpss_p = kpss(part, regression="c", nlags="auto",
                          result_object=False)[1]
        rows.append({"window_end": dates.iloc[end - 1],
                     "adf_p": adfuller(part, autolag="AIC",
                                       result_object=False)[1],
                     "kpss_p": kpss_p})
    return pd.DataFrame(rows, columns=["window_end", "adf_p", "kpss_p"])


if __name__ == "__main__":
    out = Path("outputs/properties")
    out.mkdir(parents=True, exist_ok=True)
    for ticker in TICKERS:
        data = pd.read_csv(f"data/processed/{ticker}_close.csv")
        result = rolling_stationarity(data)
        result.to_csv(out / f"{ticker}.csv", index=False)
        print(f"{ticker}: {len(result)} windows, "
              f"ADF stationary {(result.adf_p < 0.05).mean():.0%}, "
              f"KPSS stationary {(result.kpss_p > 0.05).mean():.0%}")

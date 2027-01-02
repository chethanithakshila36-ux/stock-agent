"""ARIMA baseline: ARMA on daily log returns, i.e. ARIMA(p,1,q) on log price.

In every fold the order and parameters come from the training window only.
For a test day t the model sees returns up to day t, never later.

Run with: python -m src.evaluation.arima
"""
import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.arima_process import arma2ma

from src.evaluation.metrics import compute_metrics
from src.evaluation.runner import (HORIZONS, TICKERS, run_walk_forward,
                                   save_metrics, save_predictions)

ORDERS = [(p, 0, q) for p in range(3) for q in range(3)]


class Arima:
    """P(up) = P(sum of the next `horizon` log returns > 0), assumed normal."""

    def __init__(self, close, horizon=1, cache=None):
        self.returns = np.log(close / close.shift(1))
        self.horizon = horizon
        # One cache per stock: horizons share training windows, so share fits
        self.cache = {} if cache is None else cache

    def fit(self, X_tr, y_tr, X_val, y_val):
        self.start = X_tr.index[0]
        key = (self.start, X_tr.index[-1])
        if key not in self.cache:
            train = self.returns.loc[self.start:X_tr.index[-1]].to_numpy()
            fits = []
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for order in ORDERS:
                    fit = ARIMA(train, order=order, trend="c").fit()
                    if np.isfinite(fit.aic):
                        fits.append(fit)
            self.cache[key] = min(fits, key=lambda f: f.aic)
        self.result = self.cache[key]
        return self

    def predict_proba(self, X) -> np.ndarray:
        series = self.returns.loc[self.start:X.index[-1]]
        applied = self.result.apply(series.to_numpy())  # same parameters
        # filtered state at t uses returns up to t only (not smoothed)
        states = applied.filter_results.filtered_state
        states = states[:, series.index.get_indexer(X.index)]
        model = applied.model
        model.update(applied.params)
        design = model["design"]
        transition = model["transition"]
        mu = float(np.ravel(model["obs_intercept"])[0])

        total, step = np.full(len(X), mu * self.horizon), states
        for _ in range(self.horizon):
            step = transition @ step
            total = total + (design @ step).ravel()

        psi = arma2ma(applied.polynomial_ar, applied.polynomial_ma,
                      lags=self.horizon)
        sigma2 = applied.params[list(model.param_names).index("sigma2")]
        std = np.sqrt(sigma2 * np.sum(np.cumsum(psi) ** 2))
        return norm.cdf(total / std)


if __name__ == "__main__":
    rows = []
    for ticker in TICKERS:
        print(f"Fitting {ticker} ...", flush=True)
        data = pd.read_csv(f"data/processed/{ticker}_close.csv")
        close = data.set_index("date")["close"]
        cache = {}
        for horizon in HORIZONS:
            table = run_walk_forward(
                close, lambda: Arima(close, horizon, cache), horizon)
            save_predictions(table, "arima", ticker, horizon)
            rows.append({"model": "arima", "ticker": ticker, "horizon": horizon,
                         **compute_metrics(table.y_true, table.p_up,
                                           table.y_pred)})
    save_metrics(rows)
    shown = pd.DataFrame(rows)
    shown = shown[shown.horizon == 1]
    print(shown[["model", "ticker", "accuracy", "balanced_accuracy", "mcc",
                 "n_obs"]].round(3).to_string(index=False))

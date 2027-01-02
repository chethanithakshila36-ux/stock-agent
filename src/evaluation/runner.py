"""Run a model through the walk-forward windows and save its predictions.

Every model must use the same windows, so that all are tested on the same days.
A model needs fit(X_tr, y_tr, X_val, y_val) and predict_proba(X).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.baselines import MajorityClass, Naive
from src.evaluation.metrics import compute_metrics
from src.evaluation.splitter import walk_forward_splits
from src.models.features import build_features

TICKERS = ["JKH", "COMB", "SAMP", "LIOC", "MELS"]
HORIZONS = (1, 5, 10)
WINDOWS = {"train": 500, "val": 120, "test": 60, "step": 60}  # trading days


def run_walk_forward(close, make_model, horizon=1, windows=WINDOWS):
    """Return one row per test day. make_model() gives a new, unfitted model."""
    X, y = build_features(close, horizon)
    folds = []
    splits = walk_forward_splits(X, gap=horizon, **windows)
    for fold, (train, val, test) in enumerate(splits):
        model = make_model().fit(X.iloc[train], y.iloc[train],
                                 X.iloc[val], y.iloc[val])
        p_up = np.asarray(model.predict_proba(X.iloc[test]), dtype=float)
        folds.append(pd.DataFrame({
            "date": X.index[test], "fold": fold,
            "y_true": y.iloc[test].to_numpy(), "p_up": p_up,
            "y_pred": (p_up > 0.5).astype(int),
            "decision": np.where(p_up > 0.5, "UP", "NOT UP"),
            "confidence": np.maximum(p_up, 1 - p_up), "abstain_reason": ""}))
    if not folds:
        raise ValueError("Not enough rows for even one fold.")
    return pd.concat(folds, ignore_index=True)


def save_predictions(table, model, ticker, horizon):
    """Horizon 1 uses the agreed file name; longer horizons add _h5 or _h10."""
    suffix = "" if horizon == 1 else f"_h{horizon}"
    path = Path("outputs/predictions") / f"{model}_{ticker}{suffix}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)


def save_metrics(rows, path="outputs/tables/metrics.csv"):
    """Add or replace rows of the shared metrics table."""
    path, new = Path(path), pd.DataFrame(rows)
    if path.exists():
        new = pd.concat([pd.read_csv(path), new], ignore_index=True)
    new = new.drop_duplicates(["model", "ticker", "horizon"], keep="last")
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(path, index=False)


if __name__ == "__main__":
    rows = []
    for ticker in TICKERS:
        data = pd.read_csv(f"data/processed/{ticker}_close.csv")
        close = data.set_index("date")["close"]
        for horizon in HORIZONS:
            models = {"majority": MajorityClass,
                      "naive": lambda: Naive(close, horizon)}
            for name, make_model in models.items():
                table = run_walk_forward(close, make_model, horizon)
                save_predictions(table, name, ticker, horizon)
                rows.append({"model": name, "ticker": ticker, "horizon": horizon,
                             **compute_metrics(table.y_true, table.p_up,
                                               table.y_pred)})
    save_metrics(rows)
    shown = pd.DataFrame(rows)
    shown = shown[shown.horizon == 1]
    print(shown[["model", "ticker", "accuracy", "balanced_accuracy", "mcc",
                 "n_obs"]].round(3).to_string(index=False))

"""Random Forest through the shared walk-forward runner."""
import pandas as pd

from src.evaluation.metrics import compute_metrics
from src.evaluation.runner import (run_walk_forward, save_metrics,
                                   save_predictions)
from src.models.random_forest import RandomForestModel

TICKERS = ["JKH"]
HORIZONS = (1,)

if __name__ == "__main__":
    rows = []
    for ticker in TICKERS:
        data = pd.read_csv(f"data/processed/{ticker}_close.csv")
        close = data.set_index("date")["close"]
        for horizon in HORIZONS:
            table = run_walk_forward(close, RandomForestModel, horizon)
            save_predictions(table, "random_forest", ticker, horizon)
            rows.append({"model": "random_forest", "ticker": ticker,
                         "horizon": horizon,
                         **compute_metrics(table.y_true, table.p_up,
                                           table.y_pred)})
    save_metrics(rows)
    print(pd.DataFrame(rows)[["model", "ticker", "horizon", "accuracy",
                              "balanced_accuracy", "mcc", "n_obs"]]
          .to_string(index=False))
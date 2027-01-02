"""LSTM and GRU through the shared walk-forward runner."""
import pandas as pd

from src.evaluation.metrics import compute_metrics
from src.evaluation.runner import (run_walk_forward, save_metrics,
                                   save_predictions)
from src.models.sequence import SequenceModel

TICKERS = ["JKH"]
HORIZONS = (1,)
CELLS = ("lstm", "gru")

if __name__ == "__main__":
    rows = []
    for ticker in TICKERS:
        data = pd.read_csv(f"data/processed/{ticker}_close.csv")
        close = data.set_index("date")["close"]
        for horizon in HORIZONS:
            for cell in CELLS:
                table = run_walk_forward(
                    close, lambda: SequenceModel(cell), horizon)
                save_predictions(table, cell, ticker, horizon)
                rows.append({"model": cell, "ticker": ticker,
                             "horizon": horizon,
                             **compute_metrics(table.y_true, table.p_up,
                                               table.y_pred)})
    save_metrics(rows)
    print(pd.DataFrame(rows)[["model", "ticker", "horizon", "accuracy",
                              "balanced_accuracy", "mcc", "n_obs"]]
          .to_string(index=False))
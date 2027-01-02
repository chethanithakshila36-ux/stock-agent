"""Flag unusual days with an Isolation Forest, using past data only."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from src.diagnostics.stationarity import TICKERS


def anomaly_table(df, min_train=250, refit=63, window=20):
    """Return date, anomaly_score (above 0 is unusual) and is_anomaly."""
    returns = np.log(df["close"]).diff()
    # Size of today's move compared with the volatility of the days before it
    usual = returns.shift(1).rolling(window).std()
    features = pd.DataFrame({
        "date": df["date"],
        "return": returns,
        "relative": returns / (usual + 0.001),
    }).dropna().reset_index(drop=True)
    x = features[["return", "relative"]].to_numpy()
    blocks = []
    for start in range(min_train, len(x), refit):
        model = IsolationForest(n_estimators=200, contamination=0.02,
                                random_state=42).fit(x[:start])
        block = features[["date"]].iloc[start:start + refit].copy()
        score = -model.decision_function(x[start:start + refit])
        block["anomaly_score"] = score
        block["is_anomaly"] = score > 0
        blocks.append(block)
    return pd.concat(blocks, ignore_index=True)


if __name__ == "__main__":
    out = Path("outputs/anomalies")
    out.mkdir(parents=True, exist_ok=True)
    for ticker in TICKERS:
        data = pd.read_csv(f"data/processed/{ticker}_close.csv")
        table = anomaly_table(data)
        table.to_csv(out / f"{ticker}.csv", index=False)
        print(f"{ticker}: {len(table)} days, "
              f"{table.is_anomaly.sum()} anomalies "
              f"({table.is_anomaly.mean():.1%})")

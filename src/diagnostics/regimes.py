"""Label each day calm or volatile with K-Means, using past data only."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from src.diagnostics.stationarity import TICKERS


def regime_labels(df, min_train=250, refit=63, window=20):
    """Return date and regime. The model for a block is fitted on earlier days."""
    returns = np.log(df["close"]).diff()
    features = pd.DataFrame({
        "date": df["date"],
        "volatility": returns.rolling(window).std(),
        "mean_return": returns.rolling(window).mean(),
    }).dropna().reset_index(drop=True)
    x = features[["volatility", "mean_return"]].to_numpy()
    blocks = []
    for start in range(min_train, len(x), refit):
        scaler = StandardScaler().fit(x[:start])
        model = KMeans(n_clusters=2, n_init=10, random_state=42)
        model.fit(scaler.transform(x[:start]))
        calm = np.argmin(model.cluster_centers_[:, 0])
        found = model.predict(scaler.transform(x[start:start + refit]))
        block = features[["date"]].iloc[start:start + refit].copy()
        block["regime"] = np.where(found == calm, "calm", "volatile")
        blocks.append(block)
    return pd.concat(blocks, ignore_index=True)


if __name__ == "__main__":
    out = Path("outputs/regimes")
    out.mkdir(parents=True, exist_ok=True)
    for ticker in TICKERS:
        data = pd.read_csv(f"data/processed/{ticker}_close.csv")
        labels = regime_labels(data)
        labels.to_csv(out / f"{ticker}.csv", index=False)
        path = Path(f"outputs/properties/{ticker}.csv")
        table = pd.read_csv(path)
        table["regime"] = table.window_end.map(labels.set_index("date").regime)
        table.to_csv(path, index=False)
        print(f"{ticker}: {len(labels)} days, "
              f"volatile {(labels.regime == 'volatile').mean():.0%}")

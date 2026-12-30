"""Data quality counts for each stock."""
import numpy as np
import pandas as pd

from src.data.clean import END

TICKERS = ["JKH", "COMB", "SAMP", "LIOC", "MELS"]


def quality(closes, raw):
    d = pd.to_datetime(closes["date"])
    days = d.values.astype("datetime64[D]")
    missing = np.busday_count(days[:-1], days[1:]) - 1  # weekdays between two rows
    window = pd.to_datetime(raw["Date"].str[:10]).between(d.iloc[0], END)
    unchanged = int((closes["close"].diff() == 0).sum())
    return {
        "first_date": str(days[0]),
        "rows": len(closes),
        "unchanged": unchanged,
        "unchanged_pct": round(100 * unchanged / (len(closes) - 1), 1),
        "zero_volume": int((window & (raw["Volume"] == 0)).sum()),
        "gaps_over_5": int((missing > 5).sum()),
        "longest_gap": int(missing.max()),
    }


if __name__ == "__main__":
    rows = []
    for t in TICKERS:
        closes = pd.read_csv(f"data/processed/{t}_close.csv")
        raw = pd.read_csv(f"data/raw/{t}_yahoo.csv")
        rows.append({"ticker": t, **quality(closes, raw)})
    table = pd.DataFrame(rows)
    table.to_csv("outputs/tables/data_quality.csv", index=False)
    print(table.to_string(index=False))

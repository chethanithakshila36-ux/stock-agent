"""Clean raw prices into data/processed/{ticker}_close.csv (date, close)."""
import sys

import pandas as pd

START, END = "2015-01-01", "2025-12-31"
# (first trading day at the new price, shares per old share)
SPLITS = {"JKH": [("2024-10-31", 10)]}
# MELS was listed on 30 Dec 2016; older rows are Distilleries (DIST) prices
STARTS = {"MELS": "2016-12-30"}
# Trading halted for the JKH share split; Yahoo still shows rows
SUSPENDED = {"JKH": [("2024-10-29", "2024-11-05")]}


def clean(raw, splits, start=START, end=END, suspended=()):
    df = pd.DataFrame({"date": pd.to_datetime(raw["Date"].str[:10]),
                       "close": raw["Close"], "volume": raw["Volume"]})
    df = df.sort_values("date").drop_duplicates("date")
    # Yahoo copies the last trading day onto closed days (same close and volume)
    df = df[(df.volume > 0) & (df.close > 0)]
    stale = df.close.eq(df.close.shift()) & df.volume.eq(df.volume.shift())
    df = df[~stale].copy()
    for split_date, ratio in splits:
        df.loc[df.date < split_date, "close"] /= ratio
    keep = df.date.between(start, end)
    for first, last in suspended:
        keep &= ~df.date.between(first, last)
    return df.loc[keep, ["date", "close"]].reset_index(drop=True)


if __name__ == "__main__":
    ticker = sys.argv[1]
    out = clean(pd.read_csv(f"data/raw/{ticker}_yahoo.csv"), SPLITS.get(ticker, []),
                start=STARTS.get(ticker, START),
                suspended=SUSPENDED.get(ticker, ()))
    out.to_csv(f"data/processed/{ticker}_close.csv", index=False, float_format="%.4f")
    print("Rows:", len(out), "|", out.date.min().date(), "to", out.date.max().date())
    jumps = out[out.close.pct_change().abs() > 0.2]
    print("Jumps over 20%:", "none" if jumps.empty else "\n" + jumps.to_string())

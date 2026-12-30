"""Download daily CSE prices from Yahoo Finance into data/raw."""
import sys

import yfinance as yf

ticker = sys.argv[1]
df = yf.Ticker(f"{ticker}-N0000.CM").history(
    start="2015-01-01", end="2026-12-01", auto_adjust=False)
if df.empty:
    raise SystemExit(f"No data for {ticker}")
df.to_csv(f"data/raw/{ticker}_yahoo.csv")
print(ticker, "rows:", len(df))

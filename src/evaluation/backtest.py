"""Long-only backtest of UP signals. NOT UP and ABSTAIN mean holding cash.

The signal made at the close of day t is traded at that close. Cash earns
nothing and dividends are not counted.
"""
import numpy as np
import pandas as pd

COST_BPS = 112  # CSE cost per side for trades up to Rs. 100 million
TRADING_DAYS = 240


def backtest(preds, prices, horizon=1, cost_bps=COST_BPS):
    """Daily results. The position is reviewed every `horizon` days."""
    close = prices.set_index("date")["close"]
    if "decision" in preds:
        up = preds.set_index("date")["decision"] == "UP"
    else:
        up = preds.set_index("date")["y_pred"] == 1
    first = close.index.get_loc(preds["date"].min())
    last = min(close.index.get_loc(preds["date"].max()) + horizon,
               len(close) - 1)
    held, positions = 0, []
    for step, day in enumerate(close.index[first:last]):
        if step % horizon == 0:
            held = int(up.get(day, False))  # no prediction means cash
        positions.append(held)
    returns = close.pct_change().iloc[first + 1:last + 1]
    table = pd.DataFrame({"date": returns.index, "position": positions})
    table["gross_return"] = table.position * returns.to_numpy()
    trades = table.position.diff().fillna(table.position).abs()
    table["cost_bps"] = trades * cost_bps
    table["trade"] = trades.astype(int)
    cost = table.cost_bps / 10_000
    table["net_return"] = (1 - cost) * (1 + table.gross_return) - 1
    table["equity"] = (1 + table.net_return).cumprod()
    hold = returns.to_numpy().copy()
    hold[0] = (1 - cost_bps / 10_000) * (1 + hold[0]) - 1  # one purchase
    table["buyhold_equity"] = np.cumprod(1 + hold)
    return table


def risk(equity):
    """Sharpe ratio (zero rate) and worst fall from a peak, from equity values."""
    equity = np.concatenate([[1.0], np.asarray(equity, dtype=float)])
    r = equity[1:] / equity[:-1] - 1
    spread = r.std(ddof=1) if len(r) > 1 else 0.0
    sharpe = r.mean() / spread * np.sqrt(TRADING_DAYS) if spread > 0 else np.nan
    drawdown = (equity / np.maximum.accumulate(equity) - 1).min()
    return sharpe, drawdown


def summary(table):
    """Headline numbers for one backtest. The Sharpe ratio uses a zero rate."""
    r = table.net_return
    equity = np.concatenate([[1.0], table.equity.to_numpy()])
    peak = np.maximum.accumulate(equity)
    sharpe = (r.mean() / r.std() * np.sqrt(TRADING_DAYS)
              if r.std() > 0 else np.nan)
    hold_sharpe, hold_drawdown = risk(table.buyhold_equity)
    return {"total_return": equity[-1] - 1,
            "buyhold_return": table.buyhold_equity.iloc[-1] - 1,
            "sharpe": sharpe,
            "max_drawdown": (equity / peak - 1).min(),
            "trades": int(table.trade.sum()),
            "days_invested": table.position.mean(),
            "buyhold_sharpe": hold_sharpe,
            "buyhold_max_drawdown": hold_drawdown}

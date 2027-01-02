import pandas as pd
import pytest

from src.evaluation.backtest import backtest, summary

DATES = ["2025-01-0%d" % d for d in range(1, 7)]
PRICES = pd.DataFrame({"date": DATES, "close": [100, 110, 99, 99, 108.9, 108.9]})


def preds(decisions):
    return pd.DataFrame({"date": DATES[:len(decisions)], "decision": decisions})


def test_signal_earns_the_next_day_return():
    table = backtest(preds(["UP", "DOWN", "ABSTAIN", "UP"]), PRICES, cost_bps=0)
    assert table.position.tolist() == [1, 0, 0, 1]
    assert table.gross_return.tolist() == pytest.approx([0.1, 0, 0, 0.1])
    assert table.equity.iloc[-1] == pytest.approx(1.21)


def test_cost_is_charged_on_each_change_of_position():
    table = backtest(preds(["UP", "DOWN", "DOWN", "UP"]), PRICES, cost_bps=100)
    assert table.cost_bps.tolist() == [100, 100, 0, 100]
    assert table.equity.iloc[-1] == pytest.approx(1.21 * 0.99 ** 3)


def test_position_is_held_for_the_whole_horizon():
    table = backtest(preds(["UP", "DOWN", "DOWN", "UP"]), PRICES, horizon=3)
    assert table.position.tolist() == [1, 1, 1, 1, 1]


def test_never_buying_keeps_the_money():
    result = summary(backtest(preds(["DOWN"] * 4), PRICES))
    assert result["total_return"] == 0
    assert result["trades"] == 0
    assert result["max_drawdown"] == 0


def test_trades_are_counted_without_costs():
    table = backtest(preds(["UP", "DOWN", "DOWN", "UP"]), PRICES, cost_bps=0)
    assert summary(table)["trades"] == 3

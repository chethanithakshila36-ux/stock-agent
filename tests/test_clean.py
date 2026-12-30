import pandas as pd

from src.data.clean import clean


def test_split_adjusted_and_non_trading_days_removed():
    raw = pd.DataFrame({
        "Date": ["2024-10-30 00:00:00+05:30", "2024-10-31 00:00:00+05:30",
                 "2024-11-01 00:00:00+05:30"],
        "Close": [212.5, 21.25, 21.25],
        "Volume": [100, 100, 0],
    })
    out = clean(raw, [("2024-10-31", 10)])
    assert list(out.close) == [21.25, 21.25]

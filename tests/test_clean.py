import pandas as pd

from src.data.clean import SPLITS, STARTS, clean


def test_split_adjusted_and_non_trading_days_removed():
    raw = pd.DataFrame({
        "Date": ["2024-10-30 00:00:00+05:30", "2024-10-31 00:00:00+05:30",
                 "2024-11-01 00:00:00+05:30"],
        "Close": [212.5, 21.25, 21.25],
        "Volume": [100, 100, 0],
    })
    out = clean(raw, [("2024-10-31", 10)])
    assert list(out.close) == [21.25, 21.25]


def test_configured_jkh_split():
    raw = pd.DataFrame({"Date": ["2024-10-30", "2024-10-31"],
                        "Close": [212.5, 21.25], "Volume": [100, 100]})
    assert list(clean(raw, SPLITS["JKH"]).close) == [21.25, 21.25]


def test_mels_rows_before_listing_are_removed():
    raw = pd.DataFrame({"Date": ["2016-09-30", "2017-01-05"],
                        "Close": [237.1, 57.3], "Volume": [100, 100]})
    assert list(clean(raw, [], start=STARTS["MELS"]).close) == [57.3]


def test_copied_rows_on_closed_days_are_removed():
    raw = pd.DataFrame({"Date": ["2020-03-20", "2020-03-23", "2020-03-24", "2020-05-11"],
                        "Close": [115.4, 115.4, 115.4, 110.0],
                        "Volume": [618327, 618327, 618327, 5000]})
    assert list(clean(raw, []).close) == [115.4, 110.0]


def test_rows_inside_a_suspension_are_removed():
    raw = pd.DataFrame({"Date": ["2024-10-28", "2024-11-01", "2024-11-07"],
                        "Close": [212.5, 21.25, 21.5], "Volume": [1, 10, 20]})
    out = clean(raw, [], suspended=[("2024-10-29", "2024-11-05")])
    assert list(out.close) == [212.5, 21.5]

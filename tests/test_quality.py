import pandas as pd

from src.data.quality import quality


def test_quality_counts():
    closes = pd.DataFrame({"date": ["2025-01-06", "2025-01-07", "2025-01-20"],
                           "close": [10.0, 10.0, 11.0]})
    raw = pd.DataFrame({"Date": ["2025-01-06", "2025-01-07", "2025-01-08", "2025-01-20"],
                        "Volume": [5, 5, 0, 5]})
    q = quality(closes, raw)
    assert q["unchanged"] == 1
    assert q["zero_volume"] == 1
    assert q["gaps_over_5"] == 1
    assert q["longest_gap"] == 8

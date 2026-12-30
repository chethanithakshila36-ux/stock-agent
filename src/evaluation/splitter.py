"""Leakage-safe walk-forward splits with a rolling training window."""
import numpy as np


def walk_forward_splits(df, train, val, test, step, gap=0):
    """Yield (train_idx, val_idx, test_idx) as row positions.

    Set gap to the prediction horizon so no label reaches into the next window.
    """
    if min(train, val, test) < 1 or gap < 0:
        raise ValueError("train, val, test must be >= 1 and gap >= 0")
    if step < test:
        raise ValueError("step must be >= test so each test row is used once")
    if "date" in df and not df["date"].is_monotonic_increasing:
        raise ValueError("df must be sorted by date")

    start = 0
    while start + train + val + test + 2 * gap <= len(df):
        val_start = start + train + gap
        test_start = val_start + val + gap
        yield (np.arange(start, start + train),
               np.arange(val_start, val_start + val),
               np.arange(test_start, test_start + test))
        start += step

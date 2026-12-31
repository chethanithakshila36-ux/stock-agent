import pandas as pd
import pytest

from src.evaluation.splitter import walk_forward_splits

DF = pd.DataFrame({"close": range(100)})


@pytest.mark.parametrize("h", [1, 5, 10])
def test_labels_never_reach_next_window(h):
    folds = list(walk_forward_splits(DF, 50, 10, 10, 10, gap=h))
    assert folds
    for tr, va, te in folds:
        assert tr[-1] + h < va[0]
        assert va[-1] + h < te[0]
        assert te[-1] < len(DF)


def test_test_rows_used_once():
    folds = walk_forward_splits(DF, 50, 10, 10, 10, gap=5)
    rows = [i for _, _, te in folds for i in te]
    assert len(rows) == 30 == len(set(rows))


def test_overlapping_test_windows_rejected():
    with pytest.raises(ValueError):
        list(walk_forward_splits(DF, 50, 10, 10, 5))

import math

import pytest

from src.evaluation.metrics import compute_metrics


def test_known_values():
    m = compute_metrics([1, 0, 1, 0], [0.9, 0.2, 0.4, 0.6])
    assert m["accuracy"] == 0.5
    assert m["auc"] == 0.75
    assert m["brier"] == pytest.approx(0.1925)
    assert m["n_obs"] == 4


def test_auc_undefined_for_one_class():
    assert math.isnan(compute_metrics([1, 1], [0.9, 0.8])["auc"])

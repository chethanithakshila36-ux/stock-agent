import numpy as np
import pytest

from src.agent.conformal import conformal_decision, conformal_threshold


def test_threshold_matches_hand_calculation():
    y = [1, 1, 1, 0, 0, 0, 1, 0, 1]
    p = [0.9, 0.8, 0.7, 0.1, 0.2, 0.3, 0.6, 0.4, 0.5]
    # scores sorted: .1 .1 .2 .2 .3 .3 .4 .4 .5 and k = ceil(10 * 0.8) = 8
    assert conformal_threshold(y, p, alpha=0.2) == pytest.approx(0.4)


def test_decisions():
    assert conformal_decision(0.8, 0.4) == "UP"
    assert conformal_decision(0.2, 0.4) == "NOT UP"
    assert conformal_decision(0.5, 0.4) == "ABSTAIN"  # neither class fits
    assert conformal_decision(0.5, 0.7) == "ABSTAIN"  # both classes fit


def test_too_little_calibration_data_always_abstains():
    threshold = conformal_threshold([1, 0], [0.9, 0.1], alpha=0.1)
    assert conformal_decision(0.99, threshold) == "ABSTAIN"


def test_coverage_on_well_calibrated_data():
    rng = np.random.default_rng(42)
    p = rng.random(4000)
    y = (rng.random(4000) < p).astype(int)
    q = conformal_threshold(y[:2000], p[:2000], alpha=0.1)
    true_p = np.where(y[2000:] == 1, p[2000:], 1 - p[2000:])
    assert np.mean(1 - true_p <= q) == pytest.approx(0.9, abs=0.03)


def test_bad_input_is_rejected():
    with pytest.raises(ValueError):
        conformal_threshold([1], [np.nan])
"""Tests for the baseline and metric functions used by the dashboard pages."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# The dashboard code lives in app/, so add that folder to Python's search path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from data_access import baseline_metrics, demo_predictions, metrics  # noqa: E402

# 5 UP days and 3 DOWN days.
Y_TRUE = [1, 1, 0, 1, 0, 0, 1, 1]


def make_frame() -> pd.DataFrame:
    return pd.DataFrame({"y_true": Y_TRUE})


def test_persistence_has_one_row_less():
    result = baseline_metrics(make_frame())
    assert result["Best constant guess"]["Test days"] == 8
    assert result["Persistence (yesterday's direction)"]["Test days"] == 7


def test_persistence_accuracy_by_hand():
    # Pairs (actual, yesterday): 3 of the 7 pairs match.
    result = baseline_metrics(make_frame())
    accuracy = result["Persistence (yesterday's direction)"]["Accuracy"]
    assert accuracy == pytest.approx(3 / 7)


def test_best_constant_guess_accuracy():
    # Always predicts UP, which is right on 5 of 8 days.
    result = baseline_metrics(make_frame())
    assert result["Best constant guess"]["Accuracy"] == pytest.approx(5 / 8)


def test_best_constant_guess_balanced_accuracy_is_half():
    result = baseline_metrics(make_frame())
    assert result["Best constant guess"]["Balanced accuracy"] == pytest.approx(0.5)


def test_baselines_have_no_probability_metrics():
    for values in baseline_metrics(make_frame()).values():
        assert np.isnan(values["AUC"])
        assert np.isnan(values["Brier"])


def test_perfect_predictions_score_perfectly():
    df = pd.DataFrame({"y_true": Y_TRUE, "y_pred": Y_TRUE, "p_up": [float(v) for v in Y_TRUE]})
    result = metrics(df)
    assert result["Accuracy"] == 1.0
    assert result["Balanced accuracy"] == 1.0
    assert result["AUC"] == 1.0
    assert result["Brier"] == 0.0


def test_demo_models_share_days_and_labels():
    # The pages refuse to compare models that do not share days, folds and labels.
    frames = list(demo_predictions().values())
    first = frames[0][["date", "fold", "y_true"]]
    for df in frames[1:]:
        assert df[["date", "fold", "y_true"]].equals(first)
"""Interface and reproducibility tests. Synthetic data, not research results."""
import numpy as np
import pandas as pd

from src.models.features import build_features
from src.models.random_forest import RandomForestModel


def make_data():
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2024-01-01", periods=320)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 320))), index=dates)
    return build_features(close)


def test_probabilities_are_valid_and_reproducible():
    X, y = make_data()
    runs = [
        RandomForestModel()
        .fit(X[:200], y[:200], X[200:250], y[200:250])
        .predict_proba(X[250:])
        for _ in range(2)
    ]
    assert len(runs[0]) == len(X[250:])
    assert ((runs[0] >= 0) & (runs[0] <= 1)).all()
    np.testing.assert_allclose(runs[0], runs[1])

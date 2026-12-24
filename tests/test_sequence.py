"""LSTM/GRU interface and reproducibility tests. Synthetic data only."""
import numpy as np
import pytest

from src.models.sequence import SequenceModel
from tests.test_random_forest import make_data


@pytest.mark.parametrize("cell", ["lstm", "gru"])
def test_probabilities_are_valid_and_reproducible(cell):
    X, y = make_data()
    runs = [
        SequenceModel(cell, epochs=5)
        .fit(X[:200], y[:200], X[200:250], y[200:250])
        .predict_proba(X[250:])
        for _ in range(2)
    ]
    assert len(runs[0]) == len(X[250:])
    assert ((runs[0] >= 0) & (runs[0] <= 1)).all()
    np.testing.assert_allclose(runs[0], runs[1])

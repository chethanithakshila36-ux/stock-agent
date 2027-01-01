import numpy as np

from src.evaluation.significance import (diebold_mariano, mcnemar,
                                         pesaran_timmermann)


def make_data(n=1000):
    rng = np.random.default_rng(42)
    y = rng.integers(0, 2, n)
    good = np.where(rng.random(n) < 0.7, y, 1 - y)
    guess = rng.integers(0, 2, n)
    return y, good, guess


def test_pesaran_timmermann_separates_skill_from_guessing():
    y, good, guess = make_data()
    assert pesaran_timmermann(y, good)[1] < 0.001
    assert pesaran_timmermann(y, guess)[1] > 0.05


def test_pesaran_timmermann_is_undefined_for_constant_forecast():
    y, _, _ = make_data()
    assert np.isnan(pesaran_timmermann(y, np.ones_like(y))[1])


def test_mcnemar_counts_disagreements():
    only_a, only_b, p = mcnemar([1, 1, 1, 0], [1, 1, 0, 0], [1, 0, 0, 1])
    assert (only_a, only_b) == (2, 0)
    assert p == 0.5


def test_identical_models_do_not_differ():
    y, good, _ = make_data()
    assert mcnemar(y, good, good)[2] == 1.0
    assert np.isnan(diebold_mariano(y, good, good)[1])


def test_diebold_mariano_prefers_the_better_probabilities():
    y, good, guess = make_data()
    stat, p = diebold_mariano(y, 0.3 + 0.4 * good, 0.3 + 0.4 * guess, horizon=5)
    assert stat < 0 and p < 0.001

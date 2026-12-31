"""Tests of whether forecast results could be due to chance.

With horizons above 1 the labels overlap, so Pesaran-Timmermann and McNemar
p-values are then too optimistic.
"""
import numpy as np
from scipy.stats import binomtest, norm, t


def pesaran_timmermann(y_true, y_pred):
    """Is direction forecast better than independent guessing? (one-sided)"""
    y, x = np.asarray(y_true), np.asarray(y_pred)
    n = len(y)
    hit, py, px = np.mean(y == x), np.mean(y), np.mean(x)
    chance = py * px + (1 - py) * (1 - px)
    var_hit = chance * (1 - chance) / n
    var_chance = ((2 * py - 1) ** 2 * px * (1 - px) / n
                  + (2 * px - 1) ** 2 * py * (1 - py) / n
                  + 4 * py * px * (1 - py) * (1 - px) / n ** 2)
    spread = var_hit - var_chance
    if spread <= 1e-12:  # for example, the model always says UP
        return np.nan, np.nan
    stat = (hit - chance) / np.sqrt(spread)
    return stat, 1 - norm.cdf(stat)


def mcnemar(y_true, pred_a, pred_b):
    """Do two models differ in how often they are right? (exact test)"""
    y = np.asarray(y_true)
    right_a = np.asarray(pred_a) == y
    right_b = np.asarray(pred_b) == y
    only_a = int(np.sum(right_a & ~right_b))
    only_b = int(np.sum(~right_a & right_b))
    if only_a + only_b == 0:
        return only_a, only_b, 1.0
    p = binomtest(only_a, only_a + only_b, 0.5).pvalue
    return only_a, only_b, p


def diebold_mariano(y_true, p_a, p_b, horizon=1):
    """Compare squared probability errors. A negative value favours model A.

    Uses the Harvey, Leybourne and Newbold small-sample correction.
    """
    y = np.asarray(y_true, dtype=float)
    d = (np.asarray(p_a) - y) ** 2 - (np.asarray(p_b) - y) ** 2
    n = len(d)
    c = d - d.mean()
    variance = np.dot(c, c) / n
    for lag in range(1, horizon):
        variance += 2 * np.dot(c[lag:], c[:-lag]) / n
    if variance <= 0:
        return np.nan, np.nan
    fix = np.sqrt((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n)
    stat = fix * d.mean() / np.sqrt(variance / n)
    return stat, 2 * t.sf(abs(stat), df=n - 1)

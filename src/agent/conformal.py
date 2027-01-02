"""Split conformal prediction for the UP / NOT UP decision."""
import numpy as np


def conformal_threshold(y_cal, p_cal, alpha=0.1):
    """Largest score a class may have and still stay in the prediction set.

    Use calibration days that come before the days being predicted.
    """
    y = np.asarray(y_cal, dtype=int)
    p = np.asarray(p_cal, dtype=float)
    if len(y) == 0 or len(y) != len(p) or not 0 < alpha < 1:
        raise ValueError("Need matching, non-empty data and 0 < alpha < 1.")
    if not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Probabilities must be between 0 and 1.")
    scores = np.sort(np.where(y == 1, 1 - p, p))  # 1 - P(true class)
    k = int(np.ceil((len(scores) + 1) * (1 - alpha)))
    return 1.0 if k > len(scores) else float(scores[k - 1])


def conformal_decision(p_up, threshold):
    """UP or NOT UP if exactly one class fits, otherwise ABSTAIN."""
    up = 1 - p_up <= threshold
    not_up = p_up <= threshold
    if up == not_up:
        return "ABSTAIN"
    return "UP" if up else "NOT UP"
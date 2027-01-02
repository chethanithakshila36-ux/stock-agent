"""Two simple reference models. A trained model should beat both."""
import numpy as np


class MajorityClass:
    """P(up) is the share of UP days in the training window."""

    def fit(self, X_tr, y_tr, X_val, y_val):
        self.up_rate = float(y_tr.mean())
        return self

    def predict_proba(self, X) -> np.ndarray:
        return np.full(len(X), self.up_rate)


class Naive:
    """The direction of the last `horizon` days repeats."""

    def __init__(self, close, horizon=1):
        # Compares day t with day t - horizon, so only past prices are used
        self.went_up = (close > close.shift(horizon)).astype(float)

    def fit(self, X_tr, y_tr, X_val, y_val):
        return self

    def predict_proba(self, X) -> np.ndarray:
        return self.went_up.loc[X.index].to_numpy()

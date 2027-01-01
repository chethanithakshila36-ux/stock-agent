"""Shared classification metrics for every model."""
import numpy as np
from sklearn import metrics as skm


def compute_metrics(y_true, p_up, y_pred=None):
    """Return one row of outputs/tables/metrics.csv (without the id columns)."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(p_up, dtype=float)
    if len(y) == 0 or len(y) != len(p):
        raise ValueError("y_true and p_up must have the same non-zero length")
    pred = (p > 0.5).astype(int) if y_pred is None else np.asarray(y_pred, dtype=int)

    return {
        "accuracy": skm.accuracy_score(y, pred),
        "balanced_accuracy": skm.balanced_accuracy_score(y, pred),
        "precision": skm.precision_score(y, pred, zero_division=0),
        "recall": skm.recall_score(y, pred, zero_division=0),
        "f1": skm.f1_score(y, pred, zero_division=0),
        "mcc": skm.matthews_corrcoef(y, pred),
        "auc": skm.roc_auc_score(y, p) if len(set(y)) == 2 else float("nan"),
        "brier": float(np.mean((p - y) ** 2)),
        "n_obs": len(y),
    }

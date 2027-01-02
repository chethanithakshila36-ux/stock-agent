"""Rule-based agent decision: UP, NOT UP or ABSTAIN, with a reasoning trace."""
from dataclasses import dataclass

import numpy as np

# Starting values only. Tune them on validation windows, never on test data.
MIN_CONFIDENCE = 0.55
MAX_DISAGREEMENT = 0.10


@dataclass
class Decision:
    decision: str
    selected_model: str
    p_up: float
    confidence: float
    uncertainty: float
    abstain_reason: str
    trace: list


def decide(p_up: dict, val_loss: dict, baseline_loss: float,
           min_confidence: float = MIN_CONFIDENCE,
           max_disagreement: float = MAX_DISAGREEMENT) -> Decision:
    """Decide for one day.

    p_up: {model name: P(up) for that day}
    val_loss: {model name: log loss on the validation window}
    baseline_loss: validation log loss of always predicting the training UP rate
    """
    if not p_up or set(p_up) != set(val_loss):
        raise ValueError("p_up and val_loss need the same, non-empty model names.")
    if any(not 0 <= p <= 1 for p in p_up.values()):
        raise ValueError("Probabilities must be between 0 and 1.")

    best = min(val_loss, key=val_loss.get)
    p = float(p_up[best])
    confidence = max(p, 1 - p)
    uncertainty = float(np.std(list(p_up.values())))
    trace = [
        f"Compared {len(p_up)} models on the validation window.",
        f"Selected {best} (log loss {val_loss[best]:.3f}, baseline {baseline_loss:.3f}).",
        f"P(up) = {p:.2f}, confidence = {confidence:.2f}.",
        f"Model disagreement = {uncertainty:.3f}.",
    ]

    if val_loss[best] >= baseline_loss:
        reason = "No model beats the baseline on validation."
    elif confidence < min_confidence:
        reason = "Confidence is too low."
    elif uncertainty > max_disagreement:
        reason = "Models disagree too much."
    else:
        reason = ""

    result = "ABSTAIN" if reason else ("UP" if p > 0.5 else "NOT UP")
    trace.append(f"Decision: {result}. {reason}".strip())
    return Decision(result, best, p, confidence, uncertainty, reason, trace)

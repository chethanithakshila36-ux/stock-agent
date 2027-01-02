"""Tests for the agent's decision rules. Values are made up for testing."""
import pytest

from src.agent.decision import decide

LOSS = {"rf": 0.68, "lstm": 0.70}


@pytest.mark.parametrize("p_rf, p_lstm, baseline, expected", [
    (0.64, 0.60, 0.69, "UP"),
    (0.36, 0.40, 0.69, "NOT UP"),
    (0.52, 0.51, 0.69, "ABSTAIN"),  # low confidence
    (0.80, 0.30, 0.69, "ABSTAIN"),  # disagreement
    (0.64, 0.60, 0.67, "ABSTAIN"),  # baseline is better
])
def test_rules(p_rf, p_lstm, baseline, expected):
    result = decide({"rf": p_rf, "lstm": p_lstm}, LOSS, baseline)
    assert result.decision == expected
    assert result.selected_model == "rf"
    assert bool(result.abstain_reason) == (expected == "ABSTAIN")


def test_mismatched_models_are_rejected():
    with pytest.raises(ValueError):
        decide({"rf": 0.6}, LOSS, 0.69)

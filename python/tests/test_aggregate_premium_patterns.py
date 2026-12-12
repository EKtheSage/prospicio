"""Class premium and loss weights have different roles in cash flow projections."""

import pytest

from prospicio.distributions import PredictiveDistribution
from prospicio.pricing import paid_patterns_by_class, premium_patterns_by_class


def test_premium_patterns_match_by_class_and_preserve_paid():
    written = {"slow": [0, 1], "fast": [1, 0]}
    earned = {"fast": [0.5, 0.5], "slow": [0, 0.5]}
    paid = [0.1, 0.9]
    assert premium_patterns_by_class(
        {"fast": 3, "slow": 1}, written, earned, paid, incremental=True
    ) == ([0.75, 1], [0.375, 0.875], paid)
    assert premium_patterns_by_class(
        {"a": 0.9}, {"a": [0.1, 1]}, {"a": [0, 0.6]}, paid
    ) == ([0.1, 1], [0, 0.6], paid)
    with pytest.raises(ValueError, match="premium"):
        premium_patterns_by_class({"fast": 0, "slow": 0}, written, earned, paid)
    with pytest.raises(ValueError, match="written"):
        premium_patterns_by_class({"other": 1, "fast": 1}, written, earned, paid)


def test_incremental_paid_weights_follow_losses_then_fallback():
    losses = PredictiveDistribution(["class"], [("slow",), ("fast",)], [[3, 1], [0, 0]])
    patterns = {"fast": [1, 0], "slow": [0, 1]}
    assert paid_patterns_by_class(losses, patterns, [3, 1], incremental=True) == [
        [0.25, 1],
        [0.75, 1],
    ]

"""A recovery counts by its magnitude in an origin-weighted backtest."""

import math

import pytest

from prospicio.models import mean_deviance, weighted_rmse


def test_amount_weighted_rmse():
    y, pred = [9, -3, 0], [8, 1, 100]
    expected = math.sqrt(mean_deviance("gaussian", y, pred, weights=[9, 3, 0]))
    assert weighted_rmse(y, pred, y) == pytest.approx(expected)
    assert weighted_rmse(y, pred, [9, 3, 0]) == pytest.approx(expected)
    for invalid in ([0, 0, 0], [1, 2], [1, 2, math.inf]):
        with pytest.raises(ValueError):
            weighted_rmse(y, pred, invalid)

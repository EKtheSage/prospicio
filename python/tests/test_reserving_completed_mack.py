"""The completed triangle of Mack's model with each projected cell's Mack
standard error (reserving-v02.md decision 38 item 15, #1249), on GenIns. The
Rust tests in validation/tests/reserving_completed_mack.rs check the numbers;
these check the binding.
"""

import math

import pytest
from helpers import dataset

from prospicio.reserving import ChainLadder, Mack


def test_mack_completes_with_its_standard_error_per_cell():
    genins = dataset("genins")
    fit = Mack().fit(genins, "values")
    mack = fit.completed(genins, "values")
    cl = ChainLadder().fit(genins, "values").completed(genins, "values")
    assert mack.levels is None and mack.std_dev is None
    assert mack.values[9][9] == pytest.approx(cl.values[9][9], rel=1e-12)
    errors = mack.prediction_error
    assert math.isnan(errors[0][0])
    # Each row's last cell carries the origin's standard error.
    for o in range(1, 10):
        assert errors[o][9] == pytest.approx(fit.standard_error[o], rel=1e-12)
    assert errors[9][9] > errors[9][1] > 0
    assert cl.prediction_error is None

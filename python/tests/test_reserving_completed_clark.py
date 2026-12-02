"""The completed triangle of Clark's LDF and Cape Cod methods
(reserving-v02.md decision 38 item 16, #1249): each reserve emerges by the
growth curve, with an age for the ultimate and each projected cell's
standard error. The Rust tests in validation/tests/reserving_completed_clark.rs
check the numbers; these check the binding.
"""

import math

import pytest
from helpers import dataset

from prospicio.reserving import ClarkLdf, CompletedTriangle


def test_clark_ldf_completes_by_its_curve():
    genins = dataset("genins")
    fit = ClarkLdf().fit(genins, "values")
    c = fit.completed(genins, "values")
    assert isinstance(c, CompletedTriangle)
    assert c.development[-1] == 132
    assert c.levels is None
    errors = c.prediction_error
    assert math.isnan(errors[0][0])
    for o in range(10):
        assert c.values[o][-1] == pytest.approx(fit.ultimate[o], rel=1e-12)
        assert errors[o][-1] == pytest.approx(fit.standard_error[o], rel=1e-12)
    assert errors[9][10] > errors[9][1] > 0
    fixed = ClarkLdf(max_age=120).fit(genins, "values").completed(genins, "values")
    assert fixed.development[-1] == 120

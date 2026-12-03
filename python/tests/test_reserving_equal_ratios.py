"""Equal link ratios and Mack's sigma (``docs/design/triangle.md``, #1283):
a sigma is exactly 0 where every link ratio is the same and the factor is
made of them alone; an origin moving from 0 to a positive value adds to the
volume factor without a ratio, so the others keep the formula's sigma. The
Rust core is checked in ``validation/tests/reserving_equal_ratios.rs``."""

import math

import pytest

from prospicio.reserving import Mack, Triangle


def triangle(first):
    rows = [first, [10, 20, 26], [20, 40, 60], [30]]
    origin, development, values = [], [], []
    for o, row in enumerate(rows):
        for k, v in enumerate(row):
            origin.append(2001 + o)
            development.append(12 * (k + 1))
            values.append(float(v))
    return Triangle.from_long(origin=origin, development=development, values={"paid": values})


def test_a_zero_start_counts_in_the_volume_factor_and_the_standard_error():
    fit = Mack(average="volume").fit(triangle([0, 30, 37.5]), "paid")
    assert fit.ldf[0] == 3.0
    assert fit.sigma[0] == pytest.approx(math.sqrt(30), abs=1e-14)
    assert fit.standard_error[3] == pytest.approx(59.142952994324595, abs=1e-11)


def test_a_zero_start_that_stays_at_zero_leaves_equal_ratios_flat():
    fit = Mack(average="volume").fit(triangle([0, 0, 0]), "paid")
    assert (fit.ldf[0], fit.sigma[0]) == (2.0, 0.0)
    assert fit.standard_error[3] == pytest.approx(8.0, abs=1e-12)


def test_regression_weights_give_a_zero_start_no_weight():
    fit = Mack(average="regression").fit(triangle([0, 30, 37.5]), "paid")
    assert (fit.ldf[0], fit.sigma[0]) == (2.0, 0.0)


def test_a_cancelling_residual_keeps_its_difference():
    # 1.3 and 1.3000000000000003 over 1 and 26: the factor 1.3 times each
    # start rounds to its end, so the plain residuals are 0; taken fused,
    # the sigma is its exact value. The second origin's third value gives
    # the second link two ratios, so Mack has its sigma.
    tri = Triangle.from_long(
        origin=[2001, 2001, 2001, 2002, 2002, 2002, 2003],
        development=[12, 24, 36, 12, 24, 36, 12],
        values={"paid": [1.0, 1.3, 1.6, 26.0, 33.800000000000004, 40.0, 13.0]},
    )
    fit = Mack(average="volume", sigma_interpolation="mack").fit(tri, "paid")
    assert fit.ldf[0] == 1.3
    assert fit.sigma[0] == pytest.approx(6.096514164465497e-16, rel=1e-12)

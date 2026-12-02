"""The completed paid triangle of Merz and Wuthrich's paid-incurred chain
(reserving-v02.md decision 38 item 18, #1249): each future paid cell is its
posterior mean given the latest paid and incurred, with the square root of
its mean squared error of prediction. The Rust tests in
validation/tests/reserving_completed_pic.rs check the numbers; these check
the binding.
"""

import math

import pytest
from helpers import read_csv
from pathlib import Path

from prospicio.reserving import CompletedTriangle, PaidIncurredChain, Triangle

VALIDATION = Path(__file__).resolve().parents[2] / "validation"


def load(name):
    rows = read_csv(VALIDATION / "data" / f"{name}.csv")
    return Triangle.from_long(
        origin=[int(r["origin"]) for r in rows],
        development=[int(r["development"]) for r in rows],
        values={
            "paid": [float(r["paid"]) for r in rows],
            "incurred": [float(r["incurred"]) for r in rows],
        },
    )


def test_the_paid_triangle_completes_to_the_ultimate():
    tri = load("usaa")
    fit = PaidIncurredChain().fit(tri, "paid", "incurred")
    c = fit.completed(tri, "paid")
    assert isinstance(c, CompletedTriangle)
    assert c.column == "paid"
    assert c.levels is None
    n = len(fit.ultimate)
    errors = c.prediction_error
    assert math.isnan(errors[0][n - 1])  # the oldest origin is settled
    for o in range(1, n):
        assert c.values[o][n - 1] == pytest.approx(fit.ultimate[o], rel=1e-12)
        assert errors[o][n - 1] == pytest.approx(fit.std_err[o], rel=1e-10)
    assert errors[n - 1][n - 1] > errors[n - 1][1] > 0
    with pytest.raises(ValueError):
        fit.completed(tri, "incurred")


def test_the_incurred_triangle_completes_to_the_ultimate():
    tri = load("usaa")
    fit = PaidIncurredChain().fit(tri, "paid", "incurred")
    c = fit.completed(tri, response="incurred")
    assert c.column == "incurred"
    n = len(fit.ultimate)
    for o in range(1, n):
        assert c.values[o][n - 1] == pytest.approx(fit.ultimate[o], rel=1e-12)
        assert c.prediction_error[o][n - 1] == pytest.approx(fit.std_err[o], rel=1e-10)
    with pytest.raises(ValueError, match="response"):
        fit.completed(tri, response="case")

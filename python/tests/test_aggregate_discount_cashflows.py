"""Curve times are in years. Deflator keys are monthly from date zero."""

import pytest

from prospicio.distributions import PredictiveDistribution
from prospicio.esg import Esg, Vasicek
from prospicio.pricing import (
    CashflowTerms,
    CollateralRequirement,
    DealBook,
    DealRun,
    npv_deflated,
    npv_with,
)


def test_cashflow_curve_and_matched_esg_paths():
    pattern = [1 / 3, 2 / 3, 1.0]
    terms = CashflowTerms(
        100.0,
        3,
        [1.0] * 3,
        pattern,
        pattern,
        CollateralRequirement({"reserve": 1.0}),
        commutation_requirement=CollateralRequirement({"outstanding": 1.0}),
    )
    run = terms.run([0.6, 1.5])
    times = []

    def curve(t):
        times.append(t)
        return 1.07 ** (-t)

    assert run.npv_with(curve) == pytest.approx(run.npv(0.07))
    assert times == [0.0, 1 / 12, 2 / 12]
    assert npv_with(run.flows, curve) == pytest.approx(run.npv(0.07))
    model = Vasicek(0.3, 0.04, 0.01, 0.02)
    paths = Esg(model).simulate(1, 2, seed=7)
    matrix = paths.deflators()
    expected = [sum(x * d for x, d in zip(row, factors)) for row, factors in zip(run.flows, matrix)]
    assert run.npv_deflated(paths) == pytest.approx(expected)
    assert npv_deflated(run.flows, matrix) == pytest.approx(expected)
    with pytest.raises(ValueError, match="monthly"):
        run.npv_deflated(Esg(model, step="quarterly").simulate(1, 2, seed=7))
    with pytest.raises(ValueError, match="positive"):
        run.npv_with(lambda _: 0.0)


def test_book_discounts_from_calendar_zero_and_uses_month_keys():
    deal = DealRun("late", [10, 10], [5, 5], inception=1)
    book = DealBook([deal.with_flows([[-10, 12]] * 2, [0, 0], [10, 10])])
    assert book.cashflows(discount=lambda t: 1.05 ** (-t)).npv == pytest.approx(
        book.cashflows(0.05).npv
    )
    paths = PredictiveDistribution(
        ["month"], [(2,), (0,), (1,)], [[0.75, 1, 0.9], [0.5, 1, 0.8]]
    )
    assert book.cashflows(deflators=paths).npv == pytest.approx([0, -2])
    with pytest.raises(ValueError, match="choose one"):
        book.cashflows(rate=0.01, deflators=paths)
    with pytest.raises(ValueError, match="paths"):
        book.cashflows(deflators=[[1, 1, 1]])
    with pytest.raises(ValueError, match="month 2"):
        book.cashflows(deflators=[[1, 1], [1, 1]])

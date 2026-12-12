"""Outwards reinsurance in the investor's book and collateral run (#1384)."""

import pytest

from prospicio.aggregate import EventSet
from prospicio.pricing import CashflowTerms, CollateralRequirement, DealBook, DealRun
from prospicio.reinsurance import Layer, Tower


def outwards():
    qs = (
        Layer.quota_share("QS", 0.5)
        .with_deposit_premium(100)
        .with_ceding_commission(0.2)
        .with_brokerage(0.03)
    )
    cat = Layer("cat", 10, 10, premium=2, reinstatement_rates=[1.0])
    return Tower.inuring([[qs], [cat]])


def test_investor_premiums_and_commission_credit_reach_every_month():
    tower = outwards()
    result = tower.apply(EventSet.from_years([[], [30], [60], [30, 30, 60]]))
    run = DealRun.from_outwards("fund", tower, result, 100, inception=3)
    assert run.inception == 3
    assert run.premium == [48, 47, 46, 46]
    assert run.loss == [0, 10, 20, 40]
    u, commission = run.cashflow_rates()
    assert u == [0, 10 / 47, 20 / 46, 40 / 46]
    assert commission == [-10 / 48, -10 / 47, -10 / 46, -10 / 46]
    book = DealBook([run])
    assert book.amounts().marginal(["ceding_commission", "fund"]).draws == [-10] * 4
    margin = book.amounts().marginal(["margin", "fund"]).draws
    assert margin == [58, 47, 36, 16]
    # Without collection of commission, premium receipts leave the credit
    # for a separate adjustment. The loss ratio still uses the net premium.
    separate = CashflowTerms(
        100, 1, [1], [1], [1], CollateralRequirement({"outstanding": 1})
    )
    assert [row[0] for row in separate.run_deal(run).flows] == pytest.approx(
        [48, 37, 26, 6]
    )
    terms = CashflowTerms(
        100,
        2,
        [1, 1],
        [0.5, 1],
        [0.25, 1],
        CollateralRequirement({"written": 1.25}),
        commutation_requirement=CollateralRequirement({"outstanding": 1}),
        deduct_commission=True,
        opening_share=0.1,
    )
    flows = terms.run_deal(run)
    assert flows.opening == pytest.approx([4.8, 4.7, 4.6, 4.6])
    assert [sum(row) for row in flows.flows] == pytest.approx(margin)
    assert DealRun.from_tower("cat", tower, result, "cat").premium == [2, 3, 4, 4]


def test_investor_checks_the_result_and_reports_exhausted_premium():
    tower = outwards()
    result = tower.apply_annual([0, 30, 60])
    for gross in (0, -1, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="gross_premium"):
            DealRun.from_outwards("fund", tower, result, gross)
    with pytest.raises(ValueError, match="tower"):
        DealRun.from_outwards("fund", tower, result.aggregate(["kind"]), 100)
    run = DealRun.from_outwards("fund", tower, result, 53)
    assert run.premium == [1, 0, -1]
    with pytest.raises(ValueError, match="positive premium"):
        run.cashflow_rates()
    terms = CashflowTerms(
        100, 1, [1], [1], [1], CollateralRequirement({"outstanding": 1})
    )
    with pytest.raises(ValueError, match="simulation 1"):
        terms.run_deal(run)

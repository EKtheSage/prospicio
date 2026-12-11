"""Saved documents of pricing inputs (#1320): payment patterns, monthly
patterns, cash flow terms and cat bonds, the twin of
R/prospicio/tests/test-pricing-documents.R."""

import json
import struct

import pytest

from prospicio.pricing import (
    CashflowTerms,
    CollateralRequirement,
    PaymentPattern,
    PremiumAdjustment,
    monthly_patterns,
    monthly_patterns_from_json,
    monthly_patterns_to_json,
)
from prospicio.reinsurance import CatBond


def bits(xs):
    return [struct.pack("<d", x) for x in xs]


def edited(text, edit):
    doc = json.loads(text)
    edit(doc)
    return json.dumps(doc)


def test_a_payment_pattern_reloads_bit_for_bit():
    # The shares sum to 1 only within rounding: divided by their sum again
    # on reading, the last bits would move.
    p = PaymentPattern([1.0, 2.0, 3.0, 4.0], [0.3, 0.3, 0.3, 0.1])
    text = p.to_json()
    assert json.loads(text)["format"] == "risk_rs.payment_pattern"
    back = PaymentPattern.from_json(text)
    assert bits(back.shares) == bits(p.shares)
    assert back.times == p.times
    assert back.to_json() == text


def test_a_payment_pattern_the_constructor_refuses_is_refused():
    text = PaymentPattern([1.0, 2.0], [0.5, 0.5]).to_json()
    bad = edited(text, lambda d: d["pattern"]["shares"].__setitem__(0, -0.5))
    with pytest.raises(ValueError) as reading:
        PaymentPattern.from_json(bad)
    with pytest.raises(ValueError) as building:
        PaymentPattern([1.0, 2.0], [-0.5, 0.5])
    assert str(reading.value) == str(building.value)


def test_monthly_patterns_round_trip():
    w, e, p = monthly_patterns([1.0] * 24, PaymentPattern([1.0, 2.0], [0.5, 0.5]))
    text = monthly_patterns_to_json(w, e, p)
    assert json.loads(text)["format"] == "risk_rs.monthly_patterns"
    assert monthly_patterns_from_json(text) == (w, e, p)
    with pytest.raises(ValueError, match="months"):
        monthly_patterns_to_json([1.0], [1.0, 1.0], [1.0])


def full_terms():
    ramp = lambda m: [min((t + 1) / m, 1.0) for t in range(10)]  # noqa: E731
    return CashflowTerms(
        123.45, 6, [1.0] * 10, ramp(3), ramp(7),
        CollateralRequirement({"unearned-premium": 0.3, "reserve": 0.1 + 0.2},
                              floor=1.5, limit=(1.2, 1.5)),
        commutation_requirement=CollateralRequirement({"outstanding": 1.1}),
        collected_rate=0.85, deduct_commission=True, lag=2,
        adjustments=[PremiumAdjustment(3, 0.25, less_commission=True, base="to-date")],
        funding_dates={"every": 2, "first": 1}, funding_rule="obligation-increase",
        premium_offset=0.9, reference="running-max", funding_source="operating-first",
        collateral_release=[2, 4], annual_yield=0.04, interest_basis="opening",
        opening_fixed=10.0, opening_share=0.05, expense_rate=0.015, buffer_months=3,
        buffer_paid=True, buffer_expenses=True, equity_release="at-commutation",
        fee=([0.0, 0.15], [0.1, 0.2]), fee_basis="profit-over-premium",
    )


def plain_terms():
    return CashflowTerms(100.0, 3, [1.0] * 3, [1 / 3, 2 / 3, 1.0], [1 / 3, 2 / 3, 1.0],
                         CollateralRequirement({"outstanding": 1.0}))


@pytest.mark.parametrize("make", [full_terms, plain_terms])
def test_cashflow_terms_round_trip(make):
    terms = make()
    text = terms.to_json()
    back = CashflowTerms.from_json(text)
    assert back.to_json() == text
    a, b = back.run([0.7, 1.4], [0.1, 0.1]), terms.run([0.7, 1.4], [0.1, 0.1])
    assert a.flows == b.flows and a.funded == b.funded


def test_an_absent_fee_or_limit_reads_from_null_or_a_missing_key():
    text = plain_terms().to_json()
    doc = json.loads(text)
    assert doc["terms"]["operating"]["fee"] is None
    assert doc["terms"]["requirement"]["limit"] is None
    missing = edited(text, lambda d: (d["terms"]["operating"].pop("fee"),
                                      d["terms"]["requirement"].pop("limit")))
    assert CashflowTerms.from_json(missing).to_json() == text


def test_terms_that_would_not_run_are_refused():
    text = full_terms().to_json()
    late = edited(text, lambda d: d["terms"]["premium_flow"]["adjustments"][0]
                  .__setitem__("month", 6))
    with pytest.raises(ValueError, match="not before commutation"):
        CashflowTerms.from_json(late)


BONDS = [
    lambda: CatBond("indemnity", 10.0, 20.0),
    lambda: CatBond("modelled_loss", 10.0, 20.0, basis="aggregate", principal=5.0),
    lambda: CatBond("industry_index", 50.0, 150.0, weights=[0.1, 0.05], principal=100.0),
    lambda: CatBond("parametric", 0.1, 0.9, weights=[1.0, 1 / 3],
                    payout=[(30.0, 0.0), (45.0, 0.4), (60.0, 1.0)],
                    principal=50.0, term_years=2),
]


@pytest.mark.parametrize("make", BONDS)
def test_cat_bonds_round_trip(make):
    bond = make()
    text = bond.to_json()
    assert json.loads(text)["format"] == "risk_rs.cat_bond"
    back = CatBond.from_json(text)
    assert back.to_json() == text
    assert (back.principal, back.term_years) == (bond.principal, bond.term_years)


def test_a_reloaded_bond_applies_alike():
    bond = BONDS[2]()
    back = CatBond.from_json(bond.to_json())
    years = [[[800.0, 400.0]], []]
    assert back.apply(years).annual == bond.apply(years).annual


def test_a_bond_the_constructor_refuses_is_refused():
    text = BONDS[3]().to_json()
    with pytest.raises(ValueError, match="term_years"):
        CatBond.from_json(edited(text, lambda d: d["bond"].__setitem__("term_years", 0)))


@pytest.mark.parametrize("version", [0, 2])
def test_other_versions_and_formats_are_refused(version):
    texts = [
        PaymentPattern([1.0], [1.0]).to_json(),
        monthly_patterns_to_json([1.0], [1.0], [1.0]),
        plain_terms().to_json(),
        BONDS[0]().to_json(),
    ]
    readers = [PaymentPattern.from_json, monthly_patterns_from_json,
               CashflowTerms.from_json, CatBond.from_json]
    for i, text in enumerate(texts):
        other = edited(text, lambda d: d.__setitem__("format_version", version))
        with pytest.raises(ValueError, match=f"format_version {version}"):
            readers[i](other)
        for j, read in enumerate(readers):
            if j != i:
                with pytest.raises(ValueError, match="not a risk_rs"):
                    read(text)

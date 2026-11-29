"""Contracts added to an IFRS 17 group within its cohort's year in Python
(`Ifrs17Group.add_contracts`, B72(b) and B73).

`validation/tests/reserving_ifrs17_add_contracts.rs` works the measurement
by hand in Rust; this checks the arguments, the averaged curve, the next
period's new-contracts line, the saved state and the errors.
"""

import pickle

import pytest

from prospicio.reserving import DiscountCurve, Ifrs17Group

COVER = {"premiums": [400.0, 0.0, 0.0, 0.0], "claims": [80.0] * 4}


def tail(v):
    return {k: x[1:] for k, x in v.items()}


def quarterly():
    return Ifrs17Group(COVER, 20.0, DiscountCurve.flat(0.04), coverage_units=[1.0] * 4, period_years=0.25)


def test_contracts_added_at_recognition_at_the_same_curve_are_one_group():
    g = quarterly()
    g.add_contracts({k: [x / 2 for x in v] for k, v in COVER.items()}, 10.0, DiscountCurve.flat(0.04), [0.5] * 4)
    once = Ifrs17Group(
        {k: [1.5 * x for x in v] for k, v in COVER.items()},
        30.0,
        DiscountCurve.flat(0.04),
        coverage_units=[1.0] * 4,
        period_years=0.25,
    )
    for k in ("csm", "present_value", "risk_adjustment"):
        assert g.balances[k] == pytest.approx(once.balances[k], abs=1e-9)


def test_a_later_addition_shows_on_the_next_period_and_averages_the_curve():
    g = quarterly()
    g.roll_forward(g.as_expected(), tail(COVER), 15.0)
    csm = g.balances["csm"]
    six = DiscountCurve.flat(0.06)
    g.add_contracts(COVER, 20.0, six, [1.0] * 4)
    assert g.balances["csm"] > csm
    curve = g.locked_in_curve
    step = curve.factor(0.5) / curve.factor(0.25)
    assert six.factor(0.25) < step < DiscountCurve.flat(0.04).factor(0.25)

    year = g.roll_forward(g.as_expected(), {"claims": [160.0, 160.0, 80.0]}, 25.0)
    rows = year["by_component"]
    k = rows["line"].index("new_contracts")
    assert rows["risk_adjustment"][k] == pytest.approx(20.0)
    v = [six.factor(0.25 * (j + 1)) for j in range(4)]
    assert rows["present_value"][k] == pytest.approx(-400.0 + 80.0 * sum(v))
    assert rows["csm"][k] == pytest.approx(-(rows["present_value"][k] + 20.0))
    assert rows["csm"][k] > 0.0


def test_the_state_after_an_addition_pickles():
    g = quarterly()
    g.add_contracts(COVER, 20.0, DiscountCurve.flat(0.05), [1.0] * 4)
    back = pickle.loads(pickle.dumps(g))
    assert back.to_json() == g.to_json()
    assert back.locked_in_curve.rates == g.locked_in_curve.rates


def test_additions_that_break_the_rules_fail():
    g = quarterly()
    with pytest.raises(ValueError, match="coverage_units"):
        g.add_contracts(COVER, 20.0, DiscountCurve.flat(0.04), [1.0] * 3)
    annual = Ifrs17Group(COVER, 20.0, DiscountCurve.flat(0.04))
    annual.roll_forward(annual.as_expected(), tail(COVER), 15.0)
    with pytest.raises(ValueError, match="cohort's year"):
        annual.add_contracts(COVER, 20.0, DiscountCurve.flat(0.04), [1.0] * 4)

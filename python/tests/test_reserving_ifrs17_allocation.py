"""The allocations of insurance finance income or expense under the OCI
option in Python: an effective yield and projected crediting rates (B132(a)).

`validation/tests/reserving_ifrs17_example_15.rs` checks IFRS 17 Example 15
in Rust; this checks the arguments, the rates, the saved state and the errors.
"""

import json
import pickle

import pytest

from prospicio.reserving import DiscountCurve, Ifrs17Group

EXAMPLE_15 = {"premiums": [1500.0, 0.0, 0.0], "claims": [0.0, 0.0, 1890.0]}
REVISED = {"premiums": [1500.0, 0.0, 0.0], "claims": [0.0, 0.0, 1802.0]}


def group(allocation, crediting_rates=None):
    return Ifrs17Group(
        EXAMPLE_15,
        0.0,
        DiscountCurve.flat(0.10),
        oci=True,
        allocation=allocation,
        crediting_rates=crediting_rates,
    )


def first_year(g, crediting_rates=None):
    return g.roll_forward(
        {"premiums": 1500.0},
        {"claims": [0.0, 1802.0]},
        0.0,
        current_curve=DiscountCurve.flat(0.05),
        financial_revision=REVISED,
        crediting_rates=crediting_rates,
    )


def profit(year):
    bc = year["by_component"]
    return year["finance_expenses_in_profit"] - bc["csm"][bc["line"].index("finance_expenses")]


def test_example_15a_the_effective_yield():
    g = group("effective_yield")
    assert g.allocation_rates == pytest.approx([0.10] * 3)
    y1 = first_year(g)
    assert profit(y1) == pytest.approx(142.0, abs=0.5)
    assert y1["closing"]["present_value_allocated"] == pytest.approx(1562.0, abs=0.5)
    assert g.allocation_rates == pytest.approx([0.07409] * 2, abs=1e-5)
    y2 = g.roll_forward({}, {"claims": [1802.0]}, 0.0, current_curve=DiscountCurve.flat(0.05))
    assert profit(y2) == pytest.approx(116.0, abs=0.5)


def test_example_15b_the_projected_crediting_rates():
    g = group("projected_crediting", [0.08] * 3)
    y1 = first_year(g, [0.08, 0.08, 0.03])
    assert profit(y1) == pytest.approx(142.0, abs=0.5)
    k = (1 + g.allocation_rates[0]) / 1.08
    assert k == pytest.approx(1.0184, abs=1e-4)
    y2 = g.roll_forward({}, {"claims": [1802.0]}, 0.0, current_curve=DiscountCurve.flat(0.05))
    assert profit(y2) == pytest.approx(156.0, abs=0.5)
    y3 = g.roll_forward({"claims": 1802.0}, {"claims": []}, 0.0)
    assert profit(y3) == pytest.approx(84.0, abs=0.5)
    oci = sum(y["finance_expenses_in_oci"] for y in (y1, y2, y3))
    assert oci == pytest.approx(0.0, abs=1e-9)


def test_the_locked_in_allocation_is_the_default():
    g = Ifrs17Group(EXAMPLE_15, 0.0, DiscountCurve.flat(0.10), oci=True)
    assert g.allocation_rates == []
    b = g.balances
    assert b["present_value_allocated"] == b["present_value_locked_in"]


def test_an_allocated_group_is_saved_and_pickled():
    g = group("projected_crediting", [0.08] * 3)
    first_year(g, [0.08, 0.08, 0.03])
    state = json.loads(g.to_json())
    assert state["options"]["allocation"] == "projected_crediting"
    for h in (Ifrs17Group.from_json(g.to_json()), pickle.loads(pickle.dumps(g))):
        assert h.allocation_rates == g.allocation_rates
        assert h.balances == g.balances


def test_the_allocations_are_checked():
    with pytest.raises(ValueError, match="effective_yield"):
        Ifrs17Group(EXAMPLE_15, 0.0, DiscountCurve.flat(0.10), oci=True, allocation="constant")
    with pytest.raises(ValueError, match="OCI option"):
        Ifrs17Group(EXAMPLE_15, 0.0, DiscountCurve.flat(0.10), allocation="effective_yield")
    with pytest.raises(ValueError, match="crediting rates"):
        group("projected_crediting")
    with pytest.raises(ValueError, match="crediting rates"):
        first_year(group("effective_yield"), [0.0, 0.0, 0.0])

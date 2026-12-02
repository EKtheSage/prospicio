"""Set-off and default factor bindings (prospicio.reinsurance.Setoff,
DefaultFactor, Panel.with_setoff, .setoff, .with_factor and .factor_model,
#1243). Expected values are the Rust doc example's, worked by hand from
docs/design/reinsurer-default.md decision (c), or, for the seeded Student t
and Clayton draws, computed once from the Rust core and written here (the R
and JavaScript tests carry the same numbers)."""

import json
import math
import pickle
import sys

import pytest

from prospicio.reinsurance import (
    DefaultFactor,
    Layer,
    Panel,
    Payout,
    Reinsurer,
    Setoff,
    Tower,
)


def draws(pd, *key):
    return list(pd.marginal(list(key)).draws)


def two_layers():
    """A loss of 15: "A" (10 xs 10, a reinstatement at 100% of 4) cedes 5
    and owes 2; "B" (20 xs 30) cedes nothing."""
    tower = Tower(
        [
            Layer("A", 10.0, 10.0, premium=4.0, reinstatement_rates=[1.0]),
            Layer("B", 20.0, 30.0, premium=6.0, reinstatement_rates=[1.0]),
        ]
    )
    return tower.apply_annual([15.0])


def certain_panel():
    """Re A certainly defaults and recovers nothing, writing both layers."""
    return Panel([Reinsurer("Re A", 1.0, 0.0)]).with_line("Re A", "A", 1.0).with_line("Re A", "B", 1.0)


def credit(panel, years):
    return draws(panel.apply(years, seed=7), "credit_loss", "A")[0] + draws(
        panel.apply(years, seed=7), "credit_loss", "B"
    )[0]


def test_the_rust_doc_example():
    layer = Layer("10x10", 10.0, 10.0, premium=4.0, reinstatement_rates=[1.0])
    years = Tower([layer]).apply_annual([15.0])
    panel = Panel([Reinsurer("Re A", 1.0, 0.0)]).with_line("Re A", "10x10", 1.0)
    assert draws(panel.apply(years, seed=7), "credit_loss", "10x10") == [5.0]
    after = panel.with_setoff(Setoff.per_layer().with_reinstatement_premium()).apply(years, seed=7)
    assert draws(after, "credit_loss", "10x10") == [3.0]  # the ceded 5 less the 2 owed


def test_per_layer_and_counterparty_set_off_differently():
    years = two_layers()
    panel = certain_panel()
    assert credit(panel, years) == 5.0
    # Per layer: A owes 2 against its 5; B's unpaid 3 has nothing to set
    # off on B. Counterparty: 5 - (2 + 3) = 0.
    per = Setoff.per_layer().with_reinstatement_premium().with_unpaid_premium("B", 3.0)
    across = Setoff.counterparty().with_reinstatement_premium().with_unpaid_premium("B", 3.0)
    assert credit(panel.with_setoff(per), years) == 3.0
    assert credit(panel.with_setoff(across), years) == 0.0
    # Nothing counted is no set-off; an unpaid premium on A alone owes 1.
    assert credit(panel.with_setoff(Setoff.per_layer()), years) == 5.0
    assert credit(panel.with_setoff(Setoff.per_layer().with_unpaid_premium("A", 1.0)), years) == 4.0
    # A kind the result does not have counts as 0.
    for toggle in ("with_ceding_commissions", "with_brokerage", "with_profit_commissions", "with_no_claims_bonuses",
                   "with_swing_premium"):
        s = getattr(Setoff.per_layer().with_reinstatement_premium(), toggle)()
        assert credit(panel.with_setoff(s), years) == 3.0, toggle


def test_the_setoff_inspectors_and_value_semantics():
    s = (
        Setoff.counterparty()
        .with_no_claims_bonuses()
        .with_reinstatement_premium()
        .with_brokerage()
        .with_unpaid_premium("B", 3)
        .with_unpaid_premium("A", 1.5)
        .with_swing_paid("A", 2.0)
    )
    assert s.scope == "counterparty"
    # In the fixed order, not the order given.
    assert s.counts == ["reinstatement_premium", "brokerage", "no_claims_bonus"]
    assert list(s.unpaid_premiums.items()) == [("B", 3.0), ("A", 1.5)]
    assert s.swing_paid == {"A": 2.0}
    assert repr(s) == (
        'Setoff.counterparty().with_reinstatement_premium().with_brokerage()'
        '.with_no_claims_bonuses().with_unpaid_premium("B", 3.0)'
        '.with_unpaid_premium("A", 1.5).with_swing_paid("A", 2.0)'
    )
    # Each method returns a new set-off; the original is unchanged.
    base = Setoff.per_layer()
    assert base.with_brokerage().counts == ["brokerage"] and base.counts == []
    assert base.scope == "per_layer" and base.unpaid_premiums == {} and base.swing_paid == {}
    assert pickle.loads(pickle.dumps(s)) == s
    assert s != Setoff.counterparty() and s != "Setoff"
    all_kinds = (
        Setoff.per_layer()
        .with_reinstatement_premium()
        .with_swing_premium()
        .with_ceding_commissions()
        .with_brokerage()
        .with_profit_commissions()
        .with_no_claims_bonuses()
    )
    assert all_kinds.counts == [
        "reinstatement_premium",
        "swing_premium",
        "ceding_commission",
        "brokerage",
        "profit_commission",
        "no_claims_bonus",
    ]
    with pytest.raises(AttributeError):
        s.scope = "per_layer"


@pytest.mark.parametrize("method", ["with_unpaid_premium", "with_swing_paid"])
def test_setoff_amounts_are_checked(method):
    s = Setoff.per_layer()
    with pytest.raises(ValueError, match="needs a layer name"):
        getattr(s, method)("", 1.0)
    for bad in (-1.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="finite and non-negative"):
            getattr(s, method)("A", bad)
    with pytest.raises(ValueError, match="already has"):
        getattr(getattr(s, method)("A", 1.0), method)("A", 2.0)
    with pytest.raises(TypeError):
        getattr(s, method)("A", "1")
    assert getattr(s, method)("A", 0.0) is not None


def test_a_setoff_on_a_layer_the_tower_lacks_is_refused_on_apply():
    panel = certain_panel().with_setoff(Setoff.per_layer().with_unpaid_premium("C", 1.0))
    with pytest.raises(ValueError, match="C"):
        panel.apply(two_layers(), seed=7)
    with pytest.raises(TypeError):
        certain_panel().with_setoff("per_layer")


def eight_years():
    return Tower([Layer("10x10", 10.0, 10.0)]).apply_annual([5.0, 12.0, 15.0, 18.0, 20.0, 25.0, 30.0, 40.0])


def factor_panel():
    return (
        Panel([Reinsurer("Re A", 0.3, 0.4, correlation=0.5), Reinsurer("Re B", 0.2, 0.2, correlation=0.3, collateral=1.0)])
        .with_line("Re A", "10x10", 0.6)
        .with_line("Re B", "10x10", 0.4)
    )


# Computed once from the Rust core (seed 7), as the R and JavaScript tests.
FACTOR_DEFAULTS = {
    "gaussian": ([0, 0, 0, 1, 1, 1, 1, 0], [0] * 8),
    "student_t": ([0, 0, 1, 0, 0, 1, 1, 1], [0, 0, 0, 0, 0, 0, 1, 1]),
    "clayton": ([0, 0, 0, 0, 0, 1, 1, 1], [0, 0, 0, 0, 0, 0, 1, 1]),
}


@pytest.mark.parametrize(
    "factor",
    [DefaultFactor.gaussian(), DefaultFactor.student_t(4.0), DefaultFactor.clayton(2.0)],
    ids=["gaussian", "student_t", "clayton"],
)
def test_seeded_factor_draws_match_the_core(factor):
    years = eight_years()
    ceded = draws(years, "ceded", "10x10")
    panel = factor_panel().with_factor(factor)
    assert panel.factor_model == factor
    by = panel.by_reinsurer(years, seed=7)
    a, b = FACTOR_DEFAULTS[factor.kind]
    assert draws(by, "default", "Re A") == a
    assert draws(by, "default", "Re B") == b
    # The credit loss follows by hand: (1 - 0.4) 0.6 X for Re A and
    # (1 - 0.2) (0.4 X - 1)^+ for Re B in the years each defaults.
    want = [
        da * 0.6 * 0.6 * x + db * 0.8 * max(0.4 * x - 1.0, 0.0) for da, db, x in zip(a, b, ceded)
    ]
    assert draws(panel.apply(years, seed=7), "credit_loss", "10x10") == pytest.approx(want, abs=1e-12)
    # A one-period payout draws as apply does, under any factor.
    payout = panel.apply_payout(years, Payout([1.0]), seed=7)
    assert draws(payout, "credit_loss", "10x10") == draws(panel.apply(years, seed=7), "credit_loss", "10x10")


def test_the_gaussian_factor_is_no_factor():
    years = eight_years()
    plain = factor_panel()
    assert plain.factor_model == DefaultFactor.gaussian()
    gauss = plain.with_factor(DefaultFactor.gaussian())
    assert list(gauss.apply(years, seed=3).marginal(["credit_loss", "10x10"]).draws) == list(
        plain.apply(years, seed=3).marginal(["credit_loss", "10x10"]).draws
    )
    # The Gaussian writes nothing and leaves the panel's version at 1.
    assert gauss.to_json() == plain.to_json()
    assert json.loads(gauss.to_json())["format_version"] == 1


def test_the_json_carries_the_factor_and_the_setoff():
    t = factor_panel().with_factor(DefaultFactor.student_t(4.0))
    # As Rust's Panel::to_json writes it.
    assert t.to_json() == (
        '{"factor":{"df":4.0,"kind":"student_t"},"format":"risk_rs.panel","format_version":3,'
        '"lines":[{"layer":"10x10","line":0.6,"reinsurer":"Re A"},{"layer":"10x10","line":0.4,"reinsurer":"Re B"}],'
        '"reinsurers":[{"collateral":0.0,"correlation":0.5,"name":"Re A","probability":0.3,"recovery":0.4},'
        '{"collateral":1.0,"correlation":0.3,"name":"Re B","probability":0.2,"recovery":0.2}]}'
    )
    c = json.loads(factor_panel().with_factor(DefaultFactor.clayton(2.0)).to_json())
    assert c["factor"] == {"kind": "clayton", "theta": 2.0} and c["format_version"] == 3
    s = Setoff.counterparty().with_brokerage().with_unpaid_premium("10x10", 2.0).with_swing_paid("10x10", 1.0)
    doc = json.loads(factor_panel().with_setoff(s).to_json())
    assert doc["format_version"] == 2
    assert doc["setoff"] == {
        "scope": "counterparty",
        "counts": ["brokerage"],
        "unpaid_premiums": [{"layer": "10x10", "amount": 2.0}],
        "swing_paid": [{"layer": "10x10", "amount": 1.0}],
    }
    # Read back, and pickled, the panel keeps both.
    both = factor_panel().with_setoff(s).with_factor(DefaultFactor.clayton(2.0))
    for back in (Panel.from_json(both.to_json()), pickle.loads(pickle.dumps(both))):
        assert back.setoff == s
        assert back.factor_model == DefaultFactor.clayton(2.0)
    assert factor_panel().setoff is None


def test_factor_inspectors_and_errors():
    g, t, c = DefaultFactor.gaussian(), DefaultFactor.student_t(4), DefaultFactor.clayton(0.5)
    assert (g.kind, g.df, g.theta) == ("gaussian", None, None)
    assert (t.kind, t.df, t.theta) == ("student_t", 4.0, None)
    assert (c.kind, c.df, c.theta) == ("clayton", None, 0.5)
    assert [repr(f) for f in (g, t, c)] == [
        "DefaultFactor.gaussian()",
        "DefaultFactor.student_t(4.0)",
        "DefaultFactor.clayton(0.5)",
    ]
    for f in (g, t, c):
        assert pickle.loads(pickle.dumps(f)) == f
    assert t != DefaultFactor.student_t(5.0) and t != c and g != "gaussian"
    # The boundaries are taken; just below them, and non-finite values, are not.
    assert DefaultFactor.student_t(0.25).df == 0.25
    assert DefaultFactor.clayton(2.2250738585072014e-308).theta == 2.2250738585072014e-308
    for bad in (0.24, 0.0, -1.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="df"):
            DefaultFactor.student_t(bad)
    for bad in (0.0, -1.0, 1e-310, math.nan, math.inf):
        with pytest.raises(ValueError, match="theta"):
            DefaultFactor.clayton(bad)
    with pytest.raises(TypeError):
        DefaultFactor.student_t("4")
    with pytest.raises(TypeError):
        factor_panel().with_factor("student_t")


@pytest.mark.parametrize("bad", [True, "2", b"2", None, 2 + 0j, [2.0]])
def test_amounts_and_parameters_refuse_booleans_text_and_bytes(bad):
    for call, name in (
        (lambda: Setoff.per_layer().with_unpaid_premium("10x10", bad), "amount"),
        (lambda: Setoff.per_layer().with_swing_paid("10x10", bad), "amount"),
        (lambda: DefaultFactor.student_t(bad), "df"),
        (lambda: DefaultFactor.clayton(bad), "theta"),
    ):
        with pytest.raises(TypeError, match="expected an int or a float") as raised:
            call()
        # pyo3 names the argument in a note, carried from Python 3.11.
        if sys.version_info >= (3, 11):
            assert f"while processing '{name}'" in raised.value.__notes__


def test_amounts_and_parameters_refuse_numpy_booleans_complex_and_0d_arrays():
    np = pytest.importorskip("numpy")
    for bad in (np.True_, np.array(True), np.array("2"), np.array(2.0), np.complex64(2 + 1j)):
        for call in (
            lambda: Setoff.per_layer().with_unpaid_premium("10x10", bad),
            lambda: Setoff.per_layer().with_swing_paid("10x10", bad),
            lambda: DefaultFactor.student_t(bad),
            lambda: DefaultFactor.clayton(bad),
        ):
            with pytest.raises(TypeError, match="expected an int or a float"):
                call()
    with pytest.raises(OverflowError):
        DefaultFactor.student_t(10**400)


def test_amounts_and_parameters_take_ints_and_numpy_scalars():
    np = pytest.importorskip("numpy")
    s = Setoff.per_layer().with_unpaid_premium("A", 2).with_swing_paid("B", np.float32(1.5))
    assert s.unpaid_premiums == {"A": 2.0} and s.swing_paid == {"B": 1.5}
    assert DefaultFactor.student_t(np.int64(4)) == DefaultFactor.student_t(4.0)
    assert DefaultFactor.clayton(2).theta == 2.0


@pytest.mark.filterwarnings("ignore:The .generic. unit for NumPy timedelta:DeprecationWarning")
def test_durations_are_not_amounts_or_parameters():
    np = pytest.importorskip("numpy")
    for bad in (np.timedelta64(4), np.timedelta64(4, "ns"), np.array(4.0), np.ma.masked):
        for call in (
            lambda: Setoff.per_layer().with_unpaid_premium("10x10", bad),
            lambda: Setoff.per_layer().with_swing_paid("10x10", bad),
            lambda: DefaultFactor.student_t(bad),
            lambda: DefaultFactor.clayton(bad),
        ):
            with pytest.raises(TypeError, match="expected an int or a float"):
                call()
    # The numeric controls: NumPy integers and floats are taken.
    s = Setoff.per_layer().with_unpaid_premium("A", np.int64(4)).with_swing_paid("B", np.float64(4.0))
    assert s.unpaid_premiums == {"A": 4.0} and s.swing_paid == {"B": 4.0}
    assert DefaultFactor.student_t(np.uint8(4)).df == 4.0
    assert DefaultFactor.clayton(np.float32(4.0)).theta == 4.0


def test_the_toggles_are_named_as_the_issue_names_them():
    s = Setoff.per_layer().with_reinstatement_premium().with_swing_premium()
    assert s.counts == ["reinstatement_premium", "swing_premium"]
    assert not hasattr(Setoff, "with_reinstatement_premiums")

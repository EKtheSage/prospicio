"""Reinsurer default over a long payout (prospicio.reinsurance.Payout,
Panel.apply_payout and Panel.by_reinsurer_payout, #1231): a one-period
payout drawing as apply and by_reinsurer do, bit for bit, per-layer patterns
with collateral on what is still unpaid, the credit loss's mean against the
closed form, a pattern that sums to 1 only within the tolerance, and the
errors."""

import math
import pickle

import pytest

from prospicio.aggregate import EventSet
from prospicio.reinsurance import Layer, Panel, Payout, Reinsurer, Tower


def draws(pd, *key):
    return list(pd.marginal(list(key)).draws)


def same(a, b):
    """Two results with the same components and the same bits."""
    assert a.components() == b.components()
    for key in a.components():
        assert draws(a, *key) == draws(b, *key), key


def tower():
    return Tower([Layer("A", 10.0, 10.0), Layer("B", 20.0, 20.0)])


def test_one_period_draws_as_apply_bit_for_bit():
    gross = [float((37 * i) % 61) for i in range(400)]
    years = tower().apply_annual(gross)
    panel = (
        Panel(
            [
                Reinsurer("Re A", 0.2, 0.4, collateral=3.0, correlation=0.3),
                Reinsurer("Re B", 0.35, 0.1, correlation=0.5),
            ]
        )
        .with_line("Re A", "A", 0.7)
        .with_line("Re B", "A", 0.3)
        .with_line("Re A", "B", 0.5)
        .with_line("Re B", "B", 0.5)
    )
    for payout in (Payout([1.0]), Payout([1.0]).with_layer("B", [1.0])):
        for seed in (0, 11):
            same(panel.apply_payout(years, payout, seed=seed), panel.apply(years, seed=seed))
            same(
                panel.by_reinsurer_payout(years, payout, seed=seed),
                panel.by_reinsurer(years, seed=seed),
            )


def test_certain_default_owes_everything_in_period_one():
    years = Tower([Layer("10x10", 10.0, 10.0)]).apply_annual([15.0, 30.0])
    panel = Panel([Reinsurer("Re A", 1.0, 0.0)]).with_line("Re A", "10x10", 1.0)
    after = panel.apply_payout(years, Payout([0.25, 0.75]), seed=7)
    assert draws(after, "credit_loss", "10x10") == [5.0, 10.0]
    assert draws(after, "recovered", "10x10") == [0.0, 0.0]
    by = panel.by_reinsurer_payout(years, Payout([0.25, 0.75]), seed=7)
    assert draws(by, "default", "Re A") == [1.0, 1.0]
    assert draws(by, "exposure", "Re A") == [5.0, 10.0]


# Every year cedes 10 to A (paid 0.6, 0.4) and 20 to B (paid 0.1, 0.2, 0.3,
# 0.4), so what is unpaid from period k on is E_k = [30, 22, 14, 8]; the
# collateral of 10 covers all of period 4's.
P, R, C = 0.3, 0.4, 10.0
EXPOSURE = [30.0, 0.4 * 10 + 0.9 * 20, 0.7 * 20, 0.4 * 20]
N_YEARS = 20_000


def payout_ab():
    return Payout([0.6, 0.4]).with_layer("B", [0.1, 0.2, 0.3, 0.4])


def panel_ab():
    return (
        Panel([Reinsurer("Re A", P, R, collateral=C)])
        .with_line("Re A", "A", 1.0)
        .with_line("Re A", "B", 1.0)
    )


def test_per_layer_patterns_with_collateral_on_the_unpaid_tail():
    years = tower().apply_annual([40.0] * N_YEARS)
    after = panel_ab().apply_payout(years, payout_ab(), seed=5)
    by = panel_ab().by_reinsurer_payout(years, payout_ab(), seed=5)
    owed = [max(e - C, 0.0) for e in EXPOSURE]
    loss = draws(by, "credit_loss", "Re A")
    exposure = draws(by, "exposure", "Re A")
    default = draws(by, "default", "Re A")
    # Each year either never defaults (owing E_1 - C) or defaults in one
    # period k and owes (E_k - C)^+, losing (1 - R) of it.
    for x, e, d in zip(loss, exposure, default):
        assert d in (0.0, 1.0)
        assert any(math.isclose(e, o, abs_tol=1e-12) for o in owed), e
        assert math.isclose(x, d * (1 - R) * e, abs_tol=1e-12), (x, e, d)
    # A default in period 4 owes 8, under the collateral: a default with no
    # credit loss.
    assert any(d == 1.0 and x == 0.0 for x, d in zip(loss, default))
    # The layers' credit losses add up to the reinsurer's, and none exceeds
    # its ceded loss.
    a, b = draws(after, "credit_loss", "A"), draws(after, "credit_loss", "B")
    for x, la, lb in zip(loss, a, b):
        assert math.isclose(la + lb, x, rel_tol=1e-12, abs_tol=1e-12)
        assert 0.0 <= la <= 10.0 and 0.0 <= lb <= 20.0
    for layer, ceded in (("A", 10.0), ("B", 20.0)):
        recovered = draws(after, "recovered", layer)
        credit = draws(after, "credit_loss", layer)
        assert all(math.isclose(r + c, ceded, abs_tol=1e-12) for r, c in zip(recovered, credit))

    # Means against the closed form: the reinsurer first defaults in period
    # k with probability (1 - p)**(k - 1) p.
    first = [(1 - P) ** k * P for k in range(4)]
    losses = [(1 - R) * o for o in owed]
    expected = sum(f * x for f, x in zip(first, losses))
    second = sum(f * x * x for f, x in zip(first, losses))
    se = math.sqrt((second - expected**2) / N_YEARS)
    assert abs(sum(loss) / N_YEARS - expected) <= 4 * se, (sum(loss) / N_YEARS, expected, se)
    p_default = 1 - (1 - P) ** 4
    se = math.sqrt(p_default * (1 - p_default) / N_YEARS)
    assert abs(sum(default) / N_YEARS - p_default) <= 4 * se

    # Period 1 draws as by_reinsurer does, so the later periods only add
    # defaults.
    one_year = draws(panel_ab().by_reinsurer(years, seed=5), "default", "Re A")
    assert all(d >= y for d, y in zip(default, one_year))
    assert sum(default) > sum(one_year)


def test_a_pattern_summing_just_over_one_never_recovers_less_than_nothing():
    years = Tower([Layer("big", 1e9, 0.0)]).apply_annual([2e9] * 2_000)
    panel = Panel([Reinsurer("Re A", 0.5, 0.0)]).with_line("Re A", "big", 1.0)
    after = panel.apply_payout(years, Payout([0.0, 0.6, 0.4000000005]), seed=1)
    recovered = draws(after, "recovered", "big")
    credit = draws(after, "credit_loss", "big")
    assert min(recovered) >= 0.0
    assert max(credit) <= 1e9
    # Defaults in period 2 owe everything (nothing is paid in period 1).
    assert credit.count(1e9) > 0


def test_getters_repr_and_pickle():
    payout = payout_ab()
    assert payout.shares == [0.6, 0.4]
    assert payout.layers == {"B": [0.1, 0.2, 0.3, 0.4]}
    assert payout.periods == 4
    assert Payout([1.0]).periods == 1
    assert Payout([1.0]).layers == {}
    assert repr(payout) == 'Payout([0.6, 0.4]).with_layer("B", [0.1, 0.2, 0.3, 0.4])'
    # with_layer leaves the payout it was called on as it was.
    base = Payout([1.0])
    base.with_layer("A", [0.5, 0.5])
    assert base.layers == {}
    back = pickle.loads(pickle.dumps(payout))
    assert repr(back) == repr(payout)
    years = tower().apply_annual([float(i % 50) for i in range(300)])
    same(
        panel_ab().apply_payout(years, back, seed=2),
        panel_ab().apply_payout(years, payout, seed=2),
    )


def test_the_errors():
    with pytest.raises(ValueError, match="at least one period"):
        Payout([])
    for bad in ([-0.1, 1.1], [math.nan], [math.inf], [0.5, math.nan, 0.5]):
        with pytest.raises(ValueError, match="finite and non-negative"):
            Payout(bad)
    for bad in ([0.5, 0.4], [0.5, 0.5 + 1e-6]):
        with pytest.raises(ValueError, match="sum to 1"):
            Payout(bad)
    Payout([0.5, 0.5 + 1e-12])  # within the tolerance
    for bad in ("ab", None, 1.0, [1.0, "x"]):
        with pytest.raises(TypeError):
            Payout(bad)
    with pytest.raises(ValueError, match="layer name"):
        Payout([1.0]).with_layer("", [1.0])
    with pytest.raises(ValueError, match="already has a pattern"):
        Payout([1.0]).with_layer("A", [1.0]).with_layer("A", [0.5, 0.5])
    with pytest.raises(ValueError, match="sum to 1"):
        Payout([1.0]).with_layer("A", [0.5])
    with pytest.raises(ValueError, match="finite and non-negative"):
        Payout([1.0]).with_layer("A", [math.nan, 1.0])

    years = tower().apply_annual([15.0, 30.0])
    panel = panel_ab()
    unknown = Payout([1.0]).with_layer("Z", [0.5, 0.5])
    with pytest.raises(ValueError, match="not a layer"):
        panel.apply_payout(years, unknown)
    with pytest.raises(ValueError, match="not a layer"):
        panel.by_reinsurer_payout(years, unknown)
    term = tower().apply_term([EventSet.from_years([[15.0]]), EventSet.from_years([[25.0]])])
    with pytest.raises(ValueError):
        panel.apply_payout(term, payout_ab())
    with pytest.raises(ValueError):
        panel.by_reinsurer_payout(term, payout_ab())
    with pytest.raises(ValueError):
        panel.apply_payout(panel.apply(years), payout_ab())
    with pytest.raises(TypeError):
        panel.apply_payout(years, [0.5, 0.5])
    with pytest.raises(TypeError):
        panel.by_reinsurer_payout(years, None)
    with pytest.raises(OverflowError):
        panel.apply_payout(years, payout_ab(), seed=-1)
    with pytest.raises(OverflowError):
        panel.by_reinsurer_payout(years, payout_ab(), seed=2**64)

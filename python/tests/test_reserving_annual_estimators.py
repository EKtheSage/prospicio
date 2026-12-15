"""The annual reserve uses the same age settings for every booking (#1399)."""

import pytest

from helpers import dataset
from prospicio.reserving import (
    Benktander,
    BornhuetterFerguson,
    CapeCod,
    ChainLadder,
    ExpectedLoss,
    MackBootstrap,
    OdpBootstrap,
    Triangle,
)


@pytest.mark.parametrize("engine", [MackBootstrap, OdpBootstrap])
def test_selected_opening_and_annual_views(engine):
    tri = dataset("genins")
    selection = {
        12: {"average": "simple", "n_periods": 5, "drop_high": 1, "drop_low": 1},
        24: {"average": "regression"},
    }
    method = ChainLadder(exclude=[("link", 2007, 12)])
    boot = engine(n_sims=40, seed=1399)
    expected = method.fit(tri, "values", by_age=selection)
    assert expected.ultimate != method.fit(tri, "values").ultimate
    one = boot.one_year(tri, "values", method, by_age=selection)
    many = boot.multi_year(tri, "values", method, 3, by_age=selection)
    assert one.opening_ultimate == many.opening_ultimate == expected.ultimate
    assert [row[:10] for row in many.cdr.draw_matrix()] == one.cdr.draw_matrix()
    for bad in [{120: {}}, {12: {"average": "geometric"}}]:
        with pytest.raises(ValueError):
            boot.one_year(tri, "values", method, by_age=bad)
        with pytest.raises(ValueError):
            boot.multi_year(tri, "values", method, 2, by_age=bad)


@pytest.mark.parametrize("engine", [MackBootstrap, OdpBootstrap])
def test_exposure_methods_use_the_selected_cumulative_factors(engine):
    tri = Triangle.from_long(
        [2020] * 4 + [2021] * 3 + [2022] * 2 + [2023],
        [12, 24, 36, 48, 12, 24, 36, 12, 24, 12],
        {"paid": [100, 150, 165, 170, 110, 170, 180, 120, 175, 130], "premium": [250] * 10},
    )
    selection = {12: {"average": "simple"}, 24: {"average": "regression"}}
    # Latest to ultimate, from the paid observations above.
    last = 170 / 165
    middle = last * (150 * 165 + 170 * 180) / (150**2 + 170**2)
    first = middle * (150 / 100 + 170 / 110 + 175 / 120) / 3
    paid = [170, 180, 175, 130]
    factors = [1, last, middle, first]
    cape = sum(paid) / sum(250 / c for c in factors)
    boot = engine(n_sims=16, seed=810)
    for method, ratio, iterations in [
        (ExpectedLoss(0.7), 0.7, 0),
        (BornhuetterFerguson(0.7), 0.7, 1),
        (Benktander(0.7, n_iters=2), 0.7, 2),
        (CapeCod(), cape, 1),
    ]:
        expected = [250 * ratio] * 4
        for _ in range(iterations):
            expected = [x + (1 - 1 / c) * u for x, c, u in zip(paid, factors, expected)]
        options = {"exposure": "premium", "by_age": selection}
        one = boot.one_year(tri, "paid", method, **options)
        many = boot.multi_year(tri, "paid", method, 2, **options)
        assert one.opening_ultimate == pytest.approx(expected, rel=1e-12)
        assert one.opening_ultimate == many.opening_ultimate
        assert one.cdr.draw_matrix() == [row[:4] for row in many.cdr.draw_matrix()]


@pytest.mark.parametrize("engine", [MackBootstrap, OdpBootstrap])
def test_each_closing_ultimate_uses_the_updated_window_and_ranked_links(engine):
    tri = dataset("genins")
    selection = {
        24: {"average": "simple", "n_periods": 3, "drop_high": 1},
        36: {"average": "regression"},
    }
    boot = engine(n_sims=8, seed=714)
    # With every booked factor fixed to one, the booked ultimate equals
    # the latest observation. Keep the simulated factors unchanged so the
    # two bookings see the very same new diagonals.
    latest = ChainLadder(ldf={age: 1.0 for age in range(12, 120, 12)}, ldf_kind="ldf")
    seen = boot.multi_year(tri, "values", latest, 2, bootstrap_ldf=False, by_age=selection)
    fit = boot.multi_year(tri, "values", ChainLadder(), 2, by_age=selection)
    for observed, result in zip(seen.cumulative_cdr.draw_matrix(), fit.cumulative_cdr.draw_matrix()):
        rows = [row[:10 - i] for i, row in enumerate(tri.values[0][0])]
        for t in range(2):
            for i in range(t + 1, 10):
                rows[i].append(seen.opening_ultimate[i] - observed[t * 10 + i])
            factors = []
            for j in range(9):
                pairs = [(x[j], x[j + 1]) for x in rows if len(x) > j + 1]
                if j == 1:
                    ratios = sorted(b / a for a, b in pairs[-3:])
                    factors.append((ratios[0] + ratios[1]) / 2)
                elif j == 2:
                    factors.append(sum(a * b for a, b in pairs) / sum(a * a for a, _ in pairs))
                else:
                    factors.append(sum(b for _, b in pairs) / sum(a for a, _ in pairs))
            for i, values in enumerate(rows):
                ultimate = values[-1]
                for factor in factors[len(values) - 1:]:
                    ultimate *= factor
                booked = fit.opening_ultimate[i] - result[t * 10 + i]
                assert booked == pytest.approx(ultimate, rel=1e-12)


@pytest.mark.parametrize("process", ["gamma", "none"])
def test_resampled_zero_start_is_reported_at_every_horizon(process):
    tri = Triangle.from_long(
        [2018] * 3 + [2019] * 2 + [2020],
        [12, 24, 36, 12, 24, 12],
        {"paid": [1, 2, 3, 2, 0, 3]},
    )
    selection = {12: {"average": "simple"}}
    method = ChainLadder()
    assert method.fit(tri, "paid", by_age=selection).ldf == [1.0, 1.5]
    boot = OdpBootstrap(n_sims=4, seed=11, process=process)
    for call, args in [
        (boot.fit, ()),
        (boot.one_year, (method,)),
        (boot.multi_year, (method, 2)),
    ]:
        with pytest.raises(ValueError, match="4 of 4 simulations.*resampled link starts at zero") as err:
            call(tri, "paid", *args, by_age=selection)
        assert "tail" not in str(err.value)


def test_process_shape_overflow_is_an_error_instead_of_a_panic():
    tri = Triangle.from_long(
        [2018] * 3 + [2019] * 2 + [2020],
        [12, 24, 36, 12, 24, 12],
        {"paid": [1e-20, 2e-20, 3e-20, 1e-20, 3e-20, 1e300]},
    )
    boot = OdpBootstrap(n_sims=1, seed=11)
    with pytest.raises(ValueError, match="1 of 1 simulations.*gamma shape"):
        boot.one_year(tri, "paid", ChainLadder())

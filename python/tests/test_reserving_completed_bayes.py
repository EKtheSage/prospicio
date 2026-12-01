"""The completed triangle of the Bayesian models (issue #1247,
docs/design/reserving-v02.md decision 38): ``cell_levels`` and
``fit(cells=True)`` on ``BayesOdp``, and ``completed`` on its fits, the
Python wrappers of src/completed/bayes_tests.rs."""

import math
import warnings

import pytest
from helpers import VALIDATION, dataset, read_csv
from prospicio.reserving import (
    BayesBf,
    BayesBfNormalised,
    BayesOdp,
    HierarchicalBf,
    Meyers,
    NotSupportedError,
    Triangle,
)


def quick(**kwargs):
    """A short sampler: the tests compare a fit with itself."""
    return BayesOdp(chains=2, tune=200, draws=200, n_sims=400, seed=5, **kwargs)


def fit(model, tri, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # short chains may miss a threshold
        return model.fit(tri, "values", **kwargs)


def test_bayes_odp_keeps_each_cells_summary_without_the_draws():
    tri = dataset("raa")
    model = quick()
    assert model.cell_levels == [0.05, 0.5, 0.95]
    plain = fit(model, tri)
    kept = fit(model, tri, cells=True)
    assert plain.cells is None
    assert kept.cells.dims == ["origin", "development"]
    assert plain.ultimate_draws() == kept.ultimate_draws()
    full = plain.completed(tri, "values")
    assert full.levels == [0.05, 0.5, 0.95]
    assert full.n_sims == 400
    other = kept.completed(tri, "values")
    for a, b in zip(full.std_dev, other.std_dev):
        assert a == pytest.approx(b, nan_ok=True)
    for o, row in enumerate(full.status):
        assert row[-1] == ("observed" if o == 0 else "projected")
    with pytest.raises(ValueError, match="cell_levels"):
        plain.completed(tri, "values", levels=[0.995])
    assert not math.isnan(kept.completed(tri, "values", levels=[0.995]).percentiles[9][9][0])
    none = fit(quick(cell_levels=[]), tri)
    assert none.ultimate_draws() == plain.ultimate_draws()
    with pytest.raises(NotSupportedError):
        none.completed(tri, "values")
    with pytest.raises(ValueError, match="cell_levels"):
        quick(cell_levels=[1.5])


def test_bayes_odp_over_segments_completes_one_segment():
    rows = read_csv(VALIDATION / "data" / "raa.csv")
    n = len(rows)
    both = Triangle.from_long(
        [int(r["origin"]) for r in rows] * 2,
        [int(r["development"]) for r in rows] * 2,
        {"values": [float(r["value"]) for r in rows] + [2 * float(r["value"]) for r in rows]},
        keys={"lob": ["a"] * n + ["b"] * n},
    )
    model = quick(dependence="rank_correlation", spearman=[[1.0, 0.6], [0.6, 1.0]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = model.fit_segments(both, "values")
        kept = model.fit_segments(both, "values", cells=True)
    assert plain.cells is None
    assert kept.cells.dims == ["lob", "origin", "development"]
    with pytest.raises(ValueError, match="segment"):
        plain.completed(both, "values")
    b = both.select(lob="b")
    full = plain.segment(lob="b").completed(b, "values")
    other = kept.segment(lob="b").completed(b, "values")
    for x, y in zip(full.percentiles, other.percentiles):
        for p, q in zip(x, y):
            assert p == pytest.approx(q, nan_ok=True)


def raa_premium():
    rows = read_csv(VALIDATION / "data" / "raa.csv")
    return Triangle.from_long(
        [int(r["origin"]) for r in rows],
        [int(r["development"]) for r in rows],
        {"paid": [float(r["value"]) for r in rows], "premium": [20000.0] * len(rows)},
    )


def test_bayes_bf_keeps_each_cells_summary_without_the_draws():
    tri = raa_premium()
    model = BayesBf(chains=2, tune=200, draws=200, n_sims=400, seed=5)
    assert model.cell_levels == [0.05, 0.5, 0.95]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = model.fit(tri, "paid", "premium")
        kept = model.fit(tri, "paid", "premium", cells=True)
        none = BayesBf(chains=2, tune=200, draws=200, n_sims=400, seed=5,
                       cell_levels=[]).fit(tri, "paid", "premium")
    assert plain.cells is None and kept.cells.dims == ["origin", "development"]
    assert plain.ultimate_draws() == kept.ultimate_draws() == none.ultimate_draws()
    full = plain.completed(tri, "paid")
    other = kept.completed(tri, "paid")
    for a, b in zip(full.std_dev, other.std_dev):
        assert a == pytest.approx(b, nan_ok=True)
    with pytest.raises(NotSupportedError):
        none.completed(tri, "paid")


def test_bayes_bf_normalised_keeps_each_cells_summary_without_the_draws():
    tri = raa_premium()
    model = BayesBfNormalised(chains=2, tune=200, draws=200, n_sims=400, seed=5)
    assert model.cell_levels == [0.05, 0.5, 0.95]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = model.fit(tri, "paid", "premium")
        kept = model.fit(tri, "paid", "premium", cells=True)
    assert plain.cells is None and kept.cells.dims == ["origin", "development"]
    assert plain.ultimate_draws() == kept.ultimate_draws()
    full = plain.completed(tri, "paid")
    other = kept.completed(tri, "paid")
    for a, b in zip(full.std_dev, other.std_dev):
        assert a == pytest.approx(b, nan_ok=True)


def programs():
    """Two programs, the second thin: it observes 24 months, the panel 36."""
    return Triangle.from_long(
        [2021, 2021, 2021, 2022, 2022, 2023, 2022, 2022, 2023],
        [12, 24, 36, 12, 24, 12, 12, 24, 12],
        {
            "paid": [100.0, 150.0, 170.0, 110.0, 172.0, 130.0, 55.0, 80.0, 60.0],
            "premium": [250.0] * 3 + [270.0] * 2 + [290.0] + [120.0] * 2 + [130.0],
        },
        keys={"program": ["a"] * 6 + ["b"] * 3},
    )


def test_hierarchical_bf_completes_each_program_to_the_last_age():
    tri = programs()
    model = HierarchicalBf(
        apriori=0.7, level_cv=0.2, chains=2, tune=200, draws=200, n_sims=400, seed=1
    )
    assert model.cell_levels == [0.05, 0.5, 0.95]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = model.fit(tri, "paid", "premium")
        kept = model.fit(tri, "paid", "premium", cells=True)
    assert plain.cells is None
    assert kept.cells.dims == ["program", "origin", "development"]
    assert plain.reserves.draw_matrix() == kept.reserves.draw_matrix()
    # The thin program's rows run to 36 months.
    b = plain.completed(tri, "paid", program="b")
    assert b.development == [12, 24, 36]
    assert b.status[0] == ["observed", "observed", "projected"]
    other = kept.completed(tri.select(program="b"), "paid")
    for x, y in zip(b.std_dev, other.std_dev):
        assert x == pytest.approx(y, nan_ok=True)
    # The dict form, as fit takes it.
    a = tri.select(program="a")
    assert plain.completed({"a": a}, "paid", program="a").values == plain.completed(
        tri, "paid", program="a"
    ).values
    with pytest.raises(ValueError, match="none of the fit"):
        plain.completed(tri, "paid", program="z")
    with pytest.raises(ValueError, match="one program"):
        plain.completed(tri, "paid")
    with pytest.raises(ValueError, match="cell_levels"):
        HierarchicalBf(cell_levels=[2.0])


def meyers_triangle(keys=False):
    """Six origins of paid with premium; with ``keys`` the same doubled as
    a second line."""
    paid = [[952, 1529, 2813, 3647, 3724, 3832], [849, 1564, 2202, 2432, 2468],
            [983, 2211, 2830, 3832], [1657, 2685, 3169], [932, 1940], [1162]]
    premium = [5812, 4908, 5454, 5165, 5214, 5230]
    lines = [("a", 1.0), ("b", 2.0)] if keys else [("a", 1.0)]
    rows = [(lob, 1988 + w, 12 * (d + 1), k * v, k * premium[w])
            for lob, k in lines for w, row in enumerate(paid) for d, v in enumerate(row)]
    lob, origin, age, values, prem = map(list, zip(*rows))
    return Triangle.from_long(
        origin, age, {"paid": values, "premium": prem}, keys={"lob": lob} if keys else None
    )


@pytest.mark.parametrize("kind", ["crc", "csr", "cay"])
def test_meyers_spreads_each_reserve_along_its_pattern(kind):
    tri = meyers_triangle()
    model = Meyers(kind, chains=2, tune=200, draws=200, n_sims=400, seed=5)
    assert model.cell_levels == [0.05, 0.5, 0.95]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = model.fit(tri, "paid", "premium")
        kept = model.fit(tri, "paid", "premium", cells=True)
    assert plain.cells is None
    assert kept.cells.dims == ["origin", "development"]
    assert plain.reserves.draw_matrix() == kept.reserves.draw_matrix()
    full = plain.completed(tri, "paid")
    other = kept.completed(tri, "paid")
    for a, b in zip(full.std_dev, other.std_dev):
        assert a == pytest.approx(b, nan_ok=True)
    means = [sum(c) / len(c) for c in zip(*plain.ultimates.draw_matrix())]
    for end, mean in zip(full.ultimate, means):
        assert end == pytest.approx(mean, rel=1e-9)
    with pytest.raises(ValueError, match="cell_levels"):
        Meyers(cell_levels=[-1.0])


def test_meyers_over_segments_completes_one_segment():
    tri = meyers_triangle(keys=True)
    model = Meyers(chains=2, tune=200, draws=200, n_sims=400, seed=5,
                   dependence="rank_correlation", spearman=[[1.0, 0.5], [0.5, 1.0]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = model.fit_segments(tri, "paid", "premium")
        kept = model.fit_segments(tri, "paid", "premium", cells=True)
    assert plain.cells is None
    assert kept.cells.dims == ["lob", "origin", "development"]
    b = tri.select(lob="b")
    x = plain.segment(lob="b").completed(b, "paid")
    y = kept.segment(lob="b").completed(b, "paid")
    for p, q in zip(x.std_dev, y.std_dev):
        assert p == pytest.approx(q, nan_ok=True)
    with pytest.raises(ValueError, match="one segment"):
        plain.completed(tri, "paid")

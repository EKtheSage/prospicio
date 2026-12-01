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

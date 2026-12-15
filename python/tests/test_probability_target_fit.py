"""``fit_targets``: a severity family fitted to target statistics."""

import math

import pytest
from prospicio.distributions import Gamma, TargetFit, fit_targets


def test_lognormal_from_a_mean_and_a_cv():
    # w = 1 + cv^2 = 2: skewness (w + 2) sqrt(w - 1) = 4, excess kurtosis
    # w^4 + 2 w^3 + 3 w^2 - 6 = 38.
    fit = fit_targets("lognormal", mean=100.0, cv=1.0)
    assert isinstance(fit, TargetFit)
    assert fit.family == "lognormal"
    assert fit.statistic("skewness") == pytest.approx(4.0, rel=1e-9)
    assert fit.statistic("excess_kurtosis") == pytest.approx(38.0, rel=1e-9)
    assert fit.statistic("mean") == pytest.approx(100.0, rel=1e-9)
    assert fit.objective < 1e-20
    assert set(fit.parameters) == {"meanlog", "sdlog"}
    assert fit.distribution.mean() == pytest.approx(100.0, rel=1e-9)


def test_gamma_from_a_mean_and_a_skewness():
    # Skewness 1 is cv 0.5 for a gamma: shape 4, scale 25.
    fit = fit_targets("gamma", mean=100.0, skewness=1.0)
    assert fit.statistic("cv") == pytest.approx(0.5, rel=1e-8)
    assert fit.parameters["shape"] == pytest.approx(4.0, rel=1e-7)
    assert fit.parameters["scale"] == pytest.approx(25.0, rel=1e-7)
    assert fit.statistic("excess_kurtosis") == pytest.approx(1.5, rel=1e-7)
    assert fit.distribution.variance() == pytest.approx(Gamma(4.0, 25.0).variance(), rel=1e-7)


def test_weibull_from_two_quantiles():
    fit = fit_targets("weibull", quantiles={0.5: 1000.0, 0.99: 9000.0})
    assert fit.statistic("quantile", 0.5) == pytest.approx(1000.0, rel=1e-7)
    assert fit.statistic("quantile", 0.99) == pytest.approx(9000.0, rel=1e-7)


def test_rows_follow_the_target_order():
    fit = fit_targets(
        "gamma",
        cv=0.5,
        quantiles={0.9: 200.0, 0.5: 90.0},
        mean=100.0,
        weights={"cv": 2.0, 0.9: 0.5},
    )
    assert [r["statistic"] for r in fit.rows] == ["mean", "cv", "quantile", "quantile"]
    assert [r["probability"] for r in fit.rows] == [None, None, 0.5, 0.9]
    assert [r["weight"] for r in fit.rows] == [1.0, 2.0, 1.0, 0.5]
    for row in fit.rows:
        assert row["relative_error"] == pytest.approx(
            (row["fitted"] - row["target"]) / row["target"]
        )
        assert math.isfinite(row["fitted"])
    objective = sum(r["weight"] * r["relative_error"] ** 2 for r in fit.rows)
    assert fit.objective == pytest.approx(objective, rel=1e-9)


def test_a_zero_weight_leaves_an_exact_fit_of_the_rest():
    fit = fit_targets(
        "lognormal", mean=100.0, cv=1.0, skewness=6.0, weights={"skewness": 0.0}
    )
    assert fit.statistic("mean") == pytest.approx(100.0, rel=1e-7)
    assert fit.statistic("cv") == pytest.approx(1.0, rel=1e-7)
    assert fit.rows[2]["fitted"] == pytest.approx(4.0, rel=1e-6)


def test_errors():
    with pytest.raises(ValueError, match="scale"):
        fit_targets("lognormal", cv=1.0, skewness=3.0)
    with pytest.raises(ValueError, match="not zero"):
        fit_targets("lognormal", mean=100.0, cv=0.0)
    with pytest.raises(ValueError, match="no target"):
        fit_targets("lognormal", mean=100.0, cv=1.0, weights={"skewness": 2.0})
    with pytest.raises(ValueError, match="weights keys"):
        fit_targets("lognormal", mean=100.0, cv=1.0, weights={"median": 2.0})
    with pytest.raises(ValueError, match="threshold"):
        fit_targets("pareto", mean=100.0, cv=1.0)
    with pytest.raises(ValueError, match="statistic must be"):
        fit_targets("lognormal", mean=100.0, cv=1.0).statistic("median")

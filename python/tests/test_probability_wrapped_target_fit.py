"""``fit_targets`` under fixed wrappers, and the skewness and the excess
kurtosis of any distribution (#1339). The references are closed forms."""

import math

import pytest
from prospicio.distributions import (
    Affine,
    Exponential,
    Gamma,
    Grid,
    Lognormal,
    Pareto,
    PolicyLimits,
    Sampled,
    Truncated,
    fit_targets,
)


def lower_gamma(k, t):
    """``(k - 1)! (1 - exp(-t) sum(t**i / i! for i < k))``, the integral of
    ``u**(k - 1) * exp(-u)`` from 0 to ``t``."""
    series = sum(t**i / math.factorial(i) for i in range(k))
    return math.factorial(k - 1) * (1.0 - math.exp(-t) * series)


def shape(m1, m2, m3, m4):
    """The skewness and the excess kurtosis from four raw moments."""
    mu2 = m2 - m1**2
    mu3 = m3 - 3 * m1 * m2 + 2 * m1**3
    mu4 = m4 - 4 * m1 * m3 + 6 * m1**2 * m2 - 3 * m1**4
    return mu3 / mu2**1.5, mu4 / mu2**2 - 3.0


def test_a_truncated_and_capped_lognormal_is_recovered():
    # Losses above 1000, capped at 50,000, fitted to their own mean,
    # coefficient of variation and median (below the cap).
    wrapped = PolicyLimits(Truncated(Lognormal(7.5, 1.1), 1000.0, math.inf), [50_000.0], [1.0])
    median = wrapped.quantile(0.5)
    assert 1000.0 < median < 50_000.0
    wrappers = [
        {"kind": "truncated", "lower": 1000.0, "upper": math.inf},
        {"kind": "policy_limits", "limits": [50_000.0], "weights": [1.0]},
    ]
    fit = fit_targets(
        "lognormal",
        mean=wrapped.mean(),
        cv=wrapped.std() / wrapped.mean(),
        quantiles={0.5: median},
        wrappers=wrappers,
    )
    assert fit.parameters["meanlog"] == pytest.approx(7.5, rel=1e-5)
    assert fit.parameters["sdlog"] == pytest.approx(1.1, rel=1e-5)
    assert fit.objective < 1e-14
    assert fit.family == "lognormal"
    # The member of the family, the wrappers and the wrapped loss.
    assert isinstance(fit.inner, Lognormal)
    assert fit.inner.meanlog == fit.parameters["meanlog"]
    assert fit.wrappers == wrappers
    assert isinstance(fit.distribution, PolicyLimits)
    assert fit.distribution.mean() == pytest.approx(wrapped.mean(), rel=1e-7)
    assert fit.inner.mean() < 0.9 * wrapped.mean()
    assert fit.statistic("mean") == pytest.approx(wrapped.mean(), rel=1e-7)
    assert fit.statistic("skewness") == pytest.approx(wrapped.skewness(), abs=1e-6)
    assert fit.statistic("excess_kurtosis") == pytest.approx(wrapped.excess_kurtosis(), abs=1e-5)


def test_a_scaled_and_shifted_gamma_is_recovered():
    # 2 X + 100 for a gamma(2.5, 400): mean 2100, standard deviation
    # 800 sqrt(2.5).
    wrapped = Affine(Gamma(2.5, 400.0), 2.0, 100.0)
    fit = fit_targets(
        "gamma",
        mean=2100.0,
        cv=800.0 * math.sqrt(2.5) / 2100.0,
        quantiles={0.9: wrapped.quantile(0.9)},
        wrappers=[{"kind": "affine", "scale": 2.0, "shift": 100.0}],
    )
    assert fit.parameters["shape"] == pytest.approx(2.5, rel=1e-5)
    assert fit.parameters["scale"] == pytest.approx(400.0, rel=1e-5)
    assert isinstance(fit.distribution, Affine)
    assert isinstance(fit.inner, Gamma)


def test_no_wrappers_leaves_the_member_itself():
    plain = fit_targets("lognormal", mean=100.0, cv=1.0)
    empty = fit_targets("lognormal", mean=100.0, cv=1.0, wrappers=[])
    assert plain.wrappers == [] and empty.wrappers == []
    assert plain.parameters == empty.parameters
    assert isinstance(plain.inner, Lognormal)
    assert plain.inner.mean() == plain.distribution.mean()


def test_skewness_and_excess_kurtosis_of_the_body_families():
    # Gamma: 2 / sqrt(shape) and 6 / shape. Exponential: 2 and 6.
    # Lognormal with cv 1: w = 2, so 4 and 38.
    assert Gamma(4.0, 25.0).skewness() == pytest.approx(1.0, rel=1e-14)
    assert Gamma(4.0, 25.0).excess_kurtosis() == pytest.approx(1.5, rel=1e-14)
    assert Exponential(70.0).skewness() == pytest.approx(2.0, rel=1e-12)
    assert Exponential(70.0).excess_kurtosis() == pytest.approx(6.0, rel=1e-12)
    lognormal = Lognormal.from_mean_cv(100.0, 1.0)
    assert lognormal.skewness() == pytest.approx(4.0, rel=1e-12)
    assert lognormal.excess_kurtosis() == pytest.approx(38.0, rel=1e-12)
    # The fit reports the same numbers.
    fit = fit_targets("lognormal", mean=100.0, cv=1.0)
    assert fit.statistic("skewness") == fit.distribution.skewness()
    assert fit.statistic("excess_kurtosis") == fit.distribution.excess_kurtosis()


def test_skewness_and_excess_kurtosis_of_a_wrapped_distribution():
    # An exponential with mean 100 capped at L:
    # E[min(X, L)**k] = k theta**k gamma(k, L / theta).
    theta, limit = 100.0, 150.0
    raw = [k * theta**k * lower_gamma(k, limit / theta) for k in (1, 2, 3, 4)]
    skewness, kurtosis = shape(*raw)
    capped = PolicyLimits(Gamma(1.0, theta), [limit], [1.0])
    assert capped.mean() == pytest.approx(raw[0], rel=1e-12)
    assert capped.skewness() == pytest.approx(skewness, abs=1e-9)
    assert capped.excess_kurtosis() == pytest.approx(kurtosis, abs=1e-9)
    # Truncated to (50, 300]: Y = X - 50 has the density of an exponential
    # cut at 250, so E[Y**k] = theta**k gamma(k + 1, 2.5) / (1 - exp(-2.5)).
    t = 2.5
    y = [theta**k * lower_gamma(k + 1, t) / -math.expm1(-t) for k in (1, 2, 3, 4)]
    skewness, kurtosis = shape(*y)
    cut = Truncated(Gamma(1.0, theta), 50.0, 300.0)
    assert cut.skewness() == pytest.approx(skewness, abs=1e-9)
    assert cut.excess_kurtosis() == pytest.approx(kurtosis, abs=1e-9)
    # A scale and a shift change neither.
    moved = Affine(Gamma(4.0, 25.0), 3.0, 1000.0)
    assert moved.skewness() == Gamma(4.0, 25.0).skewness()
    assert moved.excess_kurtosis() == Gamma(4.0, 25.0).excess_kurtosis()


def test_a_statistic_that_does_not_exist_is_nan():
    # A Pareto has a k-th moment for alpha above k.
    assert math.isnan(Pareto(100.0, 2.5).skewness())
    middle = Pareto(100.0, 3.5)
    assert middle.skewness() == pytest.approx(2 * 4.5 / 0.5 * math.sqrt(1.5 / 3.5), rel=1e-9)
    assert math.isnan(middle.excess_kurtosis())
    # A cap gives every moment.
    assert math.isfinite(PolicyLimits(middle, [500.0], [1.0]).excess_kurtosis())


def test_points_and_draws():
    # Draws 1, 2, 3 and 10: mean 4, central moments 12.5, 45 and 348.5.
    draws = Sampled([1.0, 2.0, 3.0, 10.0])
    assert draws.skewness() == pytest.approx(45.0 / 12.5**1.5, rel=1e-14)
    assert draws.excess_kurtosis() == pytest.approx(348.5 / 156.25 - 3.0, rel=1e-14)
    # Mass 0.2 at 1 and 0.8 at 0: (1 - 2 p) / sqrt(p (1 - p)).
    grid = Grid(1.0, [0.8, 0.2])
    assert grid.skewness() == pytest.approx(0.6 / 0.4, rel=1e-13)
    assert grid.excess_kurtosis() == pytest.approx((1 - 6 * 0.16) / 0.16, rel=1e-13)


def test_invalid_wrappers_are_refused():
    def refused(wrappers, message):
        with pytest.raises(ValueError, match=message):
            fit_targets("lognormal", mean=100.0, cv=1.0, wrappers=wrappers)

    cap = {"kind": "policy_limits", "limits": [5000.0], "weights": [1.0]}
    # The wrappers' own constructors refuse the terms.
    refused([{"kind": "policy_limits", "limits": [100.0, 200.0], "weights": [1.0]}], "weights")
    refused([{"kind": "truncated", "lower": 500.0, "upper": 500.0}], "upper")
    refused([{"kind": "affine", "scale": 0.0, "shift": 1.0}], "scale")
    # A window above an earlier cap has no probability.
    refused([cap, {"kind": "truncated", "lower": 6000.0, "upper": math.inf}], "positive probability")
    # The dicts themselves.
    refused([{"kind": "capped", "limit": 5000.0}], "kind")
    refused([{"lower": 0.0, "upper": 1.0}], "kind")
    refused([{"kind": "truncated", "lower": 1000.0}], "upper")
    refused([{"kind": "affine", "scale": 2.0, "shift": 1.0, "upper": 3.0}], "upper")
    refused(["truncated"], "list of dicts")

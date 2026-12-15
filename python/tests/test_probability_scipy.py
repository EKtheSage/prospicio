"""Frozen SciPy severities, including the signed and heavy-tailed cases."""

import math
import pickle
import subprocess
import sys

import numpy as np
import pytest
from helpers import VALIDATION, read_csv
from prospicio.aggregate import compound_moments, fft
from prospicio.distributions import Binomial, Custom, Grid, Poisson, from_scipy, to_json
from prospicio.pricing import ilf, layer_cv
from scipy import stats


def test_scipy_is_optional(tmp_path):
    # A new interpreter is needed because the other tests already imported SciPy.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
sys.modules["scipy"] = None
from prospicio.distributions import Gamma, from_scipy
assert Gamma(2, 3).mean() == 6
try:
    from_scipy(None)
except ImportError as e:
    assert "pip install scipy" in str(e)
else:
    raise AssertionError("expected a missing SciPy error")
""",
        ],
        # The source tree has no native extension when CI installs a wheel.
        cwd=tmp_path,
        check=True,
    )


@pytest.mark.parametrize(
    "law", [stats.gamma, stats.poisson(3), stats.multivariate_normal(), object()]
)
def test_requires_a_frozen_continuous_law(law):
    with pytest.raises(TypeError, match="frozen continuous"):
        from_scipy(law)


def test_a_circular_cdf_is_not_a_loss_distribution():
    with pytest.raises(ValueError, match="vonmises_line"):
        from_scipy(stats.vonmises(1))
    assert from_scipy(stats.vonmises_line(1)).cdf(4) == 1


@pytest.mark.parametrize(
    "law", [stats.norm(scale=0), stats.gamma(-1), stats.beta(1, 2, loc=np.nan)]
)
def test_invalid_parameters(law):
    with pytest.raises(ValueError, match="support"):
        from_scipy(law)


@pytest.mark.parametrize("law", [stats.gamma([1, 2]), stats.norm(loc=[1]), stats.beta(2, [1, 2])])
def test_requires_scalar_parameters(law):
    with pytest.raises(ValueError, match="scalar"):
        from_scipy(law)


@pytest.mark.parametrize(
    "law",
    [
        stats.betaprime(3, 6, loc=10, scale=4),
        stats.invweibull(c=4.01, scale=2),
        stats.gumbel_r(loc=-2, scale=3),
        stats.uniform(loc=-3, scale=8),
        stats.loggamma(2),
        stats.norm(loc=1e10, scale=0.5),
    ],
)
def test_support_statistics_and_round_trip(law):
    d = from_scipy(law)
    assert isinstance(d, Custom)
    assert d.name == law.dist.name and d.has_quantile
    for x in (d, pickle.loads(pickle.dumps(d))):
        assert (x.lower_bound, x.upper) == law.support()
        for p in [0.0, 0.01, 0.5, 0.99, 1.0]:
            assert x.quantile(p) == law.ppf(p)
        for z in [-3.0, 0.0, 4.0, 10.0]:
            assert x.cdf(z) == law.cdf(z)
            assert x.survival(z) == law.sf(z)
        got = x.mean(), x.variance(), x.skewness(), x.excess_kurtosis()
        assert got == pytest.approx(law.stats(moments="mvsk"), rel=1e-12)
        assert x.last_error is None
    with pytest.raises(ValueError):
        d.quantile(1.01)
    with pytest.raises(ValueError, match="cannot be saved"):
        to_json(d)


def layer_moment(law, limit, a, j):
    # Integrate the density independently of the adapter's survival quadrature.
    inside = law.expect(lambda x: (x - a) ** j, lb=a, ub=a + limit)
    return inside + limit**j * law.sf(a + limit)


@pytest.mark.parametrize(
    "law",
    [
        stats.gengamma(2, 1.5, scale=2),
        stats.norm(loc=-1, scale=2),
        stats.uniform(loc=-3, scale=8),
        stats.pareto(0.8),
        stats.cauchy(),
    ],
)
def test_finite_layers_even_when_the_mean_does_not_exist(law):
    d = from_scipy(law)
    limit, a = 2.25, 1.5
    m, m2, m3 = (layer_moment(law, limit, a, j) for j in (1, 2, 3))
    assert d.layer(limit, a) == pytest.approx(m, rel=1e-10)
    assert d.layer_second_moment(limit, a) == pytest.approx(m2, rel=1e-10)
    assert d.layer_third_moment(limit, a) == pytest.approx(m3, rel=1e-10)
    assert d.layer_variance(limit, a) == pytest.approx(m2 - m**2, rel=1e-10)


def test_signed_loss_keeps_its_negative_tail():
    law = stats.norm(loc=-1, scale=2)
    d = from_scipy(law)
    assert d.tvar(0) == d.mean() == -1
    for a in [-2, 0, 1]:
        expected = law.expect(lambda x, a=a: x - a, lb=a)
        assert d.stop_loss(a) == pytest.approx(expected, rel=1e-10)
        assert d.lev(a) == pytest.approx(law.mean() - expected, rel=1e-10)
    for j, f in enumerate([d.layer, d.layer_second_moment, d.layer_third_moment], 1):
        assert f(math.inf, 0) == pytest.approx(law.expect(lambda x, j=j: x**j, lb=0), rel=1e-10)
    with pytest.raises(ValueError, match="negative"):
        Grid.rounding(d, 1.0, 20)


def test_signed_grid_keeps_both_tails_and_the_clipped_mean():
    law = stats.norm(loc=-1, scale=2)
    d = from_scipy(law)
    rounded, report = Grid.rounding(d, 1.0, 9, zero_index=4)
    expected = np.diff(np.r_[0, law.cdf(np.arange(-3.5, 4)), 1])
    np.testing.assert_allclose(rounded.probs, expected, rtol=0, atol=1e-15)
    assert report.lower_tail_mass == pytest.approx(law.cdf(-4))
    assert report.tail_mass == pytest.approx(law.sf(4))

    # The local moment rule uses limited means below zero and layer
    # payments above it. Compare with the clipped density integral.
    local, _ = Grid.local_moment(d, 2.0, 4, zero_index=1)
    clipped = -2 * law.cdf(-2) + law.expect(lb=-2, ub=4) + 4 * law.sf(4)
    assert local.mean() == pytest.approx(clipped, rel=1e-10)


def test_signed_annual_grid_compounds_the_scipy_law_on_both_sides_of_zero():
    law = stats.norm(loc=-1, scale=2)
    d = from_scipy(law)
    grid, _ = Grid.rounding(d, 1, 9, zero_index=4)
    n = Binomial(2, 0.5)
    # Each of two trials contributes zero half the time. Otherwise use
    # the rounded normal, with both tails clipped to the end buckets.
    trial = np.diff(np.r_[0, law.cdf(np.arange(-3.5, 4)), 1]) / 2
    trial[4] += 0.5
    annual, discrete = fft(n, grid, 17, zero_index=8)
    checked, continuous = fft(n, grid, 17, zero_index=8, source=d)
    assert annual.origin == -8
    np.testing.assert_allclose(annual.probs, np.convolve(trial, trial), rtol=0, atol=1e-14)
    assert annual.probs == checked.probs
    assert discrete.validation.passes
    assert not continuous.validation.passes


def test_finite_moments_pricing_and_compound():
    law = stats.betaprime(3, 6, scale=10)
    d = from_scipy(law)
    moments = compound_moments(Poisson(2.0), d)
    for k, value in enumerate([moments.mean, moments.variance, moments.third_cumulant], 1):
        assert value == pytest.approx(2 * law.moment(k), rel=1e-12)
    assert d.layer_third_moment(math.inf, 0) == pytest.approx(law.moment(3), rel=1e-12)
    m, m2 = (layer_moment(law, 4, 2, j) for j in (1, 2))
    # Pricing conditions on the loss reaching the attachment.
    assert layer_cv(d, 4, 2) == pytest.approx(math.sqrt(m2 * law.sf(2) - m**2) / m, rel=1e-10)
    assert ilf(d, 8, 4) == pytest.approx(layer_moment(law, 8, 0, 1) / layer_moment(law, 4, 0, 1))


def test_infinite_and_undefined_moments():
    d = from_scipy(stats.pareto(0.8))
    assert d.mean() == d.variance() == d.stop_loss(2) == d.layer(math.inf, 2) == math.inf
    assert d.lev(3) == pytest.approx(1 + (3**0.2 - 1) / 0.2)
    assert d.layer(3, 0) == pytest.approx(d.lev(3))
    for law in [stats.cauchy(), stats.t(1)]:
        d = from_scipy(law)
        assert math.isnan(d.mean())
        assert d.lev(1) == -math.inf and d.stop_loss(1) == math.inf
    for law in [
        stats.pareto(1.5),
        stats.burr12(2, 0.75),
        stats.invweibull(1.5),
        stats.gengamma(a=2, c=-0.75),
    ]:
        d = from_scipy(law)
        assert math.isfinite(d.mean())
        assert d.variance() == d.layer_second_moment(math.inf, 1) == math.inf
    for law in [stats.pareto(2.5), stats.invweibull(c=2.5)]:
        d = from_scipy(law)
        assert math.isfinite(d.variance())
        assert d.layer_third_moment(math.inf, 0) == math.inf
        assert math.isnan(d.skewness()) and math.isnan(d.excess_kurtosis())
        with pytest.raises(ValueError, match="finite"):
            compound_moments(Poisson(2), d)


def test_a_divergent_left_tail_does_not_make_the_right_tail_infinite():
    d = from_scipy(stats.levy_l())
    assert d.mean() == d.lev(-1) == d.tvar(0) == -math.inf
    assert d.layer(math.inf, 0) == d.layer_second_moment(math.inf, 0) == 0
    assert d.layer_third_moment(math.inf, 0) == 0
    assert math.isfinite(d.tvar(0.5))


def test_missing_finite_kappa_moments():
    law = stats.kappa4(h=-0.5, k=0.3, loc=2, scale=3)
    d = from_scipy(law)
    mean = law.expect()
    assert d.mean() == pytest.approx(mean, rel=1e-10)
    assert d.variance() == pytest.approx(law.expect(lambda x: (x - mean) ** 2), rel=1e-10)
    assert d.stop_loss(0) == pytest.approx(law.expect(lb=0), rel=1e-10)


def test_moments_of_signed_power_tails():
    assert math.isnan(from_scipy(stats.tukeylambda(-1.2)).mean())
    assert math.isnan(from_scipy(stats.tukeylambda(-0.35)).skewness())
    assert from_scipy(stats.nct(df=1.5, nc=1)).variance() == math.inf
    for beta in (-1, 1):
        assert from_scipy(stats.levy_stable(0.5, beta)).mean() == beta * math.inf


@pytest.mark.skipif(not hasattr(stats, "landau"), reason="SciPy before 1.15")
def test_a_signed_loss_with_infinite_mean_and_finite_limited_mean():
    law = stats.landau()
    d = from_scipy(law)
    assert d.mean() == d.stop_loss(1) == d.layer_second_moment(math.inf, 1) == math.inf
    for cap in (-1, 1, 5):
        expected = law.expect(ub=cap) + cap * law.sf(cap)
        assert d.lev(cap) == pytest.approx(expected, rel=1e-10)


def test_a_narrow_signed_law_far_above_zero():
    # Its negative mass and the probability above the cap both underflow.
    law = stats.gumbel_r(loc=1000)
    with np.errstate(over="ignore"):
        d = from_scipy(law)
        assert d.lev(2) == 2
        assert d.stop_loss(0) == d.mean()
        for j, moment in enumerate([d.layer, d.layer_second_moment, d.layer_third_moment], 1):
            assert moment(2000, 0) == pytest.approx(law.moment(j), rel=1e-10)
            assert moment(math.inf, 0) == pytest.approx(law.moment(j), rel=1e-10)


def test_far_tail_beyond_the_cdf_cutoff():
    law = stats.expon(scale=2)
    d = from_scipy(law)
    assert law.cdf(80) == 1
    assert d.survival(80) == law.sf(80) > 0
    assert d.stop_loss(80) == pytest.approx(2 * law.sf(80), rel=1e-10, abs=0)
    assert d.layer(2, 80) == pytest.approx(2 * (law.sf(80) - law.sf(82)), rel=1e-10, abs=0)


def test_fft_against_scipy_convolution_and_aggregate():
    law = stats.gengamma(2, 1.5, scale=2)
    step, n = 0.125, 1024
    grid, _ = Grid.rounding(from_scipy(law), step, n)
    annual, _ = fft(Poisson(2.0), grid, n)

    # The exact mixture on these buckets, by repeated convolution. The
    # omitted Poisson tail is smaller than 1e-25.
    edges = (np.arange(n - 1) + 0.5) * step
    severity = np.diff(np.r_[0, law.cdf(edges), 1])
    power = np.zeros(n)
    power[0] = 1
    expected = np.zeros(n)
    for mass in stats.poisson(2).pmf(np.arange(32)):
        expected += mass * power
        power = np.convolve(power, severity)[:n]
    np.testing.assert_allclose(annual.probs, expected, rtol=0, atol=1e-14)

    # Independent aggregate 2.1.0 build, from aggregate_scipy_severity.py.
    rows = read_csv(VALIDATION / "reference" / "scipy_severity_aggregate.csv")
    assert rows
    for row in rows:
        assert annual.probs[int(row["bucket"])] == pytest.approx(
            float(row["expected"]), abs=float(row["abs_tol"]), rel=float(row["rel_tol"])
        )

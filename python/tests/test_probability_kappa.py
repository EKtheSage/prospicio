"""``Kappa``: Hosking's four-parameter kappa distribution, against its
distribution function written out, its special cases, the reference table
of ``validation/reference/kappa_reference.csv`` and the ``GeneralizedPareto``
where they are the same distribution; the twin of
``R/prospicio/tests/test-probability-kappa.R``."""

import json
import math
import pickle

import pytest
from helpers import reference
from prospicio.distributions import (
    Gamma,
    GeneralizedPareto,
    Kappa,
    Mixture,
    Truncated,
    from_json,
    to_json,
)


def test_construction_and_the_parameters():
    d = Kappa(-2.0, 3.0, -0.2, 0.5)
    assert (d.xi, d.alpha, d.k, d.h) == (-2.0, 3.0, -0.2, 0.5)
    assert repr(d) == "Kappa(xi=-2.0, alpha=3.0, k=-0.2, h=0.5)"
    assert Kappa(xi=1.0, alpha=2.0, k=0.0, h=0.0).alpha == 2.0
    for args in [(0.0, 0.0, 0.1, 0.1), (0.0, -1.0, 0.1, 0.1), (0.0, math.inf, 0.1, 0.1)]:
        with pytest.raises(ValueError, match="must be finite and positive"):
            Kappa(*args)
    for args in [(math.nan, 1.0, 0.1, 0.1), (0.0, 1.0, math.inf, 0.1), (0.0, 1.0, 0.1, math.nan)]:
        with pytest.raises(ValueError, match="must be finite"):
            Kappa(*args)


def cdf(x, xi, alpha, k, h):
    """F(x) = (1 - h (1 - k z)^(1/k))^(1/h), with z = (x - xi) / alpha,
    inside the support and for shapes that are not zero."""
    z = (x - xi) / alpha
    return (1 - h * (1 - k * z) ** (1 / k)) ** (1 / h)


def test_the_distribution_function_and_the_quantile_are_closed():
    for xi, alpha, k, h in [(-2.0, 3.0, -0.2, 0.5), (10.0, 2.0, 0.3, -0.5), (0.0, 1.0, -0.2, -1.0)]:
        d = Kappa(xi, alpha, k, h)
        for x in [xi - 0.5 * alpha, xi, xi + alpha, xi + 2.5 * alpha]:
            assert d.cdf(x) == pytest.approx(cdf(x, xi, alpha, k, h), rel=1e-13)
            assert d.cdf(x) + d.survival(x) == pytest.approx(1.0, abs=1e-14)
            assert d.quantile(d.cdf(x)) == pytest.approx(x, rel=1e-12, abs=1e-12)
        assert d.var(0.5) == d.quantile(0.5)
    # h = 1 and k = 0: the exponential distribution from 2 with mean 3.
    d = Kappa(2.0, 3.0, 0.0, 1.0)
    assert d.cdf(5.0) == pytest.approx(1 - math.exp(-1), rel=1e-14)
    assert d.quantile(0.5) == pytest.approx(2 + 3 * math.log(2), rel=1e-14)
    assert d.mean() == pytest.approx(5.0, rel=1e-13)
    # h = 0 and k = 0: the Gumbel distribution.
    g = Kappa(0.0, 1.0, 0.0, 0.0)
    assert g.cdf(0.5) == pytest.approx(math.exp(-math.exp(-0.5)), rel=1e-14)
    assert g.quantile(0.5) == pytest.approx(-math.log(math.log(2)), rel=1e-13)
    assert g.mean() == pytest.approx(0.5772156649015329, rel=1e-13)
    assert g.std() == pytest.approx(math.pi / math.sqrt(6), rel=1e-13)
    assert g.excess_kurtosis() == pytest.approx(2.4, abs=1e-10)
    with pytest.raises(ValueError):
        d.quantile(1.5)


def test_the_ends_of_the_support():
    # h > 0: xi + alpha (1 - h^-k) / k below; k > 0: xi + alpha / k above.
    d = Kappa(-2.0, 3.0, -0.2, 0.5)
    assert d.lower_bound == pytest.approx(-2 + 3 * (1 - 0.5**0.2) / -0.2, rel=1e-13)
    assert d.upper_bound == math.inf
    assert (d.quantile(0.0), d.quantile(1.0)) == (d.lower_bound, d.upper_bound)
    assert (d.cdf(d.lower_bound - 0.01), d.cdf(math.inf)) == (0.0, 1.0)
    d = Kappa(10.0, 2.0, 0.3, -0.5)
    assert (d.lower_bound, d.upper_bound) == (-math.inf, pytest.approx(10 + 2 / 0.3, rel=1e-14))
    assert d.cdf(d.upper_bound + 0.01) == 1.0
    # h <= 0 with k < 0: xi + alpha / k below.
    assert Kappa(0.0, 1.0, -0.2, -1.0).lower_bound == pytest.approx(-5.0, rel=1e-14)
    assert Kappa(1.0, 0.5, 0.0, 0.5).lower_bound == pytest.approx(1 + 0.5 * math.log(0.5), rel=1e-14)


def test_the_reference_table():
    # Set D of validation/reference/kappa_reference.csv: xi = -2, alpha = 3,
    # k = -0.2, h = 0.5.
    d = Kappa(-2.0, 3.0, -0.2, 0.5)
    table = lambda **key: reference("kappa_reference.csv", set="D", **key)
    assert d.quantile(0.5) == pytest.approx(table(quantity="quantile", arg="0.5"), rel=1e-12)
    assert d.cdf(0.0) == pytest.approx(table(quantity="cdf", arg="0"), rel=1e-12)
    assert d.cdf(10.0) == pytest.approx(table(quantity="cdf", arg="10"), rel=1e-12)
    assert d.lower_bound == pytest.approx(table(quantity="lower"), rel=1e-12)
    assert d.mean() == pytest.approx(table(quantity="mean"), rel=1e-11)
    assert d.std() == pytest.approx(table(quantity="sd"), rel=1e-11)
    assert d.skewness() == pytest.approx(table(quantity="skewness"), rel=1e-11)
    assert d.excess_kurtosis() == pytest.approx(table(quantity="excess_kurtosis"), rel=1e-11)


def test_h_one_is_the_generalised_pareto():
    # Hosking's k is minus the shape of GeneralizedPareto.
    for xi, alpha, k in [(0.0, 1.0, -0.2), (-2.0, 3.0, 0.3), (5.0, 2.0, 0.0)]:
        d = Kappa(xi, alpha, k, 1.0)
        g = GeneralizedPareto(-k, alpha, location=xi)
        assert d.lower_bound == xi
        for p in [0.01, 0.5, 0.99]:
            x = g.quantile(p)
            assert d.quantile(p) == pytest.approx(x, rel=1e-13)
            assert d.cdf(x) == pytest.approx(g.cdf(x), rel=1e-13)
            assert d.survival(x) == pytest.approx(g.survival(x), rel=1e-13)
        assert d.mean() == pytest.approx(g.mean(), rel=1e-13)
        assert d.variance() == pytest.approx(g.variance(), rel=1e-13)
        # The limited values and the layers are quadratures here and closed
        # forms there, of the loss as it is from a negative location too.
        for limit in [xi + 0.5 * alpha, xi + 3 * alpha]:
            assert d.lev(limit) == pytest.approx(g.lev(limit), rel=1e-9)
            assert d.stop_loss(limit) == pytest.approx(g.stop_loss(limit), rel=1e-9)
        assert d.layer(2.0, 1.0) == pytest.approx(g.layer(2.0, 1.0), rel=1e-9)
        assert d.tvar(0.9) == pytest.approx(g.tvar(0.9), rel=1e-9)


def test_the_moments_where_they_do_not_exist():
    # The upper tail of a negative k: the moment of order r needs r k > -1.
    assert Kappa(0.0, 1.0, -1.0, 1.0).mean() == math.inf
    d = Kappa(0.0, 1.0, -0.4, 1.0)
    assert math.isfinite(d.mean()) and math.isfinite(d.variance())
    assert math.isnan(d.skewness()) and math.isnan(d.excess_kurtosis())
    assert Kappa(0.0, 1.0, -0.5, 0.0).variance() == math.inf
    # The lower tail of a positive k under a negative h: r k < -1 / h.
    assert Kappa(0.0, 1.0, 0.6, -2.0).mean() == -math.inf
    assert Kappa(0.0, 1.0, 0.3, -2.0).variance() == math.inf
    # Outside the covered range of parameters every method is nan.
    for d in [Kappa(0.0, 1.0, 51.0, 0.5), Kappa(0.0, 1.0, 0.1, 1e-301), Kappa(0.0, 1e-301, 0.1, 0.5)]:
        assert all(math.isnan(v) for v in [d.cdf(0.5), d.quantile(0.5), d.mean(), d.std()])


def test_draws_are_the_quantiles_of_the_uniforms():
    d = Kappa(-2.0, 3.0, 0.1, 0.5)
    draws = d.sample(20_000, seed=1338, stream=4)
    assert draws == d.sample(20_000, seed=1338, stream=4)
    assert draws != d.sample(20_000, seed=1338, stream=5)
    assert all(d.lower_bound < x < d.upper_bound for x in draws)
    # Inverse transform: the draws of two members from one stream are the
    # quantiles of the same uniforms.
    other = Kappa(1.0, 0.5, -0.1, -1.0)
    mapped = [other.quantile(d.cdf(x)) for x in draws[:200]]
    assert mapped == pytest.approx(other.sample(200, seed=1338, stream=4), rel=1e-9, abs=1e-9)
    assert sum(draws) / len(draws) == pytest.approx(d.mean(), abs=4 * d.std() / math.sqrt(len(draws)))
    # The empirical distribution function is within the 0.1% point of the
    # Kolmogorov statistic, 1.95 / sqrt(n).
    ordered = sorted(draws)
    n = len(ordered)
    distance = max(max((i + 1) / n - d.cdf(x), d.cdf(x) - i / n) for i, x in enumerate(ordered))
    assert distance < 1.95 / math.sqrt(n)


def test_the_document_round_trip():
    d = Kappa(0.1 + 0.2, 1.5, -0.2, 0.5)
    text = to_json(d)
    assert json.loads(text) == {
        "format": "risk_rs.distribution",
        "format_version": 1,
        "family": "kappa",
        "xi": 0.1 + 0.2,
        "alpha": 1.5,
        "k": -0.2,
        "h": 0.5,
    }
    back = from_json(text)
    assert type(back) is Kappa
    assert to_json(back) == text
    assert (back.xi, back.alpha, back.k, back.h) == (d.xi, d.alpha, d.k, d.h)
    assert back.mean().hex() == d.mean().hex()
    assert back.quantile(0.9).hex() == d.quantile(0.9).hex()
    again = pickle.loads(pickle.dumps(d))
    assert type(again) is Kappa and to_json(again) == text
    with pytest.raises(ValueError):
        from_json(text.replace("1.5", "-1.5"))
    # A kappa distribution without a lower end is saved and read too.
    gumbel = Kappa(0.0, 1.0, 0.0, 0.0)
    assert type(from_json(to_json(gumbel))) is Kappa


def test_it_is_a_severity_where_its_lower_end_is_finite():
    # From 732: a loss like any other.
    d = Kappa(1000.0, 400.0, -0.1, 0.5)
    assert d.lower_bound > 700.0
    assert d.lev(1500.0) + d.stop_loss(1500.0) == pytest.approx(d.mean(), rel=1e-9)
    assert d.layer(500.0, 1000.0) == pytest.approx(d.lev(1500.0) - d.lev(1000.0), rel=1e-9)
    assert d.lev(700.0) == 700.0 and d.lev(math.inf) == d.mean()
    window = Truncated(d, 800.0, 2000.0)
    assert type(window.severity) is Kappa and 800.0 < window.mean() < 2000.0
    mixture = Mixture([(0.5, d), (0.5, Gamma(2.0, 500.0))])
    assert mixture.mean() == pytest.approx(0.5 * d.mean() + 500.0, rel=1e-13)
    assert from_json(to_json(mixture)).mean() == mixture.mean()
    # From -3.94: lev and stop_loss are of the loss as it is, a layer
    # attaches at zero or above, and a truncation refuses it.
    negative = Kappa(-2.0, 3.0, -0.2, 0.5)
    assert negative.lev(-10.0) == -10.0
    assert negative.lev(1.0) + negative.stop_loss(1.0) == pytest.approx(negative.mean(), rel=1e-9)
    assert negative.layer(2.0, -5.0) == negative.layer(2.0, 0.0)
    with pytest.raises(ValueError, match="needs a loss that is not negative"):
        Truncated(negative, 0.0, 10.0)


def test_without_a_lower_end_it_is_a_distribution_and_not_a_severity():
    # h <= 0 with k >= 0: the Gumbel distribution, on the whole line.
    gumbel = Kappa(0.0, 1.0, 0.0, 0.0)
    assert gumbel.lower_bound == -math.inf
    assert math.isfinite(gumbel.mean()) and math.isfinite(gumbel.skewness())
    assert len(gumbel.sample(10, seed=1)) == 10
    for value in [gumbel.lev(1.0), gumbel.stop_loss(1.0), gumbel.layer(1.0, 0.5), gumbel.tvar(0.9)]:
        assert math.isnan(value)
    with pytest.raises(TypeError, match="a severity only where its support has a lower end"):
        Mixture([(1.0, gumbel)])
    with pytest.raises(TypeError, match="a severity only where its support has a lower end"):
        Truncated(gumbel, 0.0, 1.0)
    # A shape above 1 is no severity either: the quadrature of the survival
    # function does not resolve a power below 1 at an end of the support.
    steep = Kappa(0.0, 1.0, 2.0, 1.0)
    assert math.isfinite(steep.mean()) and math.isnan(steep.lev(0.1))
    with pytest.raises(TypeError, match="neither shape is above 1"):
        Mixture([(1.0, steep)])

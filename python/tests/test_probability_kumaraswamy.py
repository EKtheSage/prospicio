"""``Kumaraswamy``: a bounded severity with a closed distribution function and
quantile, against its closed forms and against the ``Beta`` where they are
the same distribution."""

import json
import math
import pickle

import pytest
from prospicio.distributions import Beta, Kumaraswamy, Mixture, Truncated, from_json, to_json


def test_construction_and_the_parameters():
    d = Kumaraswamy(2.0, 3.0, 10.0)
    assert (d.a, d.b, d.scale) == (2.0, 3.0, 10.0)
    assert repr(d) == "Kumaraswamy(a=2.0, b=3.0, scale=10.0)"
    # The scale defaults to 1, as the Beta's.
    assert Kumaraswamy(2.0, 3.0).scale == 1.0
    assert Kumaraswamy(a=0.5, b=4.0, scale=2.0).b == 4.0


@pytest.mark.parametrize(
    "args",
    [(0.0, 1.0, 1.0), (1.0, -2.0, 1.0), (1.0, 1.0, 0.0), (math.nan, 1.0, 1.0), (1.0, math.inf, 1.0)],
)
def test_a_parameter_that_is_not_finite_and_positive_is_refused(args):
    with pytest.raises(ValueError, match="must be finite and positive"):
        Kumaraswamy(*args)


def test_the_distribution_function_and_the_quantile_are_closed():
    # Shapes 2 and 3 on [0, 10]: z = (x / 10)^2, F = 1 - (1 - z)^3. At x = 5,
    # z = 1/4 and F = 1 - 27/64 = 37/64.
    d = Kumaraswamy(2.0, 3.0, 10.0)
    assert d.cdf(5.0) == pytest.approx(37 / 64, rel=1e-14)
    assert d.survival(5.0) == pytest.approx(27 / 64, rel=1e-14)
    assert d.quantile(37 / 64) == pytest.approx(5.0, rel=1e-13)
    # The median has 1 - z = 2^(-1/3).
    assert d.quantile(0.5) == pytest.approx(10 * math.sqrt(1 - 0.5 ** (1 / 3)), rel=1e-13)
    assert d.var(0.5) == d.quantile(0.5)
    assert (d.quantile(0.0), d.quantile(1.0)) == (0.0, 10.0)
    assert (d.cdf(-1.0), d.cdf(10.0), d.cdf(11.0)) == (0.0, 1.0, 1.0)
    for a, b in [(0.2, 0.5), (0.7, 40.0), (7.0, 0.3), (50.0, 2.0)]:
        d = Kumaraswamy(a, b, 2500.0)
        for x in [1e-6, 3.0, 400.0, 1900.0]:
            z = (x / 2500.0) ** a
            assert d.survival(x) == pytest.approx((1 - z) ** b, rel=1e-11)
            assert d.cdf(x) + d.survival(x) == pytest.approx(1.0, abs=1e-14)
    with pytest.raises(ValueError):
        d.quantile(1.5)


def moment(a, b, scale, k):
    """E[X^k] = scale^k b B(1 + k/a, b), the beta function in log-gammas."""
    ln_beta = math.lgamma(1 + k / a) + math.lgamma(b) - math.lgamma(1 + k / a + b)
    return scale**k * b * math.exp(ln_beta)


def test_the_moments_are_b_times_a_beta_function():
    # E[X^k] = scale^k b B(1 + k/a, b). Shapes 2 and 3 on [0, 10]:
    # E[X] = 30 Γ(3/2) Γ(3) / Γ(9/2) = 32/7 and E[X^2] = 300 B(2, 3) = 25.
    d = Kumaraswamy(2.0, 3.0, 10.0)
    assert d.mean() == pytest.approx(32 / 7, rel=1e-13)
    assert d.variance() == pytest.approx(25 - (32 / 7) ** 2, rel=1e-12)
    assert d.std() == pytest.approx(math.sqrt(25 - (32 / 7) ** 2), rel=1e-12)
    for a, b in [(0.3, 4.0), (0.7, 1.5), (5.0, 0.8), (12.0, 9.0)]:
        d = Kumaraswamy(a, b, 10.0)
        mean = moment(a, b, 10.0, 1)
        assert d.mean() == pytest.approx(mean, rel=1e-12)
        assert d.variance() == pytest.approx(moment(a, b, 10.0, 2) - mean**2, rel=1e-10)
    # Uniform on [0, 10]: skewness 0 and excess kurtosis -6/5.
    uniform = Kumaraswamy(1.0, 1.0, 10.0)
    assert uniform.skewness() == pytest.approx(0.0, abs=1e-12)
    assert uniform.excess_kurtosis() == pytest.approx(-1.2, abs=1e-12)


def test_shape_one_is_a_beta():
    # a = 1 is the Beta with shapes 1 and b; b = 1 is the power distribution,
    # the Beta with shapes a and 1.
    for shape in [0.3, 1.0, 2.5, 40.0]:
        for k, beta in [
            (Kumaraswamy(1.0, shape, 400.0), Beta(1.0, shape, 400.0)),
            (Kumaraswamy(shape, 1.0, 400.0), Beta(shape, 1.0, 400.0)),
        ]:
            for x in [2.0, 40.0, 150.0, 320.0]:
                assert k.cdf(x) == pytest.approx(beta.cdf(x), rel=1e-10)
                assert k.lev(x) == pytest.approx(beta.lev(x), rel=1e-10)
            for p in [0.01, 0.5, 0.999]:
                assert k.quantile(p) == pytest.approx(beta.quantile(p), rel=1e-10)
            assert k.mean() == pytest.approx(beta.mean(), rel=1e-10)
            assert k.variance() == pytest.approx(beta.variance(), rel=1e-10)
            assert k.layer(80.0, 120.0) == pytest.approx(beta.layer(80.0, 120.0), rel=1e-10)


def test_the_limited_expected_value_and_the_layers():
    # The power distribution F(x) = (x / scale)^a: E[min(X, u)] is
    # u - u^(a+1) / ((a + 1) scale^a).
    power = Kumaraswamy(3.0, 1.0, 400.0)
    assert power.lev(100.0) == pytest.approx(100.0 - 100.0**4 / (4 * 400.0**3), rel=1e-13)
    d = Kumaraswamy(0.7, 1.5, 400.0)
    for u in [1.0, 60.0, 250.0, 399.0]:
        assert d.lev(u) + d.stop_loss(u) == pytest.approx(d.mean(), rel=1e-12)
    assert d.layer(100.0, 50.0) == pytest.approx(d.lev(150.0) - d.lev(50.0), rel=1e-12)
    assert d.lev(400.0) == d.mean()
    assert d.layer(10.0, 400.0) == 0.0
    assert d.layer_variance(100.0, 50.0) == pytest.approx(
        d.layer_second_moment(100.0, 50.0) - d.layer(100.0, 50.0) ** 2, rel=1e-12
    )
    # With a = 1 the expected excess over u is scale (1 - u/scale)^(b+1) / (b+1).
    excess = Kumaraswamy(1.0, 40.0, 400.0).stop_loss(396.0)
    assert excess == pytest.approx(400.0 * 0.01**41 / 41, rel=1e-12)


def test_draws_are_the_quantiles_of_the_uniforms():
    d = Kumaraswamy(2.0, 3.0, 10.0)
    draws = d.sample(20_000, seed=1337, stream=4)
    assert draws == d.sample(20_000, seed=1337, stream=4)
    assert draws != d.sample(20_000, seed=1337, stream=5)
    assert all(0.0 < x < 10.0 for x in draws)
    # Inverse transform: the draws of two members from one stream are the
    # quantiles of the same uniforms, so they map onto each other through
    # the distribution function of one and the quantile of the other.
    other = Kumaraswamy(0.7, 1.5, 3.0)
    mapped = [other.quantile(d.cdf(x)) for x in draws[:200]]
    assert mapped == pytest.approx(other.sample(200, seed=1337, stream=4), rel=1e-9)
    assert sum(draws) / len(draws) == pytest.approx(d.mean(), rel=0.01)
    # The empirical distribution function is within the 0.1% point of the
    # Kolmogorov statistic, 1.95 / sqrt(n).
    ordered = sorted(draws)
    n = len(ordered)
    distance = max(
        max((i + 1) / n - d.cdf(x), d.cdf(x) - i / n) for i, x in enumerate(ordered)
    )
    assert distance < 1.95 / math.sqrt(n)


def test_the_document_round_trip():
    d = Kumaraswamy(0.1 + 0.2, 3.5, 5000.0)
    text = to_json(d)
    assert json.loads(text) == {
        "format": "risk_rs.distribution",
        "format_version": 1,
        "family": "kumaraswamy",
        "a": 0.1 + 0.2,
        "b": 3.5,
        "scale": 5000.0,
    }
    back = from_json(text)
    assert type(back) is Kumaraswamy
    assert to_json(back) == text
    assert (back.a, back.b, back.scale) == (d.a, d.b, d.scale)
    assert back.mean().hex() == d.mean().hex()
    assert back.quantile(0.9).hex() == d.quantile(0.9).hex()
    again = pickle.loads(pickle.dumps(d))
    assert type(again) is Kumaraswamy and to_json(again) == text
    with pytest.raises(ValueError):
        from_json(text.replace("3.5", "-3.5"))


def test_it_goes_wherever_a_severity_does():
    d = Kumaraswamy(2.0, 3.0, 10.0)
    window = Truncated(d, 2.0, 8.0)
    assert type(window.severity) is Kumaraswamy
    assert window.cdf(8.0) == 1.0
    mixture = Mixture([(0.5, d), (0.5, Beta(2.0, 3.0, 10.0))])
    assert mixture.mean() == pytest.approx(0.5 * d.mean() + 0.5 * 4.0, rel=1e-13)
    back = from_json(to_json(mixture))
    assert back.mean() == mixture.mean()
    assert json.loads(to_json(window))["inner"]["family"] == "kumaraswamy"

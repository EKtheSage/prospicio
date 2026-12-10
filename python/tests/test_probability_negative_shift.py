"""``Affine`` with a negative shift (#1340): a severity whose origin lies below
zero. Its moments, limited values and excess are those of the loss as it is,
a layer attaches at zero or above, and what needs a loss from zero up refuses
it with an error that gives the lower end of the support. The Rust tests are
``validation/tests/probability_negative_shift.rs``."""

import math

import pytest
from prospicio.aggregate import recommend_grid
from prospicio.distributions import (
    Affine,
    Gamma,
    GeneralizedPareto,
    Grid,
    Lognormal,
    Mixture,
    Poisson,
    PolicyLimits,
    Truncated,
    from_json,
    to_json,
)
from prospicio.pricing import ilf


def shifted():
    # exp(5 + 0.5 Z) - 100, negative with a probability of about 21%.
    return Affine(Lognormal(5.0, 0.5), shift=-100.0)


def test_construction_and_the_moments():
    y = shifted()
    assert (y.scale, y.shift) == (1.0, -100.0)
    # The mean moves with the shift; the variance and the skewness, which is
    # (w + 2) sqrt(w - 1) with w = exp(sdlog^2), do not.
    w = math.exp(0.25)
    assert y.mean() == pytest.approx(math.exp(5.125) - 100.0, rel=1e-14)
    assert y.variance() == pytest.approx((w - 1.0) * math.exp(10.25), rel=1e-14)
    assert y.skewness() == pytest.approx((w + 2.0) * math.sqrt(w - 1.0), rel=1e-13)
    assert y.cdf(-100.0) == 0.0 and 0.2 < y.cdf(0.0) < 0.22
    q = y.quantile(0.05)
    assert q < 0.0 and y.cdf(q) == pytest.approx(0.05, rel=1e-13)
    assert y.quantile(0.0) == -100.0


def test_limited_values_and_the_excess_are_of_the_loss_as_it_is():
    y, x = shifted(), Lognormal(5.0, 0.5)
    # E[min(Y, l)] = -100 + E[min(X, l + 100)], also at a negative limit.
    for limit in (-50.0, 0.0, 80.0, 2000.0):
        assert y.lev(limit) == pytest.approx(-100.0 + x.lev(limit + 100.0), rel=1e-14)
        assert y.stop_loss(limit) == pytest.approx(x.stop_loss(limit + 100.0), rel=1e-14)
        assert y.lev(limit) + y.stop_loss(limit) == pytest.approx(y.mean(), rel=1e-13)
    # At or below the lower end the limit is paid in full.
    assert y.lev(-150.0) == -150.0 and y.lev(-100.0) == -100.0
    assert y.stop_loss(-150.0) == y.mean() + 150.0
    assert y.lev(0.0) < 0.0
    # The tail value at risk at a level whose quantile is negative.
    q = y.quantile(0.1)
    assert q < 0.0
    assert y.tvar(0.1) == pytest.approx(q + y.stop_loss(q) / 0.9, rel=1e-14)
    assert y.tvar(0.0) == pytest.approx(y.mean(), rel=1e-14)


def test_a_layer_attaches_at_zero_or_above():
    y, x = shifted(), Lognormal(5.0, 0.5)
    assert y.layer(100.0, 25.0) == pytest.approx(x.layer(100.0, 125.0), rel=1e-14)
    assert y.layer(100.0, 25.0) == pytest.approx(y.lev(125.0) - y.lev(25.0), rel=1e-12)
    # The layer from zero pays the positive part, and a negative attachment
    # is read as zero.
    assert y.layer(40.0, 0.0) == pytest.approx(y.lev(40.0) - y.lev(0.0), rel=1e-12)
    assert y.layer(40.0, -30.0) == y.layer(40.0, 0.0)
    assert y.layer(math.inf, 0.0) > y.mean()


def test_the_document_reads_a_negative_shift_back():
    y = shifted()
    z = from_json(to_json(y))
    assert isinstance(z, Affine) and z.shift == -100.0
    assert z.lev(-50.0) == y.lev(-50.0) and z.mean() == y.mean()


def test_what_needs_a_loss_from_zero_up_refuses_it():
    y = shifted()
    refusals = [
        ("inner", lambda: Truncated(y, 0.0, 500.0)),
        ("base", lambda: PolicyLimits(y, [250.0], [1.0])),
        ("inner", lambda: Affine(y, scale=2.0, shift=500.0)),
        ("source", lambda: Grid.rounding(y, 1.0, 1024)),
        ("source", lambda: Grid.local_moment(y, 1.0, 1024)),
        ("severity", lambda: recommend_grid(Poisson(8.0), y)),
        ("severity", lambda: ilf(y, 500.0, 100.0)),
    ]
    for name, build in refusals:
        with pytest.raises(ValueError, match="needs a loss that is not negative") as error:
            build()
        assert f"{name} = -100" in str(error.value)
    with pytest.raises(ValueError, match="must be finite"):
        Affine(Lognormal(5.0, 0.5), shift=-math.inf)
    # A negative shift that leaves the support above zero is an ordinary loss.
    above = Affine(Gamma(2.0, 50.0), shift=40.0)
    assert Truncated(Affine(above, shift=-30.0), 20.0, 400.0).mean() > 20.0


def test_a_generalized_pareto_from_a_negative_location_follows_the_same_rules():
    # A unit exponential less 1: E[min(X, l)] = -exp(-(l + 1)) from -1 up.
    x = GeneralizedPareto(0.0, 1.0, location=-1.0)
    for limit in (-0.5, 0.0, 0.5, 3.0):
        tail = math.exp(-(limit + 1.0))
        assert x.lev(limit) == pytest.approx(-tail, abs=1e-15)
        assert x.stop_loss(limit) == pytest.approx(tail, abs=1e-15)
    assert x.lev(-2.0) == -2.0
    assert x.skewness() == pytest.approx(2.0, abs=1e-9)
    with pytest.raises(ValueError, match="source = -1"):
        Grid.rounding(x, 0.01, 4096)


def test_a_mixture_with_a_negative_component():
    y, g = shifted(), Gamma(2.0, 60.0)
    mixed = Mixture([(0.4, y), (0.6, g)])
    for limit in (-50.0, 0.0, 120.0):
        want = 0.4 * y.lev(limit) + 0.6 * g.lev(limit)
        assert mixed.lev(limit) == pytest.approx(want, rel=1e-14)
        assert mixed.lev(limit) + mixed.stop_loss(limit) == pytest.approx(mixed.mean(), rel=1e-13)
    # The route by the moments above the lower end does not serve it.
    assert math.isnan(mixed.skewness())

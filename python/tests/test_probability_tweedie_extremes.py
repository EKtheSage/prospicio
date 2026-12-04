"""The Tweedie distribution where its Poisson-gamma mixture is extreme
(#1235): gamma shapes near 2e12, subnormal totals, severity shapes near 1e9
and parameters whose sums are not computed. Reference values come from
validation/scripts/tweedie_extremes.py (mpmath, no prospicio)."""

import math
import struct

import pytest
from scipy import special

from prospicio.distributions import Tweedie


@pytest.mark.parametrize("phi", [2e-4, 1e-6, 1e-10, 1e-12])
def test_power_15_at_its_mean_is_half_plus_half_a_bessel_term(phi):
    # Shape-1 severities: F(y) = P(M >= N), M ~ Poisson(y / theta),
    # N ~ Poisson(lambda); at y = 1 the two means agree and
    # F(1) = (1 + e^(-2 lambda) I0(2 lambda)) / 2.
    y = Tweedie(1.0, phi, 1.5)
    want = 0.5 * (1.0 + special.i0e(4.0 / phi))
    assert y.cdf(1.0) == pytest.approx(want, abs=1e-14)
    assert y.survival(1.0) == pytest.approx(1.0 - want, abs=1e-14)


def test_power_15_interval_at_dispersion_1e12_holds_95_percent():
    # Fourier inversion of the difference of Poissons (part 3): the
    # quantiles, and the old interval [0.9999986524, 1.0000019769] held 88.71%.
    y = Tweedie(1.0, 1e-12, 1.5)
    assert y.quantile(0.025) == pytest.approx(0.99999804003672582, abs=1e-14)
    assert y.quantile(0.975) == pytest.approx(1.0000019599646949, abs=1e-14)
    assert y.cdf(0.999997) == pytest.approx(0.0013498891680554464, abs=1e-10)
    assert y.survival(1.000003) == pytest.approx(0.0013499068954490951, abs=1e-10)


@pytest.mark.parametrize(
    ("x", "want"),
    [(1e-300, 653.2306984853394), (1e-310, 675.113100873779), (1e-320, 696.995777050302), (5e-324, 704.2307048308034)],
)
def test_density_at_subnormal_totals(x, want):
    # Mean 1, dispersion 20, power 1.99999: x / theta underflows (part 1).
    assert Tweedie(1.0, 20.0, 1.99999).ln_pdf(x) == pytest.approx(want, rel=1e-12)


@pytest.mark.parametrize(
    ("x", "want"),
    [(1.004, -72437.75105418723), (1.005009090909091, -108567.86251081255), (1.006, -72276.30111894867)],
)
def test_density_with_severity_shapes_near_1e9(x, want):
    # lambda ~ 1100 claims of shape ~1e9 (part 2): the sum had overflowed to +inf.
    y = Tweedie(1.0, 0.0009090909100000001, 1.000000001)
    assert y.ln_pdf(x) == pytest.approx(want, abs=1e-7)


def test_unresolvable_parameters_keep_their_moments():
    # 1e17 claims of shape 1e13: constructs, with its moments, while the
    # distribution function is NaN and the quantile an error.
    y = Tweedie(1.0, 1e-17, 1.0000000000001)
    assert y.mean() == 1.0
    assert y.variance() == pytest.approx(1e-17, rel=1e-14)
    assert math.isnan(y.cdf(1.0))
    with pytest.raises(Exception, match="double precision"):
        y.quantile(0.5)


@pytest.mark.parametrize(
    ("x", "want"),
    [(0.9999, 4.4425777126742918), (1.0, 9.4426943851851995), (1.0002, -10.556072404672399)],
)
def test_density_near_power_1(x, want):
    # Severity shape 1e7 (part 4, 90-digit sums).
    got = Tweedie(1.0, 1e-9, 1.0000001).ln_pdf(x)
    assert got == pytest.approx(want, abs=1e-6 + 1e-12 * abs(want))


def test_density_not_determined_by_the_doubles_is_nan():
    # Gamma shapes near 1e30: the 90-digit sum from these doubles is
    # +19.80 at y = 1, and the old value was -1621.8. Distribution
    # boundaries stay exact.
    y = Tweedie(1.0, 1e-18, 1.0000000000001)
    assert math.isnan(y.ln_pdf(1.0))
    assert y.cdf(math.inf) == 1.0
    assert y.survival(math.inf) == 0.0
    assert y.layer(math.inf, 0.0) == 1.0
    assert y.layer_variance(math.inf, 0.0) == pytest.approx(1e-18, rel=1e-14)
    assert y.layer(0.0, 2.0) == 0.0


@pytest.mark.parametrize(
    ("mu", "phi", "power", "variance"),
    [(1e160, 1e-160, 1.95, 1e152), (1e-200, 1e150, 1.75, 1e-200)],
)
def test_variance_with_mean_powers_out_of_range(mu, phi, power, variance):
    # mu^p overflows or underflows while phi mu^p is a double.
    y = Tweedie(mu, phi, power)
    assert y.variance() == pytest.approx(variance, rel=1e-13)
    assert y.layer_variance(math.inf, 0.0) == pytest.approx(variance, rel=1e-13)
    second = y.layer_second_moment(math.inf, 0.0)
    assert second == (pytest.approx(variance, rel=1e-13) if mu < 1 else math.inf)


def test_third_moment_and_quantile_ends_at_extreme_scales():
    # k3 = phi^2 p mu^(2p - 1) = 1.5e160; P(Y = 0) rounds to 1.
    y = Tweedie(1e-100, 1e180, 1.5)
    assert y.layer_third_moment(math.inf, 0.0) == pytest.approx(1.5e160, rel=1e-13)
    assert y.cdf(0.0) == 1.0
    assert y.quantile(math.nextafter(1.0, 0.0)) == 0.0
    assert y.quantile(1.0) == math.inf


def test_gamma_scale_at_the_smallest_dispersion():
    # theta = phi (p - 1) mu^(p - 1) with phi the smallest subnormal.
    y = Tweedie(1e300, 5e-324, 1.5)
    assert y.severity.scale == pytest.approx(2.4703282292062327e-174, rel=1e-14)
    assert y.lambda_ == math.inf


@pytest.mark.parametrize(
    ("phi_units", "power", "mid", "want"),
    [
        (1, 1.5, 1.0, (0, 0, 1)),
        (1, 1.25, 16.0, (0, 0, 1)),
        (3, 1.5, 1.0, (1, 2, 2)),
        (5, 1.5, 1.0, (2, 2, 3)),
        # Exact midpoints at perfect powers, which ln_1p and expm1 alone put
        # on either side (exact rational arithmetic).
        (1, 1.5, 225.0, (7, 8, 8)),
        (1, 1.25, 1296.0, (1, 2, 2)),
        (1, 1.25, 10000.0, (2, 2, 3)),
        (4, 1.125, 6561.0, (1, 2, 2)),
        (2, 1.75, 81.0, (40, 40, 41)),
        (6, 1.75, 81.0, (121, 122, 122)),
    ],
)
def test_gamma_scale_rounds_once_at_subnormal_midpoints(phi_units, power, mid, want):
    # theta in units of the smallest subnormal for the means just below, at
    # and just above mid (0: refused); the middle one is an exact midpoint,
    # settled to even.
    u = 5e-324
    means = (math.nextafter(mid, 0.0), mid, math.nextafter(mid, math.inf))
    for mean, units in zip(means, want):
        if units == 0:
            with pytest.raises(Exception, match="scale"):
                Tweedie(mean, phi_units * u, power)
        else:
            assert Tweedie(mean, phi_units * u, power).severity.scale == units * u


def _double(bits):
    return struct.unpack("<d", struct.pack("<Q", bits))[0]


def _bits(x):
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def test_products_beyond_the_next_midpoint_round_to_the_exact_nearest():
    # p - 1 = 33/64: the double-double value lies more than one midpoint
    # from the exact product, which settles the double (exact rational
    # arithmetic).
    y = Tweedie(_double(0x49384F03E93FF9F5), _double(9), 1.515625)
    assert _bits(y.severity.scale) == 0x01BC999D82C41FE7
    # A held-out variance, phi^1 mu^p with p = 1.734375 (100-digit mpmath).
    y = Tweedie(_double(0x047E0E209BF04FC0), _double(0x7C9AD04B1B855328), 1.734375)
    assert _bits(y.variance()) == 0x1582588A180400A9

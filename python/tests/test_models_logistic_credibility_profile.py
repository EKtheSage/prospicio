"""Python bindings tests for profile-likelihood intervals, the identification
checks of the likelihood-ratio test and the Tweedie near power 2 in
logistic credibility (prospicio.credibility.LogisticCredibility, issue #1235).
The likelihoods and reference values are written out here, independently of
prospicio."""

import math

import pytest
from scipy import optimize, special, stats

from prospicio.credibility import ExperiencePanel, LogisticCredibility
from prospicio.distributions import Tweedie

INF = math.inf
HALF_CHI2_95 = 1.920729410347062
UNBOUNDED = {"log_shape": (-INF, INF), "log_shape_slope": (-INF, INF)}


def one_period_panel(e1, n=80):
    """n one-period training accounts: ratios 0.5, 0.5, 1.5, 1.5 repeated and
    exposures 1, e1 repeated."""
    return ExperiencePanel(
        [f"a{i:02d}" for i in range(n)],
        [2000] * n,
        [1.0 if i % 2 == 0 else e1 for i in range(n)],
        [[0.5, 0.5, 1.5, 1.5][i % 4] for i in range(n)],
        [True] * n,
    )


def gamma_model(dispersion="constant", **kwargs):
    return LogisticCredibility(
        complement="fixed",
        z_features=["intercept"],
        decay_features=None,
        fixed={"z.intercept": 0.0, **kwargs.pop("fixed", {})},
        weight_exponent=0.0,
        dispersion=dispersion,
        bounds=UNBOUNDED,
        **kwargs,
    )


def gamma_ll(log_shape, n=80):
    """Gamma log-likelihood of the panel's ratios with mean 1 and shape
    exp(log_shape)."""
    a = math.exp(log_shape)
    ratios = [[0.5, 0.5, 1.5, 1.5][i % 4] for i in range(n)]
    return sum(a * math.log(a) - math.lgamma(a) + (a - 1) * math.log(y) - a * y for y in ratios)


def test_profile_of_an_unbounded_shape_has_finite_closed_ends():
    panel = one_period_panel(math.e)
    fit = gamma_model().fit(panel, fixed_complement=[1.0] * 80)
    mle = optimize.minimize_scalar(lambda s: -gamma_ll(s), bounds=(0, 3), method="bounded",
                                   options={"xatol": 1e-12}).x
    top = gamma_ll(mle)
    lo = optimize.brentq(lambda s: top - gamma_ll(s) - HALF_CHI2_95, 0.0, mle, xtol=1e-13)
    hi = optimize.brentq(lambda s: top - gamma_ll(s) - HALF_CHI2_95, mle, 3.0, xtol=1e-13)
    iv = fit.profile_interval(panel, "log_shape")
    assert not iv["lower_open"] and not iv["upper_open"]
    assert iv["estimate"] == pytest.approx(mle, abs=1e-6)
    assert iv["lower"] == pytest.approx(lo, abs=1e-6)
    assert iv["upper"] == pytest.approx(hi, abs=1e-6)
    assert (lo, mle, hi) == pytest.approx((0.979711, 1.290417, 1.574155), abs=1e-6)


def test_profile_of_the_dispersion_slope_refuses_another_panel():
    panel = one_period_panel(math.e)
    fit = gamma_model("by_exposure").fit(panel, fixed_complement=[1.0] * 80)
    iv = fit.profile_interval(panel, "log_shape.log_exposure")
    assert (iv["lower"], iv["upper"]) == pytest.approx((-0.596877, 0.596877), abs=1e-5)
    for end in (iv["lower"], iv["upper"]):
        refit = gamma_model("by_exposure", fixed={"log_shape.log_exposure": end}).fit(
            panel, fixed_complement=[1.0] * 80
        )
        assert fit.log_likelihood - refit.log_likelihood == pytest.approx(HALF_CHI2_95, abs=1e-5)
    with pytest.raises(ValueError, match="not the fit's training panel"):
        fit.profile_interval(one_period_panel(math.exp(3.0)), "log_shape.log_exposure")


def test_profile_is_open_and_the_lrt_refuses_where_no_exposure_identifies_the_slope():
    panel = one_period_panel(1.0)
    slope = gamma_model("by_exposure").fit(panel, fixed_complement=[1.0] * 80)
    iv = slope.profile_interval(panel, "log_shape.log_exposure")
    assert iv["lower_open"] and iv["upper_open"]
    assert (iv["lower"], iv["upper"]) == (-INF, INF)
    constant = gamma_model().fit(panel, fixed_complement=[1.0] * 80)
    with pytest.raises(ValueError, match="moves no shape"):
        slope.likelihood_ratio_test(constant)
    with pytest.raises(ValueError, match="moves no shape"):
        constant.likelihood_ratio_test(slope)
    # Finite bounds far beyond the unbounded search's reach are the ends.
    far = LogisticCredibility(
        complement="fixed", z_features=["intercept"], decay_features=None,
        fixed={"z.intercept": 0.0}, weight_exponent=0.0, dispersion="by_exposure",
        bounds={"log_shape": (-INF, INF), "log_shape_slope": (-1e9, 1e9)},
    ).fit(panel, fixed_complement=[1.0] * 80)
    iv = far.profile_interval(panel, "log_shape.log_exposure")
    assert iv["lower_open"] and iv["upper_open"]
    assert (iv["lower"], iv["upper"]) == (-1e9, 1e9)
    near = one_period_panel(1.001)
    full = gamma_model("by_exposure").fit(near, fixed_complement=[1.0] * 80)
    restricted = gamma_model().fit(near, fixed_complement=[1.0] * 80)
    assert full.likelihood_ratio_test(restricted)["df"] == 1


def test_count_lrt_compares_raw_counts_and_calendar_offsets():
    accounts = [f"A{i}" for i in range(8)]
    periods = [1, 1, 1, 1, 1, 1, 1, 2]
    exposure = [10.0, 12.0, 18.0, 26.0, 15.0, 36.0, 45.0, 19.0]
    counts = [1.0, 4.0, 2.0, 6.0, 2.0, 9.0, 12.0, 0.0]

    def panel(multiplier, last_mean):
        return ExperiencePanel(
            accounts, periods, exposure, [c * multiplier for c in counts], [True] * 8,
            input="count", calendar_normalization="retrospective", period_means={2: last_mean},
        )

    original = panel(1.0, 1.0)
    for family, fixed in (("poisson", {}), ("negative_binomial", {"log_shape": 1.0})):
        def model(extra):
            return LogisticCredibility(
                family=family, z_features=["intercept"], decay_features=None,
                fixed={"z.intercept": 0.0, **fixed, **extra},
            )

        full = model({}).fit(original)
        same = model({"complement.log_exposure": 0.0}).fit(original)
        assert full.likelihood_ratio_test(same)["df"] == 1
        for other, why in ((panel(2.0, 1.0), "counts"), (panel(1.0, 2.0), "count offsets")):
            different = model({"complement.log_exposure": 0.0}).fit(other)
            with pytest.raises(ValueError, match=why):
                full.likelihood_ratio_test(different)


def tweedie_cdf(y, mu, phi, p):
    """Compound Poisson-gamma distribution function summed over ±40 Poisson
    standard deviations of the mode, with log-space Poisson weights."""
    lam = mu ** (2 - p) / (phi * (2 - p))
    alpha = (2 - p) / (p - 1)
    theta = phi * (p - 1) * mu ** (p - 1)
    sd = math.sqrt(lam)
    lo, hi = max(1, int(lam - 40 * sd)), int(lam + 40 * sd + 40)
    total = math.exp(-lam)
    for n in range(lo, hi + 1):
        u = (lam - n) / n
        g = sum((-u) ** k / k for k in range(2, 40)) if abs(u) < 0.1 else u - math.log1p(u)
        inv = 1.0 / n
        stir = inv * (1 / 12 - inv * inv * (1 / 360 - inv * inv * (1 / 1260)))
        w = math.exp(-n * g - 0.5 * math.log(2 * math.pi * n) - stir)
        total += w * special.gammainc(n * alpha, y / theta)
    return total


@pytest.mark.parametrize("power", [1.5, 1.99, 1.999])
def test_tweedie_near_power_2_matches_an_independent_sum(power):
    y = Tweedie(1.0, 0.05, power)
    for x in (0.5, 1.0, 1.5):
        want = tweedie_cdf(x, 1.0, 0.05, power)
        assert y.cdf(x) == pytest.approx(want, abs=1e-9)
        assert y.survival(x) == pytest.approx(1.0 - want, abs=1e-9)


def test_tweedie_at_power_one_minus_1e6_from_2():
    # λ = 2e7 expected claims: the old sums stopped at 1e7 claims and gave
    # cdf = survival = 0. Reference values from a mode-centred Poisson mixture
    # (validation/scripts/tweedie_large_lambda.py).
    y = Tweedie(1.0, 0.05, 1.999999)
    assert y.cdf(1.0) == pytest.approx(0.52974271847, abs=1e-10)
    assert y.survival(1.0) == pytest.approx(1 - 0.52974271847, abs=1e-10)
    assert y.cdf(100.0) == pytest.approx(1.0, abs=1e-12)
    assert y.quantile(0.975) == pytest.approx(1.4835426568, rel=1e-9)
    assert y.quantile(0.025) == pytest.approx(0.6108259554, rel=1e-9)


def test_poisson_complement_intercept_and_slope_profiles():
    # The design has two log exposures, standardized to +/-sqrt(3)/2.
    # The endpoints come from profiling the grouped Poisson likelihood.
    accounts, exposure = ["a", "b", "c", "d"], [1.0, 10000.0, 1.0, 10000.0]
    panel = ExperiencePanel(accounts, [2000] * 4, exposure, exposure, [True] * 4, input="count")

    def model(fixed):
        return LogisticCredibility(
            family="poisson", z_features=["intercept"], decay_features=None,
            fixed={"z.intercept": 0.0, **fixed}, n_starts=1,
        )

    fit = model({}).fit(panel)
    intercept = fit.profile_interval(panel, "complement.intercept")
    assert not intercept["lower_open"] and not intercept["upper_open"]
    assert intercept["lower"] == pytest.approx(-0.86915173, abs=1e-5)
    assert intercept["upper"] == pytest.approx(0.56378726, abs=1e-5)

    iv = fit.profile_interval(panel, "complement.log_exposure")
    assert not iv["lower_open"] and iv["upper_open"]
    assert iv["lower"] == pytest.approx(-0.651005, abs=1e-5)
    assert iv["upper"] == 1.0
    for v, drop in ((iv["lower"], HALF_CHI2_95), (-0.8692, None), (1.0, None)):
        refit = model({"complement.log_exposure": v}).fit(panel)
        assert refit.converged
        d = fit.log_likelihood - refit.log_likelihood
        if drop is not None:
            assert d == pytest.approx(drop, abs=1e-5)
        elif v < 0:
            assert d > HALF_CHI2_95 + 2.0
        else:
            assert d < HALF_CHI2_95 - 0.1


@pytest.mark.parametrize(("power", "want"), [(1.99999, 1.0353067177e-31), (1.9999, 8.1449510630e-32)])
def test_tweedie_lower_quantile_far_below_the_mean(power, want):
    # Mean 1, dispersion 20: reference values from a SciPy mixture searched in
    # log y (validation/scripts/tweedie_large_lambda.py, part 2).
    y = Tweedie(1.0, 20.0, power)
    q = y.quantile(0.025)
    assert q == pytest.approx(want, rel=1e-8)
    assert y.cdf(q) == pytest.approx(0.025, abs=1e-12)
    lam = 1.0 / (20.0 * (2.0 - power))
    lo, hi = max(1, int(lam - 40 * lam**0.5)), int(lam + 40 * lam**0.5 + 40)
    alpha, theta = (2 - power) / (power - 1), 20.0 * (power - 1)
    total = math.exp(-lam)
    for n in range(lo, hi + 1):
        total += math.exp(n * math.log(lam) - lam - math.lgamma(n + 1)) * special.gammainc(n * alpha, 1e-10 / theta)
    assert y.cdf(1e-10) == pytest.approx(total, abs=1e-11)


@pytest.mark.parametrize("k", [52, 50, 45, 40])
def test_tweedie_at_the_largest_double_below_2_tends_to_its_gamma_limit(k):
    # p = 2 - 2^-52 is the largest double below 2 (lambda = 9e16 at
    # dispersion 1/20); the mixture is Gamma(lambda alpha, theta) to within
    # about alpha.
    p = 2.0 - 2.0**-k
    assert k != 52 or p == math.nextafter(2.0, 1.0)
    y = Tweedie(1.0, 0.05, p)
    lam, alpha, theta = 1.0 / (0.05 * (2 - p)), (2 - p) / (p - 1), 0.05 * (p - 1)
    g = stats.gamma(lam * alpha, scale=theta)
    for x in (0.05, 0.5, 1.0, 1.5, 5.0):
        assert y.cdf(x) == pytest.approx(g.cdf(x), rel=1e-8, abs=1e-11)
        assert y.survival(x) == pytest.approx(g.sf(x), rel=1e-8, abs=1e-11)
        assert y.ln_pdf(x) == pytest.approx(g.logpdf(x), abs=1e-9)
    for level in (0.025, 0.5, 0.975):
        assert y.quantile(level) == pytest.approx(g.ppf(level), rel=1e-9)

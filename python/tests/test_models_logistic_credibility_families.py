"""Python bindings tests for the likelihood families, dispersion sub-model,
predictive coverage and profile intervals of logistic credibility
(prospicio.credibility.LogisticCredibility, Morris 2026, issue #1235)."""

import csv
import math
from pathlib import Path

import pytest
from scipy import stats

from prospicio.credibility import ExperiencePanel, LogisticCredibility

ROOT = Path(__file__).resolve().parents[2]
EXTRACT = ROOT / "target" / "logistic_credibility" / "comauto_98_07_ult.csv"

ACCOUNTS = [a for a in "ABCDEFGH" for _ in range(5)]
PERIODS = [2000, 2001, 2002, 2003, 2004] * 8
EXPOSURE = [
    100, 110, 120, 130, 140,
    300, 310, 320, 330, 340,
    900, 950, 1000, 1050, 1100,
    150, 160, 170, 180, 190,
    600, 620, 640, 660, 680,
    2000, 2100, 2200, 2300, 2400,
    50, 55, 60, 65, 70,
    4000, 4100, 4200, 4300, 4400,
]
RATIOS = [
    0.9, 0.8, 1.0, 0.95, 0.85,
    0.6, 0.7, 0.0, 0.7, 0.66,
    0.75, 0.72, 0.78, 0.74, 0.77,
    1.1, 1.2, 1.0, 1.15, 1.05,
    0.5, 0.55, 0.6, 0.52, 0.58,
    0.7, 0.71, 0.69, 0.7, 0.72,
    1.4, 0.0, 1.1, 0.9, 1.3,
    0.65, 0.66, 0.64, 0.67, 0.65,
]
COUNTS = [float(round(e * r / 10.0)) for e, r in zip(EXPOSURE, RATIOS)]
TRAIN = [p > 2000 for p in PERIODS]


def ratio_panel(ratios=RATIOS):
    return ExperiencePanel(ACCOUNTS, PERIODS, EXPOSURE, ratios, TRAIN, max_lags=3, exposure_bands=2)


def count_panel():
    return ExperiencePanel(
        ACCOUNTS, PERIODS, EXPOSURE, COUNTS, TRAIN, max_lags=3, exposure_bands=2, input="count"
    )


def params_for(model, panel):
    return [-1.2 + 0.25 * j for j in range(len(model.parameter_names(panel)))]


def estimation_rows():
    return [i for i in range(len(PERIODS)) if TRAIN[i] and EXPOSURE[i] > 0]


def tweedie_logpdf(y, mu, phi, p):
    """Dunn and Smyth's series, written out independently of prospicio."""
    lam = mu ** (2 - p) / (phi * (2 - p))
    if y == 0:
        return -lam
    alpha = (2 - p) / (p - 1)
    theta = phi * (p - 1) * mu ** (p - 1)
    terms = [
        n * math.log(lam) - lam - math.lgamma(n + 1)
        + (n * alpha - 1) * math.log(y) - y / theta - math.lgamma(n * alpha) - n * alpha * math.log(theta)
        for n in range(1, 2000)
    ]
    top = max(terms)
    return top + math.log(sum(math.exp(t - top) for t in terms))


def test_count_likelihoods_match_scipy_with_unit_weights():
    panel = count_panel()
    for family in ("poisson", "negative_binomial"):
        # weight_exponent is ignored: count rows have weight 1.
        model = LogisticCredibility(family=family, weight_exponent=1.0)
        theta = params_for(model, panel)
        names = model.parameter_names(panel)
        rate = model.components(panel, theta)["rate"]
        expected = 0.0
        for i in estimation_rows():
            m = EXPOSURE[i] * rate[i]
            if family == "poisson":
                expected += stats.poisson.logpmf(COUNTS[i], m)
            else:
                k = math.exp(theta[names.index("log_shape")])
                expected += stats.nbinom.logpmf(COUNTS[i], k, k / (k + m))
        assert model.log_likelihood(panel, theta) == pytest.approx(expected, rel=1e-10)
    assert "log_shape" not in LogisticCredibility(family="poisson").parameter_names(panel)


def test_tweedie_and_gamma_by_exposure_likelihoods_are_the_densities():
    panel = ratio_panel()
    model = LogisticCredibility(family="tweedie", power=1.6, weight_exponent=0.0)
    theta = params_for(model, panel)
    names = model.parameter_names(panel)
    rate = model.components(panel, theta)["rate"]
    phi = math.exp(-theta[names.index("log_shape")])
    expected = sum(tweedie_logpdf(RATIOS[i], rate[i], phi, 1.6) for i in estimation_rows())
    assert model.log_likelihood(panel, theta) == pytest.approx(expected, rel=1e-9)

    positive = [r if r > 0 else 0.5 for r in RATIOS]
    pos = ratio_panel(positive)
    model = LogisticCredibility(dispersion="by_exposure", weight_exponent=0.0)
    names = model.parameter_names(pos)
    assert names[4:6] == ["log_shape", "log_shape.log_exposure"]
    theta = params_for(model, pos)
    rate = model.components(pos, theta)["rate"]
    train_log_e = [math.log(EXPOSURE[i]) for i in estimation_rows()]
    centre = sum(train_log_e) / len(train_log_e)
    expected = 0.0
    for i in estimation_rows():
        a = math.exp(theta[4] + theta[5] * (math.log(EXPOSURE[i]) - centre))
        expected += stats.gamma.logpdf(positive[i], a, scale=rate[i] / a)
    assert model.log_likelihood(pos, theta) == pytest.approx(expected, rel=1e-10)


def test_predictive_intervals_quantiles_and_coverage():
    panel = count_panel()
    fit = LogisticCredibility(family="negative_binomial", n_starts=2).fit(panel)
    p = fit.predictive(panel, level=0.9)
    assert p["target"] == "count" and p["level"] == 0.9
    for i in range(len(PERIODS)):
        k, m = p["shape"][i], p["mean"][i]
        assert p["upper"][i] == stats.nbinom.ppf(0.95, k, k / (k + m))
        assert p["lower"][i] == stats.nbinom.ppf(0.05, k, k / (k + m))
    q = fit.predictive_quantiles(panel, [0.05, 0.5, 0.95])
    assert q.shape == (len(PERIODS), 3)
    assert list(q[:, 0]) == p["lower"]
    held_out = [not t for t in TRAIN]
    cov = fit.coverage(panel, held_out, level=0.9)
    hits = sum(
        p["lower"][i] <= p["observed"][i] <= p["upper"][i] for i in range(len(PERIODS)) if held_out[i]
    )
    assert cov["n"] == sum(held_out) and cov["covered"] == hits
    assert sum(b["n"] for b in cov["bands"]) == cov["n"]
    assert fit.dispersion_coefficients[1] == 0.0

    gamma = LogisticCredibility(n_starts=2).fit(ratio_panel([r if r > 0 else 0.5 for r in RATIOS]))
    pg = gamma.predictive(ratio_panel([r if r > 0 else 0.5 for r in RATIOS]))
    shape = math.exp(gamma.coefficients["log_shape"])
    rate = gamma.components["rate"]
    for i in range(len(PERIODS)):
        assert pg["lower"][i] == pytest.approx(stats.gamma.ppf(0.025, shape, scale=rate[i] / shape), rel=1e-9)
        assert pg["upper"][i] == pytest.approx(stats.gamma.ppf(0.975, shape, scale=rate[i] / shape), rel=1e-9)


def test_profile_interval_ends_where_the_likelihood_drops_by_the_chi_square_half_quantile():
    panel = count_panel()
    model = LogisticCredibility(family="poisson", decay_features=None)
    fit = model.fit(panel)
    iv = fit.profile_interval(panel, "z.intercept")
    assert iv["lower"] <= iv["estimate"] <= iv["upper"]
    half = stats.chi2.ppf(0.95, 1) / 2
    for end, open_ in ((iv["lower"], iv["lower_open"]), (iv["upper"], iv["upper_open"])):
        if open_:
            continue
        restricted = LogisticCredibility(family="poisson", decay_features=None, fixed={"z.intercept": end}).fit(panel)
        assert fit.log_likelihood - restricted.log_likelihood == pytest.approx(half, abs=1e-4)
    with pytest.raises(ValueError, match="priors"):
        LogisticCredibility(family="poisson", priors="listing_4").fit(panel).profile_interval(panel, "z.intercept")


def test_invalid_family_arguments():
    with pytest.raises(ValueError, match="power"):
        LogisticCredibility(family="tweedie")
    with pytest.raises(ValueError, match="power applies only"):
        LogisticCredibility(power=1.5)
    with pytest.raises(ValueError, match="unknown dispersion"):
        LogisticCredibility(dispersion="exposure")
    with pytest.raises(ValueError, match="no dispersion"):
        LogisticCredibility(family="poisson", dispersion="by_exposure").fit(count_panel())
    with pytest.raises(ValueError, match="Count"):
        LogisticCredibility(family="poisson").fit(ratio_panel())
    with pytest.raises(ValueError, match="1 < p < 2"):
        LogisticCredibility(family="tweedie", power=2.0).fit(ratio_panel())
    assert "tweedie" in repr(LogisticCredibility(family="tweedie", power=1.5))


@pytest.mark.skipif(not EXTRACT.exists(), reason="runtime Commercial Auto extract not built")
def test_commercial_auto_dispersion_by_exposure_matches_the_scipy_port():
    rows = list(csv.DictReader(EXTRACT.open()))
    years = [int(r["accident_year"]) for r in rows]
    p = ExperiencePanel(
        [r["company_code"] for r in rows],
        years,
        [float(r["earned_prem_net"]) for r in rows],
        [float(r["incurred_loss"]) for r in rows],
        [2001 <= y <= 2005 for y in years],
        input="amount",
        calendar_normalization="retrospective",
    )
    ref = {}
    lines = (ROOT / "validation" / "reference" / "logistic_credibility_dispersion_comauto.csv").read_text().splitlines()
    for rec in csv.DictReader(line for line in lines if not line.startswith("#")):
        ref[(rec["case"], rec["quantity"], rec["arg"])] = float(rec["expected"])
    case = "scalar_exposure_w0"
    params = [ref[(case, "par", str(j))] for j in range(7)]
    model = LogisticCredibility(dispersion="by_exposure", weight_exponent=0.0)
    assert model.log_likelihood(p, params) == pytest.approx(-ref[(case, "nll", "train")], rel=1e-9)
    fit = model.fit(p)
    assert fit.log_likelihood >= -ref[(case, "nll", "train")] - 1e-6
    assert fit.params == pytest.approx(params, abs=5e-3)
    phi0, phi1 = fit.dispersion_coefficients
    assert phi1 == pytest.approx(params[5], abs=5e-3)
    assert phi0 == pytest.approx(ref[(case, "phi0_raw", "train")], abs=5e-2)
    cov = fit.coverage(p, [y >= 2006 for y in years])
    assert cov["n"] == 192
    assert abs(cov["covered"] - ref[(case, "covered", "all")]) <= 1

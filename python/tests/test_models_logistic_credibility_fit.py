"""Python bindings tests for the joint gamma fit of logistic credibility
(prospicio.credibility.LogisticCredibility, Morris 2026, issue #1234)."""

import math
from pathlib import Path

import pytest

from prospicio.credibility import (
    ExperiencePanel,
    LogisticCredibility,
    LogisticCredibilityFit,
)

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
    0.6, 0.7, 0.65, 0.7, 0.66,
    0.75, 0.72, 0.78, 0.74, 0.77,
    1.1, 1.2, 1.0, 1.15, 1.05,
    0.5, 0.55, 0.6, 0.52, 0.58,
    0.7, 0.71, 0.69, 0.7, 0.72,
    1.4, 0.6, 1.1, 0.9, 1.3,
    0.65, 0.66, 0.64, 0.67, 0.65,
]


def panel():
    return ExperiencePanel(
        ACCOUNTS, PERIODS, EXPOSURE, RATIOS, [p > 2000 for p in PERIODS], max_lags=3
    )


def gamma_loglik(y, shape, mean):
    return (
        shape * math.log(shape)
        - shape * math.log(mean)
        + (shape - 1.0) * math.log(y)
        - shape * y / mean
        - math.lgamma(shape)
    )


def test_log_likelihood_matches_an_independent_formula():
    p = panel()
    model = LogisticCredibility(weight_exponent=0.5)
    names = model.parameter_names(p)
    assert names == [
        "complement.intercept",
        "complement.log_exposure",
        "z.intercept",
        "z.log_lookback_exposure",
        "log_shape",
        "decay.intercept",
    ]
    params = [-0.2, 0.1, 0.3, 0.4, 2.5, 0.7]
    comp = model.components(p, params)
    rows = [i for i in range(p.n_rows) if p.is_train[i]]
    w = [p.exposure[i] ** 0.5 for i in rows]
    mean_w = sum(w) / len(w)
    shape = math.exp(params[4])
    want = sum(
        wi / mean_w * gamma_loglik(p.response[i], shape, comp["rate"][i])
        for wi, i in zip(w, rows)
    )
    assert model.log_likelihood(p, params) == pytest.approx(want, rel=1e-12)
    # The components follow their definitions row by row.
    lam = 1.0 / (1.0 + math.exp(-params[5]))
    for i in rows:
        z = 1.0 / (1.0 + math.exp(-(params[2] + params[3] * p.log_lookback_exposure_std[i])))
        mu = math.exp(params[0] + params[1] * p.log_exposure_std[i])
        ex = p.lag_exposures[i]
        lr = p.lag_responses[i]
        num = sum(lam**k * ex[k] * lr[k] for k in range(3) if ex[k] > 0)
        den = sum(lam**k * ex[k] for k in range(3) if ex[k] > 0)
        assert comp["z"][i] == pytest.approx(z, rel=1e-13)
        assert comp["complement"][i] == pytest.approx(mu, rel=1e-13)
        assert comp["experience"][i] == pytest.approx(num / den, rel=1e-13)
        assert comp["rate"][i] == pytest.approx((1 - z) * mu + z * num / den, rel=1e-13)


def test_rolling_buhlmann_straub_is_nested_exactly():
    p = panel()
    scale = p.standardization.log_lookback_exposure
    k, market = 900.0, 0.8
    model = LogisticCredibility(complement_features=["intercept"], decay_features=None)
    assert model.parameter_names(p) == [
        "complement.intercept",
        "z.intercept",
        "z.log_lookback_exposure",
        "log_shape",
    ]
    comp = model.components(p, [math.log(market), scale["mean"] - math.log(k), scale["sd"], 2.0])
    for i in range(p.n_rows):
        e = p.lookback_exposure[i]
        if e > 0:
            assert comp["z"][i] == pytest.approx(e / (e + k), abs=1e-12)
            assert comp["implied_k"][i] == pytest.approx(k, rel=1e-9)
            assert comp["decay"][i] == 1.0
            assert math.isinf(comp["mean_memory"][i])
        else:
            assert comp["z"][i] == 0.0
            assert comp["rate"][i] == pytest.approx(market, rel=1e-15)
    # A restricted fit with the B-S slope has raw slope 1 and one K.
    fit = LogisticCredibility(
        complement_features=["intercept"],
        decay_features=None,
        fixed={"z.log_lookback_exposure": scale["sd"]},
    ).fit(p)
    a, b = fit.raw_z_coefficients
    assert b == pytest.approx(1.0, abs=1e-12)
    assert fit.fixed == [False, False, True, False]
    assert math.isnan(fit.standard_errors[2])


def test_fit_inference_prediction_and_lr_test():
    p = panel()
    full = LogisticCredibility(n_starts=3).fit(p)
    assert isinstance(full, LogisticCredibilityFit)
    assert full.converged
    assert full.n_obs == 32
    assert full.n_accounts == 8
    assert full.n_estimated == 6
    assert len(full.starts) == 3
    assert [s["kind"] for s in full.starts] == ["nested_bs", "companion", "uniform"]
    best = max(s["objective"] for s in full.starts)
    assert full.log_posterior == pytest.approx(best, rel=1e-12)
    assert full.log_prior == 0.0
    se = full.standard_errors
    for j, at_bound in enumerate(full.at_bound):
        assert math.isnan(se[j]) == at_bound
    cov = full.covariance
    assert len(cov) == 6 and len(cov[0]) == 6
    assert set(full.coefficients) == set(full.names)
    comp = full.components
    assert len(comp["rate"]) == p.n_rows
    # A genuine nested restriction: the B-S slope on the same rows.
    sd = p.standardization.log_lookback_exposure["sd"]
    restricted = LogisticCredibility(n_starts=3, fixed={"z.log_lookback_exposure": sd}).fit(p)
    lr = full.likelihood_ratio_test(restricted)
    assert lr["df"] == 1
    assert lr["statistic"] == pytest.approx(
        max(0.0, 2 * (full.log_likelihood - restricted.log_likelihood)), rel=1e-12, abs=1e-12
    )
    assert 0.0 <= lr["p_value"] <= 1.0
    assert lr["weighted"] is True
    assert isinstance(lr["boundary"], bool)
    # New rows, scored with the training standardisation: an unseen account
    # with no history takes the complement, a known one blends its history.
    new = p.score_new(
        ["NEW"] + ["A"] * 6,
        [2005, 2000, 2001, 2002, 2003, 2004, 2005],
        [500.0] + EXPOSURE[:5] + [150.0],
        [0.0] + RATIOS[:5] + [0.0],
    )
    pred = full.predict(new)
    assert pred["z"][0] == 0.0
    assert pred["rate"][0] == pytest.approx(pred["complement"][0], rel=1e-15)
    a_2005 = [i for i in range(new.n_rows) if new.accounts[i] == "A" and new.periods[i] == 2005]
    assert len(a_2005) == 1
    assert pred["z"][a_2005[0]] > 0.0
    assert pred["effective_lookback"][a_2005[0]] >= 1.0


def test_priors_presets_geometric_blend_and_fixed_complement():
    p = panel()
    mle = LogisticCredibility().fit(p)
    map4 = LogisticCredibility(priors="listing_4").fit(p)
    assert map4.log_prior < 0.0
    assert map4.log_posterior == pytest.approx(map4.log_likelihood + map4.log_prior)
    assert map4.log_likelihood <= mle.log_likelihood + 1e-8
    custom = LogisticCredibility(
        priors={"preset": "listing_2", "z.log_lookback_exposure": (1.0, 0.1), "log_shape": None}
    ).fit(p)
    assert custom.coefficients["z.log_lookback_exposure"] == pytest.approx(1.0, abs=0.35)
    geo = LogisticCredibility(blend="geometric", decay_features="bands").fit(p)
    assert geo.names[-3:] == ["decay.band:Small", "decay.band:Mid", "decay.band:Large"]
    fixed = LogisticCredibility(complement="fixed").fit(p, fixed_complement=[0.75] * p.n_rows)
    assert fixed.names[0] == "z.intercept"
    assert fixed.components["complement"][0] == 0.75
    with pytest.raises(ValueError, match="fixed_complement"):
        LogisticCredibility(complement="fixed").fit(p)
    with pytest.raises(ValueError, match="fixed-complement"):
        fixed.predict(p)


def test_likelihood_ratio_test_refuses_what_it_cannot_establish():
    p = panel()
    full = LogisticCredibility(n_starts=3).fit(p)
    sd = p.standardization.log_lookback_exposure["sd"]
    # Different case weights (omega 0 against 1) on the same rows.
    with pytest.raises(ValueError, match="case weights"):
        full.likelihood_ratio_test(LogisticCredibility(weight_exponent=0.0, decay_features=None).fit(p))
    # A different sample of the same size.
    other = ExperiencePanel(
        ACCOUNTS, PERIODS, EXPOSURE, [r * (1.5 if a == "H" else 1.0) for a, r in zip(ACCOUNTS, RATIOS)],
        [q > 2000 for q in PERIODS], max_lags=3,
    )
    with pytest.raises(ValueError, match="different responses"):
        full.likelihood_ratio_test(LogisticCredibility(fixed={"z.log_lookback_exposure": sd}).fit(other))
    # Posterior modes and unconverged fits.
    with pytest.raises(ValueError, match="priors"):
        full.likelihood_ratio_test(
            LogisticCredibility(priors="listing_4", fixed={"z.log_lookback_exposure": sd}).fit(p)
        )
    stopped = LogisticCredibility(max_iterations=0, fixed={"z.log_lookback_exposure": sd}).fit(p)
    assert not stopped.converged
    with pytest.raises(ValueError, match="did not converge"):
        full.likelihood_ratio_test(stopped)
    # No decay is outside a scalar decay bounded by logit(lambda) <= 6 ...
    with pytest.raises(ValueError, match="cannot reach"):
        full.likelihood_ratio_test(LogisticCredibility(decay_features=None).fit(p))
    # ... and a boundary limit when the decay is unbounded above.
    bounds = {"decay_level": (-6.0, math.inf)}
    open_full = LogisticCredibility(n_starts=3, bounds=bounds).fit(p)
    lr = open_full.likelihood_ratio_test(LogisticCredibility(bounds=bounds, decay_features=None).fit(p))
    assert lr["df"] == 1 and lr["boundary"] is True


def make_panel(exposure=EXPOSURE, ratios=RATIOS, bands=3):
    return ExperiencePanel(
        ACCOUNTS, PERIODS, exposure, ratios, [q > 2000 for q in PERIODS],
        max_lags=3, exposure_bands=bands,
    )


def test_likelihood_ratio_test_needs_the_restricted_family_inside_the_full_one():
    p = panel()
    sd = p.standardization.log_lookback_exposure["sd"]
    full = LogisticCredibility(n_starts=3).fit(p)
    slope = LogisticCredibility(n_starts=3, fixed={"z.log_lookback_exposure": sd}).fit(p)
    base = full.likelihood_ratio_test(slope)
    # Crossed fixed coefficients: the full fit fixes the complement at the
    # restricted fit's value, where the restricted fit leaves it free.
    sub = LogisticCredibility(
        n_starts=3, fixed={"z.log_lookback_exposure": sd, "decay.intercept": 0.0}
    ).fit(p)
    c = sub.coefficients["complement.intercept"]
    crossed = LogisticCredibility(n_starts=3, fixed={"complement.intercept": c}).fit(p)
    with pytest.raises(ValueError, match="complement level for band Small"):
        crossed.likelihood_ratio_test(sub)
    # A stricter full interval than the restricted [-2, 2], the optimum inside it.
    v = slope.coefficients["complement.intercept"]
    narrow = LogisticCredibility(
        n_starts=3, bounds={"complement_intercept": (v - 0.2, v + 0.2)}
    ).fit(p)
    with pytest.raises(ValueError, match="complement level for band Small"):
        narrow.likelihood_ratio_test(slope)
    # An extra column fixed at 0 is inert; fixed elsewhere it is not.
    lags = ["intercept", "log_lookback_exposure", "lag_count"]
    inert = LogisticCredibility(
        n_starts=3, z_features=lags, fixed={"z.lag_count": 0.0, "z.log_lookback_exposure": sd}
    ).fit(p)
    lr = full.likelihood_ratio_test(inert)
    assert lr["df"] == 1
    assert lr["statistic"] == pytest.approx(base["statistic"], rel=1e-6, abs=1e-6)
    active = LogisticCredibility(
        n_starts=3, z_features=lags, fixed={"z.lag_count": 0.25, "z.log_lookback_exposure": sd}
    ).fit(p)
    with pytest.raises(ValueError, match="no counterpart"):
        full.likelihood_ratio_test(active)
    # A scalar decay maps onto every band of a complete band design.
    banded = LogisticCredibility(n_starts=3, decay_features="bands").fit(p)
    assert banded.likelihood_ratio_test(full)["df"] == 2


def test_likelihood_ratio_test_compares_what_defines_the_likelihoods():
    p = panel()
    sd = p.standardization.log_lookback_exposure["sd"]
    full = LogisticCredibility(n_starts=3).fit(p)
    base = full.likelihood_ratio_test(
        LogisticCredibility(n_starts=3, fixed={"z.log_lookback_exposure": sd}).fit(p)
    )
    # A band partition that neither model reads.
    lr = full.likelihood_ratio_test(
        LogisticCredibility(n_starts=3, fixed={"z.log_lookback_exposure": sd}).fit(make_panel(bands=2))
    )
    assert lr["statistic"] == pytest.approx(base["statistic"], rel=1e-6, abs=1e-6)
    # Equal exposures give equal case weights: not weighted.
    flat = dict(
        complement_features=["intercept"], z_features=["intercept"], decay_features=None, n_starts=3
    )
    stats = []
    for e in (0.1, 1.0):
        q = make_panel(exposure=[e] * 40)
        lr = LogisticCredibility(**flat).fit(q).likelihood_ratio_test(
            LogisticCredibility(**flat, fixed={"z.intercept": 0.0}).fit(q)
        )
        assert lr["weighted"] is False and lr["df"] == 1
        stats.append(lr["statistic"])
    assert stats[0] == pytest.approx(4.172748, abs=1e-5)
    assert stats[1] == pytest.approx(stats[0], abs=1e-8)
    # A tiny weight is unequal, and tiny differences still differ.
    tiny = [1.0] * 40
    tiny[1] = 1e-14
    q = make_panel(exposure=tiny)
    unrestricted = LogisticCredibility(**flat).fit(q)
    assert unrestricted.likelihood_ratio_test(
        LogisticCredibility(**flat, fixed={"z.intercept": 0.0}).fit(q)
    )["weighted"] is True
    with pytest.raises(ValueError, match="case weights"):
        unrestricted.likelihood_ratio_test(
            LogisticCredibility(**flat, weight_exponent=0.98, fixed={"z.intercept": 0.0}).fit(q)
        )
    a, b = RATIOS[:], RATIOS[:]
    a[-1], b[-1] = 1e-12, 2e-12
    with pytest.raises(ValueError, match="different responses"):
        LogisticCredibility(**flat).fit(make_panel(ratios=a)).likelihood_ratio_test(
            LogisticCredibility(**flat, fixed={"z.intercept": 0.0}).fit(make_panel(ratios=b))
        )


def test_likelihood_ratio_test_imposes_fixed_constraints():
    p = panel()
    sd = p.standardization.log_lookback_exposure["sd"]
    full = LogisticCredibility(n_starts=3).fit(p)
    slope = LogisticCredibility(n_starts=3, fixed={"z.log_lookback_exposure": sd}).fit(p)
    base = full.likelihood_ratio_test(slope)
    # A band of another partition fixed at 0 is not read; fixed elsewhere or
    # free, it is, and the partitions differ.
    two = make_panel(bands=2)
    band = "band:" + two.standardization.exposure_band_names[0]
    z = ["intercept", "log_lookback_exposure", band]

    def banded(value=None):
        fixed = {"z.log_lookback_exposure": sd}
        if value is not None:
            fixed["z." + band] = value
        return LogisticCredibility(n_starts=3, z_features=z, fixed=fixed).fit(two)

    lr = full.likelihood_ratio_test(banded(0.0))
    assert lr["df"] == 1
    assert lr["statistic"] == pytest.approx(base["statistic"], rel=1e-6, abs=1e-6)
    for value in (0.1, None):
        with pytest.raises(ValueError, match="standardised features"):
            full.likelihood_ratio_test(banded(value))
    # A reference band fixed at 0 is not aliased: the same test as leaving it out.
    lr_two = LogisticCredibility(
        n_starts=3, decay_features=["intercept", "band:Mid", "band:Large"]
    ).fit(p).likelihood_ratio_test(full)
    three = ["intercept", "band:Small", "band:Mid", "band:Large"]
    lr = LogisticCredibility(
        n_starts=3, decay_features=three, fixed={"decay.band:Small": 0.0}
    ).fit(p).likelihood_ratio_test(full)
    assert lr_two["df"] == lr["df"] == 2
    assert lr_two["statistic"] == pytest.approx(0.0029284, abs=1e-6)
    assert lr["statistic"] == pytest.approx(lr_two["statistic"], rel=1e-6, abs=1e-6)
    # Levels, not one parametrisation: Small fixed at 0.5 beside a free
    # intercept nests a scalar decay in [-4, 4] but not one in [-6, 6], with
    # the statistic of the design that omits Small and shifts the bounds.
    shifted = LogisticCredibility(
        n_starts=3, decay_features=three, fixed={"decay.band:Small": 0.5}
    ).fit(p)
    with pytest.raises(ValueError, match="decay level for band Small"):
        shifted.likelihood_ratio_test(full)
    scalar = LogisticCredibility(n_starts=3, bounds={"decay_level": (-4.0, 4.0)}).fit(p)
    lr = shifted.likelihood_ratio_test(scalar)
    assert lr["df"] == 2 and lr["statistic"] == pytest.approx(0.019391213938, abs=1e-8)
    omitted = LogisticCredibility(
        n_starts=3, decay_features=["intercept", "band:Mid", "band:Large"],
        bounds={"decay_level": (-5.5, 6.5), "decay_slope": (-5.5, 4.5)},
    ).fit(p)
    assert omitted.log_likelihood == pytest.approx(shifted.log_likelihood, abs=1e-9)
    assert omitted.likelihood_ratio_test(scalar)["statistic"] == pytest.approx(
        lr["statistic"], rel=1e-6, abs=1e-6
    )
    with pytest.raises(ValueError, match="full fit is aliased"):
        LogisticCredibility(n_starts=3, decay_features=three).fit(p).likelihood_ratio_test(full)


def test_likelihood_ratio_test_judges_identification_and_edges():
    def trained(mask, bands=3):
        return ExperiencePanel(
            ACCOUNTS, PERIODS, EXPOSURE, RATIOS, [mask(a, q) for a, q in zip(ACCOUNTS, PERIODS)],
            max_lags=3, exposure_bands=bands,
        )

    opts = dict(n_starts=3, weight_exponent=0.0, bounds={"log_shape": (-5.0, 12.0)}, decay_features=None)
    # No Small training row has a history, so a free z.band:Small moves no mean.
    q = trained(lambda a, y: y == 2000 if a in "ADG" else y > 2000)
    null = LogisticCredibility(**opts, z_features=["intercept"], fixed={"z.intercept": 0.0}).fit(q)
    lr = LogisticCredibility(**opts, z_features=["intercept"]).fit(q).likelihood_ratio_test(null)
    assert lr["df"] == 1
    assert lr["statistic"] == pytest.approx(21.4034033028, abs=1e-7)
    assert lr["p_value"] == pytest.approx(3.72110088851e-6, abs=1e-12)
    inert = LogisticCredibility(**opts, z_features=["intercept", "band:Small"]).fit(q)
    with pytest.raises(ValueError, match="z.band:Small is free but no estimation row"):
        inert.likelihood_ratio_test(null)
    mid = LogisticCredibility(**opts, z_features=["intercept", "band:Mid"]).fit(q)
    assert mid.likelihood_ratio_test(null)["df"] == 2
    # Band levels that are equal throughout the full family are no boundary.
    flat = dict(opts, complement_features=["intercept"], z_features=["intercept"])
    for bands in (1, 3):
        q = trained(lambda a, y: y > 2000, bands)
        full = LogisticCredibility(**flat).fit(q)
        lr = full.likelihood_ratio_test(LogisticCredibility(**flat, fixed={"z.intercept": 0.0}).fit(q))
        assert lr["statistic"] == pytest.approx(4.2809462710427, abs=1e-7)
        assert lr["p_value"] == pytest.approx(0.0385418854658, abs=1e-10)
        assert lr["boundary"] is False and lr["df"] == 1
        edge = LogisticCredibility(**flat, fixed={"z.intercept": -6.0}).fit(q)
        assert full.likelihood_ratio_test(edge)["boundary"] is True


def test_likelihood_ratio_test_judges_inertness_over_the_family():
    q = ExperiencePanel(ACCOUNTS, PERIODS, EXPOSURE, RATIOS, [y > 2000 for y in PERIODS], max_lags=1)
    opts = dict(
        n_starts=3, weight_exponent=0.0, bounds={"log_shape": (-5.0, 12.0), "decay_level": (-6.0, math.inf)},
        complement_features=["intercept"], z_features=["intercept"], decay_features=None,
    )
    small = [i for i in range(40) if q.exposure_band_labels[i] == "Small" and PERIODS[i] > 2000]
    matched = [0.75] * 40
    for i in small:
        matched[i] = RATIOS[i - 1]

    def fixed(comp, **kw):
        return LogisticCredibility(**dict(opts, complement="fixed", **kw)).fit(q, fixed_complement=comp)

    null = fixed(matched, fixed={"z.intercept": 0.0})
    lr = fixed(matched).likelihood_ratio_test(null)
    assert lr["df"] == 1
    assert lr["statistic"] == pytest.approx(1.47906503698, abs=1e-8)
    assert lr["p_value"] == pytest.approx(0.2239208632, abs=1e-9)
    for blend in ("arithmetic", "geometric"):
        with pytest.raises(ValueError, match="z.band:Small is free"):
            fixed(matched, blend=blend, z_features=["intercept", "band:Small"]).likelihood_ratio_test(
                fixed(matched, blend=blend, fixed={"z.intercept": 0.0})
            )
    shifted = [c * 1.25 if q.exposure_band_labels[i] == "Small" else c for i, c in enumerate(matched)]
    assert fixed(shifted, z_features=["intercept", "band:Small"]).likelihood_ratio_test(
        fixed(shifted, fixed={"z.intercept": 0.0})
    )["df"] == 2
    # With one lag a fixed decay is no decay, on either side, and no boundary.
    decay = dict(decay_features=["intercept"], fixed={"decay.intercept": 0.0})
    none_null = LogisticCredibility(**dict(opts, fixed={"z.intercept": 0.0})).fit(q)
    decay_null = LogisticCredibility(**dict(opts, decay_features=["intercept"],
                                            fixed={"decay.intercept": 0.0, "z.intercept": 0.0})).fit(q)
    for full, restricted in (
        (LogisticCredibility(**dict(opts, **decay)).fit(q), none_null),
        (LogisticCredibility(**opts).fit(q), decay_null),
    ):
        lr = full.likelihood_ratio_test(restricted)
        assert lr["df"] == 1 and lr["boundary"] is False
        assert lr["statistic"] == pytest.approx(0.523700181487, abs=1e-8)
        assert lr["p_value"] == pytest.approx(0.4692675437, abs=1e-9)
    with pytest.raises(ValueError, match="decay.intercept is free"):
        LogisticCredibility(**dict(opts, decay_features=["intercept"])).fit(q).likelihood_ratio_test(
            LogisticCredibility(**opts).fit(q)
        )


def test_likelihood_ratio_test_judges_inertness_row_by_row():
    # Every Small training row has one lag of 1.
    mask = [y > 2000 for y in PERIODS]
    labels = ExperiencePanel(ACCOUNTS, PERIODS, EXPOSURE, RATIOS, mask, max_lags=1).exposure_band_labels
    small = [i for i in range(40) if labels[i] == "Small" and PERIODS[i] > 2000]
    y = list(RATIOS)
    for i in small:
        y[i - 1] = 1.0
    q = ExperiencePanel(ACCOUNTS, PERIODS, EXPOSURE, y, mask, max_lags=1)
    opts = dict(
        n_starts=3, weight_exponent=0.0, bounds={"log_shape": (-5.0, 12.0), "decay_level": (-6.0, math.inf)},
        z_features=["intercept"], decay_features=None,
    )

    def fit(band, z=("intercept",), **fixed):
        return LogisticCredibility(**dict(
            opts, complement_features=["intercept", f"band:{band}"], z_features=list(z),
            fixed={"complement.intercept": 0.0, **fixed},
        )).fit(q)

    # A free complement.band:Mid with the intercept fixed at 0 leaves the
    # complement of every Small row at exp(0) = 1, the rate there, so a free
    # z.band:Small moves no mean and is refused.
    full, null = fit("Mid"), fit("Mid", **{"z.intercept": 0.0})
    lr = full.likelihood_ratio_test(null)
    assert lr["df"] == 1 and lr["boundary"] is True
    assert lr["statistic"] == pytest.approx(35.4521031195, abs=1e-6)
    assert lr["p_value"] == pytest.approx(2.6139998786772e-9, rel=1e-6)
    extra = fit("Mid", z=("intercept", "band:Small"))
    assert all(extra.components["complement"][i] == 1.0 for i in small)
    assert all(extra.components["experience"][i] == 1.0 for i in small)
    for a, b, which in ((extra, null, "full"), (extra, full, "full"), (full, extra, "restricted")):
        with pytest.raises(ValueError, match=f"{which} fit is aliased \\(z.band:Small is free"):
            a.likelihood_ratio_test(b)
    # Control: a free complement.band:Small moves the Small complement off
    # the rate, so the column acts.
    null = fit("Small", **{"z.intercept": 0.0})
    lr = fit("Small").likelihood_ratio_test(null)
    assert lr["df"] == 1
    assert lr["statistic"] == pytest.approx(55.356422090650, abs=1e-6)
    assert fit("Small", z=("intercept", "band:Small")).likelihood_ratio_test(null)["df"] == 2

    # A decay with a fixed intercept and a free Mid column is one lambda on
    # the Small rows: with the complement fixed at their decayed rate, a free
    # z.band:Small is refused; a free decay intercept makes it act.
    later = [p > 2001 for p in PERIODS]
    q3 = ExperiencePanel(ACCOUNTS, PERIODS, EXPOSURE, RATIOS, later, max_lags=3)
    small3 = [i for i in range(40) if q3.exposure_band_labels[i] == "Small" and later[i]]
    rate = LogisticCredibility(**dict(
        opts, complement_features=["intercept"], decay_features=["intercept"], fixed={"decay.intercept": 0.5},
    )).fit(q3).components["experience"]
    matched = [rate[i] if i in small3 else 0.75 for i in range(40)]

    def decayed(z=("intercept",), **fixed):
        return LogisticCredibility(**dict(
            opts, complement="fixed", z_features=list(z), decay_features=["intercept", "band:Mid"], fixed=fixed,
        )).fit(q3, fixed_complement=matched)

    pinned = {"decay.intercept": 0.5}
    null = decayed(**pinned, **{"z.intercept": 0.0})
    assert decayed(**pinned).likelihood_ratio_test(null)["df"] == 1
    with pytest.raises(ValueError, match="full fit is aliased \\(z.band:Small is free"):
        decayed(("intercept", "band:Small"), **pinned).likelihood_ratio_test(null)
    assert decayed(("intercept", "band:Small")).likelihood_ratio_test(
        decayed(**{"z.intercept": 0.0})
    )["df"] == 2


def period_panel(mid_year):
    """Sixty accounts in three bands, each training in one year after one
    lag: the Mid accounts (21 to 40) in ``mid_year(j)``, the others
    alternately in 2002 and 2004, every non-Mid lag 1."""
    accounts, periods, exposure, values, train = [], [], [], [], []
    for j in range(1, 61):
        mid = 21 <= j <= 40
        year = mid_year(j) if mid else 2002 + 2 * (j % 2)
        e = 10.0 if j <= 20 else 100.0 if mid else 1000.0
        lag = 0.55 + (j % 9) * 0.13 if mid else 1.0
        y = (0.3 * 1.55 + 0.7 * lag if mid else 1.0) + 0.04 * math.sin(j * 1.74)
        accounts += [f"acc{j:02d}"] * 2
        periods += [year - 1, year]
        exposure += [e, e]
        values += [lag, y]
        train += [False, True]
    return ExperiencePanel(accounts, periods, exposure, values, train, max_lags=1, exposure_bands=3)


def test_likelihood_ratio_test_refuses_null_directions():
    opts = dict(
        n_starts=3, weight_exponent=0.0, bounds={"log_shape": (-5.0, 12.0)},
        complement_features=["intercept", "band:Mid"], decay_features=None,
    )

    def fit(q, z=("intercept",), **fixed):
        return LogisticCredibility(**dict(
            opts, z_features=list(z), fixed={"complement.intercept": 0.0, **fixed},
        )).fit(q)

    # `Z` acts on the Mid rows alone, where the standardised period is
    # exactly 0, so a free z.period moves no mean: refused in either fit.
    q = period_panel(lambda j: 2003)
    train = [i for i in range(q.n_rows) if q.is_train[i]]
    assert all((q.period_std[i] == 0.0) == (q.exposure_band_labels[i] == "Mid") for i in train)
    full, null = fit(q), fit(q, **{"z.intercept": 0.0})
    lr = full.likelihood_ratio_test(null)
    assert lr["df"] == 1 and lr["boundary"] is False
    assert lr["statistic"] == pytest.approx(51.736022779101, abs=1e-6)
    assert lr["p_value"] == pytest.approx(6.3487178172104e-13, rel=1e-6)
    extra = fit(q, z=("intercept", "period"))
    assert extra.log_likelihood == pytest.approx(full.log_likelihood, abs=1e-8)
    why = "z.period is free but its design entry is 0 on every estimation row that the z part acts on"
    for a, b, which in ((extra, null, "full"), (extra, full, "full"), (full, extra, "restricted")):
        with pytest.raises(ValueError, match=rf"{which} fit is aliased \({why}"):
            a.likelihood_ratio_test(b)
    # A fixed offset on the inert Small band keeps the valid test.
    offset = fit(q, z=("intercept", "band:Small"), **{"z.intercept": 0.0, "z.band:Small": 1.0})
    lr = full.likelihood_ratio_test(offset)
    assert lr["df"] == 1
    assert lr["statistic"] == pytest.approx(51.736022779101, abs=1e-6)
    offset_full = fit(q, z=("intercept", "period"), **{"z.period": 1.0})
    offset_null = fit(q, z=("intercept", "period"), **{"z.intercept": 0.0, "z.period": 1.0})
    for a, b in [(full, offset_null), (offset_full, null)]:
        result = a.likelihood_ratio_test(b)
        assert result["df"] == 1 and result["boundary"] is False
        assert result["statistic"] == pytest.approx(51.736022779101, abs=1e-6)
    # Control: the Mid accounts train on either side of 2003.
    q = period_panel(lambda j: 2002 + 2 * (j % 2))
    lr = fit(q, z=("intercept", "period")).likelihood_ratio_test(fit(q, **{"z.intercept": 0.0}))
    assert lr["df"] == 2
    assert lr["statistic"] == pytest.approx(52.260797429755, abs=1e-6)


def test_geometric_blend_logs_the_decayed_rate_and_cold_starts_keep_the_complement():
    # Lags 1 and 9 at equal exposure, lambda = 1, Z = 1/2, complement 1.
    rows = [("A", 1, 1.0), ("A", 2, 9.0), ("A", 3, 2.0), ("B", 1, 0.0), ("B", 2, 0.0),
            ("B", 3, 3.0), ("C", 1, 0.0), ("C", 2, 4.0), ("C", 3, 1.0), ("D", 3, 5.0)]
    q = ExperiencePanel([r[0] for r in rows], [r[1] for r in rows], [10.0] * len(rows),
                        [r[2] for r in rows], [r[1] == 3 for r in rows], max_lags=2)
    row = {a: next(i for i in range(q.n_rows) if q.accounts[i] == a and q.periods[i] == 3)
           for a in "ABCD"}
    complement = [1.0] * q.n_rows
    complement[row["D"]] = 1e-10
    model = LogisticCredibility(blend="geometric", complement="fixed", z_features=["intercept"],
                                decay_features=None)
    c = model.components(q, [0.0, 1.0], fixed_complement=complement)
    assert c["experience"][row["A"]] == pytest.approx(5.0, rel=1e-15)
    assert c["rate"][row["A"]] == pytest.approx(math.sqrt(5.0), rel=1e-15)
    assert c["experience"][row["B"]] == 0.0
    assert c["rate"][row["B"]] == pytest.approx(1e-4, rel=1e-12)
    assert c["rate"][row["C"]] == pytest.approx(math.sqrt(2.0), rel=1e-15)
    # No history: Z = 0 and the supplied complement exactly, below the floor.
    assert c["z"][row["D"]] == 0.0
    assert c["rate"][row["D"]] == 1e-10


def test_errors():
    p = panel()
    with pytest.raises(ValueError, match="blend"):
        LogisticCredibility(blend="harmonic")
    with pytest.raises(ValueError, match="preset"):
        LogisticCredibility(priors="flat")
    with pytest.raises(ValueError, match="unknown credibility feature"):
        LogisticCredibility(z_features=["intercept", "size"]).fit(p)
    with pytest.raises(ValueError, match="not a parameter"):
        LogisticCredibility(fixed={"z.slope": 1.0}).fit(p)
    with pytest.raises(ValueError, match="parameter class"):
        LogisticCredibility(bounds={"beta": (0.0, 1.0)})
    zero = list(RATIOS)
    zero[1] = 0.0
    bad = ExperiencePanel(ACCOUNTS, PERIODS, EXPOSURE, zero, [q > 2000 for q in PERIODS], max_lags=3)
    with pytest.raises(ValueError, match="positive response"):
        LogisticCredibility().fit(bad)


@pytest.mark.skipif(not EXTRACT.exists(), reason="runtime Commercial Auto extract not built")
def test_commercial_auto_scalar_fit_matches_the_companion_code():
    import csv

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
    lines = (ROOT / "validation" / "reference" / "logistic_credibility_fit_comauto.csv").read_text().splitlines()
    for rec in csv.DictReader(line for line in lines if not line.startswith("#")):
        ref[(rec["case"], rec["quantity"], rec["arg"])] = float(rec["expected"])
    params = [ref[("scalar", "par", str(j))] for j in range(6)]
    model = LogisticCredibility()
    assert model.log_likelihood(p, params) == pytest.approx(-ref[("scalar", "nll", "train")], rel=1e-9)
    fit = model.fit(p)
    assert fit.log_likelihood >= -ref[("scalar", "nll", "train")] - 1e-6

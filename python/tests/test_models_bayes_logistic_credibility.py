"""Python bindings tests for the Bayesian logistic credibility fit by NUTS
(prospicio.credibility.BayesLogisticCredibility, Morris 2026, issue #1236).

The posterior and its paper results are checked in Rust
(validation/tests/models_bayes_logistic_credibility.rs); these tests check
that the binding reaches every output, replays from its seed and refuses
what the core refuses."""

import math

import pytest

from prospicio.distributions import PredictiveDistribution
from prospicio.credibility import (
    BayesLogisticCredibility,
    BayesLogisticCredibilityFit,
    ExperiencePanel,
    LogisticCredibility,
    LogisticCredibilityFit,
)

ACCOUNTS = [a for a in "ABCDEFGHI" for _ in range(6)]
PERIODS = [2000, 2001, 2002, 2003, 2004, 2005] * 9
EXPOSURE = [
    e * (1.0 + 0.05 * k)
    for e in [60, 120, 250, 400, 700, 1100, 1800, 3000, 5000]
    for k in range(6)
]
RATIOS = [
    0.92, 0.81, 1.04, 0.95, 0.86, 0.9,
    0.61, 0.72, 0.65, 0.7, 0.66, 0.69,
    0.75, 0.72, 0.79, 0.74, 0.77, 0.73,
    1.12, 1.2, 1.01, 1.15, 1.05, 1.1,
    0.51, 0.55, 0.61, 0.52, 0.58, 0.56,
    0.7, 0.71, 0.69, 0.7, 0.72, 0.71,
    1.4, 0.6, 1.1, 0.9, 1.3, 1.0,
    0.65, 0.66, 0.64, 0.67, 0.65, 0.66,
    0.82, 0.8, 0.84, 0.81, 0.83, 0.82,
]
IS_TRAIN = [p < 2005 for p in PERIODS]


def panel():
    return ExperiencePanel(ACCOUNTS, PERIODS, EXPOSURE, RATIOS, IS_TRAIN, max_lags=3)


def model():
    return LogisticCredibility(decay_features="scalar", priors="listing_2")


@pytest.fixture(scope="module")
def fit():
    return BayesLogisticCredibility(
        model(), chains=2, tune=300, draws=300, seed=7
    ).fit(panel())


def test_the_paper_preset_is_listing_2_with_the_paper_sampler():
    b = BayesLogisticCredibility.paper()
    assert b.sampler == {
        "chains": 4,
        "tune": 1000,
        "draws": 1000,
        "seed": 48,
        "target_accept": 0.97,
        "max_depth": 10,
    }
    assert "weight_exponent=1" in repr(b.model)
    # Listing 2: tercile decay and the listing_2 priors, so its MAP fit is
    # the one of that model built by hand.
    by_hand = LogisticCredibility(decay_features="bands", priors="listing_2").fit(panel())
    paper_map = b.model.fit(panel())
    assert paper_map.names == by_hand.names
    assert paper_map.params == by_hand.params
    assert paper_map.log_prior == by_hand.log_prior != 0.0
    assert "BayesLogisticCredibility" in repr(b)


def test_the_fit_starts_at_the_mode_and_reports_its_parts(fit):
    p = panel()
    assert isinstance(fit, BayesLogisticCredibilityFit)
    assert isinstance(fit.map, LogisticCredibilityFit)
    assert fit.map_log_density == pytest.approx(fit.map.log_posterior, rel=1e-12)
    assert fit.names == fit.map.names
    assert fit.free_names == fit.names
    assert fit.chains == 2
    assert len(fit.draws) == 600
    assert all(len(d) == len(fit.free_names) for d in fit.draws)
    mean = fit.posterior_mean
    assert len(mean) == len(fit.names)
    for k, name in enumerate(fit.free_names):
        col = [d[k] for d in fit.draws]
        assert mean[fit.names.index(name)] == pytest.approx(sum(col) / len(col))
    s = fit.summary()
    assert [r["name"] for r in s] == fit.free_names
    d = fit.diagnostics()
    assert d["n_draws"] == 600
    assert len(d["divergences"]) == 2
    assert d["max_rhat"] < 1.05
    assert fit.divergences == sum(d["divergences"])
    iv = fit.intervals(0.9)
    names = [r["name"] for r in iv]
    assert names[: len(fit.free_names)] == fit.free_names
    assert names[-1] == "lambda"
    lam = iv[-1]
    assert 0.0 < lam["lower"] <= lam["median"] <= lam["upper"] < 1.0
    plug = fit.plug_in(p)
    assert len(plug["rate"]) == p.n_rows


def test_a_fit_replays_from_its_seed(fit):
    again = BayesLogisticCredibility(
        model(), chains=2, tune=300, draws=300, seed=7
    ).fit(panel())
    assert again.draws == fit.draws
    other = BayesLogisticCredibility(
        model(), chains=2, tune=300, draws=300, seed=8
    ).fit(panel())
    assert other.draws != fit.draws


def test_account_posteriors_and_conservative_rates(fit):
    p = panel()
    held_out = [not t for t in IS_TRAIN]
    a = fit.account_posterior(p, rows=held_out, level=0.9)
    assert a["accounts"] == [x for x, h in zip(ACCOUNTS, held_out) if h]
    assert a["periods"] == [2005] * 9
    for part in ("z", "decay", "rate", "absolute_rate"):
        iv = a[part]
        assert len(iv["mean"]) == 9
        assert all(lo <= m <= hi for lo, m, hi in zip(iv["lower"], iv["mean"], iv["upper"]))
    assert all(0.0 < z < 1.0 for z in a["z"]["mean"])
    r50 = fit.conservative_rate(p, q=0.5, rows=held_out)
    r95 = fit.conservative_rate(p, q=0.95, rows=held_out)
    assert r95["rows"] == a["rows"]
    assert all(hi >= mid for hi, mid in zip(r95["absolute_rate"], r50["absolute_rate"]))
    assert all(lo <= r <= hi for lo, r, hi in zip(
        a["absolute_rate"]["lower"], r50["absolute_rate"], a["absolute_rate"]["upper"]
    ))
    with pytest.raises(ValueError, match="q"):
        fit.conservative_rate(p, q=1.0)


def test_predictive_draws_intervals_and_coverage(fit):
    p = panel()
    held_out = [not t for t in IS_TRAIN]
    pd = fit.predictive(p, rows=held_out, n_sims=2000, seed=3)
    assert isinstance(pd, PredictiveDistribution)
    assert pd.dims == ["account", "period"]
    assert pd.n_sims == 2000 and pd.n_components == 9
    again = fit.predictive(p, rows=held_out, n_sims=2000, seed=3)
    assert again.draw_matrix() == pd.draw_matrix()
    iv = fit.predictive_intervals(p, level=0.9, seed=1)
    assert len(iv["lower"]) == p.n_rows
    assert all(lo <= hi for lo, hi in zip(iv["lower"], iv["upper"]) if not math.isnan(lo))
    c = fit.coverage(p, held_out, level=0.9, seed=1)
    assert c["n"] == 9
    assert c["covered"] == sum(
        lo <= y <= hi
        for lo, y, hi, h in zip(iv["lower"], iv["observed"], iv["upper"], held_out)
        if h
    )


def test_loo_and_comparison(fit):
    ll = fit.log_likelihood
    rows = fit.estimation_rows
    assert len(ll) == 600 and all(len(r) == len(rows) for r in ll)
    # The training rows with positive exposure, in panel order.
    assert rows == [(a, p) for a, p, t in zip(ACCOUNTS, PERIODS, IS_TRAIN) if t]
    loo = fit.loo()
    assert len(loo.pointwise) == len(rows)
    assert loo.elpd == pytest.approx(sum(loo.pointwise))
    same = fit.compare(fit)
    assert same["elpd_diff"] == 0.0 and same["n"] == len(rows)


def test_it_needs_priors_on_the_sampled_parameters():
    with pytest.raises(ValueError, match="needs a prior on"):
        BayesLogisticCredibility(LogisticCredibility(), chains=1, tune=10, draws=10).fit(
            panel()
        )
    with pytest.raises(ValueError):
        BayesLogisticCredibility(model(), chains=0)


def count_panel(reverse=False, bump=None):
    """The negative binomial fixture of the #1236 review: 9 accounts of 6
    periods, exposure 2 + i // 6, counts (7 i + 2 (i // 6)) % 4."""
    rows = []
    for i in range(54):
        a = i // 6
        count = (7 * i + 2 * a) % 4
        if bump is not None and i == bump:
            count += 1
        rows.append((f"A{a}", 2000 + i % 6, 2.0 + a, float(count), i % 6 < 5))
    if reverse:
        rows.reverse()
    acc, per, expo, counts, train = (list(c) for c in zip(*rows))
    return ExperiencePanel(acc, per, expo, counts, train, input="count", max_lags=3)


def small(m):
    return BayesLogisticCredibility(m, chains=2, tune=150, draws=150, seed=3)


def test_a_free_negative_binomial_size_needs_a_proper_prior():
    p = count_panel()
    flat = {"preset": "listing_2", "log_shape_gamma": None}

    def nb(priors, **kw):
        return LogisticCredibility(family="negative_binomial", priors=priors, **kw)

    with pytest.raises(ValueError, match="proper prior on log_shape"):
        small(nb(flat)).fit(p)
    for m in (
        nb({**flat, "log_shape": (1.0, 1.0)}),
        nb({**flat, "log_shape_gamma": (2.0, 0.5)}),
        nb(flat, fixed={"log_shape": 1.0}),
    ):
        f = small(m).fit(p)
        assert math.isfinite(f.diagnostics()["max_rhat"])
    # The gamma family's shape may stay flat.
    small(LogisticCredibility(decay_features="scalar", priors=flat)).fit(panel())
    with pytest.raises(ValueError, match="gamma prior"):
        LogisticCredibility(priors={**flat, "log_shape_gamma": (0.0, 1.0)}).fit(panel())


def test_listing_2_puts_brms_gamma_prior_on_the_shape():
    p = panel()
    with_gamma = LogisticCredibility(decay_features="scalar", priors="listing_2", tolerance=1e-10)
    flat = LogisticCredibility(
        decay_features="scalar",
        priors={"preset": "listing_2", "log_shape_gamma": None},
        tolerance=1e-10,
    )
    f = with_gamma.fit(p)
    g = flat.fit(p)
    s = f.params[f.names.index("log_shape")]
    # A small pull on the shape: the modes differ, slightly.
    assert f.params != g.params
    assert abs(s - g.params[g.names.index("log_shape")]) < 0.05
    # With every other coefficient fixed at the mode, the log prior is
    # brms's Gamma(0.01, 0.01) on exp(s) with its Jacobian alone:
    # 0.01 s - 0.01 e^s + 0.01 ln 0.01 - lgamma(0.01) (fixed coefficients
    # carry no prior).
    others = {n: v for n, v in zip(f.names, f.params) if n != "log_shape"}
    alone = LogisticCredibility(
        decay_features="scalar", priors="listing_2", fixed=others, tolerance=1e-10
    ).fit(p)
    s1 = alone.params[alone.names.index("log_shape")]
    assert s1 == pytest.approx(s, abs=1e-6)
    term = 0.01 * s1 - 0.01 * math.exp(s1) + 0.01 * math.log(0.01) - math.lgamma(0.01)
    assert alone.log_prior == pytest.approx(term, rel=1e-12)


def test_named_shape_prior_overrides_are_order_independent():
    p = panel()

    def fit_with(entries):
        return LogisticCredibility(
            decay_features="scalar", priors={"preset": "listing_2", **dict(entries)}
        ).fit(p)

    normal = ("log_shape", (2.0, 1.0))
    gamma = ("log_shape_gamma", (1.0, 2.0))
    for entries in ([normal, gamma], [gamma, normal]):
        with pytest.raises(ValueError, match="log_shape and log_shape_gamma"):
            fit_with(entries)
    for active, cleared in ((normal, gamma[0]), (gamma, normal[0])):
        expected = fit_with([active])
        for entries in ([active, (cleared, None)], [(cleared, None), active]):
            actual = fit_with(entries)
            assert actual.params == expected.params
            assert actual.log_prior == expected.log_prior


def test_a_nonconverged_map_fit_is_refused():
    with pytest.raises(ValueError, match="did not converge"):
        small(LogisticCredibility(decay_features="scalar", priors="listing_2", max_iterations=1)).fit(
            panel()
        )


def test_loo_compares_fits_of_the_same_data_only(fit):
    def ratio_panel(scale=1.0, reverse=False):
        rows = list(zip(ACCOUNTS, PERIODS, EXPOSURE, [r * scale for r in RATIOS], IS_TRAIN))
        if reverse:
            rows.reverse()
        acc, per, expo, ratios, train = (list(c) for c in zip(*rows))
        return ExperiencePanel(acc, per, expo, ratios, train, max_lags=3)

    def b(m, p):
        return BayesLogisticCredibility(m, chains=2, tune=300, draws=300, seed=7).fit(p)

    # The same outcomes in another row order, and another predictor
    # specification on the same data, compare.
    reordered = b(model(), ratio_panel(reverse=True))
    assert abs(fit.compare(reordered)["elpd_diff"]) < 1.0
    other = b(LogisticCredibility(decay_features=None, priors="listing_2"), panel())
    assert math.isfinite(fit.compare(other)["elpd_diff"])
    # Scaled ratios are other outcomes on the same keys and weights.
    with pytest.raises(ValueError, match="different outcomes on 45 of 45"):
        fit.compare(b(model(), ratio_panel(scale=1.25)))
    # A single tiny positive ratio is still a scored observation.
    def with_first_ratio(value):
        rates = [value, *RATIOS[1:]]
        return ExperiencePanel(ACCOUNTS, PERIODS, EXPOSURE, rates, IS_TRAIN, max_lags=3)

    tiny = small(model()).fit(with_first_ratio(1e-15))
    larger = small(model()).fit(with_first_ratio(1e-13))
    with pytest.raises(ValueError, match="different outcomes on 1 of 45"):
        tiny.compare(larger)
    # Counts: reordered compare, one changed count is refused.
    nb = LogisticCredibility(family="negative_binomial", priors="listing_2")
    c = small(nb).fit(count_panel())
    assert math.isfinite(c.compare(small(nb).fit(count_panel(reverse=True)))["elpd_diff"])
    with pytest.raises(ValueError, match="different outcomes on 1 of"):
        c.compare(small(nb).fit(count_panel(bump=3)))


def test_loo_requires_identical_large_counts():
    accounts = list("ABCDEFGHI")
    exposure = [2e12 + i * 1e9 for i in range(len(accounts))]

    def fit_counts(bump):
        counts = exposure.copy()
        counts[0] += bump
        p = ExperiencePanel(
            accounts, [2000] * 9, exposure, counts, [True] * 9, input="count", max_lags=1
        )
        m = LogisticCredibility(
            family="poisson", complement="fixed", z_features=["intercept"],
            decay_features=None, priors="listing_2",
        )
        return small(m).fit(p, fixed_complement=[1.0] * 9)

    with pytest.raises(ValueError, match="different outcomes on 1 of 9"):
        fit_counts(0).compare(fit_counts(1))

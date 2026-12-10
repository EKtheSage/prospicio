import math
import pickle

import pytest
from scipy import stats

import prospicio as ar

from helpers import reference


def test_matches_scipy():
    d = ar.distributions.Lognormal(7.0, 0.5)
    ref = stats.lognorm(s=0.5, scale=math.exp(7.0))
    assert d.mean() == pytest.approx(ref.mean(), rel=1e-13)
    assert d.variance() == pytest.approx(ref.var(), rel=1e-12)
    for p in (0.01, 0.5, 0.995):
        assert d.quantile(p) == pytest.approx(ref.ppf(p), rel=1e-12)
    assert d.cdf(1500.0) == pytest.approx(ref.cdf(1500.0), rel=1e-12)


def test_from_mean_cv():
    d = ar.distributions.Lognormal.from_mean_cv(1000.0, 0.5)
    assert d.mean() == pytest.approx(1000.0)
    assert d.std() == pytest.approx(500.0)


def test_invalid_input_raises_value_error():
    with pytest.raises(ValueError, match="sdlog"):
        ar.distributions.Lognormal(0.0, -1.0)
    with pytest.raises(ValueError, match="probability"):
        ar.distributions.Lognormal(0.0, 1.0).quantile(2.0)


def test_sample_reproducible_and_matches_rust_stream():
    d = ar.distributions.Lognormal(0.0, 1.0)
    a = d.sample(5, seed=42, stream=3)
    assert a == d.sample(5, seed=42, stream=3)
    assert a != d.sample(5, seed=42, stream=4)
    # Same values are pinned in the Rust and R tests.
    assert a[:3] == [1.0007760893701914, 1.6293872534754683, 1.0763869265482304]


def test_pickle_round_trip():
    d = ar.distributions.Lognormal(1.5, 0.25)
    back = pickle.loads(pickle.dumps(d))
    assert (back.meanlog, back.sdlog) == (1.5, 0.25)
    assert repr(back) == "Lognormal(meanlog=1.5, sdlog=0.25)"


def test_lognormal_severity_methods():
    d = ar.distributions.Lognormal(7.0, 0.5)
    for limit in (100.0, 1500.0, 1e5):
        assert d.lev(limit) + d.stop_loss(limit) == pytest.approx(d.mean(), rel=1e-12)
    assert d.layer(1000.0, 500.0) == pytest.approx(d.lev(1500.0) - d.lev(500.0), rel=1e-12)
    # validation/reference/layer_moments_mpmath.csv (mpmath quadrature at 30 digits).
    def second(limit, attachment):
        return reference("layer_moments_mpmath.csv", distribution="lognormal", params="meanlog=7.0;sdlog=0.5",
                         quantity="layer_second_moment", arg=limit, arg2=attachment)

    assert d.layer_second_moment(4000.0, 1000.0) == pytest.approx(second(4000, 1000), rel=1e-10)
    assert d.layer_second_moment(math.inf, 3000.0) == pytest.approx(second("inf", 3000), rel=1e-10)
    # E[min(X, u)^2] in closed form.
    u = 2000.0
    z = (math.log(u) - 7.0) / 0.5
    want = math.exp(14.0 + 0.5) * stats.norm.cdf(z - 1.0) + u * u * stats.norm.sf(z)
    assert d.layer_second_moment(u, 0.0) == pytest.approx(want, rel=1e-12)


def test_claim_counts_match_scipy():
    n = ar.distributions.Poisson(3.0)
    ref = stats.poisson(3.0)
    for k in range(10):
        assert n.pmf(k) == pytest.approx(ref.pmf(k), rel=1e-12)
        assert n.cdf(k) == pytest.approx(ref.cdf(k), rel=1e-12)
    assert n.quantile(0.9) == ref.ppf(0.9)

    nb = ar.distributions.NegativeBinomial(2.5, 1.5)
    ref = stats.nbinom(2.5, 1 / 2.5)
    for k in range(10):
        assert nb.pmf(k) == pytest.approx(ref.pmf(k), rel=1e-12)
    assert nb.variance() == pytest.approx(ref.var(), rel=1e-12)
    assert nb.sample(5, seed=1) == nb.sample(5, seed=1)
    with pytest.raises(ValueError, match="variance"):
        ar.distributions.NegativeBinomial.from_mean_variance(10.0, 5.0)


def test_grid_discretization():
    d = ar.distributions.Lognormal(7.0, 0.5)
    grid, report = ar.distributions.Grid.local_moment(d, 100.0, 200)
    assert len(grid) == 200 and report.method == "local_moment"
    assert sum(grid.probs) == pytest.approx(1.0, abs=1e-12)
    # Local moment matching keeps the limited mean up to the last point.
    assert grid.mean() == pytest.approx(d.lev(199 * 100.0), rel=1e-9)
    assert report.mean_error() == pytest.approx(-d.stop_loss(199 * 100.0), abs=1e-9)
    lower, _ = ar.distributions.Grid.lower(d, 100.0, 200)
    assert lower.mean() <= d.mean()
    # A grid can be rediscretized, and is itself a severity.
    coarse, _ = ar.distributions.Grid.rounding(grid, 200.0, 100)
    assert coarse.layer(1000.0, 1000.0) >= 0.0
    with pytest.raises(TypeError, match="got float"):
        ar.distributions.Grid.rounding(3.0, 100.0, 10)
    # Draws have no exact layer moments, so they are no severity.
    draws = ar.distributions.Sampled([1.0, 2.0, 3.0])
    with pytest.raises(TypeError, match="Sampled has no exact layer moments"):
        ar.distributions.Grid.rounding(draws, 100.0, 10)
    with pytest.raises(ValueError):
        ar.distributions.Grid(1.0, [0.5, 0.4])


def test_sampled_risk_measures():
    s = ar.distributions.Sampled([1.0, 2.0, 3.0, 4.0])
    assert s.var(0.5) == 2.0
    assert s.tvar(0.375) == pytest.approx(3.2)
    assert pickle.loads(pickle.dumps(s)).draws == [1.0, 2.0, 3.0, 4.0]


def test_predictive_distribution_is_joint():
    pd = ar.distributions.PredictiveDistribution(
        ["lob", "origin"],
        [("Auto", 2023), ("Auto", 2024), ("Home", 2023), ("Home", 2024)],
        [[1.0, 2.0, 10.0, 20.0], [3.0, 4.0, 30.0, 40.0], [5.0, 6.0, 50.0, 60.0]],
    )
    assert (pd.n_sims, pd.n_components) == (3, 4)
    assert pd.components()[3] == ("Home", 2024)
    by_lob = pd.aggregate(["lob"])
    assert by_lob.draw_matrix() == [[3.0, 30.0], [7.0, 70.0], [11.0, 110.0]]
    assert pd.total().draws == [33.0, 77.0, 121.0]
    assert pd.marginal(("Home", 2023)).draws == [10.0, 30.0, 50.0]
    assert pd.marginal(("Home", 2025)) is None
    assert pd.provenance()["model"] == "python"
    assert pd.provenance()["samplers"] is None
    with pytest.raises(ValueError, match="row 1"):
        ar.distributions.PredictiveDistribution(["x"], [(1,)], [[1.0], [1.0, 2.0]])
    with pytest.raises(ValueError):
        pd.aggregate(["state"])


def test_gamma_and_tweedie():
    import math

    from prospicio.distributions import Gamma, Grid, Poisson, Tweedie

    g = Gamma.from_mean_cv(1000.0, 0.5)
    assert g.shape == 4.0
    assert abs(g.lev(1500.0) + g.stop_loss(1500.0) - 1000.0) < 1e-9
    assert abs(Gamma(1.0, 3.0).survival(6.0) - math.exp(-2.0)) < 1e-16
    assert abs(Gamma.from_mean_dispersion(200.0, 0.25).shape - 4.0) < 1e-12

    y = Tweedie(500.0, 40.0, 1.6)
    assert abs(y.cdf(0.0) - math.exp(-y.lambda_)) < 1e-15
    assert abs(y.variance() - 40.0 * 500.0**1.6) < 1e-6
    assert y.ln_pdf(0.0) == -y.lambda_
    z = Tweedie.from_poisson_gamma(y.lambda_, y.severity.shape, y.severity.scale)
    assert abs(z.mean() / 500.0 - 1.0) < 1e-12
    with pytest.raises(ValueError):
        Tweedie(1.0, 1.0, 2.0)

    # Severities discretize and compound like any other.
    grid, _ = Grid.local_moment(g, 50.0, 400)
    assert abs(grid.mean() - g.lev(399 * 50.0)) < 1e-9
    assert Poisson(2.0).mean() == 2.0


def test_weibull_mixture_and_tail_diagnostics():
    import math

    from prospicio.distributions import Grid, Lognormal, Mixture, Pareto, Weibull
    from prospicio.risk import hill, mean_excess

    w = Weibull(1.0, 2.0)
    assert abs(w.stop_loss(3.0) - 2.0 * math.exp(-1.5)) < 1e-14
    assert abs(w.quantile(w.cdf(1.7)) - 1.7) < 1e-12
    m = Mixture([(0.9, Lognormal.from_mean_cv(1e4, 1.0)), (0.1, Pareto(1e5, 2.0))])
    assert abs(m.mean() - 29000.0) < 1e-6
    assert m.weights == [0.9, 0.1]
    with pytest.raises(ValueError):
        Mixture([(0.5, w)])
    grid, _ = Grid.local_moment(m, 1000.0, 2000)
    assert abs(grid.mean() - m.lev(1999 * 1000.0)) < 1e-6
    assert mean_excess([1.0, 2.0, 3.0, 4.0], [2.0]) == [(2.0, 1.5, 2)]
    n = 2000
    x = [(1 - (i - 0.5) / n) ** -0.5 for i in range(1, n + 1)]
    assert abs(hill(x, [200])[0] - 0.5) < 0.02


def test_threshold_diagnostics():
    from prospicio.risk import Gpd, threshold_diagnostics

    g = Gpd(0.25, 1.0)
    n = 4000
    x = [g.quantile((i - 0.5) / n) for i in range(1, n + 1)]
    d = threshold_diagnostics(x, [0.5, 1.0, 2.0, 1e9])
    assert set(d) == {
        "threshold", "n_above", "mean_excess", "mean_excess_se", "xi", "xi_se",
        "beta", "modified_scale", "modified_scale_se",
    }
    for i in range(3):
        assert abs(d["xi"][i] - 0.25) < 2 * d["xi_se"][i]
        assert abs(d["modified_scale"][i] - 1.0) < 2 * d["modified_scale_se"][i]
    assert d["n_above"][0] == sum(v > 0.5 for v in x)
    # No value above the last threshold: NaN, not an error.
    assert d["n_above"][3] == 0 and d["xi"][3] != d["xi"][3]


def test_loglogistic_growth_curve_and_heavy_tail():
    import math

    from prospicio.distributions import Grid, Loglogistic

    d = Loglogistic(1.0, 2.0)
    # Shape 1: F(x) = x / (x + theta), LEV = theta ln(1 + u / theta).
    assert abs(d.cdf(3.0) - 0.6) < 1e-15
    assert abs(d.lev(3.0) - 2.0 * math.log(2.5)) < 1e-13
    assert math.isinf(d.mean())
    # Clark's growth curve: the median age reports half of ultimate.
    g = Loglogistic(1.5, 24.0)
    assert abs(g.cdf(24.0) - 0.5) < 1e-15
    assert abs(g.lev(1e4) + g.stop_loss(1e4) - g.mean()) < 1e-9 * g.mean()
    grid, _ = Grid.local_moment(g, 1.0, 500)
    assert abs(grid.mean() - g.lev(499.0)) < 1e-9
    with pytest.raises(ValueError):
        Loglogistic(0.0, 1.0)


def test_marginal_selects_an_origin_period_by_its_label():
    from prospicio.reserving import OdpBootstrap, Triangle

    tri = Triangle.from_long(
        [2020] * 4 + [2021] * 3 + [2022] * 2 + [2023],
        [12, 24, 36, 48, 12, 24, 36, 12, 24, 12],
        [100.0, 150.0, 165.0, 170.0, 110.0, 170.0, 180.0, 120.0, 175.0, 130.0],
    )
    reserves = OdpBootstrap(n_sims=500, seed=1).fit(tri, "values").reserves
    by_text = reserves.marginal(("2023",))
    by_int = reserves.marginal((2023,))
    assert by_text is not None and by_int is not None
    assert by_text.draws == by_int.draws
    assert reserves.marginal(("2024",)) is None


def test_distributions_save_and_load_as_json():
    import json
    import math

    from prospicio.distributions import (
        Custom, Gamma, GeneralizedPareto, Grid, LogAffinePareto, Loglogistic, Lognormal,
        Mixture, Pareto, PiecewisePareto, Sampled, Tweedie, Weibull, from_json, to_json,
    )

    dists = [
        Lognormal(7.0, 0.5), Pareto(1e5, 1.5), Pareto(1e5, 1.5, 1e7),
        PiecewisePareto([1.0, 10.0, 100.0], [1.2, 1.8, 2.5]), LogAffinePareto(100.0, 1.5, 0.3),
        GeneralizedPareto(0.25, 3.0), Gamma(2.0, 500.0), Tweedie(1000.0, 2.0, 1.5),
        Weibull(1.5, 1000.0), Loglogistic(4.0, 900.0),
        Mixture([(0.7, Lognormal(7.0, 0.5)), (0.3, Pareto(1e5, 2.0))]),
        Grid(0.5, [0.1, 0.4, 0.3, 0.2]), Sampled([3.0, 1.0, 2.0]),
    ]
    for d in dists:
        text = to_json(d)
        assert json.loads(text)["format"] == "risk_rs.distribution"
        back = from_json(text)
        assert type(back) is type(d)
        assert to_json(back) == text
        assert back.mean() == d.mean() or (math.isinf(d.mean()) and math.isinf(back.mean()))
    with pytest.raises(ValueError, match="cannot be saved"):
        to_json(Custom(lambda x: 1 - math.exp(-x)))
    with pytest.raises(ValueError):
        from_json('{"format": "risk_rs.distribution", "format_version": 1, "family": "gamma", "shape": -1, "scale": 1}')


def test_more_claim_counts():
    from prospicio.aggregate import fft, panjer
    from prospicio.distributions import Count, Grid, NegativeBinomial, Poisson

    zt = Count.zero_truncated(Poisson(2.0))
    assert zt.pmf(0) == 0.0
    assert zt.mean() == pytest.approx(2.0 / (1.0 - math.exp(-2.0)))
    assert zt.panjer_ab() == (0.0, 2.0)
    zm = Count.zero_modified(NegativeBinomial(2.0, 1.5), 0.3)
    assert zm.pmf(0) == pytest.approx(0.3)
    # aggregate 2.1.0's Poisson-inverse Gaussian, mean 10, cv 0.5.
    pig = Count.mixed_poisson(10.0, 0.5, mixing="inverse_gaussian")
    assert pig.pmf(0) == pytest.approx(reference(
        "counts_aggregate.csv", distribution="mixed", params="lambda=10.0;mixing=ig;cv=0.5;shift=0.0", quantity="pmf", arg=0),
        abs=1e-10)
    assert pig.panjer_ab() is None
    ney = Count.compound_poisson(2.0, Poisson(3.0))
    assert ney.mean() == pytest.approx(6.0)
    assert Count.logarithmic(0.5).pmf(1) == pytest.approx(0.5 / math.log(2.0))
    emp = Count.empirical([0.5, 0.25, 0.25])
    assert emp.mean() == 0.75 and len(emp.sample(10, seed=1)) == 10
    sev = Grid(1.0, [0.1, 0.3, 0.25, 0.2, 0.1, 0.05])
    a, _ = panjer(zm, sev, 100)
    b, _ = fft(zm, sev, 100)
    assert max(abs(x - y) for x, y in zip(a.probs, b.probs)) < 1e-12
    c, _ = fft(pig, sev, 400)
    assert c.mean() == pytest.approx(10.0 * sev.mean(), rel=1e-8)
    with pytest.raises(ValueError):
        panjer(pig, sev, 100)
    with pytest.raises(ValueError):
        Count.mixed_poisson(1.0, 0.5, mixing="beta")
    # The beta and Sichel mixings (validation/scripts/aggregate_mixing.py):
    # the beta by quadrature, the Sichel against aggregate 2.1.0.
    beta = Count.mixed_poisson(10.0, 0.3, mixing="beta", max=30.0)
    assert beta.pmf(0) == pytest.approx(reference(
        "mixing_aggregate.csv", distribution="beta", params="lambda=10.0;cv=0.3;max=30.0", quantity="pmf", arg=0), abs=1e-14)
    assert beta.gig() is None
    sichel = Count.mixed_poisson(10.0, 0.4, mixing="sichel", shape=1.5)
    assert sichel.pmf(0) == pytest.approx(reference(
        "mixing_aggregate.csv", distribution="sichel", params="lambda=10.0;cv=0.4;shape=1.5", quantity="pmf", arg=0),
        abs=1e-9)
    assert sichel.variance() == pytest.approx(10.0 + 100.0 * 0.16)
    ig = Count.mixed_poisson(10.0, 0.5, mixing="sichel_ig", f=0.3).gig()
    assert ig["shape"] == pytest.approx(reference(
        "mixing_aggregate.csv", distribution="sichel_ig", params="lambda=10.0;cv=0.5;f=0.3", quantity="shape"), rel=1e-8)
    same = Count.mixed_poisson(10.0, 0.5, mixing="sichel", skewness=3 * 0.5 / 0.7).gig()
    assert same["shape"] == pytest.approx(ig["shape"], rel=1e-12)
    with pytest.raises(ValueError, match="one of shape or skewness"):
        Count.mixed_poisson(10.0, 0.5, mixing="sichel")
    with pytest.raises(ValueError):
        Count.mixed_poisson(10.0, 0.5, mixing="sichel", shape=-0.5, shift=0.2)


def test_added_severities_and_splicing():
    import json

    from prospicio.distributions import (
        Beta, Burr, Gamma, InverseGamma, InverseGaussian, Loglogistic, Lognormal, Mixture,
        Pareto, Truncated, from_json, to_json,
    )

    # SciPy 1.18: invgamma(3, scale=2000).cdf(1000), burr12(2, 1.5, scale=900).sf(1000),
    # invgauss(0.5, scale=2000).cdf(1000), beta(2, 3, scale=5000).cdf(1000).
    assert InverseGamma(3.0, 2000.0).cdf(1000.0) == pytest.approx(0.6766764161830634, rel=1e-12)
    assert Burr(1.5, 2.0, 900.0).survival(1000.0) == pytest.approx(
        (1 + (1000 / 900) ** 2) ** -1.5, rel=1e-13
    )
    assert InverseGaussian(1000.0, 2000.0).cdf(1000.0) == pytest.approx(0.6276978381552528, rel=1e-12)
    assert Beta(2.0, 3.0, 5000.0).cdf(1000.0) == pytest.approx(0.1808, rel=1e-13)
    # Burr with alpha = 1 is the loglogistic.
    assert Burr(1.0, 4.0, 300.0).lev(500.0) == pytest.approx(Loglogistic(4.0, 300.0).lev(500.0))

    t = Truncated(Gamma(2.0, 500.0), 100.0, 4000.0)
    assert t.cdf(100.0) == 0.0 and t.cdf(4000.0) == 1.0
    assert t.lev(1e9) == pytest.approx(t.mean())
    assert type(t.severity) is Gamma
    with pytest.raises(ValueError):
        Truncated(Pareto(100.0, 2.0), 0.0, 50.0)

    body, tail = Lognormal.from_mean_cv(50.0, 1.0), Pareto(100.0, 2.5)
    s = Mixture.splice([(0.9, body), (0.1, tail)], [0.0, 100.0, float("inf")])
    assert s.cdf(100.0) == pytest.approx(0.9)
    assert s.survival(400.0) == pytest.approx(0.1 * 0.25**2.5)

    for d in [InverseGamma(3.5, 2500.0), InverseGaussian(1000.0, 2000.0), Burr(2.0, 1.5, 900.0),
              Beta(2.0, 3.0, 5000.0), t, s]:
        text = to_json(d)
        back = from_json(text)
        assert type(back) is type(d)
        assert to_json(back) == text
        assert back.mean() == d.mean()
    assert json.loads(to_json(t))["inner"]["family"] == "gamma"


def test_named_counts_and_tvar_threshold():
    from prospicio.distributions import Count, Grid

    # aggregate 2.1.0's fixed, bernoulli and geometric (aggregate_counts.py)
    assert Count.fixed(3).pmf(3) == 1.0
    assert Count.fixed(3.0).pmf(3) == 1.0
    with pytest.raises(ValueError, match="whole"):
        Count.fixed(2.5)
    assert Count.bernoulli(0.3).pmf(1) == pytest.approx(0.3, abs=1e-15)
    assert Count.geometric(3.0).pmf(1) == pytest.approx(0.1875, abs=1e-15)
    with pytest.raises(ValueError):
        Count.geometric(0.0)
    # Renewal counts (aggregate_renewal.py): exponential waits are Poisson,
    # waits of 0 or 1 arrive in geometric clusters, a defective wait ends.
    from prospicio.distributions import Gamma

    n = Count.renewal(Gamma(1.0, 0.5), 2.0)
    assert n.pmf(4) == pytest.approx(math.exp(-4.0) * 4.0**4 / 24.0, abs=1e-9)
    c = Count.renewal(([0.0, 1.0], [0.5, 0.5]), 1.0)
    assert c.pmf(3) == pytest.approx(3.0 / 16.0, abs=1e-12)
    d = Count.renewal(([1.0], [0.9]), 2.0)
    assert d.pmf(0) == pytest.approx(0.1, abs=1e-12)
    assert Count.renewal(Gamma(2.0, 1.0), 5.0, step=1 / 4096, points=1 << 15).pmf(0) == (
        pytest.approx(6.0 * math.exp(-5.0), abs=1e-7)
    )
    with pytest.raises(ValueError):
        Count.renewal(Gamma(2.0, 1.0), 5.0, step=0.01)
    g = Grid(1.0, [0.4, 0.3, 0.2, 0.1])
    t = g.tvar_threshold(0.85)
    assert t < 0.85
    assert g.tvar(t) == pytest.approx(g.quantile(0.85), abs=1e-12)
    assert g.tvar(0.0) == pytest.approx(g.mean(), abs=1e-15)


def test_discrete():
    from prospicio.distributions import Discrete

    # The P&L design note's example 1: the margin 9 less the loss of two
    # claims of 1, 2 or 4; aggregate 2.1.0's GridDistribution.
    m = Discrete([7, 6, 5, 4, 3, 1], [0.25, 0.3, 0.09, 0.2, 0.12, 0.04])
    assert m.values == [1.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    assert m.mean() == pytest.approx(5.2, abs=1e-12)
    assert m.std_dev() == pytest.approx(reference("discrete_aggregate.csv", case="ex1", quantity="sd", arg="0.0"), abs=1e-12)
    assert m.skewness() == pytest.approx(reference("discrete_aggregate.csv", case="ex1", quantity="skew", arg="0.0"), abs=1e-10)
    assert [m.quantile(p) for p in (0.01, 0.05, 0.5, 0.99)] == [1.0, 3.0, 6.0, 7.0]
    assert m.tvar(0.01) == pytest.approx(reference("discrete_aggregate.csv", case="ex1", quantity="tvar", arg=0.01), abs=1e-12)
    assert m.quantile_upper(1.0) is None
    assert m.cdf(4.0) == pytest.approx(0.36, abs=1e-15)
    assert m.pmf(6.0) == pytest.approx(0.3, abs=1e-15)
    t = m.tail()
    assert t["p"][0] == pytest.approx(0.001)
    assert t["var"][0] == 1.0 and t["period"][0] == 1000.0
    # Values equal to the last bit are one atom; zero masses drop out.
    d = Discrete([3.1, 3.0999999999999996, -2.0, 9.0], [1, 1, 2, 0], normalize=True)
    assert len(d) == 2 and d.probs == [0.5, 0.5]
    # aggregate 2.1.0's rule for dsev: the probabilities sum to 1 within 1e-5.
    assert sum(Discrete([1.0, 2.0], [0.5, 0.499991]).probs) == pytest.approx(1.0, abs=1e-15)
    with pytest.raises(ValueError, match="0.98"):
        Discrete([1.0, 2.0], [0.5, 0.48])
    with pytest.raises(ValueError, match="sum to 4"):
        Discrete([3.1, -2.0], [2, 2])
    assert Discrete([-4.5], [1.0]).skewness() is None
    with pytest.raises(ValueError):
        Discrete([1.0], [0.0])
    with pytest.raises(ValueError):
        Discrete([1.0, 2.0], [0.5])


def test_severity_var_and_tvar():
    from prospicio.distributions import Gamma, Lognormal, Pareto

    ln = Lognormal(10.0, 1.2)
    assert ln.var(0.99) == ln.quantile(0.99)
    want = math.exp(10 + 1.2**2 / 2) * stats.norm.cdf(1.2 - stats.norm.ppf(0.99)) / 0.01
    assert ln.tvar(0.99) == pytest.approx(want, rel=1e-9)
    pa = Pareto(1e5, 2.5)
    assert pa.tvar(0.9) == pytest.approx(pa.var(0.9) * 2.5 / 1.5, rel=1e-12)
    assert Pareto(1e5, 0.9).tvar(0.5) == math.inf
    ex = Gamma(1.0, 1e4)
    assert ex.tvar(0.5) == pytest.approx(ex.quantile(0.5) + 1e4, rel=1e-9)
    with pytest.raises(ValueError):
        ln.tvar(1.0)


def test_grid_remove_fuzz():
    from prospicio.distributions import Grid

    g = Grid(1.0, [0.5, 0.5, 1e-20])
    assert g.remove_fuzz().probs == [0.5, 0.5, 0.0]
    assert g.remove_fuzz(1e-30).probs[2] == 1e-20


def test_normal_and_ogive():
    # Pricing Insurance Risk, section 4.3.3: a normal's TVaR is VaR plus a
    # multiple of sigma; and an ogive from grouped counts (Exercise 50).
    import statistics

    from prospicio.distributions import Normal, Ogive

    x = Normal(10.0, 2.0)
    ref = statistics.NormalDist(10.0, 2.0)
    for p in (0.1, 0.5, 0.99):
        assert abs(x.quantile(p) - ref.inv_cdf(p)) < 1e-9
        z = statistics.NormalDist().inv_cdf(p)
        want = 10.0 + 2.0 * statistics.NormalDist().pdf(z) / (1.0 - p)
        assert abs(x.tvar(p) - want) < 1e-9
    assert abs(x.cdf(11.0) - ref.cdf(11.0)) < 1e-15
    assert abs(x.pdf(11.0) - ref.pdf(11.0)) < 1e-15
    assert len(x.sample(5, seed=1)) == 5
    with pytest.raises(ValueError):
        Normal(0.0, 0.0)
    with pytest.raises(ValueError):
        x.tvar(1.0)

    o = Ogive.from_counts([0, 1000, 5000, 10000], [40, 50, 10])
    assert o.cdf_values == [0.0, 0.4, 0.9, 1.0]
    assert abs(o.mean() - (0.4 * 500 + 0.5 * 3000 + 0.1 * 7500)) < 1e-9
    assert abs(o.quantile(0.95) - 7500.0) < 1e-9
    assert abs(o.tvar(0.95) - 8750.0) < 1e-9
    assert abs(o.lev(2000.0) - 1337.5) < 1e-9
    assert abs(o.layer(1000.0, 1000.0) - 537.5) < 1e-9
    assert Ogive([0.0, 10.0], [0.0, 1.0]).variance() == pytest.approx(100.0 / 12.0)
    with pytest.raises(ValueError):
        Ogive([0.0, 1.0], [0.0, 0.9])


def test_affine_severity():
    # aggregate's 10 * lognorm 1 + 20, with exact layer moments (#318).
    from prospicio.distributions import Affine, Lognormal, from_json, to_json

    x = Lognormal(0.0, 1.0)
    y = Affine(x, scale=10.0, shift=20.0)
    assert abs(y.mean() - (10 * x.mean() + 20)) < 1e-9
    assert abs(y.variance() - 100 * x.variance()) < 1e-6
    assert y.cdf(20.0) == 0.0 and abs(y.cdf(30.0) - x.cdf(1.0)) < 1e-15
    assert abs(y.quantile(0.9) - (10 * x.quantile(0.9) + 20)) < 1e-9
    assert abs(y.layer(30.0, 40.0) - 10 * x.layer(3.0, 2.0)) < 1e-9
    assert y.lev(15.0) == 15.0
    assert (y.scale, y.shift) == (10.0, 20.0)
    z = from_json(to_json(y))
    assert isinstance(z, Affine) and abs(z.mean() - y.mean()) < 1e-12
    with pytest.raises(ValueError):
        Affine(x, scale=0.0)
    # A negative shift is a loss whose origin lies below zero (#1340).
    assert Affine(x, shift=-1.0).shift == -1.0
    with pytest.raises(ValueError):
        Affine(x, shift=float("-inf"))


def test_size_of_loss_table():
    # Werner and Modlin, Basic Ratemaking, chapter 11 (#338).
    from prospicio.distributions import SizeOfLoss, from_json, to_json
    from prospicio.pricing import censored_las, ilf, loss_elimination_ratio

    t = SizeOfLoss([0, 100e3, 250e3, 500e3, 1e6], [2324, 1923, 680, 73],
                   [117_629_223, 307_599_929, 222_793_514, 43_047_470])
    assert round(t.lev(100e3)) == 77_046 and round(t.lev(250e3)) == 122_696
    assert round(ilf(t, 250e3, 100e3), 2) == 1.59
    assert t.claims == 5000 and abs(t.mean() - 691_070_136 / 5000) < 1e-8
    z = from_json(to_json(t))
    assert isinstance(z, SizeOfLoss) and z.losses == t.losses

    layers = censored_las([
        SizeOfLoss([0, 100e3], [2019], [156_657_898]),
        SizeOfLoss([0, 100e3, 250e3], [690, 773], [34_903_214, 142_767_479]),
        SizeOfLoss([0, 100e3, 250e3, 500e3], [712, 574, 232],
                   [35_768_111, 90_009_422, 81_092_725]),
    ])
    assert [round(l["severity"]) for l in layers] == [77_046, 44_575, 15_213]
    assert [l["claims"] for l in layers] == [5000, 2981, 1518]
    assert abs(layers[2]["las"] - 136_833.0) < 0.05

    h = SizeOfLoss([0, 100, 250, 500, 1000, math.inf], [3200, 1225, 1187, 1845, 2543],
                   [240_365, 207_588, 463_954, 1_551_938, 11_140_545])
    assert round(loss_elimination_ratio(h, 250), 3) == 0.135
    with pytest.raises(ValueError):
        SizeOfLoss([0, 10, 20], [1, 1], [11, 15])


def test_tweedie_conversions_match_aggregate():
    # aggregate 2.1.0's TweedieConversion (validation/scripts/aggregate_tweedie.py):
    # tweedie 1.5 100 2 = tweedie 1.5 100 cv 0.447214 = tweedie 10 claims sev gamma 10 cv 1.
    from prospicio.distributions import Tweedie

    a = Tweedie(100.0, 2.0, 1.5)
    b = Tweedie.from_cv(1.5, 100.0, 0.447213595499958)
    c = Tweedie.from_compound(10.0, 10.0, 1.0)
    d = Tweedie.from_cv_dispersion(100.0, a.cv, 2.0)
    for y in (a, b, c, d):
        assert y.power == pytest.approx(1.5, rel=1e-13)
        assert y.dispersion == pytest.approx(2.0, rel=1e-13)
        assert y.cv == pytest.approx(0.447213595499958, rel=1e-13)
        assert y.lambda_ == pytest.approx(10.0, rel=1e-13)
        assert y.severity_mean == pytest.approx(10.0, rel=1e-13)
        assert y.severity_cv == pytest.approx(1.0, rel=1e-13)
        assert y.p0 == pytest.approx(4.5399929762484854e-05, rel=1e-12)
    with pytest.raises(ValueError, match="power"):
        Tweedie.from_cv_dispersion(100.0, 0.5, 0.1)
    with pytest.raises(ValueError, match="power"):
        Tweedie.from_cv(2.5, 100.0, 0.5)

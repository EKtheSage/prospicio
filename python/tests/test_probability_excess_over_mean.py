"""The excess of a percentile and of a TVaR over the mean (#1343), the twin
of validation/tests/probability_excess_over_mean.rs."""

import pytest

from prospicio.distributions import PredictiveDistribution, Sampled
from prospicio.pricing import DealBook, DealRun
from prospicio.risk import bootstrap_se, co_statistics, statistics

# Sorted: 1, 2, 3, 4, 5, 6, 7, 10, 22 and 40. The sum is 100, the mean 10.
TEN = [4.0, 1.0, 10.0, 2.0, 3.0, 40.0, 5.0, 6.0, 7.0, 22.0]
QUANTILES = ["inverted_cdf", "linear", "kth_largest"]
TVARS = ["exact", "linear", "whole_years"]


def test_the_excess_over_the_mean_on_ten_draws_by_hand():
    s = Sampled(TEN)
    assert s.mean() == 10.0
    # The ninth draw, 22; 22 + 0.1 (40 - 22) at h = 0.9 * 9; the largest.
    assert s.var_excess(0.9) == 12.0
    for method, excess in zip(QUANTILES, [12.0, 13.8, 30.0]):
        assert s.var_excess(0.9, method=method) == pytest.approx(excess, abs=1e-12)
    # The mean of 22 and 40; the linear quantile function's mean over
    # [0.8, 1], 44.76 / 1.8; the two worst whole years.
    assert s.tvar_excess(0.8) == pytest.approx(21.0, abs=1e-12)
    for method, excess in zip(TVARS, [21.0, 44.76 / 1.8 - 10.0, 21.0]):
        assert s.tvar_excess(0.8, method=method) == pytest.approx(excess, abs=1e-12)
    # Below the mean the excess is negative.
    assert s.var_excess(0.5) == -5.0


def test_each_excess_is_the_two_calls_it_replaces():
    s = Sampled(TEN)
    for p in [0.0, 0.1, 0.5, 0.8, 0.9, 0.995, 1.0]:
        assert s.var_excess(p) == s.var(p) - s.mean()
        assert s.tvar_excess(p) == s.tvar(p) - s.mean()
        for method in QUANTILES:
            assert s.var_excess(p, method) == s.var(p, method) - s.mean()
        for method in TVARS:
            assert s.tvar_excess(p, method) == s.tvar(p, method) - s.mean()
    with pytest.raises(ValueError):
        s.var_excess(1.5)
    with pytest.raises(ValueError):
        s.tvar_excess(-0.5)
    with pytest.raises(ValueError, match="quantile method"):
        s.var_excess(0.5, method="exact")
    with pytest.raises(ValueError, match="TVaR method"):
        s.tvar_excess(0.5, method="inverted_cdf")


def test_a_predictive_distribution_reads_the_excess_of_its_total():
    # Totals 4, 2, 10 and 24: the mean is 10.
    pd = PredictiveDistribution(
        ["line"], [("a",), ("b",)], [[1.0, 3.0], [2.0, 0.0], [3.0, 7.0], [4.0, 20.0]]
    )
    assert pd.var_excess(0.75) == 0.0
    assert pd.tvar_excess(0.75) == 14.0
    assert pd.var_excess(0.5) == pd.var(0.5) - pd.mean()
    assert pd.tvar_excess(0.5) == pd.tvar(0.5) - pd.mean()
    with pytest.raises(ValueError):
        pd.var_excess(2.0)


def test_the_table_has_the_excess_cells_after_their_measures():
    s = Sampled(TEN)
    before = statistics(TEN, [50, 90], tvar_levels=[80], sd_multiples=[1])
    assert list(before) == [
        "Mean", "SD", "CoV", "Min", "Max", "Variance",
        "Percentile 50", "Percentile 90", "TVaR 80", "Mean + 1 SD", "Mean - 1 SD",
    ]
    for quantile in QUANTILES:
        for tvar in TVARS:
            kwargs = dict(tvar_levels=[80], sd_multiples=[1], quantile=quantile, tvar=tvar)
            before = statistics(TEN, [50, 90], **kwargs)
            after = statistics(
                s, [50, 90], var_excess_levels=[90, 99.5], tvar_excess_levels=[80], **kwargs
            )
            assert list(after) == [
                "Mean", "SD", "CoV", "Min", "Max", "Variance",
                "Percentile 50", "Percentile 90",
                "Percentile 90 - Mean", "Percentile 99.5 - Mean",
                "TVaR 80", "TVaR 80 - Mean", "Mean + 1 SD", "Mean - 1 SD",
            ]
            # The new cells are the measures on the draws.
            assert after["Percentile 90 - Mean"] == s.var_excess(90 / 100, quantile)
            assert after["Percentile 99.5 - Mean"] == s.var_excess(99.5 / 100, quantile)
            assert after["TVaR 80 - Mean"] == s.tvar_excess(80 / 100, tvar)
            assert after["Percentile 90 - Mean"] == after["Percentile 90"] - after["Mean"]
            assert after["TVaR 80 - Mean"] == after["TVaR 80"] - after["Mean"]
            # Every cell the table had keeps its value.
            assert {k: after[k] for k in before} == before
    with pytest.raises(ValueError):
        statistics(TEN, [50], var_excess_levels=[100.5])
    with pytest.raises(ValueError):
        statistics(TEN, [50], tvar_excess_levels=[-1])


def test_the_excess_cells_of_a_predictive_distribution_by_component():
    rows = [[float(i), 2.0 * i] for i in range(1, 11)]
    pd = PredictiveDistribution(["lob"], [(0,), (1,)], rows)
    cols = statistics(
        pd, [50], tvar_levels=[90], sd_multiples=[1],
        var_excess_levels=[50], tvar_excess_levels=[90],
    )
    assert cols["lob"] == [0, 1]
    assert cols["Percentile 50 - Mean"] == [5.0 - 5.5, 10.0 - 11.0]
    assert cols["TVaR 90 - Mean"] == pytest.approx([10.0 - 5.5, 20.0 - 11.0], rel=1e-12)
    assert list(cols) == [
        "lob", "Mean", "SD", "CoV", "Min", "Max", "Variance", "Percentile 50",
        "Percentile 50 - Mean", "TVaR 90", "TVaR 90 - Mean", "Mean + 1 SD", "Mean - 1 SD",
    ]


def test_co_statistics_read_the_excess_less_the_tables_mean():
    ulr = [0.6, 0.9, 0.5, 0.7, 0.8]
    margin = [0.3, 0.0, 0.4, 0.2, 0.1]
    co = co_statistics(
        {"margin": margin}, ulr, [62.5], tvar_levels=[62.5],
        var_excess_levels=[62.5, 100], tvar_excess_levels=[62.5],
    )["margin"]
    assert list(co) == [
        "Mean", "Percentile 62.5", "Percentile 62.5 - Mean", "Percentile 100 - Mean",
        "TVaR 62.5", "TVaR 62.5 - Mean",
    ]
    # The margin is 0.2 at the mean ULR and at its percentile, 0 at the
    # largest ULR and 0.05 on average over the two largest.
    assert co["Mean"] == 0.2
    assert co["Percentile 62.5 - Mean"] == 0.0
    assert co["Percentile 100 - Mean"] == -0.2
    assert co["TVaR 62.5 - Mean"] == co["TVaR 62.5"] - co["Mean"]
    assert co["TVaR 62.5 - Mean"] == pytest.approx(0.05 - 0.2, abs=1e-15)
    # Without the levels the table is as it was.
    plain = co_statistics({"margin": margin}, ulr, [62.5], tvar_levels=[62.5])["margin"]
    assert list(plain) == ["Mean", "Percentile 62.5", "TVaR 62.5"]
    assert {k: co[k] for k in plain} == plain
    # Every component of a predictive distribution, at its total's ranks.
    pd = PredictiveDistribution(["kind"], [("ulr",), ("m",)], [list(r) for r in zip(ulr, margin)])
    cols = co_statistics(pd, None, [50], tvar_levels=[], var_excess_levels=[50])
    assert list(cols) == ["kind", "Mean", "Percentile 50", "Percentile 50 - Mean"]
    for mean, at, excess in zip(cols["Mean"], cols["Percentile 50"], cols["Percentile 50 - Mean"]):
        assert excess == at - mean


def test_bootstrap_se_has_the_excess_cells():
    x = [float((i * 37) % 1000) for i in range(1000)]
    kwargs = dict(replicates=50, seed=7, tvar_levels=[99], sd_multiples=[1])
    plain = bootstrap_se(x, [50, 99], **kwargs)
    # Different levels for the two, so that a swap of the arguments shows.
    se = bootstrap_se(x, [50, 99], var_excess_levels=[99], tvar_excess_levels=[90], **kwargs)
    assert list(se) == [
        "Mean", "SD", "CoV", "Min", "Max", "Variance", "Percentile 50", "Percentile 99",
        "Percentile 99 - Mean", "TVaR 99", "TVaR 90 - Mean", "Mean + 1 SD", "Mean - 1 SD",
    ]
    assert {k: se[k] for k in plain} == plain
    assert se["Percentile 99 - Mean"] > 0 and se["TVaR 90 - Mean"] > 0
    # A shift moves the percentile and the mean together: the excess keeps
    # its error, and a doubled item has twice the error.
    by = bootstrap_se(
        {"a": x, "b": [2 * v + 5 for v in x]}, [], var_excess_levels=[99],
        tvar_excess_levels=[90], **kwargs,
    )
    assert list(by["a"])[6:9] == ["Percentile 99 - Mean", "TVaR 99", "TVaR 90 - Mean"]
    for cell in ["Percentile 99 - Mean", "TVaR 90 - Mean"]:
        assert by["a"][cell] == se[cell]
        assert by["b"][cell] == pytest.approx(2 * by["a"][cell], rel=1e-12)


def test_a_books_excess_adds_up_over_its_deals_on_either_tail():
    # Book losses 5, 3, 5, 12 and 12 (mean 7.4), deal means 3.8 and 3.6.
    a = DealRun("a", [10.0] * 5, [1.0, 2.0, 3.0, 9.0, 4.0])
    b = DealRun("b", [10.0] * 5, [4.0, 1.0, 2.0, 3.0, 8.0])
    book = DealBook([a, b])
    kwargs = dict(tvar_levels=[60.0], var_excess_levels=[80.0], tvar_excess_levels=[60.0])
    d = book.distribution("loss", [80.0], **kwargs)
    assert d["total"]["Percentile 80 - Mean"] == 12.0 - 7.4
    assert d["total"]["TVaR 60 - Mean"] == pytest.approx(12.0 - 7.4, rel=1e-14)
    assert list(d["contribution"]["a"]) == [
        "Mean", "Percentile 80", "Percentile 80 - Mean", "TVaR 60", "TVaR 60 - Mean",
    ]
    # In the simulation of the book's 80th percentile the deals lose 9 and 3.
    assert d["contribution"]["a"]["Percentile 80 - Mean"] == pytest.approx(9.0 - 3.8, rel=1e-14)
    assert d["contribution"]["b"]["Percentile 80 - Mean"] == pytest.approx(3.0 - 3.6, rel=1e-14)
    # The margins are 15, 17, 15, 8 and 8 (mean 12.6): the low tail is 8.
    m = book.distribution("margin", [80.0], tail="lower", **kwargs)
    assert m["total"]["Percentile 80"] == 8.0
    assert m["total"]["Percentile 80 - Mean"] == m["total"]["Percentile 80"] - m["total"]["Mean"]
    assert m["total"]["Percentile 80 - Mean"] == pytest.approx(8.0 - 12.6, rel=1e-14)
    assert m["total"]["TVaR 60 - Mean"] == pytest.approx(8.0 - 12.6, rel=1e-14)
    for table in (d, m):
        for cell in ["Percentile 80 - Mean", "TVaR 60 - Mean"]:
            deals = table["contribution"]
            assert sum(deals[k][cell] for k in "ab") == pytest.approx(
                table["total"][cell], rel=1e-13
            )
            for st in list(deals.values()) + list(table["marginal"].values()):
                of = cell.removesuffix(" - Mean")
                assert st[cell] == pytest.approx(st[of] - st["Mean"], rel=1e-13, abs=1e-13)

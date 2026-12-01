"""The completed triangle of a fit (issues #1245 and #1253,
docs/design/reserving-v02.md decision 38): ``completed`` on the chain
ladder, Mack, the expected-loss methods and the ODP and Mack bootstraps,
the Python wrappers of validation/tests/reserving_completed.rs."""

import math

import pytest
from helpers import VALIDATION, dataset, read_csv
from prospicio.reserving import (
    BornhuetterFerguson,
    CapeCod,
    ChainLadder,
    CompletedTriangle,
    Mack,
    MackBootstrap,
    NotSupportedError,
    OdpBootstrap,
    TailConstant,
    Triangle,
)


def close(a, b, rel=1e-9):
    return abs(a - b) <= rel * max(1.0, abs(b))


def with_premium():
    """Three origins of paid with a premium: factors 1.5 and 1.2."""
    return Triangle.from_long(
        [2020, 2020, 2020, 2021, 2021, 2022],
        [12, 24, 36, 12, 24, 12],
        {
            "paid": [100.0, 150.0, 180.0, 120.0, 180.0, 90.0],
            "premium": [300.0, 300.0, 300.0, 320.0, 320.0, 350.0],
        },
    )


def test_the_chain_ladder_by_hand():
    tri = with_premium()
    fit = ChainLadder().fit(tri, "paid")
    full = fit.completed(tri, "paid")
    assert isinstance(full, CompletedTriangle)
    assert full.column == "paid"
    assert full.origins == ["2020", "2021", "2022"]
    assert full.development == [12, 24, 36]
    assert not full.has_tail_age
    assert full.latest_position == [2, 1, 0]
    assert full.values[1] == pytest.approx([120.0, 180.0, 216.0])
    assert full.values[2] == pytest.approx([90.0, 135.0, 162.0])
    assert full.status[2] == ["observed", "projected", "projected"]
    assert full.incremental[2] == pytest.approx([90.0, 45.0, 27.0])
    assert full.ultimate == pytest.approx(fit.ultimate)
    assert full.reserves == pytest.approx(fit.reserve)
    assert full.levels is None and full.n_sims is None
    assert full.std_dev is None and full.percentiles is None
    # Mack's is its chain ladder's.
    raa = dataset("raa")
    want = ChainLadder().fit(raa, "values").completed(raa, "values").values
    assert Mack().fit(raa, "values").completed(raa, "values").values == want


def test_a_tail_adds_one_age():
    tri = with_premium()
    fit = ChainLadder(tail=TailConstant(1.1)).fit(tri, "paid")
    full = fit.completed(tri, "paid")
    assert full.has_tail_age
    assert full.development == [12, 24, 36, 48]
    for o, row in enumerate(full.values):
        assert close(row[-1], fit.ultimate[o])
    assert full.status[0] == ["observed"] * 3 + ["projected"]


def test_bornhuetter_ferguson_by_the_formula():
    tri = with_premium()
    fit = BornhuetterFerguson(apriori=0.7).fit(tri, "paid", "premium")
    full = fit.completed(tri, "paid")
    cdf = {12: 1.8, 24: 1.2, 36: 1.0}
    # 2022: latest 90 at 12 months, expected loss 0.7 x 350.
    expected = 0.7 * 350.0
    want = 90.0 + expected * (1 / cdf[24] - 1 / cdf[12])
    assert close(full.values[2][1], want)
    assert close(full.values[2][2], fit.ultimate[2])
    cape = CapeCod().fit(tri, "paid", "premium")
    assert close(cape.completed(tri, "paid").values[2][2], cape.ultimate[2])


def test_genins_matches_chainladder_python():
    tri = dataset("genins")
    rows = [
        r for r in read_csv(VALIDATION / "reference" / "reserving_completed_python.csv")
        if r["dataset"] == "genins"
    ]
    assert rows
    for tail in (1.0, 1.05):
        method = f"chain_ladder;tail={tail:g}"
        fit = ChainLadder(tail=TailConstant(tail)).fit(tri, "values")
        full = fit.completed(tri, "values")
        origins = full.origins
        checked = 0
        for r in rows:
            if r["method"] != method:
                continue
            origin, age = r["arg"].split(":")
            o = origins.index(origin)
            if age == "ultimate":
                got = full.values[o][-1]
            else:
                got = full.values[o][full.development.index(int(age))]
            assert close(got, float(r["expected"])), r
            checked += 1
        assert checked == 55


@pytest.mark.parametrize("cls", [OdpBootstrap, MackBootstrap])
def test_a_bootstrap_gives_each_cell_a_spread(cls):
    tri = dataset("raa")
    fit = cls(n_sims=300, seed=7, tail=TailConstant(1.05)).fit(tri, "values", cells=True)
    full = fit.completed(tri, "values", levels=[0.25, 0.5, 0.995])
    assert full.has_tail_age
    assert full.levels == [0.25, 0.5, 0.995]
    assert full.n_sims == 300
    for o, row in enumerate(full.status):
        for d, status in enumerate(row):
            sd = full.std_dev[o][d]
            q = full.percentiles[o][d]
            if status == "projected":
                assert sd >= 0.0
                assert q[0] <= q[1] <= q[2]
            else:
                assert math.isnan(sd) and all(math.isnan(x) for x in q)
        assert close(full.values[o][-1], full.ultimate[o])
    frame = full.to_frame()
    assert list(frame.columns) == [
        "origin", "development", "value", "incremental", "projected",
        "std_dev", "q25", "q50", "q99.5",
    ]
    # The default levels.
    assert fit.completed(tri, "values").levels == [0.05, 0.5, 0.95]
    # Without the cells or their summary there is nothing to read.
    plain = cls(n_sims=50, seed=7, cell_levels=[]).fit(tri, "values")
    with pytest.raises(NotSupportedError):
        plain.completed(tri, "values")
    with pytest.raises(ValueError, match="levels"):
        fit.completed(tri, "values", levels=[1.5])


def test_one_segment_of_several():
    rows = read_csv(VALIDATION / "data" / "raa.csv")
    n = len(rows)
    tri = Triangle.from_long(
        [int(r["origin"]) for r in rows] * 2,
        [int(r["development"]) for r in rows] * 2,
        {"values": [float(r["value"]) for r in rows] + [2 * float(r["value"]) for r in rows]},
        keys={"lob": ["a"] * n + ["b"] * n},
    )
    fit = ChainLadder().fit(tri, "values")
    with pytest.raises(ValueError, match="segment"):
        fit.completed(tri, "values")
    b = tri.select(lob="b")
    full = fit.segment(lob="b").completed(b, "values")
    assert full.ultimate == pytest.approx(fit.segment(lob="b").ultimate)
    boot = OdpBootstrap(n_sims=100, seed=1).fit(tri, "values", cells=True)
    with pytest.raises(ValueError, match="segment"):
        boot.completed(tri, "values")
    spread = boot.segment(lob="b").completed(b, "values")
    assert spread.n_sims == 100


def test_another_triangle_is_refused():
    tri = with_premium()
    fit = ChainLadder().fit(tri, "paid")
    with pytest.raises(ValueError, match="made on"):
        fit.completed(tri, "premium")


def test_the_printout_shows_the_grid():
    tri = with_premium()
    full = ChainLadder().fit(tri, "paid").completed(tri, "paid")
    assert repr(full).startswith("Completed triangle: paid")
    assert "<table" in full._repr_html_()
    assert full.to_frame()["projected"].tolist() == [0, 0, 0, 0, 0, 1, 0, 1, 1]

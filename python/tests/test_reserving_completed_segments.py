"""Completed triangles over segments and of latest diagonals (issue #1250,
docs/design/reserving-v02.md decision 38 item 20): ``completed`` with the
segment's keys, ``completed_frame`` with every segment's, and
``completed_diagonal`` on a fit of a ``LatestDiagonal``, the Python
wrappers of validation/tests/reserving_completed_segments.rs."""

import math

import pytest
from helpers import VALIDATION, read_csv
from prospicio.reserving import (
    BornhuetterFerguson,
    ChainLadder,
    LatestDiagonal,
    Mack,
    MackBootstrap,
    MunichChainLadder,
    OdpBootstrap,
    Triangle,
)


def twins(name="raa"):
    """The triangle `name` under ``lob`` ``a`` and, doubled, ``b``."""
    rows = read_csv(VALIDATION / "data" / f"{name}.csv")
    origin = [int(r["origin"]) for r in rows]
    age = [int(r["development"]) for r in rows]
    value = [float(r["value"]) for r in rows]
    n = len(rows)
    return Triangle.from_long(
        origin * 2,
        age * 2,
        {"values": value + [2.0 * v for v in value]},
        keys={"lob": ["a"] * n + ["b"] * n},
    )


def same(x, y):
    """Two grids equal cell by cell, NaN where both are missing."""
    for p, q in zip(x, y):
        assert p == pytest.approx(q, nan_ok=True)


def test_each_segment_by_its_keys():
    tri = twins()
    fits = ChainLadder().fit(tri, "values")
    a = tri.select(lob="a")
    mine = fits.completed(tri, "values", lob="a")
    own = ChainLadder().fit(a, "values").completed(a, "values")
    same(mine.values, own.values)
    assert mine.status == own.status
    # The segment's own triangle serves too.
    same(fits.completed(a, "values", lob="a").values, own.values)
    b = fits.completed(tri, "values", lob="b")
    for row_a, row_b in zip(mine.values, b.values):
        same([2.0 * v for v in row_a], row_b)
    with pytest.raises(ValueError, match="single-segment"):
        fits.completed(tri, "values")
    with pytest.raises(ValueError):
        fits.completed(tri, "values", lob="c")

    mack = Mack().fit(tri, "values").completed(tri, "values", lob="b")
    assert mack.prediction_error is not None


def test_the_frame_stacks_the_segments_under_their_keys():
    tri = twins()
    fits = ChainLadder().fit(tri, "values")
    frame = fits.completed_frame(tri, "values")
    one = fits.completed(tri, "values", lob="a").to_frame()
    assert list(frame.columns)[:3] == ["lob", "origin", "development"]
    assert list(frame.columns)[3:] == list(one.columns)[2:]
    assert len(frame) == 2 * len(one)
    assert set(frame["lob"]) == {"a", "b"}
    a = frame[frame["lob"] == "a"]
    b = frame[frame["lob"] == "b"]
    assert list(b["value"]) == pytest.approx([2.0 * v for v in a["value"]])


def test_the_bootstraps_by_segment():
    tri = twins()
    for model in [OdpBootstrap(n_sims=200, seed=1250), MackBootstrap(n_sims=200, seed=1251)]:
        fits = model.fit(tri, "values")
        b = tri.select(lob="b")
        mine = fits.completed(tri, "values", lob="b")
        own = fits.segment(lob="b").completed(b, "values")
        same(mine.std_dev, own.std_dev)
        same(mine.values, own.values)
        frame = fits.completed_frame(tri, "values")
        assert {"lob", "std_dev", "q05", "q50", "q95"} <= set(frame.columns)
        assert set(frame["lob"]) == {"a", "b"}
    # Levels the summaries lack come from each segment's cells.
    kept = OdpBootstrap(n_sims=200, seed=1250).fit(tri, "values", cells=True)
    frame = kept.completed_frame(tri, "values", levels=[0.995])
    assert "q99.5" in frame.columns


def test_munich_by_segment():
    rows = read_csv(VALIDATION / "data" / "mcl.csv")
    n = len(rows)
    tri = Triangle.from_long(
        [int(r["origin"]) for r in rows] * 2,
        [int(r["development"]) for r in rows] * 2,
        {
            "paid": [float(r["paid"]) for r in rows] * 2,
            "incurred": [float(r["incurred"]) for r in rows] * 2,
        },
        keys={"lob": ["a"] * n + ["b"] * n},
    )
    fits = MunichChainLadder().fit(tri, "paid", "incurred")
    a = tri.select(lob="a")
    own = MunichChainLadder().fit(a, "paid", "incurred")
    for response in ["paid", "incurred"]:
        mine = fits.completed(tri, response=response, lob="a")
        same(mine.values, own.completed(a, response=response).values)
        frame = fits.completed_frame(tri, response=response)
        assert set(frame["lob"]) == {"a", "b"}


def test_a_pattern_off_the_diagonals_ages():
    d = LatestDiagonal([2023, 2024], [30, 18], [300.0, 100.0], exposure=[1000.0, 1000.0])
    cdf = {12: 4.0, 24: 2.0, 36: 1.0}
    fit = ChainLadder(ldf=cdf, ldf_kind="cdf").fit_diagonal(d)
    full = fit.completed_diagonal(d)
    assert full.column == "latest"
    assert full.development == [12, 18, 24, 30, 36]
    assert full.status[1] == ["missing", "observed", "projected", "projected", "projected"]
    # ln CDF linear between the pattern's ages: CDF(18) = sqrt(8).
    assert full.values[1][2] == pytest.approx(100.0 * math.sqrt(8.0) / 2.0)
    assert full.values[1][4] == pytest.approx(fit.ultimate[1])
    assert math.isnan(full.values[1][0])
    frame = fit.completed_diagonal_frame(d)
    assert len(frame) == len(full.to_frame())
    bf = BornhuetterFerguson(apriori=0.6, ldf=cdf, ldf_kind="cdf").fit_diagonal(d)
    full = bf.completed_diagonal(d)
    assert full.values[1][2] == pytest.approx(100.0 + 600.0 * (0.5 - 1.0 / math.sqrt(8.0)))
    # Another diagonal is an error.
    with pytest.raises(ValueError, match="not the fit's"):
        fit.completed_diagonal(LatestDiagonal([2023, 2024], [30, 18], [301.0, 100.0]))


def test_diagonals_over_segments():
    d = LatestDiagonal(
        [2023, 2024, 2023, 2024],
        [24, 12, 24, 12],
        [150.0, 100.0, 300.0, 200.0],
        keys={"lob": ["a", "a", "b", "b"]},
    )
    fit = ChainLadder(ldf={12: 1.5, 24: 1.2}, ldf_kind="ldf").fit_diagonal(d)
    a = fit.completed_diagonal(d, lob="a")
    b = fit.completed_diagonal(d, lob="b")
    for row_a, row_b in zip(a.values, b.values):
        same([2.0 * v for v in row_a], row_b)
    with pytest.raises(ValueError, match="single-segment"):
        fit.completed_diagonal(d)
    frame = fit.completed_diagonal_frame(d)
    assert list(frame.columns)[:3] == ["lob", "origin", "development"]
    assert set(frame["lob"]) == {"a", "b"}

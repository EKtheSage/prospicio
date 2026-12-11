"""The outcome of a new diagonal (issue #1388, docs/design/reserving-v02.md
decision 40): ``CompletedTriangle.diagonal_outcome``, the Python wrapper of
validation/tests/reserving_diagonal_outcome.rs, on the same hand values."""

import math

import pytest
from prospicio.reserving import (
    BornhuetterFerguson,
    ChainLadder,
    DiagonalOutcome,
    TailConstant,
    Triangle,
)

OPENING = [
    (2020, 12, 100.0),
    (2020, 24, 150.0),
    (2020, 36, 165.0),
    (2021, 12, 110.0),
    (2021, 24, 170.0),
    (2022, 12, 120.0),
]
DIAGONAL = [(2020, 48, 170.0), (2021, 36, 180.0), (2022, 24, 175.0), (2023, 12, 130.0)]
CLOSING = OPENING + DIAGONAL
F1 = 320.0 / 210.0


def triangle(rows, column="paid"):
    return Triangle.from_long(
        [r[0] for r in rows],
        [r[1] for r in rows],
        {
            column: [r[2] for r in rows],
            "premium": [200.0 + 20.0 * (r[0] - 2020) for r in rows],
        },
    )


def completed(rows, method=None, column="paid"):
    tri = triangle(rows, column)
    method = method or ChainLadder()
    return method.fit(tri, column).completed(tri, column)


def assert_close(got, want):
    assert len(got) == len(want), (got, want)
    for g, w in zip(got, want):
        assert (math.isnan(g) and math.isnan(w)) or g == pytest.approx(
            w, rel=1e-9, abs=1e-9
        ), (got, want)


def test_the_chain_ladder_by_hand():
    out = completed(OPENING).diagonal_outcome(completed(CLOSING))
    assert isinstance(out, DiagonalOutcome)
    assert out.column == "paid"
    assert out.origins == ["2020", "2021", "2022"]
    assert out.opening_age == [36, 24, 12]
    assert out.closing_age == [48, 36, 24]
    assert_close(out.expected, [0.0, 17.0, 120.0 * (F1 - 1.0)])
    assert_close(out.actual, [5.0, 10.0, 55.0])
    assert_close(out.actual_less_expected, [5.0, -7.0, 55.0 - 120.0 * (F1 - 1.0)])
    g2, g3 = 345.0 / 320.0, 170.0 / 165.0
    assert_close(out.opening_ultimate, [165.0, 187.0, 120.0 * F1 * 1.1])
    assert_close(out.closing_ultimate, [170.0, 180.0 * g3, 175.0 * g2 * g3])
    assert_close(
        out.cdr, [a - b for a, b in zip(out.opening_ultimate, out.closing_ultimate)]
    )
    assert out.cdr[0] == pytest.approx(-5.0)
    assert out.total_actual == pytest.approx(70.0)
    assert out.total_actual_less_expected == pytest.approx(
        out.total_actual - out.total_expected
    )
    assert out.total_cdr == pytest.approx(sum(out.cdr))
    # The identity: cdr = opening reserve - actual - closing reserve.
    for o in range(3):
        opening_reserve = out.opening_ultimate[o] - out.opening_latest[o]
        closing_reserve = (
            out.closing_ultimate[o] - out.opening_latest[o] - out.actual[o]
        )
        assert out.cdr[o] == pytest.approx(
            opening_reserve - out.actual[o] - closing_reserve
        )


def test_a_tail_and_an_origin_with_no_actual():
    tail = ChainLadder(tail=TailConstant(1.05))
    out = completed(OPENING, tail).diagonal_outcome(completed(CLOSING, tail))
    assert out.expected[0] == pytest.approx(8.25)
    assert out.cdr[0] == pytest.approx(-5.25)
    # Without the 48-month cell 2020 has no actual, and the totals of
    # actual and expected leave its expected tail out.
    rows = [r for r in CLOSING if r[1] != 48]
    out = completed(OPENING, tail).diagonal_outcome(completed(rows, tail))
    assert math.isnan(out.actual[0]) and math.isnan(out.actual_less_expected[0])
    assert out.expected[0] == pytest.approx(8.25)
    assert out.total_expected == pytest.approx(17.0 + 120.0 * (F1 - 1.0))


def test_bornhuetter_ferguson():
    def bf(rows):
        tri = triangle(rows)
        return (
            BornhuetterFerguson(apriori=0.8)
            .fit(tri, "paid", "premium")
            .completed(tri, "paid")
        )

    out = bf(OPENING).diagonal_outcome(bf(CLOSING))
    assert_close(out.expected, [0.0, 16.0, 60.0])
    assert_close(out.actual_less_expected, [5.0, -6.0, -5.0])


def test_the_frame_and_the_refusals():
    pd = pytest.importorskip("pandas")
    out = completed(OPENING).diagonal_outcome(completed(CLOSING))
    frame = out.to_frame()
    assert isinstance(frame, pd.DataFrame)
    assert len(frame) == 3
    assert list(frame["cdr"]) == pytest.approx(out.cdr)
    assert "DiagonalOutcome(paid, 3 origins" in repr(out)
    with pytest.raises(ValueError, match="not after"):
        completed(CLOSING).diagonal_outcome(completed(OPENING))
    with pytest.raises(ValueError, match="one measure"):
        completed(OPENING).diagonal_outcome(completed(CLOSING, column="incurred"))

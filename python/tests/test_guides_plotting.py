"""Numerical and figure checks for the examples in the plotting guide."""

import sys
from pathlib import Path

import numpy as np
import pytest
from helpers import VALIDATION, read_csv
from prospicio.reserving import ChainLadder, ExpectedLoss, Triangle

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
sys.path.insert(0, str(EXAMPLES))
from reserving_plots import (
    loss_ratio_data,
    plot_loss_ratios,
    plot_triangle,
    triangle_data,
)

sys.path.pop(0)


@pytest.fixture
def auto():
    # Reverse the file to make input order disagree with both calendar axes.
    rows = read_csv(VALIDATION / "data/friedland_us_auto.csv")[::-1]
    tri = Triangle.from_long(
        [int(r["origin"]) for r in rows],
        [int(r["development"]) for r in rows],
        {c: [float(r[c]) for r in rows] for c in ("paid", "reported", "premium")},
    )
    # Friedland, chapter 7, Exhibit I, sheet 3. Apply the rounded CDFs.
    cdf = [1.292, 1.110, 1.051, 1.023, 1.011, 1.006, 1.003, 1.001, 1, 1]
    fit = ChainLadder(ldf=dict(zip(tri.development, cdf)), ldf_kind="cdf").fit(tri, "reported")
    return tri, fit


def test_observed_and_projected_cells(auto):
    tri, fit = auto
    raw = triangle_data(tri, "reported")
    assert raw.origin.unique().tolist() == [str(y) for y in range(1998, 2008)]
    assert raw.development.unique().tolist() == list(range(12, 121, 12))
    assert raw.status.value_counts().to_dict() == {"observed": 55, "missing": 45}
    assert raw[raw.status == "missing"].value.isna().all()
    assert raw.value.iloc[90] == 48_853_563
    assert triangle_data(tri, "paid").value.iloc[90] == 27_229_969
    full = triangle_data(tri, "reported", fit=fit)
    assert full.status.value_counts().to_dict() == {"observed": 55, "projected": 45}
    assert full.value.iloc[-1] == pytest.approx(48_853_563 * 1.292)
    np.testing.assert_array_equal(full.value[raw.value.notna()], raw.value.dropna())
    paid = triangle_data(tri, "paid", fit=ChainLadder(tail=1.002).fit(tri, "paid"))
    assert paid.loc[paid["tail"], "value"].size == 10
    assert set(paid.loc[paid["tail"], "status"]) == {"projected"}


def test_completing_xyz_preserves_the_gaps_before_calendar_year_2000():
    xyz = Triangle.read_csv(
        VALIDATION / "data/friedland_xyz.csv", "origin", "development", ["paid"], comment="#"
    )
    cells = triangle_data(xyz, "paid", fit=ChainLadder().fit(xyz, "paid"))
    assert cells.status.value_counts().to_dict() == {"observed": 63, "projected": 55, "missing": 3}
    missing = cells[cells.status == "missing"]
    assert list(zip(missing.origin, missing.development)) == [("1998", 12), ("1998", 24), ("1999", 12)]
    assert missing.value.isna().all()
    assert cells.value.iloc[2] == 6309


def test_blank_is_different_from_zero():
    tri = Triangle.from_long([2020, 2021], [24, 12], {"paid": [9, 0]})
    data = triangle_data(tri, "paid")
    assert data.status.tolist() == ["missing", "observed", "observed", "missing"]
    assert data.value.iloc[2] == 0
    with pytest.raises(ValueError, match="cumulative"):
        triangle_data(tri.to_incremental(), "paid")


def test_losses_share_one_earned_premium_per_year(auto):
    tri, fit = auto
    expected = ExpectedLoss(apriori=0.65).fit(tri, "reported", "premium")
    ratios = loss_ratio_data(tri, {"Development": fit, "ELR": expected}, reported="reported", basis="gross")
    assert ratios.basis.unique().tolist() == ["gross"]
    assert set(map(str, ratios.valuation)) == {"2007-12-31"}
    latest = ratios[ratios.origin == "2007"]
    assert latest.premium.tolist() == [95_176_240] * 3
    assert latest.ratio.tolist() == pytest.approx(
        [48_853_563 * 1.292 / 95_176_240, 0.65, 48_853_563 / 95_176_240]
    )
    total = ratios[ratios.origin == "All"]
    assert total.premium.tolist() == [820_771_905] * 3
    assert total.ratio.iloc[0] == pytest.approx(569_172_456 / 820_771_905, abs=1e-9)
    assert total.ratio.iloc[-1] == pytest.approx(543_481_587 / 820_771_905)
    assert len(loss_ratio_data(tri, {"Development": fit}, basis="net")) == 11


@pytest.mark.parametrize("premium", [0, -10, float("nan")])
def test_invalid_premium(premium):
    small = Triangle.from_long(
        [2020, 2020, 2021], [12, 24, 12], {"paid": [5, 8, 7], "premium": [10, 10, premium]}
    )
    with pytest.raises(ValueError, match="premium"):
        loss_ratio_data(small, {"Development": ChainLadder().fit(small, "paid")}, basis="net")


def test_incompatible_ratio_inputs(auto):
    us, fit = auto
    tri = Triangle.from_long(
        [2020, 2020, 2021],
        [12, 24, 12],
        {
            "paid": [10, 13, 12],
            "reported": [13, 14, float("nan")],
            "premium": [100, 100, 120],
        },
    )
    methods = {"Paid": ChainLadder().fit(tri, "paid")}
    with pytest.raises(ValueError, match="origins"):
        loss_ratio_data(us, methods, basis="net")
    with pytest.raises(ValueError, match="basis"):
        loss_ratio_data(us, {"Development": fit}, basis="unspecified")
    assert len(loss_ratio_data(tri, methods, basis="gross")) == 3
    with pytest.raises(ValueError, match="Reported to date"):
        loss_ratio_data(tri, methods, basis="gross", reported="reported")


def test_matplotlib_draws_the_prepared_numbers(auto):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tri, fit = auto
    fig, ax = plt.subplots()
    try:
        cells = triangle_data(tri, "reported")
        assert plot_triangle(cells, unit="USD billions", divisor=1e6, ax=ax) is ax
        assert [t.get_text() for t in ax.texts] == [f"{v / 1e6:.1f}" for v in cells.value.dropna()]
        assert ax.texts[-1].get_text() == "48.9"
        assert ax.texts[-1].get_position() == (0, 9)
        assert "2007-12-31" in ax.get_title() and "USD billions" in ax.get_title()
        ax.clear()
        full = triangle_data(tri, "reported", fit=fit)
        plot_triangle(full, unit="USD billions", divisor=1e6, ax=ax)
        assert ax.texts[-1].get_text() == "63.1*"
        assert ax.texts[-1].get_position() == (9, 9)
        ax.clear()
        ratios = loss_ratio_data(tri, {"Development": fit}, reported="reported", basis="net")
        assert plot_loss_ratios(ratios, ax=ax) is ax
        fig.canvas.draw()
        assert [tick.get_text() for tick in ax.get_xticklabels()] == tri.origins + ["All"]
        assert "Net" in ax.get_title() and "2007-12-31" in ax.get_title()
        assert ax.yaxis.get_major_formatter()(0.65) == "65%"
        for line in ax.get_lines()[:2]:
            series = ratios[ratios.series == line.get_label()]
            np.testing.assert_allclose(line.get_ydata(), series.ratio)
    finally:
        plt.close(fig)

"""The mask and the fit must resolve the same selected pattern."""

import pytest

from prospicio.reserving import ChainLadder, Triangle


def test_monthly_pattern_supplies_the_only_excluded_annual_factor():
    tri = Triangle.from_long([2023, 2023, 2024], [12, 24, 12], {"paid": [13.0, 37.0, 13.0]})
    model = ChainLadder(
        ldf={t: t / 13 for t in range(1, 14)},
        ldf_kind="percent_developed",
        ldf_origin="M",
        exclude=[("origin", 2023)],
    )
    assert model.fit(tri, "paid").ldf == pytest.approx([2.0])
    assert model.kept_links(tri, "paid") == [[False], [False]]
    partial = ChainLadder(
        ldf={12: 2.0}, ldf_kind="ldf", ldf_weight=0.5, exclude=[("origin", 2023)]
    )
    for method in (partial.fit, partial.kept_links):
        with pytest.raises(ValueError, match="every link ratio at this age is excluded"):
            method(tri, "paid")

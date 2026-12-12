"""Cellwise combinations require every named observation."""

import math

import pytest

from prospicio.reserving import Triangle


def test_incurred_from_paid_and_case():
    x = Triangle.from_long(
        origin=[2020, 2020, 2021], development=[12, 24, 12],
        values={"paid": [10, 25, 5], "case": [30, 0, math.nan]},
    )
    both = x.with_linear_column("incurred", {"paid": 1, "case": 1})
    assert both.values[0][2][0][0] == 40
    assert both.values[0][2][0][1] == 25
    assert math.isnan(both.values[0][2][1][0])
    out = both.with_linear_column("back", [("incurred", 1), ("paid", -1)])
    assert out.values[0][3][0][0] == 30
    assert out.values[0][3][0][1] == 0
    assert x.columns == ["paid", "case"]
    with pytest.raises(ValueError):
        x.with_linear_column("paid", {"case": 1})

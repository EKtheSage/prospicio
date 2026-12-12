"""A valuation cut is inclusive, at calendar month resolution."""

from datetime import date

import pytest

from helpers import dataset
from prospicio.reserving import Triangle


@pytest.mark.parametrize("year", [1985, 1988])
def test_raa_at_year_end(year):
    raa = dataset("raa")
    n = year - 1980
    cut = raa.as_at(date(year, 12, 1))
    assert cut.shape == (1, 1, n, n)
    assert cut.valuation == date(year, 12, 31)
    assert cut == raa.as_at(date(year + 1, 11, 30))
    assert Triangle.from_json(cut.to_json()) == cut
    assert raa.as_at(date(1991, 1, 1)) == raa
    with pytest.raises(ValueError):
        raa.as_at(date(1981, 11, 30))

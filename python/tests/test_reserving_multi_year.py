"""Annual and cumulative releases use the same simulated history."""

import pytest

from helpers import dataset
from prospicio.reserving import ChainLadder, MackBootstrap, MultiYearFit, OdpBootstrap


@pytest.mark.parametrize("bootstrap", [MackBootstrap, OdpBootstrap])
def test_multi_year(bootstrap):
    tri = dataset("genins")
    boot = bootstrap(n_sims=40, seed=271)
    method = ChainLadder()
    first = boot.one_year(tri, "values", method)
    result = boot.multi_year(tri, "values", method, years=3)
    assert isinstance(result, MultiYearFit)
    assert result.origins == first.origins
    assert result.opening_ultimate == first.opening_ultimate
    assert result.opening_reserve == first.opening_reserve
    assert result.cdr.dims == ["year", "origin"]
    n = len(first.origins)
    assert result.cdr.components() == [(y, o) for y in range(1, 4) for o in first.origins]
    annual = result.cdr.draw_matrix()
    assert [row[:n] for row in annual] == first.cdr.draw_matrix()
    for row, cumulative in zip(annual, result.cumulative_cdr.draw_matrix()):
        for i in range(n):
            assert sum(row[i::n]) == pytest.approx(cumulative[2 * n + i], abs=1e-8)
    with pytest.raises(ValueError, match="years"):
        boot.multi_year(tri, "values", method, years=0)

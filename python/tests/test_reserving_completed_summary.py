"""The bootstraps keep each cell's summary by default (issue #1246,
docs/design/reserving-v02.md decision 38 item 12): ``cell_levels`` on the
ODP and Mack bootstraps, and ``completed`` from a fit without its cells."""

import math

import pytest
from helpers import dataset
from prospicio.reserving import MackBootstrap, OdpBootstrap, TailConstant


@pytest.mark.parametrize("cls", [OdpBootstrap, MackBootstrap])
def test_a_plain_fit_keeps_the_summary_without_the_draws(cls):
    tri = dataset("raa")
    boot = cls(n_sims=300, seed=7, tail=TailConstant(1.05))
    assert boot.cell_levels == [0.05, 0.5, 0.95]
    plain = boot.fit(tri, "values")
    kept = boot.fit(tri, "values", cells=True)
    assert plain.cells is None
    full = plain.completed(tri, "values")
    assert full.levels == [0.05, 0.5, 0.95]
    assert full.n_sims == 300
    # The same triangle as from the kept cells.
    other = kept.completed(tri, "values")
    for a, b in zip(full.std_dev, other.std_dev):
        assert a == pytest.approx(b, nan_ok=True)
    for a, b in zip(full.percentiles, other.percentiles):
        for x, y in zip(a, b):
            assert x == pytest.approx(y, nan_ok=True)
    # The summary leaves the reserves as they were.
    none = cls(n_sims=300, seed=7, tail=TailConstant(1.05), cell_levels=[]).fit(tri, "values")
    assert plain.ultimate_draws() == none.ultimate_draws()
    # The summary is saved with the fit.
    back = type(plain).from_json(plain.to_json())
    for a, b in zip(back.completed(tri, "values").std_dev, full.std_dev):
        assert a == pytest.approx(b, nan_ok=True)
    # A subset of the kept levels reads; another level needs the cells.
    two = plain.completed(tri, "values", levels=[0.95, 0.05])
    assert two.levels == [0.95, 0.05]
    with pytest.raises(ValueError, match="cell_levels"):
        plain.completed(tri, "values", levels=[0.995])
    assert not math.isnan(kept.completed(tri, "values", levels=[0.995]).percentiles[9][9][0])


@pytest.mark.parametrize("cls", [OdpBootstrap, MackBootstrap])
def test_cell_levels_of_its_own(cls):
    tri = dataset("raa")
    boot = cls(n_sims=200, seed=3, cell_levels=[0.25, 0.75])
    assert boot.cell_levels == [0.25, 0.75]
    full = boot.fit(tri, "values").completed(tri, "values")
    assert full.levels == [0.25, 0.75]
    with pytest.raises(ValueError, match="cell_levels"):
        cls(cell_levels=[1.5])

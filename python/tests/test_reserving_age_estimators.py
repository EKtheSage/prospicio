"""The same age selections drive estimates, link masks and uncertainty."""

import math

import pytest

from helpers import dataset
from prospicio.reserving import ChainLadder, Mack, MackBootstrap, OdpBootstrap


def test_per_age_selection_keeps_estimation_risk():
    tri = dataset("raa")
    selection = {
        12: {"average": "simple", "n_periods": 5, "drop_high": 1, "drop_low": 1},
        24: {"average": "regression"},
    }
    chain = ChainLadder()
    fit = chain.fit(tri, "values", by_age=selection)
    expected = ChainLadder(**selection[12]).fit(tri, "values")
    assert fit.ldf[0] == expected.ldf[0]
    assert fit.ldf[1] == ChainLadder(**selection[24]).fit(tri, "values").ldf[1]
    assert fit.ldf[2:] == chain.fit(tri, "values").ldf[2:]
    assert fit.std_err[0] > 0
    kept = chain.kept_links(tri, "values", by_age=selection)
    assert sum(row[0] for row in kept) == fit.n_links[0] == 3
    mack = Mack().fit(tri, "values", by_age=selection)
    assert mack.alpha_by_age == [0.0, 2.0] + [1.0] * 7
    assert mack.ldf == fit.ldf
    assert math.isfinite(mack.total_standard_error) and mack.total_standard_error > 0
    for cls in (MackBootstrap, OdpBootstrap):
        model = cls(n_sims=64, seed=1399)
        result = model.fit(tri, "values", by_age=selection, cells=True)
        assert result.chain_ladder.ldf == fit.ldf
        assert result.reserves.draw_matrix() == model.fit(
            tri, "values", by_age=selection
        ).reserves.draw_matrix()


@pytest.mark.parametrize(
    "bad",
    [{120: {}}, {True: {}}, {12: {"drop_low": -1}}, {12: {"n_periods": 0}},
     {12: {"drop_high": True}}, {12: {"typo": 1}}, {12: "simple"}],
)
def test_invalid_age_selection(bad):
    with pytest.raises((ValueError, TypeError)):
        ChainLadder().fit(dataset("raa"), "values", by_age=bad)

"""The completed triangle of the ODP GLM and the APC GLM (reserving-v02.md
decision 38 item 14, #1248): the point estimate with each projected cell's
analytic prediction error, and with levels or n_sims the simulated spread,
on GenIns. The Rust tests in validation/tests/reserving_completed_glm.rs
check the numbers; these check the binding.
"""

import math

import pytest
from helpers import dataset

from prospicio.reserving import ApcGlm, ChainLadder, CompletedTriangle, OdpGlm


@pytest.fixture(scope="module")
def genins():
    return dataset("genins")


def test_the_odp_glm_completes_with_its_prediction_errors(genins):
    fit = OdpGlm().fit(genins, "values")
    glm = fit.completed(genins, "values")
    assert isinstance(glm, CompletedTriangle)
    assert glm.levels is None and glm.std_dev is None
    cl = ChainLadder().fit(genins, "values").completed(genins, "values")
    for a, b in zip(glm.values, cl.values):
        assert a == pytest.approx(b, rel=1e-8)
    errors = glm.prediction_error
    assert math.isnan(errors[0][0])
    total = fit.total_prediction_error()
    assert total["rmsep"] > errors[9][9] > errors[9][1] > 0
    assert "rmsep" in glm.to_frame().columns


def test_levels_or_n_sims_simulate_the_spread(genins):
    fit = OdpGlm().fit(genins, "values")
    sim = fit.completed(genins, "values", n_sims=2000, seed=1)
    assert sim.levels == [0.05, 0.5, 0.95]
    assert sim.n_sims == 2000
    assert sim.prediction_error[9][9] == fit.completed(genins, "values").prediction_error[9][9]
    other = fit.completed(genins, "values", [0.25], seed=1)
    assert other.levels == [0.25] and other.n_sims == 10_000
    with pytest.raises(ValueError):
        fit.completed(genins, "values", [1.5])


def test_the_apc_glm_completes_as_its_odp_fit(genins):
    fit = ApcGlm(effects="APC").fit(genins, "values")
    apc = fit.completed(genins, "values")
    assert apc.values == fit.odp_fit.completed(genins, "values").values
    assert fit.completed(genins, "values", n_sims=500).n_sims == 500

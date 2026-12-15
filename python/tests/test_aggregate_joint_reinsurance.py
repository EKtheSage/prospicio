"""The loss pairs retain their marginals and their dependence (#1372)."""
import pytest

from prospicio.distributions import Binomial, Grid, Poisson
from prospicio.reinsurance import JointLosses, Layer, Tower


def test_pairs_and_conditional_net():
    t = Tower([Layer("occ", 1.0, 1.0)])
    n, x = Poisson(2.0), Grid(1.0, [0.0, 0.5, 0.5])
    j = t.joint_on_grid(n, x, 64)
    assert isinstance(j, JointLosses)
    single = t.on_grid(n, x, 64)
    assert j.gross_ceded.marginal(0).probs == pytest.approx(single.gross.probs, abs=1e-12)
    assert j.ceded_net.marginal(0).probs == pytest.approx(single.total_ceded.probs, abs=1e-12)
    assert j.gross_net.marginal(1).probs == pytest.approx(single.net.probs, abs=1e-12)
    assert j.ceded_net.correlation() == pytest.approx(2.0**-0.5)
    assert j.gross_net.conditional_mean_above(0, 3.0) > 2.0
    assert max(j.report.aliasing_mass) < 1e-12
    with pytest.raises(ValueError, match="no mass"):
        j.gross_net.conditional_mean_above(0, 63.0)


def test_impossible_condition_inside_the_grid():
    t = Tower([Layer("occ", 1.0, 1.0)])
    x = Grid(1.0, [0.0, 0.5, 0.5])
    pair = t.joint_on_grid(Binomial(2, 0.5), x, 64).gross_net
    assert pair.conditional_mean_above(0, 3.0) == pytest.approx(2.0)
    with pytest.raises(ValueError, match="no mass"):
        pair.conditional_mean_above(0, 4.0)

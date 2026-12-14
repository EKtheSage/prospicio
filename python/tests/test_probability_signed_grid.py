"""Zero is an interior lattice point on a signed grid (#1368)."""

import pickle

import pytest

from prospicio.distributions import Grid


def test_negative_grid_coordinates_and_clipping():
    x = Grid(1.0, [1, 2, 2, 1, 2], normalize=True, zero_index=2)
    assert (x.origin, x.zero_index) == (-2.0, 2)
    assert x.mean() == 0.125
    restored = pickle.loads(pickle.dumps(x))
    assert (restored.origin, restored.probs) == (x.origin, x.probs)
    assert x.cdf(-1.0) == 0.375
    assert x.quantile(0.125) == -2.0
    assert x.lev(-1.0) == -1.125
    mapped, exact = x.map(lambda a: -a)
    assert exact and mapped.mean() == -x.mean()
    for method in (Grid.local_moment, Grid.rounding, Grid.lower):
        y, report = method(x, 1.0, 3, zero_index=1)
        assert y.probs == [0.375, 0.25, 0.375]
        assert report.lower_tail_mass == 0.125
        assert report.tail_mass == 0.25
        assert report.mean_error() == -0.125
        with pytest.raises(ValueError, match="negative"):
            method(x, 1.0, 3)


def test_zero_origin_is_default_and_zero_must_be_on_the_lattice():
    assert Grid(1.0, [1.0]).origin == 0.0
    with pytest.raises(ValueError, match="zero_index"):
        Grid(1.0, [1.0], zero_index=1)
    with pytest.raises(ValueError, match="zero_index"):
        Grid.rounding(Grid(1.0, [1.0]), 1.0, 3, zero_index=3)

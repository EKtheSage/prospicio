"""Default draws shared by portfolios with independent losses (#1395)."""

import pytest

from prospicio.aggregate import EventSet
from prospicio.distributions import PredictiveDistribution
from prospicio.reinsurance import Layer, Panel, Reinsurer, Tower


def test_only_default_draws_overlap_after_an_arrow_round_trip(tmp_path):
    tower = Tower([Layer("cat", 10.0, 5.0)])
    panel = Panel([Reinsurer("r", 0.5, 0.1)]).with_line("r", "cat", 1.0)

    def loss(key):
        return tower.apply(EventSet.from_years([[float(i + 6)] for i in range(32)], seed=key))

    path = tmp_path / "after.arrow"
    panel.apply(loss(17), seed=99).write_ipc(path)
    first = PredictiveDistribution.read_ipc(path)
    other = panel.by_reinsurer(loss(55), seed=99)
    with pytest.raises(ValueError, match="reuses seed 99"):
        PredictiveDistribution.join([("first", first), ("other", other)], "portfolio")

    swapped = panel.apply(loss(99), seed=17)
    PredictiveDistribution.join([("first", first), ("swapped", swapped)], "portfolio")

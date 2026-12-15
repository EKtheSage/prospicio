"""Hawkes event sets draw their losses from a sub-stream of their own
(#1324): a change of the baseline leaves the losses two runs share bit for
bit, and the result records the draw order's sampler id. The twin of
validation/tests/aggregate_hawkes_substreams.rs."""

from prospicio.aggregate import Hawkes
from prospicio.distributions import Lognormal


def test_a_change_of_baseline_leaves_the_shared_losses_as_they_were():
    sev = Lognormal.from_mean_cv(10.0, 1.5)
    a = Hawkes(2.0, 12.0, 24.0).event_set(sev, 500, burn_in=0.5, seed=17)
    b = Hawkes(3.5, 12.0, 24.0).event_set(sev, 500, burn_in=0.5, seed=17)
    compared = 0
    for y in range(500):
        x, z = a.events(y), b.events(y)
        m = min(len(x), len(z))
        assert x[:m] == z[:m], y
        compared += m
    assert compared > 1_000
    assert a.counts() != b.counts()
    samplers = a.totals().provenance()["samplers"]
    assert ("hawkes_event_set", "substreams/2026-12") in samplers

"""The completed triangles of the methods on claim counts (reserving-v02.md
decision 38 item 19, #1249) on Friedland's XYZ Insurer: the disposal rate
method's paid claims and closed counts, case outstanding development's paid
and incurred claims, each with the method's step to ultimate as one more age.
The Rust tests in validation/tests/reserving_completed_counts.rs check the
numbers; these check the binding.
"""

import pytest
from test_reserving_counts import xyz

from prospicio.reserving import CaseOutstanding, CompletedTriangle, Disposal


def test_disposal_completes_paid_and_closed_counts():
    tri = xyz(2001, 2008, 96)
    reported = [1455.0, 1554.0, 1629.0, 2258.0, 2390.0, 1657.0, 1264.0, 1036.0]
    cdf = [1.000, 1.000, 1.001, 1.002, 1.005, 1.013, 1.035, 1.131]
    rates = [0.244, 0.572, 0.704, 0.814, 0.910, 0.952, 0.982, 0.994]
    fit = Disposal(
        "closed_counts",
        "paid",
        [r * c for r, c in zip(reported, cdf)],
        disposal_rates={12 + 12 * k: r for k, r in enumerate(rates)},
        severities=2,
        tail_severity_from=84,
        trend=0.05,
        base=2008,
        factors=[0.670] * 5 + [0.750, 1.0, 1.0],
    ).fit(tri)
    paid = fit.completed(tri, "paid")
    assert isinstance(paid, CompletedTriangle)
    assert paid.development == [12 * k for k in range(1, 10)]
    assert paid.has_tail_age and paid.prediction_error is None
    assert [row[-1] for row in paid.values] == pytest.approx(fit.ultimate, rel=1e-12)
    assert paid.status[7][1] == "projected"
    counts = fit.completed_counts(tri, "closed_counts")
    assert [row[-1] for row in counts.values] == pytest.approx(fit.ultimate_counts, rel=1e-12)
    with pytest.raises(ValueError):
        fit.completed_counts(tri, "reported_counts")


def test_case_outstanding_completes_paid_and_incurred():
    tri = xyz()
    fit = CaseOutstanding("paid", "reported", 1.10, paid_on_case=2, case_on_case=2).fit(tri)
    paid = fit.completed(tri, "paid")
    incurred = fit.completed_incurred(tri, "reported")
    assert paid.development[-1] == 144
    for o, u in enumerate(fit.ultimate):
        assert paid.values[o][-1] == pytest.approx(u, rel=1e-12)
        assert incurred.values[o][-1] == pytest.approx(u, rel=1e-12)
    # The last origin's incurred at 24 months: projected paid plus case.
    assert incurred.values[-1][1] == pytest.approx(
        paid.values[-1][1] + fit.case_outstanding[-1][1], rel=1e-12
    )
    with pytest.raises(ValueError):
        fit.completed(xyz(1999), "paid")

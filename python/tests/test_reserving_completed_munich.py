"""The completed triangle of the Munich chain ladder (reserving-v02.md
decision 38 item 17, #1249): paid and incurred developed together, each row
ending at the Munich ultimate. The Rust tests in
validation/tests/reserving_completed_munich.rs check every cell against R;
these check the binding.
"""

import pytest
from test_reserving_munich import mcl as mcl_triangle

from prospicio.reserving import CompletedTriangle, MunichChainLadder


def test_munich_completes_paid_and_incurred():
    mcl = mcl_triangle()
    fit = MunichChainLadder().fit(mcl, "paid", "incurred")
    paid = fit.completed(mcl)
    incurred = fit.completed(mcl, response="incurred")
    assert isinstance(paid, CompletedTriangle)
    assert paid.column == "paid" and incurred.column == "incurred"
    assert paid.prediction_error is None and paid.levels is None
    for o in range(7):
        assert paid.values[o][-1] == pytest.approx(fit.ultimate_paid[o], rel=1e-12)
        assert incurred.values[o][-1] == pytest.approx(fit.ultimate_incurred[o], rel=1e-12)
    assert paid.status[6][1] == "projected"
    with pytest.raises(ValueError, match="paid"):
        fit.completed(mcl, response="outstanding")

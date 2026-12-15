"""Grid audit rows retain the columns a 0.7.1 caller selects by position."""

from prospicio.aggregate import audit_grid, audit_portfolio_grid
from prospicio.distributions import Gamma, Poisson


def test_original_audit_columns_come_first():
    n, x = Poisson(2), Gamma(2, 3)
    columns = (
        "d_step d_log2 step log2 score severity_mean severity_cv severity_skew "
        "aggregate_mean aggregate_cv aggregate_skew tail_mass aliasing_error "
        "defective selected note"
    ).split()
    for audit in (
        audit_grid(n, x, step=1, log2=9),
        audit_portfolio_grid([(n, x)], step=1, log2=9),
    ):
        for cell in audit.cells:
            assert list(cell)[: len(columns)] == columns
            assert cell["zero_index"] == 0
        assert audit.cells[0]["validation"] is not None
        assert list(audit.cells[audit.selected].values())[2] == audit.step

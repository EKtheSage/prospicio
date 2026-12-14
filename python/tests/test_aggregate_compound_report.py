"""Moment verdicts accompany the grids used for each calculation (#1367)."""

from prospicio.aggregate import audit_portfolio_grid, fft, fft_auto, panjer, validate_grid
from prospicio.distributions import Gamma, Grid, Poisson


def test_automatic_and_explicit_reports():
    n, x = Poisson(50.0), Gamma.from_mean_cv(10.0, 0.5)
    for step, points in [(0.5, 2048), (4.0, 512), (0.25, 1024)]:
        sev, _ = Grid.rounding(x, step, points)
        annual, report = fft(n, sev, points, source=x)
        plain, _ = fft(n, sev, points)
        assert list(annual.probs) == list(plain.probs)
        want = validate_grid(n, x, step, points)
        assert report.validation.flags == want.flags
        assert report.validation.terms == want.terms
        assert report.validation.description == want.description
        assert report.validation.passes == (step == 0.5)
    _, r, size = fft_auto(n, x, log2=9)
    assert r.validation.flags == validate_grid(n, x, size.step, size.points).flags
    assert r.validation.eps == 1e-4


def test_discrete_and_portfolio_verdicts():
    n, x = Poisson(50.0), Gamma.from_mean_cv(10.0, 0.5)
    _, r = panjer(n, Grid(1.0, [0.0, 1.0]), 4)
    assert "DEFECTIVE" in r.validation.flags
    a = audit_portfolio_grid([(n, x)], step=4.0, log2=9)
    assert a.cells[0]["validation"].flags == validate_grid(n, x, 4.0, 512).flags

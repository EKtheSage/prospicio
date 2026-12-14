"""Signed FFT windows and the two valid directions of Panjer recursion."""
import pytest

from prospicio.aggregate import audit_grid, fft, fft_auto, panjer, recommend_grid, validate_grid
from prospicio.distributions import Affine, Binomial, Gamma, Grid, Poisson


def test_the_zero_claim_atom_stays_at_zero():
    x = Grid(1.0, [0.5, 0.0, 0.0, 0.5], zero_index=2)
    n = Binomial(2, 0.5)
    g, report = fft(n, x, 7, zero_index=4)
    assert g.origin == -4.0
    assert g.probs == pytest.approx([k / 16 for k in (1, 0, 4, 2, 4, 4, 1)], abs=1e-13)
    assert report.validation.passes
    with pytest.raises(ValueError, match="both signs"):
        panjer(n, x, 7)

    negative = Grid(1.0, [0.25, 0.5, 0.25], zero_index=2)
    reflected, report = panjer(Poisson(2.0), negative, 3)
    assert reflected.origin == -2.0
    assert report.lower_tail_mass > 0 and report.tail_mass == 0
    assert not report.validation.passes


def test_size_and_check_a_break_even_severity():
    x = Affine(Gamma.from_mean_cv(10.0, 0.5), shift=-10.0)
    n = Poisson(5.0)
    size = recommend_grid(n, x, log2=13, signed=True)
    annual, report, actual = fft_auto(n, x, log2=13, signed=True)
    assert size.origin == actual.origin == annual.origin < 0
    assert size.zero_index == actual.zero_index == annual.zero_index
    assert abs(annual.mean()) < 1e-4
    assert abs(annual.variance() - 125) < 0.02
    want = validate_grid(n, x, size.step, size.points, zero_index=size.zero_index)
    assert report.validation.passes and report.validation.terms == want.terms
    a = audit_grid(n, x, log2=13, signed=True)
    assert a.zero_index > 0 and a.cells[0]["zero_index"] == size.zero_index
    assert a.cells[0]["validation"].flags == want.flags

"""Fixed final sigmas reproduce the R Lloyd's reserves and survive resampling."""

from pathlib import Path

import pytest

from helpers import read_csv
from prospicio.reserving import MunichBootstrap, MunichChainLadder, Triangle


def test_fixed_paid_and_incurred_sigmas():
    rows = read_csv(Path(__file__).resolve().parents[2] / "validation" / "data" / "lloyds_liu_verrall.csv")
    tri = Triangle.from_long(
        [int(r["origin"]) for r in rows],
        [int(r["development"]) for r in rows],
        {c: [float(r[c]) for r in rows] for c in ("paid", "incurred")},
    )
    model = MunichChainLadder(terminal_sigmas=(0.1, 0.1))
    assert model.terminal_sigmas == (0.1, 0.1)
    fit = model.fit(tri, "paid", "incurred")
    assert sum(fit.reserve_paid) == pytest.approx(16191.749, abs=0.001)
    assert sum(fit.ultimate_incurred) - sum(fit.latest_paid) == pytest.approx(17092.315, abs=0.001)
    boot = MunichBootstrap(n_sims=25, terminal_sigmas=(0.1, 0.2))
    assert "terminal_sigmas=(0.1, 0.2)" in repr(boot)
    result = boot.fit(tri, "paid", "incurred")
    refit = result.resampled(list(range(fit.n_residuals_paid)))
    assert refit["sigma_paid"][-1] == 0.1
    assert refit["sigma_incurred"][-1] == 0.2
    with pytest.raises(ValueError, match="terminal_sigmas"):
        MunichChainLadder(terminal_sigmas=(-0.1, 0.1)).fit(tri, "paid", "incurred")

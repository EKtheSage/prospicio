"""Liu and Verrall's (2010) bootstrap of the Munich chain ladder
(``docs/design/reserving-v02.md``, decision 39). The Rust core is checked
against a numpy port of the paper and the paper's Table 8 in
``validation/tests/reserving_munich_bootstrap.rs``; these tests check the
bindings' arguments, results, frames and errors, and the port's resampled
parameters through Python."""

import math
from pathlib import Path

import pytest

from prospicio.reserving import (
    CompletedTriangle,
    MunichBootstrap,
    MunichBootstrapFit,
    MunichChainLadder,
    MunichFit,
    NotSupportedError,
    Triangle,
)

from helpers import read_csv

VALIDATION = Path(__file__).resolve().parents[2] / "validation"
REFERENCE = read_csv(VALIDATION / "reference" / "reserving_munich_bootstrap_python.csv")


def triangle(name):
    rows = read_csv(VALIDATION / "data" / f"{name}.csv")
    return Triangle.from_long(
        origin=[int(r["origin"]) for r in rows],
        development=[int(r["development"]) for r in rows],
        values={c: [float(r[c]) for r in rows] for c in ("paid", "incurred")},
    )


MCL = triangle("mcl")
LLOYDS = triangle("lloyds_liu_verrall")


def test_settings_and_repr():
    boot = MunichBootstrap(n_sims=500, seed=3, process="gamma", cell_levels=[0.1, 0.9])
    assert (boot.n_sims, boot.seed, boot.process, boot.cell_levels) == (500, 3, "gamma", [0.1, 0.9])
    assert "MunichBootstrap(n_sims=500" in repr(boot)
    default = MunichBootstrap()
    assert (default.n_sims, default.seed, default.process) == (10_000, 0, "normal")
    assert default.cell_levels == [0.05, 0.5, 0.95]
    with pytest.raises(ValueError):
        MunichBootstrap(n_sims=0)
    with pytest.raises(ValueError):
        MunichBootstrap(process="poisson")
    with pytest.raises(ValueError):
        MunichBootstrap(sigma_interpolation_paid="cubic")
    with pytest.raises(ValueError):
        MunichBootstrap(cell_levels=[1.5])


def test_the_fit_keeps_the_munich_point_estimate():
    fit = MunichBootstrap(n_sims=1_000, seed=1).fit(MCL, "paid", "incurred")
    assert isinstance(fit, MunichBootstrapFit)
    point = MunichChainLadder().fit(MCL, "paid", "incurred")
    assert isinstance(fit.munich, MunichFit)
    assert fit.munich.ultimate_paid == point.ultimate_paid
    assert fit.munich.ultimate_incurred == point.ultimate_incurred
    assert fit.origins == point.origins
    assert fit.reserves_paid.dims == ["origin"]
    assert fit.reserves_paid.n_sims == 1_000
    assert fit.reserves_incurred.n_components == len(fit.origins)
    assert -1.0 <= fit.correlation <= 1.0
    assert "MunichBootstrapFit(origins=7" in repr(fit)


def test_a_seed_reproduces_its_draws():
    a = MunichBootstrap(n_sims=300, seed=5).fit(MCL, "paid", "incurred")
    b = MunichBootstrap(n_sims=300, seed=5).fit(MCL, "paid", "incurred")
    c = MunichBootstrap(n_sims=300, seed=6).fit(MCL, "paid", "incurred")
    assert a.reserves_paid.draw_matrix() == b.reserves_paid.draw_matrix()
    assert a.reserves_incurred.draw_matrix() == b.reserves_incurred.draw_matrix()
    assert a.reserves_paid.draw_matrix() != c.reserves_paid.draw_matrix()


VARYING_INCURRED = [[200, 230, 240, 236], [170, 210, 205], [160, 190], [150]]


def flat_paid(paid=((100, 150, 180, 198), (80, 120, 144), (90, 135), (70,))):
    """Paid link ratios equal at every link (by default 1.5, 1.2 and 1.1),
    incurred ones not."""
    incurred = VARYING_INCURRED
    origin, development, p, i = [], [], [], []
    for o, (pr, ir) in enumerate(zip(paid, incurred)):
        for k, (a, b) in enumerate(zip(pr, ir)):
            origin.append(2001 + o)
            development.append(12 * (k + 1))
            p.append(float(a))
            i.append(float(b))
    return Triangle.from_long(
        origin=origin, development=development, values={"paid": p, "incurred": i}
    )


ELEVENS = ((11, 15, 30, 33), (11, 15, 30), (11, 15), (11,))


@pytest.mark.parametrize("rows", ["default", "elevens"])
@pytest.mark.parametrize("paid,incurred", [("paid", "incurred"), ("incurred", "paid")])
def test_the_residual_process_leaves_a_flat_column_at_its_forecast(paid, incurred, rows):
    # A column flat at every link has variance 0 at every step and needs no
    # residual pool: it stays at its forecast while the other column varies.
    # The elevens' first link ratios are all 15/11, though the factor times
    # 11 rounds to 14.999999999999998: their sigma is still exactly 0.
    tri = flat_paid() if rows == "default" else flat_paid(ELEVENS)
    boot = MunichBootstrap(
        n_sims=1_000,
        seed=52,
        process="residuals",
        sigma_interpolation_paid="mack",
        sigma_interpolation_incurred="mack",
    )
    fit = boot.fit(tri, paid, incurred)

    def totals(dist):
        return [sum(row) for row in dist.draw_matrix()]

    flat, varying = (
        (fit.reserves_paid, fit.reserves_incurred)
        if paid == "paid"
        else (fit.reserves_incurred, fit.reserves_paid)
    )
    f, v = totals(flat), totals(varying)
    assert max(f) - min(f) <= 1e-9 * abs(f[0])
    mean = sum(v) / len(v)
    sd = math.sqrt(sum((x - mean) ** 2 for x in v) / (len(v) - 1))
    assert sd > 1.0


def picks(scheme, n):
    if scheme == "identity":
        return list(range(n))
    if scheme == "stride":
        return [(7 * s + 3) % n for s in range(n)]
    return list(range(n - 1, -1, -1))


@pytest.mark.parametrize("dataset,tri", [("mcl", MCL), ("lloyds", LLOYDS)])
def test_resampled_parameters_match_the_numpy_port(dataset, tri):
    fit = MunichBootstrap(n_sims=10).fit(tri, "paid", "incurred")
    n = sum(not math.isnan(r) for row in fit.residuals_paid for r in row)
    years = [int(o[:4]) for o in fit.origins]
    checked = 0
    for scheme in ("identity", "stride", "reverse"):
        got = fit.resampled(picks(scheme, n))
        for row in REFERENCE:
            if row["dataset"] != dataset or row["test"] != f"resampled;{scheme}":
                continue
            value = got[row["quantity"]]
            if row["quantity"].startswith("ultimate"):
                value = value[years.index(int(row["arg"]))]
            elif row["arg"] != "":
                value = value[int(row["arg"])]
            expected = float(row["expected"])
            assert value == pytest.approx(expected, rel=1e-10, abs=1e-9), row
            checked += 1
    assert checked > 100
    with pytest.raises(ValueError):
        fit.resampled([0])
    with pytest.raises(ValueError):
        fit.resampled([n] * n)


def test_residuals_are_origin_by_development_grids():
    fit = MunichBootstrap(n_sims=10).fit(MCL, "paid", "incurred")
    for grid in (fit.residuals_paid, fit.residuals_q_inverse, fit.residuals_incurred, fit.residuals_q):
        assert len(grid) == 7 and all(len(row) == 7 for row in grid)
    # The latest diagonal starts no link.
    assert all(math.isnan(fit.residuals_paid[o][6 - o]) for o in range(7))
    assert not math.isnan(fit.residuals_paid[0][0])


def test_completed_triangles():
    fit = MunichBootstrap(n_sims=2_000, seed=2).fit(LLOYDS, "paid", "incurred")
    for response in ("paid", "incurred"):
        done = fit.completed(LLOYDS, response=response)
        assert isinstance(done, CompletedTriangle)
        assert done.status[0] == ["observed"] * 10
        assert done.status[9][1:] == ["projected"] * 9
        assert done.std_dev[9][9] > 0
        assert math.isnan(done.std_dev[0][0])
        low, mid, high = done.percentiles[9][9]
        assert low <= mid <= high
    with pytest.raises(ValueError):
        fit.completed(LLOYDS, response="case")
    with pytest.raises(ValueError):
        fit.completed(LLOYDS, "incurred", response="paid")
    bare = MunichBootstrap(n_sims=100, cell_levels=[]).fit(LLOYDS, "paid", "incurred")
    with pytest.raises(NotSupportedError):
        bare.completed(LLOYDS)


def test_frames():
    pytest.importorskip("pandas")
    fit = MunichBootstrap(n_sims=500, seed=4).fit(MCL, "paid", "incurred")
    frame = fit.to_frame()
    assert len(frame) == 7
    for column in ("reserve_paid", "reserve_incurred", "mean_paid", "std_dev_incurred"):
        assert column in frame.columns
    totals = fit.totals_frame()
    assert len(totals) == 1
    assert totals["correlation"][0] == pytest.approx(fit.correlation)
    assert totals["mean_paid"][0] == pytest.approx(fit.reserves_paid.mean())


def test_unsupported_inputs():
    with pytest.raises(ValueError):
        MunichBootstrap().fit(MCL, "paid", "missing")

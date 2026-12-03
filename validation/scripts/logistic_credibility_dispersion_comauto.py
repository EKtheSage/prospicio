# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "numpy",
#     "pandas",
#     "scipy",
# ]
# [tool.uv]
# exclude-newer = "2026-11-30T00:00:00Z"
# ///
"""Regenerate validation/reference/logistic_credibility_dispersion_comauto.csv.

    uv run validation/scripts/logistic_credibility_comauto.py --skip-reference
    uv run validation/scripts/logistic_credibility_dispersion_comauto.py

An independent maximum-likelihood reference for the dispersion sub-model of
Morris (2026), Section 2.5.2 (#1235): the gamma fit of the companion code's
`_nll_gamma` (ported in `logistic_credibility_fit_comauto.py`, whose panel
construction this script reuses) with the shape of each row
`exp(phi0 + phi1 * log E)` on the raw exposure instead of one shape. As in
prospicio, the intercept parameter is the log shape at the training mean `m`
of `log E` (bounds `[-2, 5]`, the companion's `log_shape` box), so the
paper's `phi0` is that parameter minus `phi1 * m`; `phi1` has bounds
`[-3, 3]`. The
companion code does not implement the dispersion model (its README lists it
among the models it omits), and the paper's Table 11 rows are Bayesian fits,
so there is no upstream fit to match: this is an independent port of the
likelihood of Section 2.5.2, fitted by scipy's L-BFGS-B (numerical
gradients, five starts from `numpy.random.default_rng(48)`), and the
maximum-likelihood reference that the Rust fit is checked against.

Constant shape is fitted at both weightings, `omega = 1` (Table 11's
constant row) and `omega = 0` (the weighting of its unweighted dispersion
row), so that the effect of the dispersion model can be read at matched
weights as well as across them.

For each case it writes the parameters, the negative log-likelihood, and the
empirical coverage of the 95% predictive interval at the fitted parameters
(`scipy.stats.gamma.ppf` at 0.025 and 0.975 with the row's shape and mean,
ends included) on the 192 held-out rows of 2006 and 2007, overall and by
size tercile. Only parameters, objectives and counts are committed; the
runtime extract stays under the gitignored `target/logistic_credibility/`.
"""

from __future__ import annotations

import csv
import hashlib
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import gamma as gamma_dist

sys.path.insert(0, str(Path(__file__).resolve().parent))
import logistic_credibility_fit_comauto as base  # noqa: E402

REF_OUT = base.ROOT / "validation" / "reference" / "logistic_credibility_dispersion_comauto.csv"
LEVEL = 0.95


def shapes(p: np.ndarray, df: pd.DataFrame, by_exposure: bool, centre: float) -> np.ndarray:
    if by_exposure:
        return np.exp(p[4] + p[5] * (np.log(df["expo"].values) - centre))
    return np.full(len(df), np.exp(p[4]))


def split(p: np.ndarray, by_exposure: bool) -> np.ndarray:
    """The parameter vector of `base.components` (dispersion slope removed)."""
    return np.delete(p, 5) if by_exposure else p


def nll(p, df, mode, wt, by_exposure, centre) -> float:
    _, _, _, _, rate = base.components(split(p, by_exposure), df, mode)
    mu = np.maximum(rate, 1e-8)
    a = shapes(p, df, by_exposure, centre)
    ll = gamma_dist.logpdf(df["lr_rel"].values, a=a, scale=mu / a)
    return float(-np.sum(ll * wt))


def main() -> None:
    if not base.EXTRACT.exists():
        raise SystemExit(
            f"runtime extract missing at {base.EXTRACT}; run "
            "`uv run validation/scripts/logistic_credibility_comauto.py --skip-reference` first"
        )
    sha = hashlib.sha256(base.EXTRACT.read_bytes()).hexdigest()
    if sha != base.EXTRACT_SHA256:
        raise SystemExit(f"extract sha256 {sha} differs from the pinned {base.EXTRACT_SHA256}")
    panel = base.build_panel(pd.read_csv(base.EXTRACT))
    train = panel[panel["AccidentYear"].isin(base.TRAIN_YEARS)].reset_index(drop=True)
    test = panel[panel["AccidentYear"].isin(base.TEST_YEARS)].reset_index(drop=True)
    assert len(train) == 480 and len(test) == 192
    centre = panel.attrs["stats"]["log_expo_mean"]

    # (case, decay mode, omega, dispersion by exposure, decay bounds, x0)
    specs = [
        ("scalar_constant_w0", "scalar", 0.0, False, [(-6, 6)], [0.0]),
        ("scalar_constant_w1", "scalar", 1.0, False, [(-6, 6)], [0.0]),
        ("scalar_exposure_w0", "scalar", 0.0, True, [(-6, 6)], [0.0]),
        ("scalar_exposure_w1", "scalar", 1.0, True, [(-6, 6)], [0.0]),
        ("tercile_exposure_w0", "tercile", 0.0, True, [(-6, 6)] * 3, [0.0] * 3),
        ("tercile_exposure_w1", "tercile", 1.0, True, [(-6, 6)] * 3, [0.0] * 3),
    ]
    rows = []
    versions = f"numpy {version('numpy')}, pandas {version('pandas')}, scipy {version('scipy')}"
    lo_q, hi_q = (1 - LEVEL) / 2, (1 + LEVEL) / 2
    for case, mode, omega, by_exposure, dbounds, dx0 in specs:
        wt = base.weights(train, train, omega)
        shape_bounds = [(-3, 3)] if by_exposure else []
        bounds = base.BASE_BOUNDS + shape_bounds + dbounds
        x0 = np.array(base.BASE_X0 + ([0.0] if by_exposure else []) + dx0)
        res = base.multi_optim(lambda p, m=mode, w=wt, b=by_exposure: nll(p, train, m, w, b, centre), x0, bounds)
        p = res.x
        for j, v in enumerate(p):
            rows.append((case, "par", str(j), float(v), 0.0, 0.0))
        rows.append((case, "nll", "train", float(res.fun), 0.0, 0.0))
        if by_exposure:
            rows.append((case, "phi0_raw", "train", float(p[4] - p[5] * centre), 0.0, 0.0))
        _, _, _, _, rate = base.components(split(p, by_exposure), test, mode)
        a = shapes(p, test, by_exposure, centre)
        lower = gamma_dist.ppf(lo_q, a=a, scale=rate / a)
        upper = gamma_dist.ppf(hi_q, a=a, scale=rate / a)
        y = test["lr_rel"].values
        hit = (lower <= y) & (y <= upper)
        rows.append((case, "covered", "all", float(hit.sum()), 0.0, 0.0))
        rows.append((case, "n", "all", float(len(y)), 0.0, 0.0))
        for band in base.BANDS:
            m = (test["size_tercile"] == band).values
            rows.append((case, "covered", band, float(hit[m].sum()), 0.0, 0.0))
            rows.append((case, "n", band, float(m.sum()), 0.0, 0.0))
        print(
            f"{case}: nll={res.fun:.6f} par={np.round(p, 4).tolist()} "
            f"coverage {hit.mean():.4f} "
            + " ".join(f"{b} {hit[(test['size_tercile'] == b).values].mean():.4f}" for b in base.BANDS)
        )
    REF_OUT.parent.mkdir(parents=True, exist_ok=True)
    with REF_OUT.open("w", newline="", encoding="utf-8") as fh:
        fh.write(
            "# Generated by validation/scripts/logistic_credibility_dispersion_comauto.py "
            f"with {versions}, from the runtime extract sha256 {base.EXTRACT_SHA256}.\n"
        )
        fh.write(
            "# Maximum-likelihood gamma fits with log shape = phi0 + phi1 log E (Morris 2026, Section 2.5.2) and "
            "constant shape, and the held-out coverage of their 95% predictive intervals at the fitted parameters; "
            "parameters, objectives and counts only. abs_tol = rel_tol = 0 marks an optimiser output that the test "
            "compares with its own tolerance.\n"
        )
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["case", "quantity", "arg", "expected", "abs_tol", "rel_tol", "source"])
        for case, quantity, arg, value, abs_tol, rel_tol in rows:
            w.writerow([case, quantity, arg, repr(value), abs_tol, rel_tol, f"scipy maximum-likelihood port ({versions})"])
    print(f"wrote {REF_OUT}")


if __name__ == "__main__":
    main()

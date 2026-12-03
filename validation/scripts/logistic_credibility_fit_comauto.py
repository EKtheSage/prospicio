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
"""Regenerate validation/reference/logistic_credibility_fit_comauto.csv.

    uv run validation/scripts/logistic_credibility_comauto.py --skip-reference
    uv run validation/scripts/logistic_credibility_fit_comauto.py

An independent port of the maximum-likelihood fits in the companion code of
Morris (2026), `jakem87/logistic-credibility` (MIT), `python/credibility.py`:
the panel construction of `build_panel`, the exposure-weighted gamma negative
log-likelihood `_nll_gamma` and the multi-start L-BFGS-B search
`_multi_optim` (five starts, the first at the companion's `x0`, the rest
uniform within the bounds from `numpy.random.default_rng(48)`, numerical
gradients). It reproduces the scalar-lambda and continuous-lambda fits, the
tercile-lambda fit at the three likelihood-weight exponents of Morris (2026)
Table 13 (`w = E^omega / mean_train(E^omega)`), the restricted tercile fit
with the B-S slope (`b_Z` equal to the training sd of `log E~`, a raw slope
of 1) for the likelihood-ratio statistic, and the components of Table 10 at
the paper's printed parameters.

The input is the runtime extract written by
`validation/scripts/logistic_credibility_comauto.py` under the gitignored
`target/logistic_credibility/` (CAS Terms of Use: raw insurer records are not
committed). This script commits only parameters, objective values and
portfolio or size-band aggregates to
`validation/reference/logistic_credibility_fit_comauto.csv`; row-level
predictions and the Table 10 account components go to
`target/logistic_credibility/fit_rows.csv` for local checks only.
"""

from __future__ import annotations

import csv
import hashlib
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import gamma as gamma_dist

ROOT = Path(__file__).resolve().parents[2]
EXTRACT = ROOT / "target" / "logistic_credibility" / "comauto_98_07_ult.csv"
ROWS_OUT = ROOT / "target" / "logistic_credibility" / "fit_rows.csv"
REF_OUT = ROOT / "validation" / "reference" / "logistic_credibility_fit_comauto.csv"
EXTRACT_SHA256 = "6ea2023f106fb21470237aa387d057c9e72890abebe24e060d82b080d15768f5"

TRAIN_YEARS = list(range(2001, 2006))
TEST_YEARS = list(range(2006, 2008))
W_MAX = 7
BANDS = ("Small", "Mid", "Large")

# Companion bounds and starting values, parameter order
# [alpha, beta, a_Z, b_Z, log_shape, decay...].
BASE_BOUNDS = [(-2, 2), (-1, 1), (-6, 3), (-3, 5), (-2, 5)]
BASE_X0 = [0.0, 0.0, -1.0, 0.5, 1.0]


def build_panel(raw: pd.DataFrame) -> pd.DataFrame:
    """`build_panel` of the companion code on the 96-company extract."""
    df = raw.rename(
        columns={
            "company_code": "GRCODE",
            "accident_year": "AccidentYear",
            "earned_prem_net": "expo",
        }
    ).copy()
    df["lr"] = df["incurred_loss"] / df["expo"]
    yr = (
        df.assign(_le=df["lr"] * df["expo"])
        .groupby("AccidentYear")
        .agg(_le=("_le", "sum"), _e=("expo", "sum"))
    )
    yr["mu_t"] = yr["_le"] / yr["_e"]
    panel = df.merge(yr[["mu_t"]].reset_index(), on="AccidentYear")
    panel["lr_rel"] = panel["lr"] / panel["mu_t"]
    panel = panel.sort_values(["GRCODE", "AccidentYear"]).reset_index(drop=True)
    for k in range(1, W_MAX + 1):
        g = panel.groupby("GRCODE")
        panel[f"lr_lag{k}"] = g["lr"].shift(k)
        panel[f"expo_lag{k}"] = g["expo"].shift(k)
        panel[f"mu_lag{k}"] = g["mu_t"].shift(k)
    for k in range(4, W_MAX + 1):
        panel[f"expo_lag{k}"] = panel[f"expo_lag{k}"].fillna(0.0)
        panel[f"mu_lag{k}"] = panel[f"mu_lag{k}"].fillna(panel["mu_t"])
        panel[f"lr_lag{k}"] = panel[f"lr_lag{k}"].fillna(panel["mu_t"])
    for k in range(1, W_MAX + 1):
        panel[f"lr_lag{k}_rel"] = panel[f"lr_lag{k}"] / panel[f"mu_lag{k}"]
    panel["expo_used"] = sum(panel[f"expo_lag{k}"] for k in range(1, W_MAX + 1))
    panel = panel.dropna(subset=["lr_rel", "lr_lag1_rel", "expo_lag1", "mu_t"])
    panel = panel[panel["AccidentYear"].isin(TRAIN_YEARS + TEST_YEARS)].copy()

    tr = panel[panel["AccidentYear"].isin(TRAIN_YEARS)]
    log_e = np.log(tr["expo"])
    log_u = np.log(tr["expo_used"])
    stats = {
        "log_expo_mean": float(log_e.mean()),
        "log_expo_sd": float(log_e.std(ddof=1)),
        "log_used_mean": float(log_u.mean()),
        "log_used_sd": float(log_u.std(ddof=1)),
        "expo_mean": float(tr["expo"].mean()),
    }
    panel["log_expo_sc"] = (np.log(panel["expo"]) - stats["log_expo_mean"]) / stats["log_expo_sd"]
    panel["log_expo_used_sc"] = (np.log(panel["expo_used"]) - stats["log_used_mean"]) / stats["log_used_sd"]

    co = tr.groupby("GRCODE")["expo"].mean().rename("mean_expo").reset_index()
    lme = np.log(co["mean_expo"])
    co["log_mean_expo_sc"] = (lme - lme.mean()) / lme.std(ddof=1)
    breaks = np.quantile(co["mean_expo"].values, [1 / 3, 2 / 3])
    co["size_tercile"] = pd.cut(
        co["mean_expo"], bins=[-np.inf, *breaks, np.inf], labels=list(BANDS)
    ).astype(str)
    panel = panel.merge(co[["GRCODE", "size_tercile", "log_mean_expo_sc"]], on="GRCODE", how="left")
    panel.attrs["stats"] = stats
    return panel.reset_index(drop=True)


def ewma(df: pd.DataFrame, lam) -> np.ndarray:
    lam = np.broadcast_to(np.asarray(lam, dtype=float), (len(df),))
    num = df["lr_lag1_rel"].values * df["expo_lag1"].values
    den = df["expo_lag1"].values.astype(float).copy()
    for k in range(2, W_MAX + 1):
        w = lam ** (k - 1)
        num = num + df[f"lr_lag{k}_rel"].values * df[f"expo_lag{k}"].values * w
        den = den + df[f"expo_lag{k}"].values * w
    return num / np.maximum(den, 1e-8)


def row_lambda(p: np.ndarray, df: pd.DataFrame, mode: str) -> np.ndarray:
    if mode == "scalar":
        return np.full(len(df), float(expit(p[5])))
    if mode == "continuous":
        return expit(p[5] + p[6] * df["log_mean_expo_sc"].values)
    lam = np.empty(len(df))
    for j, band in enumerate(BANDS):
        lam[(df["size_tercile"] == band).values] = float(expit(p[5 + j]))
    return lam


def components(p: np.ndarray, df: pd.DataFrame, mode: str):
    z = expit(p[2] + p[3] * df["log_expo_used_sc"].values)
    lam = row_lambda(p, df, mode)
    f = ewma(df, lam)
    mu0 = np.exp(p[0] + p[1] * df["log_expo_sc"].values)
    rate = (1.0 - z) * mu0 + z * f
    return z, mu0, f, lam, rate


def nll(p: np.ndarray, df: pd.DataFrame, mode: str, wt: np.ndarray) -> float:
    _, _, _, _, rate = components(p, df, mode)
    mu = np.maximum(rate, 1e-8)
    shape = np.exp(p[4])
    ll = gamma_dist.logpdf(df["lr_rel"].values, a=shape, scale=mu / shape)
    return float(-np.sum(ll * wt))


def multi_optim(obj, x0, bounds, n_starts=5, seed=48):
    rng = np.random.default_rng(seed)
    lo = np.array([b[0] for b in bounds], dtype=float)
    hi = np.array([b[1] for b in bounds], dtype=float)
    candidates = [np.asarray(x0, dtype=float)]
    for _ in range(n_starts - 1):
        candidates.append(lo + rng.uniform(size=len(lo)) * (hi - lo))
    best = None
    for x in candidates:
        res = minimize(obj, x, method="L-BFGS-B", bounds=bounds, options={"maxiter": 2000})
        if best is None or res.fun < best.fun:
            best = res
    return best


def weights(df: pd.DataFrame, train: pd.DataFrame, omega: float) -> np.ndarray:
    return df["expo"].values ** omega / float(np.mean(train["expo"].values ** omega))


def wols_slope(x, y, w) -> float:
    sw = w.sum()
    mx = (w * x).sum() / sw
    my = (w * y).sum() / sw
    return float((w * (x - mx) * (y - my)).sum() / (w * (x - mx) ** 2).sum())


def main() -> None:
    if not EXTRACT.exists():
        raise SystemExit(
            f"runtime extract missing at {EXTRACT}; run "
            "`uv run validation/scripts/logistic_credibility_comauto.py --skip-reference` first"
        )
    sha = hashlib.sha256(EXTRACT.read_bytes()).hexdigest()
    if sha != EXTRACT_SHA256:
        raise SystemExit(f"extract sha256 {sha} differs from the pinned {EXTRACT_SHA256}")
    panel = build_panel(pd.read_csv(EXTRACT))
    train = panel[panel["AccidentYear"].isin(TRAIN_YEARS)].reset_index(drop=True)
    test = panel[panel["AccidentYear"].isin(TEST_YEARS)].reset_index(drop=True)
    assert len(train) == 480 and len(test) == 192
    stats = panel.attrs["stats"]

    rows: list[tuple[str, str, str, float, float, float]] = []

    def add(case, quantity, arg, value, abs_tol, rel_tol):
        rows.append((case, quantity, arg, float(value), abs_tol, rel_tol))

    row_dump = []

    specs = [
        ("scalar", "scalar", 1.0, [(-6, 6)], [0.0]),
        ("continuous", "continuous", 1.0, [(-6, 6), (-5, 5)], [0.0, 0.0]),
        ("tercile_w1", "tercile", 1.0, [(-6, 6)] * 3, [0.0] * 3),
        ("tercile_w057", "tercile", 0.57, [(-6, 6)] * 3, [0.0] * 3),
        ("tercile_w0", "tercile", 0.0, [(-6, 6)] * 3, [0.0] * 3),
    ]
    fits = {}
    for case, mode, omega, dbounds, dx0 in specs:
        wt = weights(train, train, omega)
        bounds = BASE_BOUNDS + dbounds
        x0 = np.array(BASE_X0 + dx0)
        res = multi_optim(lambda p, m=mode, w=wt: nll(p, train, m, w), x0, bounds)
        p = res.x
        fits[case] = (mode, omega, p, res.fun)
        for j, v in enumerate(p):
            add(case, "par", str(j), v, 0.0, 0.0)
        add(case, "nll", "train", res.fun, 0.0, 0.0)

        z_tr, _, _, _, r_tr = components(p, train, mode)
        _, _, _, _, r_te = components(p, test, mode)
        pred_abs = r_te * test["mu_t"].values
        act_abs = test["lr"].values
        add(case, "wmse_abs", "test", np.average((pred_abs - act_abs) ** 2, weights=test["expo"].values), 1e-12, 1e-9)
        add(case, "wmse_rel", "test", np.average((r_te - test["lr_rel"].values) ** 2, weights=test["expo"].values), 1e-12, 1e-9)
        for band in BANDS:
            m_tr = (train["size_tercile"] == band).values
            m_te = (test["size_tercile"] == band).values
            add(case, "mean_z_train", band, z_tr[m_tr].mean(), 1e-12, 1e-9)
            add(case, "mean_rate_test", band, np.average(r_te[m_te], weights=test["expo"].values[m_te]), 1e-12, 1e-9)
            add(case, "slope_abs_train", band,
                wols_slope(r_tr[m_tr] * train["mu_t"].values[m_tr], train["lr"].values[m_tr], train["expo"].values[m_tr]),
                1e-12, 1e-9)
            add(case, "slope_rel_train", band,
                wols_slope(r_tr[m_tr], train["lr_rel"].values[m_tr], train["expo"].values[m_tr]), 1e-12, 1e-9)
        for split, d, r in (("train", train, r_tr), ("test", test, r_te)):
            for i in range(len(d)):
                row_dump.append((case, split, int(d["GRCODE"][i]), int(d["AccidentYear"][i]), float(r[i])))

    # Restricted tercile fit (omega = 1): b_Z fixed at the training sd of
    # log E~, the raw B-S slope of 1.
    mode, omega, p_full, nll_full = fits["tercile_w1"]
    bz_fixed = stats["log_used_sd"]
    wt = weights(train, train, 1.0)
    free_idx = [0, 1, 2, 4, 5, 6, 7]
    bounds_r = [(BASE_BOUNDS + [(-6, 6)] * 3)[j] for j in free_idx]
    x0_r = np.array([0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0])

    def expand(q):
        p = np.empty(8)
        p[free_idx] = q
        p[3] = bz_fixed
        return p

    res_r = multi_optim(lambda q: nll(expand(q), train, "tercile", wt), x0_r, bounds_r)
    add("tercile_w1_bs_slope", "nll", "train", res_r.fun, 0.0, 0.0)
    add("tercile_w1_bs_slope", "b_z_fixed", "train", bz_fixed, 1e-12, 1e-11)
    add("tercile_w1_bs_slope", "lr_statistic", "train", 2.0 * (res_r.fun - nll_full), 0.0, 0.0)

    # Table 10 at the paper's printed (Bayesian posterior mean) parameters.
    p10 = np.array([-0.222, 0.127, 0.561, 0.058, 0.0, np.log(0.6 / 0.4), np.log(0.84 / 0.16), np.log(0.13 / 0.87)])
    z, mu0, f, lam, r = components(p10, test, "tercile")
    for nep, label in ((933.0, "MWFB"), (50347.0, "HN")):
        m = ((test["AccidentYear"] == 2007) & (test["expo"] == nep)).values
        assert m.sum() == 1, label
        i = int(np.flatnonzero(m)[0])
        mu_t = float(test["mu_t"][i])
        row_dump.append(("table10_" + label, "z", 0, 2007, float(z[i])))
        row_dump.append(("table10_" + label, "complement_abs", 0, 2007, float(mu0[i] * mu_t)))
        row_dump.append(("table10_" + label, "experience_abs", 0, 2007, float(f[i] * mu_t)))
        row_dump.append(("table10_" + label, "rate_abs", 0, 2007, float(r[i] * mu_t)))
        row_dump.append(("table10_" + label, "actual_abs", 0, 2007, float(test["lr"][i])))

    for key, value in stats.items():
        add("panel", key, "train", value, 1e-12, 1e-11)

    versions = f"numpy {version('numpy')}, pandas {version('pandas')}, scipy {version('scipy')}"
    REF_OUT.parent.mkdir(parents=True, exist_ok=True)
    with REF_OUT.open("w", newline="", encoding="utf-8") as fh:
        fh.write(
            "# Generated by validation/scripts/logistic_credibility_fit_comauto.py "
            f"with {versions}, from the runtime extract sha256 {EXTRACT_SHA256}.\n"
        )
        fh.write(
            "# Port of the companion code's maximum-likelihood fits (Morris 2026, jakem87/logistic-credibility, MIT); "
            "parameters, objectives and size-band aggregates only. abs_tol = rel_tol = 0 marks an optimiser output "
            "that the test compares with its own tolerance.\n"
        )
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["case", "quantity", "arg", "expected", "abs_tol", "rel_tol", "source"])
        for case, quantity, arg, value, abs_tol, rel_tol in rows:
            w.writerow([case, quantity, arg, repr(value), abs_tol, rel_tol, f"companion-code port ({versions})"])
    with ROWS_OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["case", "split", "company_code", "accident_year", "value"])
        for rec in row_dump:
            w.writerow([rec[0], rec[1], rec[2], rec[3], repr(rec[4])])

    for case, (mode, omega, p, fun) in fits.items():
        print(f"{case}: nll={fun:.6f} par={np.round(p, 4).tolist()}")
    for case, quantity, arg, value, *_ in rows:
        if quantity in ("wmse_abs", "mean_z_train", "slope_abs_train", "slope_rel_train", "lr_statistic"):
            print(f"  {case} {quantity} {arg}: {value:.6g}")
    print(f"wrote {REF_OUT} and {ROWS_OUT}")


if __name__ == "__main__":
    main()

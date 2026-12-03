# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "numpy",
#     "scipy",
# ]
# [tool.uv]
# exclude-newer = "2026-11-30T00:00:00Z"
# ///
"""Regenerate validation/reference/logistic_credibility_reference.csv.

    uv run validation/scripts/logistic_credibility_reference.py

An independent NumPy/SciPy implementation of the panel construction,
training-only standardisation, time-aligned lags (with missing periods,
explicit zero-loss years, one-lag observations and zero exposure),
unseen-account scoring, calendar-period normalisation, weighted MSE on ratio
and log scales, banded calibration slope, tie-grouped normalised Gini and
pre-modelling signal check of `prospicio_glm::logistic_credibility` (issue
#1233).

This synthetic reference requires no external dataset and runs in CI on every
pull request. Tolerances are `abs_tol = 1e-12`, `rel_tol = 1e-11` (IEEE-754
double-precision arithmetic agreement across independent implementations).
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

SOURCE = "numpy/scipy independent reference (synthetic panel)"
OUT = Path(__file__).resolve().parent.parent / "reference" / "logistic_credibility_reference.csv"

# Deterministic synthetic panel covering:
# - 6 accounts (A..F) spanning different exposure sizes (2 per tercile)
# - Periods 2000..2004, with explicit training mask on 2001..2003 and test on 2004
# - Account A has a missing period (2002 absent) and an explicit zero-loss year (2001)
# - Account B has a zero-exposure year (2000, exposure=0, loss=0) so 2001 has zero lookback
# - Account C enters in 2002 so 2003 is a one-lag training observation
# - Accounts D, E, F have complete 5-year histories
SYNTHETIC_ROWS = [
    # (account, period, exposure, amount, is_train)
    ("A", 2000, 100.0, 80.0, False),
    ("A", 2001, 120.0, 0.0, True),     # explicit zero-loss year (1 lag: 2000)
    # ("A", 2002) intentionally MISSING
    ("A", 2003, 140.0, 98.0, True),    # lag 1 missing, lag 2 zero-loss, lag 3=2000
    ("A", 2004, 150.0, 105.0, False),  # test row
    ("B", 2000, 0.0, 0.0, False),      # zero-exposure history row
    ("B", 2001, 200.0, 120.0, True),   # lookback exposure = 0 (lag 1 has E=0)
    ("B", 2002, 220.0, 154.0, True),   # 1 positive-exposure lag (2001)
    ("B", 2003, 240.0, 168.0, True),
    ("B", 2004, 250.0, 187.5, False),
    ("C", 2002, 500.0, 325.0, False),  # entry year, not in train
    ("C", 2003, 550.0, 385.0, True),   # one-lag training observation
    ("C", 2004, 600.0, 468.0, False),
    ("D", 2000, 900.0, 630.0, False),
    ("D", 2001, 950.0, 712.5, True),
    ("D", 2002, 1000.0, 700.0, True),
    ("D", 2003, 1050.0, 840.0, True),
    ("D", 2004, 1100.0, 825.0, False),
    ("E", 2000, 2500.0, 1500.0, False),
    ("E", 2001, 2600.0, 1690.0, True),
    ("E", 2002, 2700.0, 1755.0, True),
    ("E", 2003, 2800.0, 1960.0, True),
    ("E", 2004, 2900.0, 2030.0, False),
    ("F", 2000, 6000.0, 4800.0, False),
    ("F", 2001, 6200.0, 5270.0, True),
    ("F", 2002, 6400.0, 5120.0, True),
    ("F", 2003, 6600.0, 5610.0, True),
    ("F", 2004, 6800.0, 5440.0, False),
]

# Unseen account scored against frozen training standardization
UNSEEN_ROWS = [
    ("Z_NEW", 2003, 800.0, 560.0),
    ("Z_NEW", 2004, 820.0, 615.0),
]

MAX_LAGS = 4


def wols(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[float, float, float]:
    sw = float(np.sum(w))
    mx = float(np.sum(w * x) / sw)
    my = float(np.sum(w * y) / sw)
    dx = x - mx
    dy = y - my
    sxx = float(np.sum(w * dx * dx))
    syy = float(np.sum(w * dy * dy))
    sxy = float(np.sum(w * dx * dy))
    slope = sxy / sxx
    intercept = my - slope * mx
    yhat = intercept + slope * x
    sse = float(np.sum(w * (y - yhat) ** 2))
    r2 = 1.0 - sse / syy if syy > 0.0 else float("nan")
    return slope, intercept, r2


def tie_grouped_gini(y_total: np.ndarray, pred: np.ndarray, expo: np.ndarray) -> float:
    order = np.argsort(pred, kind="mergesort")
    p = pred[order]
    e = expo[order]
    y = y_total[order]
    tot_e = float(e.sum())
    tot_y = float(y.sum())
    area = 0.0
    ce = 0.0
    cy = 0.0
    i = 0
    n = len(p)
    while i < n:
        j = i + 1
        while j < n and p[j] == p[i]:
            j += 1
        de = float(e[i:j].sum())
        dy = float(y[i:j].sum())
        x0, y0 = ce / tot_e, cy / tot_y
        ce += de
        cy += dy
        x1, y1 = ce / tot_e, cy / tot_y
        area += 0.5 * (x1 - x0) * (y0 + y1)
        i = j
    return 1.0 - 2.0 * area


def norm_gini(actual_rate: np.ndarray, pred_rate: np.ndarray, expo: np.ndarray) -> float:
    y_tot = actual_rate * expo
    return tie_grouped_gini(y_tot, pred_rate, expo) / tie_grouped_gini(y_tot, actual_rate, expo)


def build_panel_py(rows, max_lags: int, cal_norm: bool):
    n = len(rows)
    accounts = [r[0] for r in rows]
    periods = [r[1] for r in rows]
    expo = np.array([r[2] for r in rows], dtype=float)
    loss = np.array([r[3] for r in rows], dtype=float)
    is_train = np.array([r[4] for r in rows], dtype=bool)
    ratio = np.where(expo > 0.0, loss / np.where(expo > 0.0, expo, 1.0), np.nan)

    period_means = {}
    if cal_norm:
        for p in sorted(set(periods)):
            m = np.array([t == p and e > 0.0 for t, e in zip(periods, expo)])
            period_means[p] = float(loss[m].sum() / expo[m].sum())
        row_mu = np.array([period_means[p] for p in periods], dtype=float)
    else:
        row_mu = np.ones(n, dtype=float)
    resp = np.where(np.isfinite(ratio), ratio / row_mu, np.nan)

    lookup = {(a, t): i for i, (a, t) in enumerate(zip(accounts, periods))}
    lookback = np.zeros(n)
    lag_count = np.zeros(n, dtype=int)
    past_avg = np.full(n, np.nan)
    cv = np.full(n, np.nan)
    ewma_half = np.full(n, np.nan)

    for i in range(n):
        a, t = accounts[i], periods[i]
        e_sum = 0.0
        r_num = 0.0
        ew_num = 0.0
        ew_den = 0.0
        hist_r = []
        cnt = 0
        for k in range(1, max_lags + 1):
            j = lookup.get((a, t - k))
            if j is not None and expo[j] > 0.0:
                e_sum += expo[j]
                r_num += expo[j] * resp[j]
                wt = (0.5 ** (k - 1)) * expo[j]
                ew_num += wt * resp[j]
                ew_den += wt
                cnt += 1
                if np.isfinite(ratio[j]):
                    hist_r.append(ratio[j])
        lookback[i] = e_sum
        lag_count[i] = cnt
        if e_sum > 0.0:
            past_avg[i] = r_num / e_sum
        if ew_den > 0.0:
            ewma_half[i] = ew_num / ew_den
        if len(hist_r) >= 2 and float(np.mean(hist_r)) > 0.0:
            cv[i] = float(np.std(hist_r, ddof=1) / np.mean(hist_r))

    # Training-only stats
    tr_log_e = np.log(expo[is_train & (expo > 0.0)])
    tr_log_lb = np.log(lookback[is_train & (lookback > 0.0)])
    tr_cv = cv[is_train & np.isfinite(cv)]
    expo_mean = float(expo[is_train].mean())

    acct_means = {}
    for a in sorted(set(accounts[i] for i in range(n) if is_train[i])):
        vals = [expo[i] for i in range(n) if is_train[i] and accounts[i] == a]
        acct_means[a] = float(np.mean(vals))
    pos_acct_means = sorted(v for v in acct_means.values() if v > 0.0)
    breaks = np.quantile(pos_acct_means, [1.0 / 3.0, 2.0 / 3.0])
    log_ame_mean = float(np.mean(np.log(pos_acct_means)))
    log_ame_sd = float(np.std(np.log(pos_acct_means), ddof=1))

    def band_name(v: float) -> str:
        if v <= breaks[0]:
            return "Small"
        if v <= breaks[1]:
            return "Mid"
        return "Large"

    bands = [band_name(acct_means[a]) for a in accounts]
    return {
        "expo": expo,
        "ratio": ratio,
        "resp": resp,
        "period_means": period_means,
        "lookback": lookback,
        "lag_count": lag_count,
        "past_avg": past_avg,
        "cv": cv,
        "ewma_half": ewma_half,
        "is_train": is_train,
        "bands": bands,
        "log_e_mean": float(tr_log_e.mean()),
        "log_e_sd": float(tr_log_e.std(ddof=1)),
        "log_lb_mean": float(tr_log_lb.mean()),
        "log_lb_sd": float(tr_log_lb.std(ddof=1)),
        "cv_mean": float(tr_cv.mean()),
        "cv_sd": float(tr_cv.std(ddof=1)),
        "expo_mean": expo_mean,
        "log_ame_mean": log_ame_mean,
        "log_ame_sd": log_ame_sd,
        "breaks": breaks,
    }


def main() -> None:
    out_rows = []

    def add(case: str, quantity: str, arg: str, expected: float) -> None:
        out_rows.append(
            {
                "case": case,
                "quantity": quantity,
                "arg": arg,
                "expected": f"{expected:.15g}",
                "abs_tol": "1e-12",
                "rel_tol": "1e-11",
                "source": SOURCE,
            }
        )

    raw = build_panel_py(SYNTHETIC_ROWS, MAX_LAGS, cal_norm=False)
    cal = build_panel_py(SYNTHETIC_ROWS, MAX_LAGS, cal_norm=True)

    # Panel lag & standardization checks (unnormalised)
    # Row 2 is (A, 2003): lag 1 missing, lag 2 explicit zero, lag 3 = 2000 (0.8)
    add("synthetic_raw", "lookback_exposure", "A:2003", raw["lookback"][2])
    add("synthetic_raw", "past_average", "A:2003", raw["past_avg"][2])
    add("synthetic_raw", "ewma_0.5", "A:2003", raw["ewma_half"][2])
    add("synthetic_raw", "cv", "A:2003", raw["cv"][2])
    # Row 10 is (C, 2003): one-lag training observation
    add("synthetic_raw", "lookback_exposure", "C:2003", raw["lookback"][10])
    add("synthetic_raw", "past_average", "C:2003", raw["past_avg"][10])
    # Training-only standardization & terciles
    add("synthetic_raw", "std_log_exposure_mean", "train", raw["log_e_mean"])
    add("synthetic_raw", "std_log_exposure_sd", "train", raw["log_e_sd"])
    add("synthetic_raw", "std_log_lookback_mean", "train", raw["log_lb_mean"])
    add("synthetic_raw", "std_log_lookback_sd", "train", raw["log_lb_sd"])
    add("synthetic_raw", "std_cv_mean", "train", raw["cv_mean"])
    add("synthetic_raw", "std_cv_sd", "train", raw["cv_sd"])
    add("synthetic_raw", "std_exposure_mean", "train", raw["expo_mean"])
    add("synthetic_raw", "tercile_break", "0", float(raw["breaks"][0]))
    add("synthetic_raw", "tercile_break", "1", float(raw["breaks"][1]))
    # Unseen account Z_NEW (2003: E=800, loss=560; 2004: E=820, loss=615)
    # As-of mean exposure: 800 at 2003 (no future leakage), (800 + 820)/2 at 2004.
    z_mean_e_2003 = 800.0
    z_mean_e_2004 = 0.5 * (800.0 + 820.0)
    add(
        "synthetic_raw",
        "unseen_log_exposure_std",
        "Z_NEW:2004",
        (math.log(820.0) - raw["log_e_mean"]) / raw["log_e_sd"],
    )
    add(
        "synthetic_raw",
        "unseen_log_lookback_std",
        "Z_NEW:2004",
        (math.log(800.0) - raw["log_lb_mean"]) / raw["log_lb_sd"],
    )
    add(
        "synthetic_raw",
        "unseen_log_ame_std",
        "Z_NEW:2003",
        (math.log(z_mean_e_2003) - raw["log_ame_mean"]) / raw["log_ame_sd"],
    )
    add(
        "synthetic_raw",
        "unseen_log_ame_std",
        "Z_NEW:2004",
        (math.log(z_mean_e_2004) - raw["log_ame_mean"]) / raw["log_ame_sd"],
    )

    # Calendar-normalized checks
    for yr in (2000, 2001, 2002, 2003, 2004):
        add("synthetic_cal", "period_mean", str(yr), cal["period_means"][yr])
    add("synthetic_cal", "response", "A:2003", cal["resp"][2])
    add("synthetic_cal", "past_average", "A:2003", cal["past_avg"][2])
    add("synthetic_cal", "ewma_0.5", "A:2003", cal["ewma_half"][2])

    # Signal check on training rows (raw and calendar-normalized)
    for label, p in (("synthetic_raw", raw), ("synthetic_cal", cal)):
        mask = p["is_train"] & (p["expo"] > 0.0) & (p["lookback"] > 0.0) & np.isfinite(p["past_avg"])
        slope, intercept, r2 = wols(p["past_avg"][mask], p["resp"][mask], p["expo"][mask])
        add(label, "signal_slope", "overall", slope)
        add(label, "signal_intercept", "overall", intercept)
        add(label, "signal_r2", "overall", r2)
        for b in ("Small", "Mid", "Large"):
            bm = mask & np.array([x == b for x in p["bands"]])
            bs, bi, br2 = wols(p["past_avg"][bm], p["resp"][bm], p["expo"][bm])
            add(label, "signal_slope", b, bs)
            add(label, "signal_r2", b, br2)

    # Held-out scoring on 2004 test rows using flat past_raw_average as prediction
    test_idx = [i for i, r in enumerate(SYNTHETIC_ROWS) if r[1] == 2004]
    y_test = raw["ratio"][test_idx]
    p_test = raw["past_avg"][test_idx]
    e_test = raw["expo"][test_idx]
    b_test = [raw["bands"][i] for i in test_idx]
    wmse_ratio = float(np.average((p_test - y_test) ** 2, weights=e_test))
    wmse_log = float(np.average((np.log(p_test) - np.log(y_test)) ** 2, weights=e_test))
    ng = norm_gini(y_test, p_test, e_test)
    cs, ci, cr2 = wols(p_test, y_test, e_test)
    add("synthetic_score", "wmse_ratio", "overall", wmse_ratio)
    add("synthetic_score", "wmse_log", "overall", wmse_log)
    add("synthetic_score", "normalized_gini", "overall", ng)
    add("synthetic_score", "calibration_slope", "overall", cs)
    add("synthetic_score", "calibration_intercept", "overall", ci)
    add("synthetic_score", "calibration_r2", "overall", cr2)
    for b in ("Small", "Mid", "Large"):
        bm = np.array([x == b for x in b_test])
        bs, _, _ = wols(p_test[bm], y_test[bm], e_test[bm])
        add("synthetic_score", "calibration_slope", b, bs)
        add(
            "synthetic_score",
            "wmse_ratio",
            b,
            float(np.average((p_test[bm] - y_test[bm]) ** 2, weights=e_test[bm])),
        )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        f.write(
            f"# Generated by validation/scripts/logistic_credibility_reference.py with numpy {np.__version__}.\n"
        )
        f.write(
            "# Independent NumPy/SciPy reference for ExperiencePanel, weighted_mse, calibration_slope, normalized_gini and signal_check (issue #1233).\n"
        )
        writer = csv.DictWriter(
            f,
            fieldnames=["case", "quantity", "arg", "expected", "abs_tol", "rel_tol", "source"],
        )
        writer.writeheader()
        writer.writerows(out_rows)
    print(f"Wrote {len(out_rows)} cases to {OUT}")


if __name__ == "__main__":
    main()

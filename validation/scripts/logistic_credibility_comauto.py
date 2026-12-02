# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "cas-schedule-p==2026.6.13",
#     "numpy",
#     "pandas",
#     "pyarrow",
# ]
# [tool.uv]
# exclude-newer = "2026-11-30T00:00:00Z"
# ///
"""Extract Morris (2026) Commercial Auto panel at run time and regenerate
validation/reference/logistic_credibility_comauto.csv.

    uv run validation/scripts/logistic_credibility_comauto.py

Why the raw extract is written under `target/` (gitignored) and NOT committed:
CAS Schedule P 1998-2007 was compiled for the Casualty Actuarial Society by S&P
Global Market Intelligence (`https://www.casact.org/publications-research/research/research-resources/loss-reserving-data-pulled-naic-schedule-p`).
The CAS Terms of Use (`https://www.casact.org/terms-use`, Section 3) permit
personal, noncommercial research use and prohibit reproducing or distributing
website materials without prior written permission; `cas-schedule-p==2026.6.13`
likewise notes that its MPL-2.0 license covers code only and not the underlying
CAS/NAIC Schedule P data. Therefore:

1. The 960-row insurer-level extract (`target/logistic_credibility/comauto_98_07_ult.csv`)
   is generated at run time into a gitignored path under `target/` (the
   runtime-package fallback allowed by issue #1233, matching
   `validation/scripts/calibration_panel.py`), never committed to git.
2. Only derived aggregate/model summary metrics (no raw insurer records) are
   committed to `validation/reference/logistic_credibility_comauto.csv`,
   registered in `validation/reference/MANIFEST.toml`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from importlib.metadata import version
from pathlib import Path

import cas_schedule_p as csp
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXTRACT = ROOT / "target" / "logistic_credibility" / "comauto_98_07_ult.csv"
REF_OUT = ROOT / "validation" / "reference" / "logistic_credibility_comauto.csv"

TRAIN_YEARS = set(range(2001, 2006))
TEST_YEARS = set(range(2006, 2008))
W_MAX = 7
MIN_NEP = 100.0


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
    r2 = 1.0 - sse / syy
    return slope, intercept, r2


def fit_morris_bs(df_train: pd.DataFrame) -> tuple[float, float, dict[int, tuple[float, float]]]:
    """Morris (2026) frozen grand-mean B-S standard comparator (03_models_ca.R / credibility.py)."""
    co_stats: dict[int, tuple[float, float]] = {}
    s2_num = 0.0
    s2_den = 0.0
    for code, g in df_train.groupby("company_code"):
        w = g["earned_prem_net"].values.astype(float)
        f = g["lr_rel"].values.astype(float)
        w_i = float(w.sum())
        f_i = float(np.sum(w * f) / w_i)
        co_stats[int(code)] = (w_i, f_i)
        s2_num += float(np.sum(w * (f - f_i) ** 2))
        s2_den += len(g) - 1
    sigma2 = s2_num / s2_den
    w_arr = np.array([v[0] for v in co_stats.values()])
    f_arr = np.array([v[1] for v in co_stats.values()])
    w_tot = float(w_arr.sum())
    n_i = len(co_stats)
    f_bar_rel = float(np.sum(w_arr * f_arr) / w_tot)
    c_w = w_tot - float(np.sum(w_arr ** 2)) / w_tot
    ss_b = float(np.sum(w_arr * (f_arr - f_bar_rel) ** 2))
    var_b = max((ss_b - (n_i - 1) * sigma2) / c_w, 1e-8)
    k_hat = sigma2 / var_b
    return k_hat, f_bar_rel, co_stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Commercial Auto runtime extract and summary reference.")
    parser.add_argument("--extract-out", type=Path, default=DEFAULT_EXTRACT)
    parser.add_argument("--skip-reference", action="store_true", help="Write only the runtime extract under target/.")
    args = parser.parse_args()

    tbl = csp.read("mart_reserving_model_training").to_pandas()
    ca = tbl[
        (tbl["line_of_business"] == "commercial_auto")
        & (tbl["accident_year"].between(1998, 2007))
        & (tbl["development_age"] == 10)
    ].copy()

    ca["company_code"] = ca["company_code"].astype(int)
    ca["accident_year"] = ca["accident_year"].astype(int)
    ca["earned_prem_net"] = ca["earned_prem_net"].astype(float)
    ca["incurred_loss"] = ca["incurred_loss"].astype(float)
    ca["lr"] = ca["incurred_loss"] / ca["earned_prem_net"]
    ca = ca[ca["earned_prem_net"] >= MIN_NEP].copy()

    # Exact Morris (2026) filter from R/01_data.R lines 58-67:
    # 10 complete years, no negative lr in any year, no lr <= 0 in 2001..2007.
    valid = []
    for code, g in ca.groupby("company_code"):
        if (
            len(g) == 10
            and not (g["lr"] < 0.0).any()
            and not ((g["lr"] <= 0.0) & (g["accident_year"].between(2001, 2007))).any()
        ):
            valid.append(code)
    df = (
        ca[ca["company_code"].isin(valid)][
            ["company_code", "accident_year", "earned_prem_net", "incurred_loss"]
        ]
        .sort_values(["company_code", "accident_year"])
        .reset_index(drop=True)
    )
    assert df["company_code"].nunique() == 96, f"expected 96 companies, got {df['company_code'].nunique()}"
    assert len(df) == 960, f"expected 960 rows, got {len(df)}"

    # Write runtime extract under gitignored target/
    args.extract_out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.extract_out, index=False, lineterminator="\n")
    extract_sha = hashlib.sha256(args.extract_out.read_bytes()).hexdigest()
    print(f"Wrote 96-company Commercial Auto extract ({len(df)} rows) to {args.extract_out}")
    print(f"  cas-schedule-p=={version('cas-schedule-p')} (publish {csp.PUBLISH_ID}), sha256={extract_sha}")

    if args.skip_reference:
        return

    # Independent panel construction & metrics computation
    df["lr"] = df["incurred_loss"] / df["earned_prem_net"]
    mu_by_yr = {
        int(yr): float(g["incurred_loss"].sum() / g["earned_prem_net"].sum())
        for yr, g in df.groupby("accident_year")
    }
    df["mu_t"] = df["accident_year"].map(mu_by_yr)
    df["lr_rel"] = df["lr"] / df["mu_t"]
    df["is_train"] = df["accident_year"].isin(TRAIN_YEARS)
    df["is_test"] = df["accident_year"].isin(TEST_YEARS)

    lookup = {
        (int(r.company_code), int(r.accident_year)): idx
        for idx, r in df.iterrows()
    }
    lookback = np.zeros(len(df))
    past_avg = np.full(len(df), np.nan)
    lr_lag1 = np.full(len(df), np.nan)
    cv_vals = np.full(len(df), np.nan)
    for i, r in df.iterrows():
        c, y = int(r.company_code), int(r.accident_year)
        es = 0.0
        num = 0.0
        hist = []
        for k in range(1, W_MAX + 1):
            j = lookup.get((c, y - k))
            if j is not None:
                ej = float(df.at[j, "earned_prem_net"])
                es += ej
                num += ej * float(df.at[j, "lr_rel"])
                hist.append(float(df.at[j, "lr"]))
                if k == 1:
                    lr_lag1[i] = float(df.at[j, "lr"])
        lookback[i] = es
        if es > 0.0:
            past_avg[i] = num / es
        if len(hist) >= 2:
            cv_vals[i] = float(np.std(hist, ddof=1) / np.mean(hist))
    df["lookback_exposure"] = lookback
    df["past_average"] = past_avg
    df["lr_lag1"] = lr_lag1
    df["cv"] = cv_vals

    df_train = df[df["is_train"]].copy()
    df_test = df[df["is_test"]].copy()

    co_mean_expo = df_train.groupby("company_code")["earned_prem_net"].mean()
    breaks = np.quantile(co_mean_expo.values, [1.0 / 3.0, 2.0 / 3.0])

    def band_of(code: int) -> str:
        v = float(co_mean_expo.loc[code])
        if v <= breaks[0]:
            return "Small"
        if v <= breaks[1]:
            return "Mid"
        return "Large"

    df_train["band"] = [band_of(int(c)) for c in df_train["company_code"]]
    df_test["band"] = [band_of(int(c)) for c in df_test["company_code"]]

    source = f"cas-schedule-p {version('cas-schedule-p')} ({csp.PUBLISH_ID}), numpy {np.__version__}"
    rows = []

    def add(case: str, quantity: str, arg: str, expected: float) -> None:
        rows.append(
            {
                "case": case,
                "quantity": quantity,
                "arg": arg,
                "expected": f"{expected:.15g}",
                "abs_tol": "1e-11",
                "rel_tol": "1e-10",
                "source": source,
            }
        )

    # Panel structure & standardization checks
    add("panel", "n_companies", "all", float(df["company_code"].nunique()))
    add("panel", "n_rows", "all", float(len(df)))
    add("panel", "n_train", "2001_2005", float(len(df_train)))
    add("panel", "n_test", "2006_2007", float(len(df_test)))
    add("panel", "tercile_break", "0", float(breaks[0]))
    add("panel", "tercile_break", "1", float(breaks[1]))
    add("panel", "std_log_exposure_mean", "train", float(np.log(df_train["earned_prem_net"]).mean()))
    add("panel", "std_log_exposure_sd", "train", float(np.log(df_train["earned_prem_net"]).std(ddof=1)))
    add("panel", "std_log_lookback_mean", "train", float(np.log(df_train["lookback_exposure"]).mean()))
    add("panel", "std_log_lookback_sd", "train", float(np.log(df_train["lookback_exposure"]).std(ddof=1)))
    add("panel", "std_cv_mean", "train", float(df_train["cv"].mean()))
    add("panel", "std_cv_sd", "train", float(df_train["cv"].std(ddof=1)))
    add("panel", "std_exposure_mean", "train", float(df_train["earned_prem_net"].mean()))
    add("panel", "std_log_ame_mean", "train", float(np.log(co_mean_expo.values).mean()))
    add("panel", "std_log_ame_sd", "train", float(np.log(co_mean_expo.values).std(ddof=1)))
    add("panel", "lookback_exposure_sum", "train", float(df_train["lookback_exposure"].sum()))
    add("panel", "lookback_exposure_sum", "test", float(df_test["lookback_exposure"].sum()))
    add("panel", "past_average_mean", "train", float(df_train["past_average"].mean()))
    add("panel", "past_average_mean", "test", float(df_test["past_average"].mean()))

    # B-S standard (Morris frozen grand-mean comparator) overall and by tercile
    k_pooled, f_bar_rel, co_stats = fit_morris_bs(df_train)
    add("bs_standard", "k_hat", "overall", k_pooled)
    add("bs_standard", "f_bar_rel", "overall", f_bar_rel)
    for b in ("Small", "Mid", "Large"):
        kb, _, _ = fit_morris_bs(df_train[df_train["band"] == b])
        add("bs_standard", "k_hat", b, kb)

    # Held-out AY 2006-2007 predictions on absolute scale
    act_abs = df_test["lr"].values
    expo_test = df_test["earned_prem_net"].values
    mu_test = df_test["mu_t"].values
    pred_market = mu_test.copy()
    pred_last_year = df_test["lr_lag1"].values.copy()
    pred_bs = np.array(
        [
            ((1.0 - w_i / (w_i + k_pooled)) * f_bar_rel + (w_i / (w_i + k_pooled)) * f_i) * mu
            for (w_i, f_i), mu in zip(
                (co_stats[int(c)] for c in df_test["company_code"]),
                mu_test,
            )
        ]
    )

    for name, pred in (
        ("market_mean", pred_market),
        ("last_year", pred_last_year),
        ("bs_standard", pred_bs),
    ):
        wmse = float(np.average((pred - act_abs) ** 2, weights=expo_test))
        log_wmse = float(np.average((np.log(pred) - np.log(act_abs)) ** 2, weights=expo_test))
        ng = norm_gini(act_abs, pred, expo_test)
        slope, _, _ = wols(pred, act_abs, expo_test)
        add(name, "wmse_ratio", "overall", wmse)
        add(name, "wmse_log", "overall", log_wmse)
        add(name, "normalized_gini", "overall", ng)
        add(name, "calibration_slope", "overall", slope)

    # B-S standard by tercile
    for b in ("Small", "Mid", "Large"):
        m = (df_test["band"] == b).values
        add("bs_standard", "wmse_ratio", b, float(np.average((pred_bs[m] - act_abs[m]) ** 2, weights=expo_test[m])))
        add("bs_standard", "normalized_gini", b, norm_gini(act_abs[m], pred_bs[m], expo_test[m]))
        bs_s, _, _ = wols(pred_bs[m], act_abs[m], expo_test[m])
        add("bs_standard", "calibration_slope", b, bs_s)

    # Signal check on training rows (AY 2001-2005)
    sig_s, sig_i, sig_r2 = wols(
        df_train["past_average"].values,
        df_train["lr_rel"].values,
        df_train["earned_prem_net"].values,
    )
    add("signal_check", "slope", "overall", sig_s)
    add("signal_check", "intercept", "overall", sig_i)
    add("signal_check", "r2", "overall", sig_r2)
    for b in ("Small", "Mid", "Large"):
        sub = df_train[df_train["band"] == b]
        s, _, r2 = wols(
            sub["past_average"].values,
            sub["lr_rel"].values,
            sub["earned_prem_net"].values,
        )
        add("signal_check", "slope", b, s)
        add("signal_check", "r2", b, r2)

    REF_OUT.parent.mkdir(parents=True, exist_ok=True)
    with REF_OUT.open("w", newline="", encoding="utf-8") as f:
        f.write(
            f"# Generated by validation/scripts/logistic_credibility_comauto.py with cas-schedule-p {version('cas-schedule-p')} (publish {csp.PUBLISH_ID}), numpy {np.__version__}, pandas {pd.__version__}.\n"
        )
        f.write(
            "# Derived aggregate summary metrics on Morris (2026) 96 Commercial Auto companies (AY 1998-2007, dev lag 10); raw insurer extract is runtime-only under target/ and not committed per CAS Terms of Use.\n"
        )
        writer = csv.DictWriter(
            f,
            fieldnames=["case", "quantity", "arg", "expected", "abs_tol", "rel_tol", "source"],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} Commercial Auto summary reference cases to {REF_OUT}")


if __name__ == "__main__":
    main()

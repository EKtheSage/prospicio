use std::collections::BTreeMap;
use std::path::Path;

use prospicio_glm::logistic_credibility::{
    CalendarNormalization, ExperienceInput, ExperiencePanel, ExperiencePanelOptions, MseScale,
    calibration_slope, score_predictions, signal_check, weighted_mse,
};
use prospicio_validation::{check, reference};

/// Synthetic panel matching `validation/scripts/logistic_credibility_reference.py`.
const SYNTHETIC_ROWS: &[(&str, i64, f64, f64, bool)] = &[
    ("A", 2000, 100.0, 80.0, false),
    ("A", 2001, 120.0, 0.0, true),
    // ("A", 2002) intentionally missing
    ("A", 2003, 140.0, 98.0, true),
    ("A", 2004, 150.0, 105.0, false),
    ("B", 2000, 0.0, 0.0, false),
    ("B", 2001, 200.0, 120.0, true),
    ("B", 2002, 220.0, 154.0, true),
    ("B", 2003, 240.0, 168.0, true),
    ("B", 2004, 250.0, 187.5, false),
    ("C", 2002, 500.0, 325.0, false),
    ("C", 2003, 550.0, 385.0, true),
    ("C", 2004, 600.0, 468.0, false),
    ("D", 2000, 900.0, 630.0, false),
    ("D", 2001, 950.0, 712.5, true),
    ("D", 2002, 1000.0, 700.0, true),
    ("D", 2003, 1050.0, 840.0, true),
    ("D", 2004, 1100.0, 825.0, false),
    ("E", 2000, 2500.0, 1500.0, false),
    ("E", 2001, 2600.0, 1690.0, true),
    ("E", 2002, 2700.0, 1755.0, true),
    ("E", 2003, 2800.0, 1960.0, true),
    ("E", 2004, 2900.0, 2030.0, false),
    ("F", 2000, 6000.0, 4800.0, false),
    ("F", 2001, 6200.0, 5270.0, true),
    ("F", 2002, 6400.0, 5120.0, true),
    ("F", 2003, 6600.0, 5610.0, true),
    ("F", 2004, 6800.0, 5440.0, false),
];

#[test]
fn logistic_credibility_matches_independent_python_reference() {
    let accounts: Vec<String> = SYNTHETIC_ROWS.iter().map(|r| r.0.to_string()).collect();
    let periods: Vec<i64> = SYNTHETIC_ROWS.iter().map(|r| r.1).collect();
    let exposure: Vec<f64> = SYNTHETIC_ROWS.iter().map(|r| r.2).collect();
    let amounts: Vec<f64> = SYNTHETIC_ROWS.iter().map(|r| r.3).collect();
    let is_train: Vec<bool> = SYNTHETIC_ROWS.iter().map(|r| r.4).collect();

    let raw = ExperiencePanel::new(
        &accounts,
        &periods,
        &exposure,
        &amounts,
        ExperienceInput::Amount,
        &is_train,
        ExperiencePanelOptions::new().max_lags(4),
    )
    .unwrap();
    let raw_ewma_half = raw.ewma_experience(0.5).unwrap();
    let raw_sig = signal_check(&raw, true).unwrap();

    let unseen = ExperiencePanel::from_standardization(
        &["Z_NEW".into(), "Z_NEW".into()],
        &[2003, 2004],
        &[800.0, 820.0],
        &[560.0, 615.0],
        ExperienceInput::Amount,
        ExperiencePanelOptions::new().max_lags(4),
        raw.standardization().clone(),
        None,
    )
    .unwrap();

    let cal = ExperiencePanel::new(
        &accounts,
        &periods,
        &exposure,
        &amounts,
        ExperienceInput::Amount,
        &is_train,
        ExperiencePanelOptions::new()
            .max_lags(4)
            .calendar_normalization(CalendarNormalization::Retrospective),
    )
    .unwrap();
    let cal_ewma_half = cal.ewma_experience(0.5).unwrap();
    let cal_sig = signal_check(&cal, true).unwrap();

    // Test rows (period 2004) scored using raw flat past_average as prediction.
    let test_idx: Vec<usize> = (0..raw.n_rows()).filter(|&i| periods[i] == 2004).collect();
    let acct_test: Vec<&str> = test_idx.iter().map(|&i| accounts[i].as_str()).collect();
    let y_test: Vec<f64> = test_idx.iter().map(|&i| raw.raw_ratios()[i]).collect();
    let p_test: Vec<f64> = test_idx.iter().map(|&i| raw.past_average()[i]).collect();
    let e_test: Vec<f64> = test_idx.iter().map(|&i| raw.exposure()[i]).collect();
    let b_test: Vec<&str> = test_idx
        .iter()
        .map(|&i| raw.exposure_band_labels()[i].as_str())
        .collect();

    let score_pt = score_predictions(
        &acct_test,
        &y_test,
        &p_test,
        &e_test,
        Some(&b_test),
        None,
        0,
        0.90,
        0,
    )
    .unwrap();
    let cal_rep = calibration_slope(&y_test, &p_test, &e_test, Some(&b_test)).unwrap();

    let row_of = |acct: &str, yr: i64| -> usize {
        (0..raw.n_rows())
            .find(|&i| accounts[i] == acct && periods[i] == yr)
            .unwrap()
    };

    let cases = reference("logistic_credibility_reference.csv");
    check(&cases, |c| {
        let case = c.get("case");
        let qty = c.get("quantity");
        let arg = c.get("arg");
        match (case, qty) {
            ("synthetic_raw", "lookback_exposure") => {
                let (a, y) = arg.split_once(':').unwrap();
                Some(raw.lookback_exposure()[row_of(a, y.parse().unwrap())])
            }
            ("synthetic_raw", "past_average") => {
                let (a, y) = arg.split_once(':').unwrap();
                Some(raw.past_average()[row_of(a, y.parse().unwrap())])
            }
            ("synthetic_raw", "ewma_0.5") => {
                let (a, y) = arg.split_once(':').unwrap();
                Some(raw_ewma_half[row_of(a, y.parse().unwrap())])
            }
            ("synthetic_raw", "cv") => {
                let (a, y) = arg.split_once(':').unwrap();
                Some(raw.cv()[row_of(a, y.parse().unwrap())])
            }
            ("synthetic_raw", "std_log_exposure_mean") => {
                Some(raw.standardization().log_exposure.mean)
            }
            ("synthetic_raw", "std_log_exposure_sd") => Some(raw.standardization().log_exposure.sd),
            ("synthetic_raw", "std_log_lookback_mean") => {
                Some(raw.standardization().log_lookback_exposure.mean)
            }
            ("synthetic_raw", "std_log_lookback_sd") => {
                Some(raw.standardization().log_lookback_exposure.sd)
            }
            ("synthetic_raw", "std_cv_mean") => Some(raw.standardization().cv.mean),
            ("synthetic_raw", "std_cv_sd") => Some(raw.standardization().cv.sd),
            ("synthetic_raw", "std_exposure_mean") => Some(raw.standardization().exposure_mean),
            ("synthetic_raw", "tercile_break") => {
                let k: usize = arg.parse().unwrap();
                Some(raw.standardization().exposure_band_breaks[k])
            }
            ("synthetic_raw", "unseen_log_exposure_std") => Some(unseen.log_exposure_std()[1]),
            ("synthetic_raw", "unseen_log_lookback_std") => {
                Some(unseen.log_lookback_exposure_std()[1])
            }
            ("synthetic_raw", "unseen_log_ame_std") => {
                if arg == "Z_NEW:2003" {
                    Some(unseen.log_account_mean_exposure_std()[0])
                } else {
                    Some(unseen.log_account_mean_exposure_std()[1])
                }
            }
            ("synthetic_raw", "signal_slope") => {
                if arg == "overall" {
                    Some(raw_sig.overall.slope)
                } else {
                    raw_sig
                        .by_band
                        .iter()
                        .find(|b| b.band == arg)
                        .map(|b| b.slope)
                }
            }
            ("synthetic_raw", "signal_intercept") => Some(raw_sig.overall.intercept),
            ("synthetic_raw", "signal_r2") => {
                if arg == "overall" {
                    Some(raw_sig.overall.r_squared)
                } else {
                    raw_sig
                        .by_band
                        .iter()
                        .find(|b| b.band == arg)
                        .map(|b| b.r_squared)
                }
            }
            ("synthetic_cal", "period_mean") => {
                let yr: i64 = arg.parse().unwrap();
                cal.period_means().get(&yr).copied()
            }
            ("synthetic_cal", "response") => {
                let (a, y) = arg.split_once(':').unwrap();
                Some(cal.response()[row_of(a, y.parse().unwrap())])
            }
            ("synthetic_cal", "past_average") => {
                let (a, y) = arg.split_once(':').unwrap();
                Some(cal.past_average()[row_of(a, y.parse().unwrap())])
            }
            ("synthetic_cal", "ewma_0.5") => {
                let (a, y) = arg.split_once(':').unwrap();
                Some(cal_ewma_half[row_of(a, y.parse().unwrap())])
            }
            ("synthetic_cal", "signal_slope") => {
                if arg == "overall" {
                    Some(cal_sig.overall.slope)
                } else {
                    cal_sig
                        .by_band
                        .iter()
                        .find(|b| b.band == arg)
                        .map(|b| b.slope)
                }
            }
            ("synthetic_cal", "signal_intercept") => Some(cal_sig.overall.intercept),
            ("synthetic_cal", "signal_r2") => {
                if arg == "overall" {
                    Some(cal_sig.overall.r_squared)
                } else {
                    cal_sig
                        .by_band
                        .iter()
                        .find(|b| b.band == arg)
                        .map(|b| b.r_squared)
                }
            }
            ("synthetic_score", "wmse_ratio") => {
                if arg == "overall" {
                    Some(weighted_mse(&y_test, &p_test, &e_test, MseScale::Ratio).unwrap())
                } else {
                    score_pt
                        .by_band
                        .iter()
                        .find(|b| b.band == arg)
                        .map(|b| b.wmse.estimate)
                }
            }
            ("synthetic_score", "wmse_log") => {
                Some(weighted_mse(&y_test, &p_test, &e_test, MseScale::Log).unwrap())
            }
            ("synthetic_score", "normalized_gini") => Some(score_pt.overall.normalized_gini.estimate),
            ("synthetic_score", "calibration_slope") => {
                if arg == "overall" {
                    Some(cal_rep.overall.slope)
                } else {
                    cal_rep
                        .by_band
                        .iter()
                        .find(|b| b.band == arg)
                        .map(|b| b.slope)
                }
            }
            ("synthetic_score", "calibration_intercept") => Some(cal_rep.overall.intercept),
            ("synthetic_score", "calibration_r2") => Some(cal_rep.overall.r_squared),
            _ => None,
        }
    });
}

#[test]
fn logistic_credibility_bootstrap_is_row_order_invariant() {
    let accounts = ["C", "A", "B", "A", "C", "B"];
    let actual = [1.2, 0.4, 0.8, 0.5, 1.3, 0.9];
    let predicted = [1.15, 0.44, 0.78, 0.52, 1.25, 0.88];
    let exposure = [30.0, 10.0, 20.0, 12.0, 32.0, 22.0];
    let bands = ["Large", "Small", "Mid", "Small", "Large", "Mid"];

    // Permuted order (sorted by account) must produce identical overall bootstrap intervals.
    let perm = [1, 3, 2, 5, 0, 4];
    let accounts_p: Vec<&str> = perm.iter().map(|&i| accounts[i]).collect();
    let actual_p: Vec<f64> = perm.iter().map(|&i| actual[i]).collect();
    let predicted_p: Vec<f64> = perm.iter().map(|&i| predicted[i]).collect();
    let exposure_p: Vec<f64> = perm.iter().map(|&i| exposure[i]).collect();
    let bands_p: Vec<&str> = perm.iter().map(|&i| bands[i]).collect();

    let s1 = score_predictions(
        &accounts,
        &actual,
        &predicted,
        &exposure,
        Some(&bands),
        None,
        500,
        0.90,
        2026,
    )
    .unwrap();
    let s2 = score_predictions(
        &accounts_p,
        &actual_p,
        &predicted_p,
        &exposure_p,
        Some(&bands_p),
        None,
        500,
        0.90,
        2026,
    )
    .unwrap();

    assert!((s1.overall.wmse.estimate - s2.overall.wmse.estimate).abs() < 1e-15);
    assert!((s1.overall.wmse.lower - s2.overall.wmse.lower).abs() < 1e-15);
    assert!((s1.overall.wmse.upper - s2.overall.wmse.upper).abs() < 1e-15);
    assert!(
        (s1.overall.calibration_slope.lower - s2.overall.calibration_slope.lower).abs() < 1e-14
    );
    assert!(
        (s1.overall.calibration_slope.upper - s2.overall.calibration_slope.upper).abs() < 1e-14
    );

    // Constant actuals [0.7, 0.7, 0.7] with weights [10, 3, 20] and predictions [1, 2, 3]:
    // normalized Gini must be NaN with 0 valid draws under both original and swapped row order.
    let g1 = score_predictions(
        &["A", "A", "B"],
        &[0.7, 0.7, 0.7],
        &[1.0, 2.0, 3.0],
        &[10.0, 3.0, 20.0],
        None,
        None,
        200,
        0.90,
        48,
    )
    .unwrap();
    let g2 = score_predictions(
        &["A", "A", "B"],
        &[0.7, 0.7, 0.7],
        &[2.0, 1.0, 3.0],
        &[3.0, 10.0, 20.0],
        None,
        None,
        200,
        0.90,
        48,
    )
    .unwrap();
    for g in [&g1, &g2] {
        assert!(g.overall.normalized_gini.estimate.is_nan());
        assert_eq!(g.overall.normalized_gini.valid_draws, 0);
        assert!(g.overall.normalized_gini.lower.is_nan());
        assert!(g.overall.normalized_gini.upper.is_nan());
        assert_eq!(g.overall.wmse.valid_draws, 200);
        assert_eq!(g.overall.log_wmse.valid_draws, 200);
    }
}

/// Morris (2026) frozen grand-mean Bühlmann–Straub comparator (`R/03_models_ca.R`,
/// `python/credibility.py`). Kept explicitly in this parity test (rather than
/// inside `prospicio_pricing::credibility::BuhlmannStraub`, which follows
/// `actuar::cm` and uses the credibility-weighted collective mean).
fn fit_morris_bs_standard(
    accounts: &[String],
    exposure: &[f64],
    lr_rel: &[f64],
    indices: &[usize],
) -> (f64, f64, BTreeMap<String, (f64, f64)>) {
    let mut by_acct: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for &i in indices {
        by_acct.entry(accounts[i].clone()).or_default().push(i);
    }

    let mut co_stats: BTreeMap<String, (f64, f64)> = BTreeMap::new();
    let mut s2_num = 0.0;
    let mut s2_den = 0.0;
    let mut w_tot = 0.0;
    let mut w_sq_sum = 0.0;
    let mut wf_sum = 0.0;

    for (acct, rows) in &by_acct {
        let w_i: f64 = rows.iter().map(|&i| exposure[i]).sum();
        let f_i: f64 = rows.iter().map(|&i| exposure[i] * lr_rel[i]).sum::<f64>() / w_i;
        let ss_i: f64 = rows
            .iter()
            .map(|&i| exposure[i] * (lr_rel[i] - f_i).powi(2))
            .sum();
        s2_num += ss_i;
        s2_den += (rows.len() - 1) as f64;
        w_tot += w_i;
        w_sq_sum += w_i * w_i;
        wf_sum += w_i * f_i;
        co_stats.insert(acct.clone(), (w_i, f_i));
    }

    let sigma2 = s2_num / s2_den;
    let f_bar_rel = wf_sum / w_tot;
    let c_w = w_tot - w_sq_sum / w_tot;
    let n_i = co_stats.len() as f64;
    let ss_b: f64 = co_stats
        .values()
        .map(|&(w_i, f_i)| w_i * (f_i - f_bar_rel).powi(2))
        .sum();
    let var_b = ((ss_b - (n_i - 1.0) * sigma2) / c_w).max(1e-8);
    let k_hat = sigma2 / var_b;
    (k_hat, f_bar_rel, co_stats)
}

#[test]
#[ignore = "reads runtime-extracted CAS Schedule P Commercial Auto panel from cas-schedule-p==2026.6.13 (not committed per CAS Terms of Use); run `uv run validation/scripts/logistic_credibility_comauto.py` first"]
fn logistic_credibility_comauto_matches_morris_2026() {
    let extract_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("target/logistic_credibility/comauto_98_07_ult.csv");
    assert!(
        extract_path.exists(),
        "Commercial Auto runtime extract missing at {}. Run `uv run validation/scripts/logistic_credibility_comauto.py` first.",
        extract_path.display()
    );

    let text = std::fs::read_to_string(&extract_path).unwrap();
    let mut accounts = Vec::new();
    let mut periods = Vec::new();
    let mut exposure = Vec::new();
    let mut incurred = Vec::new();
    let mut is_train = Vec::new();
    for line in text.lines().skip(1) {
        if line.trim().is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split(',').collect();
        assert_eq!(cols.len(), 4);
        let acct = cols[0].to_string();
        let yr: i64 = cols[1].parse().unwrap();
        let nep: f64 = cols[2].parse().unwrap();
        let loss: f64 = cols[3].parse().unwrap();
        accounts.push(acct);
        periods.push(yr);
        exposure.push(nep);
        incurred.push(loss);
        is_train.push((2001..=2005).contains(&yr));
    }

    let panel = ExperiencePanel::new(
        &accounts,
        &periods,
        &exposure,
        &incurred,
        ExperienceInput::Amount,
        &is_train,
        ExperiencePanelOptions::new()
            .max_lags(7)
            .calendar_normalization(CalendarNormalization::Retrospective)
            .exposure_bands(3),
    )
    .unwrap();

    let train_idx: Vec<usize> = (0..panel.n_rows()).filter(|&i| is_train[i]).collect();
    let test_idx: Vec<usize> = (0..panel.n_rows())
        .filter(|&i| (2006..=2007).contains(&periods[i]))
        .collect();
    assert_eq!(panel.standardization().account_mean_exposures.len(), 96);
    assert_eq!(panel.n_rows(), 960);
    assert_eq!(train_idx.len(), 480);
    assert_eq!(test_idx.len(), 192);

    // Pooled and tercile B-S standard (Morris frozen grand-mean comparator).
    let (k_pooled, f_bar_rel, co_stats) =
        fit_morris_bs_standard(&accounts, &exposure, panel.response(), &train_idx);
    let mut k_by_band = BTreeMap::new();
    for band in ["Small", "Mid", "Large"] {
        let b_idx: Vec<usize> = train_idx
            .iter()
            .copied()
            .filter(|&i| panel.exposure_band_labels()[i] == band)
            .collect();
        let (kb, _, _) = fit_morris_bs_standard(&accounts, &exposure, panel.response(), &b_idx);
        k_by_band.insert(band, kb);
    }

    // Held-out AY 2006-2007 absolute-scale predictions.
    let acct_test: Vec<&str> = test_idx.iter().map(|&i| accounts[i].as_str()).collect();
    let act_abs: Vec<f64> = test_idx.iter().map(|&i| panel.raw_ratios()[i]).collect();
    let expo_test: Vec<f64> = test_idx.iter().map(|&i| exposure[i]).collect();
    let mu_test: Vec<f64> = test_idx
        .iter()
        .map(|&i| panel.row_period_means()[i])
        .collect();
    let band_test: Vec<&str> = test_idx
        .iter()
        .map(|&i| panel.exposure_band_labels()[i].as_str())
        .collect();

    let pred_market: Vec<f64> = mu_test.clone();
    let pred_last_year: Vec<f64> = test_idx.iter().map(|&i| panel.lag_ratios(i)[0]).collect();
    let pred_bs: Vec<f64> = test_idx
        .iter()
        .zip(&mu_test)
        .map(|(&i, &mu)| {
            let (w_i, f_i) = co_stats[&accounts[i]];
            let z_i = w_i / (w_i + k_pooled);
            ((1.0 - z_i) * f_bar_rel + z_i * f_i) * mu
        })
        .collect();

    // 2,000-draw seeded 90% account-level bootstrap (Morris 2026 Section 3.3).
    let sc_market = score_predictions(
        &acct_test,
        &act_abs,
        &pred_market,
        &expo_test,
        Some(&band_test),
        Some(&pred_bs),
        2000,
        0.90,
        48,
    )
    .unwrap();
    let sc_last = score_predictions(
        &acct_test,
        &act_abs,
        &pred_last_year,
        &expo_test,
        Some(&band_test),
        Some(&pred_bs),
        2000,
        0.90,
        48,
    )
    .unwrap();
    let sc_bs = score_predictions(
        &acct_test,
        &act_abs,
        &pred_bs,
        &expo_test,
        Some(&band_test),
        None,
        2000,
        0.90,
        48,
    )
    .unwrap();

    // With StreamRng::new(48, 0), 2,000 draws, level = 0.90 (Type 7 percentiles),
    // the Small-band calibration slope 90% account-level bootstrap CI is
    // [2.61402, 4.96291] (rounding [2.6, 5.0]), close to Morris (2026)'s printed
    // [2.5, 4.9] (from a different RNG stream).
    let bs_small = sc_bs.by_band.iter().find(|b| b.band == "Small").unwrap();
    assert_eq!(bs_small.calibration_slope.valid_draws, 2000);
    assert!((bs_small.calibration_slope.estimate - 4.003).abs() < 0.01);
    assert!(
        (bs_small.calibration_slope.lower - 2.61402).abs() < 1e-4,
        "unexpected Small slope lower CI: {}",
        bs_small.calibration_slope.lower
    );
    assert!(
        (bs_small.calibration_slope.upper - 4.96291).abs() < 1e-4,
        "unexpected Small slope upper CI: {}",
        bs_small.calibration_slope.upper
    );

    let sig = signal_check(&panel, true).unwrap();

    let cases = reference("logistic_credibility_comauto.csv");
    check(&cases, |c| {
        let case = c.get("case");
        let qty = c.get("quantity");
        let arg = c.get("arg");
        match (case, qty) {
            ("panel", "n_companies") => {
                Some(panel.standardization().account_mean_exposures.len() as f64)
            }
            ("panel", "n_rows") => Some(panel.n_rows() as f64),
            ("panel", "n_train") => Some(train_idx.len() as f64),
            ("panel", "n_test") => Some(test_idx.len() as f64),
            ("panel", "tercile_break") => {
                let k: usize = arg.parse().unwrap();
                Some(panel.standardization().exposure_band_breaks[k])
            }
            ("panel", "std_log_exposure_mean") => Some(panel.standardization().log_exposure.mean),
            ("panel", "std_log_exposure_sd") => Some(panel.standardization().log_exposure.sd),
            ("panel", "std_log_lookback_mean") => {
                Some(panel.standardization().log_lookback_exposure.mean)
            }
            ("panel", "std_log_lookback_sd") => {
                Some(panel.standardization().log_lookback_exposure.sd)
            }
            ("panel", "std_cv_mean") => Some(panel.standardization().cv.mean),
            ("panel", "std_cv_sd") => Some(panel.standardization().cv.sd),
            ("panel", "std_exposure_mean") => Some(panel.standardization().exposure_mean),
            ("panel", "std_log_ame_mean") => {
                Some(panel.standardization().log_account_mean_exposure.mean)
            }
            ("panel", "std_log_ame_sd") => {
                Some(panel.standardization().log_account_mean_exposure.sd)
            }
            ("panel", "lookback_exposure_sum") => {
                let idxs = if arg == "train" { &train_idx } else { &test_idx };
                Some(idxs.iter().map(|&i| panel.lookback_exposure()[i]).sum())
            }
            ("panel", "past_average_mean") => {
                let idxs = if arg == "train" { &train_idx } else { &test_idx };
                Some(idxs.iter().map(|&i| panel.past_average()[i]).sum::<f64>() / idxs.len() as f64)
            }
            ("bs_standard", "k_hat") => {
                if arg == "overall" {
                    Some(k_pooled)
                } else {
                    k_by_band.get(arg).copied()
                }
            }
            ("bs_standard", "f_bar_rel") => Some(f_bar_rel),
            ("market_mean" | "last_year" | "bs_standard", _) => {
                let sc = match case {
                    "market_mean" => &sc_market,
                    "last_year" => &sc_last,
                    "bs_standard" => &sc_bs,
                    _ => unreachable!(),
                };
                let band_sc = if arg == "overall" {
                    &sc.overall
                } else {
                    sc.by_band.iter().find(|b| b.band == arg)?
                };
                match qty {
                    "wmse_ratio" => Some(band_sc.wmse.estimate),
                    "wmse_log" => Some(band_sc.log_wmse.estimate),
                    "normalized_gini" => Some(band_sc.normalized_gini.estimate),
                    "calibration_slope" => Some(band_sc.calibration_slope.estimate),
                    _ => None,
                }
            }
            ("signal_check", "slope") => {
                if arg == "overall" {
                    Some(sig.overall.slope)
                } else {
                    sig.by_band.iter().find(|b| b.band == arg).map(|b| b.slope)
                }
            }
            ("signal_check", "intercept") => Some(sig.overall.intercept),
            ("signal_check", "r2") => {
                if arg == "overall" {
                    Some(sig.overall.r_squared)
                } else {
                    sig.by_band
                        .iter()
                        .find(|b| b.band == arg)
                        .map(|b| b.r_squared)
                }
            }
            _ => None,
        }
    });
}

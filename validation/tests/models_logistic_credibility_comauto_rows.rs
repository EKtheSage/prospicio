//! Row-level parity of the scalar-`λ` and continuous-`λ` gamma fits of
//! logistic credibility (#1234) with the companion-code port
//! `validation/scripts/logistic_credibility_fit_comauto.py` on the Commercial
//! Auto runtime extract (Morris 2026, Section 5).
//!
//! `logistic_credibility_comauto_matches_the_companion_code` in
//! `models_logistic_credibility_fit.rs` already compares parameters, the
//! objective and size-band aggregates. This file compares every evaluated
//! row's prediction: the port writes its relative rate (the modelling scale,
//! the loss ratio over the accident year's portfolio mean) for every
//! training (2001 to 2005) and held-out (2006, 2007) row of each case to the
//! gitignored `target/logistic_credibility/fit_rows.csv`, keyed by company
//! code, accident year and split. Rows of 1998 to 2000 are history only and
//! not evaluated. Both files stay out of Git (CAS Terms of Use); the test
//! prints only counts and maximum differences.
//!
//! Two layers, with tolerances fixed before the run:
//!
//! 1. this crate's components at the port's own optimum (the parameters
//!    committed in `logistic_credibility_fit_comauto.csv`, which the same run
//!    wrote) against the port's rows: `|Δ| ≤ 1e-12 + 1e-9 |rate|`, the
//!    aggregates' tolerance;
//! 2. this crate's own fit, through the public `predict` on the training
//!    panel, against the port's rows: `|Δ| ≤ 5e-3`, the parameter tolerance
//!    of the existing parity test, since L-BFGS-B with numerical gradients
//!    stops short of the optimum.
//!
//! Failing controls: the same comparison with the accident year shifted by
//! one, and with the scalar and continuous rows swapped, must both miss by
//! far more than layer 2's tolerance.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use prospicio_glm::logistic_credibility::{
    CalendarNormalization, CredibilityFeature, ExperienceInput, ExperiencePanel,
    ExperiencePanelOptions, FeatureDesign, LogisticCredibility,
};
use prospicio_validation::reference;

fn target_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().join("target/logistic_credibility")
}

/// The panel of `models_logistic_credibility_fit.rs`'s `comauto_panel`.
fn comauto_panel() -> ExperiencePanel {
    let path = target_dir().join("comauto_98_07_ult.csv");
    assert!(
        path.exists(),
        "Commercial Auto runtime extract missing at {}. Run `uv run validation/scripts/logistic_credibility_comauto.py --skip-reference` first.",
        path.display()
    );
    let text = std::fs::read_to_string(&path).unwrap();
    let (mut accounts, mut periods, mut exposure, mut loss, mut is_train) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for line in text.lines().skip(1).filter(|l| !l.trim().is_empty()) {
        let cols: Vec<&str> = line.split(',').collect();
        let yr: i64 = cols[1].parse().unwrap();
        accounts.push(cols[0].to_string());
        periods.push(yr);
        exposure.push(cols[2].parse::<f64>().unwrap());
        loss.push(cols[3].parse::<f64>().unwrap());
        is_train.push((2001..=2005).contains(&yr));
    }
    ExperiencePanel::new(
        &accounts,
        &periods,
        &exposure,
        &loss,
        ExperienceInput::Amount,
        &is_train,
        ExperiencePanelOptions::new()
            .max_lags(7)
            .calendar_normalization(CalendarNormalization::Retrospective)
            .exposure_bands(3),
    )
    .unwrap()
}

fn comauto_model(case: &str) -> LogisticCredibility {
    let decay = match case {
        "scalar" => FeatureDesign::intercept_only(),
        "continuous" => FeatureDesign::new(true, vec![CredibilityFeature::LogAccountMeanExposure]),
        other => panic!("unknown case {other}"),
    };
    LogisticCredibility::new().decay_features(Some(decay)).weight_exponent(1.0)
}

type Key = (i64, i64, bool);

/// The port's rows of one case: `(company, year, is_test) -> relative rate`.
fn port_rows(text: &str, case: &str) -> HashMap<Key, f64> {
    let mut out = HashMap::new();
    for line in text.lines().skip(1) {
        let cols: Vec<&str> = line.split(',').collect();
        if cols[0] != case {
            continue;
        }
        let test = match cols[1] {
            "train" => false,
            "test" => true,
            other => panic!("unknown split {other}"),
        };
        let key = (cols[2].parse().unwrap(), cols[3].parse().unwrap(), test);
        assert!(out.insert(key, cols[4].parse::<f64>().unwrap()).is_none(), "{case}: duplicate row");
    }
    out
}

/// Largest `|Δ|` and largest excess over `abs + rel |want|` of `rate` (a
/// value per panel row) against `want`, matching each key once; the year is
/// shifted by `shift` for the control.
fn compare(panel: &ExperiencePanel, rate: &[f64], want: &HashMap<Key, f64>, shift: i64, abs: f64, rel: f64) -> (f64, f64, usize) {
    let mut index: HashMap<Key, usize> = HashMap::new();
    for i in 0..panel.n_rows() {
        let year = panel.periods()[i];
        if !(2001..=2007).contains(&year) {
            continue;
        }
        let key = (panel.accounts()[i].parse().unwrap(), year + shift, year >= 2006);
        index.insert(key, i);
    }
    let (mut max_diff, mut max_excess, mut matched) = (0.0_f64, f64::NEG_INFINITY, 0);
    for (key, &w) in want {
        let Some(&i) = index.get(key) else { continue };
        assert!(rate[i].is_finite() && w.is_finite(), "matched predictions must both be finite");
        matched += 1;
        let d = (rate[i] - w).abs();
        max_diff = max_diff.max(d);
        max_excess = max_excess.max(d - (abs + rel * w.abs()));
    }
    (max_diff, max_excess, matched)
}

#[test]
fn row_comparison_rejects_nonfinite_predictions() {
    let panel = ExperiencePanel::new(
        &["1".into(), "2".into()], &[2001, 2001], &[1.0, 2.0], &[1.0, 2.0],
        ExperienceInput::Amount, &[true, true], ExperiencePanelOptions::new(),
    )
    .unwrap();
    let compare_pair = |actual, expected| {
        let want = HashMap::from([((1, 2001, false), 1.0), ((2, 2001, false), expected)]);
        compare(&panel, &[1.0, actual], &want, 0, 0.0, 0.0)
    };
    assert_eq!(compare_pair(1.0, 1.0), (0.0, 0.0, 2));
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(std::panic::catch_unwind(|| compare_pair(value, 1.0)).is_err());
        assert!(std::panic::catch_unwind(|| compare_pair(1.0, value)).is_err());
    }
}

#[test]
#[ignore = "reads the runtime-extracted CAS Schedule P Commercial Auto panel and the port's private row file (not committed per CAS Terms of Use); run `uv run validation/scripts/logistic_credibility_comauto.py --skip-reference` and `uv run validation/scripts/logistic_credibility_fit_comauto.py` first"]
fn logistic_credibility_comauto_rows_match_the_companion_code() {
    let panel = comauto_panel();
    let rows_path = target_dir().join("fit_rows.csv");
    let text = std::fs::read_to_string(&rows_path).unwrap_or_else(|_| {
        panic!("{} missing; run `uv run validation/scripts/logistic_credibility_fit_comauto.py`", rows_path.display())
    });
    // Every panel row in 2001 to 2007 has its lag 1, so the port evaluates
    // all of them; the earlier years are history only.
    let evaluated = (0..panel.n_rows()).filter(|&i| (2001..=2007).contains(&panel.periods()[i])).count();
    let history_only = panel.n_rows() - evaluated;
    eprintln!("panel rows {}: {evaluated} evaluated (2001 to 2007), {history_only} history only (1998 to 2000)", panel.n_rows());
    assert_eq!(evaluated, 480 + 192);

    let cases = reference("logistic_credibility_fit_comauto.csv");
    let mut predictions = HashMap::new();
    for case in ["scalar", "continuous"] {
        let want = port_rows(&text, case);
        let n_train = want.keys().filter(|k| !k.2).count();
        let n_test = want.keys().filter(|k| k.2).count();
        assert_eq!((n_train, n_test), (480, 192), "{case}: port rows");
        let model = comauto_model(case);
        let p = model.parameter_names(&panel).len();
        let mut reference_params = vec![f64::NAN; p];
        for c in cases.iter().filter(|c| c.get("case") == case && c.get("quantity") == "par") {
            reference_params[c.get("arg").parse::<usize>().unwrap()] = c.number("expected").unwrap();
        }
        assert!(reference_params.iter().all(|v| v.is_finite()), "{case}: parameters");

        // Layer 1: components at the port's optimum.
        let at_reference = model.components(&panel, &reference_params, None).unwrap();
        let (d1, x1, m1) = compare(&panel, &at_reference.rate, &want, 0, 1e-12, 1e-9);
        assert_eq!(m1, 672, "{case}: every port row matched once");
        // Layer 2: this crate's own fit, through the public prediction.
        let fit = model.fit(&panel).unwrap();
        assert!(fit.converged(), "{case}: gradient norm {}", fit.gradient_norm());
        let predicted = fit.predict(&panel, None).unwrap();
        let (d2, x2, m2) = compare(&panel, &predicted.rate, &want, 0, 5e-3, 0.0);
        assert_eq!(m2, 672);
        assert!(fit.params().iter().all(|v| v.is_finite()), "{case}: nonfinite fitted parameter");
        let max_param = fit
            .params()
            .iter()
            .zip(&reference_params)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let on_bound: Vec<&String> = fit.names().iter().zip(fit.at_bound()).filter(|(_, b)| **b).map(|(n, _)| n).collect();
        eprintln!(
            "{case}: 672 rows (480 train, 192 test); at the port's parameters max |Δ| {d1:.3e}; \
             own fit max |Δ| {d2:.3e}, max |Δ parameter| {max_param:.3e}, at bound {on_bound:?}"
        );
        assert!(x1 <= 0.0, "{case}: layer 1 misses by {x1:e} beyond 1e-12 + 1e-9 |rate|");
        assert!(x2 <= 0.0, "{case}: layer 2 misses by {x2:e} beyond 5e-3");
        if case == "continuous" {
            // The decay slope sits on its lower bound -5 in both fits:
            // parity there is agreement on a bound, not at an interior optimum.
            let j = fit.names().iter().position(|n| n.starts_with("decay.") && n != "decay.intercept").unwrap();
            assert!(fit.at_bound()[j], "continuous decay slope {}", fit.params()[j]);
            assert_eq!(reference_params[j], -5.0);
        } else {
            assert!(fit.at_bound().iter().all(|b| !b), "scalar: an estimate at a bound");
        }
        predictions.insert(case, (at_reference.rate, want));
    }

    // Failing controls: a year shift and a case swap miss by far more than
    // layer 2's tolerance.
    for case in ["scalar", "continuous"] {
        let (rate, want) = &predictions[case];
        let (d, _, m) = compare(&panel, rate, want, 1, 0.0, 0.0);
        eprintln!("control, {case} keyed one year late: {m} rows matched, max |Δ| {d:.3e}");
        assert!(m > 400 && d > 0.05, "{case}: the shifted key should not match");
    }
    let (d, _, _) = compare(&panel, &predictions["scalar"].0, &predictions["continuous"].1, 0, 0.0, 0.0);
    eprintln!("control, scalar rates against the continuous rows: max |Δ| {d:.3e}");
    assert!(d > 0.05, "the scalar and continuous rows should differ");
}

//! The joint gamma fit of logistic credibility (Morris 2026; #1234): exact
//! nesting of rolling Bühlmann-Straub, recovery on a simulated portfolio, and
//! (ignored, on the runtime Commercial Auto extract) parity with the
//! companion code's maximum-likelihood fits and the paper's Tables 10 and 13.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use prospicio_core::StreamRng;
use prospicio_glm::logistic_credibility::{
    CalendarNormalization, Complement, CredibilityFeature, ExperienceInput, ExperiencePanel,
    ExperiencePanelOptions, FeatureDesign, LogisticCredibility, LogisticCredibilityPriors,
    MseScale, weighted_mse,
};
use prospicio_validation::{check, reference};

fn normal(rng: &mut StreamRng) -> f64 {
    let (u1, u2) = (rng.next_open01(), rng.next_open01());
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

/// Poisson draw by inversion (means up to a few hundred).
fn poisson(rng: &mut StreamRng, mean: f64) -> f64 {
    let u = rng.next_open01();
    let mut k = 0.0;
    let mut p = (-mean).exp();
    let mut cdf = p;
    while u > cdf && k < 10_000.0 {
        k += 1.0;
        p *= mean / k;
        cdf += p;
    }
    k
}

/// A simulated portfolio after Morris (2026) scenario S1 (Appendix F):
/// Poisson counts with mean `μ0 E θ`, lognormal account risk
/// `θ = exp(u)`, `u ~ N(-σ²/2, σ²)`, no transient term, so rolling B-S holds
/// with `K = 1 / (μ0 (exp(σ²) - 1))`. Two departures from S1, since the gamma
/// likelihood needs positive rates: exposures are larger (log-mean 4.5
/// instead of 1.5, so a zero count is rare), and the rare zero-count rows are
/// kept as lags but not as estimation rows.
fn s1_panel(seed: u64, n_accounts: usize) -> (ExperiencePanel, f64, f64) {
    let (mu0, sigma_b, years) = (0.2_f64, 0.25_f64, 8_i64);
    let k_true = 1.0 / (mu0 * ((sigma_b * sigma_b).exp() - 1.0));
    let mut rng = StreamRng::new(seed, 0);
    let (mut accounts, mut periods, mut exposure, mut counts, mut is_train) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for a in 0..n_accounts {
        let base = 4.5 + 0.9 * normal(&mut rng);
        let u = -0.5 * sigma_b * sigma_b + sigma_b * normal(&mut rng);
        let theta = u.exp();
        let entry = 1 + (rng.next_open01() * 5.0) as i64;
        for t in entry..=years {
            let e = (base + 0.15 * normal(&mut rng)).exp();
            let n = poisson(&mut rng, mu0 * e * theta);
            accounts.push(format!("A{a}"));
            periods.push(t);
            exposure.push(e);
            counts.push(n);
            is_train.push(n > 0.0);
        }
    }
    let panel = ExperiencePanel::new(
        &accounts,
        &periods,
        &exposure,
        &counts,
        ExperienceInput::Count,
        &is_train,
        ExperiencePanelOptions::new().max_lags(7),
    )
    .unwrap();
    (panel, mu0, k_true)
}

/// The rolling Bühlmann-Straub model: flat complement, `λ = 1`, `Z` on an
/// intercept and `ln Ẽ`.
fn rolling_bs() -> LogisticCredibility {
    LogisticCredibility::new()
        .complement(Complement::LogLinear(FeatureDesign::intercept_only()))
        .decay_features(None)
}

#[test]
fn logistic_credibility_nests_rolling_buhlmann_straub_exactly() {
    let (panel, _, _) = s1_panel(7, 120);
    let scale = panel.standardization().log_lookback_exposure;
    let (k, market) = (85.0_f64, 0.21_f64);
    // `a_Z + b_Z (ln Ẽ - m) / s = ln Ẽ - ln K` with `b_Z = s`, `a_Z = m - ln K`.
    let params = [market.ln(), scale.mean - k.ln(), scale.sd, 2.0];
    let model = rolling_bs();
    assert_eq!(
        model.parameter_names(&panel),
        ["complement.intercept", "z.intercept", "z.log_lookback_exposure", "log_shape"]
    );
    let c = model.components(&panel, &params, None).unwrap();
    let mut checked = 0;
    for i in 0..panel.n_rows() {
        let lookback = panel.lookback_exposure()[i];
        if lookback > 0.0 {
            let z = lookback / (lookback + k);
            assert!((c.z[i] - z).abs() <= 1e-12, "row {i}: Z {} against {z}", c.z[i]);
            let f = panel.past_average()[i];
            assert!((c.experience[i] - f).abs() <= 1e-12 * f.abs().max(1.0));
            let rate = (1.0 - z) * market + z * f;
            assert!((c.rate[i] - rate).abs() <= 1e-12 * rate.abs().max(1.0));
            assert!((c.implied_k[i] - k).abs() <= 1e-9 * k);
            assert_eq!(c.decay[i], 1.0);
            assert_eq!(c.mean_memory[i], f64::INFINITY);
            checked += 1;
        } else {
            assert_eq!(c.z[i], 0.0);
            assert!((c.rate[i] - market).abs() <= 1e-15);
        }
    }
    assert!(checked > 500);

    // A restricted fit with the B-S slope fixed has raw slope exactly 1 and
    // one implied K for every row.
    let fit = rolling_bs().fix("z.log_lookback_exposure", scale.sd).fit(&panel).unwrap();
    let (a_raw, b_raw) = fit.raw_z_coefficients().unwrap();
    assert!((b_raw - 1.0).abs() <= 1e-12, "raw slope {b_raw}");
    let k_hat = (-a_raw).exp();
    for (i, kk) in fit.components().implied_k.iter().enumerate() {
        if panel.lookback_exposure()[i] > 0.0 {
            assert!((kk - k_hat).abs() <= 1e-9 * k_hat, "row {i}: K {kk} against {k_hat}");
        }
    }
    assert!(fit.standard_errors()[2].is_nan(), "a fixed parameter has no standard error");
    assert!(fit.fixed()[2]);
}

#[test]
fn logistic_credibility_recovers_the_simulated_credibility_constant() {
    // Seeds 1 to 8 of this simulation gave raw slopes 0.89 to 1.10 and
    // `a + ln K` from -0.67 to 0.55 (1,000 accounts each); the tolerances
    // cover that spread.
    let (panel, mu0, k_true) = s1_panel(1, 1000);
    let model = LogisticCredibility::new()
        .complement(Complement::Fixed(vec![mu0; panel.n_rows()]))
        .decay_features(None);
    let fit = model.fit(&panel).unwrap();
    assert!(fit.converged(), "gradient norm {}", fit.gradient_norm());
    let (a_raw, b_raw) = fit.raw_z_coefficients().unwrap();
    eprintln!(
        "S1 recovery: a = {a_raw:.4} against -ln K = {:.4}, b = {b_raw:.4} against 1; \
         SE(b_Z standardised) = {:.4}",
        -k_true.ln(),
        fit.standard_errors()[1]
    );
    assert!((b_raw - 1.0).abs() < 0.2, "raw slope {b_raw}");
    assert!((a_raw + k_true.ln()).abs() < 1.0, "raw intercept {a_raw}");
    // Sandwich standard errors exist for the interior parameters, and the
    // likelihood-ratio test against the B-S slope is not significant.
    assert!(fit.standard_errors().iter().all(|s| s.is_finite() && *s > 0.0));
    let scale = panel.standardization().log_lookback_exposure;
    let restricted = model.clone().fix("z.log_lookback_exposure", scale.sd).fit(&panel).unwrap();
    let lr = fit.likelihood_ratio_test(&restricted).unwrap();
    eprintln!("S1 LR test of b = 1: statistic {:.3}, p {:.3}", lr.statistic, lr.p_value);
    assert_eq!(lr.df, 1);
    assert!(lr.statistic >= -1e-6);
    // New accounts with no history take the complement.
    let new = ExperiencePanel::from_standardization(
        &["new".to_string()],
        &[9],
        &[100.0],
        &[20.0],
        ExperienceInput::Count,
        ExperiencePanelOptions::new().max_lags(7),
        panel.standardization().clone(),
        None,
    )
    .unwrap();
    let p = fit.predict(&new, Some(&[mu0])).unwrap();
    assert_eq!(p.z, [0.0]);
    assert_eq!(p.rate, [mu0]);
}

// ---------------------------------------------------------------------------
// Commercial Auto (runtime extract; ignored in CI)
// ---------------------------------------------------------------------------

fn target_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().join("target/logistic_credibility")
}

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

/// The companion code's models: arithmetic blend, complement
/// `exp(α + β log_exposure)`, `Z` on `log_lookback_exposure`.
fn comauto_model(case: &str) -> LogisticCredibility {
    let (decay, omega) = match case {
        "scalar" => (FeatureDesign::intercept_only(), 1.0),
        "continuous" => (
            FeatureDesign::new(true, vec![CredibilityFeature::LogAccountMeanExposure]),
            1.0,
        ),
        "tercile_w1" => (FeatureDesign::exposure_bands(3), 1.0),
        "tercile_w057" => (FeatureDesign::exposure_bands(3), 0.57),
        "tercile_w0" => (FeatureDesign::exposure_bands(3), 0.0),
        other => panic!("unknown case {other}"),
    };
    LogisticCredibility::new().decay_features(Some(decay)).weight_exponent(omega)
}

/// Held-out wMSE on the absolute loss-ratio scale, training-row mean `Z` and
/// absolute in-sample calibration slope by band, and the exposure-weighted
/// mean held-out rate by band.
struct Summary {
    wmse_abs: f64,
    wmse_rel: f64,
    mean_z: BTreeMap<String, f64>,
    slope: BTreeMap<String, f64>,
    slope_rel: BTreeMap<String, f64>,
    mean_rate: BTreeMap<String, f64>,
}

fn wols_slope(x: &[f64], y: &[f64], w: &[f64]) -> f64 {
    let sw: f64 = w.iter().sum();
    let mx = x.iter().zip(w).map(|(a, b)| a * b).sum::<f64>() / sw;
    let my = y.iter().zip(w).map(|(a, b)| a * b).sum::<f64>() / sw;
    let sxy: f64 = (0..x.len()).map(|i| w[i] * (x[i] - mx) * (y[i] - my)).sum();
    let sxx: f64 = (0..x.len()).map(|i| w[i] * (x[i] - mx).powi(2)).sum();
    sxy / sxx
}

fn summarise(panel: &ExperiencePanel, c: &prospicio_glm::logistic_credibility::CredibilityComponents) -> Summary {
    let n = panel.n_rows();
    let test: Vec<usize> = (0..n).filter(|&i| panel.periods()[i] >= 2006).collect();
    let train: Vec<usize> = (0..n).filter(|&i| panel.is_train()[i]).collect();
    let pick = |idx: &[usize], v: &[f64]| idx.iter().map(|&i| v[i]).collect::<Vec<f64>>();
    let wmse_abs = weighted_mse(
        &pick(&test, panel.raw_ratios()),
        &pick(&test, &c.absolute_rate),
        &pick(&test, panel.exposure()),
        MseScale::Ratio,
    )
    .unwrap();
    let wmse_rel = weighted_mse(
        &pick(&test, panel.response()),
        &pick(&test, &c.rate),
        &pick(&test, panel.exposure()),
        MseScale::Ratio,
    )
    .unwrap();
    let mut s = Summary {
        wmse_abs,
        wmse_rel,
        mean_z: BTreeMap::new(),
        slope: BTreeMap::new(),
        slope_rel: BTreeMap::new(),
        mean_rate: BTreeMap::new(),
    };
    for band in ["Small", "Mid", "Large"] {
        let tr: Vec<usize> = train.iter().copied().filter(|&i| panel.exposure_band_labels()[i] == band).collect();
        let te: Vec<usize> = test.iter().copied().filter(|&i| panel.exposure_band_labels()[i] == band).collect();
        s.mean_z.insert(band.into(), pick(&tr, &c.z).iter().sum::<f64>() / tr.len() as f64);
        s.slope.insert(
            band.into(),
            wols_slope(&pick(&tr, &c.absolute_rate), &pick(&tr, panel.raw_ratios()), &pick(&tr, panel.exposure())),
        );
        s.slope_rel.insert(
            band.into(),
            wols_slope(&pick(&tr, &c.rate), &pick(&tr, panel.response()), &pick(&tr, panel.exposure())),
        );
        let e = pick(&te, panel.exposure());
        let r = pick(&te, &c.rate);
        s.mean_rate.insert(
            band.into(),
            r.iter().zip(&e).map(|(a, b)| a * b).sum::<f64>() / e.iter().sum::<f64>(),
        );
    }
    s
}

#[test]
#[ignore = "reads the runtime-extracted CAS Schedule P Commercial Auto panel (not committed per CAS Terms of Use); run `uv run validation/scripts/logistic_credibility_comauto.py --skip-reference` first"]
fn logistic_credibility_comauto_matches_the_companion_code() {
    let panel = comauto_panel();
    let cases = reference("logistic_credibility_fit_comauto.csv");
    let cases_named = |case: &str| -> Vec<_> { cases.iter().filter(|c| c.get("case") == case).cloned().collect() };
    let scale = panel.standardization();
    check(&cases_named("panel"), |c| {
        Some(match c.get("quantity") {
            "log_expo_mean" => scale.log_exposure.mean,
            "log_expo_sd" => scale.log_exposure.sd,
            "log_used_mean" => scale.log_lookback_exposure.mean,
            "log_used_sd" => scale.log_lookback_exposure.sd,
            "expo_mean" => scale.exposure_mean,
            _ => return None,
        })
    });
    for case in ["scalar", "continuous", "tercile_w1", "tercile_w057", "tercile_w0"] {
        let model = comauto_model(case);
        let rows = cases_named(case);
        let p = model.parameter_names(&panel).len();
        let mut reference_params = vec![f64::NAN; p];
        let mut reference_nll = f64::NAN;
        for c in &rows {
            match c.get("quantity") {
                "par" => reference_params[c.get("arg").parse::<usize>().unwrap()] = c.number("expected").unwrap(),
                "nll" => reference_nll = c.number("expected").unwrap(),
                _ => {}
            }
        }
        // Layer 1: the likelihood and the components at the companion code's
        // own optimum, independently of the optimiser.
        let ll = model.log_likelihood(&panel, &reference_params).unwrap();
        assert!(
            (ll + reference_nll).abs() <= 1e-9 * reference_nll.abs(),
            "{case}: log-likelihood {ll} at the reference parameters against {}",
            -reference_nll
        );
        let at_reference = summarise(&panel, &model.components(&panel, &reference_params, None).unwrap());
        let aggregates: Vec<_> = rows
            .iter()
            .filter(|c| !matches!(c.get("quantity"), "par" | "nll"))
            .cloned()
            .collect();
        check(&aggregates, |c| {
            let band = c.get("arg");
            Some(match c.get("quantity") {
                "wmse_abs" => at_reference.wmse_abs,
                "wmse_rel" => at_reference.wmse_rel,
                "mean_z_train" => at_reference.mean_z[band],
                "slope_abs_train" => at_reference.slope[band],
                "slope_rel_train" => at_reference.slope_rel[band],
                "mean_rate_test" => at_reference.mean_rate[band],
                _ => return None,
            })
        });

        // Layer 2: this crate's optimum is at least as good as L-BFGS-B's
        // with numerical gradients, and close to it.
        let fit = model.fit(&panel).unwrap();
        let s = summarise(&panel, fit.components());
        eprintln!(
            "{case}: loglik {:.6} (companion {:.6}), converged {}, |pg| {:.2e}, wMSE {:.6e} (companion {:.6e}), params {:?} (companion {:?}), at bound {:?}",
            fit.log_likelihood(),
            -reference_nll,
            fit.converged(),
            fit.gradient_norm(),
            s.wmse_abs,
            at_reference.wmse_abs,
            fit.params(),
            reference_params,
            fit.at_bound()
        );
        assert!(fit.converged());
        assert!(
            fit.log_likelihood() >= -reference_nll - 1e-6,
            "{case}: loglik {} below the companion code's {}",
            fit.log_likelihood(),
            -reference_nll
        );
        for (j, (a, b)) in fit.params().iter().zip(&reference_params).enumerate() {
            assert!((a - b).abs() <= 5e-3, "{case} parameter {j}: {a} against {b}");
        }
        assert!((s.wmse_abs - at_reference.wmse_abs).abs() <= 1e-3 * at_reference.wmse_abs);
    }
}

#[test]
#[ignore = "reads the runtime-extracted CAS Schedule P Commercial Auto panel (not committed per CAS Terms of Use); run `uv run validation/scripts/logistic_credibility_comauto.py --skip-reference` first"]
fn logistic_credibility_comauto_reproduces_morris_table_13() {
    let panel = comauto_panel();
    // Morris (2026) Table 13: ω, b_Z, mean Z by tercile, held-out wMSE
    // (×10⁻³), in-sample calibration slopes Small and Large.
    type Row = (&'static str, f64, f64, [f64; 3], f64, f64, f64);
    let table: [Row; 3] = [
        ("tercile_w1", 1.0, -0.08, [0.67, 0.65, 0.63], 8.09, 1.47, 1.06),
        ("tercile_w057", 0.57, -0.29, [0.75, 0.69, 0.61], 8.44, 1.35, 1.10),
        ("tercile_w0", 0.0, -0.98, [0.88, 0.74, 0.49], 12.59, 1.14, 1.18),
    ];
    let round = |x: f64, d: i32| (x * 10f64.powi(d)).round() / 10f64.powi(d);
    for (case, omega, b_z, z, wmse, slope_small, slope_large) in table {
        let fit = comauto_model(case).fit(&panel).unwrap();
        assert_eq!(fit.model().weight_exponent, omega);
        let s = summarise(&panel, fit.components());
        let got_bz = fit.param("z.log_lookback_exposure").unwrap();
        eprintln!(
            "Table 13 {case}: b_Z {got_bz:.4} (paper {b_z}), Z {:.4}/{:.4}/{:.4} (paper {z:?}), wMSE {:.4}e-3 (paper {wmse}), slopes {:.4}/{:.4} (paper {slope_small}/{slope_large}), mid decay at bound {}",
            s.mean_z["Small"],
            s.mean_z["Mid"],
            s.mean_z["Large"],
            s.wmse_abs * 1e3,
            s.slope["Small"],
            s.slope["Large"],
            fit.at_bound()[fit.names().iter().position(|n| n == "decay.band:Mid").unwrap()]
        );
        assert!((round(got_bz, 2) - b_z).abs() < 0.0101, "{case}: b_Z {got_bz}");
        for (band, want) in ["Small", "Mid", "Large"].iter().zip(z) {
            assert!((round(s.mean_z[*band], 2) - want).abs() < 1e-9, "{case} Z {band}: {}", s.mean_z[*band]);
        }
        assert!((round(s.wmse_abs * 1e3, 2) - wmse).abs() < 1e-9, "{case}: wMSE {}", s.wmse_abs);
        assert!((round(s.slope["Small"], 2) - slope_small).abs() < 1e-9);
        assert!((round(s.slope["Large"], 2) - slope_large).abs() < 1e-9);
    }

    // The likelihood-ratio test of the B-S slope at ω = 1: the paper prints 48.
    let model = comauto_model("tercile_w1");
    let full = model.fit(&panel).unwrap();
    let sd = panel.standardization().log_lookback_exposure.sd;
    let restricted = model.fix("z.log_lookback_exposure", sd).fit(&panel).unwrap();
    let lr = full.likelihood_ratio_test(&restricted).unwrap();
    let want = reference("logistic_credibility_fit_comauto.csv")
        .into_iter()
        .find(|c| c.get("case") == "tercile_w1_bs_slope" && c.get("quantity") == "lr_statistic")
        .unwrap()
        .number("expected")
        .unwrap();
    eprintln!("LR test of b = 1 (ω = 1): {:.4} on {} df, p {:.3e} (companion {want:.4}, paper 48)", lr.statistic, lr.df, lr.p_value);
    assert_eq!(lr.df, 1);
    assert_eq!(lr.statistic.round(), 48.0);
    assert!(lr.statistic >= want - 1e-5, "LR {} below the companion code's {want}", lr.statistic);
    assert!(lr.p_value < 1e-7);
    // Mid's decay ran to its upper bound, as the paper reports, so it has no
    // sandwich standard error.
    let mid = full.names().iter().position(|n| n == "decay.band:Mid").unwrap();
    assert!(full.at_bound()[mid]);
    assert!(full.standard_errors()[mid].is_nan());
    let se = full.standard_errors();
    eprintln!("tercile ω = 1 sandwich SEs: {:?}", full.names().iter().zip(&se).collect::<Vec<_>>());
}

#[test]
#[ignore = "reads the runtime-extracted CAS Schedule P Commercial Auto panel (not committed per CAS Terms of Use); run `uv run validation/scripts/logistic_credibility_comauto.py --skip-reference` first"]
fn logistic_credibility_comauto_reproduces_morris_table_10() {
    let panel = comauto_panel();
    let logit = |p: f64| (p / (1.0 - p)).ln();
    // The paper's printed (Bayesian posterior mean) parameters, Section 5.3.
    let params = [-0.222, 0.127, 0.561, 0.058, 0.0, logit(0.6), logit(0.84), logit(0.13)];
    let model = comauto_model("tercile_w1");
    let c = model.components(&panel, &params, None).unwrap();
    let find = |nep: f64| {
        (0..panel.n_rows())
            .find(|&i| panel.periods()[i] == 2007 && panel.exposure()[i] == nep)
            .unwrap()
    };
    // (account, NEP 2007, Z, μ, f, rate, actual), in percent.
    let table = [
        ("MWFB", 933.0, 63.0, 44.0, 203.0, 144.0, 218.0),
        ("HN", 50347.0, 66.0, 58.0, 81.0, 73.0, 101.0),
    ];
    let generated = target_dir().join("fit_rows.csv");
    let rows = std::fs::read_to_string(&generated).ok();
    for (label, nep, z, mu, f, r, actual) in table {
        let i = find(nep);
        let pm = panel.row_period_means()[i];
        let got = [
            c.z[i] * 100.0,
            c.complement[i] * pm * 100.0,
            c.experience[i] * pm * 100.0,
            c.absolute_rate[i] * 100.0,
            panel.raw_ratios()[i] * 100.0,
        ];
        eprintln!("Table 10 {label}: Z {:.3}%, μ {:.3}%, f {:.3}%, r {:.3}%, actual {:.3}%", got[0], got[1], got[2], got[3], got[4]);
        for (g, want) in got.iter().zip([z, mu, f, r, actual]) {
            assert_eq!(g.round(), want, "{label}: {g} against the paper's {want}%");
        }
        // The companion-code port's values (local, when the generator ran).
        if let Some(text) = &rows {
            for (quantity, g) in ["z", "complement_abs", "experience_abs", "rate_abs"].iter().zip(&got) {
                let want: f64 = text
                    .lines()
                    .find(|l| l.starts_with(&format!("table10_{label},{quantity},")))
                    .map(|l| l.rsplit(',').next().unwrap().parse().unwrap())
                    .unwrap();
                assert!((g / 100.0 - want).abs() <= 1e-12, "{label} {quantity}: {} against {want}", g / 100.0);
            }
        }
    }
}

#[test]
#[ignore = "reads the runtime-extracted CAS Schedule P Commercial Auto panel (not committed per CAS Terms of Use); run `uv run validation/scripts/logistic_credibility_comauto.py --skip-reference` first"]
fn logistic_credibility_comauto_map_presets_and_geometric_blend_fit() {
    let panel = comauto_panel();
    for (label, priors) in [
        ("listing_2", LogisticCredibilityPriors::listing_2()),
        ("listing_4", LogisticCredibilityPriors::listing_4()),
    ] {
        let fit = comauto_model("tercile_w1").priors(priors).fit(&panel).unwrap();
        let s = summarise(&panel, fit.components());
        eprintln!(
            "MAP {label}: b_Z {:.4}, params {:?}, wMSE {:.4}e-3, at bound {:?}",
            fit.param("z.log_lookback_exposure").unwrap(),
            fit.params(),
            s.wmse_abs * 1e3,
            fit.at_bound()
        );
        assert!(fit.converged());
        assert!(fit.log_prior() < 0.0);
    }
    let geometric = LogisticCredibility::new()
        .blend(prospicio_glm::logistic_credibility::Blend::Geometric)
        .fit(&panel)
        .unwrap();
    let s = summarise(&panel, geometric.components());
    eprintln!("geometric scalar: params {:?}, wMSE {:.4}e-3", geometric.params(), s.wmse_abs * 1e3);
    assert!(geometric.converged());
}

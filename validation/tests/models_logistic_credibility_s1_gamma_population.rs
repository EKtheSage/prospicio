//! The population target of the GAMMA logistic-credibility fit on S1 of
//! Morris (2026), Appendix F, as `models_logistic_credibility_fit.rs` codes it
//! for #1234: the gamma likelihood on the rates of the training rows with a
//! positive count (zero-count years kept as history), case weights
//! `E / mean(E)`, one common shape, fixed complement `μ0`, no decay, the
//! arithmetic blend.
//!
//! `validation/scripts/logistic_credibility_s1_gamma_population.py`
//! integrates that fit's expected score, selection and current exposure
//! included, and writes its root to
//! `validation/reference/logistic_credibility_s1_gamma_population.csv`. It is
//! not #1289's all-count Poisson root (`logistic_credibility_s1_population.csv`),
//! nor its gamma latent-risk control. The tests below tie the root to this
//! crate's fitter: the simulator reproduces the existing S1 gamma fixture,
//! every estimation row's fitted rate is the formula the script integrates,
//! and the fit of a large S1 panel lies within three of its own sandwich
//! standard errors of the root in each coordinate (the tolerance of #1289's
//! Poisson check, fixed before the run), while `(-ln K, 1)` lies far outside.

use prospicio_core::StreamRng;
use prospicio_glm::logistic_credibility::{
    Complement, ExperienceInput, ExperiencePanel, ExperiencePanelOptions, LogisticCredibility,
};
use prospicio_validation::reference;
use std::collections::HashMap;

fn normal(rng: &mut StreamRng) -> f64 {
    let (u1, u2) = (rng.next_open01(), rng.next_open01());
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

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

const MU0: f64 = 0.2;
const SIGMA_B: f64 = 0.25;

/// S1 as `models_logistic_credibility_fit.rs`'s `s1_panel` draws it, with
/// the estimation rows of the gamma fit: years before 8 with a positive count.
fn s1_gamma_panel(seed: u64, n: usize) -> ExperiencePanel {
    let mut rng = StreamRng::new(seed, 0);
    let (mut accounts, mut periods, mut exposure, mut counts, mut is_train) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for a in 0..n {
        let base = 1.5 + 0.9 * normal(&mut rng);
        let u = -0.5 * SIGMA_B * SIGMA_B + SIGMA_B * normal(&mut rng);
        let entry = 3 + (rng.next_open01() * 5.0) as i64;
        for t in entry..=8 {
            let e = (base + 0.15 * normal(&mut rng)).exp();
            let n = poisson(&mut rng, MU0 * e * u.exp());
            accounts.push(format!("A{a}"));
            periods.push(t);
            exposure.push(e);
            counts.push(n);
            is_train.push(n > 0.0 && t < 8);
        }
    }
    ExperiencePanel::new(
        &accounts,
        &periods,
        &exposure,
        &counts,
        ExperienceInput::Count,
        &is_train,
        ExperiencePanelOptions::new().max_lags(7),
    )
    .unwrap()
}

fn ln_k() -> f64 {
    (1.0 / (MU0 * ((SIGMA_B * SIGMA_B).exp() - 1.0))).ln()
}

fn value(case: &str, q: &str, arg: &str) -> f64 {
    reference("logistic_credibility_s1_gamma_population.csv")
        .iter()
        .find(|c| c.get("case") == case && c.get("quantity") == q && c.get("arg") == arg)
        .and_then(|c| c.number("expected"))
        .unwrap_or_else(|| panic!("no {case} {q} {arg}"))
}

/// The fit's raw `(a, b)`, sandwich standard errors and correlation.
struct RawFit {
    a: f64,
    b: f64,
    se_a: f64,
    se_b: f64,
    corr: f64,
    log_shape: f64,
}

impl RawFit {
    fn chi2(&self, a0: f64, b0: f64) -> f64 {
        let (za, zb) = ((self.a - a0) / self.se_a, (self.b - b0) / self.se_b);
        (za * za + zb * zb - 2.0 * self.corr * za * zb) / (1.0 - self.corr * self.corr)
    }
}

/// The gamma fit of the existing S1 fixture (default weights `ω = 1`,
/// constant shape, default bounds). With `check_rows`, also checks every
/// estimation row's rate against `μ0 + Λ(a + b ln Ẽ)(C / Ẽ - μ0)`, zero-count
/// years counted in `C` and `Ẽ`, and `μ0` on an entry row.
fn fit_s1(seed: u64, n: usize, check_rows: bool) -> RawFit {
    let panel = s1_gamma_panel(seed, n);
    let model = LogisticCredibility::new()
        .complement(Complement::Fixed(vec![MU0; panel.n_rows()]))
        .decay_features(None);
    assert_eq!(
        model.parameter_names(&panel),
        ["z.intercept", "z.log_lookback_exposure", "log_shape"]
    );
    let fit = model.fit(&panel).unwrap();
    assert!(fit.converged(), "gradient norm {}", fit.gradient_norm());
    assert!(fit.at_bound().iter().all(|b| !b), "an estimate at a bound: {:?}", fit.params());
    let (a, b) = fit.raw_z_coefficients().unwrap();
    let scale = panel.standardization().log_lookback_exposure;
    let (m, s) = (scale.mean, scale.sd);
    let p = fit.params().len();
    let v = fit.covariance();
    let (vaa, vab, vbb) = (v[0], v[1], v[p + 1]);
    let r = m / s;
    let se_a = (vaa - 2.0 * r * vab + r * r * vbb).sqrt();
    let se_b = vbb.sqrt() / s;
    let corr = (vab - r * vbb) / s / (se_a * se_b);
    if check_rows {
        let rate = &fit.components().rate;
        let counts = panel.counts().unwrap();
        let mut by_account: HashMap<&str, Vec<usize>> = HashMap::new();
        for i in 0..panel.n_rows() {
            by_account.entry(&panel.accounts()[i]).or_default().push(i);
        }
        let (mut checked, mut with_zero_history) = (0, 0);
        for rows in by_account.values() {
            for &i in rows {
                if !panel.is_train()[i] {
                    continue;
                }
                assert!(counts[i] > 0.0 && panel.periods()[i] < 8);
                let (mut et, mut c, mut zero) = (0.0, 0.0, false);
                for &j in rows {
                    if panel.periods()[j] < panel.periods()[i] {
                        et += panel.exposure()[j];
                        c += counts[j];
                        zero |= counts[j] == 0.0;
                    }
                }
                let want = if et > 0.0 {
                    let z = 1.0 / (1.0 + (-(a + b * et.ln())).exp());
                    MU0 + z * (c / et - MU0)
                } else {
                    MU0
                };
                assert!(
                    (rate[i] - want).abs() <= 1e-12 * want,
                    "row {i}: rate {} against {want}",
                    rate[i]
                );
                checked += 1;
                with_zero_history += usize::from(zero);
            }
        }
        assert!(checked > n && with_zero_history > n / 10, "{checked} rows, {with_zero_history} with a zero year in history");
    }
    RawFit {
        a,
        b,
        se_a,
        se_b,
        corr,
        log_shape: fit.param("log_shape").unwrap(),
    }
}

#[test]
fn logistic_credibility_s1_gamma_population_reference_holds_its_controls() {
    assert!((value("s1", "ln_k", "") - ln_k()).abs() < 1e-12);
    // Gamma latent risk, every row scored: rolling B-S is the root.
    for arg in ["a", "b"] {
        assert!(value("gamma_all_rows", "root_minus_target", arg).abs() < 1e-9);
        assert!(value("gamma_all_rows", "score_at_target", arg).abs() < 1e-11);
    }
    let (a, b) = (value("lognormal", "root", "a"), value("lognormal", "root", "b"));
    assert!((a + ln_k() - value("lognormal", "root_minus_target", "a")).abs() < 1e-12);
    assert!((b - 1.0 - value("lognormal", "root_minus_target", "b")).abs() < 1e-12);
    assert!(value("lognormal", "hessian_max_eigenvalue", "") < 0.0);
    // The root is interior to the fit's default bounds on its scale.
    let (az, bz) = (value("lognormal", "root_standardised", "a_z"), value("lognormal", "root_standardised", "b_z"));
    assert!((-6.0..=3.0).contains(&az) && (-3.0..=5.0).contains(&bz), "({az}, {bz})");
    let ls = value("lognormal_mc", "log_shape_at_root", "");
    assert!((-2.0..=5.0).contains(&ls));
    // It is not the all-count Poisson root of #1289.
    let poisson_b = reference("logistic_credibility_s1_population.csv")
        .iter()
        .find(|c| c.get("case") == "lognormal" && c.get("quantity") == "root" && c.get("arg") == "b")
        .and_then(|c| c.number("expected"))
        .unwrap();
    assert!((b - poisson_b).abs() > 0.1, "gamma root b {b}, Poisson root b {poisson_b}");
}

#[test]
fn logistic_credibility_s1_gamma_population_fixture_is_the_existing_one() {
    // Seed 1 with 1,000 accounts is `logistic_credibility_s1_appendix_f_under_the_gamma`.
    let f = fit_s1(1, 1000, true);
    assert!((f.a - (-6.21005)).abs() < 1e-4, "raw intercept {}", f.a);
    assert!((f.b - 1.32869).abs() < 1e-4, "raw slope {}", f.b);
}

#[test]
fn logistic_credibility_s1_gamma_fit_lies_at_the_population_root() {
    let (a0, b0) = (value("lognormal", "root", "a"), value("lognormal", "root", "b"));
    let f = fit_s1(1, 20_000, true);
    let (za, zb) = ((f.a - a0) / f.se_a, (f.b - b0) / f.se_b);
    let chi_root = f.chi2(a0, b0);
    let chi_target = f.chi2(-ln_k(), 1.0);
    eprintln!(
        "S1 gamma fit, 20,000 accounts: a = {:.5} (root {a0:.5}, z {za:.2}), b = {:.5} (root {b0:.5}, z {zb:.2}), \
         SEs ({:.4}, {:.4}), corr {:.3}, log shape {:.4} (population {:.4}); joint chi2 from the root {chi_root:.2}, \
         from (-ln K, 1) {chi_target:.1}",
        f.a,
        f.b,
        f.se_a,
        f.se_b,
        f.corr,
        f.log_shape,
        value("lognormal_mc", "log_shape_at_root", "")
    );
    assert!(za.abs() < 3.0 && zb.abs() < 3.0, "the fit is not within 3 SE of the population root");
    // Discriminating control: the B-S pair is rejected at this size.
    assert!(chi_target > 25.0, "(-ln K, 1) is only chi2 {chi_target} from the fit");
}

#[test]
#[ignore = "eight fits of S1 and three of 200,000 accounts (about a minute in release); run by hand"]
fn logistic_credibility_s1_gamma_seeds_against_the_population_root() {
    // Descriptive only: #1234's original thresholds (|b - 1| < 0.2 and
    // |a + ln K| < 1) are unchanged and were met by 2 of 8 seeds; this prints
    // where each seed lies relative to the gamma fit's own population root.
    let (a0, b0) = (value("lognormal", "root", "a"), value("lognormal", "root", "b"));
    let lnk = ln_k();
    eprintln!(
        "population root a + ln K = {:.4}, b - 1 = {:.4}: original thresholds met by the root {}",
        a0 + lnk,
        b0 - 1.0,
        (b0 - 1.0).abs() < 0.2 && (a0 + lnk).abs() < 1.0
    );
    for seed in 1..=8 {
        let f = fit_s1(seed, 1000, false);
        eprintln!(
            "seed {seed}: a + ln K = {:.4}, b - 1 = {:.4}, z from the root ({:.2}, {:.2}), joint chi2 {:.2}, original thresholds {}",
            f.a + lnk,
            f.b - 1.0,
            (f.a - a0) / f.se_a,
            (f.b - b0) / f.se_b,
            f.chi2(a0, b0),
            (f.b - 1.0).abs() < 0.2 && (f.a + lnk).abs() < 1.0
        );
    }
    for seed in [2, 3, 4] {
        let f = fit_s1(seed, 200_000, false);
        eprintln!(
        "200,000 accounts, seed {seed}: a = {:.5} ({a0:.5}), b = {:.5} ({b0:.5}), z ({:.2}, {:.2}), joint chi2 {:.2} from the root, {:.1} from (-ln K, 1), log shape {:.4}",
        f.a,
        f.b,
        (f.a - a0) / f.se_a,
        (f.b - b0) / f.se_b,
        f.chi2(a0, b0),
        f.chi2(-lnk, 1.0),
        f.log_shape
    );
    }
}

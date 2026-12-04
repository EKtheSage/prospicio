//! The population target of the Poisson logistic-credibility fit on S1 of
//! Morris (2026), Appendix F, as `models_logistic_credibility_families.rs`
//! codes it (#1235).
//!
//! `validation/scripts/logistic_credibility_s1_population.py` integrates the
//! expected Poisson score over S1's lognormal risk, its exposure, history and
//! entry rules (quadrature, with a gamma control under which rolling
//! Bühlmann-Straub is exact, and a 40-million-account Monte Carlo check) and
//! writes its root to `validation/reference/logistic_credibility_s1_population.csv`:
//! `a* + ln K = 0.0162`, `b* - 1 = -0.0101`, not `(0, 0)`. The tests below tie
//! that root to this crate's fitter, which the script re-implements by hand:
//! every training row's fitted rate is the formula the script integrates, and
//! the fit of one large S1 panel lies within three of its own sandwich standard
//! errors of the root in each coordinate. The tolerance was fixed before the
//! run. Both coefficient pairs meet those marginal bounds. The optional
//! million-account fit also reports joint distances using its covariance and
//! shares its first 20,000 accounts with the smaller fit. The independent
//! simulation measures the expected score at `(-ln K, 1)` about twelve Monte
//! Carlo standard errors from zero in each coordinate.

use prospicio_core::StreamRng;
use prospicio_glm::logistic_credibility::{
    Complement, ExperienceInput, ExperiencePanel, ExperiencePanelOptions, LikelihoodFamily,
    LogisticCredibility,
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

/// S1 with `n` accounts, in the draw order of the families test's simulator.
fn s1_panel(seed: u64, n: usize) -> ExperiencePanel {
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
            is_train.push(t < 8);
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

fn population_root() -> (f64, f64) {
    let cases = reference("logistic_credibility_s1_population.csv");
    let get = |q: &str, arg: &str| {
        cases
            .iter()
            .find(|c| c.get("case") == "lognormal" && c.get("quantity") == q && c.get("arg") == arg)
            .and_then(|c| c.number("expected"))
            .unwrap_or_else(|| panic!("no lognormal {q} {arg}"))
    };
    (get("root", "a"), get("root", "b"))
}

/// The raw `(a, b)`, their account-clustered sandwich standard errors and
/// correlation.
#[derive(Clone, Copy)]
struct RawFit {
    a: f64,
    b: f64,
    se_a: f64,
    se_b: f64,
    corr: f64,
}

impl RawFit {
    /// Joint `χ²` (2 degrees of freedom) of `(a, b)` from `(a0, b0)`.
    fn chi2(&self, a0: f64, b0: f64) -> f64 {
        let (za, zb) = ((self.a - a0) / self.se_a, (self.b - b0) / self.se_b);
        (za * za + zb * zb - 2.0 * self.corr * za * zb) / (1.0 - self.corr * self.corr)
    }
}

/// Fits S1 with `n` accounts. With `check_rows`, also checks that every
/// training row's fitted rate is the formula the population script
/// integrates: `μ0 + Λ(a + b ln Ẽ)(C / Ẽ - μ0)`, `Ẽ` and `C` the sums of the
/// account's earlier exposures and counts, and `μ0` on an entry row.
fn fit_s1(seed: u64, n: usize, check_rows: bool) -> RawFit {
    let panel = s1_panel(seed, n);
    let fit = LogisticCredibility::new()
        .family(LikelihoodFamily::Poisson)
        .complement(Complement::Fixed(vec![MU0; panel.n_rows()]))
        .decay_features(None)
        .fit(&panel)
        .unwrap();
    assert!(fit.converged(), "gradient norm {}", fit.gradient_norm());
    let (a, b) = fit.raw_z_coefficients().unwrap();
    // `a_raw = a - b m / s` and `b_raw = b / s` on the standardised scale.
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
        let mut checked = 0;
        for rows in by_account.values() {
            for &i in rows {
                if panel.periods()[i] >= 8 {
                    continue;
                }
                let (mut et, mut c) = (0.0, 0.0);
                for &j in rows {
                    if panel.periods()[j] < panel.periods()[i] {
                        et += panel.exposure()[j];
                        c += counts[j];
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
            }
        }
        assert!(checked > 3 * n / 2, "{checked} training rows");
    }
    RawFit {
        a,
        b,
        se_a,
        se_b,
        corr,
    }
}

#[test]
fn logistic_credibility_s1_population_reference_holds_its_controls() {
    let cases = reference("logistic_credibility_s1_population.csv");
    let value = |case: &str, q: &str, arg: &str| {
        cases
            .iter()
            .find(|c| c.get("case") == case && c.get("quantity") == q && c.get("arg") == arg)
            .and_then(|c| c.number("expected"))
            .unwrap_or_else(|| panic!("no {case} {q} {arg}"))
    };
    let ln_k = (1.0 / (MU0 * ((SIGMA_B * SIGMA_B).exp() - 1.0))).ln();
    assert!((value("s1", "ln_k", "") - ln_k).abs() < 1e-12);
    // The gamma control recovers rolling B-S exactly; the lognormal root does not.
    for arg in ["a", "b"] {
        assert!(value("gamma", "root_minus_target", arg).abs() < 1e-9);
        assert!(value("gamma", "score_at_target", arg).abs() < 1e-12);
    }
    let (a, b) = population_root();
    assert!((a + ln_k - value("lognormal", "root_minus_target", "a")).abs() < 1e-12);
    assert!((b - 1.0 - value("lognormal", "root_minus_target", "b")).abs() < 1e-12);
    // The Monte Carlo score: at the root within three standard errors of zero,
    // at the target more than five away.
    for arg in ["a", "b"] {
        let se_r = value("lognormal_mc", "score_at_root_se", arg);
        let se_t = value("lognormal_mc", "score_at_target_se", arg);
        assert!(value("lognormal_mc", "score_at_root", arg).abs() < 3.0 * se_r);
        assert!(value("lognormal_mc", "score_at_target", arg).abs() > 5.0 * se_t);
    }
}

#[test]
fn logistic_credibility_poisson_s1_large_panel_is_near_the_population_root() {
    // Pre-registered: one S1 panel of 20,000 accounts (seed 1235); the raw
    // coefficients each within three sandwich standard errors of the
    // population root. Neither this nor the target can be excluded at this
    // size (the root's gap to the target is about 0.15 of a standard error).
    let (root_a, root_b) = population_root();
    let RawFit {
        a, b, se_a, se_b, ..
    } = fit_s1(1235, 20_000, true);
    eprintln!(
        "S1 at 20,000 accounts: a = {a:.5} (se {se_a:.5}, root {root_a:.5}), b = {b:.5} (se {se_b:.5}, root {root_b:.5})"
    );
    assert!((a - root_a).abs() < 3.0 * se_a, "raw intercept {a}");
    assert!((b - root_b).abs() < 3.0 * se_b, "raw slope {b}");
}

#[test]
#[ignore = "about a million accounts; run in release by hand"]
fn logistic_credibility_poisson_s1_million_accounts() {
    // Pre-registered as the 20,000-account test above, at 1,000,000 accounts
    // (seed 1235); reported in units of the fit's own standard errors from the
    // root and from the target.
    let (root_a, root_b) = population_root();
    let ln_k = (1.0 / (MU0 * ((SIGMA_B * SIGMA_B).exp() - 1.0))).ln();
    let fit = fit_s1(1235, 1_000_000, false);
    let RawFit {
        a, b, se_a, se_b, ..
    } = fit;
    eprintln!(
        "S1 at 1,000,000 accounts: a = {a:.5} (se {se_a:.5}), b = {b:.5} (se {se_b:.5}), corr {:.4}; \
         from the root {:.2} and {:.2} SE (joint chi2 {:.2}), from the target {:.2} and {:.2} SE (joint chi2 {:.2})",
        fit.corr,
        (a - root_a) / se_a,
        (b - root_b) / se_b,
        fit.chi2(root_a, root_b),
        (a + ln_k) / se_a,
        (b - 1.0) / se_b,
        fit.chi2(-ln_k, 1.0)
    );
    assert!((a - root_a).abs() < 3.0 * se_a, "raw intercept {a}");
    assert!((b - root_b).abs() < 3.0 * se_b, "raw slope {b}");
}

#![allow(clippy::needless_range_loop)]
//! Unit tests of #1235's likelihood families, dispersion sub-model,
//! predictive distribution and profile interval.

use super::*;
use crate::logistic_credibility::{ExperienceInput, ExperiencePanelOptions};

type Row = (&'static str, i64, f64, f64, bool);

/// The rows of the #1234 unit-test panel with a zero response in training
/// (account B, 2002) for the Tweedie, and the claim counts `round(E r / 10)`
/// for the count likelihoods.
const ROWS: &[Row] = &[
    ("A", 2000, 100.0, 0.8, false),
    ("A", 2001, 120.0, 0.0, false),
    ("A", 2003, 140.0, 0.7, true),
    ("A", 2004, 150.0, 0.75, true),
    ("B", 2000, 200.0, 0.6, false),
    ("B", 2001, 220.0, 0.7, true),
    ("B", 2002, 240.0, 0.0, true),
    ("B", 2003, 250.0, 0.9, true),
    ("C", 2003, 500.0, 0.65, true),
    ("C", 2004, 600.0, 0.78, true),
    ("D", 2000, 900.0, 0.7, false),
    ("D", 2001, 950.0, 0.75, true),
    ("D", 2002, 1000.0, 0.7, true),
    ("D", 2003, 1050.0, 0.8, true),
    ("D", 2004, 1100.0, 0.72, true),
    ("E", 2001, 2600.0, 0.65, true),
    ("E", 2002, 2700.0, 0.62, true),
    ("E", 2003, 2800.0, 0.7, true),
    ("E", 2004, 2900.0, 0.69, true),
    ("F", 2000, 300.0, 0.0, false),
    ("F", 2001, 320.0, 0.0, false),
    ("F", 2002, 340.0, 0.5, true),
    ("F", 2003, 360.0, 0.6, true),
];

fn build(input: ExperienceInput, value: impl Fn(&Row) -> f64) -> ExperiencePanel {
    let accounts: Vec<String> = ROWS.iter().map(|r| r.0.to_string()).collect();
    let periods: Vec<i64> = ROWS.iter().map(|r| r.1).collect();
    let exposure: Vec<f64> = ROWS.iter().map(|r| r.2).collect();
    let values: Vec<f64> = ROWS.iter().map(value).collect();
    let is_train: Vec<bool> = ROWS.iter().map(|r| r.4).collect();
    ExperiencePanel::new(
        &accounts,
        &periods,
        &exposure,
        &values,
        input,
        &is_train,
        ExperiencePanelOptions::new().max_lags(3).exposure_bands(2),
    )
    .unwrap()
}

fn ratio_panel() -> ExperiencePanel {
    build(ExperienceInput::Ratio, |r| r.3)
}

fn count_panel() -> ExperiencePanel {
    build(ExperienceInput::Count, |r| (r.2 * r.3 / 10.0).round())
}

fn check_gradient(model: &LogisticCredibility, panel: &ExperiencePanel) {
    let names = model.parameter_names(panel);
    let p = names.len();
    let theta: Vec<f64> = (0..p)
        .map(|j| 0.1 + 0.13 * j as f64 - 0.05 * (j % 3) as f64)
        .collect();
    let g = model.log_likelihood_gradient(panel, &theta).unwrap();
    // The Tweedie series sums thousands of log-gamma terms, whose rounding
    // swamps a 1e-6 difference; 1e-4 keeps the truncation error near 1e-8.
    let h = if matches!(model.family, LikelihoodFamily::Tweedie { .. }) {
        1e-4
    } else {
        1e-6
    };
    for j in 0..p {
        let mut tp = theta.clone();
        let mut tm = theta.clone();
        tp[j] += h;
        tm[j] -= h;
        let fd = (model.log_likelihood(panel, &tp).unwrap()
            - model.log_likelihood(panel, &tm).unwrap())
            / (2.0 * h);
        assert!(
            (fd - g[j]).abs() <= 1e-6 * (1.0 + fd.abs()),
            "{:?} {:?} {}: analytic {} against finite difference {fd}",
            model.family,
            model.dispersion,
            names[j],
            g[j]
        );
    }
}

#[test]
fn count_lrt_compares_raw_counts_and_calendar_offsets() {
    let accounts: Vec<_> = (0..8).map(|i| format!("A{i}")).collect();
    let periods = [1, 1, 1, 1, 1, 1, 1, 2];
    let exposure = [10.0, 12.0, 18.0, 26.0, 15.0, 36.0, 45.0, 19.0];
    let counts = [1.0, 4.0, 2.0, 6.0, 2.0, 9.0, 12.0, 0.0];
    let panel = |multiplier: f64, last_mean: f64| {
        ExperiencePanel::new_with_period_means(
            &accounts,
            &periods,
            &exposure,
            &counts.map(|c| c * multiplier),
            ExperienceInput::Count,
            &[true; 8],
            ExperiencePanelOptions::new().calendar_normalization(
                crate::logistic_credibility::CalendarNormalization::Retrospective,
            ),
            Some(&BTreeMap::from([(2, last_mean)])),
        )
        .unwrap()
    };
    let original = panel(1.0, 1.0);
    let doubled = panel(2.0, 1.0);
    let changed_offset = panel(1.0, 2.0);
    assert_eq!(original.response(), doubled.response());
    assert_eq!(original.response(), changed_offset.response());
    for family in [
        LikelihoodFamily::Poisson,
        LikelihoodFamily::NegativeBinomial,
    ] {
        let mut model = LogisticCredibility::new()
            .family(family)
            .z_features(FeatureDesign::intercept_only())
            .fix("z.intercept", 0.0)
            .decay_features(None);
        if family == LikelihoodFamily::NegativeBinomial {
            model = model.fix("log_shape", 1.0);
        }
        let full = model.fit(&original).unwrap();
        let restricted = model.fix("complement.log_exposure", 0.0);
        let same = restricted.fit(&original).unwrap();
        assert_eq!(full.likelihood_ratio_test(&same).unwrap().df, 1);
        for (other, why) in [(&doubled, "counts"), (&changed_offset, "count offsets")] {
            let different = restricted.fit(other).unwrap();
            let error = full
                .likelihood_ratio_test(&different)
                .unwrap_err()
                .to_string();
            assert!(error.contains(why), "{family:?}: {error}");
        }
    }
}

#[test]
fn gradients_match_finite_differences_for_every_family_and_dispersion() {
    let ratio = ratio_panel();
    let counts = count_panel();
    let positive = build(
        ExperienceInput::Ratio,
        |r| if r.3 == 0.0 { 0.55 } else { r.3 },
    );
    let cases = [
        (LikelihoodFamily::Gamma, &positive),
        (LikelihoodFamily::Tweedie { power: 1.5 }, &ratio),
        (LikelihoodFamily::Tweedie { power: 1.1 }, &ratio),
        (LikelihoodFamily::Tweedie { power: 1.95 }, &ratio),
        (LikelihoodFamily::Poisson, &counts),
        (LikelihoodFamily::NegativeBinomial, &counts),
    ];
    for (family, panel) in cases {
        for dispersion in [Dispersion::Constant, Dispersion::ByExposure] {
            if family == LikelihoodFamily::Poisson && dispersion == Dispersion::ByExposure {
                continue;
            }
            for blend in [Blend::Arithmetic, Blend::Geometric] {
                for decay in [Some(FeatureDesign::exposure_bands(2)), None] {
                    let model = LogisticCredibility::new()
                        .family(family)
                        .dispersion(dispersion)
                        .blend(blend)
                        .decay_features(decay)
                        .weight_exponent(0.5);
                    check_gradient(&model, panel);
                }
            }
        }
    }
}

/// The Tweedie series written out: `Σ_n Pois(n; λ) Gamma(y; nα, θ)` over
/// every count to `n_max`, in the direct form, for Poisson means small
/// enough that the direct form is exact to rounding.
fn tweedie_series(y: f64, mu: f64, phi: f64, p: f64, n_max: u32) -> f64 {
    let lambda = mu.powf(2.0 - p) / (phi * (2.0 - p));
    let alpha = (2.0 - p) / (p - 1.0);
    let theta = phi * (p - 1.0) * mu.powf(p - 1.0);
    let terms: Vec<f64> = (1..=n_max)
        .map(|n| {
            let n = f64::from(n);
            n * lambda.ln() - lambda - ln_gamma(n + 1.0) + (n * alpha - 1.0) * y.ln()
                - y / theta
                - ln_gamma(n * alpha)
                - n * alpha * theta.ln()
        })
        .collect();
    let top = terms.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
    top + terms.iter().map(|t| (t - top).exp()).sum::<f64>().ln()
}

#[test]
fn the_tweedie_density_matches_its_series_and_its_dispersion_score_its_difference() {
    // Poisson means from 0.6 to 5000, and 9e16 at the largest double
    // below 2, where the density is the gamma limit's to within about α.
    let near_two = 2.0 - 2f64.powi(-52);
    for &(y, mu, phi, p) in &[
        (0.0, 0.7, 0.3, 1.5),
        (0.4, 0.7, 0.3, 1.5),
        (2.5, 0.7, 0.05, 1.2),
        (0.01, 1.3, 2.0, 1.8),
        (1.0, 1.0, 0.02, 1.99),
        (7.0, 0.5, 1.0, 1.05),
        (1.2, 1.0, 0.05, 1.996),
        (0.8, 1.0, 0.05, near_two),
    ] {
        let (ll, d) = tweedie_ln_density(y, mu, phi, p);
        let lambda = mu.powf(2.0 - p) / (phi * (2.0 - p));
        let reference = if y == 0.0 {
            -lambda
        } else if lambda < 1e4 {
            tweedie_series(y, mu, phi, p, 40_000)
        } else {
            let alpha = (2.0 - p) / (p - 1.0);
            let theta = phi * (p - 1.0) * mu.powf(p - 1.0);
            Gamma::new(lambda * alpha, theta).unwrap().ln_pdf(y)
        };
        assert!(
            (ll - reference).abs() <= 1e-10 * (1.0 + reference.abs()),
            "y {y} mu {mu} phi {phi} p {p}: {ll} against {reference}"
        );
        let h: f64 = 1e-4;
        let fd = (tweedie_ln_density(y, mu, phi * h.exp(), p).0
            - tweedie_ln_density(y, mu, phi * (-h).exp(), p).0)
            / (2.0 * h);
        assert!(
            (fd - d).abs() <= 1e-6 * (1.0 + fd.abs()),
            "y {y} mu {mu} phi {phi} p {p}: score {d} against {fd}"
        );
    }
}

#[test]
fn the_tweedie_dispersion_score_near_power_1_has_no_cancellation() {
    // At power 1 + 1e-7 and dispersion 1e-9, y / θ and nα are both near
    // 1e16 while their gap is a few units, and at power 1 + 2⁻⁵² α is
    // 4.5e15: the score is formed about the series' central count, with
    // the rounding remainders of y / θ, α and θ in the density's terms and
    // in the score, so nothing of size α cancels. Against 90-digit sums
    // (validation/scripts/tweedie_extremes.py, part 5); forming it as
    // y / θ - αλ - (1 + α) (E[N | y] - λ) gave 4 at power 1 + 2⁻⁵², y = 3.5,
    // and 4.25 at power 1 + 1e-7, y = 0.9999.
    let p52 = 1.0 + f64::EPSILON;
    for (mu, phi, p, y, want, tol) in [
        (1.0, 0.7, p52, 3.5, 2.857_142_857_142_857_6, 1e-14),
        (
            1.0,
            0.7,
            p52,
            3.499_999_999_999_999_6,
            3.172_065_784_643_305_3e-16,
            1e-14,
        ),
        (
            1.0,
            0.7,
            p52,
            3.500_000_000_000_000_4,
            5.714_285_714_285_715,
            1e-14,
        ),
        (1.0, 0.7, p52, 2.8, 1.428_571_428_571_429, 1e-14),
        (
            2.5,
            0.3,
            1.000_000_000_001,
            3.0,
            -0.829_203_943_958_679_6,
            1e-14,
        ),
        (1.0, 1e-9, 1.000_000_1, 0.9999, 4.500_166_674_932_725, 1e-7),
        (1.0, 1e-9, 1.000_000_1, 1.0002, 19.498_666_799_762_966, 1e-7),
        (1.0, 2.0, 1.5, 0.3, -0.986_041_760_907_588, 1e-14),
        // A subnormal θ (2⁻¹⁰⁷⁴, rounded by 1.6e-13 relative): -707 before
        // y / θ was taken at the exact parameters.
        (
            f64::MIN_POSITIVE,
            f64::MIN_POSITIVE,
            p52,
            2.225_073_858_506_851_6e-308,
            1.396_418_532_208_612_3,
            1e-13,
        ),
        (1e-300, 1e-300, p52, 1e-300, 691.775_527_898_266_8, 1e-13),
    ] {
        let (_, d) = tweedie_ln_density(y, mu, phi, p);
        assert!(
            (d - want).abs() <= tol * (1.0 + want.abs()),
            "({mu}, {phi}, {p}) at {y}: score {d} against {want}"
        );
    }
    // And the difference quotient of the log density, where the score is
    // well conditioned in the dispersion.
    for y in [0.9999, 1.0, 1.0002] {
        let (mu, phi, p) = (1.0, 1e-9, 1.000_000_1);
        let (_, d) = tweedie_ln_density(y, mu, phi, p);
        let h: f64 = 1e-3;
        let fd = (tweedie_ln_density(y, mu, phi * h.exp(), p).0
            - tweedie_ln_density(y, mu, phi * (-h).exp(), p).0)
            / (2.0 * h);
        assert!(
            (fd - d).abs() <= 1e-4 * (1.0 + fd.abs()),
            "y {y}: score {d} against {fd}"
        );
    }
    // Where the distribution cannot determine the density (1e18 claims of
    // shape 1e13), value and score are NaN rather than finite.
    let (ll, d) = tweedie_ln_density(1.0, 1.0, 1e-18, 1.000_000_000_000_1);
    assert!(ll.is_nan() && d.is_nan(), "{ll} {d}");
}

#[test]
fn a_profile_point_below_the_threshold_is_outside_only_when_its_refit_converged() {
    // A refit bounds the profile from below: at or above the threshold its
    // point is inside either way; below it, only a converged refit places
    // the point outside, and an unconverged one leaves it undecided (a
    // Newton decrement is no bound on the rise left: for one Poisson count
    // of 1 at mean 100 it gives 49.005 where the rise is 94.39).
    assert_eq!(profile_point_outside(-1.0, false, -2.0), Some(false));
    assert_eq!(profile_point_outside(-2.0, false, -2.0), Some(false));
    assert_eq!(profile_point_outside(-3.0, true, -2.0), Some(true));
    assert_eq!(profile_point_outside(-3.0, false, -2.0), None);
    let (n, m) = (1.0f64, 100.0f64);
    let rise = ln_poisson_count(n, n) - ln_poisson_count(n, m);
    assert!((rise - 94.394_829).abs() < 1e-5, "{rise}");
    // In η = ln m: gradient n - m, Hessian m, so ½ g² / H = (n - m)² / 2m.
    let half_decrement = (n - m).powi(2) / (2.0 * m);
    assert!((half_decrement - 49.005).abs() < 1e-12);
    assert!(half_decrement < rise);
}

#[test]
fn poisson_counts_keep_their_precision_in_loaders_form() {
    for (n, m) in [
        (1.0, 0.3),
        (3.0, 3.0),
        (17.0, 12.5),
        (10_000.0, 9_990.0),
        (10_000.0, 10_000.0),
    ] {
        let direct = n * f64::ln(m) - m - ln_gamma(n + 1.0);
        let got = ln_poisson_count(n, m);
        // The direct form carries rounding of about 1e-16 of its largest
        // term, n ln m.
        let tolerance = 1e-14 * (1.0 + n * f64::ln(m).abs());
        assert!(
            (got - direct).abs() <= tolerance,
            "{n} {m}: {got} against {direct}"
        );
    }
    assert_eq!(ln_poisson_count(0.0, 2.5), -2.5);
    // At n = m = 10000 the probability is 1 / sqrt(2π n) to O(1 / n).
    let at_mode = ln_poisson_count(10_000.0, 10_000.0);
    let stirling = -0.5 * (2.0 * std::f64::consts::PI * 10_000.0).ln() - 1.0 / 120_000.0;
    assert!((at_mode - stirling).abs() < 1e-12, "{at_mode}");
}

#[test]
fn parameter_names_follow_the_family_and_dispersion() {
    let ratio = ratio_panel();
    let counts = count_panel();
    let default = LogisticCredibility::new().parameter_names(&ratio);
    assert_eq!(
        default,
        [
            "complement.intercept",
            "complement.log_exposure",
            "z.intercept",
            "z.log_lookback_exposure",
            "log_shape",
            "decay.intercept"
        ]
    );
    let by_exposure = LogisticCredibility::new()
        .dispersion(Dispersion::ByExposure)
        .parameter_names(&ratio);
    assert_eq!(
        by_exposure[4..],
        ["log_shape", "log_shape.log_exposure", "decay.intercept"]
    );
    let poisson = LogisticCredibility::new()
        .family(LikelihoodFamily::Poisson)
        .parameter_names(&counts);
    assert!(!poisson.iter().any(|n| n.starts_with("log_shape")));
    assert_eq!(poisson.len(), 5);
}

#[test]
fn invalid_family_specifications_fail() {
    let ratio = ratio_panel();
    let counts = count_panel();
    let err = |m: LogisticCredibility, p: &ExperiencePanel| m.fit(p).unwrap_err().to_string();
    for power in [1.0, 2.0, 0.5, f64::NAN] {
        let e = err(
            LogisticCredibility::new().family(LikelihoodFamily::Tweedie { power }),
            &ratio,
        );
        assert!(e.contains("1 < p < 2"), "{e}");
    }
    let e = err(
        LogisticCredibility::new()
            .family(LikelihoodFamily::Poisson)
            .dispersion(Dispersion::ByExposure),
        &counts,
    );
    assert!(e.contains("no dispersion"), "{e}");
    for family in [
        LikelihoodFamily::Poisson,
        LikelihoodFamily::NegativeBinomial,
    ] {
        let e = err(LogisticCredibility::new().family(family), &ratio);
        assert!(e.contains("ExperienceInput::Count"), "{e}");
    }
    // The gamma still refuses the zero response; the Tweedie takes it.
    let e = err(LogisticCredibility::new(), &ratio);
    assert!(e.contains("positive response"), "{e}");
    assert!(
        LogisticCredibility::new()
            .family(LikelihoodFamily::Tweedie { power: 1.5 })
            .fit(&ratio)
            .is_ok()
    );
    assert!(LikelihoodFamily::parse("tweedie", None).is_err());
    assert!(LikelihoodFamily::parse("gamma", Some(1.5)).is_err());
    assert_eq!(
        LikelihoodFamily::parse("tweedie", Some(1.4)).unwrap(),
        LikelihoodFamily::Tweedie { power: 1.4 }
    );
    assert_eq!(
        Dispersion::parse("by_exposure").unwrap(),
        Dispersion::ByExposure
    );
    assert!(Dispersion::parse("exposure").is_err());
}

#[test]
fn count_likelihoods_are_the_densities_with_unit_weights() {
    let counts = count_panel();
    let n = counts.counts().unwrap();
    for (family, omega) in [
        (LikelihoodFamily::Poisson, 1.0),
        (LikelihoodFamily::NegativeBinomial, 0.3),
    ] {
        let model = LogisticCredibility::new()
            .family(family)
            .weight_exponent(omega);
        let p = model.parameter_names(&counts).len();
        let theta: Vec<f64> = (0..p).map(|j| -1.5 + 0.2 * j as f64).collect();
        let ll = model.log_likelihood(&counts, &theta).unwrap();
        // Independent: the rates from `components`, densities from
        // `prospicio-prob`, every training row with positive exposure at
        // weight 1.
        let c = model.components(&counts, &theta, None).unwrap();
        let mut expected = 0.0;
        for i in 0..counts.n_rows() {
            if !(counts.is_train()[i] && counts.exposure()[i] > 0.0) {
                continue;
            }
            let m = counts.exposure()[i] * c.rate[i];
            let k = n[i] as u64;
            expected += match family {
                LikelihoodFamily::Poisson => Poisson::new(m).unwrap().pmf(k).ln(),
                _ => {
                    let size = theta[model
                        .parameter_names(&counts)
                        .iter()
                        .position(|s| s == "log_shape")
                        .unwrap()]
                    .exp();
                    NegativeBinomial::new(size, m / size).unwrap().pmf(k).ln()
                }
            };
        }
        assert!(
            (ll - expected).abs() <= 1e-9 * expected.abs(),
            "{family:?}: {ll} against {expected}"
        );
    }
}

#[test]
fn dispersion_by_exposure_gives_each_row_its_shape() {
    let panel = build(
        ExperienceInput::Ratio,
        |r| if r.3 == 0.0 { 0.55 } else { r.3 },
    );
    let model = LogisticCredibility::new()
        .dispersion(Dispersion::ByExposure)
        .weight_exponent(0.0);
    let names = model.parameter_names(&panel);
    let mut theta: Vec<f64> = vec![0.0; names.len()];
    let set = |t: &mut Vec<f64>, name: &str, v: f64| {
        t[names.iter().position(|n| n == name).unwrap()] = v;
    };
    set(&mut theta, "complement.intercept", -0.3);
    set(&mut theta, "z.intercept", -0.5);
    set(&mut theta, "z.log_lookback_exposure", 0.4);
    set(&mut theta, "log_shape", 0.5);
    set(&mut theta, "log_shape.log_exposure", 0.6);
    set(&mut theta, "decay.intercept", 1.0);
    let ll = model.log_likelihood(&panel, &theta).unwrap();
    let c = model.components(&panel, &theta, None).unwrap();
    let mut expected = 0.0;
    for i in 0..panel.n_rows() {
        if !(panel.is_train()[i] && panel.exposure()[i] > 0.0) {
            continue;
        }
        let centre = panel.standardization().log_exposure.mean;
        let shape = (0.5 + 0.6 * (panel.exposure()[i].ln() - centre)).exp();
        expected += Gamma::new(shape, c.rate[i] / shape)
            .unwrap()
            .ln_pdf(panel.response()[i]);
    }
    assert!(
        (ll - expected).abs() <= 1e-9 * expected.abs(),
        "{ll} against {expected}"
    );
}

#[test]
fn predictive_intervals_and_coverage() {
    let counts = count_panel();
    let fit = LogisticCredibility::new()
        .family(LikelihoodFamily::NegativeBinomial)
        .fit(&counts)
        .unwrap();
    let p = fit.predictive(&counts, 0.9, None).unwrap();
    assert_eq!(p.target, "count");
    for i in 0..counts.n_rows() {
        assert!(p.lower[i] <= p.mean[i].ceil() && p.mean[i].floor() <= p.upper[i]);
        assert_eq!(p.lower[i].fract(), 0.0);
        let size = p.shape[i];
        let d = NegativeBinomial::new(size, p.mean[i] / size).unwrap();
        assert_eq!(p.upper[i], d.quantile(0.95).unwrap() as f64);
    }
    let q = fit
        .predictive_quantiles(&counts, &[0.05, 0.5, 0.95], None)
        .unwrap();
    assert_eq!(q.len(), 3 * counts.n_rows());
    assert_eq!(q[0], p.lower[0]);
    assert_eq!(q[2], p.upper[0]);
    let all = vec![true; counts.n_rows()];
    let cov = fit.coverage(&counts, &all, 0.9, None).unwrap();
    let hits = (0..counts.n_rows())
        .filter(|&i| p.lower[i] <= p.observed[i] && p.observed[i] <= p.upper[i])
        .count();
    assert_eq!(cov.n, counts.n_rows());
    assert_eq!(cov.covered, hits);
    assert_eq!(cov.bands.len(), 2);
    assert_eq!(cov.bands.iter().map(|b| b.n).sum::<usize>(), cov.n);
    assert!(fit.predictive(&counts, 1.0, None).is_err());
    assert!(fit.coverage(&counts, &all[1..], 0.9, None).is_err());

    // The gamma: a continuous interval at the row's shape and rate.
    let ratio = build(
        ExperienceInput::Ratio,
        |r| if r.3 == 0.0 { 0.55 } else { r.3 },
    );
    let fit = LogisticCredibility::new().fit(&ratio).unwrap();
    let p = fit.predictive(&ratio, 0.95, None).unwrap();
    let shape = fit.dispersion_coefficients().unwrap().0.exp();
    for i in 0..ratio.n_rows() {
        let d = Gamma::new(shape, fit.components().rate[i] / shape).unwrap();
        assert!((p.lower[i] - d.quantile(0.025).unwrap()).abs() <= 1e-12 * p.lower[i]);
        assert_eq!(p.shape[i], shape);
    }

    // The Poisson: ends are the smallest counts whose distribution function,
    // summed here term by term, reaches each tail probability.
    let fit = LogisticCredibility::new()
        .family(LikelihoodFamily::Poisson)
        .fit(&counts)
        .unwrap();
    let p = fit.predictive(&counts, 0.9, None).unwrap();
    assert!(p.shape.iter().all(|s| s.is_nan()));
    for i in 0..counts.n_rows() {
        let m = p.mean[i];
        let end = |prob: f64| {
            let (mut k, mut term, mut cdf) = (0.0, (-m).exp(), (-m).exp());
            while cdf < prob {
                k += 1.0;
                term *= m / k;
                cdf += term;
            }
            k
        };
        assert_eq!((p.lower[i], p.upper[i]), (end(0.05), end(0.95)), "row {i}");
    }

    // The Tweedie: the zero response trains; the lower end is 0 exactly
    // when the atom at 0, exp(-μ^(2-p) / (φ (2-p))), exceeds the lower tail,
    // and otherwise the distribution function reaches the tail there.
    let ratio = ratio_panel();
    let power = 1.5;
    let fit = LogisticCredibility::new()
        .family(LikelihoodFamily::Tweedie { power })
        .dispersion(Dispersion::ByExposure)
        .fit(&ratio)
        .unwrap();
    let p = fit.predictive(&ratio, 0.95, None).unwrap();
    assert_eq!(p.target, "response");
    let (mut zero_lower, mut positive_lower) = (0, 0);
    for i in 0..ratio.n_rows() {
        let (mu, phi) = (p.mean[i], 1.0 / p.shape[i]);
        let atom = (-mu.powf(2.0 - power) / (phi * (2.0 - power))).exp();
        let d = Tweedie::new(mu, phi, power).unwrap();
        if atom >= 0.025 {
            assert_eq!(p.lower[i], 0.0, "row {i}: atom {atom}");
            zero_lower += 1;
        } else {
            assert!(p.lower[i] > 0.0, "row {i}");
            assert!((d.cdf(p.lower[i]) - 0.025).abs() < 1e-6, "row {i}");
            positive_lower += 1;
        }
        assert!((d.cdf(p.upper[i]) - 0.975).abs() < 1e-6, "row {i}");
    }
    assert!(zero_lower + positive_lower == ratio.n_rows());
}

#[test]
fn profile_interval_brackets_the_estimate_and_refuses_what_it_cannot_establish() {
    let counts = count_panel();
    let fit = LogisticCredibility::new()
        .family(LikelihoodFamily::Poisson)
        .decay_features(None)
        .fit(&counts)
        .unwrap();
    let iv = fit.profile_interval(&counts, "z.intercept", 0.95).unwrap();
    assert!(iv.lower <= iv.estimate && iv.estimate <= iv.upper, "{iv:?}");
    assert!(!iv.weighted);
    // At each closed end the profile log-likelihood is 1.92 below the maximum.
    for (end, open) in [(iv.lower, iv.lower_open), (iv.upper, iv.upper_open)] {
        if open {
            continue;
        }
        let restricted = fit
            .model()
            .clone()
            .fix("z.intercept", end)
            .fit(&counts)
            .unwrap();
        let drop = fit.log_likelihood() - restricted.log_likelihood();
        assert!(
            (drop - 1.920_729_410_347_062).abs() < 1e-4,
            "drop {drop} at {end}"
        );
    }
    let e = fit
        .profile_interval(&counts, "log_shape", 0.95)
        .unwrap_err()
        .to_string();
    assert!(e.contains("not a parameter"), "{e}");
    let map = LogisticCredibility::new()
        .family(LikelihoodFamily::Poisson)
        .priors(LogisticCredibilityPriors::listing_4())
        .fit(&counts)
        .unwrap();
    let e = map
        .profile_interval(&counts, "z.intercept", 0.95)
        .unwrap_err()
        .to_string();
    assert!(e.contains("priors"), "{e}");
    let other = ratio_panel();
    assert!(fit.profile_interval(&other, "z.intercept", 0.95).is_err());
}

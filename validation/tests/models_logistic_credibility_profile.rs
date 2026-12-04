//! Profile-likelihood intervals of logistic credibility and the
//! identification of the dispersion slope in its likelihood-ratio test
//! (#1235), on small public panels whose likelihoods are written out here:
//! finite closed ends on unbounded parameters, ends checked by independent
//! refits, open ends where the data do not bound a parameter, refusal of a
//! panel other than the training one, refits stopped early, and a dispersion
//! slope that no row's exposure identifies.

use prospicio_glm::logistic_credibility::{
    Complement, Dispersion, ExperienceInput, ExperiencePanel, ExperiencePanelOptions,
    FeatureDesign, LikelihoodFamily, LogisticCredibility, LogisticCredibilityBounds,
};
use prospicio_math::special::ln_gamma;

/// Half the 95% chi-square quantile on one degree of freedom.
const HALF_CHI2_95: f64 = 1.920_729_410_347_062;

/// Eighty one-period accounts, all training rows in one period: ratios
/// 0.5, 0.5, 1.5, 1.5 repeated and exposures 1, `e1` repeated, so each
/// exposure has one ratio of each kind.
fn one_period_panel(e1: f64) -> ExperiencePanel {
    one_period_panel_of(80, e1)
}

fn one_period_panel_of(n: usize, e1: f64) -> ExperiencePanel {
    let accounts: Vec<String> = (0..n).map(|i| format!("a{i:02}")).collect();
    let periods = vec![2000_i64; n];
    let exposure: Vec<f64> = (0..n).map(|i| if i % 2 == 0 { 1.0 } else { e1 }).collect();
    let ratios: Vec<f64> = (0..n).map(|i| [0.5, 0.5, 1.5, 1.5][i % 4]).collect();
    ExperiencePanel::new(
        &accounts,
        &periods,
        &exposure,
        &ratios,
        ExperienceInput::Ratio,
        &vec![true; n],
        ExperiencePanelOptions::new(),
    )
    .unwrap()
}

/// The gamma with complement 1, no history to blend and unit weights: the
/// only estimated parameters are the dispersion's.
fn gamma_model(n: usize, dispersion: Dispersion) -> LogisticCredibility {
    LogisticCredibility::new()
        .complement(Complement::Fixed(vec![1.0; n]))
        .z_features(FeatureDesign::intercept_only())
        .decay_features(None)
        .fix("z.intercept", 0.0)
        .weight_exponent(0.0)
        .dispersion(dispersion)
        .bounds(LogisticCredibilityBounds::unbounded())
}

/// The gamma log-likelihood of ratios with mean 1 at log shape `s`:
/// `Σ [a ln a - ln Γ(a) + (a - 1) ln y - a y]`, `a = exp(s)`.
fn gamma_ll(ratios: &[f64], log_shape: impl Fn(usize) -> f64) -> f64 {
    ratios
        .iter()
        .enumerate()
        .map(|(i, &y)| {
            let a = log_shape(i).exp();
            a * a.ln() - ln_gamma(a) + (a - 1.0) * y.ln() - a * y
        })
        .sum()
}

#[test]
fn logistic_credibility_profile_of_an_unbounded_shape_has_finite_closed_ends() {
    let panel = one_period_panel(std::f64::consts::E);
    let n = panel.n_rows();
    let fit = gamma_model(n, Dispersion::Constant).fit(&panel).unwrap();
    assert!(fit.converged());
    let j = fit.names().iter().position(|s| s == "log_shape").unwrap();
    let estimate = fit.params()[j];
    assert!((estimate - 1.290417).abs() < 1e-6, "log shape {estimate}");
    let iv = fit.profile_interval(&panel, "log_shape", 0.95).unwrap();
    assert!(!iv.lower_open && !iv.upper_open, "{iv:?}");
    assert!((iv.lower - 0.979711).abs() < 1e-5, "{iv:?}");
    assert!((iv.upper - 1.574155).abs() < 1e-5, "{iv:?}");
    assert!(iv.evaluations > 0);
    // The ends against the likelihood written out here, and against refits
    // with the shape fixed there.
    let ratios = panel.response().to_vec();
    let top = gamma_ll(&ratios, |_| estimate);
    assert!((top - fit.log_likelihood()).abs() < 1e-9 * top.abs());
    for end in [iv.lower, iv.upper] {
        let drop = top - gamma_ll(&ratios, |_| end);
        assert!((drop - HALF_CHI2_95).abs() < 1e-5, "drop {drop} at {end}");
        let refit = gamma_model(n, Dispersion::Constant)
            .fix("log_shape", end)
            .fit(&panel)
            .unwrap();
        let drop = fit.log_likelihood() - refit.log_likelihood();
        assert!((drop - HALF_CHI2_95).abs() < 1e-5, "refit drop {drop} at {end}");
    }
}

#[test]
fn logistic_credibility_profile_of_the_dispersion_slope_and_its_training_panel() {
    let panel = one_period_panel(std::f64::consts::E);
    let n = panel.n_rows();
    let model = gamma_model(n, Dispersion::ByExposure);
    let fit = model.clone().fit(&panel).unwrap();
    assert!(fit.converged());
    let iv = fit
        .profile_interval(&panel, "log_shape.log_exposure", 0.95)
        .unwrap();
    assert!(!iv.lower_open && !iv.upper_open, "{iv:?}");
    assert!(iv.estimate.abs() < 1e-6, "{iv:?}");
    assert!((iv.lower + 0.596877).abs() < 1e-5, "{iv:?}");
    assert!((iv.upper - 0.596877).abs() < 1e-5, "{iv:?}");
    for end in [iv.lower, iv.upper] {
        let refit = model
            .clone()
            .fix("log_shape.log_exposure", end)
            .fit(&panel)
            .unwrap();
        let drop = fit.log_likelihood() - refit.log_likelihood();
        assert!((drop - HALF_CHI2_95).abs() < 1e-5, "refit drop {drop} at {end}");
    }
    // A panel with exposures 1 and e³ has the same log-likelihood at the
    // fitted slope 0, but other rows: it is refused, not profiled (it gave
    // ±0.198959).
    let other = one_period_panel(3f64.exp());
    let e = fit
        .profile_interval(&other, "log_shape.log_exposure", 0.95)
        .unwrap_err()
        .to_string();
    assert!(e.contains("not the fit's training panel"), "{e}");
}

#[test]
fn logistic_credibility_profile_is_open_where_the_data_do_not_bound_the_parameter() {
    // Every exposure 1: the centred dispersion entry ln E - m is 0 on every
    // row, so the slope moves no density and its profile is flat. Unbounded,
    // both ends are open at infinity; under the default bounds, at them.
    let panel = one_period_panel(1.0);
    let n = panel.n_rows();
    let fit = gamma_model(n, Dispersion::ByExposure).fit(&panel).unwrap();
    assert!(fit.converged());
    let iv = fit
        .profile_interval(&panel, "log_shape.log_exposure", 0.95)
        .unwrap();
    assert!(iv.lower_open && iv.upper_open, "{iv:?}");
    assert_eq!((iv.lower, iv.upper), (f64::NEG_INFINITY, f64::INFINITY));
    assert!(iv.evaluations > 0);
    let mut bounded = gamma_model(n, Dispersion::ByExposure);
    bounded.bounds = LogisticCredibilityBounds::default();
    let fit = bounded.fit(&panel).unwrap();
    let iv = fit
        .profile_interval(&panel, "log_shape.log_exposure", 0.95)
        .unwrap();
    assert!(iv.lower_open && iv.upper_open, "{iv:?}");
    assert_eq!((iv.lower, iv.upper), (-3.0, 3.0));
    // Bounds far beyond the search's reach for an unbounded side
    // (`1e6 (1 + |estimate|)`) are still the ends: the search runs to them
    // (it returned ±∞).
    let mut far = gamma_model(n, Dispersion::ByExposure);
    far.bounds.log_shape_slope = (-1e9, 1e9);
    let fit = far.fit(&panel).unwrap();
    let iv = fit
        .profile_interval(&panel, "log_shape.log_exposure", 0.95)
        .unwrap();
    assert!(iv.lower_open && iv.upper_open, "{iv:?}");
    assert_eq!((iv.lower, iv.upper), (-1e9, 1e9));
    // One side bounded, the other not.
    let mut half = gamma_model(n, Dispersion::ByExposure);
    half.bounds.log_shape_slope = (-1e9, f64::INFINITY);
    let iv = half
        .fit(&panel)
        .unwrap()
        .profile_interval(&panel, "log_shape.log_exposure", 0.95)
        .unwrap();
    assert!(iv.lower_open && iv.upper_open, "{iv:?}");
    assert_eq!((iv.lower, iv.upper), (-1e9, f64::INFINITY));
}

#[test]
fn logistic_credibility_profile_continues_refits_stopped_early() {
    // The Poisson complement slope and intercept have different profiles on
    // these four accounts. The check below fixes the slope and optimizes
    // the intercept. Its upper endpoint reaches the default slope bound.
    let accounts: Vec<String> = ["a", "b", "c", "d"].iter().map(|s| s.to_string()).collect();
    let exposure = [1.0, 10000.0, 1.0, 10000.0];
    let panel = ExperiencePanel::new(
        &accounts,
        &[2000; 4],
        &exposure,
        &exposure,
        ExperienceInput::Count,
        &[true; 4],
        ExperiencePanelOptions::new(),
    )
    .unwrap();
    let model = LogisticCredibility::new()
        .family(LikelihoodFamily::Poisson)
        .z_features(FeatureDesign::intercept_only())
        .decay_features(None)
        .fix("z.intercept", 0.0)
        .starts(1, 48);
    let reference = model.clone().fit(&panel).unwrap();
    assert!(reference.converged());
    let name = "complement.log_exposure";
    let want = reference.profile_interval(&panel, name, 0.95).unwrap();
    // The profile at v: the complement intercept maximised by golden
    // section over [-5, 5], from the log-likelihood at given parameters.
    let profile = |v: f64| {
        let ll = |c0: f64| model.log_likelihood(&panel, &[c0, v, 0.0]).unwrap();
        let (mut a, mut b) = (-5.0f64, 5.0f64);
        let g = 0.5 * (5f64.sqrt() - 1.0);
        for _ in 0..200 {
            let (m1, m2) = (b - g * (b - a), a + g * (b - a));
            if ll(m1) < ll(m2) {
                a = m1;
            } else {
                b = m2;
            }
        }
        ll(0.5 * (a + b))
    };
    assert_eq!(
        reference.names(),
        ["complement.intercept", "complement.log_exposure", "z.intercept"]
    );
    let target = reference.log_likelihood() - HALF_CHI2_95;
    assert!(!want.lower_open && want.upper_open, "{want:?}");
    assert!((want.lower + 0.651005).abs() < 1e-5, "{want:?}");
    assert!((profile(want.lower) - target).abs() < 1e-5);
    // This fixed slope is outside its 95% interval.
    assert!(profile(-0.8692) < target - 2.0);
    // Open at the default bound 1: the profile is still above the threshold.
    assert_eq!(want.upper, 1.0);
    assert!(profile(1.0) > target + 0.1);
    let mut short = model.clone();
    short.max_iterations = 1;
    let fit = short.fit(&panel).unwrap();
    assert!(fit.converged(), "the full fit converges in one iteration");
    let got = fit.profile_interval(&panel, name, 0.95).unwrap();
    for (a, b) in [(got.lower, want.lower), (got.upper, want.upper)] {
        assert!((a - b).abs() < 1e-5, "{got:?} against {want:?}");
    }
    assert_eq!(
        (got.lower_open, got.upper_open),
        (want.lower_open, want.upper_open)
    );
}

#[test]
fn logistic_credibility_lrt_refuses_a_dispersion_slope_no_exposure_identifies() {
    let constant_vs_slope = |e1: f64| {
        let panel = one_period_panel(e1);
        let n = panel.n_rows();
        let full = gamma_model(n, Dispersion::ByExposure).fit(&panel).unwrap();
        let restricted = gamma_model(n, Dispersion::Constant).fit(&panel).unwrap();
        (
            full.likelihood_ratio_test(&restricted),
            // The free slope on the restricted side.
            restricted.likelihood_ratio_test(&full),
        )
    };
    // Every exposure 1: refused on either side (it reported 1 df, p near 1).
    let (full_side, restricted_side) = constant_vs_slope(1.0);
    let e = full_side.unwrap_err().to_string();
    assert!(e.contains("moves no shape"), "{e}");
    let e = restricted_side.unwrap_err().to_string();
    assert!(e.contains("moves no shape"), "{e}");
    // A nearby panel whose exposures differ identifies the slope: one
    // degree of freedom.
    let (full_side, _) = constant_vs_slope(1.001);
    let t = full_side.unwrap();
    assert_eq!(t.df, 1);

    // A fixed slope is an offset: on equal exposures it changes no shape,
    // so a free complement level with the slope fixed at 0.3 nests the
    // complement fixed at 1 with constant shape; where exposures differ the
    // offset moves the shapes and the families are not nested.
    let offset_test = |e1: f64| {
        let panel = one_period_panel(e1);
        let base = |dispersion| {
            LogisticCredibility::new()
                .complement(Complement::LogLinear(FeatureDesign::intercept_only()))
                .z_features(FeatureDesign::intercept_only())
                .decay_features(None)
                .fix("z.intercept", 0.0)
                .weight_exponent(0.0)
                .dispersion(dispersion)
                .bounds(LogisticCredibilityBounds::unbounded())
        };
        let full = base(Dispersion::ByExposure)
            .fix("log_shape.log_exposure", 0.3)
            .fit(&panel)
            .unwrap();
        let restricted = base(Dispersion::Constant)
            .fix("complement.intercept", 0.0)
            .fit(&panel)
            .unwrap();
        full.likelihood_ratio_test(&restricted)
    };
    let t = offset_test(1.0).unwrap();
    assert_eq!(t.df, 1);
    let e = offset_test(std::f64::consts::E).unwrap_err().to_string();
    assert!(e.contains("not nested"), "{e}");
}

#[test]
fn logistic_credibility_tweedie_predictive_near_power_2_matches_an_independent_mixture() {
    // Mean 1, shape 20 (dispersion 1/20) and power 1 - 1e-6 from 2: the
    // compound Poisson has λ = 2e7 claims, beyond the old summation cap,
    // whose distribution function and survival function were both 0 there.
    // The reference quantiles are an independent mode-centred Poisson
    // mixture (validation/scripts/tweedie_large_lambda.py).
    let panel = one_period_panel_of(4, std::f64::consts::E);
    let n = panel.n_rows();
    let power = 1.999_999;
    let fit = gamma_model(n, Dispersion::Constant)
        .family(LikelihoodFamily::Tweedie { power })
        .fix("log_shape", 20f64.ln())
        .fit(&panel)
        .unwrap();
    let ones = vec![1.0; n];
    let p = fit.predictive(&panel, 0.95, Some(&ones)).unwrap();
    let q = fit
        .predictive_quantiles(&panel, &[0.025, 0.5, 0.975], Some(&ones))
        .unwrap();
    for i in 0..n {
        assert!((p.mean[i] - 1.0).abs() < 1e-12);
        assert!((p.lower[i] - 0.6108259554).abs() < 1e-9, "{}", p.lower[i]);
        assert!((p.upper[i] - 1.4835426568).abs() < 1e-9, "{}", p.upper[i]);
        assert!((q[3 * i + 1] - 0.98338362921).abs() < 1e-9, "{}", q[3 * i + 1]);
    }
    // Every ratio is 0.5 or 1.5, below and above the interval: none is
    // covered.
    let cov = fit
        .coverage(&panel, &vec![true; n], 0.95, Some(&ones))
        .unwrap();
    assert_eq!(cov.covered, 0);

    // Dispersion 20 at 1 - 1e-5 from 2: the 2.5% quantile is 1.0353e-31,
    // where a search from a linear bracket stopped at 2.9e-16, and the
    // largest double below 2 (λ = 9e16, where a floating-point claim count
    // no longer moves by 1), against the gamma limit. Same reference script.
    for (power, log_shape, quantiles) in [
        (
            1.99999,
            -(20f64.ln()),
            [1.0353067177e-31, 1.1138510905e-05, 1.1343516543e+01],
        ),
        (
            2.0 - 2f64.powi(-52),
            20f64.ln(),
            [0.61082597927, 0.983383621165, 1.48354267858],
        ),
    ] {
        let fit = gamma_model(n, Dispersion::Constant)
            .family(LikelihoodFamily::Tweedie { power })
            .fix("log_shape", log_shape)
            .fit(&panel)
            .unwrap();
        let p = fit.predictive(&panel, 0.95, Some(&ones)).unwrap();
        let q = fit
            .predictive_quantiles(&panel, &[0.025, 0.5, 0.975], Some(&ones))
            .unwrap();
        for i in 0..n {
            assert!((p.lower[i] / quantiles[0] - 1.0).abs() < 1e-8, "{power}: {:e}", p.lower[i]);
            assert!((p.upper[i] / quantiles[2] - 1.0).abs() < 1e-9, "{power}: {}", p.upper[i]);
            for (k, want) in quantiles.iter().enumerate() {
                let got = q[3 * i + k];
                assert!((got / want - 1.0).abs() < 1e-8, "{power}: q{k} {got:e} against {want:e}");
            }
        }
        // At dispersion 20 the ratios 0.5 and 1.5 lie inside the interval;
        // at 1/20 outside it.
        let cov = fit
            .coverage(&panel, &vec![true; n], 0.95, Some(&ones))
            .unwrap();
        assert_eq!(cov.covered, if power < 1.999999 { n } else { 0 }, "{power}");
    }

    // Power 1.5 at dispersion 1e-12: 2e12 claims of gamma shape 1, whose
    // conditional shapes near 2e12 the incomplete gamma's series had
    // stopped short of, so the 95% interval was [0.9999986524,
    // 1.0000019769], which holds 88.71% (F = 0.0889 and 0.9760). The
    // reference quantiles invert the difference-of-Poissons distribution
    // by Fourier inversion (validation/scripts/tweedie_extremes.py, part 3);
    // at the returned ends it gives F = 0.0249999999901 and 0.9750000000048.
    let fit = gamma_model(n, Dispersion::Constant)
        .family(LikelihoodFamily::Tweedie { power: 1.5 })
        .fix("log_shape", 1e12f64.ln())
        .fit(&panel)
        .unwrap();
    let p = fit.predictive(&panel, 0.95, Some(&ones)).unwrap();
    for i in 0..n {
        assert!((p.lower[i] - 0.999_998_040_036_725_8).abs() < 1e-14, "{}", p.lower[i]);
        assert!((p.upper[i] - 1.000_001_959_964_695).abs() < 1e-14, "{}", p.upper[i]);
    }

    // Power 1 + 1e-13 at dispersion 1e-18: the gamma shapes near the peak
    // reach 1e30, where the last bit of θ moves y / θ by about a standard
    // deviation, so the density is NaN. It used to return a finite
    // -1621.8 at y = 1 (the 90-digit sum gives +19.80); the fit now has no
    // finite objective and says so rather than returning a likelihood.
    let unresolved = gamma_model(n, Dispersion::Constant)
        .family(LikelihoodFamily::Tweedie { power: 1.000_000_000_000_1 })
        .fix("log_shape", 1e18f64.ln())
        .fit(&panel);
    match unresolved {
        Err(e) => assert!(e.to_string().contains("finite objective"), "{e}"),
        Ok(f) => assert!(f.log_likelihood().is_nan(), "{}", f.log_likelihood()),
    }
}

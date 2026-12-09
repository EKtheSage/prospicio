//! `fit_targets`: fits of a severity family to target statistics against
//! round figures derived by hand, with no reference file.

use prospicio_prob::severity_fit::Family;
use prospicio_prob::target_fit::{Statistic, Target, fit_targets};
use prospicio_prob::{Distribution, Gamma};

fn near(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol * b.abs()
}

/// A lognormal with mean 100 and coefficient of variation 1 has
/// `w = exp(sdlog^2) = 1 + cv^2 = 2`, so its skewness is
/// `(w + 2) sqrt(w - 1) = 4` and its excess kurtosis
/// `w^4 + 2 w^3 + 3 w^2 - 6 = 16 + 16 + 12 - 6 = 38`.
#[test]
fn the_lognormal_from_a_mean_and_a_cv_has_skewness_4_and_kurtosis_38() {
    let targets = [
        Target::new(Statistic::Mean, 100.0),
        Target::new(Statistic::Cv, 1.0),
    ];
    let fit = fit_targets(Family::Lognormal, &targets, None).unwrap();
    assert!(near(fit.statistic(Statistic::Skewness), 4.0, 1e-9));
    assert!(near(fit.statistic(Statistic::ExcessKurtosis), 38.0, 1e-9));
    assert!(fit.objective() < 1e-20);
}

/// A gamma has skewness `2 cv` and excess kurtosis `6 cv^2`: with
/// `cv = 0.5` they are 1 and 1.5. Fitted to a mean of 100 and a skewness of
/// 1, the gamma has `cv = 0.5`, shape 4 and scale 25.
#[test]
fn the_gamma_from_a_mean_and_a_skewness_has_cv_one_half() {
    let targets = [
        Target::new(Statistic::Mean, 100.0),
        Target::new(Statistic::Skewness, 1.0),
    ];
    let fit = fit_targets(Family::Gamma, &targets, None).unwrap();
    assert!(near(fit.statistic(Statistic::Cv), 0.5, 1e-8));
    assert!(near(fit.statistic(Statistic::ExcessKurtosis), 1.5, 1e-7));
    assert!(near(fit.parameters()[0], 4.0, 1e-7));
    assert!(near(fit.parameters()[1], 25.0, 1e-7));
    let exact = Gamma::from_mean_cv(100.0, 0.5).unwrap();
    assert!(near(fit.dist().variance(), exact.variance(), 1e-8));
}

/// A Weibull has two parameters and two quantile targets fix both: the
/// fitted median and 99th percentile are the targets.
#[test]
fn the_weibull_from_a_median_and_a_99th_percentile_reproduces_both() {
    let targets = [
        Target::new(Statistic::Quantile(0.5), 1000.0),
        Target::new(Statistic::Quantile(0.99), 9000.0),
    ];
    let fit = fit_targets(Family::Weibull, &targets, None).unwrap();
    assert!(near(fit.statistic(Statistic::Quantile(0.5)), 1000.0, 1e-7));
    assert!(near(fit.statistic(Statistic::Quantile(0.99)), 9000.0, 1e-7));
}

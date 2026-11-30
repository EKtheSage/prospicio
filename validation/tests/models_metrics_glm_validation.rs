//! Domain checks of the scoring metrics and the deviance, the GLM's
//! settings, and the GAM's effective degrees of freedom pinned across the
//! change from a full inverse to triangular solves (`[glm-gam-edf-trace]`).

use prospicio_core::{Error, Result};
use prospicio_glm::dglm::DoubleGlm;
use prospicio_glm::gam::{Gam, PSpline, Smoothing, TensorSpline};
use prospicio_glm::glmm::{Glmm, Grouping};
use prospicio_glm::negbin::NegativeBinomialGlm;
use prospicio_glm::net::ElasticNet;
use prospicio_glm::{Dispersion, Glm};
use prospicio_models::{Design, Family, Link, Model, metrics};

fn gam_design() -> (Design, Vec<f64>, Vec<f64>) {
    let n = 120;
    let x: Vec<f64> = (0..n).map(|i| f64::from(i) / f64::from(n - 1)).collect();
    let z: Vec<f64> = (0..n).map(|i| (f64::from(i) * 0.37).sin().abs()).collect();
    let design = Design::new(
        vec!["(Intercept)".into(), "x".into(), "z".into()],
        vec![vec![1.0; n as usize], x.clone(), z.clone()],
    )
    .unwrap();
    let noise = |i: usize| 0.1 * (i as f64 * 1.7).sin();
    let gaussian: Vec<f64> = (0..n as usize)
        .map(|i| (3.0 * x[i]).sin() + z[i] * z[i] + x[i] * x[i] + noise(i))
        .collect();
    let counts: Vec<f64> = (0..n as usize)
        .map(|i| ((1.0 + (3.0 * x[i]).sin() + z[i]).exp() + 3.0 * noise(i)).round().max(0.0))
        .collect();
    (design, gaussian, counts)
}

fn near(a: f64, b: f64, rel: f64) {
    assert!((a - b).abs() <= rel * b.abs(), "{a} against {b}");
}

#[test]
fn gam_edf_is_pinned_across_the_triangular_trace() {
    // Values from the full inverse (`cholesky_inverse`) before the change;
    // the plain path then took p - tr(A^-1 S).
    let (d, g, c) = gam_design();
    let gaussian = || Glm::new(Family::Gaussian, Link::Identity);
    let plain = Gam::new(
        Glm::new(Family::Poisson, Link::Log),
        vec![PSpline::new("x"), PSpline::new("z")],
    )
    .smoothing(Smoothing::Fixed(vec![1.0, 10.0]))
    .fit(&d, &c)
    .unwrap();
    near(plain.edf(), 11.147154843570437, 1e-12);
    let tensor = Gam::new(gaussian(), vec![])
        .tensor(TensorSpline::new(&["x", "z"]))
        .smoothing(Smoothing::Fixed(vec![0.5, 2.0]))
        .fit(&d, &g)
        .unwrap();
    near(tensor.edf(), 4.832586849614096, 1e-12);
    let monotone = Gam::new(
        gaussian(),
        vec![PSpline::increasing("x"), PSpline::new("z")],
    )
    .smoothing(Smoothing::Fixed(vec![1.0, 3.0]))
    .fit(&d, &g)
    .unwrap();
    near(monotone.edf(), 6.266543606377567, 1e-12);
    // A parity pin at a large smoothing parameter, against the full
    // inverse's direct trace.
    let stiff = Gam::new(gaussian(), vec![PSpline::increasing("x")])
        .smoothing(Smoothing::Fixed(vec![1e6]))
        .fit(&d, &g)
        .unwrap();
    near(stiff.edf(), 3.000003426916525, 1e-12);
    // With the smoothing parameters chosen by GCV the stopping point moves
    // with the edf's rounding.
    let gcv = Gam::new(gaussian(), vec![PSpline::new("x"), PSpline::new("z")])
        .fit(&d, &g)
        .unwrap();
    near(gcv.edf(), 7.621504303506027, 1e-6);
    let monotone_gcv = Gam::new(gaussian(), vec![PSpline::increasing("x")])
        .fit(&d, &g)
        .unwrap();
    near(monotone_gcv.edf(), 4.548476008769887, 1e-6);
}

fn glm_design() -> Design {
    Design::new(
        vec!["(Intercept)".into(), "x".into()],
        vec![vec![1.0; 6], vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]],
    )
    .unwrap()
}

const GLM_Y: [f64; 6] = [1.1, 2.9, 5.2, 6.8, 9.1, 11.0];

fn rejects(spec: Glm, name: &str) {
    match spec.fit(&glm_design(), &GLM_Y) {
        Err(Error::InvalidParameter { name: got, .. }) => assert_eq!(got, name),
        other => panic!("{name}: {other:?}"),
    }
}

#[test]
fn glm_settings_are_checked() {
    let base = Glm::new(Family::Gaussian, Link::Identity);
    for tolerance in [f64::NAN, 0.0, -1e-8, f64::INFINITY] {
        rejects(Glm { tolerance, ..base }, "tolerance");
    }
    rejects(
        Glm {
            max_iterations: 0,
            ..base
        },
        "max_iterations",
    );
    for phi in [-2.0, 0.0, f64::NAN, f64::INFINITY] {
        rejects(base.dispersion(Dispersion::Fixed(phi)), "dispersion");
    }
    // The case that once fitted with dispersion -2 and NaN standard errors.
    rejects(
        Glm {
            tolerance: f64::NAN,
            ..base.dispersion(Dispersion::Fixed(-2.0))
        },
        "tolerance",
    );
    let fit = base
        .dispersion(Dispersion::Fixed(2.0))
        .fit(&glm_design(), &GLM_Y)
        .unwrap();
    assert_eq!(fit.dispersion(), 2.0);
    assert!(fit.std_errors().iter().all(|v| v.is_finite() && *v > 0.0));
}

#[test]
fn gam_settings_are_checked() {
    let (d, g, _) = gam_design();
    let fit = |glm: Glm| {
        Gam::new(glm, vec![PSpline::new("x")])
            .smoothing(Smoothing::Fixed(vec![1.0]))
            .fit(&d, &g)
    };
    let base = Glm::new(Family::Gaussian, Link::Identity);
    for (glm, name) in [
        (
            Glm {
                tolerance: f64::NAN,
                ..base
            },
            "tolerance",
        ),
        (
            Glm {
                max_iterations: 0,
                ..base
            },
            "max_iterations",
        ),
        (base.dispersion(Dispersion::Fixed(-1.0)), "dispersion"),
    ] {
        match fit(glm) {
            Err(Error::InvalidParameter { name: got, .. }) => assert_eq!(got, name),
            other => panic!("{name}: {other:?}"),
        }
    }
    assert!(fit(base).is_ok());
}

#[test]
fn deviance_rejects_responses_and_means_outside_the_family() {
    for (family, y, mu) in [
        (Family::InverseGaussian, -1.0, 1.0),
        (Family::Gamma, 0.0, 1.0),
        (Family::Poisson, -1.0, 0.0),
        (Family::Poisson, f64::NAN, 1.0),
        (Family::Gaussian, f64::INFINITY, 1.0),
        (Family::Binomial, 1.5, 0.5),
        (Family::Tweedie { power: 1.5 }, -1.0, 1.0),
        (Family::NegativeBinomial { theta: 2.0 }, -1.0, 1.0),
        (Family::Gamma, 1.0, f64::INFINITY),
    ] {
        assert!(family.unit_deviance(y, mu).is_nan(), "{family:?} {y} {mu}");
        assert!(metrics::deviance(family, &[y], &[mu], None).is_err());
    }
    // Weights must be finite and not negative.
    for w in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(metrics::deviance(Family::Gaussian, &[1.0], &[1.0], Some(&[w])).is_err());
    }
    assert!(metrics::mean_deviance(Family::Gaussian, &[1.0], &[1.0], Some(&[0.0])).is_err());
    assert!(metrics::mean_deviance(Family::Gaussian, &[], &[], None).is_err());
    // Boundary cases that stay defined.
    let d = |f: Family, y: f64, mu: f64| metrics::deviance(f, &[y], &[mu], None).unwrap();
    assert_eq!(d(Family::Poisson, 0.0, 0.0), 0.0);
    assert_eq!(d(Family::Poisson, 1.0, 0.0), f64::INFINITY);
    assert!(d(Family::Poisson, -10.0, 1.0) < 0.0);
    assert_eq!(d(Family::Tweedie { power: 1.5 }, 0.0, 0.0), 0.0);
    assert!(d(Family::Tweedie { power: 1.5 }, 0.0, 2.0) > 0.0);
    assert!(d(Family::Binomial, 0.0, 0.3).is_finite());
    assert!(d(Family::Binomial, 1.0, 0.3).is_finite());
    assert_eq!(d(Family::Binomial, 1.0, 1.0), 0.0);
    assert_eq!(d(Family::Gaussian, -3.0, -1.0), 4.0);
    let weighted =
        metrics::deviance(Family::Gaussian, &[1.0, 3.0], &[2.0, 2.0], Some(&[0.0, 2.0]));
    assert_eq!(weighted.unwrap(), 2.0);
}

#[test]
fn pit_checks_reject_values_outside_the_unit_interval() {
    assert!(metrics::ks_uniform(&[f64::NAN, f64::NAN]).is_err());
    assert!(metrics::ks_uniform(&[0.5, 1.5]).is_err());
    assert!(metrics::ks_uniform(&[-0.1]).is_err());
    assert!((metrics::ks_uniform(&[0.0, 1.0]).unwrap() - 0.5).abs() < 1e-15);
    assert!(metrics::pit_histogram(&[f64::NAN, -1.0, 2.0], 4).is_err());
    assert!(metrics::pit_histogram(&[0.2, f64::NAN], 4).is_err());
    assert!(metrics::pit_histogram(&[2.0], 4).is_err());
    assert_eq!(
        metrics::pit_histogram(&[0.0, 0.3, 1.0], 4).unwrap(),
        vec![1, 1, 0, 1]
    );
    assert!(metrics::pit_from_draws(&[1.0, 2.0], 1.5, 1.5).is_err());
    assert!(metrics::pit_from_draws(&[1.0, f64::NAN], 1.5, 0.5).is_err());
    assert!(metrics::pit_from_draws(&[1.0, 2.0], f64::NAN, 0.5).is_err());
}

#[test]
fn binary_metrics_reject_missing_scores_and_bad_weights() {
    let y = [0.0, 1.0, 1.0];
    let s = [0.2, 0.7, 0.4];
    assert!(metrics::confusion_matrix(&[1.0], &[f64::NAN], 0.5, None).is_err());
    assert!(metrics::confusion_matrix(&[f64::NAN], &[0.6], 0.5, None).is_err());
    assert!(metrics::confusion_matrix(&y, &s, f64::NAN, None).is_err());
    for w in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(metrics::confusion_matrix(&y, &s, 0.5, Some(&[1.0, w, 1.0])).is_err());
        assert!(metrics::roc(&y, &s, Some(&[1.0, w, 1.0])).is_err());
    }
    // The ROC's first threshold, +inf, predicts nothing positive.
    let curve = metrics::roc(&y, &s, None).unwrap();
    let c = metrics::confusion_matrix(&y, &s, curve.thresholds[0], None).unwrap();
    assert_eq!((c.true_positive, c.false_positive), (0.0, 0.0));
    let c = metrics::confusion_matrix(&y, &s, 0.5, None).unwrap();
    assert_eq!(
        (c.true_positive, c.false_negative, c.true_negative),
        (1.0, 1.0, 1.0)
    );
}

#[test]
fn ranking_and_band_metrics_reject_non_finite_amounts() {
    let y = [0.0, 1.0, 2.0, 0.0];
    let p = [0.5, 1.0, 1.5, 0.7];
    let e = [1.0, 1.0, 2.0, 1.0];
    for v in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let with = |mut a: [f64; 4]| {
            a[1] = v;
            a
        };
        assert!(metrics::gini(&with(y), &p, None).is_err());
        assert!(metrics::gini(&y, &p, Some(&with(e))).is_err());
        assert!(metrics::lift(&with(y), &p, None, 2).is_err());
        assert!(metrics::lift(&y, &with(p), None, 2).is_err());
        assert!(metrics::lift(&y, &p, Some(&with(e)), 2).is_err());
        assert!(metrics::double_lift(&with(y), &p, &e, None, 2).is_err());
        assert!(metrics::double_lift(&y, &with(p), &e, None, 2).is_err());
        assert!(metrics::double_lift(&y, &p, &with(e), None, 2).is_err());
        assert!(metrics::double_lift(&y, &p, &e, Some(&with(e)), 2).is_err());
        assert!(metrics::loss_ratio_chart(&with(y), &p, &e, None, 2).is_err());
        assert!(metrics::loss_ratio_chart(&y, &with(p), &e, None, 2).is_err());
        assert!(metrics::loss_ratio_chart(&y, &p, &with(e), None, 2).is_err());
        assert!(metrics::loss_ratio_chart(&y, &p, &e, Some(&with(e)), 2).is_err());
        assert!(metrics::rmse(&with(y), &p).is_err());
        assert!(metrics::mae(&y, &with(p)).is_err());
        assert!(metrics::pinball(&with(y), &p, 0.5, None).is_err());
        assert!(metrics::pinball(&y, &p, 0.5, Some(&with(e))).is_err());
        assert!(metrics::crps(&with(p), 1.0).is_err());
        assert!(metrics::crps(&p, v).is_err());
        assert!(metrics::coverage(&with(y), &p, &e).is_err());
    }
    // An infinite ranking score still ranks; a negative exposure does not.
    assert!(metrics::gini(&y, &[0.5, f64::INFINITY, 1.5, 0.7], None).is_ok());
    assert!(metrics::gini(&y, &p, Some(&[1.0, -1.0, 2.0, 1.0])).is_err());
    assert!(metrics::gini(&y, &p, Some(&[0.0; 4])).is_err());
    // Rates divide by the exposure, so lift and the normalized Gini need it
    // positive.
    let zero = [1.0, 0.0, 2.0, 1.0];
    assert!(metrics::gini(&y, &p, Some(&zero)).is_ok());
    assert!(metrics::normalized_gini(&y, &p, Some(&zero)).is_err());
    assert!(metrics::lift(&y, &p, Some(&zero), 2).is_err());
    assert!(metrics::double_lift(&y, &p, &e, Some(&zero), 2).is_ok());
    assert!(metrics::double_lift(&y, &p, &e, Some(&[0.0; 4]), 2).is_err());
    // One-sided intervals keep their infinite bounds; a missing bound fails.
    let inf = f64::INFINITY;
    assert_eq!(metrics::coverage(&y, &[-inf; 4], &[1.0; 4]).unwrap(), 0.75);
    assert!(metrics::coverage(&y, &[f64::NAN; 4], &[1.0; 4]).is_err());
    assert!(metrics::coverage(&[], &[], &[]).is_err());
    assert!(metrics::rmse(&[], &[]).is_err());
    assert!(metrics::pinball(&y, &p, 0.5, Some(&[0.0; 4])).is_err());
}

#[test]
fn predictive_scores_reject_missing_outcomes_and_bad_dispersion() {
    let f = Family::Gaussian;
    assert!(metrics::log_score(f, &[f64::NAN], &[1.0], 1.0, None).is_err());
    assert!(metrics::log_score(f, &[1.0], &[f64::NAN], 1.0, None).is_err());
    assert!(metrics::log_score(f, &[1.0], &[1.0], f64::NAN, None).is_err());
    assert!(metrics::log_score(f, &[1.0], &[1.0], -1.0, None).is_err());
    assert!(metrics::log_score(f, &[1.0], &[1.0], 1.0, Some(&[-1.0])).is_err());
    assert!(metrics::log_score(f, &[], &[], 1.0, None).is_err());
    assert!(metrics::pit(f, &[f64::NAN], &[1.0], 1.0, None, 0).is_err());
    assert!(metrics::quantile_residuals(f, &[1.0], &[f64::INFINITY], 1.0, None, 0).is_err());
    assert!(metrics::pit(f, &[1.0], &[1.0], 1.0, None, 0).is_ok());
}

/// The parameter an `InvalidParameter` error names.
fn refused<T>(result: Result<T>) -> &'static str {
    match result {
        Err(Error::InvalidParameter { name, .. }) => name,
        Err(e) => panic!("another error: {e}"),
        Ok(_) => panic!("accepted"),
    }
}

#[test]
fn a_zero_weight_adds_nothing_to_the_deviance() {
    // Row 0's deviance is infinite (a count at a zero mean), but its
    // weight is 0: 0 * inf would make the total NaN.
    let y = [1.0, 1.0];
    let mu = [0.0, 1.0];
    let poisson = |w: [f64; 2]| metrics::deviance(Family::Poisson, &y, &mu, Some(&w));
    assert_eq!(poisson([0.0, 1.0]).unwrap(), 0.0);
    assert_eq!(poisson([1.0, 1.0]).unwrap(), f64::INFINITY);
    let mean = metrics::mean_deviance(Family::Poisson, &y, &mu, Some(&[0.0, 2.0]));
    assert_eq!(mean.unwrap(), 0.0);
    // An undefined deviance still fails at weight 0: a missing response is
    // not a degenerate one.
    let zero = Some(&[0.0, 1.0][..]);
    let nan = [f64::NAN, 1.0];
    assert!(metrics::deviance(Family::Gaussian, &nan, &[1.0, 1.0], zero).is_err());
    assert!(metrics::deviance(Family::Gamma, &[0.0, 1.0], &[1.0, 1.0], zero).is_err());
}

#[test]
fn the_roc_thresholds_reproduce_its_points_in_the_confusion_matrix() {
    // Infinite scores are refused, so the first threshold, +inf, predicts
    // nothing positive.
    for bad in [f64::INFINITY, f64::NEG_INFINITY] {
        let s = [bad, 0.0];
        assert_eq!(refused(metrics::roc(&[1.0, 0.0], &s, None)), "score");
        let c = metrics::confusion_matrix(&[1.0, 0.0], &s, 0.5, None);
        assert_eq!(refused(c), "score");
    }
    let y = [1.0, 0.0, 1.0, 0.0, 1.0];
    let s = [1e300, -1e300, 0.4, 0.4, 0.9];
    let w = [1.0, 2.0, 0.5, 1.0, 0.0];
    let curve = metrics::roc(&y, &s, Some(&w)).unwrap();
    assert_eq!(curve.thresholds[0], f64::INFINITY);
    for (k, &t) in curve.thresholds.iter().enumerate() {
        let c = metrics::confusion_matrix(&y, &s, t, Some(&w)).unwrap();
        let tpr = c.true_positive / (c.true_positive + c.false_negative);
        let fpr = c.false_positive / (c.false_positive + c.true_negative);
        let point = (curve.false_positive_rate[k], curve.true_positive_rate[k]);
        assert_eq!((fpr, tpr), point, "threshold {t}");
    }
    // An infinite threshold is kept: -inf predicts every finite score
    // positive.
    let all = metrics::confusion_matrix(&y, &s, f64::NEG_INFINITY, None).unwrap();
    assert_eq!((all.true_positive, all.false_positive), (3.0, 2.0));
    assert_eq!((all.true_negative, all.false_negative), (0.0, 0.0));
}

#[test]
fn glm_estimator_settings_are_checked() {
    let d = glm_design();
    let counts = [1.0, 3.0, 4.0, 7.0, 9.0, 12.0];
    let bad_tolerances = [f64::NAN, 0.0, -1e-8, f64::INFINITY];
    // Negative binomial.
    let nb = NegativeBinomialGlm::new(Link::Log);
    for tolerance in bad_tolerances {
        let spec = NegativeBinomialGlm { tolerance, ..nb };
        assert_eq!(refused(spec.fit(&d, &counts)), "tolerance");
    }
    let spec = NegativeBinomialGlm {
        max_iterations: 0,
        ..nb
    };
    assert_eq!(refused(spec.fit(&d, &counts)), "max_iterations");
    // Double GLM, its dispersion on an intercept.
    let one = Design::new(vec!["(Intercept)".into()], vec![vec![1.0; 6]]).unwrap();
    let dglm = || DoubleGlm::new(Family::Gaussian, Link::Identity);
    for tolerance in bad_tolerances {
        let mut spec = dglm();
        spec.tolerance = tolerance;
        assert_eq!(refused(spec.fit(&d, &one, &GLM_Y)), "tolerance");
    }
    let mut spec = dglm();
    spec.max_iterations = 0;
    assert_eq!(refused(spec.fit(&d, &one, &GLM_Y)), "max_iterations");
    // GLMM.
    let labels = ["a", "a", "b", "b", "c", "c"].map(String::from).to_vec();
    let groups = [Grouping::new("g", labels)];
    for tolerance in bad_tolerances {
        let mut spec = Glmm::new(Family::Poisson);
        spec.tolerance = tolerance;
        assert_eq!(refused(spec.fit(&d, &groups, &counts)), "tolerance");
    }
    let mut spec = Glmm::new(Family::Poisson);
    spec.max_iterations = 0;
    assert_eq!(refused(spec.fit(&d, &groups, &counts)), "max_iterations");
    let no_nodes = Glmm::new(Family::Poisson).quadrature(0);
    assert!(no_nodes.fit(&d, &groups, &counts).is_err());
    // Elastic net.
    let net = || ElasticNet::new(Family::Gaussian, Link::Identity, 0.5, 0.1);
    for tolerance in bad_tolerances {
        let mut spec = net();
        spec.tolerance = tolerance;
        assert_eq!(refused(spec.fit(&d, &GLM_Y)), "tolerance");
    }
    let mut spec = net();
    spec.max_iterations = 0;
    assert_eq!(refused(spec.fit(&d, &GLM_Y)), "max_iterations");
    for alpha in [f64::NAN, -0.1, 1.1] {
        let spec = ElasticNet::new(Family::Gaussian, Link::Identity, alpha, 0.1);
        assert_eq!(refused(spec.fit(&d, &GLM_Y)), "alpha");
    }
    for lambda in [f64::NAN, -1.0, f64::INFINITY] {
        let spec = ElasticNet::new(Family::Gaussian, Link::Identity, 0.5, lambda);
        assert_eq!(refused(spec.fit(&d, &GLM_Y)), "lambda");
        assert_eq!(refused(net().path(&d, &GLM_Y, &[0.1, lambda])), "lambda");
    }
    // Valid settings still fit.
    assert!(net().fit(&d, &GLM_Y).is_ok());
    assert!(dglm().fit(&d, &one, &GLM_Y).is_ok());
    assert!(Glmm::new(Family::Poisson).fit(&d, &groups, &counts).is_ok());
}

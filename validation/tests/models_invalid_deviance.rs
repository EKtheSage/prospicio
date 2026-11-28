use prospicio_models::{Family, metrics};

#[test]
fn invalid_predictions_cannot_win_a_deviance_comparison() {
    for (family, y, mu) in [
        (Family::Gaussian, 1.0, f64::NAN),
        (Family::Poisson, 1.0, -1.0),
        (Family::Poisson, 0.0, -1.0),
        (Family::InverseGaussian, 1.0, -1.0),
        (Family::Binomial, 1.0, 2.0),
    ] {
        assert!(family.unit_deviance(y, mu).is_nan());
        assert!(metrics::deviance(family, &[y], &[mu], None).is_err());
    }
    let d = |y, mu| metrics::deviance(Family::Poisson, &[y], &[mu], None).unwrap();
    assert!((d(1.0, 2.0) - 2.0 * (1.0 - 2.0_f64.ln())).abs() < 1e-14);
    assert_eq!(d(0.0, 0.0), 0.0);
    assert_eq!(d(1.0, 0.0), f64::INFINITY);
    assert!(d(1.0, 1.0 + f64::EPSILON) >= 0.0);
    assert!(d(-10.0, 1.0) < 0.0);
}

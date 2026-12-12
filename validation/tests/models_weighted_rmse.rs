//! Scoring payments and recoveries by magnitude (#1390).
use prospicio_models::{Family, metrics::{mean_deviance, weighted_rmse}};

#[test]
fn actual_increments_weight_both_increments_and_ultimates() {
    let actual = [12.0, -3.0, 0.0, 5.0];
    let amounts = actual.map(f64::abs);
    for (y, pred) in [
        (actual, [15.0, 4.0, 300.0, 1.0]),
        ([99.0, 45.0, 78.0, 40.0], [93.0, 43.0, 4.0, 48.0]),
    ] {
        let want = mean_deviance(Family::Gaussian, &y, &pred, Some(&amounts)).unwrap().sqrt();
        for w in [actual, amounts] {
            let got = weighted_rmse(&y, &pred, &w).unwrap();
            assert!((got - want).abs() < 1e-14);
        }
    }
    let want = mean_deviance(Family::Gaussian, &[5.0, 8.0], &[2.0, 10.0], Some(&[2.0, 3.0])).unwrap().sqrt();
    assert!((weighted_rmse(&[5.0, 8.0], &[2.0, 10.0], &[2.0, 3.0]).unwrap() - want).abs() < 1e-14);
}

#[test]
fn finite_inputs_can_have_overflowing_squares_and_totals() {
    let got = weighted_rmse(&[1e200, -1e200], &[0.0, 0.0], &[1e308, -1e308]).unwrap();
    assert!((got / 1e200 - 1.0).abs() < 1e-14);
    let got = weighted_rmse(&[1e308, 0.0], &[-1e308, 0.0], &[1.0, 3.0]).unwrap();
    assert!((got / 1e308 - 1.0).abs() < 1e-14);
}

#[test]
fn every_row_must_be_finite_and_at_least_one_weight_nonzero() {
    assert!(weighted_rmse(&[], &[], &[]).is_err());
    assert!(weighted_rmse(&[0.0], &[], &[1.0]).is_err());
    assert!(weighted_rmse(&[0.0], &[1.0], &[]).is_err());
    assert!(weighted_rmse(&[0.0], &[1.0], &[-0.0]).is_err());
    assert!(weighted_rmse(&[0.0], &[1.0], &[f64::NAN]).is_err());
    assert!(weighted_rmse(&[0.0, f64::INFINITY], &[0.0; 2], &[1.0, 0.0]).is_err());
}

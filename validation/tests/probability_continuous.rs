//! A callback law with supplied support and statistics, as used by
//! Python's from_scipy. The cdf-only contract has its own Custom tests.

use std::sync::Arc;

use prospicio_prob::{Custom, Distribution, Severity};

#[test]
fn a_signed_uniform_has_raw_moments_but_layers_pay_its_positive_part() {
    let d = Custom::from_continuous(
        "uniform",
        Arc::new(|x| Ok(((1.0 + x) / 2.0).clamp(0.0, 1.0))),
        Arc::new(|x| Ok(((1.0 - x) / 2.0).clamp(0.0, 1.0))),
        Arc::new(|p| Ok(2.0 * p - 1.0)),
        (-1.0, 1.0),
        [0.0, 1.0 / 3.0, 0.0, -1.2],
        false,
    )
    .unwrap();

    assert_eq!(d.lower_bound(), -1.0);
    assert_eq!(d.upper(), 1.0);
    assert!(d.require_non_negative("loss").is_err());
    assert!(!d.is_parallel_safe());
    assert_eq!(d.third_moment(), Some(0.0));
    assert!((d.fourth_moment().unwrap() - 0.2).abs() < 1e-14);
    assert!((d.lev(0.0) + 0.25).abs() < 1e-14);
    assert!((d.layer(f64::INFINITY, 0.0) - 0.25).abs() < 1e-14);
    assert!((d.layer_second_moment(f64::INFINITY, 0.0) - 1.0 / 6.0).abs() < 1e-14);
    assert!((d.layer_third_moment(f64::INFINITY, 0.0) - 0.125).abs() < 1e-14);
    assert_eq!(d.layer(1.0, 1.0), 0.0);
}

#[test]
fn survival_callback_failures_reach_the_caller() {
    let d = Custom::from_continuous(
        "exponential",
        Arc::new(|x| Ok(-(-x).exp_m1())),
        Arc::new(|x| {
            if x >= 10.0 {
                Err("tail calculation failed".to_owned())
            } else {
                Ok((-x).exp())
            }
        }),
        Arc::new(|p| Ok(-(-p).ln_1p())),
        (0.0, f64::INFINITY),
        [1.0, 1.0, 2.0, 6.0],
        false,
    )
    .unwrap();
    assert!(d.layer(1.0, 10.0).is_nan());
    let message = d.error().unwrap();
    assert!(message.contains("survival") && message.contains("tail calculation failed"));
}

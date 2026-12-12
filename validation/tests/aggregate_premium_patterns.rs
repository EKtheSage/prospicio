//! Premium shares weight written and earned patterns. Losses weight paid patterns.
use prospicio_pricing::cashflow::{MonthlyPatterns, PatternDraws};
use prospicio_prob::{PredictiveDistribution, Provenance};

#[test]
fn one_class_is_exact_including_a_partial_earning_horizon() {
    let expected = MonthlyPatterns::new(vec![0.1, 1.0], vec![0.0, 0.6], vec![0.0, 0.2]).unwrap();
    let got = MonthlyPatterns::from_classes(
        &[("A", 9.3)],
        &[("A", &expected.written)],
        &[("A", &expected.earned)],
        expected.paid.clone(),
        false,
    )
    .unwrap();
    assert_eq!(expected, got);
}

#[test]
fn premiums_are_matched_by_class_and_converted_before_blending() {
    for premium in [1.0, 2_f64.powi(1022)] {
        let got = MonthlyPatterns::from_classes(
            &[("fast", 3.0 * premium), ("slow", premium)],
            &[("slow", &[0., 1.]), ("fast", &[1., 0.])],
            &[("fast", &[0.5, 0.5]), ("slow", &[0., 0.5])],
            vec![0.1, 0.9],
            true,
        )
        .unwrap();
        assert_eq!(got.written, [0.75, 1.0]);
        assert_eq!(got.earned, [0.375, 0.875]);
        assert_eq!(got.paid, [0.1, 0.9]);
    }
    let losses = PredictiveDistribution::from_draws(
        vec!["class".into()],
        vec![vec!["slow".into()], vec!["fast".into()]],
        vec![3., 1., 0., 0.],
        Provenance::new("claims"),
    )
    .unwrap();
    let paid = PatternDraws::from_classes_incremental(
        &losses,
        "class",
        &[("fast", &[1., 0.]), ("slow", &[0., 1.])],
        &[3., 1.],
    )
    .unwrap();
    assert_eq!(paid.pattern(0), [0.25, 1.]);
    assert_eq!(paid.pattern(1), [0.75, 1.]);
}

#[test]
fn invalid_premium_mixes_and_class_grids_are_rejected() {
    let both: &[(&str, &[f64])] = &[("A", &[1.]), ("B", &[0.5])];
    let blend = |premiums: &[(&str, f64)], earned: &[(&str, &[f64])]| {
        MonthlyPatterns::from_classes(premiums, both, earned, vec![0.2], false)
    };
    let ok = [("A", 1.), ("B", 0.)];
    assert_eq!(blend(&ok, both).unwrap().written, [1.]);
    for bad in [0., -1., f64::NAN, f64::INFINITY] {
        assert!(blend(&[("A", bad), ("B", 0.)], both).is_err());
    }
    assert!(blend(&[("A", 1.), ("A", 1.)], both).is_err());
    assert!(blend(&ok, &[("A", &[1.]), ("A", &[1.])]).is_err());
    assert!(blend(&ok, &[("A", &[1.]), ("B", &[1., 2.])]).is_err());
    assert!(blend(&ok, &[("A", &[1.]), ("B", &[f64::NAN])]).is_err());
    assert!(blend(&ok, &[("A", &[1.])]).is_err());
}

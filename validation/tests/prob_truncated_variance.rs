use prospicio_prob::{Affine, Beta, Dist, Distribution, Gamma, Pareto, SeverityDist, Truncated};

#[test]
fn narrow_uniform_variance_is_translation_invariant() {
    let uniform =
        SeverityDist::try_from(Dist::from(Beta::new(1.0, 1.0, 2_000_000.0).unwrap())).unwrap();
    for width in [1.0, 10.0] {
        for lower in [0.0, 250_000.0, 1_000_000.0, 1_900_000.0] {
            let band = Truncated::new(uniform.clone(), lower, lower + width).unwrap();
            let want = width * width / 12.0;
            let got = band.variance();
            assert!(
                (got / want - 1.0).abs() < 1e-8,
                "lower {lower}, width {width}: {got}"
            );
        }
    }
}

#[test]
fn lower_truncation_preserves_divergent_variance() {
    let pareto = SeverityDist::try_from(Dist::from(Pareto::new(100.0, 1.5).unwrap())).unwrap();
    let band = Truncated::new(pareto, 500.0, f64::INFINITY).unwrap();
    assert_eq!(band.variance(), f64::INFINITY);
}

#[test]
fn a_window_can_be_wide_relative_to_the_conditional_loss() {
    let exponential = SeverityDist::try_from(Dist::from(Gamma::new(1.0, 1.0).unwrap())).unwrap();
    let shifted = Affine::new(exponential, 1.0, 1_000_000.0).unwrap();
    let band = Truncated::new(
        SeverityDist::try_from(Dist::from(shifted)).unwrap(),
        1_000_000.0,
        1_100_000.0,
    )
    .unwrap();
    // The excluded probability exp(-100000) and its first two moments
    // are below floating-point range. Translation preserves variance 1.
    assert!((band.variance() - 1.0).abs() < 1e-8);
}

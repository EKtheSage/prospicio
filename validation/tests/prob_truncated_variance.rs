use prospicio_prob::{Beta, Dist, Distribution, Pareto, SeverityDist, Truncated};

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

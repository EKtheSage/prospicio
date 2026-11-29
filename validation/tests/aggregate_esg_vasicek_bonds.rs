use prospicio_esg::Vasicek;

#[test]
fn bond_prices_are_continuous_at_low_mean_reversion() {
    let price = |a, b, r| Vasicek::new(a, b, 0.01, r).unwrap().bond_price(r, 1.0);
    assert!((price(1e-10, 0.03, 0.03) - 0.9704617077755176).abs() < 2e-15);
    let limit = (-0.02_f64 + 0.01_f64.powi(2) / 6.0).exp();
    assert!((price(1e-16, 0.04, 0.02) - limit).abs() < 2e-15);
    // High-precision evaluations on both sides of the series cutoff and at ordinary speed.
    for (a, expected) in [
        (0.00999999, 0.9801171975304621),
        (0.01000001, 0.9801171973354978),
        (0.3, 0.9775480574797746),
    ] {
        assert!((price(a, 0.04, 0.02) - expected).abs() < 2e-14);
    }
}

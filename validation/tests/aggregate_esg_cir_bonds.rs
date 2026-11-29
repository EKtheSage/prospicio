use prospicio_esg::Cir;

#[test]
fn cir_prices_retain_the_long_maturity_limit() {
    let fast = Cir::new(25.0, 0.03, 0.1, 0.03).unwrap();
    assert!((fast.bond_price(0.03, 30.0) - 0.406_572_581_151_372_6).abs() < 2e-15);
    assert_eq!(fast.bond_price(0.03, 0.0), 1.0);
    let instant = Cir::new(1e308, 0.03, 0.1, 0.03).unwrap();
    assert!((instant.bond_price(0.03, 30.0) - (-0.9_f64).exp()).abs() < 2e-15);
    let usual = Cir::new(0.3, 0.04, 0.1, 0.02).unwrap();
    assert!((usual.bond_price(0.02, 5.0) - 0.8640068370901055).abs() < 2e-15);
    let almost_deterministic = Cir::new(0.3, 0.04, 1e-160, 0.02).unwrap();
    let integrated_rate = 0.04 * 5.0 + (0.02 - 0.04) * -(-1.5_f64).exp_m1() / 0.3;
    assert!((almost_deterministic.bond_price(0.02, 5.0) - (-integrated_rate).exp()).abs() < 2e-15);
}

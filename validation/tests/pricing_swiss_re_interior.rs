use prospicio_pricing::exposure::{ExposureCurve, Mbbefd};

#[test]
fn inverse_handles_the_interior_maximum_and_its_two_branches() {
    let invert = |share| Mbbefd::swiss_re_for_layer_share(10.0, 10.0, 100.0, share);
    let target = 0.1443005054724928;
    let (curve, c) = invert(target).unwrap();
    assert!((c - 2.0).abs() < 1e-10);
    assert!((curve.layer_share(10.0, 10.0, 100.0).unwrap() - target).abs() < 1e-14);
    // Independent 80-digit evaluation at the stationary point.
    let peak = 0.14625638275182046;
    let (near_peak, c) = invert(peak - 1e-12).unwrap();
    assert!(c < 2.453432660802076);
    assert!((near_peak.layer_share(10.0, 10.0, 100.0).unwrap() - peak + 1e-12).abs() < 1e-14);
    assert!(invert(peak + 1e-9).is_err());
    let tangent = invert(0.14625638275182046).unwrap().0;
    assert!((tangent.layer_share(10.0, 10.0, 100.0).unwrap() - 0.14625638275182046).abs() < 1e-14);
    assert_eq!(invert(0.1).unwrap().1, 0.0);
}

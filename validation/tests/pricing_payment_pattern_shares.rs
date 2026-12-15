//! `PaymentPattern::new` keeps shares that already sum to 1 (#1327): a
//! pattern rebuilt from its own times and shares equals it bit for bit,
//! and shares off 1 by more than rounding are still normalised.

use prospicio_pricing::payout::PaymentPattern;

#[test]
fn a_pattern_rebuilt_from_its_getters_keeps_its_bits() {
    // 0.3 + 0.3 + 0.3 + 0.1 is 0.9999999999999999 in IEEE doubles, so a
    // second division by the sum would move the last bit of the shares.
    let shares = vec![0.3, 0.3, 0.3, 0.1];
    assert_ne!(shares.iter().sum::<f64>(), 1.0);
    let p = PaymentPattern::new(vec![0.5, 1.0, 2.0, 3.0], shares.clone()).unwrap();
    let q = PaymentPattern::new(p.times().to_vec(), p.shares().to_vec()).unwrap();
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(q.shares()), bits(p.shares()));
    assert_eq!(bits(q.times()), bits(p.times()));
    // Shares within 1e-12 of summing to 1 are kept as given.
    assert_eq!(bits(p.shares()), bits(&shares));
}

#[test]
fn shares_off_by_more_than_rounding_are_still_normalised() {
    // Sum 1 + 5e-10: inside the 1e-9 acceptance, outside the 1e-12 keep.
    let shares = vec![0.5, 0.5 + 5e-10];
    let p = PaymentPattern::new(vec![1.0, 2.0], shares.clone()).unwrap();
    let total: f64 = p.shares().iter().sum();
    assert!((total - 1.0).abs() <= 4.0 * f64::EPSILON, "{total}");
    assert_ne!(p.shares()[1], shares[1]);
}

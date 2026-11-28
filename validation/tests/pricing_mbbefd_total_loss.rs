use prospicio_pricing::exposure::Mbbefd;

#[test]
fn total_loss_probability_matches_the_atom_at_one() {
    for (b, g, mass) in [(0.0, 4.0, 1.0), (0.5, 4.0, 0.25), (2.0, 1.0, 1.0)] {
        let curve = Mbbefd::new(b, g).unwrap();
        assert_eq!(curve.total_loss_probability(), mass);
        let jump = curve.cdf(1.0) - curve.cdf(1.0_f64.next_down());
        assert!((jump - mass).abs() < 1e-14);
    }
}

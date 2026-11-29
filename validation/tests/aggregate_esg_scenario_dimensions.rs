use prospicio_esg::{Esg, Step, Vasicek};

#[test]
fn unrepresentable_shapes_return_an_error_before_allocation() {
    let rate = Vasicek::new(0.3, 0.04, 0.01, 0.02).unwrap();
    let monthly = Esg::new(rate);
    let annual = Esg::new(rate).with_step(Step::Annual);
    let no_curve = Esg::new(rate)
        .with_step(Step::Annual)
        .with_maturities(vec![]);
    // Each shape is arithmetically impossible. None needs a large real allocation.
    for result in [
        monthly.simulate(usize::MAX, 1, 1),
        annual.simulate(usize::MAX, 1, 1),
        annual.simulate(1, usize::MAX, 1),
        annual.simulate(1, usize::MAX / 4, 1),
        annual.simulate(1, isize::MAX as usize / 32, 1),
        no_curve.simulate(1, isize::MAX as usize / 8, 1),
    ] {
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("scenario dimensions exceed capacity")
        );
    }
}

#[test]
fn seeded_paths_keep_their_shape_and_streams() {
    let rate = Vasicek::new(0.3, 0.04, 0.01, 0.02).unwrap();
    let esg = Esg::new(rate).with_step(Step::Quarterly);
    let one = esg.simulate(2, 1, 87).unwrap();
    let two = esg.simulate(2, 2, 87).unwrap();
    assert_eq!((two.n_steps(), two.n_sims()), (8, 2));
    for k in 0..=8 {
        assert_eq!(one.short_rate(0, k).unwrap(), two.short_rate(0, k).unwrap());
        assert_eq!(
            one.bond_price(0, k, 7).unwrap(),
            two.bond_price(0, k, 7).unwrap()
        );
    }
    assert_eq!(two.short_rate(1, 0).unwrap(), 0.02);
}

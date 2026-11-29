use prospicio_prob::{Beta, Distribution, Gamma, Mixture, Severity};

#[test]
fn probability_one_reaches_the_largest_component_endpoint() {
    let uniform =
        |end| -> Box<dyn Severity + Send + Sync> { Box::new(Beta::new(1.0, 1.0, end).unwrap()) };
    let one = Mixture::new(vec![(1.0, uniform(1000.0))]).unwrap();
    assert_eq!(one.quantile(1.0).unwrap(), 1000.0);
    for (first, last) in [(100.0, 1000.0), (1000.0, 100.0)] {
        let mixture = Mixture::new(vec![(0.75, uniform(first)), (0.25, uniform(last))]).unwrap();
        assert_eq!(mixture.quantile(1.0).unwrap(), 1000.0);
        assert!(mixture.cdf(999.0) < 1.0);
        assert_eq!(mixture.cdf(1000.0), 1.0);
    }
    let unbounded = Mixture::new(vec![
        (0.99, uniform(1000.0)),
        (0.01, Box::new(Gamma::new(2.0, 1.0).unwrap())),
    ])
    .unwrap();
    assert_eq!(unbounded.quantile(1.0).unwrap(), f64::INFINITY);
}

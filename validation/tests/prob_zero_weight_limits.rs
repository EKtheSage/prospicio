use prospicio_prob::{Dist, Distribution, Pareto, PolicyLimits, Severity, SeverityDist};

#[test]
fn zero_weight_uncapped_policies_do_not_change_the_capped_loss() {
    let base = SeverityDist::try_from(Dist::from(Pareto::new(100.0, 1.5).unwrap())).unwrap();
    let profile = |limits, weights| PolicyLimits::new(base.clone(), limits, weights).unwrap();
    let capped = profile(vec![1000.0], vec![1.0]);
    let padded = profile(vec![50.0, 1000.0, f64::INFINITY], vec![0.0, 1.0, 0.0]);
    // Integrate S(x) and 2x S(x) up to 1000, with S(x) = (100/x)^1.5 above 100.
    let mean = 100.0 + 200.0 * (1.0 - 0.1_f64.sqrt());
    let second = 10000.0 + 4000.0 * (1000.0_f64.sqrt() - 10.0);
    for loss in [&capped, &padded] {
        assert!((loss.mean() - mean).abs() < 1e-10);
        assert!((loss.variance() - (second - mean * mean)).abs() < 1e-8);
        assert_eq!(loss.quantile(1.0).unwrap(), 1000.0);
    }
    for x in [50.0, 500.0, 1000.0] {
        assert_eq!(padded.cdf(x), capped.cdf(x));
        assert_eq!(padded.survival(x), capped.survival(x));
        assert_eq!(
            padded.layer_second_moment(f64::INFINITY, x),
            capped.layer_second_moment(f64::INFINITY, x)
        );
    }
    let uncapped = profile(vec![1000.0, f64::INFINITY], vec![0.9, 0.1]);
    assert_eq!(uncapped.variance(), f64::INFINITY);
    assert_eq!(uncapped.quantile(1.0).unwrap(), f64::INFINITY);

    let heavy = SeverityDist::try_from(Dist::from(Pareto::new(100.0, 0.5).unwrap())).unwrap();
    let heavy = PolicyLimits::new(heavy, vec![1000.0, f64::INFINITY], vec![0.9, 0.1]).unwrap();
    assert_eq!(heavy.mean(), f64::INFINITY);
    assert_eq!(heavy.variance(), f64::INFINITY);
}

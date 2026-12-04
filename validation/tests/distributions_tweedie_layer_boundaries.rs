use prospicio_prob::{Dist, Severity, SeverityDist, Tweedie, evt::Gpd};

#[test]
fn analytic_layer_and_probability_boundaries() {
    let inf = f64::INFINITY;
    for (mu, phi, power) in [
        (1.0, 1e-17, 1.000_000_000_000_1),
        (1.0, 1e-11, 1.000_000_001),
        (3.0, 2.0, 1.5),
    ] {
        let model = Tweedie::new(mu, phi, power).unwrap();
        let erased = SeverityDist::try_from(Dist::Tweedie(model)).unwrap();
        for d in [&model as &dyn Severity, &erased] {
            assert_eq!(d.cdf(inf), 1.0);
            assert_eq!(d.survival(inf), 0.0);
            for (limit, attachment) in [(0.0, 0.0), (0.0, 2.0), (2.0, inf), (inf, inf)] {
                assert_eq!(d.layer(limit, attachment), 0.0);
                assert_eq!(d.layer_second_moment(limit, attachment), 0.0);
                assert_eq!(d.layer_variance(limit, attachment), 0.0);
                assert_eq!(d.layer_third_moment(limit, attachment), 0.0);
            }
            let variance = phi * mu.powf(power);
            for attachment in [-1.0, 0.0] {
                assert_eq!(d.layer(inf, attachment), mu);
                assert_eq!(d.layer_second_moment(inf, attachment), mu * mu + variance);
                assert_eq!(d.layer_variance(inf, attachment), variance);
                assert_eq!(
                    d.layer_third_moment(inf, attachment),
                    d.third_moment().unwrap()
                );
            }
            for (limit, attachment) in [(0.0, f64::NAN), (f64::NAN, inf)] {
                assert!(d.layer(limit, attachment).is_nan());
                assert!(d.layer_second_moment(limit, attachment).is_nan());
                assert!(d.layer_variance(limit, attachment).is_nan());
                assert!(d.layer_third_moment(limit, attachment).is_nan());
            }
        }
    }
}

#[test]
fn an_unlimited_layer_on_a_shifted_exponential_only_pays_positive_losses() {
    let shifted = Gpd::new(0.0, 1.0).unwrap().shifted(-1.0).unwrap();
    assert_eq!(shifted.third_moment(), Some(2.0));
    // P(X > 0) = exp(-1); conditional on payment, X is unit exponential.
    let expected = 6.0 * (-1.0_f64).exp();
    assert!((shifted.layer_third_moment(f64::INFINITY, 0.0) - expected).abs() < 1e-10);
}

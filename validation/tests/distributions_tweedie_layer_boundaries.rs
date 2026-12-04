use prospicio_prob::{Dist, Distribution, Severity, SeverityDist, Tweedie, evt::Gpd};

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

#[test]
fn finite_tweedie_moments_survive_extreme_factor_scales() {
    for (mu, phi, p, expected) in [
        (1e160, 1e-160, 1.95, 1e152),
        (1e-200, 1e150, 1.75, 1e-200),
    ] {
        let model = Tweedie::new(mu, phi, p).unwrap();
        let erased = SeverityDist::try_from(Dist::Tweedie(model)).unwrap();
        for d in [&model as &dyn Severity, &erased] {
            assert!((d.variance() / expected - 1.0).abs() < 1e-13);
            assert!((d.layer_variance(f64::INFINITY, 0.0) / expected - 1.0).abs() < 1e-13);
            let second = d.layer_second_moment(f64::INFINITY, 0.0);
            if mu < 1.0 {
                assert!((second / expected - 1.0).abs() < 1e-13);
            } else {
                assert_eq!(second, f64::INFINITY);
            }
        }
    }
    let model = Tweedie::new(1e-100, 1e180, 1.5).unwrap();
    let erased = SeverityDist::try_from(Dist::Tweedie(model)).unwrap();
    for d in [&model as &dyn Severity, &erased] {
        // The dominant term is p * phi^2 * mu^(2p-1).
        let expected = 1.5e160;
        assert!((d.third_moment().unwrap() / expected - 1.0).abs() < 1e-13);
        assert!((d.layer_third_moment(f64::INFINITY, 0.0) / expected - 1.0).abs() < 1e-13);
        assert_eq!(d.cdf(0.0), 1.0);
        assert_eq!(d.quantile(1.0_f64.next_down()).unwrap(), 0.0);
        assert_eq!(d.quantile(1.0).unwrap(), f64::INFINITY);
    }
}

#[test]
fn a_subnormal_dispersion_can_give_normal_compound_parameters() {
    let tiny = f64::from_bits(1);
    let model = Tweedie::new(1e300, tiny, 1.5).unwrap();
    assert_eq!(model.severity().shape(), 1.0);
    assert!((model.severity().scale() / 2.4703282292062327e-174 - 1.0).abs() < 1e-14);
    assert_eq!(model.lambda(), f64::INFINITY);
    // Both powers are exact: theta = 2^-1074 * 0.5 * 2^100.
    let exact = Tweedie::new(2.0_f64.powi(200), tiny, 1.5).unwrap();
    assert!((exact.severity().scale() / 2.0_f64.powi(-975) - 1.0).abs() < 1e-14);
    assert!(Tweedie::new(tiny, tiny, 1.5).is_err());
    // Half a subnormal unit rounds to zero; 2.5 such units round to two.
    assert!(Tweedie::new(1.0, tiny, 1.5).is_err());
    let rounded = Tweedie::new(1.0, 5.0 * tiny, 1.5).unwrap();
    assert_eq!(rounded.severity().scale(), 2.0 * tiny);
}

#[test]
fn a_subnormal_mean_power_keeps_its_precision_in_the_frequency_and_scale() {
    let mu = f64::from_bits(1);
    let exponent = 63.0 / 64.0;
    // mu = 2^-1074. Its power is subnormal, but the scaled result is normal.
    let expected = (400.0_f64 - 1074.0 * exponent).exp2();
    let low = Tweedie::new(mu, 2.0_f64.powi(-400), 2.0 - exponent).unwrap();
    assert!((low.lambda() / (expected / exponent) - 1.0).abs() < 1e-14);
    let high = Tweedie::new(mu, 2.0_f64.powi(400), 1.0 + exponent).unwrap();
    assert!((high.severity().scale() / (expected * exponent) - 1.0).abs() < 1e-14);
}

#[test]
fn deeply_underflowing_tweedie_moments_and_frequency_round_to_positive_zero() {
    let u = f64::from_bits(1);
    let model = Tweedie::new(u, 2.0_f64.powi(-536), 1.5).unwrap();
    assert_eq!(model.severity().scale(), u);
    assert_eq!(model.lambda(), 1.0);
    // The exact variance is 2^-2147. All terms of the third moment are smaller.
    assert_eq!(model.variance().to_bits(), 0);
    assert_eq!(model.third_moment().unwrap().to_bits(), 0);

    let rare = Tweedie::new(u, f64::MAX, 1.0 + 2.0_f64.powi(-11)).unwrap();
    assert_eq!(rare.lambda().to_bits(), 0);
    assert_eq!(rare.cdf(0.0), 1.0);

    // At this mean, dispersion 2^-475 gives variance exactly halfway
    // between zero and the smallest subnormal. Either neighbor selects its side.
    let mean = 2.0_f64.powi(-400);
    let midpoint = 2.0_f64.powi(-475);
    for (phi, bits) in [
        (midpoint.next_down(), 0),
        (midpoint, 0),
        (midpoint.next_up(), 1),
    ] {
        let model = Tweedie::new(mean, phi, 1.5).unwrap();
        assert_eq!(model.variance().to_bits(), bits);
    }
}

#[test]
fn tweedie_variance_rounds_on_both_sides_of_a_power_of_two() {
    let mean = f64::from_bits(0x77f0_0466_1582_e0cb);
    // Compare phi^2 * mean^3 with the squared rounding midpoints. The
    // upper neighbor of MAX for that comparison is the exact number 2^1024.
    for (phi_bits, expected) in [
        (0x2bef_f2d2_46f6_3d29, 0x7fef_ffff_ffff_fffe),
        (0x2bef_f2d2_46f6_3d2a, 0x7fef_ffff_ffff_ffff),
        (0x2bef_f2d2_46f6_3d2b, 0x7ff0_0000_0000_0000),
        (0x2a6f_f2d2_46f6_3d29, 0x7e6f_ffff_ffff_fffe),
        (0x2a6f_f2d2_46f6_3d2a, 0x7e6f_ffff_ffff_ffff),
        (0x2a6f_f2d2_46f6_3d2b, 0x7e70_0000_0000_0000),
    ] {
        let model = Tweedie::new(mean, f64::from_bits(phi_bits), 1.5).unwrap();
        assert_eq!(
            model.variance().to_bits(),
            expected,
            "dispersion {phi_bits:x}"
        );
    }
}

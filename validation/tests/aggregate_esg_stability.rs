//! Numerical stability of the ESG near Ho-Lee and at the edges of the
//! curve's domain: Hull-White bond prices and simulated paths as the mean
//! reversion goes to 0, and the Svensson curve at negative and NaN
//! maturities.

use prospicio_esg::{Esg, HullWhite, InitialCurve, Step, Svensson};
use prospicio_math::linalg::semidefinite_cholesky;

fn flat() -> InitialCurve {
    InitialCurve::spot(vec![1.0], vec![0.03]).unwrap()
}

fn hull_white(a: f64, sigma: f64) -> HullWhite {
    HullWhite::new(a, sigma, flat()).unwrap()
}

#[test]
fn hull_white_bond_prices_tend_to_ho_lee() {
    // References in 120-digit decimal arithmetic from the closed form
    // `P(0,t+tau)/P(0,t) exp(-B(tau) x + [V(tau) - V(t+tau) + V(t)]/2)`,
    // on a flat 3% annual curve: (a, sigma, t, x, tau, price). Before the
    // series, a = 1e-8 gave 0.862609 in the first block, the bare
    // forward ratio P(0,10)/P(0,5).
    let cases = [
        (0.5, 0.05, 5.0, 0.0, 5.0, 0.852_388_796_200_131_4),
        (0.1, 0.05, 5.0, 0.0, 5.0, 0.751_936_000_016_880_2),
        (0.02, 0.05, 5.0, 0.0, 5.0, 0.663_189_407_227_638_3),
        (0.01, 0.05, 5.0, 0.0, 5.0, 0.647_738_334_640_886_4),
        (1e-4, 0.05, 5.0, 0.0, 5.0, 0.631_270_571_520_629),
        (1e-6, 0.05, 5.0, 0.0, 5.0, 0.631_099_793_974_629_8),
        (1e-8, 0.05, 5.0, 0.0, 5.0, 0.631_098_085_578_705_4),
        (1e-12, 0.05, 5.0, 0.0, 5.0, 0.631_098_068_323_844),
        (0.5, 0.05, 2.0, 0.01, 8.0, 0.767_825_266_558_053_7),
        (0.02, 0.05, 2.0, 0.01, 8.0, 0.620_500_071_206_869_8),
        (1e-8, 0.05, 2.0, 0.01, 8.0, 0.596_622_677_536_534_9),
        (0.1, 0.01, 0.25, -0.02, 30.0, 0.497_653_452_417_050_8),
        (1e-4, 0.01, 0.25, -0.02, 30.0, 0.741_579_577_396_378_5),
        (1e-12, 0.01, 0.25, -0.02, 30.0, 0.742_221_311_169_255_5),
    ];
    for (a, sigma, t, x, tau, expected) in cases {
        let price = hull_white(a, sigma).bond_price(t, x, tau);
        assert!(
            ((price - expected) / expected).abs() < 1e-13,
            "a {a}: {price} against {expected}"
        );
    }
    // Ho-Lee's price, P(0,10)/P(0,5) exp(-sigma^2 t tau (t + tau) / 2) at
    // x = 0, is the a -> 0 limit, and the convexity keeps the price below
    // the forward ratio.
    let forward_ratio = 1.03f64.powi(-5);
    let ho_lee = forward_ratio * (-0.5 * 0.05f64.powi(2) * 5.0 * 5.0 * 10.0).exp();
    assert!((ho_lee - 0.631_098_068_322_118_2).abs() < 1e-15);
    for a in [1e-6, 1e-8, 1e-10, 1e-12, 1e-16, 1e-300] {
        let price = hull_white(a, 0.05).bond_price(5.0, 0.0, 5.0);
        assert!((price - ho_lee).abs() < 3.0 * a + 1e-14, "a {a}: {price}");
        assert!(price < forward_ratio, "a {a}");
    }
}

#[test]
fn hull_white_prices_are_smooth_across_the_series_cutoff() {
    // The integrated factor's variance switches from its series to its
    // closed form at a tau = 1/2: here at a = 0.05 for tau = 10.
    let today = flat().discount(10.0);
    for a in [0.049_999_999, 0.05, 0.050_000_001] {
        let price = hull_white(a, 0.02).bond_price(0.0, 0.0, 10.0);
        assert!((price - today).abs() < 1e-15, "a {a}");
    }
    let later = |a: f64| hull_white(a, 0.02).bond_price(3.0, 0.0, 10.0);
    let (below, above) = (later(0.049_999_999), later(0.050_000_001));
    // The price's slope in a is of order 1, so a step of 2e-9 moves it by
    // a few 1e-9 at most.
    assert!((below - above).abs() < 1e-8, "{below} {above}");
}

#[test]
fn the_hull_white_shift_tends_to_ho_lee() {
    // f(0, t) + sigma^2 B(t)^2 / 2, B(t) = (1 - e^(-a t)) / a, in decimal.
    for (a, expected) in [
        (0.1, 0.061_237_096_786_392_83),
        (1e-6, 0.090_808_373_493_295_13),
        (1e-12, 0.090_808_802_241_115_65),
    ] {
        let shift = hull_white(a, 0.05).shift(7.0);
        assert!((shift - expected).abs() < 1e-16, "a {a}: {shift}");
    }
    let ho_lee = 1.03f64.ln() + 0.5 * 0.05f64.powi(2) * 49.0;
    assert!((hull_white(1e-300, 0.05).shift(7.0) - ho_lee).abs() < 1e-16);
}

#[test]
fn simulated_paths_are_continuous_in_a_small_mean_reversion() {
    // The step's covariances divide differences by the speed; near Ho-Lee
    // they now converge, so the same seed gives nearly the same paths at
    // a = 1e-6, 1e-9 and 1e-12, and the integrated rate's variance over a
    // year is Ho-Lee's sigma^2 / 3.
    let sigma = 0.01;
    let sims = 4_000;
    let paths = |a: f64| {
        Esg::new(hull_white(a, sigma))
            .with_step(Step::Monthly)
            .simulate(2, sims, 7)
            .unwrap()
    };
    let (p6, p9, p12) = (paths(1e-6), paths(1e-9), paths(1e-12));
    for sim in 0..sims {
        for k in [1, 12, 24] {
            let r12 = p12.short_rate(sim, k).unwrap();
            assert!((p9.short_rate(sim, k).unwrap() - r12).abs() < 1e-10);
            assert!((p6.short_rate(sim, k).unwrap() - r12).abs() < 1e-7);
            let d12 = p12.deflator(sim, k).unwrap();
            assert!((p9.deflator(sim, k).unwrap() / d12 - 1.0).abs() < 1e-10);
        }
    }
    let logs: Vec<f64> = (0..sims)
        .map(|sim| p12.deflator(sim, 12).unwrap().ln())
        .collect();
    let n = logs.len() as f64;
    let mean = logs.iter().sum::<f64>() / n;
    let var = logs.iter().map(|l| (l - mean).powi(2)).sum::<f64>() / (n - 1.0);
    let ho_lee = sigma * sigma / 3.0;
    // The sample variance's relative standard error is sqrt(2/n), 2.2%.
    assert!((var / ho_lee - 1.0).abs() < 0.1, "{var} against {ho_lee}");
    // The deflator's mean is today's discount factor.
    let deflator = logs.iter().map(|l| l.exp()).sum::<f64>() / n;
    assert!(
        (deflator / flat().discount(1.0) - 1.0).abs() < 1e-3,
        "{deflator}"
    );
}

#[test]
fn svensson_rejects_negative_and_nan_maturities() {
    let curve = Svensson::new([0.04, -0.02, 0.01, 0.015], [1.5, 9.0]).unwrap();
    for m in [f64::NAN, -f64::MIN_POSITIVE, -1.0, -30.0, f64::NEG_INFINITY] {
        assert!(curve.spot(m).is_nan(), "{m}");
        assert!(curve.forward(m).is_nan(), "{m}");
        assert!(curve.discount(m).is_nan(), "{m}");
    }
    // 0 and -0 are the t -> 0+ limit: the short rate beta0 + beta1.
    for m in [0.0, -0.0] {
        assert_eq!(curve.spot(m), 0.04 - 0.02);
        assert_eq!(curve.forward(m), 0.04 - 0.02);
        assert_eq!(curve.discount(m), 1.0);
    }
    // A short maturity is continuous with 0.
    assert!((curve.spot(1e-12) - 0.02).abs() < 1e-13);
    let initial = InitialCurve::Svensson(curve);
    assert!(initial.discount(-1.0).is_nan() && initial.forward(f64::NAN).is_nan());
    assert_eq!(initial.discount(0.0), 1.0);
}

#[test]
fn the_semidefinite_factor_draws_from_a_singular_covariance() {
    // A factor, its integral over a month and the month's increment, all
    // of unit volatility at a speed near 0: the factor and the increment
    // coincide, so the third pivot is zero to rounding, and the factor
    // must still reproduce the covariance.
    let dt = 1.0f64 / 12.0;
    let (v, c, w) = (dt, dt * dt / 2.0, dt * dt * dt / 3.0);
    let cov = [v, c, v, c, w, c, v, c, v];
    let l = semidefinite_cholesky(&cov, 3);
    for i in 0..3 {
        for j in 0..3 {
            let llt: f64 = (0..3).map(|k| l[i * 3 + k] * l[j * 3 + k]).sum();
            assert!((llt - cov[i * 3 + j]).abs() < 1e-16, "{i} {j}");
        }
        for j in i + 1..3 {
            assert_eq!(l[i * 3 + j], 0.0);
        }
    }
    assert!(l[8].abs() < 1e-8);
}

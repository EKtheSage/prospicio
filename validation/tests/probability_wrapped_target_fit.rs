//! Skewness and kurtosis of wrapped severities, and `fit_targets_wrapped`
//! (#1339): capped and truncated exponentials against their closed
//! moments, wrapped families recovered from their own statistics, and the
//! compound moments of a truncated severity. No reference file: every
//! value is derived in a comment.

use prospicio_aggregate::compound_moments;
use prospicio_prob::severity_fit::Family;
use prospicio_prob::target_fit::{Statistic, Target, Wrapper, fit_targets_wrapped};
use prospicio_prob::{
    Affine, Dist, Distribution, Gamma, Lognormal, Poisson, PolicyLimits, Severity, SeverityDist,
    Truncated,
};

fn sev(d: impl Into<Dist>) -> SeverityDist {
    SeverityDist::try_from(d.into()).unwrap()
}

/// `γ(k, t) = ∫_0^t u^(k-1) e^(-u) du = (k - 1)! (1 - e^(-t) Σ_{i<k} t^i / i!)`
/// for a whole `k`, by parts. The bracket cancels for a small `t`; the
/// tests keep `t` at 1 or more.
fn lower_gamma(k: i32, t: f64) -> f64 {
    let (mut term, mut sum, mut factorial) = (1.0, 1.0, 1.0);
    for i in 1..k {
        term *= t / f64::from(i);
        sum += term;
        factorial *= f64::from(i);
    }
    factorial * (1.0 - (-t).exp() * sum)
}

/// The skewness and the excess kurtosis from the raw moments of orders 1
/// to 4: `μ₂ = m₂ - m₁²`, `μ₃ = m₃ - 3 m₁ m₂ + 2 m₁³` and
/// `μ₄ = m₄ - 4 m₁ m₃ + 6 m₁² m₂ - 3 m₁⁴`.
fn shape(m: [f64; 4]) -> (f64, f64) {
    let [m1, m2, m3, m4] = m;
    let mu2 = m2 - m1 * m1;
    let mu3 = m3 - 3.0 * m1 * m2 + 2.0 * m1.powi(3);
    let mu4 = m4 - 4.0 * m1 * m3 + 6.0 * m1 * m1 * m2 - 3.0 * m1.powi(4);
    (mu3 / mu2.powf(1.5), mu4 / (mu2 * mu2) - 3.0)
}

/// `E[Y^k]` for `k` from 1 to 4, where `Y = X - a` given `a < X <= a + w`
/// and `X` is exponential with mean `theta`. An exponential has no memory,
/// so `Y` has the density `exp(-y / θ) / (θ (1 - exp(-w / θ)))` on `(0, w]`
/// and `E[Y^k] = θ^k γ(k + 1, w / θ) / (1 - exp(-w / θ))`.
fn window_moments(theta: f64, width: f64) -> [f64; 4] {
    let t = width / theta;
    [1, 2, 3, 4].map(|k| theta.powi(k) * lower_gamma(k + 1, t) / -(-t).exp_m1())
}

/// An exponential with mean 100 capped at `L`:
/// `E[min(X, L)^k] = ∫_0^L k x^(k-1) exp(-x / θ) dx = k θ^k γ(k, L / θ)`.
/// At `L = 150`, `t = 1.5` and `γ(1, t) = 1 - e^(-t)`,
/// `γ(2, t) = 1 - e^(-t) (1 + t)`, and so on. The third and the fourth
/// moments agree to `1e-12` and the two shape statistics to `1e-9`.
#[test]
fn a_capped_exponential_has_its_closed_moments_and_shape() {
    let theta = 100.0_f64;
    for limit in [150.0, 400.0, 3000.0] {
        let raw = [1, 2, 3, 4].map(|k| f64::from(k) * theta.powi(k) * lower_gamma(k, limit / theta));
        let (skewness, kurtosis) = shape(raw);
        // The gamma of shape 1 is the same loss: the exponential has a
        // closed layer third moment, the gamma goes by quadrature.
        let exponential = sev(prospicio_prob::Exponential::new(theta).unwrap());
        let gamma = sev(Gamma::new(1.0, theta).unwrap());
        for base in [exponential, gamma] {
            let capped = PolicyLimits::new(base, vec![limit], vec![1.0]).unwrap();
            assert!((capped.mean() / raw[0] - 1.0).abs() < 1e-12);
            let third = capped.third_moment().unwrap();
            let fourth = capped.fourth_moment().unwrap();
            assert!((third / raw[2] - 1.0).abs() < 1e-12, "{limit}: {third}");
            assert!((fourth / raw[3] - 1.0).abs() < 1e-12, "{limit}: {fourth}");
            let d = Dist::from(capped);
            assert!((d.skewness() - skewness).abs() < 1e-9, "{limit}");
            assert!((d.excess_kurtosis() - kurtosis).abs() < 1e-9, "{limit}");
        }
    }
    // A cap far above the mean leaves the exponential's 2 and 6.
    let open = PolicyLimits::new(
        sev(Gamma::new(1.0, theta).unwrap()),
        vec![1e5],
        vec![1.0],
    );
    let open = Dist::from(open.unwrap());
    assert!((open.skewness() - 2.0).abs() < 1e-9);
    assert!((open.excess_kurtosis() - 6.0).abs() < 1e-9);
}

/// An exponential with mean 100 truncated to `(a, b]`: the moments of
/// `Y = X - a` are [`window_moments`], `E[X^k] = Σ C(k, i) a^(k-i) E[Y^i]`,
/// and the shape statistics are those of `Y`. As the window narrows the
/// loss tends to a uniform one, whose skewness is 0 and whose excess
/// kurtosis is -6/5.
#[test]
fn a_truncated_exponential_has_its_closed_moments_and_shape() {
    let theta = 100.0_f64;
    for (a, b) in [(50.0, 300.0), (0.0, 250.0), (1000.0, 1100.0)] {
        let y = window_moments(theta, b - a);
        let third = a.powi(3) + 3.0 * a * a * y[0] + 3.0 * a * y[1] + y[2];
        let fourth =
            a.powi(4) + 4.0 * a.powi(3) * y[0] + 6.0 * a * a * y[1] + 4.0 * a * y[2] + y[3];
        let (skewness, kurtosis) = shape(y);
        let cut = Truncated::new(sev(Gamma::new(1.0, theta).unwrap()), a, b).unwrap();
        assert!((cut.mean() - a - y[0]).abs() < 1e-9 * (a + y[0]));
        let got = cut.third_moment().unwrap();
        assert!((got / third - 1.0).abs() < 1e-12, "{a} {b}: {got}");
        let got = cut.fourth_moment().unwrap();
        assert!((got / fourth - 1.0).abs() < 1e-12, "{a} {b}: {got}");
        let d = Dist::from(cut);
        assert!((d.skewness() - skewness).abs() < 1e-9, "{a} {b}");
        assert!((d.excess_kurtosis() - kurtosis).abs() < 1e-9, "{a} {b}");
    }
    let narrow = Truncated::new(sev(Gamma::new(1.0, theta).unwrap()), 500.0, 500.1).unwrap();
    let narrow = Dist::from(narrow);
    // The density falls by 0.1% across the window: skewness of that order.
    assert!(narrow.skewness() > 0.0 && narrow.skewness() < 1e-3);
    assert!((narrow.excess_kurtosis() + 1.2).abs() < 1e-5);
}

/// A lognormal(7.5, 1.1) truncated to losses above 1000 and capped at
/// 50,000, fitted to its own mean, coefficient of variation and median with
/// no start from the caller: the lognormal's two parameters come back to
/// `1e-5`. The median is below the cap, where a quantile moves with the
/// parameters.
#[test]
fn a_truncated_and_capped_lognormal_is_recovered_from_its_statistics() {
    let (meanlog, sdlog) = (7.5, 1.1);
    let above = Truncated::new(
        sev(Lognormal::new(meanlog, sdlog).unwrap()),
        1000.0,
        f64::INFINITY,
    )
    .unwrap();
    let dist = PolicyLimits::new(sev(above), vec![50_000.0], vec![1.0]).unwrap();
    let median = dist.quantile(0.5).unwrap();
    assert!(median > 1000.0 && median < 50_000.0);
    let targets = [
        Target::new(Statistic::Mean, dist.mean()),
        Target::new(Statistic::Cv, dist.std_dev() / dist.mean()),
        Target::new(Statistic::Quantile(0.5), median),
    ];
    let wrappers = [
        Wrapper::Truncated {
            lower: 1000.0,
            upper: f64::INFINITY,
        },
        Wrapper::PolicyLimits {
            limits: vec![50_000.0],
            weights: vec![1.0],
        },
    ];
    let fit = fit_targets_wrapped(Family::Lognormal, &wrappers, &targets, None).unwrap();
    assert!((fit.parameters()[0] / meanlog - 1.0).abs() < 1e-5);
    assert!((fit.parameters()[1] / sdlog - 1.0).abs() < 1e-5);
    assert!(fit.objective() < 1e-14);
    assert_eq!(fit.dist().family(), "policy_limits");
    assert_eq!(fit.inner().family(), "lognormal");
    assert_eq!(fit.wrappers(), &wrappers);
    // The fitted distribution is the wrapped loss.
    assert!((fit.dist().mean() / dist.mean() - 1.0).abs() < 1e-7);
    let skewness = fit.statistic(Statistic::Skewness);
    assert!((skewness - Dist::from(dist).skewness()).abs() < 1e-6);
}

/// A gamma(2.5, 400) under `2 X + 100`, fitted to its own mean, coefficient
/// of variation and 90th percentile: shape and scale come back to `1e-5`.
/// The mean is `2 * 1000 + 100 = 2100` and the standard deviation
/// `2 * 400 sqrt(2.5)`.
#[test]
fn a_scaled_and_shifted_gamma_is_recovered_from_its_statistics() {
    let (shape, scale) = (2.5_f64, 400.0);
    let dist = Affine::new(sev(Gamma::new(shape, scale).unwrap()), 2.0, 100.0).unwrap();
    assert!((dist.mean() - 2100.0).abs() < 1e-9);
    let cv = 800.0 * shape.sqrt() / 2100.0;
    assert!((dist.std_dev() / dist.mean() - cv).abs() < 1e-12);
    let targets = [
        Target::new(Statistic::Mean, 2100.0),
        Target::new(Statistic::Cv, cv),
        Target::new(Statistic::Quantile(0.9), dist.quantile(0.9).unwrap()),
    ];
    let wrappers = [Wrapper::Affine {
        scale: 2.0,
        shift: 100.0,
    }];
    let fit = fit_targets_wrapped(Family::Gamma, &wrappers, &targets, None).unwrap();
    assert!((fit.parameters()[0] / shape - 1.0).abs() < 1e-5);
    assert!((fit.parameters()[1] / scale - 1.0).abs() < 1e-5);
    // A scale and a shift leave the gamma's skewness, 2 / sqrt(shape).
    assert!((fit.statistic(Statistic::Skewness) - 2.0 / shape.sqrt()).abs() < 1e-5);
}

/// The compound moments of Poisson claims of a truncated severity, which
/// had no third moment before #1339 and was refused. For Poisson counts
/// with mean `λ` the cumulants of the sum are `λ E[X^k]`; the severity is
/// the exponential with mean 100 truncated to `(50, 300]`, whose raw
/// moments are those of [`window_moments`] moved by 50.
#[test]
fn compound_moments_take_a_truncated_severity() {
    let (theta, a, b, lambda) = (100.0_f64, 50.0_f64, 300.0, 7.0);
    let y = window_moments(theta, b - a);
    let m1 = a + y[0];
    let m2 = a * a + 2.0 * a * y[0] + y[1];
    let m3 = a.powi(3) + 3.0 * a * a * y[0] + 3.0 * a * y[1] + y[2];
    let severity = Truncated::new(sev(Gamma::new(1.0, theta).unwrap()), a, b).unwrap();
    let got = compound_moments(&Poisson::new(lambda).unwrap(), &severity).unwrap();
    assert!((got.mean / (lambda * m1) - 1.0).abs() < 1e-12);
    assert!((got.variance / (lambda * m2) - 1.0).abs() < 1e-12);
    assert!((got.third_cumulant / (lambda * m3) - 1.0).abs() < 1e-10);
    // A window open above over a tail with no third moment is still refused.
    let heavy = Truncated::new(
        sev(prospicio_prob::Pareto::new(100.0, 2.5).unwrap()),
        200.0,
        f64::INFINITY,
    )
    .unwrap();
    assert!(compound_moments(&Poisson::new(lambda).unwrap(), &heavy).is_err());
}

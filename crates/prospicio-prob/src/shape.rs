//! The skewness and the excess kurtosis of a distribution, behind
//! [`Dist::skewness`], [`Dist::excess_kurtosis`] and the fits to target
//! statistics (`docs/design/distributions.md`).
//!
//! There are two routes. The body families of the fits (lognormal, gamma,
//! Weibull, exponential, Burr with the Lomax, loglogistic) have closed forms
//! or closed raw moments, with a bound on the rounding error: a statistic in
//! which rounding may leave an error above [`TOLERANCE`] is NaN. Every other
//! severity goes by its moments about the lower end of its support, the
//! third and the fourth from the family's closed form where it has one and
//! from a quadrature of the survival function otherwise ([`numerical`]).

use prospicio_math::special::ln_gamma;

use crate::dist::{Dist, SeverityDist};
use crate::distribution::Distribution;
use crate::sampled::Empirical;
use crate::severity::{Severity, survival_moment};

/// The accuracy asked of a statistic: one whose rounding error may be above
/// this is NaN. The error is relative for a mean, a standard deviation and
/// a coefficient of variation, and relative to the larger of the statistic
/// and 1 for a skewness and an excess kurtosis, which can be near zero.
pub(crate) const TOLERANCE: f64 = 1e-6;

/// The relative error allowed for in a moment that came from a quadrature
/// of the survival function. The quadrature halves its panels until two
/// levels agree to `1e-12`; the unit tests of this module find the moments
/// of capped and truncated exponentials within `1e-12` of their closed
/// forms, and this is ten times that.
const QUADRATURE_NOISE: f64 = 1e-11;

/// `E[X^k]` of a body family's distribution, infinite or NaN where it does
/// not exist; `None` for any other distribution.
pub(crate) fn raw_moment(dist: &Dist, k: u32) -> Option<f64> {
    let kf = f64::from(k);
    let m = match dist {
        Dist::Lognormal(d) => (kf * d.meanlog() + 0.5 * kf * kf * d.sdlog() * d.sdlog()).exp(),
        Dist::Gamma(d) => {
            d.scale().powf(kf) * (ln_gamma(d.shape() + kf) - ln_gamma(d.shape())).exp()
        }
        Dist::Weibull(d) => d.scale().powf(kf) * ln_gamma(1.0 + kf / d.shape()).exp(),
        Dist::Exponential(d) => {
            let factorial: f64 = (1..=k).map(f64::from).product();
            factorial * d.mean_param().powf(kf)
        }
        Dist::Burr(d) => {
            let r = kf / d.gamma();
            if r >= d.alpha() {
                return Some(f64::NAN);
            }
            d.scale().powf(kf)
                * (ln_gamma(1.0 + r) + ln_gamma(d.alpha() - r) - ln_gamma(d.alpha())).exp()
        }
        Dist::Loglogistic(d) => {
            if kf >= d.shape() {
                return Some(f64::NAN);
            }
            let r = std::f64::consts::PI * kf / d.shape();
            d.scale().powf(kf) * r / r.sin()
        }
        _ => return None,
    };
    Some(m)
}

/// A bound on the relative rounding error of a moment of `dist`, from
/// [`raw_moment`] or from the distribution itself: two units in the last
/// place, and for the Burr those of `ln Γ(alpha)` too, since its moments
/// take the difference of two log-gammas of that size. It is zero for the
/// lognormal and the gamma, whose statistics here are closed forms that do
/// not cancel.
pub(crate) fn moment_noise(dist: &Dist) -> f64 {
    let ulps = match dist {
        Dist::Lognormal(_) | Dist::Gamma(_) => 0.0,
        Dist::Burr(d) => 2.0 + 2.0 * ln_gamma(d.alpha()).abs(),
        _ => 2.0,
    };
    ulps * f64::EPSILON
}

/// `value`, or NaN if the bound `error` on its rounding error, in the units
/// of [`TOLERANCE`], is above the tolerance or is itself NaN.
pub(crate) fn reliable(value: f64, error: f64) -> f64 {
    if error <= TOLERANCE { value } else { f64::NAN }
}

/// The skewness and the excess kurtosis of any distribution, each NaN where
/// it does not exist or cannot be given to [`TOLERANCE`]
/// ([`Dist::skewness`]). A statistic may also come back infinite; the
/// callers turn that into NaN.
pub(crate) fn shape_statistics(dist: &Dist) -> (f64, f64) {
    match dist {
        Dist::Lognormal(d) => {
            let excess = (d.sdlog() * d.sdlog()).exp_m1();
            let w = 1.0 + excess;
            (
                (w + 2.0) * excess.sqrt(),
                excess * (w.powi(3) + 3.0 * w * w + 6.0 * w + 6.0),
            )
        }
        Dist::Gamma(d) => (2.0 / d.shape().sqrt(), 6.0 / d.shape()),
        Dist::Weibull(_) | Dist::Exponential(_) | Dist::Burr(_) | Dist::Loglogistic(_) => {
            from_raw_moments(dist)
        }
        // Both statistics are free of location and scale.
        Dist::Affine(d) => shape_statistics(d.inner().dist()),
        Dist::Grid(d) => discrete(d.points(), d.mean()),
        Dist::SizeOfLoss(d) => discrete(d.points(), d.mean()),
        Dist::Sampled(d) => {
            let weight = 1.0 / d.len() as f64;
            discrete(d.draws().iter().map(|&x| (x, weight)), d.mean())
        }
        Dist::Truncated(d) => {
            // On the window the survival function is a difference of two of
            // the inner severity's values, which keeps fewer digits the
            // smaller the window's probability is against them.
            let lost = 4.0 * f64::EPSILON * d.inner().survival(d.lower()) / d.probability();
            numerical(d.as_ref(), QUADRATURE_NOISE + lost)
        }
        other => other
            .as_severity()
            .map_or((f64::NAN, f64::NAN), |severity| {
                numerical(severity, QUADRATURE_NOISE)
            }),
    }
}

/// The skewness and the excess kurtosis of a Weibull, an exponential, a
/// Burr or a loglogistic from its closed raw moments; NaN where the moment
/// does not exist or where the raw moments cancel too far to give it.
fn from_raw_moments(dist: &Dist) -> (f64, f64) {
    let raw: Option<Vec<f64>> = (1..=4).map(|k| raw_moment(dist, k)).collect();
    let Some(m) = raw else {
        return (f64::NAN, f64::NAN);
    };
    let noise = moment_noise(dist);
    if m.iter().any(|v| !v.is_finite()) {
        let third = m[..3].iter().all(|v| v.is_finite());
        let skew = if third {
            central(&m, noise).0
        } else {
            f64::NAN
        };
        return (skew, f64::NAN);
    }
    central(&m, noise)
}

/// The skewness and the excess kurtosis from the raw moments `m[0..]` of
/// orders 1 to 3 or 4 (the kurtosis NaN without the fourth), each with a
/// relative rounding error of at most `noise`.
///
/// A central moment is a sum of products of raw moments that cancels when
/// the coefficient of variation is small, and its rounding error is at most
/// `noise` times the sum of its terms' sizes. A statistic whose error bound
/// is above [`TOLERANCE`] is NaN.
pub(crate) fn central(m: &[f64], noise: f64) -> (f64, f64) {
    let (m1, m2, m3) = (m[0], m[1], m[2]);
    let mu2 = m2 - m1 * m1;
    if mu2.is_nan() || mu2 <= 0.0 {
        return (f64::NAN, f64::NAN);
    }
    let lost2 = noise * (m2 + m1 * m1) / mu2;
    let mu3 = m3 - 3.0 * m1 * m2 + 2.0 * m1.powi(3);
    let skew = mu3 / mu2.powf(1.5);
    let lost3 = noise * (m3 + 3.0 * m1 * m2 + 2.0 * m1.powi(3)) / mu2.powf(1.5);
    let error = lost3 + 1.5 * skew.abs() * lost2;
    let skew = reliable(skew, error / skew.abs().max(1.0));
    let kurt = match m.get(3) {
        Some(m4) => {
            let mu4 = m4 - 4.0 * m1 * m3 + 6.0 * m1 * m1 * m2 - 3.0 * m1.powi(4);
            let ratio = mu4 / (mu2 * mu2);
            let terms = m4 + 4.0 * m1 * m3 + 6.0 * m1 * m1 * m2 + 3.0 * m1.powi(4);
            let lost4 = noise * terms / (mu2 * mu2);
            let error = lost4 + 2.0 * ratio.abs() * lost2;
            reliable(ratio - 3.0, error / (ratio - 3.0).abs().max(1.0))
        }
        None => f64::NAN,
    };
    (skew, kurt)
}

/// The skewness and the excess kurtosis of a distribution on the points
/// `(x, p)` with the given `mean`, from sums of powers of `x - mean`, which
/// do not cancel; NaN when every point is the mean.
fn discrete(points: impl Iterator<Item = (f64, f64)>, mean: f64) -> (f64, f64) {
    let mut sums = [0.0; 4];
    for (x, p) in points {
        let d = x - mean;
        sums[0] += p;
        sums[1] += p * d * d;
        sums[2] += p * d.powi(3);
        sums[3] += p * d.powi(4);
    }
    let [total, mu2, mu3, mu4] = sums;
    let (mu2, mu3, mu4) = (mu2 / total, mu3 / total, mu4 / total);
    if mu2.is_nan() || mu2 <= 0.0 {
        return (f64::NAN, f64::NAN);
    }
    (mu3 / mu2.powf(1.5), mu4 / (mu2 * mu2) - 3.0)
}

/// The lower end of the support of `severity`, about which [`numerical`]
/// takes its moments, with the mean of the loss above it; `(0, mean)` when
/// `quantile(0)` is zero or is not the lower end (some loss lies below it,
/// as below the base's lower end under a policy limit that is lower still).
fn lower_end(severity: &(dyn Severity + Send + Sync), mean: f64) -> (f64, f64) {
    let lower = severity.quantile(0.0).unwrap_or(0.0);
    if !(lower.is_finite() && lower > 0.0) {
        return (0.0, mean);
    }
    // `E[(X - lower)+] = E[X] - lower` only if no loss is below `lower`.
    let excess = severity.stop_loss(lower);
    if (excess - (mean - lower)).abs() <= 1e-9 * mean {
        (lower, excess)
    } else {
        (0.0, mean)
    }
}

/// The skewness and the excess kurtosis of a severity without closed forms
/// for them, from the moments of `Y = X - a` of orders 1 to 4, with `a` the
/// lower end of the support: both statistics are free of location, and the
/// raw moments of `Y` cancel less in a central moment than those of `X`
/// when the support starts far from zero (a truncation to a window, a
/// Pareto's threshold).
///
/// `E[Y]` and `E[Y^2]` are the severity's own layer moments above `a`.
/// `E[Y^3]` and `E[Y^4]` are the closed raw moments when `a = 0` and the
/// severity has them, and `k ∫ u^(k-1) S(a + u) du` by quadrature otherwise
/// ([`Severity::layer_third_moment`] and [`survival_moment`]). A moment that
/// is infinite, by the family's own condition or because the integral keeps
/// growing, leaves its statistic NaN. The statistics then come from
/// [`central`] with `noise` as the moments' relative error
/// ([`QUADRATURE_NOISE`] or more), so one in which that error may exceed
/// [`TOLERANCE`] is NaN.
fn numerical(severity: &(dyn Severity + Send + Sync), noise: f64) -> (f64, f64) {
    let nan = (f64::NAN, f64::NAN);
    let (mean, variance) = (severity.mean(), severity.variance());
    if !(mean.is_finite() && variance.is_finite() && variance > 0.0) {
        return nan;
    }
    let (third, fourth) = (severity.third_moment(), severity.fourth_moment());
    if third == Some(f64::INFINITY) {
        return nan;
    }
    let (lower, y1) = lower_end(severity, mean);
    let y2 = severity.layer_second_moment(f64::INFINITY, lower);
    let y3 = match third {
        Some(closed) if lower == 0.0 => closed,
        _ => severity.layer_third_moment(f64::INFINITY, lower),
    };
    if !(y2.is_finite() && y3.is_finite()) {
        return nan;
    }
    let y4 = match fourth {
        Some(closed) if lower == 0.0 || closed == f64::INFINITY => closed,
        _ => {
            let upper = severity.quantile(1.0).unwrap_or(f64::INFINITY);
            survival_moment(severity, 4, lower, upper - lower, Some(y1))
        }
    };
    if y4.is_finite() {
        central(&[y1, y2, y3, y4], noise)
    } else {
        central(&[y1, y2, y3], noise)
    }
}

/// `value` if it is finite, NaN otherwise.
fn finite(value: f64) -> f64 {
    if value.is_finite() { value } else { f64::NAN }
}

impl Dist {
    /// The skewness `E[(X - μ)³] / σ³`, the third standardised central
    /// moment; NaN where it does not exist (an infinite third moment, a
    /// variance that is infinite or zero) or cannot be given to `1e-6`.
    ///
    /// A lognormal, gamma, Weibull, exponential, Burr or loglogistic has a
    /// closed form, with a bound on its rounding error: the value is NaN
    /// where rounding may leave an error above `1e-6` (relative to the
    /// larger of the statistic and 1), which happens to the Weibull, the
    /// Burr and the loglogistic when the coefficient of variation is below
    /// about 0.1%, and to a Burr whose `alpha` is above about `1e8`. An
    /// [`Affine`](crate::Affine) has the skewness of the severity it
    /// scales and shifts. A [`Grid`](crate::Grid), a
    /// [`SizeOfLoss`](crate::SizeOfLoss) and a [`Sampled`](crate::Sampled)
    /// sum the powers of the distance to the mean over their points.
    ///
    /// Any other severity (truncated, capped by policy limits, a mixture,
    /// a Pareto, and so on) goes by the first four moments of the loss
    /// above the lower end of its support: the third and the fourth from
    /// the family's closed form when it has one and the support starts at
    /// zero, and from a quadrature of the survival function otherwise. The
    /// moments are taken to be right to `1e-11`, and the value is NaN where
    /// that may leave an error above `1e-6`: for a skewness, when the
    /// coefficient of variation of the loss above the lower end is below
    /// about 4%. In the unit tests the route agrees with the closed forms
    /// of capped and truncated exponentials, and with the lognormal's and
    /// the gamma's own through a wrapper that changes nothing, to `1e-9`.
    /// A discretized severity under another wrapper is integrated across
    /// its steps, which the bound does not cover.
    ///
    /// ```
    /// use prospicio_prob::{Dist, Exponential, PolicyLimits, SeverityDist};
    ///
    /// let x = Dist::from(Exponential::new(100.0).unwrap());
    /// assert!((x.skewness() - 2.0).abs() < 1e-12);
    /// // Capping the loss shortens the tail.
    /// let base = SeverityDist::try_from(x).unwrap();
    /// let capped = Dist::from(PolicyLimits::new(base, vec![150.0], vec![1.0]).unwrap());
    /// assert!(capped.skewness() < 2.0);
    /// ```
    pub fn skewness(&self) -> f64 {
        finite(shape_statistics(self).0)
    }

    /// The excess kurtosis `E[(X - μ)⁴] / σ⁴ - 3`, the fourth standardised
    /// central moment less 3; NaN where it does not exist or cannot be
    /// given to `1e-6`, by the routes of [`Dist::skewness`]. The closed
    /// forms give NaN for a Weibull, a Burr or a loglogistic whose
    /// coefficient of variation is below about 0.8%, and the quadrature for
    /// a severity whose loss above the lower end of its support has a
    /// coefficient of variation below about 11%.
    ///
    /// ```
    /// use prospicio_prob::{Dist, Gamma};
    ///
    /// // A gamma's excess kurtosis is 6 / shape.
    /// let x = Dist::from(Gamma::new(4.0, 25.0).unwrap());
    /// assert!((x.excess_kurtosis() - 1.5).abs() < 1e-12);
    /// ```
    pub fn excess_kurtosis(&self) -> f64 {
        finite(shape_statistics(self).1)
    }
}

impl SeverityDist {
    /// The skewness of the severity ([`Dist::skewness`]).
    pub fn skewness(&self) -> f64 {
        self.dist().skewness()
    }

    /// The excess kurtosis of the severity ([`Dist::excess_kurtosis`]).
    pub fn excess_kurtosis(&self) -> f64 {
        self.dist().excess_kurtosis()
    }
}

#[cfg(test)]
mod tests {
    use prospicio_core::StreamRng;

    use super::*;
    use crate::evt::Gpd;
    use crate::{
        Affine, Burr, Exponential, Gamma, Grid, InverseGamma, InverseGaussian, Loglogistic,
        Lognormal, Mixture, Pareto, PiecewisePareto, PolicyLimits, Sampled, SizeOfLoss, Truncated,
        Weibull,
    };

    fn sev(d: impl Into<Dist>) -> SeverityDist {
        SeverityDist::try_from(d.into()).unwrap()
    }

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol * b.abs().max(1.0)
    }

    /// `γ(k, t) = ∫_0^t u^(k-1) e^(-u) du = (k - 1)! (1 - e^(-t) Σ_{i<k} t^i / i!)`
    /// for a whole `k`, by parts. The bracket cancels for a small `t`, so
    /// the tests keep `t` at 1 or more.
    fn lower_gamma(k: i32, t: f64) -> f64 {
        let (mut term, mut sum, mut factorial) = (1.0, 1.0, 1.0);
        for i in 1..k {
            term *= t / f64::from(i);
            sum += term;
            factorial *= f64::from(i);
        }
        factorial * (1.0 - (-t).exp() * sum)
    }

    /// The skewness and the excess kurtosis from raw moments of orders 1 to
    /// 4, with no guard.
    fn from_raw(m: [f64; 4]) -> (f64, f64) {
        central(&m, 0.0)
    }

    #[test]
    fn an_exponential_capped_at_a_limit_has_its_closed_moments() {
        // E[min(X, L)^k] = ∫_0^L k x^(k-1) S(x) dx with S(x) = exp(-x / θ),
        // which is k θ^k γ(k, L / θ) on substituting u = x / θ.
        let theta = 100.0_f64;
        for limit in [150.0, 400.0, 3000.0] {
            let t = limit / theta;
            let raw = [1, 2, 3, 4].map(|k| f64::from(k) * theta.powi(k) * lower_gamma(k, t));
            let (skewness, kurtosis) = from_raw(raw);
            // The exponential has a closed layer third moment; the gamma of
            // shape 1 is the same loss and goes by quadrature.
            let exponential = sev(Exponential::new(theta).unwrap());
            let gamma = sev(Gamma::new(1.0, theta).unwrap());
            for base in [exponential, gamma] {
                let capped = PolicyLimits::new(base, vec![limit], vec![1.0]).unwrap();
                let third = capped.third_moment().unwrap();
                let fourth = capped.fourth_moment().unwrap();
                assert!((third / raw[2] - 1.0).abs() < 1e-12, "{limit}: {third}");
                assert!((fourth / raw[3] - 1.0).abs() < 1e-12, "{limit}: {fourth}");
                let d = Dist::from(capped);
                assert!(close(d.skewness(), skewness, 1e-9), "{limit}");
                assert!(close(d.excess_kurtosis(), kurtosis, 1e-9), "{limit}");
            }
        }
    }

    #[test]
    fn an_exponential_truncated_to_a_window_has_its_closed_moments() {
        // An exponential has no memory, so Y = X - a given a < X <= b has
        // the density exp(-y / θ) / (θ (1 - exp(-w / θ))) on (0, w], with
        // w = b - a, and E[Y^k] = θ^k γ(k + 1, w / θ) / (1 - exp(-w / θ)).
        // X = a + Y, so E[X^k] = Σ C(k, i) a^(k - i) E[Y^i], and the
        // skewness and the excess kurtosis are those of Y.
        let theta = 100.0_f64;
        for (a, b) in [(50.0, 300.0), (0.0, 250.0), (1000.0, 1100.0)] {
            let t = (b - a) / theta;
            let y = [1, 2, 3, 4].map(|k| theta.powi(k) * lower_gamma(k + 1, t) / -(-t).exp_m1());
            let third = a.powi(3) + 3.0 * a * a * y[0] + 3.0 * a * y[1] + y[2];
            let fourth =
                a.powi(4) + 4.0 * a.powi(3) * y[0] + 6.0 * a * a * y[1] + 4.0 * a * y[2] + y[3];
            let (skewness, kurtosis) = from_raw(y);
            let exponential = sev(Exponential::new(theta).unwrap());
            let gamma = sev(Gamma::new(1.0, theta).unwrap());
            for inner in [exponential, gamma] {
                let cut = Truncated::new(inner, a, b).unwrap();
                let got = cut.third_moment().unwrap();
                assert!((got / third - 1.0).abs() < 1e-12, "{a} {b}: {got}");
                let got = cut.fourth_moment().unwrap();
                assert!((got / fourth - 1.0).abs() < 1e-12, "{a} {b}: {got}");
                let d = Dist::from(cut);
                assert!(close(d.skewness(), skewness, 1e-9), "{a} {b}");
                assert!(close(d.excess_kurtosis(), kurtosis, 1e-9), "{a} {b}");
            }
        }
        // Above a threshold alone the loss is the exponential again, moved.
        let above = Truncated::new(sev(Gamma::new(1.0, theta).unwrap()), 200.0, f64::INFINITY);
        let d = Dist::from(above.unwrap());
        assert!(close(d.skewness(), 2.0, 1e-9) && close(d.excess_kurtosis(), 6.0, 1e-9));
    }

    #[test]
    fn a_wrapper_that_changes_nothing_keeps_the_shape() {
        let lognormal = Dist::from(Lognormal::new(7.0, 0.9).unwrap());
        let gamma = Dist::from(Gamma::new(2.5, 400.0).unwrap());
        for inner in [lognormal, gamma] {
            let (skewness, kurtosis) = (inner.skewness(), inner.excess_kurtosis());
            let s = sev(inner.clone());
            // The window (0, ∞) and one infinite limit go by the family's
            // closed raw moments, whose central moments keep 1e-9 here.
            let whole = Dist::from(Truncated::new(s.clone(), 0.0, f64::INFINITY).unwrap());
            let open = PolicyLimits::new(s.clone(), vec![f64::INFINITY], vec![1.0]).unwrap();
            for d in [whole, Dist::from(open)] {
                assert!(close(d.skewness(), skewness, 1e-9), "{}", d.family());
                assert!(close(d.excess_kurtosis(), kurtosis, 1e-9), "{}", d.family());
            }
            // Free of location and scale: exactly the inner severity's.
            for (scale, shift) in [(1.0, 0.0), (3.0, 0.0), (2.0, 100.0), (0.5, 1e9)] {
                let d = Dist::from(Affine::new(s.clone(), scale, shift).unwrap());
                assert_eq!(d.skewness().to_bits(), skewness.to_bits());
                assert_eq!(d.excess_kurtosis().to_bits(), kurtosis.to_bits());
            }
            assert_eq!(s.skewness().to_bits(), skewness.to_bits());
            assert_eq!(s.excess_kurtosis().to_bits(), kurtosis.to_bits());
        }
    }

    #[test]
    fn a_moment_that_does_not_exist_leaves_its_statistic_nan() {
        // A Pareto has a k-th moment for alpha > k. Its skewness is
        // 2 (1 + a) / (a - 3) sqrt((a - 2) / a) and its excess kurtosis
        // 6 (a^3 + a^2 - 6 a - 2) / (a (a - 3) (a - 4)).
        let pareto = |alpha: f64| Pareto::new(100.0, alpha).unwrap();
        let heavy = Dist::from(pareto(2.5));
        assert!(heavy.skewness().is_nan() && heavy.excess_kurtosis().is_nan());
        let a = 3.5_f64;
        let middle = Dist::from(pareto(a));
        let skewness = 2.0 * (1.0 + a) / (a - 3.0) * ((a - 2.0) / a).sqrt();
        assert!(close(middle.skewness(), skewness, 1e-9));
        assert!(middle.excess_kurtosis().is_nan());
        let a = 4.5_f64;
        let light = Dist::from(pareto(a));
        let kurtosis = 6.0 * (a.powi(3) + a * a - 6.0 * a - 2.0) / (a * (a - 3.0) * (a - 4.0));
        assert!(close(light.excess_kurtosis(), kurtosis, 1e-9));
        // The condition passes through a window that is open above and a
        // band with no limit, and a finite bound lifts it.
        let above = Truncated::new(sev(pareto(3.5)), 200.0, f64::INFINITY).unwrap();
        assert_eq!(above.fourth_moment(), Some(f64::INFINITY));
        let above = Dist::from(above);
        assert!(above.skewness().is_finite() && above.excess_kurtosis().is_nan());
        let profile = |limits: Vec<f64>| {
            let weights = vec![1.0; limits.len()];
            Dist::from(PolicyLimits::new(sev(pareto(3.5)), limits, weights).unwrap())
        };
        let open = profile(vec![500.0, f64::INFINITY]);
        assert!(open.skewness().is_finite() && open.excess_kurtosis().is_nan());
        let capped = profile(vec![500.0, 2000.0]);
        assert!(capped.skewness().is_finite() && capped.excess_kurtosis().is_finite());
        let window = Dist::from(Truncated::new(sev(pareto(2.5)), 200.0, 900.0).unwrap());
        assert!(window.skewness().is_finite() && window.excess_kurtosis().is_finite());
    }

    #[test]
    fn a_power_tail_without_closed_moments_is_decided_by_the_quadrature() {
        // A piecewise Pareto of one piece is the Pareto, and has no closed
        // third or fourth moment in the crate: the integrals from the
        // threshold decide what exists, and give the Pareto's closed forms.
        let piece =
            |alpha: f64| Dist::from(PiecewisePareto::new(vec![100.0], vec![alpha]).unwrap());
        let heavy = piece(2.5);
        assert!(heavy.skewness().is_nan() && heavy.excess_kurtosis().is_nan());
        let middle = piece(3.5);
        let want = Dist::from(Pareto::new(100.0, 3.5).unwrap()).skewness();
        assert!(
            close(middle.skewness(), want, 1e-9),
            "{}",
            middle.skewness()
        );
        assert!(middle.excess_kurtosis().is_nan());
        let light = piece(6.0);
        let closed = Dist::from(Pareto::new(100.0, 6.0).unwrap());
        assert!(close(light.skewness(), closed.skewness(), 1e-9));
        assert!(close(
            light.excess_kurtosis(),
            closed.excess_kurtosis(),
            1e-9
        ));
    }

    #[test]
    fn the_closed_fourth_moments_agree_with_the_quadrature() {
        // E[X^4] = 4 ∫ x³ S(x) dx from zero, whatever the family: the
        // closed forms against a quadrature of the survival function.
        let lognormal = Lognormal::new(1.0, 0.5).unwrap();
        let gamma = Gamma::new(2.5, 40.0).unwrap();
        let mixture = Mixture::from_dists(vec![(0.25, sev(gamma)), (0.75, sev(lognormal))]);
        let bounded = Pareto::new(100.0, 2.5).unwrap().truncated(900.0).unwrap();
        let cases: Vec<(&str, SeverityDist)> = vec![
            ("lognormal", sev(lognormal)),
            ("gamma", sev(gamma)),
            ("exponential", sev(Exponential::new(70.0).unwrap())),
            ("weibull", sev(Weibull::new(1.7, 30.0).unwrap())),
            ("burr", sev(Burr::new(4.0, 1.8, 50.0).unwrap())),
            ("loglogistic", sev(Loglogistic::new(6.0, 20.0).unwrap())),
            (
                "inverse gamma",
                sev(InverseGamma::new(6.5, 2500.0).unwrap()),
            ),
            ("pareto", sev(Pareto::new(100.0, 6.0).unwrap())),
            ("truncated pareto", sev(bounded)),
            ("gpd", sev(Gpd::new(0.1, 300.0).unwrap())),
            (
                "shifted gpd",
                sev(Gpd::new(-0.2, 300.0).unwrap().shifted(500.0).unwrap()),
            ),
            ("affine", sev(Affine::new(sev(gamma), 2.0, 100.0).unwrap())),
            ("mixture", sev(mixture.unwrap())),
        ];
        for (name, d) in cases {
            let closed = d.fourth_moment().unwrap();
            let upper = d.quantile(1.0).unwrap();
            let quadrature = survival_moment(&d, 4, 0.0, upper, Some(d.mean()));
            assert!(
                (closed / quadrature - 1.0).abs() < 1e-10,
                "{name}: {closed} against {quadrature}"
            );
        }
        // Points, by hand: 0, 1 and 2 with masses 0.5, 0.3 and 0.2 give
        // 0.3 + 16 * 0.2; band averages 200 and 1200 with 3 claims and 1.
        let grid = Grid::new(1.0, vec![0.5, 0.3, 0.2]).unwrap();
        assert!((grid.fourth_moment().unwrap() - 3.5).abs() < 1e-14);
        let bands = SizeOfLoss::new(&[0.0, 500.0, 2000.0], &[3.0, 1.0], &[600.0, 1200.0]);
        let want = 0.75 * 200.0_f64.powi(4) + 0.25 * 1200.0_f64.powi(4);
        assert!((bands.unwrap().fourth_moment().unwrap() / want - 1.0).abs() < 1e-14);
        // What diverges is infinite, not a number.
        let infinite = Some(f64::INFINITY);
        assert_eq!(Pareto::new(100.0, 4.0).unwrap().fourth_moment(), infinite);
        assert_eq!(
            Burr::new(1.9, 2.0, 100.0).unwrap().fourth_moment(),
            infinite
        );
        assert_eq!(
            Loglogistic::new(4.0, 100.0).unwrap().fourth_moment(),
            infinite
        );
        assert_eq!(
            InverseGamma::new(4.0, 100.0).unwrap().fourth_moment(),
            infinite
        );
        assert_eq!(Gpd::new(0.25, 10.0).unwrap().fourth_moment(), infinite);
    }

    #[test]
    fn a_limit_below_the_base_severity_is_part_of_the_support() {
        // A Pareto from 100 with alpha 6 under a limit of 50 for half the
        // policies: the loss is 50 with probability 1/2 and the Pareto
        // otherwise, so E[X^k] = (50^k + alpha 100^k / (alpha - k)) / 2. The
        // base's lower end, 100, is not the loss's.
        let alpha = 6.0_f64;
        let base = sev(Pareto::new(100.0, alpha).unwrap());
        let d = PolicyLimits::new(base, vec![50.0, f64::INFINITY], vec![1.0, 1.0]).unwrap();
        let raw = [1, 2, 3, 4]
            .map(|k| 0.5 * (50.0_f64.powi(k) + alpha * 100.0_f64.powi(k) / (alpha - f64::from(k))));
        let (skewness, kurtosis) = from_raw(raw);
        let d = Dist::from(d);
        assert!(close(d.skewness(), skewness, 1e-9), "{}", d.skewness());
        assert!(close(d.excess_kurtosis(), kurtosis, 1e-9));
    }

    #[test]
    fn a_statistic_the_quadrature_cannot_give_is_nan() {
        // An inverse Gaussian has skewness 3 cv and excess kurtosis
        // 15 cv^2. It goes by quadrature from zero, where the raw moments
        // cancel as the coefficient of variation falls: what is returned is
        // within the tolerance, and the rest is NaN.
        let mut seen = [false; 3];
        for cv in [1.0, 0.5, 0.2, 0.12, 0.08, 0.05, 0.03, 0.01] {
            let d = Dist::from(InverseGaussian::from_mean_cv(1000.0, cv).unwrap());
            let (skewness, kurtosis) = (d.skewness(), d.excess_kurtosis());
            assert!(
                skewness.is_nan() || close(skewness, 3.0 * cv, TOLERANCE),
                "{cv}"
            );
            assert!(
                kurtosis.is_nan() || close(kurtosis, 15.0 * cv * cv, TOLERANCE),
                "{cv}: {kurtosis}"
            );
            if cv >= 0.12 {
                assert!(skewness.is_finite() && kurtosis.is_finite(), "{cv}");
                seen[0] = true;
            } else if cv >= 0.05 {
                assert!(skewness.is_finite() && kurtosis.is_nan(), "{cv}");
                seen[1] = true;
            } else {
                assert!(skewness.is_nan() && kurtosis.is_nan(), "{cv}");
                seen[2] = true;
            }
        }
        assert_eq!(seen, [true; 3]);
    }

    #[test]
    fn points_and_draws_sum_their_central_powers() {
        // A grid with mass p at 1 and 1 - p at 0: skewness
        // (1 - 2 p) / sqrt(p (1 - p)), excess kurtosis
        // (1 - 6 p (1 - p)) / (p (1 - p)).
        let p = 0.2_f64;
        let grid = Dist::from(Grid::new(1.0, vec![1.0 - p, p]).unwrap());
        let v = p * (1.0 - p);
        assert!(close(grid.skewness(), (1.0 - 2.0 * p) / v.sqrt(), 1e-13));
        assert!(close(grid.excess_kurtosis(), (1.0 - 6.0 * v) / v, 1e-13));
        // Draws 1, 2, 3 and 10 have mean 4 and central moments 12.5, 45 and
        // 348.5 (the deviations are -3, -2, -1 and 6).
        let draws = Dist::from(Sampled::new(vec![1.0, 2.0, 3.0, 10.0]).unwrap());
        assert!(close(draws.skewness(), 45.0 / 12.5_f64.powf(1.5), 1e-14));
        assert!(close(draws.excess_kurtosis(), 348.5 / 156.25 - 3.0, 1e-14));
        let flat = Dist::from(Sampled::new(vec![2.0, 2.0]).unwrap());
        assert!(flat.skewness().is_nan() && flat.excess_kurtosis().is_nan());
    }

    #[test]
    fn a_truncated_and_capped_lognormal_agrees_with_simulation() {
        // Lognormal(7, 1) losses above 1000, capped at 6000. The draws are
        // the definition: lognormal draws, those at or below 1000 dropped,
        // the rest capped, 4,000,000 of them at a fixed random number seed.
        let inner = Lognormal::new(7.0, 1.0).unwrap();
        let (lower, limit) = (1000.0, 6000.0);
        let above = Truncated::new(sev(inner), lower, f64::INFINITY).unwrap();
        let model = Dist::from(PolicyLimits::new(sev(above), vec![limit], vec![1.0]).unwrap());
        let mut rng = StreamRng::new(20_261_209, 0);
        let mut draws: Vec<f64> = Vec::with_capacity(4_000_000);
        while draws.len() < 4_000_000 {
            let batch = inner.sample(&mut rng, 1_000_000);
            draws.extend(
                batch
                    .into_iter()
                    .filter(|&x| x > lower)
                    .map(|x| x.min(limit)),
            );
        }
        draws.truncate(4_000_000);
        let n = draws.len() as f64;
        let mean = draws.iter().sum::<f64>() / n;
        let power = |k: i32| draws.iter().map(|x| (x - mean).powi(k)).sum::<f64>() / n;
        let sd = power(2).sqrt();
        let skewness = power(3) / sd.powi(3);
        // The sampling error of the skewness, by the delta method: with
        // z = (x - mean) / sd it is the standard deviation of
        // z^3 - 3 z - (3 / 2) skewness (z^2 - 1) over sqrt(n).
        let influence = |x: &f64| {
            let z = (x - mean) / sd;
            z.powi(3) - 3.0 * z - 1.5 * skewness * (z * z - 1.0)
        };
        let spread = (draws.iter().map(|x| influence(x).powi(2)).sum::<f64>() / n).sqrt();
        let standard_error = spread / n.sqrt();
        // About 1e-3: four standard errors is a tolerance of some 4e-3.
        assert!(standard_error < 2e-3, "{standard_error}");
        let exact = model.skewness();
        assert!(
            (skewness - exact).abs() < 4.0 * standard_error,
            "{skewness} against {exact}, standard error {standard_error}"
        );
        assert!((mean / model.mean() - 1.0).abs() < 2e-3);
    }
}

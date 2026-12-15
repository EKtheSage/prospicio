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
/// levels agree to `1e-12`, piece by piece between the points where the
/// survival function jumps or bends ([`Severity::breaks`]); the unit tests
/// of this module find the moments of capped and truncated exponentials
/// within `1e-12` of their closed forms and hold those of sampled profiles
/// with such points (limits over lognormal losses above a threshold and
/// over a Pareto) to this bound, which is ten times that.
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
    // The supplied statistics also cover supports unbounded below.
    if let Dist::Custom(d) = dist
        && let Some(stats) = d.shape_statistics()
    {
        return stats;
    }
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
        // And so a generalised Pareto from a negative location has those
        // of the one from zero: the moments below are of a loss from zero
        // up.
        Dist::GeneralizedPareto(d) if d.location() < 0.0 => d
            .shifted(0.0)
            .map_or((f64::NAN, f64::NAN), |d| shape_statistics(&Dist::from(d))),
        // The kappa's own, from its closed moments or from its quantile
        // function, whatever its lower end.
        Dist::Kappa(d) => (d.skewness(), d.excess_kurtosis()),
        Dist::Grid(d) => discrete(d.points(), d.mean()),
        Dist::SizeOfLoss(d) => discrete(d.points(), d.mean()),
        Dist::Sampled(d) => {
            let weight = 1.0 / d.len() as f64;
            discrete(d.draws().iter().map(|&x| (x, weight)), d.mean())
        }
        Dist::Truncated(d) => {
            // The window may open below the inner severity's lower end.
            let start = d
                .inner()
                .quantile(0.0)
                .map_or(d.lower(), |q| q.max(d.lower()));
            numerical(d.as_ref(), start)
        }
        other => other
            .as_severity()
            .map_or((f64::NAN, f64::NAN), |severity| {
                // A negative lower bound comes first: `quantile(0)` of a
                // mixture may be zero or above while a component starts
                // below zero, and there is then no statistic.
                let lower = severity.lower_bound();
                let start = severity.quantile(0.0).unwrap_or(0.0);
                numerical(severity, if lower < 0.0 { lower } else { start })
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
///
/// So is one whose divisor, the power `3/2` or the square of the variance,
/// is below the smallest normal number. A subnormal number carries a
/// rounding error of up to its own size, which the bound does not count,
/// and the third or the fourth raw moment of a loss that is not negative,
/// which is at least that power, may then be subnormal too: a uniform loss
/// on `[0, 1e-80]` had an excess kurtosis of -1.286 for -1.2.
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
    let skew = if mu2.powf(1.5) < f64::MIN_POSITIVE {
        f64::NAN
    } else {
        reliable(skew, error / skew.abs().max(1.0))
    };
    let kurt = match m.get(3) {
        Some(_) if mu2 * mu2 < f64::MIN_POSITIVE => f64::NAN,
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

/// The point about which [`numerical`] takes its moments, with the mean of
/// the loss above it: `start` when it is positive and no loss lies below
/// it, and `(0, mean)` otherwise. `start` is `quantile(0)`, which is not
/// the lower end of every support: policy limits report their base's, and
/// a limit may be lower still.
///
/// The test is in probability, `F` just below `start` being exactly zero.
/// A test in money (`E[(X - start)+]` against `E[X] - start`) lets through
/// a small probability far below `start`, which the third and the fourth
/// central moments do not forgive.
fn lower_end(severity: &(dyn Severity + Send + Sync), start: f64, mean: f64) -> (f64, f64) {
    if start.is_finite() && start > 0.0 && severity.cdf(start.next_down()) == 0.0 {
        (start, severity.stop_loss(start))
    } else {
        (0.0, mean)
    }
}

/// The skewness and the excess kurtosis of a severity without closed forms
/// for them, from the moments of `Y = X - a` of orders 1 to 4, with `a` the
/// lower end of the support (`start`, if no loss lies below it, and zero
/// otherwise, [`lower_end`]): both statistics are free of location, and the
/// raw moments of `Y` cancel less in a central moment than those of `X`
/// when the support starts far from zero (a truncation to a window, a
/// Pareto's threshold).
///
/// `E[Y]` and `E[Y^2]` are the severity's own layer moments above `a`.
/// `E[Y^3]` and `E[Y^4]` are the closed raw moments when `a = 0` and the
/// severity has them, and `k ∫ u^(k-1) S(a + u) du` by quadrature otherwise
/// ([`Severity::layer_third_moment`] and [`survival_moment`]). A moment that
/// is infinite, by the family's own condition or because the integral keeps
/// growing, leaves its statistic NaN. A loss that is bounded above has
/// every moment, so above a positive lower end its closed raw moments,
/// which serve about zero alone, are not read: a truncation's are
/// quadratures themselves.
///
/// The statistics then come from [`central`] with the moments' relative
/// error taken as [`QUADRATURE_NOISE`] and twice the rounding error the
/// severity states for its survival function
/// ([`Severity::survival_rounding`], a window's under any wrapper and in a
/// mixture): once for the values and once for the quadrature, which stops
/// at that error. A statistic in which the whole may exceed [`TOLERANCE`]
/// is NaN.
///
/// A severity that can be negative (a mixture with a component whose
/// origin lies below zero) has no statistic here: a layer attaches at zero
/// or above, so its layer moments are those of the positive part.
fn numerical(severity: &(dyn Severity + Send + Sync), start: f64) -> (f64, f64) {
    let nan = (f64::NAN, f64::NAN);
    if start < 0.0 {
        return nan;
    }
    let noise = QUADRATURE_NOISE + 2.0 * severity.survival_rounding();
    let (mean, variance) = (severity.mean(), severity.variance());
    if !(mean.is_finite() && variance.is_finite() && variance > 0.0) {
        return nan;
    }
    let (lower, y1) = lower_end(severity, start, mean);
    let upper = severity.quantile(1.0).unwrap_or(f64::INFINITY);
    let (third, fourth) = if lower == 0.0 || upper == f64::INFINITY {
        (severity.third_moment(), severity.fourth_moment())
    } else {
        (None, None)
    };
    if third == Some(f64::INFINITY) {
        return nan;
    }
    let y2 = severity.layer_second_moment(f64::INFINITY, lower);
    // The width and not an infinite limit, under which the layer moment
    // would read the closed raw moment to see whether it is infinite.
    let y3 = match third {
        Some(closed) if lower == 0.0 => closed,
        _ => severity.layer_third_moment(upper - lower, lower),
    };
    if !(y2.is_finite() && y3.is_finite()) {
        return nan;
    }
    let y4 = match fourth {
        Some(closed) if lower == 0.0 || closed == f64::INFINITY => closed,
        _ => survival_moment(severity, 4, lower, upper - lower, Some(y1)),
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
    /// scales and shifts, whatever the sign of the shift, and a generalised
    /// Pareto from a negative location that of the one from zero; a mixture
    /// that holds a component which can be negative has none (NaN). A
    /// [`Grid`](crate::Grid), a
    /// [`SizeOfLoss`](crate::SizeOfLoss) and a [`Sampled`](crate::Sampled)
    /// sum the powers of the distance to the mean over their points.
    /// A [`Custom`](crate::Custom) law with supplied statistics uses them
    /// directly, with the accuracy of the source.
    ///
    /// Any other severity (truncated, capped by policy limits, a mixture,
    /// a Pareto, and so on) goes by the first four moments of the loss
    /// above the lower end of its support: the third and the fourth from
    /// the family's closed form when it has one and the support starts at
    /// zero, and from a quadrature of the survival function otherwise,
    /// split at the points where that function jumps or bends
    /// ([`Severity::breaks`]: policy limits, the band averages of a
    /// size-of-loss table, the ends of a mixture's components and of a
    /// wrapped severity). The
    /// moments are taken to be right to `1e-11`, and the value is NaN where
    /// that may leave an error above `1e-6`: for a skewness, when the
    /// coefficient of variation of the loss above the lower end is below
    /// about 4%. In the unit tests the route agrees to `1e-9` with the
    /// closed forms of capped and truncated exponentials, of lognormal
    /// losses above a threshold under three limits, of a Pareto under two
    /// to four limits and of two Paretos mixed, and with the lognormal's
    /// and the gamma's own through a wrapper that changes nothing; over
    /// 120 sampled profiles of each kind it agrees to `1e-7`, which is what
    /// those closed forms keep. The bound does not cover a survival
    /// function with a jump or a bend that the severity does not report:
    /// a [`Custom`](crate::Custom) severity with one, and a
    /// [`Grid`](crate::Grid) under a wrapper, are integrated across them.
    ///
    /// On the routes that divide by a power of the variance (the
    /// Weibull, the exponential, the Burr and the loglogistic by their raw
    /// moments, and every severity of the last paragraph), the value is
    /// also NaN where that power, `σ³`, is below the smallest normal
    /// number, a standard deviation below about `1e-103`: a subnormal
    /// number has lost its digits.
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
    /// coefficient of variation below about 11%. Where the routes divide
    /// by `σ⁴` and it is below the smallest normal number, a standard
    /// deviation below about `1e-77`, the value is NaN as well.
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
    fn a_subnormal_power_of_the_variance_leaves_the_statistic_nan() {
        // A uniform loss on `[0, θ]` has raw moments `θ^k / (k + 1)`, a
        // skewness of 0 and an excess kurtosis of -6/5. On `[0, 1e-80]`
        // the fourth is `2e-321` and the square of the variance `7e-323`,
        // both subnormal: the excess kurtosis came out as -1.286.
        let uniform = |scale: f64| {
            let m: Vec<f64> = (1..=4).map(|k| scale.powi(k) / f64::from(k + 1)).collect();
            central(&m, 2.0 * f64::EPSILON)
        };
        let (skew, kurt) = uniform(1e-80);
        assert!(skew.abs() < 1e-9 && kurt.is_nan(), "{skew} {kurt}");
        let (skew, kurt) = uniform(1e-75);
        assert!(
            skew.abs() < 1e-9 && (kurt + 1.2).abs() < 1e-9,
            "{skew} {kurt}"
        );
        // The power 3/2 of the variance is subnormal from a scale near
        // `1e-103`.
        let (skew, kurt) = uniform(1e-104);
        assert!(skew.is_nan() && kurt.is_nan(), "{skew} {kurt}");
        // The same through the families: a Weibull with shape 2 from its
        // raw moments, and the beta with shapes 1 and 1, the uniform, by
        // the general route.
        let weibull = Dist::from(Weibull::new(2.0, 1e-80).unwrap());
        assert!(weibull.excess_kurtosis().is_nan() && weibull.skewness().is_finite());
        let beta = Dist::from(crate::Beta::new(1.0, 1.0, 1e-80).unwrap());
        assert!(beta.excess_kurtosis().is_nan());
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

    /// `E[min(X, L)^k]` of a Pareto from `t` with index `alpha` (not `k`):
    /// `t^k + k ∫_t^L x^(k-1) (t / x)^alpha dx`, which is
    /// `t^k (1 + k ((L / t)^(k - alpha) - 1) / (k - alpha))`, and
    /// `alpha t^k / (alpha - k)` with no limit.
    fn capped_pareto(t: f64, alpha: f64, limit: f64, k: i32) -> f64 {
        let kf = f64::from(k);
        if limit == f64::INFINITY {
            return alpha * t.powi(k) / (alpha - kf);
        }
        t.powi(k) * (1.0 + kf * ((limit / t).powf(kf - alpha) - 1.0) / (kf - alpha))
    }

    /// `E[min(X, L)^k | X > a]` of a lognormal for `L > a`, from the normal
    /// distribution function: with `z(x) = (ln x - μ) / σ`,
    /// `E[X^k; a < X <= L] = exp(k μ + k² σ² / 2) (Φ(z(L) - k σ) - Φ(z(a) - k σ))`,
    /// to which the capped losses add `L^k Φ(-z(L))`, all over `Φ(-z(a))`.
    fn capped_lognormal_above(mu: f64, sigma: f64, a: f64, limit: f64, k: i32) -> f64 {
        use prospicio_math::special::norm_cdf;
        let kf = f64::from(k);
        let z = |x: f64| (x.ln() - mu) / sigma;
        let inside = (kf * mu + 0.5 * kf * kf * sigma * sigma).exp()
            * (norm_cdf(z(limit) - kf * sigma) - norm_cdf(z(a) - kf * sigma));
        (inside + limit.powi(k) * norm_cdf(-z(limit))) / norm_cdf(-z(a))
    }

    #[test]
    fn several_limits_above_a_positive_lower_end_keep_the_closed_moments() {
        // Lognormal losses above 1000 under three limits: the atoms at the
        // two lower limits lie inside the range of the integral of the
        // fourth moment, taken from the lower end 1000.
        let (mu, sigma, a) = (5.009826116808247, 1.965716906354115, 1000.0);
        let limits = vec![37838.16636822396, 1898.4766658518056, 37793.940051881065];
        let weights = vec![0.4801545125426464, 0.6051593061278185, 0.7575751418822856];
        let total: f64 = weights.iter().sum();
        let raw = [1, 2, 3, 4].map(|k| {
            limits
                .iter()
                .zip(&weights)
                .map(|(&l, w)| w / total * capped_lognormal_above(mu, sigma, a, l, k))
                .sum::<f64>()
        });
        let (skewness, kurtosis) = from_raw(raw);
        let above = |inner: Lognormal| sev(Truncated::new(sev(inner), a, f64::INFINITY).unwrap());
        let inner = Lognormal::new(mu, sigma).unwrap();
        let capped = PolicyLimits::new(above(inner), limits.clone(), weights.clone()).unwrap();
        assert!((capped.mean() / raw[0] - 1.0).abs() < 1e-12);
        let third = capped.third_moment().unwrap();
        let fourth = capped.fourth_moment().unwrap();
        assert!((third / raw[2] - 1.0).abs() < 1e-11, "{third} {}", raw[2]);
        assert!((fourth / raw[3] - 1.0).abs() < 1e-11, "{fourth} {}", raw[3]);
        let d = Dist::from(capped);
        assert!(close(d.skewness(), skewness, 1e-9), "{}", d.skewness());
        assert!(
            close(d.excess_kurtosis(), kurtosis, 1e-9),
            "{} against {kurtosis}",
            d.excess_kurtosis()
        );
        // The same loss with the wrappers the other way round: every limit
        // is above 1000, so the capped loss is above 1000 when the loss is.
        let capped = PolicyLimits::new(sev(inner), limits.clone(), weights.clone()).unwrap();
        let window = Truncated::new(sev(capped), a, f64::INFINITY).unwrap();
        let third = window.third_moment().unwrap();
        let fourth = window.fourth_moment().unwrap();
        assert!((third / raw[2] - 1.0).abs() < 1e-11, "{third} {}", raw[2]);
        assert!((fourth / raw[3] - 1.0).abs() < 1e-11, "{fourth} {}", raw[3]);
        let d = Dist::from(window);
        assert!(close(d.skewness(), skewness, 1e-9), "{}", d.skewness());
        assert!(close(d.excess_kurtosis(), kurtosis, 1e-9));
        // The fit these statistics feed: the closed mean and excess
        // kurtosis as targets give the lognormal back. With the kurtosis
        // taken across the atoms the search converged on a meanlog of 4.83.
        use crate::severity_fit::Family;
        use crate::target_fit::{Statistic, Target, Wrapper, fit_targets_wrapped};
        let wrappers = [
            Wrapper::Truncated {
                lower: a,
                upper: f64::INFINITY,
            },
            Wrapper::PolicyLimits { limits, weights },
        ];
        let targets = [
            Target::new(Statistic::Mean, raw[0]),
            Target::new(Statistic::ExcessKurtosis, kurtosis),
        ];
        let fit = fit_targets_wrapped(Family::Lognormal, &wrappers, &targets, None).unwrap();
        let fitted = fit.parameters();
        assert!((fitted[0] - mu).abs() < 1e-5, "{fitted:?}");
        assert!((fitted[1] - sigma).abs() < 1e-5, "{fitted:?}");
    }

    #[test]
    fn limits_over_a_pareto_keep_the_closed_moments() {
        // The Pareto's survival function bends at its threshold and the
        // capped loss has an atom at each limit.
        let open = f64::INFINITY;
        let cases: [(f64, f64, Vec<f64>, Vec<f64>); 4] = [
            (1451.68, 5.3043, vec![157_592.8, open], vec![1.0, 1.0]),
            (100.0, 4.5, vec![500.0, 2000.0], vec![1.0, 3.0]),
            (
                100.0,
                6.0,
                vec![150.0, 400.0, 130.0, 2500.0],
                vec![1.0, 2.0, 3.0, 4.0],
            ),
            (100.0, 10.5, vec![110.0, 150.0], vec![2.0, 1.0]),
        ];
        for (t, alpha, limits, weights) in cases {
            let total: f64 = weights.iter().sum();
            let raw = [1, 2, 3, 4].map(|k| {
                limits
                    .iter()
                    .zip(&weights)
                    .map(|(&l, w)| w / total * capped_pareto(t, alpha, l, k))
                    .sum::<f64>()
            });
            let (skewness, kurtosis) = from_raw(raw);
            let base = sev(Pareto::new(t, alpha).unwrap());
            let capped = PolicyLimits::new(base, limits, weights).unwrap();
            let third = capped.third_moment().unwrap();
            let fourth = capped.fourth_moment().unwrap();
            assert!((third / raw[2] - 1.0).abs() < 1e-11, "{alpha}: {third}");
            assert!((fourth / raw[3] - 1.0).abs() < 1e-11, "{alpha}: {fourth}");
            let d = Dist::from(capped);
            let (got, got4) = (d.skewness(), d.excess_kurtosis());
            assert!(close(got, skewness, 1e-9), "{alpha}: {got}");
            assert!(
                close(got4, kurtosis, 1e-9),
                "{alpha}: {got4} against {kurtosis}"
            );
        }
        // A steep Pareto under one limit, taken from zero across the
        // threshold: the raw moments alone, since their central moments
        // cancel in the closed form too.
        for alpha in [30.5, 70.5, 140.5, 286.5] {
            for limit in [150.0, 400.0] {
                let base = sev(Pareto::new(100.0, alpha).unwrap());
                let capped = PolicyLimits::new(base, vec![limit], vec![1.0]).unwrap();
                let third = capped.third_moment().unwrap();
                let fourth = capped.fourth_moment().unwrap();
                let want = [3, 4].map(|k| capped_pareto(100.0, alpha, limit, k));
                assert!(
                    (third / want[0] - 1.0).abs() < 1e-11,
                    "{alpha} {limit}: {third}"
                );
                assert!(
                    (fourth / want[1] - 1.0).abs() < 1e-11,
                    "{alpha} {limit}: {fourth}"
                );
            }
        }
    }

    #[test]
    fn a_mixture_of_paretos_from_different_thresholds_keeps_the_closed_moments() {
        // E[X^k] = Σ w alpha t^k / (alpha - k): the mixture's survival
        // function bends where the later component starts.
        let cases = [
            (0.3, (100.0, 6.0), (300.0, 7.0)),
            (
                0.07215054184522711,
                (160.31997682352292, 50.044967684763684),
                (682.0803546944551, 16.981668931294696),
            ),
        ];
        for (w, first, second) in cases {
            let raw = [1, 2, 3, 4].map(|k| {
                w * capped_pareto(first.0, first.1, f64::INFINITY, k)
                    + (1.0 - w) * capped_pareto(second.0, second.1, f64::INFINITY, k)
            });
            let (skewness, kurtosis) = from_raw(raw);
            let pareto = |(t, alpha): (f64, f64)| Pareto::new(t, alpha).unwrap();
            let native = Mixture::from_dists(vec![
                (w, sev(pareto(first))),
                (1.0 - w, sev(pareto(second))),
            ]);
            let boxed = Mixture::new(vec![
                (
                    w,
                    Box::new(pareto(first)) as Box<dyn Severity + Send + Sync>,
                ),
                (1.0 - w, Box::new(pareto(second))),
            ]);
            for mixture in [native.unwrap(), boxed.unwrap()] {
                let d = Dist::from(mixture);
                let (got, got4) = (d.skewness(), d.excess_kurtosis());
                assert!(close(got, skewness, 1e-9), "{w}: {got} against {skewness}");
                assert!(
                    close(got4, kurtosis, 1e-9),
                    "{w}: {got4} against {kurtosis}"
                );
            }
        }
    }

    #[test]
    fn sampled_profiles_keep_the_closed_moments() {
        // Parameters drawn at a fixed random number seed, each case with a
        // jump or a bend inside the range of its integrals: lognormal losses
        // above a threshold under one to four limits (the wrappers in both
        // orders), a Pareto under one to four limits, and two Paretos mixed.
        // The raw moments are held to 1e-11, the error the guard allows
        // for; the statistics to 1e-7, which is what the closed central
        // moments about zero keep here themselves.
        use prospicio_math::special::norm_cdf;
        let mut rng = StreamRng::new(1339, 0);
        let mut uniform = |lo: f64, hi: f64| lo + (hi - lo) * rng.next_open01();
        let check = |d: SeverityDist, raw: [f64; 4], label: &str| {
            let third = d.third_moment().unwrap();
            let fourth = d.fourth_moment().unwrap();
            assert!((third / raw[2] - 1.0).abs() < 1e-11, "{label}: {third}");
            assert!((fourth / raw[3] - 1.0).abs() < 1e-11, "{label}: {fourth}");
            let (skewness, kurtosis) = from_raw(raw);
            let (got, got4) = (d.skewness(), d.excess_kurtosis());
            assert!(close(got, skewness, 1e-7), "{label}: {got} {skewness}");
            assert!(close(got4, kurtosis, 1e-7), "{label}: {got4} {kurtosis}");
        };
        for case in 0..120 {
            let count = 1 + case % 4;
            let weights: Vec<f64> = (0..count).map(|_| uniform(0.1, 1.0)).collect();
            let total: f64 = weights.iter().sum();
            let mix = |limits: &[f64], moment: &dyn Fn(f64) -> f64| {
                let terms = limits.iter().zip(&weights);
                terms.map(|(&l, w)| w / total * moment(l)).sum::<f64>()
            };
            // Every fifth profile has an uncapped band.
            let profile = |base: f64, spread: Vec<f64>| -> Vec<f64> {
                let limit = |(i, s): (usize, f64)| {
                    if i == 0 && case % 5 == 0 {
                        f64::INFINITY
                    } else {
                        base * (1.0 + s.exp())
                    }
                };
                spread.into_iter().enumerate().map(limit).collect()
            };

            let (mu, sigma) = (uniform(4.0, 9.0), uniform(0.3, 2.2));
            let a = (mu + sigma * uniform(-1.5, 1.0)).exp();
            let limits = profile(a, (0..count).map(|_| uniform(0.05, 6.0)).collect());
            // With no limit, E[X^k | X > a] = exp(k μ + k² σ² / 2) Φ(k σ - z(a)) / Φ(-z(a)).
            let open = |k: i32| {
                let (kf, z) = (f64::from(k), (a.ln() - mu) / sigma);
                (kf * mu + 0.5 * kf * kf * sigma * sigma).exp() * norm_cdf(kf * sigma - z)
                    / norm_cdf(-z)
            };
            let raw = [1, 2, 3, 4].map(|k| {
                mix(&limits, &|l| {
                    if l.is_finite() {
                        capped_lognormal_above(mu, sigma, a, l, k)
                    } else {
                        open(k)
                    }
                })
            });
            let inner = sev(Lognormal::new(mu, sigma).unwrap());
            let above = sev(Truncated::new(inner.clone(), a, f64::INFINITY).unwrap());
            let capped = PolicyLimits::new(above, limits.clone(), weights.clone()).unwrap();
            check(sev(capped), raw, &format!("capped lognormal {case}"));
            let capped = PolicyLimits::new(inner, limits, weights.clone()).unwrap();
            let window = Truncated::new(sev(capped), a, f64::INFINITY).unwrap();
            check(sev(window), raw, &format!("lognormal window {case}"));

            let (t, alpha) = (uniform(50.0, 2000.0), uniform(4.3, 40.0));
            let limits = profile(t, (0..count).map(|_| uniform(-3.0, 4.0)).collect());
            let raw = [1, 2, 3, 4].map(|k| mix(&limits, &|l| capped_pareto(t, alpha, l, k)));
            let pareto = sev(Pareto::new(t, alpha).unwrap());
            let capped = PolicyLimits::new(pareto.clone(), limits, weights.clone()).unwrap();
            check(sev(capped), raw, &format!("capped pareto {case}"));

            let (t2, alpha2, w) = (
                uniform(50.0, 2000.0),
                uniform(4.3, 60.0),
                uniform(0.02, 0.98),
            );
            let raw = [1, 2, 3, 4].map(|k| {
                w * capped_pareto(t, alpha, f64::INFINITY, k)
                    + (1.0 - w) * capped_pareto(t2, alpha2, f64::INFINITY, k)
            });
            let other = sev(Pareto::new(t2, alpha2).unwrap());
            let mixture = Mixture::from_dists(vec![(w, pareto), (1.0 - w, other)]).unwrap();
            let d = Dist::from(mixture);
            let (skewness, kurtosis) = from_raw(raw);
            let (got, got4) = (d.skewness(), d.excess_kurtosis());
            assert!(close(got, skewness, 1e-7), "mixture {case}: {got}");
            assert!(close(got4, kurtosis, 1e-7), "mixture {case}: {got4}");
        }
    }

    #[test]
    fn a_small_probability_below_the_base_is_not_left_out() {
        // An exponential with mean 5 in the window (1000, 1010]: with no
        // memory, Y = X - 1000 is the exponential cut at 10, whose moments
        // are θ^k γ(k + 1, 2) / (1 - exp(-2)). One policy in 10^10 or in
        // 10^12 has a limit of 1, so the loss is 1 with that probability w:
        // about the mean m = w + (1 - w) m_b the central moments are
        // w (1 - m)^k + (1 - w) E[(X_b - m)^k], and the base's are its own
        // central moments c_i moved by d = m_b - m. The point 999 below the
        // base moves the kurtosis by w 999⁴ / σ⁴, 2 and 0.02 here, so the
        // lower end of the base, which `quantile(0)` reports, is not the
        // lower end of the loss: the statistic is right or it is NaN.
        let theta = 5.0_f64;
        let y =
            [1, 2, 3, 4].map(|k| theta.powi(k) * lower_gamma(k + 1, 2.0) / -(-2.0_f64).exp_m1());
        let c2 = y[1] - y[0] * y[0];
        let c3 = y[2] - 3.0 * y[0] * y[1] + 2.0 * y[0].powi(3);
        let c4 = y[3] - 4.0 * y[0] * y[2] + 6.0 * y[0] * y[0] * y[1] - 3.0 * y[0].powi(4);
        for w in [1e-10, 1e-12] {
            let base_mean = 1000.0 + y[0];
            let mean = w + (1.0 - w) * base_mean;
            let (low, d) = (1.0 - mean, base_mean - mean);
            let mu2 = w * low * low + (1.0 - w) * (c2 + d * d);
            let mu3 = w * low.powi(3) + (1.0 - w) * (c3 + 3.0 * c2 * d + d.powi(3));
            let mu4 =
                w * low.powi(4) + (1.0 - w) * (c4 + 4.0 * c3 * d + 6.0 * c2 * d * d + d.powi(4));
            let (skewness, kurtosis) = (mu3 / mu2.powf(1.5), mu4 / (mu2 * mu2) - 3.0);
            let base = Truncated::new(sev(Exponential::new(theta).unwrap()), 1000.0, 1010.0);
            let limits = vec![1.0, f64::INFINITY];
            let capped = PolicyLimits::new(sev(base.unwrap()), limits, vec![w, 1.0 - w]).unwrap();
            assert_eq!(capped.quantile(0.0).unwrap(), 1000.0);
            let d = Dist::from(capped);
            let (got, got4) = (d.skewness(), d.excess_kurtosis());
            assert!(
                got.is_nan() || close(got, skewness, TOLERANCE),
                "{w}: {got}"
            );
            assert!(
                got4.is_nan() || close(got4, kurtosis, TOLERANCE),
                "{w}: {got4} against {kurtosis}"
            );
        }
    }

    #[test]
    fn a_window_with_little_of_the_probability_above_its_lower_end_is_nan() {
        // On a window the survival function is a difference of two of the
        // inner severity's values, each right to about one part in 10^16 of
        // S(lower), so it keeps fewer digits the less of S(lower) the window
        // holds. A lognormal(7, 1.2) has a hazard rate of 6e-4 at 1000: a
        // window 1e-5 wide holds 6e-9 of the probability above 1000 and
        // leaves the moments about 1e-7, which the statistics of a nearly
        // uniform loss multiply by 40 and by 200. A window 0.01 wide leaves
        // 1e-10 and is given: nearly uniform, with a skewness near 0 and an
        // excess kurtosis near -6/5.
        let inner = sev(Lognormal::new(7.0, 1.2).unwrap());
        let narrow = Dist::from(Truncated::new(inner.clone(), 1000.0, 1000.00001).unwrap());
        assert!(narrow.skewness().is_nan() && narrow.excess_kurtosis().is_nan());
        let wider = Dist::from(Truncated::new(inner, 1000.0, 1000.01).unwrap());
        assert!(wider.skewness().abs() < 1e-4, "{}", wider.skewness());
        assert!((wider.excess_kurtosis() + 1.2).abs() < 1e-4);
    }

    #[test]
    fn a_window_from_below_a_pareto_threshold_keeps_the_closed_moments() {
        // A Pareto from t cut at T, by the window (0, T]: the density is
        // alpha t^alpha x^(-alpha - 1) / (1 - (t / T)^alpha) on (t, T], so
        // E[X^k] = alpha t^k ((T / t)^(k - alpha) - 1) / ((k - alpha) (1 - (t / T)^alpha)).
        let (t, top) = (100.0_f64, 150.0_f64);
        for alpha in [10.5, 30.5, 140.5] {
            let raw = [1, 2, 3, 4].map(|k| {
                let kf = f64::from(k);
                alpha * t.powi(k) * ((top / t).powf(kf - alpha) - 1.0)
                    / ((kf - alpha) * (1.0 - (t / top).powf(alpha)))
            });
            let window = Truncated::new(sev(Pareto::new(t, alpha).unwrap()), 0.0, top).unwrap();
            let third = window.third_moment().unwrap();
            let fourth = window.fourth_moment().unwrap();
            assert!((third / raw[2] - 1.0).abs() < 1e-11, "{alpha}: {third}");
            assert!((fourth / raw[3] - 1.0).abs() < 1e-11, "{alpha}: {fourth}");
            // The closed central moments lose about 2e-16 / cv^4 to the
            // cancellation of the raw ones about zero: 3e-12 at alpha 10.5
            // and 1e-7 at alpha 140.5, where the coefficient of variation is
            // 0.7%.
            let (skewness, kurtosis) = from_raw(raw);
            let tolerance = if alpha < 20.0 { 1e-9 } else { 1e-6 };
            let d = Dist::from(window);
            let (got, got4) = (d.skewness(), d.excess_kurtosis());
            assert!(
                close(got, skewness, tolerance),
                "{alpha}: {got} against {skewness}"
            );
            assert!(
                close(got4, kurtosis, tolerance),
                "{alpha}: {got4} against {kurtosis}"
            );
        }
    }

    #[test]
    fn a_window_in_a_mixture_or_under_limits_is_nan_as_the_window_alone() {
        // The rounding of a window's survival function reaches the moments
        // through whatever stands over it. A lognormal(7, 1.2) on a window
        // 1e-6 wide at 1000 has no skewness (the test above); as the one
        // component of a mixture it came back with -6.7e-6 for 3e-10 and
        // with an excess kurtosis 2.3e-5 off.
        let inner = sev(Lognormal::new(7.0, 1.2).unwrap());
        let window = |lower: f64, width: f64| {
            sev(Truncated::new(inner.clone(), lower, lower + width).unwrap())
        };
        let nan = |d: Dist| d.skewness().is_nan() && d.excess_kurtosis().is_nan();
        let narrow = window(1000.0, 1e-6);
        assert!(narrow.survival_rounding() > 1e-7);
        assert!(nan(narrow.dist().clone()));
        let one = Mixture::from_dists(vec![(1.0, narrow.clone())]).unwrap();
        assert_eq!(one.survival_rounding(), narrow.survival_rounding());
        assert!(nan(one.into()));
        // Two adjacent windows by halves, as boxed components.
        let parts: Vec<(f64, Box<dyn Severity + Send + Sync>)> = vec![
            (0.5, Box::new(narrow.clone())),
            (0.5, Box::new(window(1000.000001, 1e-6))),
        ];
        assert!(nan(Mixture::new(parts).unwrap().into()));
        let open = PolicyLimits::new(narrow.clone(), vec![f64::INFINITY], vec![1.0]).unwrap();
        assert_eq!(open.survival_rounding(), narrow.survival_rounding());
        assert!(nan(open.into()));
        // Scaled and shifted, the loss keeps the probabilities and their
        // error with them.
        let scaled = Affine::new(narrow.clone(), 2.0, 100.0).unwrap();
        assert_eq!(scaled.survival_rounding(), narrow.survival_rounding());
        // A window in that window divides its error by its own probability.
        let half = Truncated::new(narrow.clone(), 1000.0, 1000.0000005).unwrap();
        assert!(half.survival_rounding() > 2.0 * narrow.survival_rounding());
        // A window 0.01 wide is given, alone and in a mixture: nearly
        // uniform, with a skewness near 0 and an excess kurtosis near -6/5.
        let wider = Dist::from(Mixture::from_dists(vec![(1.0, window(1000.0, 0.01))]).unwrap());
        assert!(wider.skewness().abs() < 1e-4, "{}", wider.skewness());
        assert!((wider.excess_kurtosis() + 1.2).abs() < 1e-4);
    }

    #[test]
    fn the_higher_moments_of_a_window_with_little_of_the_probability_stop_at_its_rounding() {
        // A lognormal with a very large sdlog has a density proportional to
        // 1 / x on a window far narrower than its spread (the exponent
        // changes by 1e-8 or less across these), so the loss in (a, b] has
        // E[X^k] = (b^k - a^k) / (k ln(b / a)). The window holds 8e-6 to
        // 8e-9 of the probability above its lower end, and its survival
        // function keeps that many digits fewer. The third and the fourth
        // moment are right to that, and the statistics are within 1e-6 or
        // NaN. Their quadratures stop at that rounding: halving the panels
        // to resolve it took 150 ms and more for each of these (measured
        // by hand in a release build), against a third of a millisecond.
        let narrow = (1000.0_f64, 1100.0_f64, [1e4, 1e5, 1e6, 1e7]);
        let wide = (200.0, 5000.0, [1e6, 1e7, 1e8, 3e8]);
        for (a, b, spreads) in [narrow, wide] {
            let log = (b / a).ln();
            let raw = [1, 2, 3, 4].map(|k| (b.powi(k) - a.powi(k)) / (f64::from(k) * log));
            // About zero the closed central moments keep 1e-9 on the
            // narrower window (2e-16 over the fourth power of 2.7%).
            let (skewness, kurtosis) = from_raw(raw);
            for sdlog in spreads {
                let inner = sev(Lognormal::new(-2.485, sdlog).unwrap());
                let t = Truncated::new(inner, a, b).unwrap();
                let rounding = t.survival_rounding();
                assert!(rounding > 1e-12 && rounding < 1e-6, "{sdlog}: {rounding}");
                let third = t.third_moment().unwrap();
                let fourth = t.fourth_moment().unwrap();
                let allowed = 1e-9 + 2.0 * rounding;
                assert!(
                    (third / raw[2] - 1.0).abs() < allowed,
                    "{a} {sdlog}: {third}"
                );
                assert!(
                    (fourth / raw[3] - 1.0).abs() < allowed,
                    "{a} {sdlog}: {fourth}"
                );
                let d = Dist::from(t);
                let (got, got4) = (d.skewness(), d.excess_kurtosis());
                assert!(
                    got.is_nan() || close(got, skewness, TOLERANCE),
                    "{a} {sdlog}: {got} against {skewness}"
                );
                assert!(
                    got4.is_nan() || close(got4, kurtosis, TOLERANCE),
                    "{a} {sdlog}: {got4} against {kurtosis}"
                );
                if sdlog == spreads[0] {
                    assert!(got.is_finite() && got4.is_finite(), "{a} {sdlog}");
                }
                if rounding > 1e-7 {
                    assert!(got4.is_nan(), "{a} {sdlog}: {got4}");
                }
            }
        }
    }
}

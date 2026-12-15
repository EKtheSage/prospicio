//! A fit of a severity family to target statistics: a mean, a standard
//! deviation, a coefficient of variation, a skewness, an excess kurtosis or
//! a quantile, each with a value and a weight, for the actuary who has
//! summary figures and no data (`docs/design/distributions.md`).
//!
//! The fit minimises `Σ w ((fitted − target) / target)²` over the family's
//! parameters. The family may stand under fixed wrappers (a truncation to a
//! window, a scale and a shift, policy limits), whose terms the caller
//! gives: the targets are then statistics of the wrapped loss
//! ([`fit_targets_wrapped`]). The skewness and the excess kurtosis are
//! [`Dist::skewness`] and [`Dist::excess_kurtosis`]; a moment that does not
//! exist at a candidate makes its statistic NaN and the candidate
//! infeasible, and so does a statistic in which rounding may leave an error
//! above `1e-6` ([`TargetFit::statistic`]).

use std::cell::Cell;

use prospicio_core::{Error, Result};
use prospicio_math::special::{ln_gamma, norm_quantile};

use crate::dist::{Dist, SeverityDist};
use crate::distribution::Distribution;
use crate::grouped_fit::minimize;
use crate::severity_fit::Family;
use crate::shape::{TOLERANCE, moment_noise, reliable, shape_statistics};
use crate::truncated::window_rounding;
use crate::{Affine, Loglogistic, PolicyLimits, Truncated};

/// A statistic of a distribution that a target fit can match.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum Statistic {
    /// The mean.
    Mean,
    /// The standard deviation.
    StdDev,
    /// The coefficient of variation, the standard deviation over the mean.
    Cv,
    /// The skewness, the third standardised central moment.
    Skewness,
    /// The excess kurtosis, the fourth standardised central moment less 3.
    ExcessKurtosis,
    /// The quantile at a probability strictly between 0 and 1.
    Quantile(f64),
}

impl Statistic {
    /// The statistic's name, `"quantile"` for a quantile.
    pub fn name(self) -> &'static str {
        match self {
            Self::Mean => "mean",
            Self::StdDev => "std_dev",
            Self::Cv => "cv",
            Self::Skewness => "skewness",
            Self::ExcessKurtosis => "excess_kurtosis",
            Self::Quantile(_) => "quantile",
        }
    }

    /// The highest moment order the statistic needs to exist.
    fn order(self) -> u32 {
        match self {
            Self::Mean => 1,
            Self::StdDev | Self::Cv => 2,
            Self::Skewness => 3,
            Self::ExcessKurtosis => 4,
            Self::Quantile(_) => 0,
        }
    }

    /// Whether a target of this statistic must be positive.
    fn positive(self) -> bool {
        !matches!(self, Self::Skewness | Self::ExcessKurtosis)
    }

    /// Whether a target of this statistic fixes the scale.
    fn fixes_scale(self) -> bool {
        matches!(self, Self::Mean | Self::StdDev | Self::Quantile(_))
    }
}

/// One target: a statistic, the value to match and a weight (1 by default).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Target {
    statistic: Statistic,
    value: f64,
    weight: f64,
}

impl Target {
    /// A target of `statistic` at `value`, with weight 1.
    pub fn new(statistic: Statistic, value: f64) -> Self {
        Self {
            statistic,
            value,
            weight: 1.0,
        }
    }

    /// The same target with `weight`.
    pub fn weight(mut self, weight: f64) -> Self {
        self.weight = weight;
        self
    }

    /// The statistic.
    pub fn statistic(&self) -> Statistic {
        self.statistic
    }

    /// The value to match.
    pub fn value(&self) -> f64 {
        self.value
    }

    /// The weight.
    pub fn weight_of(&self) -> f64 {
        self.weight
    }
}

/// A fixed wrapper applied to the fitted family, in the order given: the
/// caller gives its terms and the fit leaves them as they are.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Wrapper {
    /// Conditional on `lower < X <= upper` ([`Truncated::new`]).
    Truncated {
        /// The lower end of the window, excluded.
        lower: f64,
        /// The upper end of the window, included; may be infinite.
        upper: f64,
    },
    /// `scale * X + shift` ([`Affine::new`]).
    Affine {
        /// The scale, positive.
        scale: f64,
        /// The shift, of either sign: a negative one puts the origin of
        /// the family below zero. No other wrapper stands over a loss that
        /// can then be negative, and a mean or a quantile target stays
        /// positive as under any wrapper, though the wrapped loss may have
        /// a mean or a quantile at or below zero.
        shift: f64,
    },
    /// `min(X, L)` with the limit `L` drawn by weight
    /// ([`PolicyLimits::new`]).
    PolicyLimits {
        /// The limits, positive; infinity for no limit.
        limits: Vec<f64>,
        /// The weight of each limit.
        weights: Vec<f64>,
    },
}

impl Wrapper {
    /// The wrapper's name: `"truncated"`, `"affine"` or `"policy_limits"`.
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Truncated { .. } => "truncated",
            Self::Affine { .. } => "affine",
            Self::PolicyLimits { .. } => "policy_limits",
        }
    }

    /// `dist` under this wrapper, by the wrapper's own constructor.
    fn apply(&self, dist: Dist) -> Result<Dist> {
        let severity = SeverityDist::try_from(dist)
            .map_err(|_| Error::Data("a sampled distribution cannot be wrapped".into()))?;
        Ok(match self {
            Self::Truncated { lower, upper } => Truncated::new(severity, *lower, *upper)?.into(),
            Self::Affine { scale, shift } => Affine::new(severity, *scale, *shift)?.into(),
            Self::PolicyLimits { limits, weights } => {
                PolicyLimits::new(severity, limits.clone(), weights.clone())?.into()
            }
        })
    }
}

/// `inner` under `wrappers`, applied in their order.
fn wrap(inner: &Dist, wrappers: &[Wrapper]) -> Result<Dist> {
    wrappers
        .iter()
        .try_fold(inner.clone(), |dist, wrapper| wrapper.apply(dist))
}

/// Refuses wrappers that no member of a family can stand under, by
/// building them over a placeholder: a loglogistic with shape 0.1, whose
/// density is positive on the whole half line and whose two tails are
/// power laws, so that it gives every window a member could reach a
/// positive probability. What fails is then the wrappers' own terms (a
/// scale that is not positive, weights that do not match the limits) or
/// their order (a window below an earlier shift or above an earlier cap).
fn validate_wrappers(wrappers: &[Wrapper]) -> Result<()> {
    let placeholder = Dist::from(Loglogistic::new(0.1, 1.0)?);
    wrap(&placeholder, wrappers).map(|_| ())
}

/// A severity fitted to target statistics.
#[derive(Debug, Clone)]
pub struct TargetFit {
    family: Family,
    dist: Dist,
    inner: Dist,
    wrappers: Vec<Wrapper>,
    parameters: Vec<f64>,
    targets: Vec<Target>,
    fitted: Vec<f64>,
    objective: f64,
    converged: bool,
}

impl TargetFit {
    /// The fitted family.
    pub fn family(&self) -> Family {
        self.family
    }

    /// The fitted distribution, whose statistics the targets are: the
    /// fitted member of the family under the wrappers, or that member
    /// itself when there are none.
    pub fn dist(&self) -> &Dist {
        &self.dist
    }

    /// The fitted member of the family, before the wrappers.
    pub fn inner(&self) -> &Dist {
        &self.inner
    }

    /// The wrappers, as given; empty for [`fit_targets`].
    pub fn wrappers(&self) -> &[Wrapper] {
        &self.wrappers
    }

    /// The parameters of the fitted member of the family, named by
    /// [`Family::parameter_names`].
    pub fn parameters(&self) -> &[f64] {
        &self.parameters
    }

    /// The targets, as given.
    pub fn targets(&self) -> &[Target] {
        &self.targets
    }

    /// The fitted value of each target's statistic, in the targets' order;
    /// NaN where [`TargetFit::statistic`] is, which only a target with a
    /// weight of zero can be.
    pub fn fitted(&self) -> &[f64] {
        &self.fitted
    }

    /// `(fitted − target) / target` for each target, in the targets' order;
    /// NaN where the fitted value is.
    pub fn relative_errors(&self) -> Vec<f64> {
        self.fitted
            .iter()
            .zip(&self.targets)
            .map(|(f, t)| (f - t.value) / t.value)
            .collect()
    }

    /// The minimised `Σ w ((fitted − target) / target)²`.
    pub fn objective(&self) -> f64 {
        self.objective
    }

    /// Any statistic of the fitted distribution, targeted or not; NaN where
    /// it does not exist, or where rounding may leave an error above `1e-6`
    /// in it (relative; absolute for a skewness or an excess kurtosis below
    /// 1). That happens to the Weibull, the Burr, the Lomax and the
    /// loglogistic, whose moments are log-gammas or sines that cancel in a
    /// central moment when the coefficient of variation is small: an excess
    /// kurtosis below a coefficient of variation of about 0.8%, a skewness
    /// below about 0.1%, a standard deviation below about 0.002%. It also
    /// happens to any moment of a Burr or a Lomax whose `alpha` is above
    /// about `1e8`, its Weibull or exponential limit to more digits than its
    /// log-gammas keep.
    ///
    /// Under wrappers the mean, the standard deviation, the coefficient of
    /// variation and the quantiles are the wrapped distribution's own, and
    /// the skewness and the excess kurtosis are [`Dist::skewness`] and
    /// [`Dist::excess_kurtosis`] of it, which under a truncation or policy
    /// limits integrate the survival function and are NaN where that may
    /// leave an error above `1e-6`. The rounding bound of the fitted member
    /// carries over: a moment of a wrapped Burr or Lomax whose `alpha` is
    /// above about `1e8` is NaN too. Under policy limits the standard
    /// deviation and the coefficient of variation are NaN for any family
    /// when the capped loss has a coefficient of variation below about
    /// 0.002%, as policy limits over a window far narrower than its
    /// distance from zero do: their variance is a difference of moments
    /// about zero. Under a negative shift the mean and the coefficient of
    /// variation are NaN for any family when the shift leaves less than
    /// about one part in `10^9` of the mean above it: the mean is then a
    /// difference that keeps fewer than six digits.
    pub fn statistic(&self, statistic: Statistic) -> f64 {
        self.candidate().statistic(statistic)
    }

    /// The fitted distribution as a candidate of the search.
    fn candidate(&self) -> Candidate<'_> {
        Candidate::new(&self.dist, &self.inner, !self.wrappers.is_empty())
    }

    /// Whether the simplex met its tolerance, which says that the search
    /// stopped and not that the targets are met: read
    /// [`TargetFit::objective`] or [`TargetFit::relative_errors`] for that.
    /// Targets that no member of the family meets (a Lomax has a coefficient
    /// of variation above 1) end near the edge of the parameters with a
    /// large objective, converged or not.
    pub fn converged(&self) -> bool {
        self.converged
    }
}

/// A distribution whose statistics are compared with the targets: a member
/// of the family, or that member under the wrappers.
struct Candidate<'a> {
    dist: &'a Dist,
    /// The bound on the relative rounding error of a moment of the member
    /// of the family ([`moment_noise`]).
    noise: f64,
    /// Whether `dist` is the member under wrappers.
    wrapped: bool,
    /// The rounding error of the distribution function on the windows of
    /// the wrappers ([`window_rounding`]); zero without a truncation.
    window: f64,
    /// The skewness and the excess kurtosis, computed once: under a
    /// truncation or policy limits they cost two quadratures.
    shape: Cell<Option<(f64, f64)>>,
}

impl<'a> Candidate<'a> {
    /// `dist`, which is `inner` itself or `inner` under wrappers.
    fn new(dist: &'a Dist, inner: &Dist, wrapped: bool) -> Self {
        Self {
            dist,
            noise: moment_noise(inner),
            wrapped,
            window: if wrapped { window_rounding(dist) } else { 0.0 },
            shape: Cell::new(None),
        }
    }

    /// The skewness and the excess kurtosis. Under wrappers they are NaN
    /// where the member's own moments are past the tolerance, which the
    /// member's closed forms see to themselves when there are none.
    fn shape(&self) -> (f64, f64) {
        if let Some(shape) = self.shape.get() {
            return shape;
        }
        let (skewness, kurtosis) = shape_statistics(self.dist);
        let noise = if self.wrapped { self.noise } else { 0.0 };
        let shape = (reliable(skewness, noise), reliable(kurtosis, noise));
        self.shape.set(Some(shape));
        shape
    }

    /// A statistic of the distribution, NaN where it does not exist or
    /// where its rounding error may be above the tolerance.
    fn statistic(&self, statistic: Statistic) -> f64 {
        // A window that holds too little of the member's probability keeps
        // too few digits of its distribution function for any statistic: a
        // variance sums a few integrals of it, each with that error.
        if 10.0 * self.window > TOLERANCE {
            return f64::NAN;
        }
        let (dist, noise) = (self.dist, self.noise);
        // A negative shift takes the mean towards zero and leaves the
        // rounding error of the member's own mean as it was. A closed mean
        // (a lognormal's, a gamma's: no bound of its own) is right to a
        // unit in the last place, which the shift magnifies as well.
        let shifted = negative_shift(dist);
        let closed = if shifted == 1.0 {
            0.0
        } else {
            f64::EPSILON * shifted
        };
        let v = match statistic {
            Statistic::Mean if noise > 0.0 => reliable(dist.mean(), noise * shifted),
            Statistic::Mean => reliable(dist.mean(), closed),
            Statistic::StdDev | Statistic::Cv => {
                let sd = dist.std_dev();
                let cv = sd / dist.mean();
                // The variance `m2 - m1^2` is `1 / (1 + 2 / cv^2)` of its terms'
                // sizes; the square root halves the error and the mean adds its
                // own. Under a negative shift the terms are those of the
                // loss above the shift, whose coefficient of variation is
                // the smaller, and the mean's error is the larger.
                let lost = if noise > 0.0 {
                    let above = cv / shifted;
                    noise * (0.5 + shifted + 1.0 / (above * above))
                } else if statistic == Statistic::Cv {
                    // The closed standard deviation over the shifted mean.
                    closed
                } else {
                    0.0
                };
                // Policy limits cancel in their variance whatever the
                // member's own bound is.
                let limits = if self.wrapped {
                    limits_cancellation(dist, Some(cv))
                } else {
                    0.0
                };
                let value = if statistic == Statistic::Cv { cv } else { sd };
                reliable(reliable(value, lost), limits)
            }
            Statistic::Skewness => self.shape().0,
            Statistic::ExcessKurtosis => self.shape().1,
            Statistic::Quantile(p) => dist.quantile(p).unwrap_or(f64::NAN),
        };
        if v.is_finite() { v } else { f64::NAN }
    }

    /// `Σ w ((fitted − target) / target)²` over the targets with a positive
    /// weight; NaN if any of those statistics does not exist.
    fn objective(&self, targets: &[Target]) -> f64 {
        let mut sum = 0.0;
        for t in targets.iter().filter(|t| t.weight > 0.0) {
            let f = self.statistic(t.statistic);
            if f.is_nan() {
                return f64::NAN;
            }
            sum += t.weight * ((f - t.value) / t.value).powi(2);
        }
        sum
    }
}

/// A bound on the relative rounding error that the policy limits in `dist`
/// leave in its standard deviation, for `dist` a member of a family under
/// wrappers. [`PolicyLimits`] takes its variance as `E[X²] - E[X]²` about
/// zero, each term right to about two units in the last place, so the
/// variance loses `2 ε (1 + 2 / cv²)` to cancellation with `cv` the capped
/// loss's own coefficient of variation, whatever the member (the bound of
/// [`moment_noise`] is zero for a lognormal and a gamma). A scale and a
/// shift over the limits change the outer coefficient of variation and
/// leave that loss as it is, so it is read at the limits themselves;
/// `outer` is the coefficient of variation of `dist` when the caller has
/// it. A variance that cancelled to nothing gives an infinite bound.
fn limits_cancellation(dist: &Dist, outer: Option<f64>) -> f64 {
    match dist {
        Dist::PolicyLimits(d) => {
            let cv = outer.unwrap_or_else(|| d.std_dev() / d.mean());
            let own = 2.0 * f64::EPSILON * (1.5 + 1.0 / (cv * cv));
            // A NaN bound stays NaN, and so no fit.
            if own.is_nan() {
                return own;
            }
            own.max(limits_cancellation(d.base().dist(), None))
        }
        Dist::Affine(d) => limits_cancellation(d.inner().dist(), None),
        Dist::Truncated(d) => limits_cancellation(d.inner().dist(), None),
        _ => 0.0,
    }
}

/// By how much a negative shift magnifies the relative rounding error of
/// the mean: the mean of the loss above the shift over the mean of `dist`,
/// for a `dist` whose outermost wrapper is a scale and a negative shift
/// (a mean of 5 left by a shift of -995 carries 200 times the error of the
/// 1000 it came from), and exactly 1 for any other. It is also the ratio of
/// the coefficient of variation of `dist` to that of the loss above the
/// shift.
fn negative_shift(dist: &Dist) -> f64 {
    match dist {
        Dist::Affine(d) if d.shift() < 0.0 => {
            let mean = dist.mean();
            ((mean - d.shift()) / mean).abs()
        }
        _ => 1.0,
    }
}

/// A statistic of `dist`, a member of a family with no wrappers.
#[cfg(test)]
fn statistic_of(dist: &Dist, statistic: Statistic) -> f64 {
    Candidate::new(dist, dist, false).statistic(statistic)
}

/// Bisects a decreasing `f` for `f(x) = target` on `[lo, hi]` in the
/// logarithm of `x`, clamping to the interval's ends.
fn solve_decreasing(f: impl Fn(f64) -> f64, target: f64, lo: f64, hi: f64) -> f64 {
    let (mut a, mut b) = (lo.ln(), hi.ln());
    if f(lo) <= target {
        return lo;
    }
    if f(hi) >= target {
        return hi;
    }
    for _ in 0..200 {
        let mid = 0.5 * (a + b);
        if f(mid.exp()) > target {
            a = mid;
        } else {
            b = mid;
        }
    }
    (0.5 * (a + b)).exp()
}

/// The Weibull shape with coefficient of variation `cv`.
fn weibull_shape_for_cv(cv: f64) -> f64 {
    let cv_of = |k: f64| {
        (ln_gamma(1.0 + 2.0 / k) - 2.0 * ln_gamma(1.0 + 1.0 / k))
            .exp_m1()
            .max(0.0)
            .sqrt()
    };
    solve_decreasing(cv_of, cv, 0.1, 200.0)
}

/// The loglogistic shape (above 2) with coefficient of variation `cv`.
fn loglogistic_shape_for_cv(cv: f64) -> f64 {
    let sinc = |r: f64| r / r.sin();
    let cv_of = |s: f64| {
        let pi = std::f64::consts::PI;
        let ratio = sinc(2.0 * pi / s) / sinc(pi / s).powi(2);
        (ratio - 1.0).max(0.0).sqrt()
    };
    solve_decreasing(cv_of, cv, 2.0001, 500.0)
}

/// The family's parameters for a mean and a coefficient of variation,
/// with the shape parameters lifted so that moments up to `order` exist
/// with a margin of 1 (`alpha` is the Burr's tail index trial).
fn from_mean_cv(family: Family, mean: f64, cv: f64, order: u32, burr_alpha: f64) -> Vec<f64> {
    let lift = f64::from(order) + 1.0;
    match family {
        Family::Lognormal => {
            let s2 = cv.mul_add(cv, 1.0).ln();
            vec![mean.ln() - 0.5 * s2, s2.sqrt()]
        }
        Family::Gamma => vec![1.0 / (cv * cv), mean * cv * cv],
        Family::Weibull => {
            let k = weibull_shape_for_cv(cv);
            vec![k, mean / ln_gamma(1.0 + 1.0 / k).exp()]
        }
        Family::Exponential => vec![mean],
        Family::Lomax => {
            let a = if cv > 1.0 {
                2.0 * cv * cv / (cv * cv - 1.0)
            } else {
                10.0
            };
            let a = a.max(lift);
            vec![a, mean * (a - 1.0)]
        }
        Family::Loglogistic => {
            let s = loglogistic_shape_for_cv(cv).max(lift);
            let r = std::f64::consts::PI / s;
            vec![s, mean / (r / r.sin())]
        }
        Family::Burr => {
            let g = (1.3 / cv).clamp(0.4, 6.0);
            let a = burr_alpha.max(lift / g);
            let r = 1.0 / g;
            let m1 = (ln_gamma(1.0 + r) + ln_gamma(a - r) - ln_gamma(a)).exp();
            vec![a, g, mean / m1]
        }
        Family::Pareto | Family::GenPareto => unreachable!("body_only refuses these"),
    }
}

/// Fits `family` to `targets` by minimising
/// `Σ w ((fitted − target) / target)²`, the weighted squared relative
/// error of each targeted statistic.
///
/// A target is a [`Statistic`], a non-zero value (the error is relative)
/// and a weight; a mean, a standard deviation, a coefficient of variation
/// or a quantile must be positive. The skewness and the excess kurtosis
/// are [`Dist::skewness`] and [`Dist::excess_kurtosis`], which are closed
/// forms for the body families. A fit needs at least as
/// many targets with a positive weight as the family has parameters, and
/// one of them a mean, a standard deviation or a quantile, which fix the
/// scale. Parameters at which a targeted moment does not exist are not a
/// fit, and neither are parameters at which rounding may leave an error
/// above `1e-6` in a targeted statistic ([`TargetFit::statistic`]). The
/// search starts from `start` when given, then from parameters built from
/// the targets: a mean guess and a coefficient of variation guess, the
/// latter also at half and at twice its value, each with two tail indices
/// for the Burr. It fails if none of them has a finite objective. A fit
/// that is returned need not meet the targets ([`TargetFit::converged`]).
///
/// ```
/// use prospicio_prob::severity_fit::Family;
/// use prospicio_prob::target_fit::{Statistic, Target, fit_targets};
///
/// let targets = [
///     Target::new(Statistic::Mean, 100.0),
///     Target::new(Statistic::Cv, 1.0),
/// ];
/// let fit = fit_targets(Family::Lognormal, &targets, None).unwrap();
/// // w = 1 + cv^2 = 2, so the skewness is (w + 2) sqrt(w - 1) = 4.
/// assert!((fit.statistic(Statistic::Skewness) - 4.0).abs() < 1e-6);
/// ```
pub fn fit_targets(family: Family, targets: &[Target], start: Option<&[f64]>) -> Result<TargetFit> {
    fit_targets_wrapped(family, &[], targets, start)
}

/// Fits `family` under fixed `wrappers` to `targets`, which are statistics
/// of the wrapped loss: the caller gives the wrappers' terms (the window of
/// a truncation, a scale and a shift, the policy limits and their weights)
/// and the fit estimates the parameters of the family inside them, as
/// [`fit_targets`] does with no wrappers.
///
/// The wrappers apply in the order given, each by its own constructor, and
/// an invalid one is an error before any fitting: its own terms, or a
/// window that an earlier wrapper leaves no probability in. A candidate
/// that gives a window no probability is not a fit. The targets' rules are
/// those of [`fit_targets`], with the parameters counted in the family: a
/// wrapper's own term is not estimated. The mean, the standard deviation,
/// the coefficient of variation and the quantiles are the wrapped
/// distribution's own; its skewness and excess kurtosis are
/// [`Dist::skewness`] and [`Dist::excess_kurtosis`], which under a
/// truncation or policy limits integrate the survival function at every
/// candidate. A quantile target inside the atom of a policy limit does not
/// move with the parameters and fixes nothing.
///
/// On a window the distribution function is a difference of two of the
/// member's values, so a window that holds little of the probability on
/// its side of the member's median keeps few digits. A candidate whose
/// window keeps fewer than seven (it holds less than about `1e-8` of that
/// probability) is not a fit, whatever the targets: its mean and its
/// quantiles are refused with the rest, though a window that narrow fixes
/// them by itself, since they do not tell one member from another there.
/// The fit fails when every start is such a candidate
/// (in the tests, a lognormal's under a window of `1e-7` at 1000). A
/// window inside a window counts as the one window that both leave. The
/// narrower the window, the more candidates the search spends on it: a
/// window a thousandth as wide as its lower end takes seconds. A skewness
/// or an excess kurtosis target under a truncation costs more again,
/// since on a narrow window those statistics hardly tell one member from
/// another and the search goes through far more candidates: for a
/// lognormal fitted to a mean and a skewness, seconds under a window as
/// wide as its lower end and minutes under one a tenth as wide.
///
/// The built starts take the targets as the family's own, which is rough
/// under a wrapper. Under a truncation or policy limits the mean guess is
/// also tried at 1.5 and at 3 times its value, since a cap or an upper
/// bound lowers the mean.
///
/// ```
/// use prospicio_prob::severity_fit::Family;
/// use prospicio_prob::target_fit::{Statistic, Target, Wrapper, fit_targets_wrapped};
///
/// // Losses capped at 250: an exponential whose capped mean is 100 has
/// // theta (1 - exp(-250 / theta)) = 100.
/// let cap = [Wrapper::PolicyLimits {
///     limits: vec![250.0],
///     weights: vec![1.0],
/// }];
/// let targets = [Target::new(Statistic::Mean, 100.0)];
/// let fit = fit_targets_wrapped(Family::Exponential, &cap, &targets, None).unwrap();
/// let theta = fit.parameters()[0];
/// assert!((theta * (1.0 - (-250.0 / theta).exp()) - 100.0).abs() < 1e-6);
/// assert!(theta > 100.0);
/// ```
pub fn fit_targets_wrapped(
    family: Family,
    wrappers: &[Wrapper],
    targets: &[Target],
    start: Option<&[f64]>,
) -> Result<TargetFit> {
    family.body_only("fit_targets")?;
    validate(family, targets, start)?;
    validate_wrappers(wrappers)?;
    let wrapped = !wrappers.is_empty();
    // The objective at a member of the family; NaN where a wrapper refuses
    // it (a window with no probability there).
    let objective = |inner: &Dist| {
        if !wrapped {
            return Candidate::new(inner, inner, false).objective(targets);
        }
        match wrap(inner, wrappers) {
            Ok(dist) => Candidate::new(&dist, inner, true).objective(targets),
            Err(_) => f64::NAN,
        }
    };
    let live: Vec<&Target> = targets.iter().filter(|t| t.weight > 0.0).collect();
    let order = live
        .iter()
        .map(|t| t.statistic.order())
        .max()
        .unwrap_or(1)
        .max(1);
    let (mean, cv) = guesses(&live);
    let mut starts: Vec<Vec<f64>> = vec![];
    if let Some(s) = start {
        starts.push(s.to_vec());
    }
    let alphas: &[f64] = if family == Family::Burr {
        &[3.0, 8.0]
    } else {
        &[0.0]
    };
    let bounded = wrappers
        .iter()
        .any(|w| !matches!(w, Wrapper::Affine { .. }));
    let scales: &[f64] = if bounded { &[1.0, 1.5, 3.0] } else { &[1.0] };
    for &scale in scales {
        for factor in [1.0, 0.5, 2.0] {
            for &a in alphas {
                let s = from_mean_cv(family, mean * scale, cv * factor, order, a);
                let finite = family
                    .dist(&s)
                    .map(|d| objective(&d).is_finite())
                    .unwrap_or(false);
                if finite {
                    starts.push(s);
                }
            }
        }
    }
    if starts.is_empty() {
        return Err(Error::Data(format!(
            "no {} start from these targets has a finite objective: pass a start",
            family.name()
        )));
    }
    let (parameters, objective, converged) =
        minimize(family, &starts, objective).map_err(|_| {
            Error::Data(format!(
                "no {} fits these targets: the objective is not finite at any point tried; \
                 pass a start",
                family.name()
            ))
        })?;
    let inner = family.dist(&parameters)?;
    let dist = wrap(&inner, wrappers)?;
    let candidate = Candidate::new(&dist, &inner, wrapped);
    let fitted = targets
        .iter()
        .map(|t| candidate.statistic(t.statistic))
        .collect();
    Ok(TargetFit {
        family,
        dist,
        inner,
        wrappers: wrappers.to_vec(),
        parameters,
        targets: targets.to_vec(),
        fitted,
        objective,
        converged,
    })
}

/// A mean and a coefficient of variation to start from.
fn guesses(live: &[&Target]) -> (f64, f64) {
    let find = |s: Statistic| live.iter().find(|t| t.statistic == s).map(|t| t.value);
    let mean_t = find(Statistic::Mean);
    let std_t = find(Statistic::StdDev);
    let mut quantiles: Vec<(f64, f64)> = live
        .iter()
        .filter_map(|t| match t.statistic {
            Statistic::Quantile(p) => Some((p, t.value)),
            _ => None,
        })
        .collect();
    quantiles.sort_by(|a, b| a.0.total_cmp(&b.0));
    let cv = find(Statistic::Cv)
        .or_else(|| Some(std_t? / mean_t?))
        .or_else(|| {
            let (lo, hi) = (quantiles.first()?, quantiles.last()?);
            if lo.0 == hi.0 {
                return None;
            }
            let s = (hi.1.ln() - lo.1.ln()) / (norm_quantile(hi.0) - norm_quantile(lo.0));
            let cv = (s * s).exp_m1().sqrt();
            (cv.is_finite() && cv > 0.0).then_some(cv)
        })
        .unwrap_or(1.0);
    let mean = mean_t
        .or_else(|| std_t.map(|s| s / cv))
        .or_else(|| {
            let (p, v) = quantiles.first()?;
            let s2 = cv.mul_add(cv, 1.0).ln();
            Some((v.ln() - norm_quantile(*p) * s2.sqrt() + 0.5 * s2).exp())
        })
        .unwrap_or(1.0);
    (mean, cv)
}

fn validate(family: Family, targets: &[Target], start: Option<&[f64]>) -> Result<()> {
    let n_params = family.parameter_names().len();
    for t in targets {
        if !t.value.is_finite() || t.value == 0.0 {
            return Err(Error::Data(format!(
                "the {} target must be finite and not zero (the error is relative), not {}",
                t.statistic.name(),
                t.value
            )));
        }
        if t.statistic.positive() && t.value < 0.0 {
            return Err(Error::Data(format!(
                "the {} target must be positive, not {}",
                t.statistic.name(),
                t.value
            )));
        }
        if !t.weight.is_finite() || t.weight < 0.0 {
            return Err(Error::Data(format!(
                "the weight of the {} target must be finite and not negative, not {}",
                t.statistic.name(),
                t.weight
            )));
        }
        if let Statistic::Quantile(p) = t.statistic
            && !(p > 0.0 && p < 1.0)
        {
            return Err(Error::InvalidParameter {
                name: "probability",
                value: p,
                reason: "of a quantile target must be strictly between 0 and 1",
            });
        }
    }
    for (i, a) in targets.iter().enumerate() {
        if targets[..i].iter().any(|b| b.statistic == a.statistic) {
            return Err(Error::Data(format!(
                "the {} target is given twice",
                a.statistic.name()
            )));
        }
    }
    let live = targets.iter().filter(|t| t.weight > 0.0);
    if live.clone().count() < n_params {
        return Err(Error::Data(format!(
            "{} has {n_params} parameters: need at least that many targets with a positive weight",
            family.name()
        )));
    }
    if !live.clone().any(|t| t.statistic.fixes_scale()) {
        return Err(Error::Data(
            "no target fixes the scale: add a mean, a standard deviation or a quantile with a \
             positive weight (a coefficient of variation, a skewness and a kurtosis leave it open)"
                .into(),
        ));
    }
    if let Some(s) = start
        && s.len() != n_params
    {
        return Err(Error::Data(format!(
            "start must have {n_params} parameters"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::{central, raw_moment};
    use crate::{Burr, Exponential, Gamma, Loglogistic, Lognormal, Weibull};

    fn near(a: f64, b: f64, rel: f64) -> bool {
        (a - b).abs() <= rel * a.abs().max(b.abs()).max(1e-300)
    }

    fn two_sets() -> Vec<(Family, Vec<f64>)> {
        vec![
            (Family::Lognormal, vec![1.0, 0.6]),
            (Family::Lognormal, vec![-0.5, 1.1]),
            (Family::Gamma, vec![2.5, 40.0]),
            (Family::Gamma, vec![0.7, 3.0]),
            (Family::Weibull, vec![1.7, 30.0]),
            (Family::Weibull, vec![0.8, 5.0]),
            (Family::Burr, vec![4.0, 1.8, 50.0]),
            (Family::Burr, vec![2.5, 3.0, 2.0]),
            (Family::Lomax, vec![6.0, 100.0]),
            (Family::Lomax, vec![3.5, 10.0]),
            (Family::Loglogistic, vec![6.0, 20.0]),
            (Family::Loglogistic, vec![3.5, 2.0]),
            (Family::Exponential, vec![50.0]),
            (Family::Exponential, vec![0.3]),
        ]
    }

    #[test]
    fn raw_moments_agree_with_the_crates_own() {
        for (family, p) in two_sets() {
            let d = family.dist(&p).unwrap();
            let m1 = raw_moment(&d, 1).unwrap();
            let m2 = raw_moment(&d, 2).unwrap();
            let m3 = raw_moment(&d, 3).unwrap();
            assert!(near(m1, d.mean(), 1e-10), "{family:?} mean");
            assert!(
                near(m2 - m1 * m1, d.variance(), 1e-9),
                "{family:?} variance"
            );
            let third = d.as_severity().unwrap().third_moment().unwrap();
            assert!(near(m3, third, 1e-10), "{family:?} third moment");
        }
    }

    #[test]
    fn exponential_and_gamma_shape_statistics() {
        let e = Dist::from(Exponential::new(7.0).unwrap());
        let (s, k) = shape_statistics(&e);
        assert!(near(s, 2.0, 1e-12) && near(k, 6.0, 1e-12));
        // The gamma's raw moments give its closed forms at a moderate shape.
        let g = Dist::from(Gamma::new(2.5, 3.0).unwrap());
        let m: Vec<f64> = (1..=4).map(|j| raw_moment(&g, j).unwrap()).collect();
        let (s, k) = central(&m, moment_noise(&g));
        assert!(near(s, 2.0 / 2.5_f64.sqrt(), 1e-12) && near(k, 6.0 / 2.5, 1e-11));
    }

    #[test]
    fn the_gamma_shape_statistics_hold_at_a_large_shape() {
        // 2 / sqrt(shape) and 6 / shape; the raw moments cancel there.
        for shape in [2.5, 1e2, 1e4, 3e4, 1e6, 1e8] {
            let g = Dist::from(Gamma::new(shape, 3.0).unwrap());
            let (s, k) = shape_statistics(&g);
            assert!(near(s, 2.0 / shape.sqrt(), 1e-14), "shape {shape}: {s}");
            assert!(near(k, 6.0 / shape, 1e-14), "shape {shape}: {k}");
        }
    }

    #[test]
    fn a_gamma_with_a_small_cv_is_recovered_from_its_kurtosis() {
        // Shape 1e4 has a coefficient of variation of 0.01 and an excess
        // kurtosis of 6e-4.
        let targets = [
            Target::new(Statistic::Mean, 100.0),
            Target::new(Statistic::ExcessKurtosis, 6e-4),
        ];
        let fit = fit_targets(Family::Gamma, &targets, None).unwrap();
        assert!(near(fit.parameters()[0], 1e4, 1e-6));
        assert!(near(fit.parameters()[1], 0.01, 1e-6));
        assert!(near(fit.statistic(Statistic::Cv), 0.01, 1e-6));
    }

    #[test]
    fn lognormal_shape_statistics() {
        let d = Dist::from(Lognormal::new(2.0, 0.8).unwrap());
        let w = (0.8_f64 * 0.8).exp();
        let (s, k) = (
            statistic_of(&d, Statistic::Skewness),
            statistic_of(&d, Statistic::ExcessKurtosis),
        );
        assert!(near(s, (w + 2.0) * (w - 1.0).sqrt(), 1e-12));
        assert!(near(
            k,
            w.powi(4) + 2.0 * w.powi(3) + 3.0 * w * w - 6.0,
            1e-12
        ));
        // The raw moments give the same values.
        let m: Vec<f64> = (1..=4).map(|j| raw_moment(&d, j).unwrap()).collect();
        let (s2, k2) = central(&m, moment_noise(&d));
        assert!(near(s, s2, 1e-10) && near(k, k2, 1e-9));
    }

    #[test]
    fn the_lognormal_shape_statistics_hold_at_a_small_sdlog() {
        // With x = exp(s^2) - 1 = s^2 + s^4 / 2 + s^6 / 6 + ..., the skewness
        // is (3 + x) sqrt(x) and the excess kurtosis x (16 + 15 x + 6 x^2 +
        // x^3); exp(s^2) - 1 in floating point keeps half the digits of x.
        let s = 1e-4_f64;
        let d = Dist::from(Lognormal::new(0.0, s).unwrap());
        let x = s.powi(2) + s.powi(4) / 2.0 + s.powi(6) / 6.0;
        let (skew, kurt) = shape_statistics(&d);
        assert!(near(skew, (3.0 + x) * x.sqrt(), 1e-14), "{skew}");
        let exact = x * (16.0 + 15.0 * x + 6.0 * x * x + x.powi(3));
        assert!(near(kurt, exact, 1e-14), "{kurt}");
    }

    #[test]
    fn weibull_with_shape_one_is_the_exponential() {
        let w = Dist::from(Weibull::new(1.0, 4.0).unwrap());
        let (s, k) = shape_statistics(&w);
        assert!(near(s, 2.0, 1e-10) && near(k, 6.0, 1e-9));
    }

    #[test]
    fn lomax_shape_statistics() {
        let a = 5.5;
        let d = Dist::from(Burr::new(a, 1.0, 3.0).unwrap());
        let (s, k) = shape_statistics(&d);
        let (_, skew, kurt) = lomax_closed_forms(a);
        assert!(near(s, skew, 1e-10) && near(k, kurt, 1e-9));
    }

    fn lomax_closed_forms(a: f64) -> (f64, f64, f64) {
        let cv = (a / (a - 2.0)).sqrt();
        let skew = 2.0 * (1.0 + a) / (a - 3.0) * ((a - 2.0) / a).sqrt();
        let kurt = 6.0 * (a.powi(3) + a * a - 6.0 * a - 2.0) / (a * (a - 3.0) * (a - 4.0));
        (cv, skew, kurt)
    }

    /// Whether `got` is NaN or within `tol` of `want`, relative to the
    /// larger of `want` and 1.
    fn nan_or_near(got: f64, want: f64, tol: f64) -> bool {
        got.is_nan() || (got - want).abs() <= tol * want.abs().max(1.0)
    }

    #[test]
    fn a_lomax_statistic_is_right_or_nan_at_any_alpha() {
        // The log-gammas of a large alpha lose the digits of the moments.
        for a in [5.0, 1e2, 1e4, 1e6, 1e7, 1e8, 1e10, 1e13, 1e16] {
            let d = Dist::from(Burr::new(a, 1.0, 3.0).unwrap());
            let (cv, skew, kurt) = lomax_closed_forms(a);
            let mean = statistic_of(&d, Statistic::Mean);
            let ratio = mean * (a - 1.0) / 3.0;
            assert!(nan_or_near(ratio, 1.0, 2e-6), "{a:e}: {mean}");
            let got = statistic_of(&d, Statistic::Cv);
            assert!(nan_or_near(got, cv, 2e-6), "{a:e}: cv {got}");
            let got = statistic_of(&d, Statistic::Skewness);
            assert!(nan_or_near(got, skew, 2e-6), "{a:e}: skewness {got}");
            let got = statistic_of(&d, Statistic::ExcessKurtosis);
            assert!(nan_or_near(got, kurt, 2e-6), "{a:e}: kurtosis {got}");
            if a <= 1e6 {
                assert!(mean.is_finite() && got.is_finite(), "{a:e}");
            }
            if a >= 1e10 {
                assert!(mean.is_nan() && got.is_nan(), "{a:e}");
                assert!(statistic_of(&d, Statistic::StdDev).is_nan(), "{a:e}");
            }
        }
    }

    #[test]
    fn a_weibull_statistic_is_right_or_nan_at_any_shape() {
        // As the shape c grows, c ln X tends to minus a Gumbel variable: the
        // coefficient of variation tends to pi / (sqrt(6) c), the skewness to
        // -12 sqrt(6) zeta(3) / pi^3 and the excess kurtosis to 12 / 5, each
        // with a relative or absolute error of the order 1 / c. The constants
        // 1, 6 and 30 bound that first-order term (the values at shapes 20 to
        // 100, where the moments keep their digits, give 0.7, 5.9 and 28).
        let pi = std::f64::consts::PI;
        let zeta3 = 1.202_056_903_159_594_f64;
        let skew = -12.0 * 6.0_f64.sqrt() * zeta3 / pi.powi(3);
        for c in [20.0, 1e2, 1e3, 3e3, 1e4, 1e5, 1e6, 1e8] {
            let d = Dist::from(Weibull::new(c, 4.0).unwrap());
            let (s, k) = shape_statistics(&d);
            assert!(s.is_nan() || (s - skew).abs() <= 6.0 / c, "{c:e}: {s}");
            assert!(k.is_nan() || (k - 2.4).abs() <= 30.0 / c, "{c:e}: {k}");
            let cv = statistic_of(&d, Statistic::Cv);
            let limit = pi / (6.0_f64.sqrt() * c);
            assert!(nan_or_near(cv / limit, 1.0, 1.0 / c + 2e-6), "{c:e}: {cv}");
            if c <= 1e2 {
                assert!(s.is_finite() && k.is_finite(), "{c:e}");
            }
            if c <= 1e4 {
                assert!(cv.is_finite(), "{c:e}");
            }
            if c >= 1e4 {
                assert!(s.is_nan() && k.is_nan(), "{c:e}");
            }
            if c >= 1e6 {
                assert!(cv.is_nan(), "{c:e}");
            }
        }
    }

    #[test]
    fn a_loglogistic_statistic_is_right_or_nan_at_any_shape() {
        // As the shape c grows, c ln X tends to a logistic variable: the
        // coefficient of variation tends to pi / (sqrt(3) c) and the excess
        // kurtosis to 6 / 5, each with an error of the order 1 / c^2, and
        // the skewness to 0 at the rate 1 / c. The constants 3, 200 and 10
        // bound those terms (the values at shapes 20 to 100, where the
        // moments keep their digits, give 2.0, 196 and 8.9).
        let pi = std::f64::consts::PI;
        for c in [20.0, 1e2, 1e3, 1e4, 1e5, 1e6, 1e8] {
            let d = Dist::from(Loglogistic::new(c, 4.0).unwrap());
            let (s, k) = shape_statistics(&d);
            assert!(s.is_nan() || s.abs() <= 10.0 / c, "{c:e}: {s}");
            assert!(
                k.is_nan() || (k - 1.2).abs() <= 200.0 / (c * c),
                "{c:e}: {k}"
            );
            let cv = statistic_of(&d, Statistic::Cv);
            let limit = pi / (3.0_f64.sqrt() * c);
            let tol = 3.0 / (c * c) + 2e-6;
            assert!(nan_or_near(cv / limit, 1.0, tol), "{c:e}: {cv}");
            if c <= 1e2 {
                assert!(s.is_finite() && k.is_finite(), "{c:e}");
            }
            if c <= 1e4 {
                assert!(cv.is_finite(), "{c:e}");
            }
            if c >= 1e4 {
                assert!(s.is_nan() && k.is_nan(), "{c:e}");
            }
            if c >= 1e6 {
                assert!(cv.is_nan(), "{c:e}");
            }
        }
    }

    #[test]
    fn the_statistics_of_the_test_members_are_finite() {
        for (family, p) in two_sets() {
            let d = family.dist(&p).unwrap();
            assert!(statistic_of(&d, Statistic::Mean).is_finite(), "{family:?}");
            assert!(statistic_of(&d, Statistic::Cv).is_finite(), "{family:?}");
            assert!(
                statistic_of(&d, Statistic::StdDev).is_finite(),
                "{family:?}"
            );
            let skew = statistic_of(&d, Statistic::Skewness);
            assert!(skew.is_finite(), "{family:?} {p:?}");
        }
    }

    /// A Lomax fitted to a mean, a coefficient of variation and, if given,
    /// a skewness that no Lomax has together.
    fn infeasible_lomax(mean: f64, cv: f64, skewness: Option<f64>) -> TargetFit {
        let mut targets = vec![
            Target::new(Statistic::Mean, mean),
            Target::new(Statistic::Cv, cv),
        ];
        targets.extend(skewness.map(|s| Target::new(Statistic::Skewness, s)));
        fit_targets(Family::Lomax, &targets, None).unwrap()
    }

    #[test]
    fn targets_no_lomax_meets_end_at_true_statistics() {
        // A Lomax has a coefficient of variation above 1 and a skewness above
        // 2, both falling to those limits (the exponential) as alpha grows.
        // In each case below the errors of the two are least in the limit,
        // so no Lomax has an objective below the limit's: a search that
        // returns less has gone on to an alpha where rounding makes up the
        // statistics. Where the simplex stops is not asserted (the second
        // search gives up the mean on the way), only that what it reports
        // is true of the Lomax it returns.
        for (mean, cv, skewness) in [
            (36.5145, 0.4902, Some(3.7686)),
            (4416.45, 3.0985, Some(0.98923)),
            (100.0, 0.3, None),
        ] {
            let fit = infeasible_lomax(mean, cv, skewness);
            let limit =
                ((1.0 - cv) / cv).powi(2) + skewness.map_or(0.0, |s: f64| ((2.0 - s) / s).powi(2));
            let label = format!("{mean} {cv}: {:?} {}", fit.parameters(), fit.objective());
            assert!(fit.objective() >= limit * (1.0 - 1e-4), "{label}");
            let (a, scale) = (fit.parameters()[0], fit.parameters()[1]);
            let (true_cv, true_skew, _) = lomax_closed_forms(a);
            let truth = [scale / (a - 1.0), true_cv, true_skew];
            let mut objective = 0.0;
            for ((fitted, t), truth) in fit.fitted().iter().zip(fit.targets()).zip(truth) {
                assert!(near(*fitted, truth, 1e-5), "{label}: {fitted} {truth}");
                objective += ((truth - t.value()) / t.value()).powi(2);
            }
            assert!(near(fit.objective(), objective, 1e-4), "{label}");
            assert!(fit.relative_errors()[1].abs() > 0.5, "{label}");
        }
    }

    #[test]
    fn a_zero_weight_target_that_does_not_exist_is_nan() {
        // Mean 100 and cv 3 give alpha 2.25, where a Lomax has no skewness.
        let targets = [
            Target::new(Statistic::Mean, 100.0),
            Target::new(Statistic::Cv, 3.0),
            Target::new(Statistic::Skewness, 1.0).weight(0.0),
        ];
        let fit = fit_targets(Family::Lomax, &targets, None).unwrap();
        assert!(near(fit.parameters()[0], 2.25, 1e-8));
        assert!(fit.objective() < 1e-16);
        assert!(fit.fitted()[2].is_nan() && fit.relative_errors()[2].is_nan());
        assert!(fit.relative_errors()[..2].iter().all(|e| e.abs() < 1e-8));
    }

    #[test]
    fn burr_with_alpha_one_is_the_loglogistic() {
        let b = Dist::from(Burr::new(1.0, 7.0, 2.5).unwrap());
        let l = Dist::from(Loglogistic::new(7.0, 2.5).unwrap());
        for x in [0.5, 1.0, 2.5, 4.0, 9.0] {
            assert!(near(b.cdf(x), l.cdf(x), 1e-12));
        }
        let (sb, kb) = shape_statistics(&b);
        let (sl, kl) = shape_statistics(&l);
        assert!(near(sb, sl, 1e-9) && near(kb, kl, 1e-8));
    }

    #[test]
    fn a_moment_that_does_not_exist_is_nan() {
        let d = Dist::from(Burr::new(2.0, 1.0, 1.0).unwrap());
        assert!(statistic_of(&d, Statistic::Skewness).is_nan());
        assert!(statistic_of(&d, Statistic::ExcessKurtosis).is_nan());
        let l = Dist::from(Loglogistic::new(3.5, 1.0).unwrap());
        assert!(statistic_of(&l, Statistic::Skewness).is_finite());
        assert!(statistic_of(&l, Statistic::ExcessKurtosis).is_nan());
    }

    #[test]
    fn each_family_is_recovered_from_its_statistics() {
        for (family, p) in [
            (Family::Lognormal, vec![1.0, 0.6]),
            (Family::Gamma, vec![2.5, 40.0]),
            (Family::Weibull, vec![1.7, 30.0]),
            (Family::Burr, vec![4.0, 1.8, 50.0]),
            (Family::Lomax, vec![6.0, 100.0]),
            (Family::Loglogistic, vec![6.0, 20.0]),
            (Family::Exponential, vec![50.0]),
        ] {
            let d = family.dist(&p).unwrap();
            let mut stats = vec![Statistic::Mean, Statistic::Cv, Statistic::Skewness];
            stats.truncate(p.len() + 1);
            if family == Family::Burr {
                stats.push(Statistic::Quantile(0.9));
            }
            let targets: Vec<Target> = stats
                .iter()
                .map(|&s| Target::new(s, statistic_of(&d, s)))
                .collect();
            let fit = fit_targets(family, &targets, None).unwrap();
            for (got, want) in fit.parameters().iter().zip(&p) {
                assert!(near(*got, *want, 1e-6), "{family:?}: {got} vs {want}");
            }
            assert!(fit.objective() < 1e-16, "{family:?}: {}", fit.objective());
        }
    }

    #[test]
    fn the_lognormal_from_a_mean_and_a_cv() {
        let targets = [
            Target::new(Statistic::Mean, 250.0),
            Target::new(Statistic::Cv, 1.7),
        ];
        let fit = fit_targets(Family::Lognormal, &targets, None).unwrap();
        let exact = Lognormal::from_mean_cv(250.0, 1.7).unwrap();
        assert!(near(fit.parameters()[0], exact.meanlog(), 1e-9));
        assert!(near(fit.parameters()[1], exact.sdlog(), 1e-9));
    }

    #[test]
    fn the_lognormal_from_two_quantiles() {
        let (p1, p2, q1, q2) = (0.5, 0.99, 1000.0_f64, 9000.0_f64);
        let targets = [
            Target::new(Statistic::Quantile(p1), q1),
            Target::new(Statistic::Quantile(p2), q2),
        ];
        let fit = fit_targets(Family::Lognormal, &targets, None).unwrap();
        let (z1, z2) = (norm_quantile(p1), norm_quantile(p2));
        let sdlog = (q2.ln() - q1.ln()) / (z2 - z1);
        let meanlog = q1.ln() - sdlog * z1;
        assert!(near(fit.parameters()[0], meanlog, 1e-9));
        assert!(near(fit.parameters()[1], sdlog, 1e-9));
    }

    fn inconsistent(weights: [f64; 3]) -> TargetFit {
        let targets = [
            Target::new(Statistic::Mean, 100.0).weight(weights[0]),
            Target::new(Statistic::Cv, 1.0).weight(weights[1]),
            Target::new(Statistic::Skewness, 6.0).weight(weights[2]),
        ];
        fit_targets(Family::Lognormal, &targets, None).unwrap()
    }

    #[test]
    fn a_zero_weight_leaves_an_exact_fit_of_the_rest() {
        let fit = inconsistent([1.0, 1.0, 0.0]);
        assert!(near(fit.fitted()[0], 100.0, 1e-7));
        assert!(near(fit.fitted()[1], 1.0, 1e-7));
        assert!(fit.objective() < 1e-14);
        assert!(near(fit.fitted()[2], 4.0, 1e-6));
    }

    #[test]
    fn the_objective_is_the_formula_and_a_weight_pulls() {
        let light = inconsistent([1.0, 1.0, 1.0]);
        let heavy = inconsistent([1.0, 1.0, 10.0]);
        for fit in [&light, &heavy] {
            let sum: f64 = fit
                .targets()
                .iter()
                .zip(fit.fitted())
                .map(|(t, f)| t.weight_of() * ((f - t.value()) / t.value()).powi(2))
                .sum();
            assert!(near(fit.objective(), sum, 1e-9));
        }
        assert!(heavy.relative_errors()[2].abs() < light.relative_errors()[2].abs());
    }

    #[test]
    fn relative_errors_and_statistic_agree_with_fitted() {
        let fit = inconsistent([1.0, 1.0, 1.0]);
        for (i, t) in fit.targets().iter().enumerate() {
            assert!(near(fit.statistic(t.statistic()), fit.fitted()[i], 1e-12));
            assert!(near(
                fit.relative_errors()[i],
                (fit.fitted()[i] - t.value()) / t.value(),
                1e-12
            ));
        }
        assert!(fit.statistic(Statistic::Quantile(0.5)).is_finite());
        assert!(fit.statistic(Statistic::ExcessKurtosis).is_finite());
    }

    #[test]
    fn invalid_targets_are_refused() {
        let m = Target::new(Statistic::Mean, 10.0);
        let c = Target::new(Statistic::Cv, 1.0);
        let ln = Family::Lognormal;
        let bad =
            |targets: &[Target], start: Option<&[f64]>| fit_targets(ln, targets, start).is_err();
        assert!(bad(&[m, Target::new(Statistic::Cv, 0.0)], None));
        assert!(bad(&[m, Target::new(Statistic::Cv, f64::NAN)], None));
        assert!(bad(&[m, Target::new(Statistic::Cv, f64::INFINITY)], None));
        assert!(bad(&[Target::new(Statistic::Mean, -1.0), c], None));
        assert!(bad(&[Target::new(Statistic::StdDev, -1.0), m], None));
        assert!(bad(&[m, Target::new(Statistic::Skewness, 0.0)], None));
        assert!(bad(&[m, c.weight(-1.0)], None));
        assert!(bad(&[m, c.weight(f64::NAN)], None));
        assert!(bad(&[m, Target::new(Statistic::Quantile(1.0), 5.0)], None));
        assert!(bad(&[m, Target::new(Statistic::Quantile(0.0), 5.0)], None));
        assert!(bad(&[m, Target::new(Statistic::Quantile(0.5), -5.0)], None));
        assert!(bad(&[m, m, c], None));
        let q = Target::new(Statistic::Quantile(0.9), 30.0);
        assert!(bad(&[m, q, q], None));
        assert!(bad(&[m], None));
        assert!(bad(&[m, c.weight(0.0)], None));
        assert!(bad(&[c, Target::new(Statistic::Skewness, 3.0)], None));
        assert!(bad(&[m, c], Some(&[1.0])));
        assert!(
            fit_targets(Family::Pareto, &[m, c], None).is_err(),
            "Pareto needs a threshold"
        );
        assert!(fit_targets(Family::GenPareto, &[m, c], None).is_err());
        assert!(!bad(&[m, c], None));
    }

    #[test]
    fn a_start_where_the_moment_does_not_exist_still_fits() {
        let truth = Loglogistic::new(8.0, 10.0).unwrap();
        let d = Dist::from(truth);
        let targets: Vec<Target> = [Statistic::Mean, Statistic::Cv, Statistic::ExcessKurtosis]
            .iter()
            .map(|&s| Target::new(s, statistic_of(&d, s)))
            .collect();
        let fit = fit_targets(Family::Loglogistic, &targets, Some(&[2.0, 10.0])).unwrap();
        assert!(near(fit.parameters()[0], 8.0, 1e-5));
        assert!(near(fit.parameters()[1], 10.0, 1e-5));
    }
}

#[cfg(test)]
mod wrapped_tests {
    use super::*;

    fn near(a: f64, b: f64, rel: f64) -> bool {
        (a - b).abs() <= rel * a.abs().max(b.abs()).max(1e-300)
    }

    /// The statistics of `dist` as targets, each with weight 1.
    fn targets_of(dist: &Dist, statistics: &[Statistic]) -> Vec<Target> {
        let candidate = Candidate::new(dist, dist, false);
        statistics
            .iter()
            .map(|&s| Target::new(s, candidate.statistic(s)))
            .collect()
    }

    fn truncated(lower: f64, upper: f64) -> Wrapper {
        Wrapper::Truncated { lower, upper }
    }

    fn capped(limit: f64) -> Wrapper {
        Wrapper::PolicyLimits {
            limits: vec![limit],
            weights: vec![1.0],
        }
    }

    #[test]
    fn the_body_families_shape_statistics_are_the_distributions_own() {
        // One implementation: `TargetFit::statistic` and `Dist::skewness`
        // agree bit for bit, where the guard gives NaN too.
        let cases = [
            (Family::Lognormal, vec![1.0, 0.6]),
            (Family::Lognormal, vec![0.0, 1e-4]),
            (Family::Gamma, vec![2.5, 40.0]),
            (Family::Gamma, vec![1e8, 3.0]),
            (Family::Weibull, vec![1.7, 30.0]),
            (Family::Weibull, vec![1e4, 4.0]),
            (Family::Burr, vec![4.0, 1.8, 50.0]),
            (Family::Burr, vec![2.0, 1.0, 1.0]),
            (Family::Lomax, vec![6.0, 100.0]),
            (Family::Lomax, vec![1e10, 3.0]),
            (Family::Loglogistic, vec![6.0, 20.0]),
            (Family::Loglogistic, vec![3.5, 1.0]),
            (Family::Loglogistic, vec![1e4, 4.0]),
            (Family::Exponential, vec![50.0]),
        ];
        let (mut finite, mut nan) = (0, 0);
        for (family, parameters) in cases {
            let dist = family.dist(&parameters).unwrap();
            let fit = TargetFit {
                family,
                dist: dist.clone(),
                inner: dist.clone(),
                wrappers: vec![],
                parameters,
                targets: vec![],
                fitted: vec![],
                objective: 0.0,
                converged: true,
            };
            for (got, own) in [
                (fit.statistic(Statistic::Skewness), dist.skewness()),
                (
                    fit.statistic(Statistic::ExcessKurtosis),
                    dist.excess_kurtosis(),
                ),
            ] {
                assert_eq!(got.to_bits(), own.to_bits(), "{family:?}: {got} {own}");
                if got.is_nan() {
                    nan += 1;
                } else {
                    finite += 1;
                }
            }
        }
        assert!(finite >= 14 && nan >= 6, "{finite} finite, {nan} NaN");
    }

    /// `fit_targets` is `fit_targets_wrapped` with no wrappers, so this
    /// shows that the two entries are one fit and that a fit with no
    /// wrappers is the member itself. It does not show that the plain fit
    /// is what it was before the wrappers: its own tests above do that, to
    /// their tolerances (bits may differ between platforms' `exp` and `ln`, so
    /// none are pinned here).
    #[test]
    fn no_wrappers_is_the_plain_fit() {
        let cases: [(Family, Vec<Target>); 3] = [
            (
                Family::Lognormal,
                vec![
                    Target::new(Statistic::Mean, 250.0),
                    Target::new(Statistic::Cv, 1.7),
                ],
            ),
            (
                Family::Weibull,
                vec![
                    Target::new(Statistic::Quantile(0.5), 1000.0),
                    Target::new(Statistic::Quantile(0.99), 9000.0),
                ],
            ),
            (
                Family::Lomax,
                vec![
                    Target::new(Statistic::Mean, 36.5145),
                    Target::new(Statistic::Cv, 0.4902),
                    Target::new(Statistic::Skewness, 3.7686),
                ],
            ),
        ];
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for (family, targets) in cases {
            let plain = fit_targets(family, &targets, None).unwrap();
            let wrapped = fit_targets_wrapped(family, &[], &targets, None).unwrap();
            assert_eq!(bits(plain.parameters()), bits(wrapped.parameters()));
            assert_eq!(bits(plain.fitted()), bits(wrapped.fitted()));
            assert_eq!(plain.objective().to_bits(), wrapped.objective().to_bits());
            assert_eq!(plain.converged(), wrapped.converged());
            assert!(plain.wrappers().is_empty());
            // With no wrappers the distribution is the member itself.
            for p in [0.1, 0.5, 0.9] {
                let (outer, inner) = (plain.dist().quantile(p), plain.inner().quantile(p));
                assert_eq!(outer.unwrap().to_bits(), inner.unwrap().to_bits());
            }
        }
    }

    #[test]
    fn a_truncated_and_capped_lognormal_is_recovered() {
        // Losses above 1000, capped at 50,000: the median is below the cap,
        // where it moves with the parameters.
        let wrappers = [truncated(1000.0, f64::INFINITY), capped(50_000.0)];
        let truth = [7.5, 1.1];
        let inner = Family::Lognormal.dist(&truth).unwrap();
        let dist = wrap(&inner, &wrappers).unwrap();
        let statistics = [Statistic::Mean, Statistic::Cv, Statistic::Quantile(0.5)];
        let targets = targets_of(&dist, &statistics);
        assert!(targets[2].value() < 50_000.0);
        let fit = fit_targets_wrapped(Family::Lognormal, &wrappers, &targets, None).unwrap();
        for (got, want) in fit.parameters().iter().zip(truth) {
            assert!(near(*got, want, 1e-5), "{got} against {want}");
        }
        assert!(fit.objective() < 1e-14, "{}", fit.objective());
        assert_eq!(fit.wrappers(), &wrappers);
        assert_eq!(fit.dist().family(), "policy_limits");
        assert_eq!(fit.inner().family(), "lognormal");
        // The fitted statistics are the wrapped loss's, not the member's.
        assert!(near(fit.fitted()[0], dist.mean(), 1e-7));
        assert!(fit.inner().mean() < 0.9 * dist.mean());
        assert!(near(
            fit.statistic(Statistic::Skewness),
            dist.skewness(),
            1e-6
        ));
    }

    #[test]
    fn a_scaled_and_shifted_gamma_is_recovered() {
        let wrappers = [Wrapper::Affine {
            scale: 2.0,
            shift: 100.0,
        }];
        let truth = [2.5, 400.0];
        let inner = Family::Gamma.dist(&truth).unwrap();
        let dist = wrap(&inner, &wrappers).unwrap();
        let statistics = [Statistic::Mean, Statistic::Cv, Statistic::Quantile(0.9)];
        let targets = targets_of(&dist, &statistics);
        let fit = fit_targets_wrapped(Family::Gamma, &wrappers, &targets, None).unwrap();
        for (got, want) in fit.parameters().iter().zip(truth) {
            assert!(near(*got, want, 1e-5), "{got} against {want}");
        }
        // The shape statistics are the gamma's own under a scale and a shift.
        let skewness = fit.statistic(Statistic::Skewness);
        assert_eq!(skewness.to_bits(), fit.inner().skewness().to_bits());
        assert!(near(skewness, 2.0 / 2.5_f64.sqrt(), 1e-5));
    }

    #[test]
    fn a_capped_lognormal_is_recovered_from_its_shape() {
        // Three targets for two parameters, all met by the truth: a mean, a
        // skewness and an excess kurtosis, the last two by quadrature at
        // every candidate. The quadrature's own error (1e-11 in a moment)
        // leaves the parameters right to 1e-6.
        let wrappers = [capped(10_000.0)];
        let truth = [7.0, 0.8];
        let dist = wrap(&Family::Lognormal.dist(&truth).unwrap(), &wrappers).unwrap();
        let statistics = [
            Statistic::Mean,
            Statistic::Skewness,
            Statistic::ExcessKurtosis,
        ];
        let targets = targets_of(&dist, &statistics);
        let fit = fit_targets_wrapped(Family::Lognormal, &wrappers, &targets, None).unwrap();
        for (got, want) in fit.parameters().iter().zip(truth) {
            assert!(near(*got, want, 1e-6), "{got} against {want}");
        }
        assert!(fit.objective() < 1e-16, "{}", fit.objective());
    }

    #[test]
    fn an_invalid_wrapper_is_refused_before_fitting() {
        let targets = [
            Target::new(Statistic::Mean, 100.0),
            Target::new(Statistic::Cv, 1.0),
        ];
        let refused = |wrappers: &[Wrapper]| {
            fit_targets_wrapped(Family::Lognormal, wrappers, &targets, None).unwrap_err()
        };
        let named = |error: Error, want: &str| match error {
            Error::InvalidParameter { name, .. } => assert_eq!(name, want),
            other => panic!("{other:?}"),
        };
        // The wrappers' own terms.
        named(refused(&[truncated(500.0, 500.0)]), "upper");
        named(refused(&[truncated(-1.0, 500.0)]), "lower");
        let scale = Wrapper::Affine {
            scale: 0.0,
            shift: 1.0,
        };
        named(refused(&[scale]), "scale");
        let unmatched = Wrapper::PolicyLimits {
            limits: vec![100.0, 200.0],
            weights: vec![1.0],
        };
        named(refused(&[unmatched]), "weights");
        // A window with no probability, whatever the member: above an
        // earlier cap, or below an earlier shift.
        named(
            refused(&[capped(5000.0), truncated(6000.0, f64::INFINITY)]),
            "upper",
        );
        let shift = Wrapper::Affine {
            scale: 1.0,
            shift: 100.0,
        };
        named(refused(&[shift, truncated(0.0, 50.0)]), "upper");
        // A far window that members of the family do reach is not refused.
        let far = [truncated(1e9, 1e12)];
        let placed = [
            Target::new(Statistic::Mean, 3e9),
            Target::new(Statistic::Cv, 1.0),
        ];
        assert!(fit_targets_wrapped(Family::Lognormal, &far, &placed, Some(&[21.0, 1.0])).is_ok());
    }

    #[test]
    fn a_wrapped_lomax_keeps_the_members_rounding_bound() {
        // A Lomax with alpha 1e10 has no reliable moment of its own, and
        // none under a wrapper either.
        let inner = Family::Lomax.dist(&[1e10, 3.0]).unwrap();
        for wrappers in [
            vec![capped(1e-9)],
            vec![Wrapper::Affine {
                scale: 2.0,
                shift: 1.0,
            }],
        ] {
            let dist = wrap(&inner, &wrappers).unwrap();
            let candidate = Candidate::new(&dist, &inner, true);
            for statistic in [
                Statistic::Mean,
                Statistic::StdDev,
                Statistic::Cv,
                Statistic::Skewness,
                Statistic::ExcessKurtosis,
            ] {
                assert!(candidate.statistic(statistic).is_nan(), "{statistic:?}");
            }
            assert!(candidate.statistic(Statistic::Quantile(0.5)).is_finite());
        }
    }

    #[test]
    fn a_narrow_window_is_fitted_or_refused() {
        // A window a tenth as wide as its lower end. The search passes
        // candidates under which the window holds very little of the
        // probability (a lognormal with an sdlog in the millions fits the
        // two targets to 1e-8), whose moments used to take a third of a
        // second each: this fit took minutes.
        let wrappers = [truncated(1000.0, 1100.0)];
        let truth = [7.0, 1.2];
        let dist = wrap(&Family::Lognormal.dist(&truth).unwrap(), &wrappers).unwrap();
        let targets = [
            Target::new(Statistic::Mean, dist.mean()),
            Target::new(Statistic::Cv, dist.std_dev() / dist.mean()),
        ];
        let fit = fit_targets_wrapped(Family::Lognormal, &wrappers, &targets, None).unwrap();
        for (got, want) in fit.parameters().iter().zip(truth) {
            assert!(near(*got, want, 1e-5), "{got} against {want}");
        }
        assert!(fit.objective() < 1e-14, "{}", fit.objective());
        // A candidate whose window keeps fewer than seven digits of the
        // distribution function is no fit, whatever the statistic.
        let flat = Family::Lognormal.dist(&[-2.485, 1e9]).unwrap();
        let wrapped = wrap(&flat, &wrappers).unwrap();
        let candidate = Candidate::new(&wrapped, &flat, true);
        assert!(window_rounding(&wrapped) > 1e-7);
        for statistic in [Statistic::Mean, Statistic::Cv, Statistic::Quantile(0.5)] {
            assert!(candidate.statistic(statistic).is_nan(), "{statistic:?}");
        }
        // The window is found under limits and a scale too, and a window in
        // a tail keeps its digits.
        let under = [truncated(1000.0, 1100.0), capped(1050.0)];
        assert!(window_rounding(&wrap(&flat, &under).unwrap()) > 1e-7);
        let tail = wrap(
            &Family::Lognormal.dist(&[0.0, 1.0]).unwrap(),
            &[truncated(1e6, 2e6)],
        );
        assert!(window_rounding(&tail.unwrap()) < 1e-14);
        // A window of 1e-7 at 1000 holds too little under every start: the
        // fit is refused at once, where it used to search without an end.
        let sliver = [truncated(1000.0, 1000.0000001)];
        let targets = [
            Target::new(Statistic::Mean, 100.0),
            Target::new(Statistic::Cv, 1.0),
        ];
        let refused = fit_targets_wrapped(Family::Lognormal, &sliver, &targets, None);
        let message = refused.unwrap_err().to_string();
        assert!(message.contains("no lognormal start"), "{message}");
    }

    #[test]
    fn policy_limits_over_a_narrow_window_have_a_right_standard_deviation_or_none() {
        // Policy limits take their variance as E[X²] - E[X]² about zero,
        // which loses about 2e-16 / cv² to cancellation whatever the member
        // (a lognormal's own moments carry no rounding bound). On a window
        // of width w at 1000 the loss is uniform to 1e-8 of its standard
        // deviation or better (the density changes by 1e-3 w across it):
        // with U uniform on (0, 1), half the policies capped at c and the
        // rest not, E[min(U, c)] = c - c² / 2 and E[min(U, c)²] = c² - 2 c³ / 3,
        // E[U] = 1 / 2 and E[U²] = 1 / 3. At c = 1 / 2 the standard
        // deviation is w sqrt(15) / 16. It was returned 6.4e-6 off at a
        // width of 0.01 and 3.3e-3 off at 1e-4.
        for family in [Family::Lognormal, Family::Gamma, Family::Weibull] {
            let inner = match family {
                Family::Lognormal => family.dist(&[7.0, 1.2]),
                Family::Gamma => family.dist(&[2.0, 500.0]),
                _ => family.dist(&[1.5, 1500.0]),
            };
            let inner = inner.unwrap();
            for width in [1.0_f64, 0.1, 0.01, 1e-3, 1e-4] {
                let (lower, upper) = (1000.0_f64, 1000.0 + width);
                let w = upper - lower;
                let limit = lower + 0.5 * w;
                let c = (limit - lower) / w;
                let first = 0.5 * (c - 0.5 * c * c) + 0.25;
                let second = 0.5 * (c * c - 2.0 * c.powi(3) / 3.0) + 1.0 / 6.0;
                let want = w * (second - first * first).sqrt();
                let shifted = Wrapper::Affine {
                    scale: 1.0,
                    shift: 5000.0,
                };
                let limits = Wrapper::PolicyLimits {
                    limits: vec![limit, f64::INFINITY],
                    weights: vec![1.0, 1.0],
                };
                // The shift moves the mean and leaves the cancellation
                // under it as it was.
                for wrappers in [
                    vec![truncated(lower, upper), limits.clone()],
                    vec![truncated(lower, upper), limits, shifted],
                ] {
                    let wrapped = wrap(&inner, &wrappers).unwrap();
                    let candidate = Candidate::new(&wrapped, &inner, true);
                    let sd = candidate.statistic(Statistic::StdDev);
                    let case = format!("{family:?} {width} {}", wrappers.len());
                    assert!(sd.is_nan() || near(sd, want, 1e-6), "{case}: {sd}");
                    let cv = candidate.statistic(Statistic::Cv);
                    assert_eq!(cv.is_nan(), sd.is_nan(), "{case}");
                    if width == 1.0 {
                        assert!(sd.is_finite(), "{case}");
                    }
                    if width <= 0.01 {
                        assert!(sd.is_nan(), "{case}: {sd}");
                    }
                    assert!(candidate.statistic(Statistic::Mean).is_finite());
                }
            }
        }
    }

    #[test]
    fn a_window_inside_a_window_carries_the_error_of_both() {
        // The outer window's distribution function is a difference of the
        // inner window's values, which carry the inner window's error: two
        // truncations that leave the window from 1000 to 1000.000001 keep
        // as few digits as that window alone, and neither is a fit.
        let inner = Family::Lognormal.dist(&[7.0, 1.2]).unwrap();
        let one = [truncated(1000.0, 1000.000001)];
        let two = [truncated(1000.0, 1100.0), truncated(1000.0, 1000.000001)];
        for wrappers in [&one[..], &two[..]] {
            let wrapped = wrap(&inner, wrappers).unwrap();
            let rounding = window_rounding(&wrapped);
            assert!(rounding > 1e-7 && rounding < 1e-5, "{rounding}");
            let candidate = Candidate::new(&wrapped, &inner, true);
            assert!(candidate.statistic(Statistic::StdDev).is_nan());
        }
        // The first two moments stop at that error: a window of 1e-8 inside
        // the window from 1000 to 1100 is uniform, with a standard
        // deviation of its width over sqrt(12), which came back 2.8e-6 off
        // under a stated rounding of 2.8e-14.
        let wide = wrap(&inner, &[truncated(1000.0, 1100.0)]).unwrap();
        let upper = 1000.0 + 1e-8;
        let nested = Truncated::new(SeverityDist::try_from(wide).unwrap(), 1000.0, upper).unwrap();
        let rounding = nested.rounding();
        assert!(rounding > 1e-6 && rounding < 1e-3, "{rounding}");
        let want = (upper - 1000.0) / 12.0_f64.sqrt();
        let sd = nested.std_dev();
        assert!((sd / want - 1.0).abs() < 1e-8 + rounding, "{sd}");
        // A scale and a shift, and policy limits, pass the window's error
        // on as it is.
        let scaled = Wrapper::Affine {
            scale: 2.0,
            shift: 100.0,
        };
        let alone = window_rounding(&wrap(&inner, &one).unwrap());
        for outer in [scaled, capped(5000.0)] {
            let under = wrap(&inner, &[one[0].clone(), outer]).unwrap();
            assert_eq!(window_rounding(&under), alone);
        }
    }

    #[test]
    fn a_negative_shift_that_cancels_the_mean_leaves_no_statistic() {
        // A mean of 1000 left at 5 by the shift carries 200 times the
        // rounding error of the member's mean, and left at 1e-7 it carries
        // 1e10 times (886 and 8.9e9 for the Weibull): 2 units in the last
        // place become 4e-6, above the tolerance, and a unit of a closed
        // mean 2e-6.
        let weibull = Dist::from(crate::Weibull::new(2.0, 1000.0).unwrap());
        let gamma = Dist::from(crate::Gamma::new(4.0, 250.0).unwrap());
        let lognormal = Dist::from(crate::Lognormal::from_mean_cv(1000.0, 0.5).unwrap());
        for inner in [weibull, gamma, lognormal] {
            let mean = inner.mean();
            let under = |left: f64| {
                let shift = left - mean;
                wrap(&inner, &[Wrapper::Affine { scale: 1.0, shift }]).unwrap()
            };
            let family = inner.family();
            let near_zero = under(1e-7);
            let magnified = negative_shift(&near_zero);
            assert!(near(magnified, mean / 1e-7, 1e-3), "{family}: {magnified}");
            let candidate = Candidate::new(&near_zero, &inner, true);
            assert!(candidate.statistic(Statistic::Mean).is_nan(), "{family}");
            assert!(candidate.statistic(Statistic::Cv).is_nan(), "{family}");
            let kept = under(5.0);
            let candidate = Candidate::new(&kept, &inner, true);
            let got = candidate.statistic(Statistic::Mean);
            assert!(near(got, 5.0, 1e-9), "{family}: {got}");
            let cv = candidate.statistic(Statistic::Cv);
            assert!(near(cv, inner.std_dev() / 5.0, 1e-9), "{family}: {cv}");
            // The standard deviation is the member's own at any shift.
            let sd = candidate.statistic(Statistic::StdDev);
            assert!(near(sd, inner.std_dev(), 1e-12), "{family}: {sd}");
            // A shift that is not negative magnifies nothing.
            let up = wrap(
                &inner,
                &[Wrapper::Affine {
                    scale: 1.0,
                    shift: 1e12,
                }],
            )
            .unwrap();
            assert_eq!(negative_shift(&up), 1.0);
            let candidate = Candidate::new(&up, &inner, true);
            assert_eq!(candidate.statistic(Statistic::Mean), up.mean());
        }
    }
}

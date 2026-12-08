//! A fit of a severity family to target statistics: a mean, a standard
//! deviation, a coefficient of variation, a skewness, an excess kurtosis or
//! a quantile, each with a value and a weight, for the actuary who has
//! summary figures and no data (`docs/design/distributions.md`).
//!
//! The fit minimises `Σ w ((fitted − target) / target)²` over the family's
//! parameters. The skewness and the excess kurtosis come from closed forms
//! private to this module, for the seven body families of
//! [`Family`]; a moment that does not exist at a candidate makes its
//! statistic NaN and the candidate infeasible.

use prospicio_core::{Error, Result};
use prospicio_math::special::{ln_gamma, norm_quantile};

use crate::dist::Dist;
use crate::distribution::Distribution;
use crate::grouped_fit::minimize;
use crate::severity_fit::Family;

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

/// A severity fitted to target statistics.
#[derive(Debug, Clone)]
pub struct TargetFit {
    family: Family,
    dist: Dist,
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

    /// The fitted distribution.
    pub fn dist(&self) -> &Dist {
        &self.dist
    }

    /// The parameters, named by [`Family::parameter_names`].
    pub fn parameters(&self) -> &[f64] {
        &self.parameters
    }

    /// The targets, as given.
    pub fn targets(&self) -> &[Target] {
        &self.targets
    }

    /// The fitted value of each target's statistic, in the targets' order.
    pub fn fitted(&self) -> &[f64] {
        &self.fitted
    }

    /// `(fitted − target) / target` for each target, in the targets' order.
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
    /// it does not exist.
    pub fn statistic(&self, statistic: Statistic) -> f64 {
        statistic_of(&self.dist, statistic)
    }

    /// Whether the simplex met its tolerance.
    pub fn converged(&self) -> bool {
        self.converged
    }
}

/// `E[X^k]` of a body family's distribution, infinite or NaN where it does
/// not exist; `None` for any other distribution.
fn raw_moment(dist: &Dist, k: u32) -> Option<f64> {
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

/// The skewness and the excess kurtosis of a body family's distribution;
/// NaN where the moment does not exist or the family is not a body family.
fn shape_statistics(dist: &Dist) -> (f64, f64) {
    if let Dist::Lognormal(d) = dist {
        let w = (d.sdlog() * d.sdlog()).exp();
        return (
            (w + 2.0) * (w - 1.0).sqrt(),
            w.powi(4) + 2.0 * w.powi(3) + 3.0 * w * w - 6.0,
        );
    }
    let raw: Option<Vec<f64>> = (1..=4).map(|k| raw_moment(dist, k)).collect();
    let Some(m) = raw else {
        return (f64::NAN, f64::NAN);
    };
    if m.iter().any(|v| !v.is_finite()) {
        let third = m[..3].iter().all(|v| v.is_finite());
        let skew = if third { central(&m).0 } else { f64::NAN };
        return (skew, f64::NAN);
    }
    let (s, k) = central(&m);
    (s, k)
}

/// The skewness and the excess kurtosis from the raw moments `m[0..]` of
/// orders 1 to 3 or 4 (the kurtosis NaN without the fourth).
fn central(m: &[f64]) -> (f64, f64) {
    let (m1, m2, m3) = (m[0], m[1], m[2]);
    let mu2 = m2 - m1 * m1;
    let mu3 = m3 - 3.0 * m1 * m2 + 2.0 * m1.powi(3);
    let skew = mu3 / mu2.powf(1.5);
    let kurt = match m.get(3) {
        Some(m4) => {
            let mu4 = m4 - 4.0 * m1 * m3 + 6.0 * m1 * m1 * m2 - 3.0 * m1.powi(4);
            mu4 / (mu2 * mu2) - 3.0
        }
        None => f64::NAN,
    };
    (skew, kurt)
}

/// A statistic of `dist`, NaN where it does not exist.
fn statistic_of(dist: &Dist, statistic: Statistic) -> f64 {
    let v = match statistic {
        Statistic::Mean => dist.mean(),
        Statistic::StdDev => dist.std_dev(),
        Statistic::Cv => dist.std_dev() / dist.mean(),
        Statistic::Skewness => shape_statistics(dist).0,
        Statistic::ExcessKurtosis => shape_statistics(dist).1,
        Statistic::Quantile(p) => dist.quantile(p).unwrap_or(f64::NAN),
    };
    if v.is_finite() { v } else { f64::NAN }
}

/// `Σ w ((fitted − target) / target)²` over the targets with a positive
/// weight; NaN if any of those statistics does not exist.
fn objective_of(dist: &Dist, targets: &[Target]) -> f64 {
    let mut sum = 0.0;
    for t in targets.iter().filter(|t| t.weight > 0.0) {
        let f = statistic_of(dist, t.statistic);
        if f.is_nan() {
            return f64::NAN;
        }
        sum += t.weight * ((f - t.value) / t.value).powi(2);
    }
    sum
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
/// exist in closed form for the body families only. A fit needs at least as
/// many targets with a positive weight as the family has parameters, and
/// one of them a mean, a standard deviation or a quantile, which fix the
/// scale. Parameters at which a targeted moment does not exist are not a
/// fit. The search starts from `start` when given and from parameters built
/// from the targets (a mean and a coefficient of variation guess, each
/// half and twice the guess) otherwise; it fails if none of them has a
/// finite objective.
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
    family.body_only("fit_targets")?;
    validate(family, targets, start)?;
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
    for factor in [1.0, 0.5, 2.0] {
        for &a in alphas {
            let s = from_mean_cv(family, mean, cv * factor, order, a);
            let finite = family
                .dist(&s)
                .map(|d| objective_of(&d, targets).is_finite())
                .unwrap_or(false);
            if finite {
                starts.push(s);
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
        minimize(family, &starts, |d| objective_of(d, targets)).map_err(|_| {
            Error::Data(format!(
                "no {} fits these targets: the objective is not finite at any point tried; \
                 pass a start",
                family.name()
            ))
        })?;
    let dist = family.dist(&parameters)?;
    let fitted = targets
        .iter()
        .map(|t| statistic_of(&dist, t.statistic))
        .collect();
    Ok(TargetFit {
        family,
        dist,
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
        let g = Dist::from(Gamma::new(2.5, 3.0).unwrap());
        let (s, k) = shape_statistics(&g);
        assert!(near(s, 2.0 / 2.5_f64.sqrt(), 1e-12) && near(k, 6.0 / 2.5, 1e-11));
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
        let (s2, k2) = central(&m);
        assert!(near(s, s2, 1e-10) && near(k, k2, 1e-9));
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
        let skew = 2.0 * (1.0 + a) / (a - 3.0) * ((a - 2.0) / a).sqrt();
        let kurt = 6.0 * (a.powi(3) + a * a - 6.0 * a - 2.0) / (a * (a - 3.0) * (a - 4.0));
        assert!(near(s, skew, 1e-10) && near(k, kurt, 1e-9));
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

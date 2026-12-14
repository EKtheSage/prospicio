//! [`Custom`], a user-defined loss severity given by its cdf: the "slow
//! path" of `docs/design/distributions.md`, through which a Python or R
//! function enters the native calculations.
//!
//! The cdf is the only function a user must supply; a quantile function
//! is optional and makes sampling much faster. Everything else (the mean,
//! the variance, limited expected values, layer moments) is computed by
//! Gauss–Legendre quadrature of the survival function on panels between
//! the distribution's own quantiles, so it is as accurate as the cdf is
//! smooth. The integrals stop at the `1 - 1e-12` quantile: the probability
//! above it is ignored, which is negligible unless the tail is so heavy
//! that the mean barely exists.
//!
//! [`Custom::from_continuous`] takes a law with its support, survival
//! function and statistics already known. Its layers use the shared
//! survival quadrature over the layer itself, with no quantile cutoff.
//!
//! A callback may come from a language that must not be entered from
//! several threads at once (R must only ever be called on its main thread),
//! so a `Custom` built with `parallel_safe = false` reports so through
//! [`Distribution::is_parallel_safe`], and the parallel simulations run
//! single-threaded on the calling thread when they meet one.

use std::fmt;
use std::sync::{Arc, Mutex};

use prospicio_core::{Error, Result, StreamRng};
use prospicio_math::integrate::gauss_legendre;
use prospicio_math::roots::bisect_log;

use crate::distribution::{Distribution, check_probability};
use crate::severity::{Severity, decaying_noisy, survival_moment};

/// A user function of one variable. An `Err` carries the message of the
/// failure (a Python exception, an R error).
pub type Callback = Arc<dyn Fn(f64) -> std::result::Result<f64, String> + Send + Sync>;

/// Probabilities whose quantiles bound the integration panels.
const PANEL_PROBS: [f64; 16] = [
    0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 0.999, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-10, 1e-12,
];

/// Gauss–Legendre pieces per panel.
const PIECES: usize = 8;

/// A loss severity defined by callbacks. [`Custom::new`] assumes a
/// non-negative loss. [`Custom::from_continuous`] keeps the given support.
///
/// ```
/// use std::sync::Arc;
/// use prospicio_prob::{Custom, Distribution, Severity};
///
/// // An exponential with mean 100, given only by its cdf.
/// let cdf = Arc::new(|x: f64| Ok((1.0 - (-x / 100.0).exp()).max(0.0)));
/// let d = Custom::new("exponential", cdf, None, true).unwrap();
/// assert!((d.mean() - 100.0).abs() < 1e-6);
/// // E[min(X, 50)] = 100 (1 - e^-0.5).
/// assert!((d.lev(50.0) - 100.0 * (1.0 - (-0.5f64).exp())).abs() < 1e-9);
/// assert!((d.quantile(0.5).unwrap() - 100.0 * 2f64.ln()).abs() < 1e-9);
/// ```
#[derive(Clone)]
pub struct Custom {
    name: String,
    cdf: Callback,
    quantile: Option<Callback>,
    parallel_safe: bool,
    /// Integration panels for a cdf-only law, or a subdivision point for
    /// a supplied continuous law far from the origin.
    breaks: Vec<f64>,
    continuous: Option<Arc<Continuous>>,
    mean: f64,
    variance: f64,
    /// The first callback failure after construction.
    error: Arc<Mutex<Option<String>>>,
}

struct Continuous {
    support: (f64, f64),
    survival: Callback,
    skewness: f64,
    excess_kurtosis: f64,
}

impl fmt::Debug for Custom {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Custom")
            .field("name", &self.name)
            .field("has_quantile", &self.quantile.is_some())
            .field("parallel_safe", &self.parallel_safe)
            .field("mean", &self.mean)
            .field("upper", &self.upper())
            .finish()
    }
}

fn callback_error(name: &str, what: &str, x: f64, msg: &str) -> Error {
    Error::Data(format!(
        "custom distribution {name:?}: {what}({x}) failed: {msg}"
    ))
}

impl Custom {
    /// A severity from its `cdf` and, optionally, its `quantile` function.
    ///
    /// `parallel_safe` says whether the callbacks may run on several
    /// threads at once (true for a pure Rust closure; false for an R
    /// function). Construction evaluates the cdf at the panel quantiles and
    /// computes the mean and second moment, so a cdf that fails, leaves
    /// `[0, 1]`, decreases or never reaches `1 - 1e-12` is reported here.
    pub fn new(
        name: impl Into<String>,
        cdf: Callback,
        quantile: Option<Callback>,
        parallel_safe: bool,
    ) -> Result<Self> {
        let mut d = Self {
            name: name.into(),
            cdf,
            quantile,
            parallel_safe,
            breaks: vec![0.0],
            mean: f64::NAN,
            variance: f64::NAN,
            continuous: None,
            error: Arc::new(Mutex::new(None)),
        };
        d.try_cdf(0.0)?;
        let mut breaks = vec![0.0];
        for p in PANEL_PROBS {
            let p = if p < 0.01 { 1.0 - p } else { p };
            let q = d.try_quantile(p)?;
            if !q.is_finite() {
                return Err(Error::Data(format!(
                    "custom distribution {:?}: its cdf does not reach {p} at any finite loss",
                    d.name
                )));
            }
            if q > *breaks.last().unwrap() {
                breaks.push(q);
            } else if q < *breaks.last().unwrap() {
                return Err(Error::Data(format!(
                    "custom distribution {:?}: quantiles must increase with p, but q({p}) = {q} \
                     is below an earlier quantile",
                    d.name
                )));
            }
        }
        d.breaks = breaks;
        // Both moments in one pass: E[X] = ∫ S, E[X²] = ∫ 2x S.
        let upper = d.upper();
        d.mean = d.integrate(0.0, upper, |_, s| s)?;
        d.variance = d.integrate(0.0, upper, |x, s| 2.0 * x * s)? - d.mean * d.mean;
        Ok(d)
    }

    /// A continuous law with known support, cdf, survival function and
    /// quantile. The statistics are the mean, variance, skewness and excess
    /// kurtosis, in that order. Keep infinite moments and undefined (NaN)
    /// statistics as such. The support can be signed and either end open
    /// to infinity. Layer moments integrate the survival function directly,
    /// so a finite layer still works under an infinite mean.
    pub fn from_continuous(
        name: impl Into<String>,
        cdf: Callback,
        survival: Callback,
        quantile: Callback,
        support: (f64, f64),
        [mean, variance, skewness, excess_kurtosis]: [f64; 4],
        parallel_safe: bool,
    ) -> Result<Self> {
        let name = name.into();
        let (lo, hi) = support;
        if lo.is_nan() || hi.is_nan() || lo >= hi {
            return Err(Error::Data(format!(
                "custom distribution {name:?}: invalid support [{lo}, {hi}]"
            )));
        }
        if mean < lo || mean > hi || variance < 0.0 {
            return Err(Error::Data(format!(
                "custom distribution {name:?}: invalid mean {mean} or variance {variance} for support [{lo}, {hi}]"
            )));
        }
        let mut d = Self {
            name,
            cdf,
            quantile: Some(quantile),
            parallel_safe,
            breaks: Vec::new(),
            continuous: Some(Arc::new(Continuous {
                support,
                survival,
                skewness,
                excess_kurtosis,
            })),
            mean,
            variance,
            error: Arc::new(Mutex::new(None)),
        };
        let mut previous = lo;
        for p in [0.25, 0.5, 0.75] {
            let q = d.try_quantile(p)?;
            if !q.is_finite() || q < previous {
                return Err(callback_error(
                    &d.name,
                    "quantile",
                    p,
                    "expected finite, increasing quantiles",
                ));
            }
            d.try_cdf(q)?;
            d.try_survival(q)?;
            previous = q;
        }
        // A narrow law far above zero may look like a step to every
        // integration node. Split before its rise without dropping either
        // tail. An unavailable extreme quantile is only a missing hint.
        if let Ok(q) = d.try_quantile(1e-12)
            && q.is_finite()
            && q > lo
        {
            d.breaks.push(q);
        }
        Ok(d)
    }

    pub(crate) fn shape_statistics(&self) -> Option<(f64, f64)> {
        self.continuous
            .as_ref()
            .map(|c| (c.skewness, c.excess_kurtosis))
    }

    /// The name given at construction.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Whether a quantile function was supplied (otherwise quantiles invert
    /// the cdf by bisection, about a hundred cdf calls each).
    pub fn has_quantile(&self) -> bool {
        self.quantile.is_some()
    }

    /// The upper support endpoint of a supplied continuous law, or the
    /// `1 - 1e-12` quantile where the cdf-only integrals stop.
    pub fn upper(&self) -> f64 {
        self.continuous
            .as_ref()
            .map_or_else(|| *self.breaks.last().unwrap(), |c| c.support.1)
    }

    /// The first callback failure since construction, if any. A failure
    /// inside a calculation makes that value NaN; this says why.
    pub fn error(&self) -> Option<String> {
        self.error.lock().map(|e| e.clone()).unwrap_or(None)
    }

    fn record(&self, e: &Error) {
        if let Ok(mut slot) = self.error.lock()
            && slot.is_none()
        {
            *slot = Some(e.to_string());
        }
    }

    fn try_cdf(&self, x: f64) -> Result<f64> {
        self.try_probability(&self.cdf, "cdf", x)
    }

    fn try_survival(&self, x: f64) -> Result<f64> {
        match &self.continuous {
            Some(c) => self.try_probability(&c.survival, "survival", x),
            None => self.try_cdf(x).map(|p| 1.0 - p),
        }
    }

    fn try_probability(&self, f: &Callback, what: &str, x: f64) -> Result<f64> {
        let v = f(x).map_err(|m| callback_error(&self.name, what, x, &m))?;
        if !(0.0..=1.0).contains(&v) {
            return Err(callback_error(
                &self.name,
                what,
                x,
                &format!("returned {v}, outside [0, 1]"),
            ));
        }
        Ok(v)
    }

    fn try_quantile(&self, p: f64) -> Result<f64> {
        check_probability(p)?;
        if let Some(q) = &self.quantile {
            let v = q(p).map_err(|m| callback_error(&self.name, "quantile", p, &m))?;
            if let Some(c) = &self.continuous {
                let (lo, hi) = c.support;
                if !(lo..=hi).contains(&v) || (!v.is_finite() && p > 0.0 && p < 1.0) {
                    return Err(callback_error(
                        &self.name,
                        "quantile",
                        p,
                        &format!("returned {v} for support [{lo}, {hi}]"),
                    ));
                }
            } else if v.is_nan() || v < 0.0 {
                return Err(callback_error(
                    &self.name,
                    "quantile",
                    p,
                    &format!("returned {v}; losses are non-negative"),
                ));
            }
            return Ok(v);
        }
        if self.try_cdf(0.0)? >= p {
            return Ok(0.0);
        }
        // Bracket by doubling, then bisect on a log scale.
        let mut hi = 1.0;
        while self.try_cdf(hi)? < p {
            hi *= 2.0;
            if !hi.is_finite() {
                return Ok(f64::INFINITY);
            }
        }
        let mut lo = hi;
        loop {
            lo *= 0.5;
            if lo == 0.0 {
                return Ok(0.0);
            }
            if self.try_cdf(lo)? < p {
                break;
            }
        }
        let mut failure = None;
        let x = bisect_log(lo, hi, |x| match self.try_cdf(x) {
            Ok(c) => c < p,
            Err(e) => {
                failure.get_or_insert(e);
                false
            }
        });
        match failure {
            Some(e) => Err(e),
            None => Ok(x),
        }
    }

    /// `∫_lo^hi g(x, S(x)) dx` over the panels, clipped to `[0, upper]`.
    fn integrate(&self, lo: f64, hi: f64, g: impl Fn(f64, f64) -> f64) -> Result<f64> {
        let (lo, hi) = (lo.max(0.0), hi.min(self.upper()));
        let mut total = 0.0;
        for w in self.breaks.windows(2) {
            let (a, b) = (w[0].max(lo), w[1].min(hi));
            if a >= b {
                continue;
            }
            let step = (b - a) / PIECES as f64;
            for k in 0..PIECES {
                let x0 = a + step * k as f64;
                let x1 = if k + 1 == PIECES { b } else { x0 + step };
                total += gauss_legendre(|x| self.try_cdf(x).map(|c| g(x, 1.0 - c)), x0, x1)?;
            }
        }
        Ok(total)
    }

    fn or_nan(&self, r: Result<f64>) -> f64 {
        r.unwrap_or_else(|e| {
            self.record(&e);
            f64::NAN
        })
    }
}

impl Distribution for Custom {
    fn mean(&self) -> f64 {
        self.mean
    }

    fn variance(&self) -> f64 {
        self.variance
    }

    fn cdf(&self, x: f64) -> f64 {
        if x < self.lower_bound() {
            return 0.0;
        }
        self.or_nan(self.try_cdf(x))
    }

    fn survival(&self, x: f64) -> f64 {
        if x < self.lower_bound() {
            return 1.0;
        }
        self.or_nan(self.try_survival(x))
    }

    fn quantile(&self, p: f64) -> Result<f64> {
        check_probability(p)?;
        self.try_quantile(p).inspect_err(|e| self.record(e))
    }

    fn sample_one(&self, rng: &mut StreamRng) -> f64 {
        // A callback may fail even at a valid probability.
        self.or_nan(self.try_quantile(rng.next_open01()))
    }

    fn is_parallel_safe(&self) -> bool {
        self.parallel_safe
    }

    /// No callback is needed to guard a calculation requiring non-negative losses.
    fn lower_bound(&self) -> f64 {
        self.continuous.as_ref().map_or(0.0, |c| c.support.0)
    }
}

impl Severity for Custom {
    fn breaks(&self) -> Vec<f64> {
        if self.continuous.is_some() {
            self.breaks.clone()
        } else {
            Vec::new()
        }
    }

    fn lev(&self, limit: f64) -> f64 {
        if limit.is_nan() {
            return f64::NAN;
        }
        let lo = self.lower_bound();
        if limit <= lo {
            return limit;
        }
        if limit == f64::INFINITY {
            return self.mean;
        }
        if let Some(c) = &self.continuous {
            if limit >= c.support.1 {
                return self.mean;
            }
            // A finite lower endpoint also works for an infinite mean.
            if lo.is_finite() {
                return lo + survival_moment(self, 1, lo, limit - lo, None);
            }
            // A law with an undefined mean (both tails diverge) still
            // has an infinite negative part after a cap on the right.
            if self.mean.is_nan() {
                return f64::NEG_INFINITY;
            }
            if self.mean == f64::INFINITY {
                // The right tail alone diverges (e.g. Landau). Integrate
                // F downwards from the smaller of the median and limit,
                // then S up to the limit. Neither integral crosses both
                // tails or subtracts an infinite stop-loss.
                let b = self.or_nan(self.try_quantile(0.5)).min(limit);
                let p = self.cdf(b);
                let below = if p == 0.0 {
                    0.0
                } else {
                    let step = b - self.or_nan(self.try_quantile(0.5 * p));
                    decaying_noisy(&|u| self.cdf(b - u), f64::INFINITY, step, &[], 0.0)
                };
                return b - below + survival_moment(self, 1, b, limit - b, None);
            }
            if self.mean.is_finite() && self.cdf(limit) == 0.0 {
                return limit;
            }
            return self.mean - self.stop_loss(limit);
        }
        self.or_nan(self.integrate(0.0, limit, |_, s| s))
    }

    /// `∫_r^∞ S`, integrated directly so far retentions keep their
    /// precision.
    fn stop_loss(&self, retention: f64) -> f64 {
        if retention.is_nan() {
            return f64::NAN;
        }
        if retention <= self.lower_bound() {
            return self.mean - retention;
        }
        if let Some(c) = &self.continuous {
            if retention >= c.support.1 {
                return 0.0;
            }
            if self.mean == f64::INFINITY || self.mean.is_nan() {
                return f64::INFINITY;
            }
            if self.mean.is_finite() && self.cdf(retention) == 0.0 {
                return self.mean - retention;
            }
            return survival_moment(self, 1, retention, c.support.1 - retention, None);
        }
        self.or_nan(self.integrate(retention, f64::INFINITY, |_, s| s))
    }

    fn layer(&self, limit: f64, attachment: f64) -> f64 {
        if limit.is_nan() || attachment.is_nan() {
            return f64::NAN;
        }
        let a = attachment.max(0.0);
        if let Some(c) = &self.continuous {
            // Never subtract two infinite (or nearly equal) stop-losses.
            if limit == f64::INFINITY {
                return self.stop_loss(a);
            }
            return survival_moment(self, 1, a, limit.min(c.support.1 - a), None);
        }
        if let Some(m) = crate::severity::narrow_layer(self, 1, limit, a) {
            return m;
        }
        self.stop_loss(attachment) - self.stop_loss(attachment + limit)
    }

    /// `∫_a^{a+l} 2 (x - a) S(x) dx`.
    fn layer_second_moment(&self, limit: f64, attachment: f64) -> f64 {
        if limit.is_nan() || attachment.is_nan() {
            return f64::NAN;
        }
        let a = attachment.max(0.0);
        if let Some(c) = &self.continuous {
            if limit == f64::INFINITY {
                if a <= c.support.0 {
                    return self.variance + (self.mean - a).powi(2);
                }
                if self.mean.is_nan()
                    || self.mean == f64::INFINITY
                    || (c.support.0.is_finite() && self.variance.is_infinite())
                {
                    return f64::INFINITY;
                }
            }
            return survival_moment(self, 2, a, limit.min(c.support.1 - a), None);
        }
        if let Some(m) = crate::severity::narrow_layer(self, 2, limit, a) {
            return m;
        }
        self.or_nan(self.integrate(a, a + limit, |x, s| 2.0 * (x - a) * s))
    }

    fn third_moment(&self) -> Option<f64> {
        let c = self.continuous.as_ref()?;
        if !c.skewness.is_finite() {
            return (c.support.0.is_finite() && c.support.1 == f64::INFINITY)
                .then_some(f64::INFINITY);
        }
        let (m, v) = (self.mean, self.variance);
        Some(m.powi(3) + v * (3.0 * m + v.sqrt() * c.skewness))
    }

    fn fourth_moment(&self) -> Option<f64> {
        let c = self.continuous.as_ref()?;
        if !c.excess_kurtosis.is_finite() {
            return (c.support.0.is_infinite() || c.support.1.is_infinite())
                .then_some(f64::INFINITY);
        }
        let (m, v) = (self.mean, self.variance);
        Some(
            m.powi(4)
                + v * (6.0 * m * m
                    + 4.0 * m * v.sqrt() * c.skewness
                    + v * (c.excess_kurtosis + 3.0)),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Lognormal;

    fn from<D: Distribution + Send + Sync + 'static>(d: D, with_quantile: bool) -> Custom {
        let d = Arc::new(d);
        let c = d.clone();
        let cdf: Callback = Arc::new(move |x| Ok(c.cdf(x)));
        let quantile: Option<Callback> = with_quantile.then(|| {
            let q = d.clone();
            Arc::new(move |p| q.quantile(p).map_err(|e| e.to_string())) as Callback
        });
        Custom::new("test", cdf, quantile, true).unwrap()
    }

    #[test]
    fn moments_and_layers_match_a_closed_form() {
        let ln = Lognormal::from_mean_cv(1000.0, 1.0).unwrap();
        for with_quantile in [true, false] {
            let c = from(ln, with_quantile);
            assert!((c.mean() / ln.mean() - 1.0).abs() < 1e-7, "{with_quantile}");
            assert!((c.variance() / ln.variance() - 1.0).abs() < 1e-4);
            for l in [100.0, 1000.0, 5000.0] {
                assert!((c.lev(l) / ln.lev(l) - 1.0).abs() < 1e-9, "lev {l}");
                assert!(
                    (c.stop_loss(l) / ln.stop_loss(l) - 1.0).abs() < 1e-6,
                    "sl {l}"
                );
            }
            let (m, v) = (c.layer(2000.0, 1000.0), c.layer_variance(2000.0, 1000.0));
            assert!((m / ln.layer(2000.0, 1000.0) - 1.0).abs() < 1e-8);
            assert!((v / ln.layer_variance(2000.0, 1000.0) - 1.0).abs() < 1e-8);
            for p in [0.001, 0.5, 0.99] {
                let q = c.quantile(p).unwrap();
                assert!((q / ln.quantile(p).unwrap() - 1.0).abs() < 1e-12, "q {p}");
            }
        }
    }

    #[test]
    fn a_point_mass_at_zero_is_allowed() {
        // 30% no-claim, else exponential(mean 10).
        let cdf: Callback = Arc::new(|x| {
            Ok(if x < 0.0 {
                0.0
            } else {
                0.3 + 0.7 * (1.0 - (-x / 10.0).exp())
            })
        });
        let c = Custom::new("zero-inflated", cdf, None, true).unwrap();
        assert!((c.mean() - 7.0).abs() < 1e-7);
        assert_eq!(c.quantile(0.2).unwrap(), 0.0);
        assert_eq!(c.cdf(-1.0), 0.0);
    }

    #[test]
    fn bad_callbacks_are_reported() {
        let failing: Callback = Arc::new(|x| {
            if x > 50.0 {
                Err("boom".into())
            } else {
                Ok(x / 100.0)
            }
        });
        let e = Custom::new("bad", failing, None, true)
            .unwrap_err()
            .to_string();
        assert!(e.contains("boom"), "{e}");

        let outside: Callback = Arc::new(|_| Ok(1.5));
        assert!(Custom::new("bad", outside, None, true).is_err());

        let never: Callback = Arc::new(|x| Ok(0.5 * (1.0 - (-x).exp())));
        let e = Custom::new("bad", never, None, true)
            .unwrap_err()
            .to_string();
        assert!(e.contains("does not reach"), "{e}");

        // A failure after construction gives NaN and is kept.
        let late: Callback = Arc::new(|x| {
            if x == 12345.0 {
                Err("late".into())
            } else {
                Ok(1.0 - (-x).exp())
            }
        });
        let c = Custom::new("late", late, None, false).unwrap();
        assert!(c.error().is_none());
        assert!(c.cdf(12345.0).is_nan());
        assert!(c.error().unwrap().contains("late"));
        assert!(!c.is_parallel_safe());
    }
}

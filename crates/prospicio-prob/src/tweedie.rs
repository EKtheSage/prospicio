//! The Tweedie distribution with power `1 < p < 2`: compound Poisson with
//! gamma severities.

use prospicio_core::{Error, Result};
use prospicio_math::roots::{bisect, illinois};
use prospicio_math::special::ln_gamma;

use crate::distribution::{Distribution, check_probability};
use crate::gamma::Gamma;
use crate::severity::Severity;

/// Tweedie distribution with mean `μ`, dispersion `φ` and power
/// `1 < p < 2`: variance `φ μ^p`, a point mass at 0 and a continuous
/// density above it.
///
/// It is the compound Poisson sum `Y = X_1 + … + X_N` with
///
/// ```text
/// N ~ Poisson(λ),        λ = μ^(2-p) / (φ (2 - p))
/// X ~ Gamma(α, θ),       α = (2 - p) / (p - 1),   θ = φ (p - 1) μ^(p-1)
/// ```
///
/// the GLM family for pure premium (losses per exposure), where claim
/// counts and severities are not modelled separately. Every quantity is a
/// Poisson-weighted sum over the number of claims `n`, of the matching
/// quantity of `Gamma(nα, θ)`, summed until the remaining terms are
/// negligible:
///
/// - `P(Y = 0) = e^(-λ)`;
/// - the distribution function, survival function and layer moments from
///   the gamma's, each tail summed directly so both keep their precision;
/// - the density (Dunn & Smyth's series), in log space.
///
/// # Numerical regimes
///
/// With `λ ≤ 1000` the Poisson-weighted sums run from `n = 1` upwards past
/// the Poisson mode, with weights `exp(n ln λ - λ - ln n!)`. Above that,
/// as when the power nears 2 (`λ = 2e7` at `μ = 1`, `φ = 1/20`,
/// `p = 1 - 1e-6`), that form loses about `λ ε` to cancellation and
/// underflows away from the mode, and summing from `n = 1` costs `O(λ)`
/// gamma evaluations: the sums instead start at the Poisson mode and walk
/// outwards in each direction until the terms, past their largest, fall
/// below `1e-17` of the sum (or the Poisson weight underflows), with the
/// weights in Loader's (2000) saddle-point form
/// `-½ ln(2π n) - stirlerr(n) - bd0(n, λ)`, accurate to a few units of
/// `1e-11` in their logarithm at `λ = 2e7`. A call then costs `O(√λ)`
/// gamma evaluations, and the distribution function, the survival
/// function and their quantiles agree with an independent SciPy sum over
/// `±40` Poisson standard deviations (`validation/scripts/tweedie_large_lambda.py`)
/// to `1e-10` from `p = 1.5` to `p = 1 - 1e-6`. The density keeps its
/// series in either regime. The quantile's search for an upper bracket
/// doubles at most 2,000 times and fails rather than looping when no
/// finite bound is found; above `λ = 1000` the quantile is the Illinois
/// root of the distribution (or survival) function from a bracket of four
/// standard deviations about the mean, about ten evaluations where
/// bisection takes fifty.
///
/// # Example
///
/// ```
/// use prospicio_prob::{Distribution, Severity, Tweedie};
///
/// let y = Tweedie::new(500.0, 40.0, 1.6).unwrap();
/// assert!((y.mean() - 500.0).abs() < 1e-9);
/// assert!((y.variance() - 40.0 * 500f64.powf(1.6)).abs() < 1e-6);
/// // P(Y = 0) = e^(-λ).
/// assert!((y.cdf(0.0) - (-y.lambda()).exp()).abs() < 1e-15);
/// assert!((y.lev(800.0) + y.stop_loss(800.0) - 500.0).abs() < 1e-9);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tweedie {
    mean: f64,
    dispersion: f64,
    power: f64,
    lambda: f64,
    severity: Gamma,
}

impl Tweedie {
    /// Tweedie with mean `μ > 0`, dispersion `φ > 0` and power `p` in
    /// `(1, 2)`.
    pub fn new(mean: f64, dispersion: f64, power: f64) -> Result<Self> {
        positive("mean", mean)?;
        positive("dispersion", dispersion)?;
        if !(power > 1.0 && power < 2.0) {
            return Err(Error::InvalidParameter {
                name: "power",
                value: power,
                reason: "must be in (1, 2)",
            });
        }
        let lambda = mean.powf(2.0 - power) / (dispersion * (2.0 - power));
        let shape = (2.0 - power) / (power - 1.0);
        let scale = dispersion * (power - 1.0) * mean.powf(power - 1.0);
        Ok(Self {
            mean,
            dispersion,
            power,
            lambda,
            severity: Gamma::new(shape, scale)?,
        })
    }

    /// The Tweedie equal to a Poisson(`lambda`) number of
    /// Gamma(`shape`, `scale`) losses: power `(α + 2) / (α + 1)`, mean
    /// `λαθ`.
    ///
    /// ```
    /// use prospicio_prob::Tweedie;
    ///
    /// let y = Tweedie::from_poisson_gamma(3.0, 2.0, 100.0).unwrap();
    /// assert!((y.power() - 4.0 / 3.0).abs() < 1e-15);
    /// assert!((y.lambda() - 3.0).abs() < 1e-12);
    /// ```
    pub fn from_poisson_gamma(lambda: f64, shape: f64, scale: f64) -> Result<Self> {
        positive("lambda", lambda)?;
        Gamma::new(shape, scale)?;
        let power = (shape + 2.0) / (shape + 1.0);
        let mean = lambda * shape * scale;
        let dispersion = scale / ((power - 1.0) * mean.powf(power - 1.0));
        Self::new(mean, dispersion, power)
    }

    /// The Tweedie with power `p` in `(1, 2)`, mean `μ > 0` and coefficient
    /// of variation `cv > 0` (of the Tweedie, not of its severity):
    /// dispersion `φ = cv² μ^(2-p)`, from `(cv μ)² = φ μ^p`, `aggregate`'s
    /// `TweedieConversion.from_cv`.
    ///
    /// ```
    /// use prospicio_prob::{Distribution, Tweedie};
    ///
    /// let y = Tweedie::from_cv(1.5, 100.0, 0.5).unwrap();
    /// assert!((y.dispersion() - 2.5).abs() < 1e-12);
    /// assert!((y.cv() - 0.5).abs() < 1e-15);
    /// assert!((y.std_dev() / y.mean() - 0.5).abs() < 1e-15);
    /// ```
    pub fn from_cv(power: f64, mean: f64, cv: f64) -> Result<Self> {
        positive("mean", mean)?;
        positive("cv", cv)?;
        Self::new(mean, cv * cv * mean.powf(2.0 - power), power)
    }

    /// The Tweedie with mean `μ > 0`, coefficient of variation `cv > 0` and
    /// dispersion `φ > 0`: the power that makes `φ μ^p = (cv μ)²`,
    /// `p = 2 + ln(cv² / φ) / ln μ`. Fails unless that power lies in
    /// `(1, 2)`, which needs `μ ≠ 1` and `cv² / φ` between `μ^-1` and 1 (for
    /// `μ > 1`).
    ///
    /// ```
    /// use prospicio_prob::Tweedie;
    ///
    /// let y = Tweedie::from_cv_dispersion(100.0, 0.5, 2.5).unwrap();
    /// assert!((y.power() - 1.5).abs() < 1e-14);
    /// assert!(Tweedie::from_cv_dispersion(100.0, 0.5, 0.1).is_err());
    /// ```
    pub fn from_cv_dispersion(mean: f64, cv: f64, dispersion: f64) -> Result<Self> {
        positive("mean", mean)?;
        positive("cv", cv)?;
        positive("dispersion", dispersion)?;
        if mean == 1.0 {
            return Err(Error::InvalidParameter {
                name: "mean",
                value: mean,
                reason: "must not be 1: the variance is the dispersion at every power",
            });
        }
        let power = 2.0 + (cv * cv / dispersion).ln() / mean.ln();
        if !(power > 1.0 && power < 2.0) {
            return Err(Error::InvalidParameter {
                name: "power",
                value: power,
                reason: "implied by the mean, cv and dispersion, must be in (1, 2)",
            });
        }
        Self::new(mean, dispersion, power)
    }

    /// The Tweedie equal to a Poisson number of losses with mean
    /// `frequency` and a gamma severity with mean `severity_mean` and
    /// coefficient of variation `severity_cv`: shape `α = 1 / cv²`, power
    /// `(α + 2) / (α + 1)`, `aggregate`'s `TweedieConversion.from_compound`.
    ///
    /// ```
    /// use prospicio_prob::Tweedie;
    ///
    /// // aggregate: tweedie 10 claims sev gamma 10 cv 1 = tweedie 1.5 100 2.
    /// let y = Tweedie::from_compound(10.0, 10.0, 1.0).unwrap();
    /// assert!((y.power() - 1.5).abs() < 1e-15);
    /// assert!((y.dispersion() - 2.0).abs() < 1e-12);
    /// ```
    pub fn from_compound(frequency: f64, severity_mean: f64, severity_cv: f64) -> Result<Self> {
        positive("severity_mean", severity_mean)?;
        positive("severity_cv", severity_cv)?;
        let shape = 1.0 / (severity_cv * severity_cv);
        Self::from_poisson_gamma(frequency, shape, severity_mean / shape)
    }

    /// The coefficient of variation `√φ μ^(p/2 - 1)`.
    pub fn cv(&self) -> f64 {
        self.dispersion.sqrt() * self.mean.powf(self.power / 2.0 - 1.0)
    }

    /// The mean of each gamma loss, `μ / λ`.
    pub fn severity_mean(&self) -> f64 {
        self.mean / self.lambda
    }

    /// The coefficient of variation of each gamma loss, `α^(-1/2)` with
    /// `α = (2 - p) / (p - 1)`.
    pub fn severity_cv(&self) -> f64 {
        ((self.power - 1.0) / (2.0 - self.power)).sqrt()
    }

    /// The probability of no loss, `e^(-λ)`.
    pub fn p0(&self) -> f64 {
        (-self.lambda).exp()
    }

    /// Mean `μ`.
    pub fn mean_param(&self) -> f64 {
        self.mean
    }

    /// Dispersion `φ`.
    pub fn dispersion(&self) -> f64 {
        self.dispersion
    }

    /// Power `p`.
    pub fn power(&self) -> f64 {
        self.power
    }

    /// Poisson mean `λ` of the number of losses.
    pub fn lambda(&self) -> f64 {
        self.lambda
    }

    /// The gamma distribution of each loss.
    pub fn severity(&self) -> Gamma {
        self.severity
    }

    /// Log density at `y > 0` (the continuous part); at `y = 0`, the log
    /// of the point mass `-λ`. `-inf` below 0.
    ///
    /// ```
    /// use prospicio_prob::Tweedie;
    ///
    /// // λ = 1 with unit exponential losses:
    /// // f(y) = e^(-1-y) Σ_n y^(n-1) / (n! (n-1)!).
    /// let y = Tweedie::from_poisson_gamma(1.0, 1.0, 1.0).unwrap();
    /// let (mut series, mut term) = (0.0, 1.0); // term = 2^(n-1) / (n! (n-1)!)
    /// for n in 1..40 {
    ///     series += term;
    ///     term *= 2.0 / (f64::from(n + 1) * f64::from(n));
    /// }
    /// assert!((y.ln_pdf(2.0) - (-3.0 + f64::ln(series))).abs() < 1e-13);
    /// ```
    pub fn ln_pdf(&self, y: f64) -> f64 {
        if y < 0.0 || y.is_nan() {
            return f64::NEG_INFINITY;
        }
        if y == 0.0 {
            return -self.lambda;
        }
        // ln of term n: ln Pois(n; λ) + ln Gamma(nα, θ).pdf(y). Terms rise to
        // a maximum and fall; sum them relative to the largest.
        let (alpha, theta) = (self.severity.shape(), self.severity.scale());
        let ln_term = |n: f64| {
            n * self.lambda.ln() - self.lambda - ln_gamma(n + 1.0) + (n * alpha - 1.0) * y.ln()
                - y / theta
                - ln_gamma(n * alpha)
                - n * alpha * theta.ln()
        };
        // The terms peak near n where the Poisson and gamma pulls balance.
        let peak = {
            let guess = (y / (alpha * theta)).max(self.lambda).max(1.0);
            let mut best = integer_concave_max(ln_term, 1.0, (2.0 * guess).ceil() + 10.0);
            for n in [guess.floor(), guess.ceil(), self.lambda.floor().max(1.0)] {
                let v = ln_term(n.max(1.0));
                if v > best.1 {
                    best = (n.max(1.0), v);
                }
            }
            // Walk uphill to the exact peak.
            let (mut n, mut v) = best;
            loop {
                let up = ln_term(n + 1.0);
                if up > v {
                    (n, v) = (n + 1.0, up);
                    continue;
                }
                if n > 1.0 {
                    let down = ln_term(n - 1.0);
                    if down > v {
                        (n, v) = (n - 1.0, down);
                        continue;
                    }
                }
                break (n, v);
            }
        };
        let (n0, v0) = peak;
        let mut sum = 1.0;
        let mut n = n0 + 1.0;
        loop {
            let r = (ln_term(n) - v0).exp();
            sum += r;
            if r <= 1e-17 * sum {
                break;
            }
            n += 1.0;
        }
        let mut n = n0 - 1.0;
        while n >= 1.0 {
            let r = (ln_term(n) - v0).exp();
            sum += r;
            if r <= 1e-17 * sum {
                break;
            }
            n -= 1.0;
        }
        v0 + sum.ln()
    }

    /// `Σ_{n≥1} Pois(n; λ) g(Gamma(nα, θ))` for a `g` that grows with `n`
    /// at most polynomially. Sums up from `n = 1` past both the Poisson
    /// mode and `beyond` (where `g` levels off), then until a term is
    /// negligible; above `λ = LARGE_LAMBDA`, outwards from the Poisson mode
    /// ([`Tweedie::poisson_sum_from_mode`]).
    fn poisson_sum(&self, beyond: f64, mut g: impl FnMut(&Gamma) -> f64) -> f64 {
        if self.lambda > LARGE_LAMBDA {
            return self.poisson_sum_from_mode(g);
        }
        let (alpha, theta) = (self.severity.shape(), self.severity.scale());
        let ln_lambda = self.lambda.ln();
        let floor = self.lambda.max(beyond);
        let mut sum = 0.0;
        for n in 1..10_000_000u32 {
            let nf = f64::from(n);
            let w = (nf * ln_lambda - self.lambda - ln_gamma(nf + 1.0)).exp();
            let term = if w == 0.0 {
                0.0
            } else {
                w * g(&Gamma::new(nf * alpha, theta).expect("valid shape and scale"))
            };
            sum += term;
            if nf > floor && (term <= 1e-17 * sum || w == 0.0) {
                break;
            }
        }
        sum
    }

    /// The large-`λ` sum: from the Poisson mode outwards in each direction,
    /// each term `w_n g_n` with the weight in Loader's form, stopping a
    /// direction when its terms have passed their largest and fall below
    /// `1e-17` of the sum, or when the weight underflows (every further
    /// weight in that direction is smaller). A term that is 0 while the sum
    /// is still 0 (a tail underflowing at the mode) does not stop the walk.
    fn poisson_sum_from_mode(&self, mut g: impl FnMut(&Gamma) -> f64) -> f64 {
        let (alpha, theta) = (self.severity.shape(), self.severity.scale());
        let mut term = |n: f64| -> (f64, f64) {
            let w = ln_poisson_pmf(n, self.lambda).exp();
            if w == 0.0 {
                return (0.0, 0.0);
            }
            let gamma = Gamma::new(n * alpha, theta).expect("valid shape and scale");
            (w * g(&gamma), w)
        };
        let mode = self.lambda.floor().max(1.0);
        let (first, _) = term(mode);
        let mut sum = first;
        for dir in [1.0, -1.0] {
            let (mut n, mut previous) = (mode + dir, first);
            while n >= 1.0 {
                let (t, w) = term(n);
                sum += t;
                if w == 0.0 || (sum > 0.0 && t <= previous && t <= 1e-17 * sum) {
                    break;
                }
                previous = t;
                n += dir;
            }
        }
        sum
    }

    /// The quantile above `λ = LARGE_LAMBDA`, where each distribution
    /// function costs `O(√λ)` gamma evaluations: the root of `F(y) - p` (or
    /// of `1 - p - S(y)` in the upper half, keeping the tail's precision)
    /// by the Illinois method, from a bracket four standard deviations
    /// either side of the mean (0 below when that is not below the root;
    /// above, doubled at most 2,000 times).
    fn quantile_large_lambda(&self, p: f64) -> Result<f64> {
        let f = |y: f64| {
            if p <= 0.5 {
                self.cdf(y) - p
            } else {
                (1.0 - p) - self.survival(y)
            }
        };
        let sd = self.variance().sqrt();
        let (mut lo, mut hi) = ((self.mean - 4.0 * sd).max(0.0), self.mean + 4.0 * sd);
        let mut f_lo = f(lo);
        if f_lo > 0.0 {
            // At 0 both forms equal `e^(-λ) - p < 0`, since `p` lies above
            // the atom here.
            lo = 0.0;
            f_lo = f(0.0);
        }
        let mut f_hi = f(hi);
        let mut doublings = 0;
        while f_hi < 0.0 {
            hi *= 2.0;
            doublings += 1;
            if !hi.is_finite() || doublings > 2_000 {
                return Err(Error::InvalidParameter {
                    name: "p",
                    value: p,
                    reason: "no finite upper bracket for the Tweedie quantile",
                });
            }
            f_hi = f(hi);
        }
        if f_lo == 0.0 {
            return Ok(lo);
        }
        if f_hi == 0.0 {
            return Ok(hi);
        }
        Ok(illinois(lo, hi, f_lo, f_hi, f))
    }

    /// The `n` beyond which `Gamma(nα, θ)` sits mostly above `y`.
    fn claims_to_reach(&self, y: f64) -> f64 {
        let k = y / (self.severity.shape() * self.severity.scale());
        k + 10.0 * k.sqrt() + 10.0
    }
}

impl Distribution for Tweedie {
    fn mean(&self) -> f64 {
        self.mean
    }

    fn variance(&self) -> f64 {
        self.dispersion * self.mean.powf(self.power)
    }

    fn cdf(&self, y: f64) -> f64 {
        if y < 0.0 {
            return 0.0;
        }
        let zero = (-self.lambda).exp();
        if y == 0.0 {
            return zero;
        }
        (zero + self.poisson_sum(0.0, |g| g.cdf(y))).min(1.0)
    }

    fn survival(&self, y: f64) -> f64 {
        if y < 0.0 {
            return 1.0;
        }
        if y == 0.0 {
            return -(-self.lambda).exp_m1();
        }
        self.poisson_sum(self.claims_to_reach(y), |g| g.survival(y))
            .min(1.0)
    }

    /// 0 when `p` is within the point mass; otherwise by bisection on the
    /// distribution or survival function, whichever is the smaller tail.
    fn quantile(&self, p: f64) -> Result<f64> {
        check_probability(p)?;
        if p <= (-self.lambda).exp() {
            return Ok(0.0);
        }
        if p == 1.0 {
            return Ok(f64::INFINITY);
        }
        if self.lambda > LARGE_LAMBDA {
            return self.quantile_large_lambda(p);
        }
        let below = |y: f64| {
            if p <= 0.5 {
                self.cdf(y) < p
            } else {
                self.survival(y) > 1.0 - p
            }
        };
        let mut hi = self.mean + self.variance().sqrt();
        let mut doublings = 0;
        while below(hi) {
            hi *= 2.0;
            doublings += 1;
            if !hi.is_finite() || doublings > 2_000 {
                return Err(Error::InvalidParameter {
                    name: "p",
                    value: p,
                    reason: "no finite upper bracket for the Tweedie quantile",
                });
            }
        }
        Ok(bisect(0.0, hi, below))
    }
}

impl Severity for Tweedie {
    /// From the cumulants `κ₂ = φ μ^p` and `κ₃ = φ² p μ^(2p−1)`.
    fn third_moment(&self) -> Option<f64> {
        let (m, phi, p) = (self.mean, self.dispersion, self.power);
        let k2 = phi * m.powf(p);
        let k3 = phi * phi * p * m.powf(2.0 * p - 1.0);
        Some(k3 + 3.0 * m * k2 + m.powi(3))
    }

    fn lev(&self, limit: f64) -> f64 {
        if limit.is_nan() {
            return f64::NAN;
        }
        if limit <= 0.0 {
            return limit;
        }
        if limit == f64::INFINITY {
            return self.mean;
        }
        self.poisson_sum(0.0, |g| g.lev(limit))
    }

    fn stop_loss(&self, retention: f64) -> f64 {
        if retention.is_nan() {
            return f64::NAN;
        }
        if retention <= 0.0 {
            return self.mean - retention;
        }
        if retention == f64::INFINITY {
            return 0.0;
        }
        self.poisson_sum(self.claims_to_reach(retention), |g| g.stop_loss(retention))
    }

    fn layer(&self, limit: f64, attachment: f64) -> f64 {
        if limit.is_nan() || attachment.is_nan() {
            return f64::NAN;
        }
        let a = attachment.max(0.0);
        self.poisson_sum(self.claims_to_reach(a + limit.min(1e300)), |g| {
            g.layer(limit, a)
        })
    }

    fn layer_second_moment(&self, limit: f64, attachment: f64) -> f64 {
        if limit.is_nan() || attachment.is_nan() {
            return f64::NAN;
        }
        let a = attachment.max(0.0);
        self.poisson_sum(self.claims_to_reach(a + limit.min(1e300)), |g| {
            g.layer_second_moment(limit, a)
        })
    }
}

/// The largest value of a concave function of the integer `n` over
/// `[lo, hi]` (integers), and where it is taken, by ternary search: about
/// `2 log_{3/2}(hi - lo)` evaluations instead of a walk of `hi - lo` steps.
/// The terms of the Tweedie series are concave in `n` (a Poisson log-weight
/// plus `-ln Γ(nα)` and terms linear in `n`), so this finds their peak even
/// when it lies millions of terms from the starting guess.
fn integer_concave_max(f: impl Fn(f64) -> f64, lo: f64, hi: f64) -> (f64, f64) {
    let (mut a, mut b) = (lo, hi.max(lo));
    while b - a > 2.0 {
        let third = ((b - a) / 3.0).floor();
        let (m1, m2) = (a + third, b - third);
        if f(m1) < f(m2) {
            a = m1 + 1.0;
        } else {
            b = m2;
        }
    }
    let mut best = (a, f(a));
    let mut n = a + 1.0;
    while n <= b {
        let v = f(n);
        if v > best.1 {
            best = (n, v);
        }
        n += 1.0;
    }
    best
}

/// Above this Poisson mean the sums start at the Poisson mode
/// ([`Tweedie::poisson_sum_from_mode`]); at or below it they run from
/// `n = 1` as before.
const LARGE_LAMBDA: f64 = 1000.0;

/// `ln Pois(n; λ)` for `n ≥ 1` in Loader's (2000) saddle-point form,
/// `-½ ln(2π n) - stirlerr(n) - bd0(n, λ)`, which avoids the cancellation
/// of `n ln λ - λ - ln n!` when `n` and `λ` are large.
fn ln_poisson_pmf(n: f64, lambda: f64) -> f64 {
    -0.5 * (2.0 * std::f64::consts::PI * n).ln() - stirlerr(n) - bd0(n, lambda)
}

/// `ln n! - [(n + ½) ln n - n + ½ ln 2π]`: the asymptotic series above 15
/// (its error below `1e-16` there), the direct difference below.
fn stirlerr(n: f64) -> f64 {
    if n > 15.0 {
        let n2 = 1.0 / (n * n);
        (1.0 / 12.0 - n2 * (1.0 / 360.0 - n2 * (1.0 / 1260.0 - n2 * (1.0 / 1680.0 - n2 / 1188.0))))
            / n
    } else {
        ln_gamma(n + 1.0) - (n + 0.5) * n.ln() + n - 0.5 * (2.0 * std::f64::consts::PI).ln()
    }
}

/// The deviance term `n ln(n / λ) + λ - n`, as `λ Σ_{k≥2} (-1)^k d^k /
/// (k (k - 1))` with `d = n / λ - 1` when `|d| < 0.1`, so that it keeps
/// its relative precision near the mode.
fn bd0(n: f64, lambda: f64) -> f64 {
    let d = (n - lambda) / lambda;
    if d.abs() < 0.1 {
        let (mut sum, mut power, mut k) = (0.0, d * d, 2.0);
        loop {
            let term = power / (k * (k - 1.0));
            sum += term;
            if term.abs() <= 1e-17 * sum.abs() {
                break;
            }
            power *= -d;
            k += 1.0;
        }
        lambda * sum
    } else {
        n * (n / lambda).ln() + lambda - n
    }
}

fn positive(name: &'static str, value: f64) -> Result<()> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(Error::InvalidParameter {
            name,
            value,
            reason: "must be finite and positive",
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parameterizations_agree() {
        let y = Tweedie::new(500.0, 40.0, 1.6).unwrap();
        let z = Tweedie::from_poisson_gamma(y.lambda(), y.severity().shape(), y.severity().scale())
            .unwrap();
        assert!((z.mean() / 500.0 - 1.0).abs() < 1e-14);
        assert!((z.dispersion() / 40.0 - 1.0).abs() < 1e-12);
        assert!((z.power() - 1.6).abs() < 1e-14);
        assert!(Tweedie::new(1.0, 1.0, 2.0).is_err());
        assert!(Tweedie::new(1.0, 1.0, 1.0).is_err());
    }

    #[test]
    fn moments_and_layers_from_the_series() {
        let y = Tweedie::new(500.0, 40.0, 1.6).unwrap();
        // The unlimited layer is the whole distribution.
        assert!((y.layer(f64::INFINITY, 0.0) / y.mean() - 1.0).abs() < 1e-12);
        let m2 = y.layer_second_moment(f64::INFINITY, 0.0);
        let want = y.variance() + y.mean() * y.mean();
        assert!((m2 / want - 1.0).abs() < 1e-12, "{m2} {want}");
        for d in [10.0, 500.0, 5_000.0] {
            assert!((y.lev(d) + y.stop_loss(d) - 500.0).abs() < 1e-9);
            assert!((y.cdf(d) + y.survival(d) - 1.0).abs() < 1e-14);
        }
    }

    #[test]
    fn density_integrates_to_the_distribution_function() {
        let y = Tweedie::new(10.0, 2.0, 1.4).unwrap();
        // ∫_a^b f by composite Gauss–Legendre equals F(b) - F(a).
        let (a, b) = (0.5, 30.0);
        let panels = 400;
        let h = (b - a) / f64::from(panels);
        let integral: f64 = (0..panels)
            .map(|i| {
                let lo = a + h * f64::from(i);
                prospicio_math::integrate::gauss_legendre(
                    |x| Ok::<_, ()>(y.ln_pdf(x).exp()),
                    lo,
                    lo + h,
                )
                .unwrap()
            })
            .sum();
        assert!(
            (integral - (y.cdf(b) - y.cdf(a))).abs() < 1e-12,
            "{integral}"
        );
    }

    /// Independent values from `validation/scripts/tweedie_large_lambda.py`
    /// (a SciPy sum over `±40` Poisson standard deviations of the mode),
    /// at `μ = 1`, `φ = 1/20`: `(p, [cdf at 0.5, 1, 1.5], [q at 0.025,
    /// 0.5, 0.975])`. At `p = 1 - 1e-6` (`λ = 2e7`) the sums had a cap at
    /// `n = 1e7` and returned 0 for both tails.
    const NEAR_TWO: [(f64, [f64; 3], [f64; 3]); 6] = [
        (
            1.5,
            [5.3341217504e-03, 5.2233664589e-01, 9.8033388103e-01],
            [0.59871232129, 0.9874735937, 1.4724748524],
        ),
        (
            1.9,
            [3.7951964537e-03, 5.2827093193e-01, 9.7855688666e-01],
            [0.60843097859, 0.9841913468, 1.4813573377],
        ),
        (
            1.99,
            [3.4875998781e-03, 5.2959580696e-01, 9.7816928865e-01],
            [0.61058718895, 0.98346412697, 1.4833248611],
        ),
        (
            1.999,
            [3.4576594384e-03, 5.2972804316e-01, 9.7813080443e-01],
            [0.61080210749, 0.98339166901, 1.4835209042],
        ),
        (
            1.99999,
            [3.4543751413e-03, 5.2974258626e-01, 9.7812657428e-01],
            [0.61082574056, 0.98338370164, 1.4835424608],
        ),
        (
            1.999999,
            [3.4543452924e-03, 5.2974271847e-01, 9.7812653583e-01],
            [0.6108259554, 0.98338362921, 1.4835426568],
        ),
    ];

    #[test]
    fn distribution_and_quantiles_hold_as_the_power_nears_2() {
        for (p, cdf, q) in NEAR_TWO {
            let y = Tweedie::new(1.0, 0.05, p).unwrap();
            for (x, want) in [0.5, 1.0, 1.5].into_iter().zip(cdf) {
                let (c, s) = (y.cdf(x), y.survival(x));
                assert!(
                    (c - want).abs() < 1e-10,
                    "p {p}: cdf({x}) {c} against {want}"
                );
                assert!((s - (1.0 - want)).abs() < 1e-10, "p {p}: sf({x}) {s}");
                assert!((c + s - 1.0).abs() < 1e-13, "p {p}: cdf + sf at {x}");
            }
            let (c100, s100) = (y.cdf(100.0), y.survival(100.0));
            assert!(
                c100 > 1.0 - 1e-12 && s100 < 1e-15,
                "p {p}: cdf(100) {c100}, sf(100) {s100}"
            );
            // Monotone through the body and both tails.
            let grid: Vec<f64> = (1..=60).map(|i| 0.05 * f64::from(i)).collect();
            for w in grid.windows(2) {
                assert!(y.cdf(w[0]) <= y.cdf(w[1]), "p {p}: cdf at {w:?}");
                assert!(y.survival(w[0]) >= y.survival(w[1]), "p {p}: sf at {w:?}");
            }
            for (level, want) in [0.025, 0.5, 0.975].into_iter().zip(q) {
                let got = y.quantile(level).unwrap();
                assert!(
                    (got - want).abs() < 1e-9 * want,
                    "p {p}: q({level}) {got} against {want}"
                );
            }
        }
    }

    #[test]
    fn large_lambda_weights_and_the_atom() {
        // Loader's weights sum to 1 around the mode and agree with the
        // direct form where that form is exact enough.
        for lambda in [1500.0, 2.0e4, 2.0e7] {
            let sd: f64 = f64::sqrt(lambda);
            let (lo, hi) = (
                (lambda - 40.0 * sd).floor().max(1.0),
                (lambda + 40.0 * sd).ceil(),
            );
            let mut total = 0.0;
            let mut n = lo;
            while n <= hi {
                total += ln_poisson_pmf(n, lambda).exp();
                n += 1.0;
            }
            assert!((total - 1.0).abs() < 1e-10, "λ {lambda}: {total}");
        }
        for n in [1.0, 7.0, 16.0, 40.0, 1200.0] {
            let direct = n * 1000f64.ln() - 1000.0 - ln_gamma(n + 1.0);
            let loader = ln_poisson_pmf(n, 1000.0);
            assert!((loader - direct).abs() < 1e-9 * direct.abs(), "n {n}");
        }
        // The atom stays exact and its quantiles 0 below it.
        let y = Tweedie::new(0.2, 2.0, 1.3).unwrap();
        assert!((y.cdf(0.0) - (-y.lambda()).exp()).abs() < 1e-16);
        assert_eq!(y.quantile(0.5), Ok(0.0));
        assert!((y.quantile(0.975).unwrap() - 1.7397262943).abs() < 1e-9);
    }

    #[test]
    fn quantiles_invert_and_respect_the_atom() {
        let y = Tweedie::new(10.0, 2.0, 1.4).unwrap();
        let p0 = y.cdf(0.0);
        assert_eq!(y.quantile(p0 * 0.5), Ok(0.0));
        for p in [0.5, 0.9, 0.999999] {
            let x = y.quantile(p).unwrap();
            assert!((y.cdf(x) - p).abs() < 1e-12, "{p}");
        }
    }
}

//! The Tweedie distribution with power `1 < p < 2`: compound Poisson with
//! gamma severities.

use prospicio_core::{Error, Result};
use prospicio_math::roots::bisect;
use prospicio_math::special::{ln_gamma, trigamma};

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
/// the Poisson mode, with weights `exp(n ln λ - λ - ln n!)`. Above that, as
/// when the power nears 2 (`λ = 2e7` at `μ = 1`, `φ = 1/20`, `p = 1 - 1e-6`;
/// `9e16` at the largest double below 2), that form loses about `λ ε` to
/// cancellation and underflows away from the mode: the weights are taken in
/// Loader's (2000) saddle-point form `-½ ln(2π n) - stirlerr(n) - bd0(n, λ)`
/// and the sums start at the Poisson mode and walk outwards in each
/// direction until the terms, past their largest, fall below `1e-17` of the
/// sum (or the Poisson weight underflows).
///
/// - For `1000 < λ ≤ 1e6` the walk takes every count, about `18 √λ` terms.
/// - Above `1e6` a floating-point count stops moving by 1 near `9e15`, and
///   every count would cost `O(√λ)` gamma evaluations, so the sums over `n`
///   become trapezoidal sums of the integral over real `n` on a grid of
///   power-of-two step between `s / 32` and `s / 16`,
///   `s = min(√λ, √(λ / (1 + 2α)))` the scale over which the terms change
///   (every grid point exact in floating point). Poisson summation bounds
///   both the gap between the integer sum and the integral and the rule's
///   error by about `exp(-2π² 256)`, and a call takes a few hundred terms.
/// - The density finds its terms' peak and width by ternary search and
///   curvature, sums every count below a width of 32 and integrates on such
///   a grid above it, and returns `E[N | Y = y] - λ` with it for scores.
/// - The constructor refuses what these cannot resolve: a Poisson mean
///   beyond about `1e28` (the grid's points would no longer be exact) and a
///   power so close to 1 for the mean and dispersion that `s < 32` while
///   `λ > 1e10` (every count needed, more than two million terms).
///
/// Quantiles are roots of the distribution (or, in the upper half, the
/// survival) function. With `λ ≤ 1000` they are bisected from 0 to a
/// bracket doubled at most 2,000 times. Above it they use the Illinois
/// method with a bisection step whenever the secant stalls on an end, from
/// a bracket four standard deviations about the mean; when the lower end
/// would not be positive the search runs in `ln y`, down to the smallest
/// positive double, so a 2.5% quantile near `1e-31` (mean 1, dispersion 20,
/// power 1.99999) keeps its relative precision.
///
/// Accuracy is checked against independent SciPy computations
/// (`validation/scripts/tweedie_large_lambda.py`): a sum over every count
/// within 40 Poisson standard deviations of the mode, from `p = 1.5` to
/// `1 - 1e-8` from 2, within `1e-10`; the dispersion-20 lower tail, within
/// `1e-11` and quantiles to `1e-8` relative; and, at `p = 2 - 2^-40` to
/// `2 - 2^-52`, the gamma limit `Gamma(λα, θ)`, which the mixture meets to
/// within about `α ≤ 1e-12`, within `1e-11` absolute, `1e-8` relative in
/// the tails, `1e-9` in log density and quantiles. The quadrature agrees
/// with the sum over every count to `1e-11` relative where both run.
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
        if !lambda.is_finite() {
            return Err(Error::InvalidParameter {
                name: "power",
                value: power,
                reason: "gives an infinite Poisson mean λ = μ^(2-p) / (φ (2-p)) for this mean and dispersion",
            });
        }
        let shape = (2.0 - power) / (power - 1.0);
        let scale = dispersion * (power - 1.0) * mean.powf(power - 1.0);
        let tweedie = Self {
            mean,
            dispersion,
            power,
            lambda,
            severity: Gamma::new(shape, scale)?,
        };
        if lambda > QUADRATURE_LAMBDA {
            match tweedie.quadrature_step() {
                None if lambda > MAX_WALK_LAMBDA => {
                    return Err(Error::InvalidParameter {
                        name: "power",
                        value: power,
                        reason: "is so close to 1 for this mean and dispersion that the gamma severities are nearly degenerate \
                                 and the sums over the claim count would need more than ten million terms",
                    });
                }
                Some(h) if lambda + 64.0 * lambda.sqrt() >= 2f64.powi(52) * h => {
                    return Err(Error::InvalidParameter {
                        name: "power",
                        value: power,
                        reason: "gives a Poisson mean λ beyond about 1e28, where the claim-count quadrature cannot resolve \
                                 the Poisson spread in double precision",
                    });
                }
                _ => {}
            }
        }
        Ok(tweedie)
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
        self.ln_pdf_with_claim_excess(y).0
    }

    /// The log density at `y` (as [`Tweedie::ln_pdf`]) and the expected
    /// number of claims given the total in excess of its prior mean,
    /// `E[N | Y = y] - λ`: the series' terms' mean claim count, which gives
    /// the density's derivatives in its parameters (a GLM score). It is
    /// returned as an excess because `λ` can be near `1e17` while the excess
    /// is a few units, which a difference of the two would lose. At `y = 0`,
    /// `(-λ, -λ)`; below 0, `(-inf, NaN)`.
    ///
    /// ```
    /// use prospicio_prob::Tweedie;
    ///
    /// let y = Tweedie::new(10.0, 2.0, 1.4).unwrap();
    /// let (ln_f, excess) = y.ln_pdf_with_claim_excess(12.0);
    /// assert_eq!(ln_f, y.ln_pdf(12.0));
    /// // Above the mean, more claims than the prior's λ are expected.
    /// assert!(excess > 0.0 && excess < y.lambda());
    /// ```
    pub fn ln_pdf_with_claim_excess(&self, y: f64) -> (f64, f64) {
        if y < 0.0 || y.is_nan() {
            return (f64::NEG_INFINITY, f64::NAN);
        }
        if y == 0.0 {
            return (-self.lambda, -self.lambda);
        }
        if self.lambda > LARGE_LAMBDA {
            return self.ln_pdf_large_lambda(y);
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
        let (mut sum, mut sum_n) = (1.0, n0 - self.lambda);
        let mut n = n0 + 1.0;
        loop {
            let r = (ln_term(n) - v0).exp();
            sum += r;
            sum_n += r * (n - self.lambda);
            if r <= 1e-17 * sum {
                break;
            }
            n += 1.0;
        }
        let mut n = n0 - 1.0;
        while n >= 1.0 {
            let r = (ln_term(n) - v0).exp();
            sum += r;
            sum_n += r * (n - self.lambda);
            if r <= 1e-17 * sum {
                break;
            }
            n -= 1.0;
        }
        (v0 + sum.ln(), sum_n / sum)
    }

    /// The density above `λ = LARGE_LAMBDA`. Term `n` of the series is
    /// `ln Pois(n; λ) + ln(nα / y) + ln Pois(nα; y / θ)` (the gamma density
    /// as a Poisson probability of a real count), each in Loader's form, so
    /// nothing cancels at large `n`. The terms are log-concave in `n`; the
    /// peak `n₀` is found by ternary search on the real line and the width
    /// `w = (ψ'(n₀ + 1) + α² ψ'(n₀ α))^(-1/2)` from their curvature there.
    /// Below `w = 32` the series is summed over every count from the peak
    /// outwards. Above it the sum over the integers equals the integral of
    /// the terms over `n` to within about `exp(-2π² w²)` (Poisson
    /// summation: the terms are analytic and Gaussian-like with width `w`),
    /// and the integral is taken by the trapezoidal rule on a grid of
    /// power-of-two step `h` between `w / 32` and `w / 16`, whose error is
    /// about `exp(-2π² (w / h)²)`, below `1e-100`; every grid point is exact
    /// in floating point. Where even that grid cannot be represented
    /// (`n₀` beyond about `1e28`), the Laplace approximation, exact to
    /// `O(1 / w²)`, is used.
    fn ln_pdf_large_lambda(&self, y: f64) -> (f64, f64) {
        let (alpha, theta) = (self.severity.shape(), self.severity.scale());
        let (x, ln_y) = (y / theta, y.ln());
        let ln_term = |n: f64| {
            ln_poisson_pmf(n, self.lambda) + (n * alpha).ln() - ln_y + ln_poisson_pmf(n * alpha, x)
        };
        let guess = (y / (alpha * theta)).max(self.lambda).max(1.0);
        let (n0, v0) = real_concave_max(ln_term, 1.0, 4.0 * guess + 10.0);
        let curvature = trigamma(n0 + 1.0) + alpha * alpha * trigamma(n0 * alpha);
        let width = curvature.sqrt().recip();
        let (centre, step) = if width < 32.0 {
            (n0.round().max(1.0), 1.0)
        } else {
            let h = pow2_floor(width / 16.0);
            if n0 + 64.0 * width >= 2f64.powi(52) * h {
                return (
                    v0 + 0.5 * (2.0 * std::f64::consts::PI / curvature).ln(),
                    n0 - self.lambda,
                );
            }
            ((n0 / h).round() * h, h)
        };
        let v_ref = ln_term(centre);
        // Offsets from λ, exact on the grid: `centre - λ` is exact for
        // nearby doubles, and `k step` is a multiple of a power of two.
        let offset = centre - self.lambda;
        let (mut sum, mut sum_n) = (1.0, offset);
        let mut terms = 0usize;
        for dir in [1.0, -1.0] {
            let (mut k, mut previous) = (1.0, 1.0);
            loop {
                let n = centre + dir * k * step;
                if n < 1.0 {
                    break;
                }
                terms += 1;
                if terms > MAX_TERMS {
                    return (f64::NAN, f64::NAN);
                }
                let r = (ln_term(n) - v_ref).exp();
                sum += r;
                sum_n += r * (offset + dir * k * step);
                if r <= previous && r <= 1e-17 * sum {
                    break;
                }
                previous = r;
                k += 1.0;
            }
        }
        (v_ref + (step * sum).ln(), sum_n / sum)
    }

    /// `Σ_{n≥1} Pois(n; λ) g(Gamma(nα, θ))` for a `g` that grows with `n`
    /// at most polynomially. Sums up from `n = 1` past both the Poisson
    /// mode and `beyond` (where `g` levels off), then until a term is
    /// negligible; above `λ = LARGE_LAMBDA`, outwards from the Poisson mode
    /// ([`Tweedie::poisson_sum_from_mode`]).
    fn poisson_sum(&self, beyond: f64, mut g: impl FnMut(&Gamma) -> f64) -> f64 {
        if self.lambda > LARGE_LAMBDA {
            let step = if self.lambda > QUADRATURE_LAMBDA {
                self.quadrature_step().unwrap_or(1.0)
            } else {
                1.0
            };
            return self.poisson_sum_from_mode(step, g);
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
    /// With `step = 1` it is the sum over every count; with a larger power
    /// of two (from [`Tweedie::quadrature_step`]) it is the trapezoidal
    /// rule for the integral over real `n`, on grid points that are exact
    /// in floating point. More than `MAX_TERMS` terms give NaN rather than
    /// a value.
    fn poisson_sum_from_mode(&self, step: f64, mut g: impl FnMut(&Gamma) -> f64) -> f64 {
        let (alpha, theta) = (self.severity.shape(), self.severity.scale());
        let mut term = |n: f64| -> (f64, f64) {
            let w = ln_poisson_pmf(n, self.lambda).exp();
            if w == 0.0 {
                return (0.0, 0.0);
            }
            let gamma = Gamma::new(n * alpha, theta).expect("valid shape and scale");
            (w * g(&gamma), w)
        };
        let mode = if step == 1.0 {
            self.lambda.floor().max(1.0)
        } else {
            (self.lambda / step).round() * step
        };
        let (first, _) = term(mode);
        let mut sum = first;
        let mut terms = 0usize;
        for dir in [1.0, -1.0] {
            let (mut k, mut previous) = (1.0, first);
            loop {
                let n = mode + dir * k * step;
                if n < 1.0 {
                    break;
                }
                terms += 1;
                if terms > MAX_TERMS {
                    return f64::NAN;
                }
                let (t, w) = term(n);
                sum += t;
                if w == 0.0 || (sum > 0.0 && t <= previous && t <= 1e-17 * sum) {
                    break;
                }
                previous = t;
                k += 1.0;
            }
        }
        step * sum
    }

    /// The step of the claim-count quadrature above `QUADRATURE_LAMBDA`: a
    /// power of two between `1/32` and `1/16` of the scale
    /// `s = min(√λ, √(λ / (1 + 2α)))` over which the terms `w_n g_n` change
    /// near the Poisson mode (the Poisson's standard deviation, and the
    /// claim-count width `√(n / α)` of a gamma distribution or density in
    /// its shape `nα`), or `None` when `s < 32` and the sum runs over every
    /// count. With `s ≥ 32` the sum over the integers equals the integral
    /// over real `n` to within about `exp(-2π² s²)` and the trapezoidal rule
    /// at step `h` has error about `exp(-2π² (s / h)²)`, both below
    /// `1e-100` (Poisson summation; the terms are analytic and
    /// Gaussian-like). Terms far from the mode, where a tail probability
    /// could change faster, carry Poisson weights below `e^(-0.4 λ)`, which
    /// underflow above `QUADRATURE_LAMBDA`.
    fn quadrature_step(&self) -> Option<f64> {
        let alpha = self.severity.shape();
        let s = self
            .lambda
            .sqrt()
            .min((self.lambda / (1.0 + 2.0 * alpha)).sqrt());
        (s >= 32.0).then(|| pow2_floor(s / 16.0))
    }

    /// The quantile above `λ = LARGE_LAMBDA`, where each distribution
    /// function costs many gamma evaluations: the root of `F(y) - p` (or of
    /// `1 - p - S(y)` in the upper half, keeping the tail's precision) by
    /// the Illinois method, from a bracket four standard deviations either
    /// side of the mean (above, doubled at most 2,000 times). When the
    /// lower end of that bracket is not above 0 or not below the root, the
    /// root lies in `(0, hi]` and may be far smaller than the mean (with
    /// severity shapes near 0, the 2.5% quantile of mean 1, dispersion 20,
    /// power 1.99999 is about `1e-31`), so the search runs in `t = ln y`,
    /// stepping the lower end down until it is below the root, at most to
    /// the smallest positive double, which is returned when even it is not
    /// below the root.
    fn quantile_large_lambda(&self, p: f64) -> Result<f64> {
        let f = |y: f64| {
            if p <= 0.5 {
                self.cdf(y) - p
            } else {
                (1.0 - p) - self.survival(y)
            }
        };
        let sd = self.variance().sqrt();
        let mut hi = self.mean + 4.0 * sd;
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
        if f_hi == 0.0 {
            return Ok(hi);
        }
        let lo = self.mean - 4.0 * sd;
        if lo > 0.0 && lo < hi {
            let f_lo = f(lo);
            if f_lo == 0.0 {
                return Ok(lo);
            }
            if f_lo < 0.0 {
                return Ok(bracketed_root(lo, hi, f_lo, f_hi, f));
            }
        }
        let tiny = f64::from_bits(1);
        let (t_hi, t_min) = (hi.ln(), tiny.ln());
        let mut t_lo = t_hi - 8.0;
        let mut f_lo = f(t_lo.exp());
        while f_lo > 0.0 {
            if t_lo <= t_min {
                return Ok(tiny);
            }
            t_lo = (t_lo - 2.0 * (t_hi - t_lo)).max(t_min);
            f_lo = f(t_lo.exp());
        }
        if f_lo == 0.0 {
            return Ok(t_lo.exp());
        }
        Ok(bracketed_root(t_lo, t_hi, f_lo, f_hi, |t| f(t.exp())).exp())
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

/// Above this Poisson mean the distribution function, survival function
/// and layer moments are trapezoidal sums over real `n`
/// ([`Tweedie::quadrature_step`]); from `LARGE_LAMBDA` to here they sum
/// every count from the mode, about `18 √λ` terms.
const QUADRATURE_LAMBDA: f64 = 1e6;

/// Above this Poisson mean the constructor refuses a power so close to 1
/// that the quadrature's scale stays below 32 and every count would be
/// summed (more than about `2e6` terms per call).
const MAX_WALK_LAMBDA: f64 = 1e10;

/// The most terms a sum from the mode takes before it gives NaN: a
/// backstop the constructor's refusals keep out of reach.
const MAX_TERMS: usize = 10_000_000;

/// The root of an increasing `f` in `[a, b]`, `f(a) < 0 < f(b)`, by the
/// Illinois method, with a bisection step whenever the secant point does
/// not fall strictly inside the bracket (as when `f` rounds to a tiny
/// nonzero value at the root and the secant stays on that end), until the
/// bracket is a few units in the last place wide. `prospicio_math`'s
/// `illinois` returns the bracket's midpoint in that case, which for the
/// Tweedie's median at `p = 2 - 2^-45` was 6e-7 from the root.
fn bracketed_root(a: f64, b: f64, fa: f64, fb: f64, mut f: impl FnMut(f64) -> f64) -> f64 {
    let (mut a, mut b, mut fa, mut fb) = (a, b, fa, fb);
    let mut side = 0;
    for _ in 0..400 {
        if b - a <= 4.0 * f64::EPSILON * a.abs().max(b.abs()) {
            break;
        }
        let secant = (a * fb - b * fa) / (fb - fa);
        let x = if secant > a && secant < b {
            secant
        } else {
            side = 0;
            0.5 * (a + b)
        };
        if x <= a || x >= b {
            break;
        }
        let fx = f(x);
        if fx == 0.0 {
            return x;
        }
        if fx < 0.0 {
            (a, fa) = (x, fx);
            if side == -1 {
                fb *= 0.5;
            }
            side = -1;
        } else {
            (b, fb) = (x, fx);
            if side == 1 {
                fa *= 0.5;
            }
            side = 1;
        }
    }
    if fb.abs() < fa.abs() { b } else { a }
}

/// `2^⌊log₂ x⌋` for `x > 0`.
fn pow2_floor(x: f64) -> f64 {
    x.log2().floor().exp2()
}

/// The largest value of a concave function over the real interval
/// `[lo, hi]` and where it is taken, by ternary search to within a quarter
/// (or `1e-12` relative) of the argument.
fn real_concave_max(f: impl Fn(f64) -> f64, lo: f64, hi: f64) -> (f64, f64) {
    let (mut a, mut b) = (lo, hi.max(lo));
    for _ in 0..400 {
        if b - a <= 0.25 + 1e-12 * b {
            break;
        }
        let third = (b - a) / 3.0;
        let (m1, m2) = (a + third, b - third);
        if f(m1) < f(m2) {
            a = m1;
        } else {
            b = m2;
        }
    }
    let m = 0.5 * (a + b);
    (m, f(m))
}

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

    /// Mean 1, dispersion 20: `(p, [q at 0.025, 0.5, 0.975], [(y, cdf, sf)])`
    /// from part 2 of `validation/scripts/tweedie_large_lambda.py` (a root
    /// search in `ln y` of a SciPy mixture sum). The severity shapes near 0
    /// put the lower quantiles near `1e-31`; at `p = 1.99999` (`λ = 5000`)
    /// the search from a linear bracket had stopped at `2.9e-16`.
    #[allow(clippy::type_complexity)]
    const TINY_TAIL: [(f64, [f64; 3], [(f64, f64, f64); 4]); 2] = [
        (
            1.99999,
            [1.0353067177e-31, 1.1138510905e-05, 1.1343516543e+01],
            [
                (1e-31, 2.495669697588e-02, 9.750433030241e-01),
                (1e-10, 2.796893158235e-01, 7.203106841765e-01),
                (1.0, 8.822439694293e-01, 1.177560305707e-01),
                (50.0, 9.986433777432e-01, 1.356622256833e-03),
            ],
        ),
        (
            1.9999,
            [8.1449510630e-32, 1.1055562549e-05, 1.1343888331e+01],
            [
                (1e-31, 2.525591940612e-02, 9.747440805939e-01),
                (1e-10, 2.800674053624e-01, 7.199325946376e-01),
                (1.0, 8.822476196278e-01, 1.177523803722e-01),
                (50.0, 9.986434351766e-01, 1.356564823427e-03),
            ],
        ),
    ];

    #[test]
    fn lower_quantiles_far_below_the_mean() {
        for (p, q, points) in TINY_TAIL {
            let y = Tweedie::new(1.0, 20.0, p).unwrap();
            for (x, cdf, sf) in points {
                assert!(
                    (y.cdf(x) - cdf).abs() < 1e-11,
                    "p {p}: cdf({x}) {}",
                    y.cdf(x)
                );
                assert!(
                    (y.survival(x) - sf).abs() < 1e-11,
                    "p {p}: sf({x}) {}",
                    y.survival(x)
                );
            }
            for (level, want) in [0.025, 0.5, 0.975].into_iter().zip(q) {
                let got = y.quantile(level).unwrap();
                assert!(
                    (got / want - 1.0).abs() < 1e-8,
                    "p {p}: q({level}) {got:e} against {want:e}"
                );
                assert!((y.cdf(got) - level).abs() < 1e-12, "p {p}: F(q({level}))");
            }
        }
    }

    /// The gamma limit `Gamma(λα, θ)` of part 3 of
    /// `validation/scripts/tweedie_large_lambda.py` at mean 1, dispersion
    /// 1/20, which the mixture approaches to within about `α`: at
    /// `0.05, 0.5, 1, 1.5, 5`, the distribution function, survival function
    /// and log density, then the 2.5%, 50% and 97.5% quantiles.
    const LIMIT: ([f64; 5], [f64; 5], [f64; 5], [f64; 3]) = (
        [
            1.587527601073e-19,
            3.454341975857e-03,
            5.297427331608e-01,
            9.781265315586e-01,
            1.0,
        ],
        [
            1.0,
            9.965456580241e-01,
            4.702572668392e-01,
            2.187346844139e-02,
            3.764893576001e-23,
        ],
        [
            -37.344151913646,
            -2.595035146759,
            0.574761283880,
            -1.721401662065,
            -48.845918379872,
        ],
        [0.61082597927, 0.983383621165, 1.48354267858],
    );

    fn close(got: f64, want: f64, abs: f64, rel: f64) -> bool {
        (got - want).abs() <= abs.max(rel * want.abs())
    }

    #[test]
    fn the_power_at_the_largest_double_below_2() {
        // `p = 2 - 2^-52` is the largest double below 2 (λ = 9e16, where a
        // floating-point count no longer moves by 1).
        assert_eq!(2.0 - 2f64.powi(-52), f64::from_bits(2f64.to_bits() - 1));
        let points = [0.05, 0.5, 1.0, 1.5, 5.0];
        for k in [52, 51, 50, 45, 40] {
            let p = 2.0 - 2f64.powi(-k);
            let y = Tweedie::new(1.0, 0.05, p).unwrap();
            let (cdf, sf, ln_pdf, q) = LIMIT;
            for (i, x) in points.into_iter().enumerate() {
                let (c, s, l) = (y.cdf(x), y.survival(x), y.ln_pdf(x));
                assert!(close(c, cdf[i], 1e-11, 1e-8), "2^-{k}: cdf({x}) {c:e}");
                assert!(close(s, sf[i], 1e-11, 1e-8), "2^-{k}: sf({x}) {s:e}");
                assert!((l - ln_pdf[i]).abs() < 1e-9, "2^-{k}: ln pdf({x}) {l}");
                assert!((c + s - 1.0).abs() < 1e-14, "2^-{k}: cdf + sf at {x}");
            }
            for (level, want) in [0.025, 0.5, 0.975].into_iter().zip(q) {
                let got = y.quantile(level).unwrap();
                assert!(close(got, want, 0.0, 1e-9), "2^-{k}: q({level}) {got}");
            }
            let grid: Vec<f64> = (1..=100).map(|i| 0.05 * f64::from(i)).collect();
            for w in grid.windows(2) {
                assert!(y.cdf(w[0]) <= y.cdf(w[1]), "2^-{k}: cdf at {w:?}");
                assert!(y.survival(w[0]) >= y.survival(w[1]), "2^-{k}: sf at {w:?}");
            }
        }
        // At 1 - 1e-8 from 2 (λ = 2e9), part 1's mixture sum.
        let y = Tweedie::new(1.0, 0.05, 1.99999999).unwrap();
        for (x, want) in
            [0.5, 1.0, 1.5]
                .into_iter()
                .zip([3.4543420090e-03, 5.2974273301e-01, 9.7812653160e-01])
        {
            assert!((y.cdf(x) - want).abs() < 1e-10, "cdf({x}) {}", y.cdf(x));
        }
    }

    /// `F'(x)` by Richardson's fourth-order central difference, step
    /// `x / 1000`: error of order `1e-12` relative for these densities.
    fn cdf_slope(y: &Tweedie, x: f64) -> f64 {
        let h = 1e-3 * x;
        let d = |h: f64| y.cdf(x + h) - y.cdf(x - h);
        (8.0 * d(h) - d(2.0 * h)) / (12.0 * h)
    }

    #[test]
    fn the_distribution_function_moves_steadily_as_the_power_nears_2() {
        // From λ = 320 to 9e16 through both switches (λ = 1000 and 1e6):
        // F(1) rises towards its gamma limit, and the density is the
        // distribution function's derivative.
        let mut previous = 0.0;
        for k in 4..=52 {
            let p = 2.0 - 2f64.powi(-k);
            let y = Tweedie::new(1.0, 0.05, p).unwrap();
            let c = y.cdf(1.0);
            assert!(c >= previous - 1e-12, "2^-{k}: F(1) {c} after {previous}");
            assert!(c <= LIMIT.0[2] + 1e-12, "2^-{k}: F(1) {c}");
            previous = c;
            for x in [0.3, 1.0, 2.5] {
                let slope = cdf_slope(&y, x);
                let f = y.ln_pdf(x).exp();
                assert!(
                    (f / slope - 1.0).abs() < 1e-6,
                    "2^-{k}: f({x}) {f} against {slope}"
                );
            }
        }
        // Across the density's switch to quadrature (width 32, λ near 1024)
        // and the distribution function's (λ = 1e6), in fine steps.
        for lambda in [995.0, 1000.0, 1005.0, 1030.0, 1e6 - 1.0, 1e6 + 1.0] {
            let p = 2.0 - 1.0 / (0.05 * lambda);
            let y = Tweedie::new(1.0, 0.05, p).unwrap();
            for x in [0.5, 1.0, 1.5] {
                let slope = cdf_slope(&y, x);
                let f = y.ln_pdf(x).exp();
                assert!(
                    (f / slope - 1.0).abs() < 1e-6,
                    "λ {lambda}: f({x}) {f} against {slope}"
                );
            }
        }
    }

    #[test]
    fn the_quadrature_matches_the_sum_over_every_count() {
        // Where both can run: λ from 2e6 to 7e6, severity shapes from 1e-5 to 2.3.
        for (mu, phi, p) in [
            (1.0, 0.05, 1.99999),
            (1.0, 1e-6, 1.5),
            (10.0, 1e-6, 1.3),
            (1.0, 0.01, 1.99995),
        ] {
            let y = Tweedie::new(mu, phi, p).unwrap();
            assert!(y.lambda() > QUADRATURE_LAMBDA);
            let h = y.quadrature_step().unwrap();
            assert!(h >= 2.0, "step {h}");
            for level in [1e-9, 0.01, 0.5, 0.99, 1.0 - 1e-9] {
                let x = y.quantile(level).unwrap();
                for (name, every, quad) in [
                    (
                        "cdf",
                        y.poisson_sum_from_mode(1.0, |g| g.cdf(x)),
                        y.poisson_sum_from_mode(h, |g| g.cdf(x)),
                    ),
                    (
                        "sf",
                        y.poisson_sum_from_mode(1.0, |g| g.survival(x)),
                        y.poisson_sum_from_mode(h, |g| g.survival(x)),
                    ),
                ] {
                    assert!(
                        close(quad, every, 1e-14, 1e-11),
                        "{mu} {phi} {p}: {name}({x}) every {every:e}, quadrature {quad:e}"
                    );
                }
            }
        }
    }

    #[test]
    fn ranges_the_sums_cannot_resolve_are_refused() {
        // A Poisson mean beyond the quadrature's floating-point range.
        assert!(Tweedie::new(1.0, 1e-14, 2.0 - 2f64.powi(-52)).is_err());
        // Nearly degenerate severities with λ = 2e12, every count needed.
        assert!(Tweedie::new(1e6, 1e-9, 1.0 + 1e-14).is_err());
        // An infinite Poisson mean.
        assert!(Tweedie::new(1.0, 1e-300, 2.0 - 2f64.powi(-52)).is_err());
        // Both sides of those limits stay usable.
        assert!(Tweedie::new(1.0, 1e-6, 2.0 - 2f64.powi(-52)).is_ok());
    }
}

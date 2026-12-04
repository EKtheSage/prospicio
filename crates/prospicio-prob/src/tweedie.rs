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
///   `s = min(√λ, √(λ / (1 + 2α)))` the scale over which the terms change,
///   coarsened (to at most `s / 3`) until every grid point is exact in
///   floating point. Poisson summation bounds both the gap between the
///   integer sum and the integral and the rule's error by about
///   `exp(-2π² 256)` at `s / 16` and `exp(-2π² 9)` at `s / 3`, and a call
///   takes a few hundred terms.
/// - The density finds its terms' peak and width by ternary search and
///   curvature, sums every count below a width of 32 (from the largest
///   term, rescaling whenever a later one is larger) and integrates on such
///   a grid above it, and returns `E[N | Y = y] - λ` with it, or the
///   dispersion score, formed about the central count with the rounding
///   remainders of `y / θ`, `α` and `θ` so that nothing of size `α`
///   cancels ([`Tweedie::ln_pdf_with_dispersion_score`]).
///   The gamma density's Poisson mean `y / θ` enters through its log, so a
///   subnormal `y` keeps its density.
/// - Every mean, dispersion and power in range constructs, as before,
///   provided the derived gamma scale `θ = φ (p-1) μ^(p-1)` and shape
///   `α` are positive finite doubles ([`Tweedie::new`] is otherwise an
///   error; an intermediate power or product out of range is formed with
///   its binary exponent apart, so only `θ` itself must be representable).
///   Where a factor or the result is not normal, `θ` and `λ` are rounded
///   once, to nearest with ties to even, from a double-double significand
///   with an error bound, a value within the bound of a rounding midpoint
///   being decided by an exact integer comparison where the powers have a
///   binary denominator up to 64 (as `p - 1` = 0.5 or 0.25):
///   `θ` of exactly half the smallest subnormal is refused, and one just
///   above it is the smallest subnormal. The density and its score take
///   `y / θ` at the exact parameters, not from the stored `θ`, whose
///   rounding when subnormal is far beyond `ε`.
/// - Where the Poisson-weighted sums are not computed
///   ([`Tweedie::unresolved`] gives the reason: an infinite `λ`; no exact
///   grid fine enough, as beyond `λ ≈ 1e30`; or more than the chosen budget
///   of ten million terms, with severities so nearly degenerate that `s` is
///   small while `λ` is large), the distribution function, survival
///   function and layer moments are NaN and the quantile is an error. The
///   budget is a cost limit, not a mathematical one: at mean 1, dispersion
///   `1e-11`, power `1 + 1e-9` a window of ±12 Poisson standard deviations
///   holds 7,589,469 counts and omits a mass of at most `1.08e-31`, but the
///   grid's `80 √λ / h` exceeds the budget. The moments, the point mass
///   and the values fixed by the boundaries stay exact there: `F(+∞) = 1`,
///   `S(+∞) = 0`, an empty layer (limit 0, or attachment `+∞`) is 0, and an
///   unlimited layer from 0 or below has the mean, the second moment
///   `μ² + φμ^p`, the variance `φμ^p` and the third moment.
/// - The density has its own limit, checked at each `y`: it is NaN (with
///   a NaN claim excess) where its terms are not determined by the double
///   parameters, as when the gamma shapes `nα` near the peak are so large
///   that rounding `θ` in its last bit moves `y / θ` by a noticeable part
///   of a standard deviation (at mean 1, dispersion `1e-18`, power
///   `1 + 1e-13` the shapes reach `1e30`), or no exact grid fits the
///   peak's width ([`Tweedie::ln_pdf_with_claim_excess`]). This limit is
///   separate from [`Tweedie::unresolved`]: a density can be NaN where the
///   distribution function is not, and the reverse. A fit's log-likelihood
///   and score are then NaN, and a fit with no finite starting objective
///   is an error, rather than a finite value.
///
/// Each conditional gamma distribution function is
/// `prospicio_math::special::gamma_inc`, which above shape `1e4` uses
/// Temme's uniform expansion; its power series had stopped after `1e5`
/// terms, so at power 1.5 and dispersion `1e-12` (gamma shapes near
/// `2e12`) `F(μ)` was 0.386 against 0.5000000997.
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
/// `validation/scripts/tweedie_extremes.py` (mpmath) adds: at power 1.5,
/// `λ = 1e4` to `2e12`, the difference-of-Poissons distribution by Fourier
/// inversion, met within `1e-13 + 4ε √(2λ)` (the rounding of `y / θ`) and
/// quantiles within `1e-9` standard deviations; and 60-digit sums for the
/// density at subnormal `y` (within `1e-12` relative) and with severity
/// shapes near `1e9` (within `1e-7` absolute of `-1e5`, the rounding of
/// `α`).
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
    ///
    /// # Errors
    ///
    /// When a parameter is out of range, or the derived gamma severity is
    /// not representable: shape `α = (2-p)/(p-1)` and scale
    /// `θ = φ (p-1) μ^(p-1)` must be positive finite doubles. Near the
    /// subnormal range `θ` is rounded once, to nearest with ties to even:
    /// at mean 1 and power 1.5 a dispersion of the smallest subnormal gives
    /// `θ` of exactly half of it, which rounds to 0 and is refused, while
    /// the next mean up gives the smallest subnormal.
    /// Parameters whose sums are not computed still
    /// construct ([`Tweedie::unresolved`]).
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
        let shape = (2.0 - power) / (power - 1.0);
        // The plain formulas where every factor and the result are normal;
        // otherwise each is formed with its binary exponent apart and
        // rounded once (ScaledProduct), so that an intermediate out of range
        // or a result near the subnormal grid's midpoints rounds correctly.
        let frequency_power = mean.powf(2.0 - power);
        let frequency_divisor = dispersion * (2.0 - power);
        let lambda = frequency_power / frequency_divisor;
        let lambda =
            if frequency_power.is_normal() && frequency_divisor.is_normal() && lambda.is_normal() {
                lambda
            } else {
                ScaledProduct::of(&[(mean, 2.0 - power), (dispersion, -1.0), (2.0 - power, -1.0)])
                    .to_f64()
            };
        let severity_power = mean.powf(power - 1.0);
        let severity_factor = dispersion * (power - 1.0);
        let scale = severity_factor * severity_power;
        let scale =
            if severity_power.is_normal() && severity_factor.is_normal() && scale.is_normal() {
                scale
            } else {
                ScaledProduct::of(&[(mean, power - 1.0), (dispersion, 1.0), (power - 1.0, 1.0)])
                    .to_f64()
            };
        Ok(Self {
            mean,
            dispersion,
            power,
            lambda,
            severity: Gamma::new(shape, scale)?,
        })
    }

    /// Why the Poisson-weighted sums are not computed for these
    /// parameters, or `None` when they are. When they are not, the
    /// distribution function, survival function and layer moments are NaN
    /// and the quantile is an error carrying this reason; the moments, the
    /// point mass and the boundary values (`F(+∞)`, empty layers and
    /// unlimited ground-up layers) are exact, and the density is checked on its own
    /// at each point ([`Tweedie::ln_pdf_with_claim_excess`]). It happens only for
    /// Poisson means `λ` above `1e6`:
    ///
    /// - `λ` is infinite in double precision;
    /// - the sums would take more than the chosen budget of ten million
    ///   terms: the gamma severities are so nearly degenerate (shape `α`
    ///   near `λ`) that the terms change over less than a claim, or over so
    ///   few that the grid's `80 √λ / h` terms exceed it. This is a cost
    ///   limit, not an impossibility (at mean 1, dispersion `1e-11`, power
    ///   `1 + 1e-9`, ±12 standard deviations hold 7,589,469 counts);
    /// - no grid of claim counts fine enough for the terms (step at most a
    ///   third of the scale over which they change) is exact in double
    ///   precision about `λ`, as for a Poisson mean beyond about `1e30`.
    ///
    /// ```
    /// use prospicio_prob::{Distribution, Tweedie};
    ///
    /// assert_eq!(Tweedie::new(1.0, 0.05, 1.999_999).unwrap().unresolved(), None);
    /// // λ = 1e17 claims of shape 1e13: the moments, not the distribution.
    /// let y = Tweedie::new(1.0, 1e-17, 1.000_000_000_000_1).unwrap();
    /// assert!(y.unresolved().is_some());
    /// assert!((y.variance() - 1e-17).abs() < 1e-30);
    /// assert!(y.cdf(1.0).is_nan());
    /// assert!(y.quantile(0.5).is_err());
    /// ```
    pub fn unresolved(&self) -> Option<&'static str> {
        if self.lambda > LARGE_LAMBDA {
            self.quadrature_step().err()
        } else {
            None
        }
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
    /// `(-λ, -λ)`; below 0, `(-inf, NaN)`. Both are NaN where the terms are
    /// not determined in double precision: the rounding of the gamma
    /// shapes `nα` and of `y / θ` (each `ε` relative) would move the terms
    /// near the peak by more than `1e-6 + 1e-12 |ln f|`, as with gamma
    /// shapes beyond about `1e17` at the peak (at mean 1, dispersion
    /// `1e-17`, power `1 + 1e-13`, about `1e30`), or no exact grid of
    /// claim counts fits the terms' width.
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
        let (ln_f, centre, shift) = self.ln_pdf_about(y);
        (ln_f, (centre - self.lambda) + shift)
    }

    /// The log density at `y` (as [`Tweedie::ln_pdf`]) and its derivative
    /// in the log dispersion at a fixed mean and power, the GLM dispersion
    /// score. Each term `n` of the series contributes
    /// `(λ - n) + (y / θ - nα)`, and the score is their mean under the
    /// claim count given `y`. It is formed about the series' central count
    /// `c` as `(y / θ - cα) + (λ - c) - (1 + α) E[N - c | y]`, with
    /// `y / θ - cα` by fused multiply-add and the rounding remainder of
    /// `y / θ`, so that nothing of size `α` cancels: with powers near 1
    /// (`α` up to `4.5e15`) one count carries the posterior and
    /// `E[N - c | y]` is near 0, where a score formed as
    /// `y / θ - αλ - (1 + α) (E[N | y] - λ)` would multiply the rounding of
    /// the excess by `α` (4 against 2.857 at mean 1, dispersion 0.7, power
    /// `1 + 2⁻⁵²`, `y = 3.5`). The score is taken at the mean, dispersion
    /// and power as given: `y / θ - cα` carries the rounding remainders of
    /// `α = (2-p)/(p-1)` and `θ = φ (p-1) μ^(p-1)`, which near power 1 move
    /// it by about `ε cα` (`2e-3` at `α = 1e13`) while barely moving the
    /// density. The score is ill-conditioned there in its inputs: a change
    /// of `y` or `φ` in its last bit moves it by about `ε y / θ` (2.86 at
    /// power `1 + 2⁻⁵²`). At `y = 0`, `(-λ, λ)`; below 0, `(-inf, NaN)`;
    /// NaN with the density where it is NaN.
    ///
    /// ```
    /// use prospicio_prob::Tweedie;
    ///
    /// let y = Tweedie::new(1.0, 2.0, 1.5).unwrap();
    /// let (ln_f, score) = y.ln_pdf_with_dispersion_score(4.0);
    /// let h: f64 = 1e-6;
    /// let up = Tweedie::new(1.0, 2.0 * h.exp(), 1.5).unwrap().ln_pdf(4.0);
    /// let down = Tweedie::new(1.0, 2.0 * (-h).exp(), 1.5).unwrap().ln_pdf(4.0);
    /// assert_eq!(ln_f, y.ln_pdf(4.0));
    /// assert!((score - (up - down) / (2.0 * h)).abs() < 1e-8);
    /// ```
    pub fn ln_pdf_with_dispersion_score(&self, y: f64) -> (f64, f64) {
        if y < 0.0 || y.is_nan() {
            return (f64::NEG_INFINITY, f64::NAN);
        }
        if y == 0.0 {
            return (-self.lambda, self.lambda);
        }
        let alpha = self.severity.shape();
        let (ln_f, centre, shift) = self.ln_pdf_about(y);
        if ln_f.is_nan() {
            return (f64::NAN, f64::NAN);
        }
        let (x, x_lo, _, alpha_lo) = self.remainders(y);
        let drift = (-centre).mul_add(alpha, x) + x_lo - centre * alpha_lo;
        (ln_f, drift + (self.lambda - centre) - (1.0 + alpha) * shift)
    }

    /// `x = y / θ` at the exact parameters as a double `x` and the amount
    /// `x_lo` by which it exceeds it, `ln x`, and the amount `α_lo` by which
    /// the exact `α = (2-p)/(p-1)` exceeds the double. Near power 1, `x`
    /// and `nα` are near `1e16` while their gap, on which the terms and the
    /// score turn, is a few units, and rounding `α` or `θ = φ (p-1) μ^(p-1)`
    /// by `ε` moves it by about `ε x`; a subnormal `θ` is rounded by much
    /// more (at mean and dispersion `1e-300`, power `1 + 2⁻⁵²`, by `2e-8`
    /// relative, which moved the score by `4e7`). `x` is therefore formed
    /// from `y`, `φ`, `p - 1` and `μ^-(p-1)` directly with a double-double
    /// significand ([`ScaledProduct`]), not from the stored `θ`. `2 - p`
    /// and `p - 1` are exact, and the remainder of the quotient `α` is
    /// taken by fused multiply-add.
    fn remainders(&self, y: f64) -> (f64, f64, f64, f64) {
        let alpha = self.severity.shape();
        let (a, b) = (2.0 - self.power, self.power - 1.0);
        let alpha_lo = (-alpha).mul_add(b, a) / b;
        let product = ScaledProduct::of(&[
            (y, 1.0),
            (self.dispersion, -1.0),
            (b, -1.0),
            (self.mean, -b),
        ]);
        let ln_x = product.ln();
        let (x, x_lo) = product.split();
        (x, x_lo, ln_x, alpha_lo)
    }

    /// The log density at `y > 0`, the central count `c` of its series and
    /// `E[N - c | Y = y]`, from which the claim excess and the dispersion
    /// score are formed without cancellation.
    fn ln_pdf_about(&self, y: f64) -> (f64, f64, f64) {
        let (alpha, theta) = (self.severity.shape(), self.severity.scale());
        // The direct terms below cancel parts of size nα ln(...) and lose
        // about ε nα of them: with gamma shapes nα beyond 1e4 near the peak
        // (as with powers near 1, where α is large) the saddle-point form
        // is used whatever λ.
        // A subnormal θ carries less than double precision, and the
        // saddle-point form takes y / θ at the exact parameters.
        if self.lambda > LARGE_LAMBDA
            || (self.lambda * alpha).max(y / theta) > 1e4
            || !theta.is_normal()
        {
            return self.ln_pdf_large_lambda(y);
        }
        // ln of term n: ln Pois(n; λ) + ln Gamma(nα, θ).pdf(y). Terms rise to
        // a maximum and fall; sum them relative to the largest.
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
        let (mut sum, mut sum_n) = (1.0, 0.0);
        let mut n = n0 + 1.0;
        loop {
            let r = (ln_term(n) - v0).exp();
            sum += r;
            sum_n += r * (n - n0);
            if r <= 1e-17 * sum {
                break;
            }
            n += 1.0;
        }
        let mut n = n0 - 1.0;
        while n >= 1.0 {
            let r = (ln_term(n) - v0).exp();
            sum += r;
            sum_n += r * (n - n0);
            if r <= 1e-17 * sum {
                break;
            }
            n -= 1.0;
        }
        (v0 + sum.ln(), n0, sum_n / sum)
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
    /// in floating point; a coarser power of two, up to `w / 3` (error about
    /// `exp(-2π² 9)`), where the finer grid's points would not be exact.
    ///
    /// The density is NaN, with a NaN excess, where its terms cannot be
    /// resolved in double precision: where even that grid cannot be
    /// represented about `n₀`, or where rounding the gamma density's shape
    /// `nα` and Poisson mean `x` (each to `ε` relative) moves the terms near
    /// the peak by more than `1e-6 + 1e-12 |ln f|`, the movement being about
    /// `4ε (|nα - x| + 5 √(nα))` at the central count: with the peak where
    /// `nα ≈ x`, gamma shapes beyond about `1e17`. (At mean 1, dispersion `1e-18`, power `1 + 1e-13`, `n₀α` is
    /// `1e31` and the last bit of `θ` moves `x` by a standard deviation.)
    /// An earlier version located the peak only to `1e-12` of `n₀` and fell
    /// back on Laplace's approximation there, which gave finite but wrong
    /// values (-1621.8 against 19.80).
    ///
    /// The gamma density's Poisson mean `x = y / θ` depends on `y` and can
    /// underflow (a subnormal `y`) or overflow, so it enters through
    /// `ln x = ln y - ln θ`. With every count summed the walk starts at the
    /// largest term, found by walking uphill from the rounded real peak: at
    /// widths far below 1 (severity shapes near `1e9`) neighbouring counts
    /// differ by thousands in log, so the rounded peak can be far below its
    /// neighbour. The sums are rescaled whenever a term exceeds the
    /// reference, so none overflows.
    fn ln_pdf_large_lambda(&self, y: f64) -> (f64, f64, f64) {
        if !self.lambda.is_finite() {
            return (f64::NAN, f64::NAN, f64::NAN);
        }
        let alpha = self.severity.shape();
        let ln_y = y.ln();
        // x = y / θ and each nα with their remainders at the exact
        // parameters, so that nα - x near the peak, where both may be near
        // 1e16 while their gap is a few units, carries no rounding that
        // varies from count to count: the claim excess, and a score formed
        // from it with weight 1 + α, would amplify it.
        let (x, x_lo, ln_x, alpha_lo) = self.remainders(y);
        let ln_term = |n: f64| {
            let shape = n * alpha;
            let shape_lo = n.mul_add(alpha, -shape) + n * alpha_lo;
            ln_poisson_pmf(n, self.lambda) + shape.ln() - ln_y
                + ln_poisson_pmf_corrected(shape, x, ln_x, shape_lo - x_lo)
        };
        let guess = (ln_x - (alpha).ln()).exp().max(self.lambda).max(1.0);
        let (n0, v0) = real_concave_max(ln_term, 1.0, 4.0 * guess + 10.0);
        if !v0.is_finite() {
            return (
                if v0 == f64::NEG_INFINITY {
                    v0
                } else {
                    f64::NAN
                },
                f64::NAN,
                f64::NAN,
            );
        }
        let curvature = trigamma(n0 + 1.0) + alpha * alpha * trigamma(n0 * alpha);
        let width = curvature.sqrt().recip();
        let (centre, step) = if width < 32.0 {
            // The largest term over the integers: the terms are log-concave,
            // so walk uphill from the rounded real peak.
            let mut n = n0.round().max(1.0);
            let mut v = ln_term(n);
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
                break;
            }
            (n, 1.0)
        } else {
            let mut h = pow2_floor(width / 16.0);
            while n0 + 64.0 * width >= 2f64.powi(52) * h && h <= width / 6.0 {
                h *= 2.0;
            }
            if n0 + 64.0 * width >= 2f64.powi(52) * h {
                return (f64::NAN, f64::NAN, f64::NAN);
            }
            ((n0 / h).round() * h, h)
        };
        let mut v_ref = ln_term(centre);
        // Rounding nα and x = y / θ (and α itself) by ε moves the gamma
        // part of the terms near the peak by about ε |nα - x| each, and nα
        // spans about 5 √(nα) there; beyond 1e-6 + 1e-12 |ln f| the value
        // is not determined by the double parameters.
        let shape = centre * alpha;
        let rounding = 4.0 * f64::EPSILON * ((shape - x).abs() + 5.0 * shape.sqrt());
        if rounding > 1e-6 + 1e-12 * v_ref.abs() {
            return (f64::NAN, f64::NAN, f64::NAN);
        }
        // Offsets from the centre, exact on the grid (`k step` is a
        // multiple of a power of two).
        let (mut sum, mut sum_n) = (1.0, 0.0);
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
                    return (f64::NAN, f64::NAN, f64::NAN);
                }
                let mut ln_r = ln_term(n) - v_ref;
                if ln_r > 0.0 {
                    // A term above the reference: rescale to it.
                    let shrink = (-ln_r).exp();
                    sum *= shrink;
                    sum_n *= shrink;
                    previous *= shrink;
                    v_ref += ln_r;
                    ln_r = 0.0;
                }
                let r = ln_r.exp();
                sum += r;
                sum_n += r * (dir * k * step);
                if r <= previous && r <= 1e-17 * sum {
                    break;
                }
                previous = r;
                k += 1.0;
            }
        }
        (v_ref + (step * sum).ln(), centre, sum_n / sum)
    }

    /// `Σ_{n≥1} Pois(n; λ) g(Gamma(nα, θ))` for a `g` that grows with `n`
    /// at most polynomially. Sums up from `n = 1` past both the Poisson
    /// mode and `beyond` (where `g` levels off), then until a term is
    /// negligible; above `λ = LARGE_LAMBDA`, outwards from the Poisson mode
    /// ([`Tweedie::poisson_sum_from_mode`]), and NaN where
    /// [`Tweedie::unresolved`] gives a reason.
    fn poisson_sum(&self, beyond: f64, mut g: impl FnMut(&Gamma) -> f64) -> f64 {
        if self.lambda > LARGE_LAMBDA {
            return match self.quadrature_step() {
                Ok(step) => self.poisson_sum_from_mode(step, g),
                Err(_) => f64::NAN,
            };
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

    /// The step of the claim-count sums above `LARGE_LAMBDA`: 1 (every
    /// count) up to `QUADRATURE_LAMBDA` and wherever the scale
    /// `s = min(√λ, √(λ / (1 + 2α)))` over which the terms `w_n g_n` change
    /// near the Poisson mode (the Poisson's standard deviation, and the
    /// claim-count width `√(n / α)` of a gamma distribution or density in
    /// its shape `nα`) is below 32; otherwise a power of two between `1/32`
    /// and `1/16` of `s`, raised (to at most `s / 3`) until the grid's
    /// points out to 64 Poisson standard deviations are exact. With
    /// `s ≥ 32` the sum over the integers equals the integral over real `n`
    /// to within about `exp(-2π² s²)` and the trapezoidal rule at step `h`
    /// has error about `exp(-2π² (s / h)²)`, below `1e-100` at `s / 16` and
    /// `exp(-2π² 9) ≈ 1e-77` at `s / 3` (Poisson summation; the terms are
    /// analytic and Gaussian-like). Terms far from the mode, where a tail
    /// probability could change faster, carry Poisson weights below
    /// `e^(-0.4 λ)`, which underflow above `QUADRATURE_LAMBDA`. The error is
    /// the reason of [`Tweedie::unresolved`].
    fn quadrature_step(&self) -> std::result::Result<f64, &'static str> {
        let lambda = self.lambda;
        if !lambda.is_finite() {
            return Err("the Poisson mean λ = μ^(2-p) / (φ (2-p)) is infinite in double precision");
        }
        if lambda <= QUADRATURE_LAMBDA {
            return Ok(1.0);
        }
        let alpha = self.severity.shape();
        let s = lambda.sqrt().min((lambda / (1.0 + 2.0 * alpha)).sqrt());
        let mut h = if s < 32.0 { 1.0 } else { pow2_floor(s / 16.0) };
        // Grid points out to 64 Poisson standard deviations must be exact
        // multiples of h; a coarser power of two keeps the rule's error
        // below exp(-2π² 9) while h <= s / 3.
        while lambda + 64.0 * lambda.sqrt() >= 2f64.powi(52) * h {
            h *= 2.0;
        }
        if h > 1.0 && h > s / 3.0 {
            return Err(
                "the Poisson mean λ is so large against the scale over which the summed terms change that \
                        no grid of claim counts fine enough to resolve them is exact in double precision",
            );
        }
        if 80.0 * lambda.sqrt() / h > MAX_TERMS as f64 {
            return Err(
                "the gamma severities are so nearly degenerate for this Poisson mean that the sums over the \
                        claim count would take more than the budget of ten million terms",
            );
        }
        Ok(h)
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
        let mean_power = self.mean.powf(self.power);
        let variance = self.dispersion * mean_power;
        if mean_power.is_normal() && variance.is_normal() {
            return variance;
        }
        ScaledProduct::of(&[(self.mean, self.power), (self.dispersion, 1.0)]).to_f64()
    }

    fn cdf(&self, y: f64) -> f64 {
        if y == f64::INFINITY {
            return 1.0;
        }
        if y < 0.0 {
            return 0.0;
        }
        let zero = (-self.lambda).exp();
        if y == 0.0 {
            return zero;
        }
        let sum = self.poisson_sum(0.0, |g| g.cdf(y));
        if sum.is_nan() {
            return f64::NAN;
        }
        (zero + sum).min(1.0)
    }

    fn survival(&self, y: f64) -> f64 {
        if y == f64::INFINITY {
            return 0.0;
        }
        if y < 0.0 {
            return 1.0;
        }
        if y == 0.0 {
            return -(-self.lambda).exp_m1();
        }
        let sum = self.poisson_sum(self.claims_to_reach(y), |g| g.survival(y));
        if sum.is_nan() {
            return f64::NAN;
        }
        sum.min(1.0)
    }

    /// 0 when `p` is within the point mass; otherwise by bisection on the
    /// distribution or survival function, whichever is the smaller tail.
    /// An error where [`Tweedie::unresolved`] gives a reason.
    fn quantile(&self, p: f64) -> Result<f64> {
        check_probability(p)?;
        if p == 1.0 {
            return Ok(f64::INFINITY);
        }
        if p <= (-self.lambda).exp() {
            return Ok(0.0);
        }
        if let Some(reason) = self.unresolved() {
            return Err(Error::InvalidParameter {
                name: "power",
                value: self.power,
                reason,
            });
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
        let k2 = self.variance();
        let coefficient = phi * phi * p;
        let exponent = 2.0 * p - 1.0;
        let mean_power = m.powf(exponent);
        let k3 = coefficient * mean_power;
        let k3 = if coefficient.is_normal() && mean_power.is_normal() && k3.is_normal() {
            k3
        } else {
            ScaledProduct::of(&[(m, exponent), (phi, 2.0), (p, 1.0)]).to_f64()
        };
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
        if limit == 0.0 || a == f64::INFINITY {
            return 0.0;
        }
        if a == 0.0 && limit == f64::INFINITY {
            return self.mean;
        }
        self.poisson_sum(self.claims_to_reach(a + limit.min(1e300)), |g| {
            g.layer(limit, a)
        })
    }

    fn layer_second_moment(&self, limit: f64, attachment: f64) -> f64 {
        if limit.is_nan() || attachment.is_nan() {
            return f64::NAN;
        }
        let a = attachment.max(0.0);
        if limit == 0.0 || a == f64::INFINITY {
            return 0.0;
        }
        if a == 0.0 && limit == f64::INFINITY {
            return self.mean * self.mean + self.variance();
        }
        self.poisson_sum(self.claims_to_reach(a + limit.min(1e300)), |g| {
            g.layer_second_moment(limit, a)
        })
    }

    fn layer_variance(&self, limit: f64, attachment: f64) -> f64 {
        if limit == f64::INFINITY && attachment <= 0.0 {
            // The raw second moment can round to the square of the mean.
            return self.variance();
        }
        let mean = self.layer(limit, attachment);
        self.layer_second_moment(limit, attachment) - mean * mean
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

/// The most terms a sum from the mode takes before it gives NaN: a
/// backstop that [`Tweedie::unresolved`] keeps out of reach.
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
/// of the argument, or a few units in the last place where the doubles are
/// coarser than that (a tolerance relative to the argument, `1e-12` of it,
/// had left the peak of terms `1e18` claims out `4e6` from it with a width
/// of 300).
fn real_concave_max(f: impl Fn(f64) -> f64, lo: f64, hi: f64) -> (f64, f64) {
    let (mut a, mut b) = (lo, hi.max(lo));
    for _ in 0..400 {
        if b - a <= 0.25 || b - a <= 4.0 * f64::EPSILON * b {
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
    ln_poisson_pmf_corrected(n, lambda, lambda.ln(), 0.0)
}

/// [`ln_poisson_pmf`] given `ln λ` as well as `λ`, for a mean that may
/// underflow to a subnormal or to 0 (or overflow) while its log is exact,
/// and with `correction`, the amount by which the exact `n - λ` exceeds the
/// difference of the doubles (their rounding remainders).
fn ln_poisson_pmf_corrected(n: f64, lambda: f64, ln_lambda: f64, correction: f64) -> f64 {
    -0.5 * (2.0 * std::f64::consts::PI * n).ln()
        - stirlerr(n)
        - bd0(n, lambda, ln_lambda, correction)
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
/// its relative precision near the mode. `ln λ` is used when `n / λ` is
/// not a normal double (`λ` subnormal, 0 or overflowed). `correction` is
/// added to `n - λ` in the series (see [`ln_poisson_pmf_corrected`]).
fn bd0(n: f64, lambda: f64, ln_lambda: f64, correction: f64) -> f64 {
    let ratio = n / lambda;
    if !ratio.is_normal() {
        return n * (n.ln() - ln_lambda) + lambda - n;
    }
    let d = ((n - lambda) + correction) / lambda;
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
        n * ratio.ln() + lambda - n
    }
}

/// A positive product of powers of doubles, `Π bᵢ^wᵢ`, as a double-double
/// significand `hi + lo` (`hi` in `[1, 2)`) times `2^exponent`, so that no
/// intermediate overflows or underflows and the result is rounded once.
/// Factors with powers `±1` and `2` enter exactly (by fused multiply-add);
/// the others through `wᵢ ln mᵢ + wᵢ kᵢ ln 2` for `bᵢ = mᵢ 2^kᵢ` with `mᵢ`
/// in `[√½, √2)`, summed in double-double, reduced by `ln 2` and taken
/// through `expm1`, so a factor near a power of two (as `μ^(p-1)` with `μ`
/// next to 1, or `p` near 1) keeps its relative precision far beyond `ε`.
/// The significand's relative error is bounded by `error`: about `2⁻⁹⁰`
/// from the double-double steps, plus `4ε` times the logarithms' sizes and
/// `expm1`'s value where a power is fractional (each of `ln_1p` and
/// `expm1` is taken as within one unit in the last place, with a margin of
/// four). [`ScaledProduct::to_f64`] rounds by the bound and, where the value
/// is too near a rounding midpoint to decide by it, by an exact integer
/// comparison.
#[derive(Debug, Clone, Copy)]
struct ScaledProduct {
    hi: f64,
    lo: f64,
    exponent: i32,
    error: f64,
    factors: [(f64, f64); 4],
    count: usize,
}

const LN2_HI: f64 = std::f64::consts::LN_2;
const LN2_LO: f64 = 2.319_046_813_846_299_6e-17;

fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let v = s - a;
    (s, (a - (s - v)) + (b - v))
}

impl ScaledProduct {
    fn of(factors: &[(f64, f64)]) -> Self {
        assert!(factors.len() <= 4, "at most four factors");
        let mut product = Self {
            hi: 1.0,
            lo: 0.0,
            exponent: 0,
            error: 0.0,
            factors: [(1.0, 0.0); 4],
            count: factors.len(),
        };
        product.factors[..factors.len()].copy_from_slice(factors);
        let mut log_size = 0.0;
        // The logarithm of the fractional powers, in double-double, and
        // their binary exponent, as a double-double multiple of ln 2.
        let (mut log_hi, mut log_lo) = (0.0, 0.0);
        let (mut bits_hi, mut bits_lo) = (0.0, 0.0);
        for &(base, power) in factors {
            let (fraction, exponent) = libm::frexp(base);
            let (mut m, mut k) = (2.0 * fraction, exponent - 1);
            if power == 1.0 || power == -1.0 || power == 2.0 {
                product.exponent += k * power as i32;
                if power == -1.0 {
                    product.divide(m);
                } else {
                    product.multiply(m);
                    if power == 2.0 {
                        product.multiply(m);
                    }
                }
                continue;
            }
            if m > std::f64::consts::SQRT_2 {
                m *= 0.5;
                k += 1;
            }
            let k = f64::from(k);
            let (b_hi, b_lo) = two_sum(bits_hi, k * power);
            bits_lo += b_lo + k.mul_add(power, -(k * power));
            bits_hi = b_hi;
            let ln_m = (m - 1.0).ln_1p();
            let term = power * ln_m;
            log_size += term.abs();
            let (l_hi, l_lo) = two_sum(log_hi, term);
            log_lo += l_lo + power.mul_add(ln_m, -term);
            log_hi = l_hi;
        }
        // Whole bits to the exponent; the rest, and the logarithm reduced by
        // a whole number of ln 2, to the significand.
        let whole = bits_hi.round();
        let (r_hi, r_lo) = two_sum(bits_hi - whole, bits_lo);
        let (l_hi, l_lo) = two_sum(log_hi, r_hi * LN2_HI);
        log_lo += l_lo + r_hi.mul_add(LN2_HI, -(r_hi * LN2_HI)) + r_hi * LN2_LO + r_lo * LN2_HI;
        log_hi = l_hi;
        let n = (log_hi / LN2_HI).round();
        let (l_hi, l_lo) = two_sum(log_hi, -n * LN2_HI);
        let reduced_lo = log_lo + l_lo - n.mul_add(LN2_HI, -(n * LN2_HI)) - n * LN2_LO;
        let (reduced, reduced_lo) = two_sum(l_hi, reduced_lo);
        let g = reduced.exp_m1();
        let g = g + reduced_lo * (1.0 + g);
        product.multiply_one_plus(g);
        product.exponent += whole as i32 + n as i32;
        product.normalise();
        product.error = 4.0 * f64::EPSILON * (log_size + reduced.abs() + g.abs()) + 2f64.powi(-90);
        product
    }

    fn normalise(&mut self) {
        let (fraction, exponent) = libm::frexp(self.hi);
        let shift = exponent - 1;
        self.hi = 2.0 * fraction;
        self.lo = libm::scalbn(self.lo, -shift);
        self.exponent += shift;
    }

    fn multiply(&mut self, m: f64) {
        let p = self.hi * m;
        let e = self.hi.mul_add(m, -p) + self.lo * m;
        (self.hi, self.lo) = two_sum(p, e);
        self.normalise();
    }

    fn divide(&mut self, m: f64) {
        let q = self.hi / m;
        let e = ((-q).mul_add(m, self.hi) + self.lo) / m;
        (self.hi, self.lo) = two_sum(q, e);
        self.normalise();
    }

    fn multiply_one_plus(&mut self, g: f64) {
        let c = self.hi * g;
        let c_lo = self.hi.mul_add(g, -c) + self.lo * g;
        let (s, e) = two_sum(self.hi, c);
        (self.hi, self.lo) = two_sum(s, e + c_lo + self.lo);
        self.normalise();
    }

    /// The natural log, to about `ε` absolute plus the rounding of
    /// `exponent ln 2`.
    fn ln(&self) -> f64 {
        f64::from(self.exponent).mul_add(LN2_HI, self.hi.ln() + self.lo / self.hi)
    }

    /// The value as a double `x` and a remainder `x_lo`, where `x` is
    /// normal; otherwise the correctly rounded value and 0.
    fn split(&self) -> (f64, f64) {
        let x = libm::scalbn(self.hi, self.exponent);
        if x.is_normal() {
            (x, libm::scalbn(self.lo, self.exponent))
        } else {
            (self.to_f64(), 0.0)
        }
    }

    /// The value rounded to the nearest double, ties to even. The grid of
    /// doubles about the value is `2⁻⁵²` of the significand in the normal
    /// range and `2⁻¹⁰⁷⁴` below it. Where no rounding midpoint lies within
    /// the error bound of the computed value, that value's rounding is the
    /// answer; otherwise the double is found by exact comparisons with
    /// midpoints ([`ScaledProduct::nearest_from`]), starting from that
    /// rounding. In the normal range the bound (about `2ε`) can exceed half
    /// a unit in the last place, so more than one midpoint can be in reach.
    fn to_f64(self) -> f64 {
        // A significand near 1 with exponent 1024 can still round to MAX.
        if self.exponent > 1024 {
            return f64::INFINITY;
        }
        // The significand is near [1, 2). Below this exponent even its
        // upper error bound is below half the smallest subnormal (2^-1075).
        // Keep exponent -1076 in the midpoint check for values close to 2.
        if self.exponent < -1076 {
            return 0.0;
        }

        let round = |offset: f64| {
            if self.exponent > -1022 {
                // Rounding before scaling uses the actual spacing on each
                // side of a power of two, including the overflow threshold.
                return libm::scalbn(self.hi + offset, self.exponent);
            }
            let (hi, tail) = two_sum(self.hi, offset);
            let units = libm::scalbn(hi, self.exponent + 1074);
            // Keep the remainder of the first addition when the high part
            // lands on a half unit. It decides which integer is closer.
            let rounded = if units.fract() == 0.5 && tail != 0.0 {
                if tail > 0.0 {
                    units.ceil()
                } else {
                    units.floor()
                }
            } else {
                units.round_ties_even()
            };
            libm::scalbn(rounded, -1074)
        };

        // The rounding map is monotone. If the outward-rounded error
        // endpoints agree, every product in the interval has that result.
        let reach = (self.error * self.hi).next_up();
        let lower = round((self.lo - reach).next_down());
        let upper = round((self.lo + reach).next_up());
        if lower == upper {
            return lower;
        }
        let estimate = round(self.lo);
        self.nearest_from(estimate).unwrap_or(estimate)
    }

    /// The double nearest the exact product, ties to even, by walking from
    /// `start` one double at a time while the product lies beyond the
    /// midpoint on that side ([`ScaledProduct::compare_with`]): above
    /// `mid(d) = (d + next_up(d)) / 2`, or below `mid(next_down(d))`. A
    /// double `d = m 2^e` (with `m` its integer significand and `e` its
    /// binade's exponent, `-1074` below the normal range) has
    /// `mid(d) = (2m + 1) 2^(e-1)` across binades too, and `mid(f64::MAX)`
    /// is the overflow threshold. `None` when the powers have no common
    /// denominator up to 64 (see [`ScaledProduct::compare_with`]).
    fn nearest_from(&self, start: f64) -> Option<f64> {
        use std::cmp::Ordering::{Equal, Greater, Less};
        let mut d = start.max(0.0);
        loop {
            if d == f64::INFINITY {
                if self.compare_with_midpoint_above(f64::MAX)? == Less {
                    d = f64::MAX;
                    continue;
                }
                return Some(f64::INFINITY);
            }
            let odd = d.to_bits() % 2 == 1;
            match self.compare_with_midpoint_above(d)? {
                Greater => {
                    d = d.next_up();
                    continue;
                }
                Equal if odd => {
                    d = d.next_up();
                    continue;
                }
                _ => {}
            }
            if d > 0.0 {
                match self.compare_with_midpoint_above(d.next_down())? {
                    Less => {
                        d = d.next_down();
                        continue;
                    }
                    Equal if odd => {
                        d = d.next_down();
                        continue;
                    }
                    _ => {}
                }
            }
            return Some(d);
        }
    }

    /// The exact product against the midpoint between `d ≥ 0` and the next
    /// double up.
    fn compare_with_midpoint_above(&self, d: f64) -> Option<std::cmp::Ordering> {
        let bits = d.to_bits();
        let biased = ((bits >> 52) & 0x7ff) as i64;
        let fraction = bits & ((1u64 << 52) - 1);
        let (m, e) = if biased == 0 {
            (fraction, -1074)
        } else {
            (fraction | (1u64 << 52), biased - 1075)
        };
        self.compare_with(2 * m + 1, e - 1)
    }

    /// The exact product against `odd 2^exponent`, when every power is a
    /// multiple of `1/s` for some `s` up to 64: both sides raised to the
    /// power `s` are integers times powers of two, and are compared as
    /// integers. `None` when a power needs a larger `s`; then a product
    /// with a base other than a power of two is irrational (an `s`-th root
    /// of a 53-bit integer above 1 is irrational for `s` ≥ 64) and so never
    /// at a midpoint, and one whose bases are powers of two is computed
    /// exactly.
    fn compare_with(&self, odd: u64, exponent: i64) -> Option<std::cmp::Ordering> {
        let factors = &self.factors[..self.count];
        let mut s = 1u32;
        for &(_, power) in factors {
            let j = (0..=6).find(|&j| (power * f64::from(1u32 << j)).fract() == 0.0)?;
            s = s.max(1 << j);
        }
        // Left: the factors with positive powers; right: the midpoint's and
        // the others'. Each side is an integer; `shift` is the power of two
        // by which the left exceeds that.
        let mut left = vec![1u64];
        let mut right = big_pow(odd, s);
        let mut shift: i64 = -i64::from(s) * exponent;
        for &(base, power) in factors {
            let (mantissa, e) = odd_mantissa(base);
            let n = (power * f64::from(s)) as i64;
            shift += e * n;
            let factor = big_pow(mantissa, n.unsigned_abs() as u32);
            if n > 0 {
                left = big_mul(&left, &factor);
            } else if n < 0 {
                right = big_mul(&right, &factor);
            }
        }
        Some(big_cmp_shifted(&left, shift, &right))
    }
}

/// An odd integer `m` and `e` with `x = m 2^e`, for finite `x > 0`.
fn odd_mantissa(x: f64) -> (u64, i64) {
    let bits = x.to_bits();
    let biased = ((bits >> 52) & 0x7ff) as i64;
    let fraction = bits & ((1u64 << 52) - 1);
    let (m, e) = if biased == 0 {
        (fraction, -1074)
    } else {
        (fraction | (1u64 << 52), biased - 1075)
    };
    let zeros = m.trailing_zeros();
    (m >> zeros, e + i64::from(zeros))
}

/// Little-endian 64-bit limbs.
fn big_mul(a: &[u64], b: &[u64]) -> Vec<u64> {
    let mut out = vec![0u64; a.len() + b.len()];
    for (i, &x) in a.iter().enumerate() {
        let mut carry = 0u128;
        for (j, &y) in b.iter().enumerate() {
            let t = u128::from(x) * u128::from(y) + u128::from(out[i + j]) + carry;
            out[i + j] = t as u64;
            carry = t >> 64;
        }
        out[i + b.len()] = carry as u64;
    }
    while out.len() > 1 && out[out.len() - 1] == 0 {
        out.pop();
    }
    out
}

fn big_pow(base: u64, mut n: u32) -> Vec<u64> {
    let (mut result, mut square) = (vec![1u64], vec![base]);
    while n > 0 {
        if n & 1 == 1 {
            result = big_mul(&result, &square);
        }
        n >>= 1;
        if n > 0 {
            square = big_mul(&square, &square);
        }
    }
    result
}

fn big_bits(a: &[u64]) -> i64 {
    let top = a[a.len() - 1];
    64 * (a.len() as i64 - 1) + i64::from(64 - top.leading_zeros())
}

fn big_shl(a: &[u64], bits: i64) -> Vec<u64> {
    let (limbs, rest) = ((bits / 64) as usize, (bits % 64) as u32);
    let mut out = vec![0u64; limbs];
    let mut carry = 0u64;
    for &x in a {
        out.push((x << rest) | carry);
        carry = if rest == 0 { 0 } else { x >> (64 - rest) };
    }
    out.push(carry);
    while out.len() > 1 && out[out.len() - 1] == 0 {
        out.pop();
    }
    out
}

/// `left 2^shift` against `right`, both positive integers.
fn big_cmp_shifted(left: &[u64], shift: i64, right: &[u64]) -> std::cmp::Ordering {
    let by_size = (big_bits(left) + shift).cmp(&big_bits(right));
    if by_size != std::cmp::Ordering::Equal {
        return by_size;
    }
    let (left, right) = if shift >= 0 {
        (big_shl(left, shift), right.to_vec())
    } else {
        (left.to_vec(), big_shl(right, -shift))
    };
    left.len()
        .cmp(&right.len())
        .then_with(|| left.iter().rev().cmp(right.iter().rev()))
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
            assert_eq!(y.unresolved(), None);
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
    fn power_15_meets_the_difference_of_poissons() {
        // At power 1.5 the severity shape is 1, Gamma(n, θ) is Erlang and
        // P(Gamma(n, θ) <= y) = P(M >= n) for M ~ Poisson(y / θ), so
        // F(y) = P(M >= N) with N ~ Poisson(λ): a difference of Poissons,
        // here by Fourier inversion with no gamma function
        // (validation/scripts/tweedie_extremes.py, part 3). λ runs from 1e4
        // (gamma shapes on both sides of the incomplete gamma's switch to
        // Temme's expansion) to 2e12, where the incomplete gamma's series
        // had stopped after 1e5 terms and F(1) was 0.386 against
        // 0.5000000997. Rows: dispersion, `(y, F, S)` at 1 - 3, 1 - 1, 1,
        // 1 + 0.5 and 1 + 3 standard deviations, and the 2.5% and 97.5%
        // quantiles.
        for (phi, points, quantiles) in [
            (
                0.0002,
                [
                    (
                        0.9575735931288072,
                        0.0012270702106711097,
                        0.9987729297893289,
                    ),
                    (0.9858578643762691, 0.15865220771938737, 0.8413477922806126),
                    (1.0, 0.5014104827745796, 0.49858951722542044),
                    (1.0070710678118655, 0.6923943115171601, 0.30760568848283987),
                    (
                        1.0424264068711928,
                        0.9985222884556478,
                        0.0014777115443521452,
                    ),
                ],
                [0.9724243441243942, 1.0278598041257283],
            ),
            (
                1e-06,
                [
                    (0.997, 0.0013410468103192586, 0.9986589531896808),
                    (0.999, 0.15865523880072022, 0.8413447611992798),
                    (1.0, 0.5000997355732171, 0.4999002644267829),
                    (1.0005, 0.6915284649327977, 0.3084715350672022),
                    (1.003, 0.9986412258179147, 0.0013587741820852899),
                ],
                [0.9980407465026925, 1.001960674226777],
            ),
            (
                1e-10,
                [
                    (0.99997, 0.0013498093959196289, 0.9986501906040803),
                    (0.99999, 0.15865525393104596, 0.841344746068954),
                    (1.0, 0.500000997355701, 0.499999002644299),
                    (1.000005, 0.6914631213967944, 0.3085368786032055),
                    (1.00003, 0.9986500133301439, 0.0013499866698560854),
                ],
                [0.9999804004311912, 1.0000195997108816],
            ),
            (
                1e-12,
                [
                    (0.999997, 0.0013498891680554465, 0.9986501108319445),
                    (0.999999, 0.1586552539244839, 0.8413447460755161),
                    (1.0, 0.5000000997355701, 0.4999999002644299),
                    (1.0000005, 0.6914625273108588, 0.3085374726891412),
                    (1.000003, 0.9986500931045509, 0.0013499068954490952),
                ],
                [0.9999980400367258, 1.000001959964695],
            ),
        ] {
            let t = Tweedie::new(1.0, phi, 1.5).unwrap();
            // Rounding y / θ and λ to doubles moves them by about ε λ
            // claims against a spread of √(2λ), so F moves by up to
            // ε √(2λ) times a density below 0.4: 1e-10 at λ = 2e12.
            let tolerance = 1e-13 + 4.0 * f64::EPSILON * (2.0 * t.lambda()).sqrt();
            for (y, cdf, sf) in points {
                assert!(
                    (t.cdf(y) - cdf).abs() < tolerance,
                    "{phi}: F({y}) {} against {cdf}",
                    t.cdf(y)
                );
                assert!(
                    (t.survival(y) - sf).abs() < tolerance,
                    "{phi}: S({y}) {} against {sf}",
                    t.survival(y)
                );
            }
            // F(1) = (1 + e^(-2λ) I₀(2λ)) / 2 exactly; the scaled Bessel
            // function by its asymptotic series at z = 2λ >= 2e4.
            let z = 4.0 / phi;
            let i0e =
                (1.0 + 1.0 / (8.0 * z) + 9.0 / (128.0 * z * z) + 225.0 / (3072.0 * z.powi(3)))
                    / (2.0 * std::f64::consts::PI * z).sqrt();
            // Summing about 18 √λ terms (every count up to λ = 1e6) rounds
            // to a few 1e-16.
            assert!(
                (t.cdf(1.0) - 0.5 * (1.0 + i0e)).abs() < 1e-14,
                "{phi}: F(1) {}",
                t.cdf(1.0)
            );
            let sd = phi.sqrt();
            for (level, want) in [0.025, 0.975].into_iter().zip(quantiles) {
                let q = t.quantile(level).unwrap();
                // F moves by about the density times sd, 1/(2.5 sd) per unit.
                assert!(
                    (q - want).abs() < 1e-9 * sd,
                    "{phi}: q({level}) {q} against {want}"
                );
            }
        }
    }

    #[test]
    fn parameters_the_sums_cannot_resolve_keep_their_moments() {
        // Each constructs (as before #1235); the moments and the point mass
        // stay, while the distribution function, survival function and
        // layer moments are NaN and the quantile carries the reason.
        for (mu, phi, p) in [
            // λ = 4.5e31: no grid fine enough is exact about λ.
            (1.0, 1e-16, 2.0 - 2f64.powi(-52)),
            // λ = 1e17 claims of shape 1e13.
            (1.0, 1e-17, 1.000_000_000_000_1),
            // λ = 1e15 claims of shape 1e14: every count, 2.5e9 of them.
            (1e6, 1e-9, 1.0 + 1e-14),
            // An infinite Poisson mean.
            (1.0, 1e-300, 2.0 - 2f64.powi(-52)),
        ] {
            let y = Tweedie::new(mu, phi, p).unwrap();
            let reason = y.unresolved().expect("unresolved");
            assert_eq!(y.mean(), mu);
            assert!((y.variance() / (phi * mu.powf(p)) - 1.0).abs() < 1e-15);
            assert!(
                y.cdf(mu).is_nan() && y.survival(mu).is_nan(),
                "{mu} {phi} {p}"
            );
            assert!(y.lev(mu).is_nan() && y.stop_loss(mu).is_nan());
            assert_eq!(y.cdf(0.0), y.p0());
            match y.quantile(0.5) {
                Err(Error::InvalidParameter { reason: r, .. }) => assert_eq!(r, reason),
                other => panic!("{mu} {phi} {p}: {other:?}"),
            }
        }
        // Its density is not determined either: gamma shapes near 1e29,
        // where θ's last bit moves y / θ by a standard deviation.
        let y = Tweedie::new(1e6, 1e-9, 1.0 + 1e-14).unwrap();
        assert!(y.ln_pdf(1e6).is_nan());
        // λ = 4.5e29 was refused while the grid stayed at s / 16; at up to
        // s / 3 it is exact, and the mixture is the gamma limit
        // Gamma(λα, θ) = Gamma(1e14, 1e-14) to about α = 2.2e-16:
        // F(1) = P(1e14, 1e14) = 1/2 + 1/(3 √(2π 1e14)).
        let y = Tweedie::new(1.0, 1e-14, 2.0 - 2f64.powi(-52)).unwrap();
        assert_eq!(y.unresolved(), None);
        let lead = 1.0 / (3.0 * (2.0 * std::f64::consts::PI * 1e14).sqrt());
        assert!((y.cdf(1.0) - 0.5 - lead).abs() < 1e-12, "{}", y.cdf(1.0));
    }

    /// Independent 60-digit sums over every count
    /// (`validation/scripts/tweedie_density_edges.py`): `(y, ln f,
    /// E[N | y] - λ)`.
    const SUBNORMAL: [(f64, f64, f64); 6] = [
        (1e-300, 653.230_698_485_339_4, -33.5441095553884),
        (1e-310, 675.113_100_873_779, -34.687_326_965_906_29),
        (1e-320, 696.995_777_050_302, -35.83028172149515),
        (5e-324, 704.230_704_830_803_4, -36.208_108_554_845_66),
        (1e-5, 7.818_524_953_428_664, 0.299_501_307_065_354_9),
        (0.3, -1.989_917_127_567_476, 0.814_908_051_294_298),
    ];

    #[test]
    fn the_density_at_subnormal_totals() {
        // Mean 1, dispersion 20, power 1.99999: λ = 5000 claims of shape
        // 1e-5. Below y ≈ 2e-307 the gamma density's Poisson mean y / θ is
        // subnormal, and at 5e-324 it is 0; it enters through ln y - ln θ.
        let t = Tweedie::new(1.0, 20.0, 1.99999).unwrap();
        for (y, ln_f, excess) in SUBNORMAL {
            let (got, got_excess) = t.ln_pdf_with_claim_excess(y);
            assert!(
                (got - ln_f).abs() < 1e-12 * ln_f.abs().max(1.0),
                "{y:e}: {got} against {ln_f}"
            );
            assert!(
                (got_excess - excess).abs() < 1e-9 * excess.abs().max(1.0),
                "{y:e}: {got_excess} against {excess}"
            );
        }
        // The density is finite and decreasing all the way down: the gamma
        // severities' shape is below 1.
        let mut previous = f64::INFINITY;
        for y in [5e-324, 1e-320, 1e-310, 2.2e-308, 1e-300, 1e-100, 1e-10] {
            let v = t.ln_pdf(y);
            assert!(v.is_finite() && v < previous, "{y:e}: {v}");
            previous = v;
        }
    }

    #[test]
    fn the_density_with_powers_near_1() {
        // Severity shapes 1e7 and 1e13 against 90-digit sums
        // (validation/scripts/tweedie_extremes.py, part 4), within the
        // rounding bound 1e-6 + 1e-12 |ln f|.
        for (phi, p, y, ln_f, excess) in [
            (
                1e-9,
                1.000_000_1,
                0.9999,
                4.442_577_712_674_292,
                -100_000.000_000_439,
            ),
            (
                1e-9,
                1.000_000_1,
                1.0,
                9.442_694_385_185_2,
                5.000_000_003_752_669e-8,
            ),
            (
                1e-9,
                1.000_000_1,
                1.0002,
                -10.556_072_404_672_399,
                199_999.999_998_028,
            ),
            (
                0.5,
                1.000_000_000_000_1,
                0.4,
                -231_620_642_374.352_4,
                -1.000_000_000_000_2,
            ),
            (
                0.5,
                1.000_000_000_000_1,
                1.0,
                13.087_985_140_811_487,
                -1.998_401_444_325_481_5e-13,
            ),
            (
                0.5,
                1.000_000_000_000_1,
                2.5,
                10.614_936_754_332_297,
                2.999_999_999_999_8,
            ),
        ] {
            let t = Tweedie::new(1.0, phi, p).unwrap();
            let (got, got_excess) = t.ln_pdf_with_claim_excess(y);
            assert!(
                (got - ln_f).abs() <= 1e-6 + 1e-12 * ln_f.abs(),
                "{phi} {y}: {got} against {ln_f}"
            );
            assert!(
                (got_excess - excess).abs() <= 1e-6,
                "{phi} {y}: {got_excess} against {excess}"
            );
        }
        // 1e17 and 1e18 claims of shape 1e13: gamma shapes near 1e30, where
        // the last bit of θ moves y / θ by a standard deviation. The value
        // is not determined in double precision (the 90-digit sums give
        // 18.653 and 19.804; a peak located to 1e-12 of n and Laplace's
        // approximation had given 18.6516 and -1621.8), so it is NaN; the
        // moments stay.
        for phi in [1e-17, 1e-18] {
            let t = Tweedie::new(1.0, phi, 1.000_000_000_000_1).unwrap();
            let (v, e) = t.ln_pdf_with_claim_excess(1.0);
            assert!(v.is_nan() && e.is_nan(), "{phi}: {v} {e}");
            assert!((t.variance() / phi - 1.0).abs() < 1e-15);
        }
    }

    /// (dispersion in units of 2⁻¹⁰⁷⁴, power, a perfect power `mid` (k^s for
    /// the power's denominator s, k = 1 to 16), θ / 2⁻¹⁰⁷⁴ for the means just
    /// below, at and just above `mid`, 0 where θ rounds to 0 and is
    /// refused): every case of powers 1.5, 1.25, 1.125 and 1.75 and
    /// dispersions 1 to 8 units whose middle θ is an exact midpoint between
    /// subnormals (rounding to the even neighbour, up or down) or whose
    /// three values differ. From exact rational arithmetic with no
    /// prospicio: θ^s = (φ (p-1))^s μ^(p-1)s against (n + ½)^s, ties to even.
    const SCALE_MIDPOINTS: [(f64, f64, f64, [u64; 3]); 104] = [
        (1.0, 1.5, 1.0, [0, 0, 1]),
        (3.0, 1.5, 1.0, [1, 2, 2]),
        (5.0, 1.5, 1.0, [2, 2, 3]),
        (7.0, 1.5, 1.0, [3, 4, 4]),
        (1.0, 1.5, 9.0, [1, 2, 2]),
        (3.0, 1.5, 9.0, [4, 4, 5]),
        (5.0, 1.5, 9.0, [7, 8, 8]),
        (7.0, 1.5, 9.0, [10, 10, 11]),
        (1.0, 1.5, 25.0, [2, 2, 3]),
        (3.0, 1.5, 25.0, [7, 8, 8]),
        (5.0, 1.5, 25.0, [12, 12, 13]),
        (7.0, 1.5, 25.0, [17, 18, 18]),
        (1.0, 1.5, 49.0, [3, 4, 4]),
        (3.0, 1.5, 49.0, [10, 10, 11]),
        (5.0, 1.5, 49.0, [17, 18, 18]),
        (7.0, 1.5, 49.0, [24, 24, 25]),
        (1.0, 1.5, 81.0, [4, 4, 5]),
        (3.0, 1.5, 81.0, [13, 14, 14]),
        (5.0, 1.5, 81.0, [22, 22, 23]),
        (7.0, 1.5, 81.0, [31, 32, 32]),
        (1.0, 1.5, 121.0, [5, 6, 6]),
        (3.0, 1.5, 121.0, [16, 16, 17]),
        (5.0, 1.5, 121.0, [27, 28, 28]),
        (7.0, 1.5, 121.0, [38, 38, 39]),
        (1.0, 1.5, 169.0, [6, 6, 7]),
        (3.0, 1.5, 169.0, [19, 20, 20]),
        (5.0, 1.5, 169.0, [32, 32, 33]),
        (7.0, 1.5, 169.0, [45, 46, 46]),
        (1.0, 1.5, 225.0, [7, 8, 8]),
        (3.0, 1.5, 225.0, [22, 22, 23]),
        (5.0, 1.5, 225.0, [37, 38, 38]),
        (7.0, 1.5, 225.0, [52, 52, 53]),
        (2.0, 1.25, 1.0, [0, 0, 1]),
        (6.0, 1.25, 1.0, [1, 2, 2]),
        (1.0, 1.25, 16.0, [0, 0, 1]),
        (3.0, 1.25, 16.0, [1, 2, 2]),
        (5.0, 1.25, 16.0, [2, 2, 3]),
        (7.0, 1.25, 16.0, [3, 4, 4]),
        (2.0, 1.25, 81.0, [1, 2, 2]),
        (6.0, 1.25, 81.0, [4, 4, 5]),
        (2.0, 1.25, 625.0, [2, 2, 3]),
        (6.0, 1.25, 625.0, [7, 8, 8]),
        (1.0, 1.25, 1296.0, [1, 2, 2]),
        (3.0, 1.25, 1296.0, [4, 4, 5]),
        (5.0, 1.25, 1296.0, [7, 8, 8]),
        (7.0, 1.25, 1296.0, [10, 10, 11]),
        (2.0, 1.25, 2401.0, [3, 4, 4]),
        (6.0, 1.25, 2401.0, [10, 10, 11]),
        (2.0, 1.25, 6561.0, [4, 4, 5]),
        (6.0, 1.25, 6561.0, [13, 14, 14]),
        (1.0, 1.25, 10000.0, [2, 2, 3]),
        (3.0, 1.25, 10000.0, [7, 8, 8]),
        (5.0, 1.25, 10000.0, [12, 12, 13]),
        (7.0, 1.25, 10000.0, [17, 18, 18]),
        (2.0, 1.25, 14641.0, [5, 6, 6]),
        (6.0, 1.25, 14641.0, [16, 16, 17]),
        (2.0, 1.25, 28561.0, [6, 6, 7]),
        (6.0, 1.25, 28561.0, [19, 20, 20]),
        (1.0, 1.25, 38416.0, [3, 4, 4]),
        (3.0, 1.25, 38416.0, [10, 10, 11]),
        (5.0, 1.25, 38416.0, [17, 18, 18]),
        (7.0, 1.25, 38416.0, [24, 24, 25]),
        (2.0, 1.25, 50625.0, [7, 8, 8]),
        (6.0, 1.25, 50625.0, [22, 22, 23]),
        (4.0, 1.125, 1.0, [0, 0, 1]),
        (2.0, 1.125, 256.0, [0, 0, 1]),
        (6.0, 1.125, 256.0, [1, 2, 2]),
        (4.0, 1.125, 6561.0, [1, 2, 2]),
        (1.0, 1.125, 65536.0, [0, 0, 1]),
        (3.0, 1.125, 65536.0, [1, 2, 2]),
        (5.0, 1.125, 65536.0, [2, 2, 3]),
        (7.0, 1.125, 65536.0, [3, 4, 4]),
        (4.0, 1.125, 390625.0, [2, 2, 3]),
        (2.0, 1.125, 1679616.0, [1, 2, 2]),
        (6.0, 1.125, 1679616.0, [4, 4, 5]),
        (4.0, 1.125, 5764801.0, [3, 4, 4]),
        (4.0, 1.125, 43046721.0, [4, 4, 5]),
        (2.0, 1.125, 100000000.0, [2, 2, 3]),
        (6.0, 1.125, 100000000.0, [7, 8, 8]),
        (4.0, 1.125, 214358881.0, [5, 6, 6]),
        (1.0, 1.125, 429981696.0, [1, 2, 2]),
        (3.0, 1.125, 429981696.0, [4, 4, 5]),
        (5.0, 1.125, 429981696.0, [7, 8, 8]),
        (7.0, 1.125, 429981696.0, [10, 10, 11]),
        (4.0, 1.125, 815730721.0, [6, 6, 7]),
        (2.0, 1.125, 1475789056.0, [3, 4, 4]),
        (6.0, 1.125, 1475789056.0, [10, 10, 11]),
        (4.0, 1.125, 2562890625.0, [7, 8, 8]),
        (2.0, 1.75, 1.0, [1, 2, 2]),
        (6.0, 1.75, 1.0, [4, 4, 5]),
        (2.0, 1.75, 81.0, [40, 40, 41]),
        (6.0, 1.75, 81.0, [121, 122, 122]),
        (2.0, 1.75, 625.0, [187, 188, 188]),
        (6.0, 1.75, 625.0, [562, 562, 563]),
        (2.0, 1.75, 2401.0, [514, 514, 515]),
        (6.0, 1.75, 2401.0, [1543, 1544, 1544]),
        (2.0, 1.75, 6561.0, [1093, 1094, 1094]),
        (6.0, 1.75, 6561.0, [3280, 3280, 3281]),
        (2.0, 1.75, 14641.0, [1996, 1996, 1997]),
        (6.0, 1.75, 14641.0, [5989, 5990, 5990]),
        (2.0, 1.75, 28561.0, [3295, 3296, 3296]),
        (6.0, 1.75, 28561.0, [9886, 9886, 9887]),
        (2.0, 1.75, 50625.0, [5062, 5062, 5063]),
        (6.0, 1.75, 50625.0, [15187, 15188, 15188]),
    ];

    /// (k, k³ rounded to nearest, ties to even): k³ odd with 54 significant
    /// bits, so exactly a midpoint between doubles (Python's float(k**3)).
    const CUBE_TIES: [(f64, f64); 10] = [
        (208065.0, 9007351116674624.0),
        (208067.0, 9007610865436764.0),
        (210001.0, 9261132300630000.0),
        (215003.0, 9938791030805028.0),
        (230001.0, 1.216715870069e+16),
        (240007.0, 1.3825209635280344e+16),
        (250001.0, 1.562518750075e+16),
        (262141.0, 1.801378004126922e+16),
        (262143.0, 1.8014192351838208e+16),
        (233333.0, 1.2703649259337036e+16),
    ];

    #[test]
    fn a_scale_near_the_subnormal_midpoints_rounds_once() {
        let u = f64::from_bits(1);
        for (phi_units, p, mid, want) in SCALE_MIDPOINTS {
            let phi = phi_units * u;
            for (mean, units) in [mid.next_down(), mid, mid.next_up()].into_iter().zip(want) {
                let got = Tweedie::new(mean, phi, p).map(|t| t.severity().scale().to_bits());
                if units == 0 {
                    assert!(got.is_err(), "({mean}, {phi_units} u, {p}): {got:?}");
                } else {
                    assert_eq!(got.ok(), Some(units), "({mean}, {phi_units} u, {p})");
                }
            }
        }
        // The ordinary path is unchanged, and so is a normal result formed
        // with its exponent apart.
        let t = Tweedie::new(3.0, 2.0, 1.4).unwrap();
        assert_eq!(
            t.severity().scale(),
            2.0 * 0.399_999_999_999_999_9 * 3f64.powf(0.399_999_999_999_999_9)
        );
        let t = Tweedie::new(1e300, 5e-324, 1.5).unwrap();
        assert!((t.severity().scale() / 2.470_328_229_206_232_7e-174 - 1.0).abs() < 1e-15);
    }

    /// Held out from the implementation: (scale or variance, mean bits,
    /// dispersion bits, power, the correctly rounded value's bits), from
    /// 100-digit mpmath with exact rational arithmetic within 1e-60 of a
    /// midpoint (a seeded draw of means 2⁻⁹⁰⁰ to 2¹⁰⁰⁰, subnormal and tiny
    /// dispersions and powers 1 + r/64, kept where the plain formula's
    /// factors or result are not normal).
    const HELD_OUT: [(bool, u64, u64, f64, u64); 90] = [
        (
            true,
            0x75bc30c46413a569,
            0xa8f79,
            1.515625,
            0x19b3c02ac77cb0b2,
        ),
        (
            true,
            0x43a04a4d67f7be43,
            0xe37e84e9428bd,
            1.5,
            0x1d44a1605021e9a,
        ),
        (
            true,
            0x45d12b4449e31c1b,
            0x1cb38,
            1.515625,
            0xd53d2a50d31570,
        ),
        (true, 0x5a8ed88edfc85528, 0x550f8, 1.25, 0x47dcc6ddac678a1),
        (
            true,
            0x4778616aa502e8e3,
            0x18c59,
            1.515625,
            0x1ad1ba140052a0f,
        ),
        (true, 0x4bf6fe195e81bbcd, 0x5aa76, 1.5, 0x3eb2b0b1710f27a),
        (
            true,
            0x433467db64faed85,
            0x3e365,
            1.734375,
            0x4f19f24e575fc2,
        ),
        (true, 0x6e87c5b63a9e4176, 0x73848, 1.5, 0x1538e430d66bd960),
        (
            true,
            0x69debfc9fd108bb2,
            0xdb92b,
            1.734375,
            0x1cd0a3abd8d08973,
        ),
        (true, 0x7865e446b2761e3a, 0x582be, 1.75, 0x2848df2a31e0ab90),
        (true, 0x280feb9c63b91419, 0x14751, 1.015625, 0x15),
        (true, 0x5134d33916fbab1b, 0x1fae6, 1.015625, 0x9e06),
        (
            true,
            0x684425268ff232fa,
            0x2635a,
            1.984375,
            0x2596598109da446f,
        ),
        (
            true,
            0x3076889107bb35ca,
            0xac403146959df0,
            1.078125,
            0x6fdfe7254b,
        ),
        (
            true,
            0x18e9ba8287ed0f59,
            0x2060d3b8332a632,
            1.078125,
            0x80e7903a,
        ),
        (true, 0x2ff102632f949b20, 0x5bb29, 1.015625, 0x16f),
        (true, 0x46865ce896691ec6, 0x162501, 1.078125, 0x20b5d18),
        (true, 0x5824fef7c4cbe840, 0xcb275, 1.5, 0xa1491d6332f0fcd),
        (true, 0x4d175383c0bc350c, 0x3c061, 1.75, 0x7c51df404a9eb12),
        (
            true,
            0x6b7eb7b45c11180a,
            0x2457baae56f8,
            1.75,
            0x20463a58dc3c3c8d,
        ),
        (
            true,
            0x54762697f8f797fe,
            0x245c4,
            1.984375,
            0x12169ab3bdc7186e,
        ),
        (
            true,
            0x79b1f86a845fc3da,
            0x8c135,
            1.984375,
            0x36dc89848fb7d656,
        ),
        (true, 0x2a03a9fcf060a829, 0x175ba4588, 1.078125, 0x3),
        (
            true,
            0x560b36dc196f8be0,
            0xc9338,
            1.984375,
            0x13cd362b30ab9d3c,
        ),
        (true, 0x5991507c8cd0c478, 0xdac0f, 1.5, 0xacc71f9051629b1),
        (true, 0x5114f8a5d4ce7058, 0x3145e, 1.078125, 0xa6bbb2cb2),
        (
            true,
            0x62b6685136f41532,
            0x1f1290c0387,
            1.75,
            0x196e0060f007c2ad,
        ),
        (true, 0x5cfc18ce4331d1ed, 0x4c7d7, 1.5, 0xc695725c02b99a3),
        (true, 0x48aa8a801044c726, 0x836ba, 1.75, 0x4856a838b539c55),
        (true, 0x5df9a0cb5cd66de3, 0xbbbb6, 1.75, 0x14890f005abfccc4),
        (true, 0x569d97753fdd428e, 0x2c254, 1.078125, 0x465c19ee263),
        (
            true,
            0x52b3ecba0d1ab3f6,
            0xc5d2,
            1.515625,
            0x766fe3c48adc24b,
        ),
        (
            true,
            0x7934d4dc0677e373,
            0xfb62a,
            1.078125,
            0x24d9bb47eebefdb,
        ),
        (true, 0xb939973cb23fc6e, 0xb504688ce, 1.015625, 0x15455),
        (
            true,
            0x46ca509d56f47191,
            0xb1604,
            1.328125,
            0x2d1fc2f57f07a3,
        ),
        (true, 0x406da40895d2e7ac, 0x1e6b1, 1.734375, 0x4d74d3),
        (
            true,
            0x7926b14440c60f5a,
            0x174d1,
            1.984375,
            0x362a5622515f317a,
        ),
        (true, 0x4d1d731a8301ae83, 0x34a9b, 1.75, 0x7c6111d35db5d30),
        (true, 0x9d6c86440df50dc, 0xbabd5, 1.015625, 0x1),
        (
            true,
            0x4ae44a454381b625,
            0xa6cf2,
            1.734375,
            0x60a102db988667c,
        ),
        (true, 0x6f69f4218d8cde48, 0x26cf7, 1.5, 0x159179d8d255cc95),
        (true, 0x45ca74bba89d477b, 0x8b6ad, 1.328125, 0x13487d2d68734),
        (true, 0x6f90c2e13afc9f2a, 0xd9819, 1.25, 0x9d3731ffff223b8),
        (true, 0x6a1d9215e316f279, 0x5861f, 1.015625, 0x80f5e2),
        (true, 0x6873139861375fd0, 0xb647e, 1.015625, 0xc75359),
        (true, 0x335f92c699fe734c, 0xe5554, 1.078125, 0x1),
        (true, 0x43a60562d480fd5f, 0xb5b5f, 1.25, 0x14b00de0f),
        (true, 0x5451d9b78f027cad, 0xadd66, 1.5, 0x826f3ad33caf95a),
        (
            true,
            0x65b205146615fc84,
            0x6c2ad,
            1.984375,
            0x232618a87c9e10d1,
        ),
        (true, 0x4197d45f8aa51026, 0xf3023, 1.25, 0x17ba6e7),
        (
            true,
            0x635384fe62f8af36,
            0xf5777,
            1.515625,
            0x103f75ac1bba94a4,
        ),
        (
            true,
            0x72a4a3e0574b78dc,
            0xe782afea,
            1.5,
            0x18173dcb90f24866,
        ),
        (
            true,
            0x5d800b2bce3c86a4,
            0x525ed,
            1.734375,
            0x13a37074a5df5ff3,
        ),
        (
            true,
            0x77b5aa8f89273e26,
            0x2ba3e,
            1.734375,
            0x26d4e808f97add6d,
        ),
        (true, 0x5a5d2154258bce16, 0xf117a, 1.75, 0x11d90cca668c45cf),
        (
            true,
            0x702acd4a0b834ad4,
            0x982f,
            1.515625,
            0x1692b25051cbed03,
        ),
        (true, 0x5fd3f4b2601a7a0e, 0x5ab27, 1.25, 0x5d0f18f7d274839),
        (
            true,
            0x3eb85441d026c390,
            0x8451b94131e2d0,
            1.734375,
            0x19358aa9f173,
        ),
        (
            true,
            0x7531d86f975d4dd8,
            0xa8928,
            1.984375,
            0x327298edaa649ce1,
        ),
        (true, 0x57567bc508e8ff50, 0xf8f2e, 1.75, 0xf954cba1bbcfabe),
        (
            false,
            0x47e0e209bf04fc0,
            0x7c9ad04b1b855328,
            1.734375,
            0x1582588a180400a9,
        ),
        (
            false,
            0xb17b43d0a0b7786,
            0x731cf8e20bbedf95,
            1.984375,
            0xa42630fcf2a5f50,
        ),
        (
            false,
            0x8bb382df9204280,
            0x57feca4b4a4e3dc2,
            1.25,
            0x12fde93bb216acbe,
        ),
        (
            false,
            0x11df85c70e06d672,
            0x5368489e671b04b6,
            1.515625,
            0xd977b21158afbb4,
        ),
        (
            false,
            0x9b83edb9664d83e,
            0x58e50a7d4e88ab34,
            1.515625,
            0x6bac003dd1c19d4,
        ),
        (
            false,
            0x702df871ffdb4bfc,
            0xd533366f0d9c9a2,
            1.328125,
            0x4d65db7bc009cd44,
        ),
        (
            false,
            0x783b0080cedca69b,
            0xa9f7fd4474f8acc,
            1.515625,
            0x5ff22d49d7d1df51,
        ),
        (
            false,
            0x75d371f7b3c72d8a,
            0xcc54cacd6fe2643,
            1.75,
            0x6b152fd3b8644780,
        ),
        (
            false,
            0x6de662b255188ca4,
            0xb546e1fdaa3dc7,
            1.25,
            0x3a2b3978c9146ce4,
        ),
        (
            false,
            0x8e88832d11e9c25,
            0x5fb6c109470830fe,
            1.328125,
            0x16a303148276dc41,
        ),
        (
            false,
            0x773847433a759fd8,
            0x55d8eef,
            1.328125,
            0x47e37f4ea4001bd7,
        ),
        (
            false,
            0x1390c2ee30697a7f,
            0x5ba86a232657b308,
            1.515625,
            0x18688c802b03d2dc,
        ),
        (
            false,
            0x73634b47c5c2951b,
            0x1e2ebdc184874de,
            1.5,
            0x4f11b792ad2b0f3f,
        ),
        (
            false,
            0x8b9db278449bc3c,
            0x70ca3398db836e45,
            1.984375,
            0x33dd1788ea21626,
        ),
        (
            false,
            0x7dfbaba97ff8f1ae,
            0xb5ccc30976f720c,
            1.5,
            0x68705fa24b8dacba,
        ),
        (
            false,
            0x71bde86b8456637e,
            0x1917ccebc70c904,
            1.75,
            0x58ba20e1fa2e2810,
        ),
        (
            false,
            0x784bd098beed4fa2,
            0xb36d960b4d85568,
            1.984375,
            0x7b10366bc0b8d9f0,
        ),
        (
            false,
            0x103f49178f7343ce,
            0x55c2e26179eb8a1a,
            1.328125,
            0x166c9225ce370ec1,
        ),
        (
            false,
            0x7392ce0703885435,
            0x9ba78fbced37316,
            1.984375,
            0x7033764aac3efeb4,
        ),
        (
            false,
            0x6c2c662c5147a3f8,
            0x1b857c5232ef9ca,
            1.734375,
            0x4e72f385bd1f1e58,
        ),
        (
            false,
            0x96de690ff1ec7d0,
            0x675a8b8f28897a6a,
            1.5,
            0x1597f9eb59ec2bdb,
        ),
        (
            false,
            0x9b7b19bcf5b9739,
            0x66a54ac9df91b478,
            1.734375,
            0x89f1055deb4c8a7,
        ),
        (
            false,
            0x77035f87ccaeafae,
            0x4fd7f0a697a4b2b,
            1.75,
            0x65615536d34c9b4f,
        ),
        (
            false,
            0x751fc7ed0b3353dc,
            0x52eda1fb4ac8c94,
            1.984375,
            0x6eb8c625d3361c52,
        ),
        (
            false,
            0x142de02734bfbcca,
            0x598f4abf5f8580a4,
            1.5,
            0x17ec3a6aa549c7fb,
        ),
        (
            false,
            0x7de8b266e228322e,
            0xb99757723082c7f,
            1.75,
            0x78102dcef30121ab,
        ),
        (
            false,
            0x5d700c9bf8abd3a,
            0x741e39b2adee3dc4,
            1.25,
            0x2b80d2bef53ff495,
        ),
        (
            false,
            0x79bc6db5f1c16a11,
            0xb75ae6cdc5d7fb3,
            1.328125,
            0x583a7cdfae7752b0,
        ),
        (
            false,
            0x64eac00f8c0bd9e,
            0x7d4badfd306442c0,
            1.25,
            0x35428ff8461b50e7,
        ),
        (
            false,
            0x79f1533cdb452b40,
            0x44eaf75d1adad06,
            1.25,
            0x4cd0f27b78f4f7e4,
        ),
    ];

    #[test]
    fn products_far_from_their_estimate_round_to_the_exact_nearest() {
        // p - 1 = 33/64: the computed value lies more than one midpoint
        // from the exact one, so comparing only its own cell's midpoint
        // gave ...fe6 against ...fe7.
        let t = Tweedie::new(
            f64::from_bits(0x4938_4f03_e93f_f9f5),
            f64::from_bits(9),
            1.515_625,
        )
        .unwrap();
        assert_eq!(t.severity().scale().to_bits(), 0x01bc_999d_82c4_1fe7);
        for (scale, mean, phi, p, want) in HELD_OUT {
            let (mean, phi) = (f64::from_bits(mean), f64::from_bits(phi));
            let t = Tweedie::new(mean, phi, p).unwrap();
            let got = if scale {
                t.severity().scale()
            } else {
                t.variance()
            };
            assert_eq!(
                got.to_bits(),
                want,
                "({mean:e}, {phi:e}, {p}) {}",
                if scale { "scale" } else { "variance" }
            );
            // The exact walk from starting points up to six doubles away on
            // either side, across several midpoints.
            let factors: &[(f64, f64)] = if scale {
                &[(mean, p - 1.0), (phi, 1.0), (p - 1.0, 1.0)]
            } else {
                &[(mean, p), (phi, 1.0)]
            };
            let product = ScaledProduct::of(factors);
            let want = f64::from_bits(want);
            let (mut below, mut above) = (want, want);
            for _ in 0..6 {
                below = below.next_down();
                above = above.next_up();
                assert_eq!(product.nearest_from(below), Some(want));
                assert_eq!(product.nearest_from(above), Some(want));
            }
        }
        // Ties: the walk from either side settles on the even neighbour.
        let u = f64::from_bits(1);
        for (phi_units, p, mid, want) in SCALE_MIDPOINTS {
            let mean = mid;
            let product =
                ScaledProduct::of(&[(mean, p - 1.0), (phi_units * u, 1.0), (p - 1.0, 1.0)]);
            let want = want[1] as f64 * u;
            for k in 1..4 {
                let start_below = f64::from_bits(want.to_bits().saturating_sub(k));
                let start_above = f64::from_bits(want.to_bits() + k);
                assert_eq!(
                    product.nearest_from(start_below),
                    Some(want),
                    "{phi_units} {p} {mid}"
                );
                assert_eq!(
                    product.nearest_from(start_above),
                    Some(want),
                    "{phi_units} {p} {mid}"
                );
            }
        }
        for (k, want) in CUBE_TIES {
            let product = ScaledProduct::of(&[(k * k, 1.5)]);
            assert_eq!(
                product.nearest_from(want.next_down().next_down()),
                Some(want)
            );
            assert_eq!(
                product.nearest_from(want.next_up().next_up().next_up()),
                Some(want)
            );
        }
    }

    #[test]
    fn the_scaled_product_rounds_exact_normal_midpoints_to_even() {
        // (k²)^1.5 = k³ with 54 significant bits: an exact midpoint between
        // doubles, which ln_1p and expm1 alone leave on either side.
        for (k, want) in CUBE_TIES {
            assert_eq!(ScaledProduct::of(&[(k * k, 1.5)]).to_f64(), want, "{k}");
            // And with the exponent moved far out and back.
            let got =
                ScaledProduct::of(&[(k * k, 1.5), (2f64.powi(-600), 1.0), (2f64.powi(600), 1.0)])
                    .to_f64();
            assert_eq!(got, want, "{k}");
        }
        // A power with no small denominator: irrational, decided by the
        // double-double value.
        let x = ScaledProduct::of(&[(3.0, 1.0 + f64::EPSILON)]).to_f64();
        assert!((x / 3f64.powf(1.0 + f64::EPSILON) - 1.0).abs() <= f64::EPSILON);
    }

    #[test]
    fn the_dispersion_score_with_a_subnormal_scale() {
        // Power 1 + 2⁻⁵², mean and dispersion 2⁻¹⁰²² and 1e-300: θ is
        // subnormal (2⁻¹⁰⁷⁴ and about 2.2e-316), rounded by 1.6e-13 and
        // 2e-8 relative, and y / θ near 4.5e15 moved by 707 and 4e7, which
        // the score had taken whole (-707 against 1.396, 37,233,230.5
        // against 691.78). 90-digit sums at the exact parameters
        // (validation/scripts/tweedie_extremes.py, part 5).
        let p = 1.0f64.next_up();
        let tiny = f64::MIN_POSITIVE;
        for (mu, phi, y, ln_f, score) in SUBNORMAL_SCALE_SCORES {
            let t = Tweedie::new(mu, phi, p).unwrap();
            let (v, s) = t.ln_pdf_with_dispersion_score(y);
            assert!(
                (v - ln_f).abs() <= 1e-14 * ln_f.abs(),
                "({mu}, {phi}) at {y}: {v} against {ln_f}"
            );
            assert!(
                (s - score).abs() <= 1e-13 * (1.0 + score.abs()),
                "({mu}, {phi}) at {y}: {s} against {score}"
            );
        }
        assert!(Tweedie::new(tiny, tiny, p).unwrap().severity().scale() == f64::from_bits(1));
    }

    /// (mean, dispersion, y, ln f, score) at power 1 + 2⁻⁵².
    const SUBNORMAL_SCALE_SCORES: [(f64, f64, f64, f64, f64); 9] = [
        (
            f64::MIN_POSITIVE,
            f64::MIN_POSITIVE,
            2.225_073_858_506_851_6e-308,
            724.499_306_693_618_2,
            1.396_418_532_208_612_3,
        ),
        (
            f64::MIN_POSITIVE,
            f64::MIN_POSITIVE,
            2.225_073_858_506_851e-308,
            724.499_306_693_618_2,
            0.396_418_532_208_455,
        ),
        (
            f64::MIN_POSITIVE,
            f64::MIN_POSITIVE,
            2.225_073_858_506_852e-308,
            724.499_306_693_618_2,
            2.396_418_532_208_769_6,
        ),
        (
            f64::MIN_POSITIVE,
            f64::MIN_POSITIVE,
            f64::MIN_POSITIVE,
            724.499_306_693_562_1,
            709.396_418_532_32,
        ),
        (
            1e-300,
            1e-300,
            1e-300,
            706.878_416_059_514_5,
            691.775_527_898_266_8,
        ),
        (
            1e-300,
            1e-300,
            9.999_999_999_999_999e-301,
            706.878_416_059_514_6,
            691.028_917_003_464_2,
        ),
        (
            1e-300,
            1e-300,
            1.000_000_000_000_000_2e-300,
            706.878_416_059_514_4,
            692.522_138_793_069_5,
        ),
        (
            1e-300,
            1e-300,
            2e-300,
            705.838_695_288_621_6,
            1_382.551_055_796_533_5,
        ),
        (
            1e-300,
            1.000_000_000_000_000_2e-300,
            1e-300,
            706.878_416_059_514_6,
            691.028_917_003_464_2,
        ),
    ];

    #[test]
    fn the_dispersion_score_matches_90_digit_sums() {
        // validation/scripts/tweedie_extremes.py, part 5: the posterior mean
        // of (λ - n) + (y / θ - nα) at the parameters derived exactly from
        // the doubles (mean, dispersion, power, y, score). Near power 1 + 2⁻⁵²
        // (α = 4.5e15) one count carries the posterior and the score moves by
        // 2.86 per unit in the last place of y: a score formed as
        // y / θ - αλ - (1 + α) (E[N | y] - λ) gave 4 at y = 3.5.
        let p52 = 1.0 + f64::EPSILON;
        let cases: [(f64, f64, f64, f64, f64, f64); 18] = [
            (1.0, 0.7, p52, 3.5, 2.857_142_857_142_857_6, 1e-14),
            (
                1.0,
                0.7,
                p52,
                3.499_999_999_999_999_6,
                3.172_065_784_643_305_3e-16,
                1e-14,
            ),
            (
                1.0,
                0.7,
                p52,
                3.500_000_000_000_000_4,
                5.714_285_714_285_715,
                1e-14,
            ),
            (1.0, 0.7, p52, 0.7, 1.428_571_428_571_429, 1e-14),
            (1.0, 0.7, p52, 2.8, 1.428_571_428_571_429, 1e-14),
            (1.0, 0.7, p52, 4.2, 4.285_714_285_714_286, 1e-14),
            (1.0, 0.7, p52, 7.0, 4.285_714_285_714_286, 1e-14),
            (
                1.0,
                0.7,
                1.0 + 2f64.powi(-40),
                3.5,
                1.428_920_200_894_156_5,
                1e-14,
            ),
            (
                2.5,
                0.3,
                1.000_000_000_001,
                3.0,
                -0.829_203_943_958_679_6,
                1e-14,
            ),
            (
                2.5,
                0.3,
                1.000_000_000_001,
                1.2,
                4.668_170_405_839_09,
                1e-14,
            ),
            (1.0, 1e-9, 1.000_000_1, 0.9999, 4.500_166_674_932_725, 1e-7),
            (1.0, 1e-9, 1.000_000_1, 1.0, -0.500_000_000_083_333_3, 1e-7),
            (1.0, 1e-9, 1.000_000_1, 1.0002, 19.498_666_799_762_966, 1e-7),
            (
                1.0,
                0.5,
                1.000_000_000_000_1,
                1.0,
                2.000_000_000_000_2,
                1e-14,
            ),
            (
                1.0,
                0.5,
                1.000_000_000_000_1,
                2.5,
                2.000_000_000_000_2,
                1e-14,
            ),
            (1.0, 2.0, 1.5, 0.3, -0.986_041_760_907_588, 1e-14),
            (1.0, 2.0, 1.5, 1.0, -0.866_254_853_444_623_5, 1e-14),
            (1.0, 2.0, 1.5, 4.0, 0.367_810_930_562_561_66, 1e-14),
        ];
        for (mu, phi, p, y, want, tol) in cases {
            let t = Tweedie::new(mu, phi, p).unwrap();
            let (ln_f, score) = t.ln_pdf_with_dispersion_score(y);
            assert_eq!(ln_f, t.ln_pdf(y));
            assert!(
                (score - want).abs() <= tol * (1.0 + want.abs()),
                "({mu}, {phi}, {p}) at {y}: {score} against {want}"
            );
        }
        // y = 0: d(-λ) / d ln φ = λ.
        let t = Tweedie::new(1.0, 0.7, p52).unwrap();
        assert_eq!(
            t.ln_pdf_with_dispersion_score(0.0),
            (-t.lambda(), t.lambda())
        );
        // Undetermined densities give a NaN score.
        let t = Tweedie::new(1.0, 1e-18, 1.000_000_000_000_1).unwrap();
        assert!(t.ln_pdf_with_dispersion_score(1.0).1.is_nan());
    }

    #[test]
    fn the_density_with_severity_shapes_near_1e9() {
        // Mean 1, dispersion 0.00090909091, power 1 + 1e-9: λ ≈ 1100 claims
        // of shape 1e9 and width 1e-3 claims, so neighbouring counts'
        // terms differ by thousands in log; the term at the count rounded
        // from the real peak was far below the largest, and the sum
        // overflowed to +inf. Reference: tweedie_density_edges.py, part 2.
        // Rust rounds α to a double (1e-16 relative), which moves nα ≈ 1e12
        // by 1e-4 and the log density by up to 5e-8.
        let t = Tweedie::new(1.0, 0.000_909_090_910_000_000_1, 1.000_000_001).unwrap();
        for (y, ln_f, excess) in [
            (1.004, -72_437.751_054_187_23, 4.000_000_000_000_081),
            (1.005, -113045.45388397483, 6.000_000_000_000_08),
            (
                1.005_009_090_909_091,
                -108567.86251081256,
                6.000_000_000_000_081,
            ),
            (1.006, -72_276.301_118_948_67, 7.000_000_000_000_081),
        ] {
            let (got, got_excess) = t.ln_pdf_with_claim_excess(y);
            assert!((got - ln_f).abs() < 1e-7, "{y}: {got} against {ln_f}");
            assert!(
                (got_excess - excess).abs() < 1e-9,
                "{y}: {got_excess} against {excess}"
            );
        }
    }
}

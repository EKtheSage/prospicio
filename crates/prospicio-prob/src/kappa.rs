//! Hosking's four-parameter kappa distribution.

use prospicio_core::{Error, Result};
use prospicio_math::integrate::gauss_legendre;
use prospicio_math::special::{digamma, ln_gamma, trigamma};

use crate::distribution::{Distribution, check_probability};
use crate::kumaraswamy::ln_one_minus_exp;
use crate::severity::{Severity, adaptive, survival_moment};

/// Hosking's four-parameter kappa distribution (Hosking 1994, "The
/// four-parameter kappa distribution", IBM Journal of Research and
/// Development 38(3), 251 to 258) with location `xi`, scale `alpha` and
/// shapes `k` and `h`. With `z = (x - xi) / alpha`,
///
/// ```text
/// F(x) = (1 - h (1 - k z)^(1/k))^(1/h),    x(F) = xi + alpha (1 - ((1 - F^h) / h)^k) / k,
/// ```
///
/// where `(1 - k z)^(1/k)` is `exp(-z)` at `k = 0` and `(1 - h w)^(1/h)` is
/// `exp(-w)` at `h = 0`. At `h = 1` it is the generalised Pareto
/// distribution (the exponential at `k = 0`), at `h = 0` the generalised
/// extreme value distribution (the Gumbel at `k = 0`) and at `h = -1` the
/// generalised logistic (the logistic at `k = 0`), each with the same `xi`,
/// `alpha` and `k`. Hosking's `k` has the sign opposite to the shape `ξ` of
/// the extreme value literature and of [`Gpd`](crate::evt::Gpd): a negative
/// `k` is a heavy upper tail, with tail index `-1 / k`. With `h < 0`,
/// `k < 0` and a lower end at zero it is Mielke's kappa distribution, the
/// Dagum distribution.
///
/// The support runs from [`lower_bound`](Self::lower_bound) to
/// [`upper_bound`](Self::upper_bound): below, `xi + alpha (1 - h^-k) / k`
/// for `h > 0` (`xi + alpha ln h` at `k = 0`), `xi + alpha / k` for
/// `h <= 0` with `k < 0`, and unbounded otherwise; above, `xi + alpha / k`
/// for `k > 0` and unbounded otherwise.
///
/// # The range the tests cover
///
/// The distribution function, the quantile, the density and the moments are
/// tested for shapes `k` and `h` that are zero or between `1e-300` and 50 in
/// size, a scale from `1e-300` to `1e300` and a location from `-1e300` to
/// `1e300`. Outside that range no test shows the accuracy, and every
/// function of the distribution returns NaN
/// ([`is_covered`](Self::is_covered) tells).
///
/// Inside it, against mpmath at every pairing of shapes of zero, `1e-300`,
/// `1e-12`, `1e-4`, 0.2 or 0.3 and 50 in size and of both signs, and at the
/// ends of the range of the scale and of the location
/// (`validation/reference/kappa_mpmath.csv`):
///
/// - the distribution function, the survival function, the log density and
///   the quantile, from a probability of `1e-300` on either side, agree to
///   `1e-13` beside what the rounding of their argument moves them by (a
///   value far in a tail, the exponential of a large number, is right to
///   that many units in the last place). Near the lower end of a positive
///   `h` the distribution function is `(1 - e^l)^(1/h)` with
///   `l = ln h + ln w`, and the two logarithms cancel: their own rounding
///   moves `ln F` by up to `2^-51 (|ln h| + |ln w|) e^l / ((1 - e^l) h)`,
///   whatever the argument's does. The rows allow for it, and the last of
///   them lie where it is large: a value of `1e-300` at `k = 50` and
///   `h = 0.033` is `2.1e-4` off, under a bound of `1e-3`;
/// - the mean and the standard deviation agree to `1e-12`, and the
///   skewness and the excess kurtosis to `1e-10` of the larger of the
///   statistic and 1, also at the shapes where their routes change.
///
/// # The severity methods
///
/// Where it is a severity ([`is_severity`](Self::is_severity): a finite
/// lower end and no shape above 1), the limited expected value, the
/// expected excess and the layer moments are quadratures of the standard
/// distribution (location 0, scale 1), of its distribution function below
/// its median and of its survival function above it, scaled. The unit
/// tests of the module show:
///
/// - at every shape of zero and of `1e-300` to 1 in size, the limited
///   value and the expected excess sum to the mean to `1e-10` of the two
///   integrals from the `1e-6` quantile to that of `1 - 1e-9`, and to
///   `1e-11` of the larger of the mean and one scale from 10 to `1e15`
///   scales above the median, where the expected excess is not NaN as
///   below (it is at `k = -0.05` from `1e15` scales); and to `1e-9` of
///   the two integrals at `k` from -0.05 to -0.9 under `h` from -4 to
///   -50, where the distribution function leaves the lower end in a power
///   below 1;
/// - at `h = 1` the limited value agrees with the generalised Pareto's
///   closed form to `1e-12` at limits of 1000 to `1e15` scales, for `k`
///   from -1.5 to 0 (without a mean too), and with the expected excess and
///   three layer moments to `1e-7` from the `1e-6` quantile to that of
///   `1 - 1e-9`, for `k` from -0.7 to 1;
/// - at `h = 1` the expected excess and the second and third moments of a
///   layer without a limit agree with the closed forms to `1e-11`
///   (`4e-13` at worst) for `1 + j k` from 0.05 to 0.9, `j` the order of
///   the moment, from the lower end to `1e6` scales; and from a retention
///   or an attachment far up the tail, down to the survival probabilities
///   named below, they agree with the closed forms and with mpmath at `h`
///   of 0.5 and -1 to `1e-11` (`2.8e-13` at worst);
/// - from a retention or an attachment at which the distribution function
///   is zero in floats, 38 to a million scales below the losses, the
///   expected excess and the unlimited layer moments are the moments
///   about that point to `1e-13` (six pairs of shapes);
/// - the three moments of a layer below the median, across it and above it
///   agree to `1e-11` with those of the unlimited layers from its two
///   ends (five pairs of shapes);
/// - under a scale of `1e-300` to `1e300` and limits of `1e-200` to
///   `1e200` and attachments of 0 to `1e10` that are not tied to the scale
///   (the exponential, and `k = -0.5`, at `h = 1`, against closed forms),
///   and under a location of `1e300` in size with a scale of `1e300`, each
///   value is right to `1e-9`, or NaN as below.
///
/// They return NaN where the quadrature does not give the value to that
/// accuracy. With `S` the survival function of the standard distribution
/// and `j` the order of the moment, that is where
///
/// - `(x - xi) / alpha` is not finite for a finite limit, retention or
///   attachment `x`, or `limit / alpha` is not a normal number for a
///   finite limit (a limit of `1e10` under a scale of `1e-300`, or of
///   `1e-10` under `1e300`);
/// - a limit, or the top of a layer, lies where the survival function is
///   below the smallest normal number and the tail is heavy for the
///   moment: `j k < -0.9` (a second layer moment under `k = -0.6` from a
///   limit of `1e185` scales), or, for a layer that attaches at `a` up
///   the tail, `(1 + j k) ln(S(a) / 5e-324) < ln 1e12` (a second moment
///   under `k = -0.45` from the point where `S` is `1e-250`). The
///   quadrature stops where the survival function is zero, and what lies
///   beyond, about `(5e-324 / S(a))^(1 + j k)` of the layer, is not small;
/// - a moment without a limit (the expected excess, the tail value at
///   risk, a layer with an infinite limit) is of an order close to the
///   last that exists, or starts far up the tail:
///   `(1 + j k) ln(S(s) / max(1e-250 S(s), 2.2e-308)) < ln 1e12`, with `s`
///   the retention or the attachment, or the median when that is above
///   it. From the bulk that is `j k < -0.952`: the expected excess for
///   `k` between -1 and -0.952, the second moment between -0.5 and
///   -0.476, the third between -1/3 and -0.317; at `k = -0.95` the
///   expected excess has a value up to the retention where `S` is
///   `2e-68`. The crate's quadrature of an infinite range stops where the
///   survival function has fallen to the larger of `1e-250` of its start
///   and `2.2e-308`, and carries the integrand on as a power law; what it
///   carries on was lost for some arguments (a second moment 56% low at
///   `k = -0.4995` and `h = 0.5`) and infinite for a moment that exists
///   where `1 + j k` is about `1e-7` and below. At or below the lower
///   end the expected excess is the mean less the retention, in closed
///   form;
/// - a moment without a limit starts where the survival function is below
///   `1e-260`, or a layer with a limit attaches where it is not a normal
///   number: there the value is zero where the moment of the excess up to
///   the end of the support, `alpha^j S(a) (1 - k a)^j j! / Π (1 + i k)`,
///   is below the smallest positive float, and NaN otherwise (the
///   exponential's expected excess from 599 to 745 scales, where it lies
///   between `1e-260` and `1e-324` of a scale);
/// - a limit lies more than `1e290` scales above the median under a tail
///   that has not underflowed there (`k` of about -0.9 and beyond);
/// - the moment of a layer with a limit, or the power `j` of the distance
///   from an attachment below the median up to it, leaves the floats'
///   range.
///
/// What integrates the survival function with the crate's shared
/// quadrature, and not with these methods, splits its range at the points
/// of `breaks()` (where the distribution function leaves zero in floats,
/// and the median): the fourth moment and the excess kurtosis of policy
/// limits over a kappa distribution, and the third and fourth moments of
/// a truncation of one. In the unit test (a loss 10,000 scales above its
/// lower end, from zero and from 990,000, and an ordinary one) they agree
/// with mpmath to `1e-12`. A heavy tail is not covered there: with `4k < -0.9`
/// and a limit at which the survival function has underflowed, the
/// limited fourth moment behind policy limits is low (`7e-8` at
/// `k = -0.245` under a limit of `1e81` scales, 16% at `k = -0.2499`
/// under `1e100` and 51% under `1e200`), and it is infinite where the cube
/// of the limit leaves the floats' range (`k = -0.5` under a limit of
/// `1e150` scales). The generalised Pareto with the same tail is low by
/// the same amounts: it is a limit of the shared quadrature, not of this
/// family.
///
/// An end of the support other than `xi` is a rounded number, and within a
/// few units in the last place of it nothing is claimed. Above the
/// `1 - 1e-9` quantile of a distribution with a finite upper end (`k > 0`)
/// the expected excess and the layers carry the rounding of `1 - k z`, up
/// to about a tenth of what one unit in the last place of the argument
/// moves them by: `1.7e-5` of a layer without a limit from `4e-10` below
/// an upper end of 1400 (`k = 1`), where the survival function is `1e-12`.
/// With a lower end
/// that the parameters put at zero (Mielke's case) the difference `x - xi`
/// cancels near it, and the distribution function at `x` is right to about
/// `2^-52 xi / x`.
///
/// ```
/// use prospicio_prob::{Distribution, Kappa};
///
/// // h = 1 and k = 0: the exponential distribution from 2 with mean 3.
/// let d = Kappa::new(2.0, 3.0, 0.0, 1.0).unwrap();
/// assert!((d.cdf(5.0) - (1.0 - (-1.0f64).exp())).abs() < 1e-13);
/// assert!((d.mean() - 5.0).abs() < 1e-13);
/// assert_eq!(d.lower_bound(), 2.0);
/// // h = 0 and k = 0: the Gumbel distribution, on the whole line.
/// let g = Kappa::new(0.0, 1.0, 0.0, 0.0).unwrap();
/// assert!((g.cdf(0.0) - (-1.0f64).exp()).abs() < 1e-13);
/// assert_eq!(g.lower_bound(), f64::NEG_INFINITY);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Kappa {
    xi: f64,
    alpha: f64,
    k: f64,
    h: f64,
}

/// The smallest size of a shape that is not zero, and of the scale, that
/// the tests cover.
const SMALLEST: f64 = 1e-300;

/// The largest size of a shape that the tests cover.
const LARGEST_SHAPE: f64 = 50.0;

/// The largest scale, and size of the location, that the tests cover.
const LARGEST: f64 = 1e300;

/// An argument `s = r k` of the moment function is short when it is at most
/// this part of the distance from zero to the function's nearest pole:
/// `ln E[y^s]` is then the integral of its derivative, which the 8-point
/// rule gives to rounding, and above it the closed form in log-gammas.
const SHORT: f64 = 0.2;

/// A tail is light for the moment of order `n` where `n k >= -0.9` (the
/// upper tail of a negative `k`) and `n k <= -0.9 / h` (the lower tail of a
/// positive `k` under a negative `h`): the integrand of the quadrature of
/// the quantile function then falls at least as `exp(-t / 10)` in each
/// half. The same bound says where the quadrature of a finite layer may
/// stop at the point where the survival function underflows: the part of
/// the `j`-th moment of a layer that starts in the bulk beyond it is about
/// `1e308^(-j k - 1) / (1 + j k)` of the whole, `2e-30` at `j k = -0.9`
/// and 0.08 at `j k = -0.99`. A layer that starts up the tail loses more
/// ([`CARRIED`]).
const LIGHT: f64 = 0.9;

/// `ln 1e12`. A quadrature of `u^(j-1) S(a + u)` that stops where `S` has
/// fallen to a part `c` of `S(a)` leaves out about `c^(1 + j k)` of the
/// integral under a power tail (`k < 0`), and the `Severity` methods give
/// no value where that is above about `1e-12`, where
/// `(1 + j k) ln(S(a) / cut) < ln 1e12` (the estimate holds to a factor of
/// 2 or 3: the largest error of a value that is kept was `2.6e-12`, a
/// layer with a limit, on a grid of 11,000 values against mpmath). For a
/// layer with a limit the cut is the smallest positive float, where `S` is
/// zero. For a moment without a limit it is where the shared quadrature
/// stops and carries the integrand on as a power law, the larger of
/// `1e-250 S(a)` and the smallest normal number: what it carries on is
/// right for most arguments and lost for some (measured: all of it at
/// `k = -0.4995`, `h = 0.5`, `j = 2`, a value 56% low), so the part must
/// be small without it. From the bulk that is `j k < -0.952`.
const CARRIED: f64 = 27.631_021_115_928_547;

/// The survival probability at the start of a moment without a limit below
/// which the shared quadrature has too few octaves before its cut at the
/// smallest normal number, and carries on a tail that is not there: the
/// exponential's expected excess was `6e-8` off from a point where the
/// survival function is `1e-291` and 2% off at `1e-304`, and right to
/// `2e-14` at `1e-260` (every shape).
const FAINT: f64 = 1e-260;

/// The logarithm of half the smallest positive float, less a margin for the
/// rounding of a logarithm: a value below `exp` of this is zero in floats.
const LN_ZERO: f64 = -745.2;

/// Where the two halves of the quadrature of the quantile function stop, in
/// `-ln F` and in `-ln(1 - F)`: an integrand that falls as `exp(-t / 10)`
/// is `4e-18` of its start here.
const QUADRATURE_END: f64 = 400.0;

/// How far the quadrature's first two standardised moments may be from 0
/// and 1 for its third and fourth to be given.
const QUADRATURE_CHECK: f64 = 1e-10;

/// The largest power of two that is at most `v`, a positive normal number.
fn power_of_two(v: f64) -> f64 {
    f64::from_bits(v.to_bits() & 0xFFF0_0000_0000_0000)
}

/// The widest finite extent, in scales, that a quadrature of the `Severity`
/// methods covers: the shared quadrature lays its first panel at no less
/// than `1e-300` of a finite extent, which for a wider one is longer than
/// the stretch on which the integrand falls.
const WIDEST: f64 = 1e290;

/// `ln(1 + e^l)`, without the overflow of `e^l`.
fn softplus(l: f64) -> f64 {
    if l > 0.0 {
        l + (-l).exp().ln_1p()
    } else {
        l.exp().ln_1p()
    }
}

/// `ln(1 + v) / v`, and 1 at `v = 0`: a `v` below the smallest normal
/// number, which has lost its digits, still gives 1.
fn ln_1p_over(v: f64) -> f64 {
    if v == 0.0 { 1.0 } else { v.ln_1p() / v }
}

/// `(e^v - 1) / v`, and 1 at `v = 0`.
fn exp_m1_over(v: f64) -> f64 {
    if v == 0.0 { 1.0 } else { v.exp_m1() / v }
}

/// `ψ(x) - ln x` for `x > 0`: the recurrence `ψ(x) = ψ(x + 1) - 1/x` up to
/// 10, then the asymptotic series of [`digamma`] without its logarithm, so
/// that a caller can join the logarithm to another one. Zero at infinity.
fn digamma_less_ln(x: f64) -> f64 {
    let x0 = x;
    let mut x = x;
    let mut acc = 0.0;
    let mut n = 0.0;
    while x < 10.0 {
        acc -= 1.0 / x;
        x += 1.0;
        n += 1.0;
    }
    let f = 1.0 / (x * x);
    let series = f
        * (-1.0 / 12.0
            + f * (1.0 / 120.0
                + f * (-1.0 / 252.0
                    + f * (1.0 / 240.0 + f * (-1.0 / 132.0 + f * 691.0 / 32760.0)))));
    // ln(x0 + n) - ln(x0).
    let raised = if n > 0.0 { (n / x0).ln_1p() } else { 0.0 };
    acc + raised - 0.5 / x + series
}

/// The tail of Stirling's series for `ln Γ(x)`, `1/(12x) - 1/(360x³) + ...`,
/// for `x >= 20`, where its sixth term is below `1e-17`.
fn stirling_tail(x: f64) -> f64 {
    let f = 1.0 / (x * x);
    let odd = -1.0 / 360.0 + f * (1.0 / 1260.0 + f * (-1.0 / 1680.0 + f / 1188.0));
    (1.0 / 12.0 + f * odd) / x
}

/// `∫_0^1 f` by the 8-point Gauss-Legendre rule.
fn unit_integral(f: impl Fn(f64) -> f64) -> f64 {
    let done: std::result::Result<f64, std::convert::Infallible> =
        gauss_legendre(|x| Ok(f(x)), 0.0, 1.0);
    done.unwrap_or(f64::NAN)
}

fn invalid(name: &'static str, value: f64, reason: &'static str) -> Error {
    Error::InvalidParameter {
        name,
        value,
        reason,
    }
}

impl Kappa {
    /// A kappa distribution with location `xi`, scale `alpha > 0` and
    /// shapes `k` and `h`, all finite. Shapes above 50 in size, or below
    /// `1e-300` and not zero, a scale outside `1e-300` to `1e300` and a
    /// location above `1e300` in size are accepted, and every function then
    /// returns NaN ([`is_covered`](Self::is_covered)).
    pub fn new(xi: f64, alpha: f64, k: f64, h: f64) -> Result<Self> {
        if !xi.is_finite() {
            return Err(invalid("xi", xi, "must be finite"));
        }
        if !alpha.is_finite() || alpha <= 0.0 {
            return Err(invalid("alpha", alpha, "must be finite and positive"));
        }
        if !k.is_finite() {
            return Err(invalid("k", k, "must be finite"));
        }
        if !h.is_finite() {
            return Err(invalid("h", h, "must be finite"));
        }
        Ok(Self { xi, alpha, k, h })
    }

    /// Location `xi`: the lower end at `h = 1`, and in general neither an
    /// end of the support nor the mean.
    pub fn xi(&self) -> f64 {
        self.xi
    }

    /// Scale `alpha`.
    pub fn alpha(&self) -> f64 {
        self.alpha
    }

    /// First shape `k`: negative for a heavy upper tail (moments of order
    /// `-1 / k` and above are infinite), positive for a support bounded
    /// above at `xi + alpha / k`.
    pub fn k(&self) -> f64 {
        self.k
    }

    /// Second shape `h`: 1 for the generalised Pareto, 0 for the
    /// generalised extreme value and -1 for the generalised logistic
    /// distribution.
    pub fn h(&self) -> f64 {
        self.h
    }

    /// Whether the parameters are in the range the tests cover: each shape
    /// zero or between `1e-300` and 50 in size, the scale between `1e-300`
    /// and `1e300`, and the location at most `1e300` in size. Outside it
    /// every other function returns NaN, since nothing shows its accuracy
    /// there.
    pub fn is_covered(&self) -> bool {
        let shape = |v: f64| v == 0.0 || (SMALLEST..=LARGEST_SHAPE).contains(&v.abs());
        shape(self.k)
            && shape(self.h)
            && (SMALLEST..=LARGEST).contains(&self.alpha)
            && self.xi.abs() <= LARGEST
    }

    /// The lower end of the support: `xi + alpha (1 - h^-k) / k` for
    /// `h > 0` (`xi + alpha ln h` at `k = 0`), `xi + alpha / k` for `h <= 0`
    /// with `k < 0`, and minus infinity otherwise. It is `quantile(0)`,
    /// a rounded number: the distribution function a few units in the last
    /// place above it need not be zero to the last digit.
    pub fn lower_bound(&self) -> f64 {
        self.quantile_ln(f64::NEG_INFINITY)
    }

    /// The upper end of the support: `xi + alpha / k` for `k > 0` and
    /// infinity otherwise. It is `quantile(1)`.
    pub fn upper_bound(&self) -> f64 {
        self.quantile_ln(0.0)
    }

    /// `ln w` at `x`, with `w = (1 - k z)^(1/k)` and `z = (x - xi) / alpha`
    /// (`w = exp(-z)` at `k = 0`): plus infinity at or below the end
    /// `xi + alpha / k` of a negative `k`, where the distribution function
    /// is zero, and minus infinity at or above that end of a positive `k`,
    /// where it is one.
    ///
    /// It is `-z ln(1 - k z) / (-k z)`, in which a product `k z` below the
    /// smallest normal number does no harm. Where `x - xi` overflows, `z`
    /// is `x / alpha - xi / alpha`; where `z` or `k z` leaves the floats'
    /// range for a finite `x`, `ln(1 - k z)` is `ln(1 + e^L)` with
    /// `L = ln|k| + ln|z|`, and `ln|z|` is `ln|x - xi| - ln alpha` when `z`
    /// itself overflows.
    fn ln_w(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x.is_infinite() {
            return if x > 0.0 {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
        }
        let d = x - self.xi;
        let z = if d.is_finite() {
            d / self.alpha
        } else {
            x / self.alpha - self.xi / self.alpha
        };
        if self.k == 0.0 {
            // Past the floats' range `exp(-z)` is zero or infinite as it
            // is for the largest finite `z`.
            return -z;
        }
        let t = -self.k * z;
        let outside = if self.k > 0.0 {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
        if t.is_finite() {
            if t <= -1.0 {
                return outside;
            }
            return -z * ln_1p_over(t);
        }
        // `k z` has left the range: beyond the end of the support, or
        // `1 - k z` in logarithms.
        if (self.k > 0.0) == (d > 0.0) {
            return outside;
        }
        let ln_z = if z.is_finite() {
            z.abs().ln()
        } else if d.is_finite() {
            d.abs().ln() - self.alpha.ln()
        } else {
            x.abs().ln() + (-self.xi / x).ln_1p() - self.alpha.ln()
        };
        softplus(self.k.abs().ln() + ln_z) / self.k
    }

    /// `ln F` from `ln w`: `ln(1 - h w) / h`, and `-w` at `h = 0`.
    ///
    /// For a positive `h` the difference `1 - h w` cancels near the lower
    /// end of the support, so from `h w = 1/2` up it is `-exp_m1` of
    /// `ln h + ln w` (at `h = 1` that is `ln w` itself, and the generalised
    /// Pareto keeps its digits at its origin); below, and for a negative
    /// `h`, it is `-w ln(1 - h w) / (-h w)`, in which a product `h w` below
    /// the smallest normal number does no harm. Where `w` or `h w`
    /// overflows for a negative `h`, `ln(1 - h w)` is `ln(1 + e^L)` with
    /// `L = ln(-h) + ln w`. Where the form changes the two agree to
    /// rounding and no further, so the distribution function is monotone
    /// to a few units in the last place: a unit test finds steps back of
    /// up to 4.4 of them across `h w = 1/2`.
    ///
    /// The sum `l = ln h + ln w` cancels near the lower end, and carries
    /// the rounding of its two terms, `2^-51 (|ln h| + |ln w|)` at most:
    /// `ln F` moves by that times `e^l / ((1 - e^l) h)`, which no form in
    /// doubles avoids, since the value is as ill conditioned in `h` there.
    fn ln_cdf_from(&self, ln_w: f64) -> f64 {
        if ln_w.is_nan() {
            return f64::NAN;
        }
        let h = self.h;
        if h == 0.0 {
            return -ln_w.exp();
        }
        if h > 0.0 {
            let l = h.ln() + ln_w;
            if l >= 0.0 {
                return f64::NEG_INFINITY;
            }
            if l > -std::f64::consts::LN_2 {
                return (-l.exp_m1()).ln() / h;
            }
            let w = ln_w.exp();
            return -w * ln_1p_over(-h * w);
        }
        let w = ln_w.exp();
        let v = -h * w;
        if v.is_finite() {
            -w * ln_1p_over(v)
        } else {
            softplus((-h).ln() + ln_w) / h
        }
    }

    /// `ln F(x)`, NaN outside the covered range of parameters.
    fn ln_cdf(&self, x: f64) -> f64 {
        if !self.is_covered() {
            return f64::NAN;
        }
        self.ln_cdf_from(self.ln_w(x))
    }

    /// The logarithm of the density,
    /// `-ln alpha + (1 - k) ln w + (1 - h) ln F` with `w = (1 - k z)^(1/k)`
    /// and `z = (x - xi) / alpha`; minus infinity outside the support and
    /// at its ends.
    ///
    /// ```
    /// use prospicio_prob::Kappa;
    ///
    /// // The Gumbel density at its mode is 1/e.
    /// let g = Kappa::new(0.0, 1.0, 0.0, 0.0).unwrap();
    /// assert!((g.ln_pdf(0.0) + 1.0).abs() < 1e-13);
    /// ```
    pub fn ln_pdf(&self, x: f64) -> f64 {
        if !self.is_covered() {
            return f64::NAN;
        }
        let ln_w = self.ln_w(x);
        let ln_f = self.ln_cdf_from(ln_w);
        if ln_w.is_nan() || ln_f.is_nan() {
            return f64::NAN;
        }
        if ln_w.is_infinite() || ln_f == f64::NEG_INFINITY {
            return f64::NEG_INFINITY;
        }
        -self.alpha.ln() + (1.0 - self.k) * ln_w + (1.0 - self.h) * ln_f
    }

    /// The quantile at `F` from `ln F` (zero or below; minus infinity for
    /// `F = 0`).
    ///
    /// First `ln y` with `y = (1 - F^h) / h` (`-ln F` at `h = 0`), then
    /// `z = (1 - y^k) / k` (`-ln y` at `k = 0`) as `-exp_m1(k ln y) / k`.
    /// `y` is `-exp_m1(h ln F) / h`; where it is not a normal number (a
    /// negative `h` far down the lower tail, where `F^h` overflows) its
    /// logarithm is formed from that of `F^h - 1`. Where a product
    /// `h ln F` or `k ln y` is below the smallest normal number the limit
    /// of the zero shape is exact to the last digit and is taken, and
    /// where `y^k` overflows and `y^k / k` does not, the quotient is formed
    /// in logarithms.
    fn quantile_ln(&self, ln_f: f64) -> f64 {
        if !self.is_covered() || ln_f.is_nan() {
            return f64::NAN;
        }
        let k = self.k;
        let ln_y = self.ln_y(ln_f);
        let z = if k == 0.0 {
            -ln_y
        } else {
            let c = k * ln_y;
            if c.abs() < f64::MIN_POSITIVE {
                -ln_y
            } else {
                let power = c.exp_m1();
                if power.is_infinite() {
                    -k.signum() * (c - k.abs().ln()).exp()
                } else {
                    -power / k
                }
            }
        };
        self.xi + self.alpha * z
    }

    /// `ln y` at `F` from `ln F`, with `y = (1 - F^h) / h` and `-ln F` at
    /// `h = 0` ([`Kappa::quantile_ln`]).
    ///
    /// It is the logarithm of the quotient, whose rounding is one unit in
    /// the last place of 1, or the difference of the two logarithms,
    /// `ln|1 - F^h| - ln|h|`, whose rounding is one of each: the difference
    /// where the two logarithms are below 1 in size together, and where
    /// the quotient is not a normal number. At `h = 1` the difference is
    /// `ln(1 - F)` itself, so the generalised Pareto's quantile keeps its
    /// digits as `F` tends to zero, where `ln` of the rounded `1 - F` has
    /// lost them.
    fn ln_y(&self, ln_f: f64) -> f64 {
        let h = self.h;
        let a = h * ln_f;
        if h == 0.0 || a.abs() < f64::MIN_POSITIVE {
            return (-ln_f).ln();
        }
        let (top, bottom) = if h > 0.0 {
            (ln_one_minus_exp(a), h.ln())
        } else if a > 1.0 {
            // ln(e^a - 1) = a + ln(1 - e^-a), where e^a overflows.
            (a + (-(-a).exp()).ln_1p(), (-h).ln())
        } else {
            (a.exp_m1().ln(), (-h).ln())
        };
        let y = a.exp_m1() / -h;
        if y.is_normal() && top.abs() + bottom.abs() >= 1.0 {
            y.ln()
        } else {
            top - bottom
        }
    }

    /// The quantile from the probability above it, `x` with
    /// `P(X > x) = u`, through `ln(1 - u) = ln_1p(-u)`: far in the upper
    /// tail a `u` of `1e-20` keeps its digits, where `quantile(1 - u)`
    /// rounds `1 - u` to 1.
    ///
    /// Fails with [`prospicio_core::Error::InvalidProbability`] unless `u`
    /// is in `[0, 1]`.
    ///
    /// ```
    /// use prospicio_prob::{Distribution, Kappa};
    ///
    /// // The exponential: x = -ln u.
    /// let d = Kappa::new(0.0, 1.0, 0.0, 1.0).unwrap();
    /// let x = d.quantile_upper(1e-20).unwrap();
    /// assert!((x / (20.0 * std::f64::consts::LN_10) - 1.0).abs() < 1e-13);
    /// assert_eq!(d.quantile(1.0 - 1e-20).unwrap(), f64::INFINITY);
    /// ```
    pub fn quantile_upper(&self, u: f64) -> Result<f64> {
        check_probability(u)?;
        Ok(self.quantile_ln((-u).ln_1p()))
    }

    /// Whether the moment of order `r` exists: `r k > -1`, and
    /// `r k < -1 / h` for a negative `h` (Hosking 1994, page 254). A
    /// negative `k` fails by the upper tail and a positive `k` under a
    /// negative `h` by the lower one.
    fn exists(&self, r: f64) -> bool {
        let s = r * self.k;
        s > -1.0 && (self.h >= 0.0 || s * self.h > -1.0)
    }

    /// The distance from zero to the nearest pole of the moment function
    /// `s -> ln E[y^s]`: 1 (the pole at `s = -1`), and `-1 / h` when that
    /// is nearer (the pole at `s = -1 / h` of a negative `h`).
    fn radius(&self) -> f64 {
        if self.h < 0.0 {
            (-1.0 / self.h).min(1.0)
        } else {
            1.0
        }
    }

    /// The derivative in `t` of `G(t) = ln E[y^t]`, with
    /// `y = (1 - F^h) / h` and `F` uniform:
    /// `ψ(1 + t) - ln h - ψ(1 + t + 1/h)` for `h > 0`, `ψ(1 + t)` at
    /// `h = 0` and `ψ(1 + t) - ln(-h) - ψ(-1/h - t)` for `h < 0`. The two
    /// logarithms of each form are joined (`ψ(x) - ln x` is small at a
    /// large `x`), so a shape near zero keeps the digits of the limit.
    fn slope(&self, t: f64) -> f64 {
        let h = self.h;
        let first = digamma(1.0 + t);
        if h == 0.0 {
            first
        } else if h > 0.0 {
            first - (h * (1.0 + t)).ln_1p() - digamma_less_ln(1.0 + t + 1.0 / h)
        } else {
            first - (h * t).ln_1p() - digamma_less_ln(-(1.0 + h * t) / h)
        }
    }

    /// The second derivative of `G`: `ψ'(1 + t) - ψ'(1 + t + 1/h)` for
    /// `h > 0`, `ψ'(1 + t)` at `h = 0` and `ψ'(1 + t) + ψ'(-1/h - t)` for
    /// `h < 0`. It is positive: the variance of `ln y` under the law tilted
    /// by `y^t`.
    fn curve(&self, t: f64) -> f64 {
        let h = self.h;
        let first = trigamma(1.0 + t);
        if h == 0.0 {
            first
        } else if h > 0.0 {
            let x = 1.0 + t + 1.0 / h;
            if x.is_finite() {
                first - trigamma(x)
            } else {
                first
            }
        } else {
            first + trigamma(-(1.0 + h * t) / h)
        }
    }

    /// Whether `s` is short: at most [`SHORT`] of the distance to the
    /// nearest pole.
    fn is_short(&self, s: f64) -> bool {
        s.abs() <= SHORT * self.radius()
    }

    /// `G(s) / s`, the mean slope of `G` from 0 to `s`, for a short `s`
    /// (zero included, where it is the slope at zero).
    fn mean_slope(&self, s: f64) -> f64 {
        unit_integral(|v| self.slope(s * v))
    }

    /// `G(s) = ln E[y^s]` for an order that exists (`s > -1`, and
    /// `s < -1/h` for a negative `h`), with the sum of the sizes of its
    /// terms, which bounds its rounding error in units of `2^-52`.
    ///
    /// A short `s` is integrated from the slope. A longer one is the closed
    /// form `-(1 + s) ln|h| + ln Γ(1 + s) + ln Γ(x) - ln Γ(x + 1 + s)` with
    /// `x = 1/h` for `h > 0` and `x = -1/h - s` for `h < 0` (Hosking's
    /// `E[y^s]`, page 254), and `ln Γ(1 + s)` at `h = 0`. The two
    /// log-gammas at `x` are raised to 20 by the recurrence and their
    /// difference is then written out from Stirling's series, as the
    /// Kumaraswamy's moments are, and the term in `ln|h|` is joined to the
    /// series' own logarithm, so that nothing in the sum is larger than
    /// `(1 + s) ln(20 + s)` however small `h` is.
    fn ln_moment(&self, s: f64) -> (f64, f64) {
        if self.is_short(s) {
            let g = s * self.mean_slope(s);
            return (g, g.abs() + s.abs());
        }
        let h = self.h;
        let lead = ln_gamma(1.0 + s);
        if h == 0.0 {
            return (lead, lead.abs());
        }
        let d = 1.0 + s;
        let mut x = if h > 0.0 { 1.0 / h } else { -1.0 / h - s };
        let mut steps = 0.0;
        let mut n = 0.0;
        while x < 20.0 {
            steps += (d / x).ln_1p();
            x += 1.0;
            n += 1.0;
        }
        // -d ln|h| - d ln(x + d), with |h| (x + d) = 1 + |h| (n + d) for a
        // positive h and 1 + |h| (n + 1) for a negative one.
        let joined = if h > 0.0 {
            -d * (h * (n + d)).ln_1p()
        } else {
            -d * (-h * (n + 1.0)).ln_1p()
        };
        let bulk = -(x - 0.5) * (d / x).ln_1p() + d;
        let tails = stirling_tail(x) - stirling_tail(x + d);
        let total = lead + steps + bulk + tails + joined;
        let size = lead.abs() + steps.abs() + bulk.abs() + tails.abs() + joined.abs();
        (total, size)
    }

    /// `G(k) / k`, the mean slope of `G` up to `k`, for a first moment that
    /// exists: `G'(0) = E[ln y]` at `k = 0`.
    fn centre(&self) -> f64 {
        let k = self.k;
        if self.is_short(k) {
            self.mean_slope(k)
        } else {
            self.ln_moment(k).0 / k
        }
    }

    /// The mean of `Z = (X - xi) / alpha`, which exists:
    /// `(1 - E[y^k]) / k = -exp_m1(G(k)) / k`, and `-G'(0)` at `k = 0`. It
    /// is `-G(k)/k` times `exp_m1(G(k)) / G(k)`, which has the limit of
    /// `k = 0` in it and, with `G(k)/k` integrated from the slope for a
    /// short `k`, loses nothing as `k` tends to zero, where `1 - E[y^k]`
    /// from the gamma functions loses `2^-52 / |k|`.
    fn standard_mean(&self) -> f64 {
        let centre = self.centre();
        -exp_m1_over(self.k * centre) * centre
    }

    /// The logarithm of `sqrt(e^D - 1) / |k|` with `D = G(2k) - 2 G(k)`,
    /// for a second moment that exists: the standard deviation of
    /// `y^k / (k E[y^k])`, which at `k = 0` is that of `ln y`. The standard
    /// deviation of `Z` is `E[y^k]` times it.
    ///
    /// With `2k` short, `D / k²` is the integral of `G''` over the square
    /// `[0, k]²` in units of `k`, `∫_0^1 v (G''(k v) + G''(k (2 - v))) dv`,
    /// which is `G''(0)`, the variance of `ln y`, at `k = 0`. With a longer
    /// `k` the two values of `G` are differenced, but for `h` above 4,
    /// where `G''(t) = ψ'(1 + t) - ψ'(1 + t + 1/h)` is a difference of
    /// nearly equal numbers (the loss is nearly a power of a uniform
    /// variable): `D` is then the integral over the short step `1/h` of
    /// `-(ψ(1 + v + 2k) - 2 ψ(1 + v + k) + ψ(1 + v))`, unless the second
    /// moment is near the order at which it ceases to exist and the
    /// integrand's pole near the step.
    fn ln_spread(&self) -> f64 {
        let k = self.k;
        if self.is_short(2.0 * k) {
            let bend = unit_integral(|v| v * (self.curve(k * v) + self.curve(k * (2.0 - v))));
            return 0.5 * (exp_m1_over(k * k * bend) * bend).ln();
        }
        let step = 1.0 / self.h;
        let d = if self.h > 0.0 && step <= SHORT * (1.0 + (2.0 * k).min(0.0)) {
            let across = |x: f64| digamma(x + 2.0 * k) - 2.0 * digamma(x + k) + digamma(x);
            -step * unit_integral(|v| across(1.0 + step * v))
        } else {
            self.ln_moment(2.0 * k).0 - 2.0 * self.ln_moment(k).0
        };
        // ln(e^d - 1) = d + ln(1 - e^-d), where e^d overflows.
        let ln_excess = if d > 1.0 {
            d + (-(-d).exp()).ln_1p()
        } else {
            d.exp_m1().ln()
        };
        0.5 * ln_excess - k.abs().ln()
    }

    /// The standard deviation of `Z`, whose variance exists:
    /// `E[y^k] sqrt(e^D - 1) / |k|` ([`Kappa::ln_spread`]).
    fn standard_sd(&self) -> f64 {
        (self.k * self.centre() + self.ln_spread()).exp()
    }

    /// The skewness and the excess kurtosis from the closed raw moments
    /// `E[y^(r k)]`, `r` from 1 to 4, of `1 - k Z`, whose skewness is that
    /// of `X` times `-sign(k)`: through the crate's central moments, which
    /// return NaN where the cancellation of the raw moments may leave an
    /// error above `1e-6`. A statistic whose moment does not exist is NaN.
    fn shape_from_moments(&self) -> (f64, f64) {
        let orders = if self.exists(4.0) { 4 } else { 3 };
        // Of `y^k / E[y^k]`, whose mean is 1: the statistics are free of
        // scale, and `E[y^(4k)]` alone can leave the floats' range.
        let (first, first_size) = self.ln_moment(self.k);
        let mut noise: f64 = 0.0;
        let mut m = vec![1.0];
        for r in 2..=orders {
            let r = f64::from(r);
            let (g, size) = self.ln_moment(r * self.k);
            noise = noise.max(4.0 * f64::EPSILON * (1.0 + size + r * first_size));
            m.push((g - r * first).exp());
        }
        if m.iter().any(|v| !v.is_finite() || *v <= 0.0) {
            return (f64::NAN, f64::NAN);
        }
        let (skew, kurt) = crate::shape::central(&m, noise);
        (-self.k.signum() * skew, kurt)
    }

    /// `E[((X - μ) / σ)^n]` by quadrature of the quantile function,
    /// `∫_0^1 v(F)^n dF`, split at `F = 1/2`, with `F = e^-s` below and
    /// `1 - F = e^-t` above, so that both halves are smooth integrands that
    /// fall as an exponential, on panels that double from a quarter.
    ///
    /// The standardised loss is written in `ln y`, not as the difference of
    /// a quantile and the mean, which cancels where `y^k` is small against
    /// 1: with `a = ln y - G(k)/k`,
    /// `v = -(e^(k a) - 1) / (k e^spread) = -a (e^(k a) - 1) / (k a) / e^spread`,
    /// which is `-(ln y - E[ln y])` over the standard deviation of `ln y`
    /// at `k = 0`. Where a power overflows before the weight has brought it
    /// down, the product is formed in logarithms.
    fn standardised_by_quadrature(&self, n: i32, centre: f64, ln_spread: f64) -> f64 {
        let k = self.k;
        let scale = (-ln_spread).exp();
        let term = |ln_y: f64, t: f64| {
            let a = ln_y - centre;
            let v = -a * exp_m1_over(k * a) * scale;
            let power = v.powi(n);
            if power.is_finite() {
                return power * (-t).exp();
            }
            // |v| = (e^(k a) - 1) / |k| e^spread with k a large, or a
            // finite v whose power overflows.
            let ln_size = if v.is_finite() {
                v.abs().ln()
            } else {
                k * a - k.abs().ln() - ln_spread
            };
            let size = (f64::from(n) * ln_size - t).exp();
            if a > 0.0 && n % 2 == 1 { -size } else { size }
        };
        let lower = |s: f64| term(self.ln_y(-s), s);
        let upper = |t: f64| term(self.ln_y(ln_one_minus_exp(-t)), t);
        let mut total = 0.0;
        let mut from = std::f64::consts::LN_2;
        let mut width = 0.25;
        while from < QUADRATURE_END {
            let to = (from + width).min(QUADRATURE_END);
            total += adaptive(&lower, from, to, 1e-16) + adaptive(&upper, from, to, 1e-16);
            from = to;
            width *= 2.0;
        }
        total
    }

    /// Whether the shape statistic of order `order` goes by the quadrature
    /// of the quantile function: neither tail is heavy for it ([`LIGHT`]),
    /// and `|k|` times the standard deviation of `ln y` is at most 1. Above
    /// 1 the raw moments of `y^k` are far apart and their central moments
    /// do not cancel, and the integrand of the quadrature would peak far
    /// down a tail (at `-ln F` near `order k` for `h = 0`).
    fn by_quadrature(&self, order: f64) -> bool {
        let s = order * self.k;
        (self.k >= 0.0 || s >= -LIGHT)
            && (self.h >= 0.0 || self.k <= 0.0 || s * self.h >= -LIGHT)
            && self.k.abs() * self.curve(0.0).sqrt() <= 1.0
    }

    /// The skewness (`order` 3) or the excess kurtosis (`order` 4), NaN
    /// where its moment does not exist.
    ///
    /// Where `|k|` times the standard deviation of `ln y` is at most 1 and
    /// neither tail is heavy for the order ([`Kappa::by_quadrature`]), the
    /// statistic is the standardised moment by a quadrature of the quantile
    /// function about the closed mean and standard deviation: the raw
    /// moments cancel in a central moment as that product tends to zero
    /// (`2^-52` over its fourth power for the kurtosis). The same
    /// quadrature's first and second standardised moments are compared
    /// with 0 and 1, and the statistic is NaN unless both agree to `1e-10`.
    /// Elsewhere the closed raw moments are used, which are then far apart.
    fn shape_statistic(&self, order: i32) -> f64 {
        if !self.is_covered() || !self.exists(f64::from(order)) {
            return f64::NAN;
        }
        if !self.by_quadrature(f64::from(order)) {
            let (skew, kurt) = self.shape_from_moments();
            return if order == 3 { skew } else { kurt };
        }
        let (centre, ln_spread) = (self.centre(), self.ln_spread());
        if !(centre.is_finite() && ln_spread.is_finite()) {
            return f64::NAN;
        }
        let first = self.standardised_by_quadrature(1, centre, ln_spread);
        let second = self.standardised_by_quadrature(2, centre, ln_spread);
        if !(first.abs() <= QUADRATURE_CHECK && (second - 1.0).abs() <= QUADRATURE_CHECK) {
            return f64::NAN;
        }
        let value = self.standardised_by_quadrature(order, centre, ln_spread);
        if order == 3 { value } else { value - 3.0 }
    }

    /// The skewness `E[(X - μ)³] / σ³`; NaN where the third moment does
    /// not exist (`3k <= -1`, or `3k >= -1/h` for a negative `h`), where
    /// it cannot be given to `1e-6`, and outside the covered range of
    /// parameters. It is free of `xi` and `alpha`.
    ///
    /// ```
    /// use prospicio_prob::Kappa;
    ///
    /// // The exponential distribution has a skewness of 2.
    /// let d = Kappa::new(0.0, 1.0, 0.0, 1.0).unwrap();
    /// assert!((d.skewness() - 2.0).abs() < 1e-10);
    /// ```
    pub fn skewness(&self) -> f64 {
        self.shape_statistic(3)
    }

    /// The excess kurtosis `E[(X - μ)⁴] / σ⁴ - 3`; NaN where the fourth
    /// moment does not exist (`4k <= -1`, or `4k >= -1/h` for a negative
    /// `h`), where it cannot be given to `1e-6`, and outside the covered
    /// range of parameters.
    ///
    /// ```
    /// use prospicio_prob::Kappa;
    ///
    /// // The Gumbel distribution has an excess kurtosis of 12/5.
    /// let g = Kappa::new(0.0, 1.0, 0.0, 0.0).unwrap();
    /// assert!((g.excess_kurtosis() - 2.4).abs() < 1e-10);
    /// ```
    pub fn excess_kurtosis(&self) -> f64 {
        self.shape_statistic(4)
    }

    /// Whether the distribution is a loss severity here: its parameters are
    /// in the covered range, its lower end is finite (`h > 0`, or `k < 0`,
    /// and the end a finite number) and neither shape is above 1. Otherwise
    /// [`Dist::as_severity`](crate::Dist::as_severity) gives `None` and the
    /// [`Severity`] methods NaN.
    ///
    /// With `h <= 0` and `k >= 0` the support has no lower end, and the
    /// distribution is one on the whole line, as the
    /// [`Normal`](crate::Normal) is. With `k > 1` the survival function ends
    /// at the upper end in the power `1/k`, and with `h > 1` the
    /// distribution function starts at the lower end in the power `1/h`: a
    /// power below 1, which the crate's quadrature of a survival function
    /// does not resolve to the accuracy the other severities have (it
    /// integrated `F` to `4e-5` at `k = 5`, `h = 20`, and the expected
    /// excess over a quantile to `1.8e-6` at `k = 5`, `h = 1`, where it is
    /// right to `1e-13` at `k = 2` and to `1e-15` at `k = 1`). The
    /// distribution function, the quantile, the draws and the moments are
    /// those of any kappa.
    pub fn is_severity(&self) -> bool {
        self.is_covered()
            && self.k <= 1.0
            && self.h <= 1.0
            && (self.h > 0.0 || self.k < 0.0)
            && Self::lower_bound(self).is_finite()
    }

    /// The same shapes at location 0 and scale 1: the `Severity` methods
    /// integrate its two functions and scale the result ([`Kappa::part`]).
    fn standard(&self) -> Self {
        Self {
            xi: 0.0,
            alpha: 1.0,
            ..*self
        }
    }

    /// `(x - xi) / alpha`, the argument of the standard distribution; where
    /// the difference overflows, `x / alpha - xi / alpha`. For a finite `x`
    /// it can be infinite (a location or an argument of `1e10` under a scale
    /// of `1e-300`): the `Severity` methods then return NaN, since an
    /// infinite argument means a layer without a limit.
    fn reduced(&self, x: f64) -> f64 {
        let d = x - self.xi;
        if d.is_finite() || x.is_infinite() {
            d / self.alpha
        } else {
            x / self.alpha - self.xi / self.alpha
        }
    }

    /// The median of the standard distribution, where every quadrature of
    /// the `Severity` methods starts or ends: below it they integrate the
    /// distribution function and above it the survival function, each from
    /// the point where it is a half, so that no quadrature starts on a
    /// stretch where its integrand is flat and falls only far away.
    fn standard_median(&self) -> f64 {
        self.standard().quantile_ln(-std::f64::consts::LN_2)
    }

    /// `alpha^i` times `i ∫_0^extent v^(i-1) G(v) dv` of the standard
    /// distribution, with `G(v) = S(origin + v)` looking up from `origin`
    /// and `G(v) = F(origin - v)` looking `down` from it, by the crate's
    /// quadrature of a survival function ([`survival_moment`]) over a
    /// [`View`]. NaN for an extent below the smallest normal number. A
    /// finite extent above `1e290` ([`WIDEST`]) is cut there when `G` is
    /// zero from there on, which changes nothing, and is NaN otherwise (a
    /// tail of `k` near -1 or beyond has not underflowed that far out).
    ///
    /// The quadrature forms `v^(i-1) G` in the view's unit, the largest
    /// power of two that is at most the extent and at most 1: with a unit of
    /// 1 the power underflows for a narrow layer (an extent of `1e-160`
    /// under a scale of `1e160`), and with the extent as the unit the whole
    /// integral does for a wide one, whose integrand falls within a few
    /// scales. The result is multiplied by `alpha` times the unit `i` times
    /// in turn, and not by a power of it, which leaves the floats' range
    /// where the result does not.
    ///
    /// Without a mean excess over its start the quadrature takes the width
    /// of its first panel from the quantiles at which `G` has fallen to a
    /// half, an eighth and so on of its value there, which it asks for at
    /// `1 - G / 2`: 1 in floats where `G` is below `2^-53`, and it then
    /// starts on a panel as wide as the extent (a layer of `1e120` scales
    /// from `1e10` under `k = -0.5` came out as `5e-105` for `4e-10`). So
    /// the distance over which `G` halves from the start is found here,
    /// where the quantile is taken from the logarithm of the probability,
    /// and handed over as the mean excess, which the quadrature reads only
    /// as that scale.
    fn part(&self, i: i32, origin: f64, down: bool, extent: f64) -> f64 {
        if origin.is_nan() || extent.is_nan() {
            return f64::NAN;
        }
        if extent <= 0.0 {
            return 0.0;
        }
        if extent.is_finite() && !extent.is_normal() {
            return f64::NAN;
        }
        let standard = self.standard();
        let mut extent = extent;
        if extent.is_finite() && extent > WIDEST {
            let left = if down {
                standard.cdf(origin - WIDEST)
            } else {
                standard.survival(origin + WIDEST)
            };
            if left != 0.0 {
                return f64::NAN;
            }
            extent = WIDEST;
        }
        let unit = power_of_two(extent.min(1.0));
        let view = View {
            standard,
            origin,
            unit: if down { -unit } else { unit },
        };
        let start = view.survival(0.0);
        let halved = if down {
            standard.quantile_ln(standard.ln_cdf(origin) - std::f64::consts::LN_2)
        } else {
            standard.quantile_ln((-0.5 * start).ln_1p())
        };
        let fall = (halved - origin) / view.unit;
        let excess = (fall > 0.0 && fall.is_finite()).then_some(start * fall);
        let mut value = survival_moment(&view, i, 0.0, extent / unit, excess);
        let step = self.alpha * unit;
        for _ in 0..i {
            value *= step;
        }
        value
    }

    /// `alpha^j` times `j ∫_0^w u^(j-1) S(a + u) du` of the standard
    /// distribution, the `j`-th moment of the excess over the reduced point
    /// `a` limited to the reduced width `w` (which may be infinite), for
    /// `j` from 1 to 3.
    ///
    /// From a point below the median `m` the range is split there. Below,
    /// `S = 1 - F`: the part of the 1 is `D^j` in closed form, with `D` the
    /// distance from `a` to the top `t` of that part, and the part of `F`
    /// is integrated down from `t`, where it is largest, as
    /// `Σ_i (-1)^(i-1) C(j, i) D^(j-i) M_i` with
    /// `M_i = i ∫_0^D v^(i-1) F(t - v) dv` (the binomial expansion of
    /// `(D - v)^(j-1)`). Above, with `s` the distance from `m`,
    /// `Σ_i C(j, i) D^(j-i) U_i` with `U_i = i ∫ s^(i-1) S(m + s) ds`.
    /// Integrated from `a` in one piece, a survival function that stays at
    /// 1 for thousands of scales and falls within a few was wrong by a
    /// fraction of a scale, since the panels of the shared quadrature are
    /// laid out for an integrand that falls from its start.
    ///
    /// A distance to the median below the smallest normal number, on
    /// either side, is read as none.
    ///
    /// NaN where `(alpha D)^j` leaves the floats' range, and where the
    /// quadrature would leave out more than about `1e-12` of the value
    /// ([`CARRIED`]):
    ///
    /// - for a finite width whose top lies where the survival function is
    ///   no longer a normal number, under a tail too heavy for the
    ///   quadrature to stop there: `j k < -0.9` ([`LIGHT`]), or
    ///   `(1 + j k) ln(S(a) / 5e-324) < ln 1e12` from a start up the tail;
    /// - for an infinite width, where
    ///   `(1 + j k) ln(S(s) / max(1e-250 S(s), 2.2e-308)) < ln 1e12`, with
    ///   `s` the start of the quadrature (`a`, or the median above it):
    ///   `j k < -0.952` from the bulk, and more from a start up the tail.
    ///
    /// From a start at which the survival function is not a normal number
    /// (below `1e-260` for an infinite width, [`FAINT`]) the value is zero
    /// where the moment up to the end of the support is below the smallest
    /// positive float ([`Kappa::ln_far_moment`]), and NaN otherwise.
    fn excess_moment(&self, j: i32, a: f64, w: f64) -> f64 {
        if a.is_nan() || w.is_nan() {
            return f64::NAN;
        }
        if w <= 0.0 {
            return 0.0;
        }
        let standard = self.standard();
        let m = self.standard_median();
        let jf = f64::from(j);
        // `1 + j k`, without the rounding of `j k`.
        let room = jf.mul_add(self.k, 1.0);
        let none = |d: &Self| {
            if d.ln_far_moment(j, a) < LN_ZERO {
                0.0
            } else {
                f64::NAN
            }
        };
        if w == f64::INFINITY {
            let start = standard.survival(a.max(m));
            if start < FAINT {
                return none(self);
            }
            let cut = (1e-250 * start).max(f64::MIN_POSITIVE);
            if room * (start / cut).ln() < CARRIED {
                return f64::NAN;
            }
        } else if !standard.survival(a + w).is_normal() {
            if jf * self.k < -LIGHT {
                return f64::NAN;
            }
            let start = standard.survival(a);
            if !start.is_normal() {
                return none(self);
            }
            if room * (start.ln() - f64::from_bits(1).ln()) < CARRIED {
                return f64::NAN;
            }
        }
        let below = if a < m { (m - a).min(w) } else { 0.0 };
        if below < f64::MIN_POSITIVE {
            return self.part(j, a, false, w);
        }
        let mut above = w - below;
        if above < f64::MIN_POSITIVE {
            above = 0.0;
        }
        let top = if above > 0.0 { m } else { a + w };
        let distance = self.alpha * below;
        let mut total = distance.powi(j);
        if !total.is_finite() {
            return f64::NAN;
        }
        // C(j, i) for j up to 3.
        let choose = |i: i32| if i == j { 1.0 } else { f64::from(j) };
        for i in 1..=j {
            let sign = if i % 2 == 1 { -1.0 } else { 1.0 };
            total += sign * choose(i) * distance.powi(j - i) * self.part(i, top, true, below);
        }
        if above > 0.0 {
            for i in 1..=j {
                total += choose(i) * distance.powi(j - i) * self.part(i, m, false, above);
            }
        }
        total
    }

    /// The logarithm of `alpha^j S(a) (1 - k a)^j j! / Π_i (1 + i k)`, with
    /// `i` from 1 to `j` and `S(a) = (1 - k a)^(1/k)`: the `j`-th moment of
    /// the excess over the reduced point `a` up to the end of the support,
    /// for a point so far up the tail that the survival function is
    /// `(1 - k x)^(1/k)` to rounding from there on, whatever `h` is
    /// (`S = w - (1 - h) w² / 2 + ...` in `w = (1 - k x)^(1/k)`), and for
    /// `1 + j k > 0`. It bounds the moment of every layer from `a`, and
    /// says only whether such a moment is zero in floats
    /// ([`Kappa::excess_moment`]).
    fn ln_far_moment(&self, j: i32, a: f64) -> f64 {
        let stretch = (-self.k * a).ln_1p();
        let mut ln = f64::from(j) * self.alpha.ln() + self.standard().ln_w(a);
        for i in 1..=j {
            let i = f64::from(i);
            ln += stretch + i.ln() - i.mul_add(self.k, 1.0).ln();
        }
        ln
    }

    /// `E[X^n]` for `n` 3 or 4 from the mean, the standard deviation and
    /// the shape statistic of that order; `None` where the statistic is
    /// NaN though the moment exists.
    fn raw_moment(&self, n: i32) -> Option<f64> {
        if !self.is_severity() {
            return None;
        }
        if !self.exists(f64::from(n)) {
            // A severity's lower end is finite, so the upper tail fails.
            return Some(f64::INFINITY);
        }
        let (mu, sd, skew) = (self.mean(), self.std_dev(), self.skewness());
        if n == 3 {
            let raw = mu.powi(3) + 3.0 * mu * sd * sd + skew * sd.powi(3);
            return raw.is_finite().then_some(raw);
        }
        let kurt = self.excess_kurtosis();
        let raw = mu.powi(4)
            + 6.0 * mu * mu * sd * sd
            + 4.0 * mu * skew * sd.powi(3)
            + (kurt + 3.0) * sd.powi(4);
        raw.is_finite().then_some(raw)
    }

    /// `j ∫_a^(a + w) (x - a)^(j - 1) S(x) dx`, the `j`-th moment of the
    /// loss to the layer `w` xs `a` ([`Kappa::excess_moment`]); infinite
    /// where the layer has no upper limit and the upper tail is too heavy
    /// (`j k <= -1`).
    ///
    /// NaN where the reduced attachment or width of a finite one is not a
    /// finite number, or the width not a normal one, and where the moment
    /// of a layer with a limit comes out infinite: such a moment is finite,
    /// and may have left the floats' range only in the units of the scale.
    fn layer_moment(&self, j: i32, limit: f64, attachment: f64) -> f64 {
        if limit.is_nan() || attachment.is_nan() || !self.is_severity() {
            return f64::NAN;
        }
        // A layer attaches at zero or above.
        let attachment = attachment.max(0.0);
        let a = self.reduced(attachment);
        if attachment.is_finite() && !a.is_finite() {
            return f64::NAN;
        }
        let upper = self.standard().upper_bound();
        if limit <= 0.0 || a >= upper {
            return 0.0;
        }
        let width = limit / self.alpha;
        if limit.is_finite() && !width.is_normal() {
            return f64::NAN;
        }
        let w = width.min(upper - a);
        if w == f64::INFINITY && f64::from(j) * self.k <= -1.0 {
            return f64::INFINITY;
        }
        let moment = self.excess_moment(j, a, w);
        if limit.is_finite() && moment.is_infinite() {
            return f64::NAN;
        }
        moment
    }
}

/// The standard kappa distribution `Z` (location 0, scale 1) seen from
/// `origin` in steps of `unit`: `(Z - origin) / unit`. The unit is a power
/// of two, so the view costs no digits. With a negative unit it looks down:
/// its survival function is the distribution function of `Z` below
/// `origin`, so the crate's quadrature of a survival function integrates
/// `F` down from a point, on panels that follow `F` as it falls towards
/// the lower end, however far that end is.
struct View {
    standard: Kappa,
    origin: f64,
    unit: f64,
}

/// Only for the quadrature, which reads the survival function, the
/// quantiles and the ends of the support.
impl Distribution for View {
    fn mean(&self) -> f64 {
        f64::NAN
    }

    fn variance(&self) -> f64 {
        f64::NAN
    }

    fn cdf(&self, x: f64) -> f64 {
        let at = self.origin + self.unit * x;
        if self.unit > 0.0 {
            self.standard.cdf(at)
        } else {
            self.standard.survival(at)
        }
    }

    fn survival(&self, x: f64) -> f64 {
        let at = self.origin + self.unit * x;
        if self.unit > 0.0 {
            self.standard.survival(at)
        } else {
            self.standard.cdf(at)
        }
    }

    fn quantile(&self, p: f64) -> Result<f64> {
        let at = if self.unit > 0.0 {
            self.standard.quantile(p)?
        } else {
            self.standard.quantile_upper(p)?
        };
        Ok((at - self.origin) / self.unit)
    }
}

impl Severity for View {
    fn lev(&self, _limit: f64) -> f64 {
        f64::NAN
    }

    fn layer_second_moment(&self, _limit: f64, _attachment: f64) -> f64 {
        f64::NAN
    }
}

impl Distribution for Kappa {
    /// `xi + alpha (1 - E[y^k]) / k`, with
    /// `E[y^s] = h^-(1+s) Γ(1+s) Γ(1/h) / Γ(1 + s + 1/h)` for `h > 0`,
    /// `Γ(1 + s)` at `h = 0` and
    /// `(-h)^-(1+s) Γ(1+s) Γ(-s - 1/h) / Γ(1 - 1/h)` for `h < 0`. Infinite
    /// where the upper tail is too heavy (`k <= -1`), minus infinity where
    /// the lower one is (`h < 0` and `k >= -1/h`).
    fn mean(&self) -> f64 {
        if !self.is_covered() {
            return f64::NAN;
        }
        if !self.exists(1.0) {
            return if self.k < 0.0 {
                f64::INFINITY
            } else {
                f64::NEG_INFINITY
            };
        }
        self.xi + self.alpha * self.standard_mean()
    }

    /// `alpha² (E[y^(2k)] - E[y^k]²) / k²`, formed without the difference
    /// where `k` is small; infinite where the second moment does not exist
    /// (`2k <= -1`, or `2k >= -1/h` for a negative `h`).
    fn variance(&self) -> f64 {
        let sd = self.std_dev();
        sd * sd
    }

    /// The family's own: `alpha` times the standard deviation at scale 1,
    /// which holds where the variance has left the floats' range.
    fn std_dev(&self) -> f64 {
        if !self.is_covered() {
            return f64::NAN;
        }
        if !self.exists(2.0) {
            return f64::INFINITY;
        }
        self.alpha * self.standard_sd()
    }

    fn cdf(&self, x: f64) -> f64 {
        self.ln_cdf(x).exp()
    }

    /// `-exp_m1(ln F)`, which keeps its digits in the upper tail where
    /// `1 - F` has none.
    fn survival(&self, x: f64) -> f64 {
        -self.ln_cdf(x).exp_m1()
    }

    /// From `ln p`; [`Kappa::quantile_upper`] takes the probability above
    /// the quantile.
    fn quantile(&self, p: f64) -> Result<f64> {
        check_probability(p)?;
        Ok(self.quantile_ln(p.ln()))
    }

    /// The lower end of the support, [`Kappa::lower_bound`].
    fn lower_bound(&self) -> f64 {
        Self::lower_bound(self)
    }
}

/// A kappa distribution with a finite lower end is a loss severity
/// ([`Kappa::is_severity`]), under the rule for a severity that can be
/// negative: `lev` and `stop_loss` are of the loss as it is, and a layer
/// attaches at zero or above, so the layer from zero pays the positive
/// part. Every method is a quadrature of the survival function of the
/// standard distribution (location 0, scale 1), scaled, and NaN for a kappa
/// distribution that is not a severity (no lower end, or a shape above 1).
impl Severity for Kappa {
    /// `E[min(X, limit)] = limit - ∫_lower^limit F(x) dx`, the limit itself
    /// at or below the lower end, and the mean at or above the upper end.
    ///
    /// Up to the median the integral of `F` is taken down from the limit:
    /// `lower + ∫ S` cancels where the lower end lies
    /// far below the losses (a small positive `h`, or a small negative
    /// `k`). Above the median `m` it is the limited value at the median
    /// and `∫_m^limit S`, and not the limit less the integral of an `F`
    /// that is 1 down to the losses, which cancelled for a limit far above
    /// them. The mean is not used, so a limit has its value without one.
    ///
    /// NaN where `(limit - xi) / alpha` is not finite for a finite limit,
    /// or is within the smallest normal number of the lower end, and for a
    /// limit at which the survival function is no longer a normal number
    /// under a tail of `k < -0.9`. A limit within the smallest normal
    /// number above the median is read as the median.
    fn lev(&self, limit: f64) -> f64 {
        if limit.is_nan() || !self.is_severity() {
            return f64::NAN;
        }
        let standard = self.standard();
        let (lower, upper) = (Self::lower_bound(&standard), standard.upper_bound());
        let l = self.reduced(limit);
        if limit.is_finite() && !l.is_finite() {
            return f64::NAN;
        }
        if l <= lower {
            return limit;
        }
        if l >= upper {
            return self.mean();
        }
        let m = self.standard_median();
        if l - m < f64::MIN_POSITIVE {
            return limit - self.part(1, l, true, l - lower);
        }
        if self.k < -LIGHT && !standard.survival(l).is_normal() {
            return f64::NAN;
        }
        let median = self.xi + self.alpha * m;
        median - self.part(1, m, true, m - lower) + self.part(1, m, false, l - m)
    }

    /// `E[(X - retention)⁺] = ∫_retention^upper S(x) dx`, split at the
    /// median when the retention is below it, and `mean - retention` at or
    /// below the lower end, formed as `alpha` times the difference at
    /// scale 1, which keeps its digits under a location far larger than
    /// the scale; infinite with the mean.
    ///
    /// NaN where `(retention - xi) / alpha` is not finite for a finite
    /// retention, and above the lower end where the quadrature would leave
    /// out more than about `1e-12` of the value: a mean that only just
    /// exists (`k < -0.952`, and a `k` nearer zero from a retention up the
    /// tail), and a retention at which the survival function is below
    /// `1e-260` unless the value is zero in floats.
    fn stop_loss(&self, retention: f64) -> f64 {
        if retention.is_nan() || !self.is_severity() {
            return f64::NAN;
        }
        let mean = self.mean();
        if mean == f64::INFINITY {
            return f64::INFINITY;
        }
        let standard = self.standard();
        let r = self.reduced(retention);
        if retention.is_finite() && !r.is_finite() {
            return f64::NAN;
        }
        if r <= Self::lower_bound(&standard) {
            return if r.is_finite() {
                self.alpha * (self.standard_mean() - r)
            } else {
                mean - retention
            };
        }
        let upper = standard.upper_bound();
        if r >= upper {
            return 0.0;
        }
        self.excess_moment(1, r, upper - r)
    }

    /// `∫_a^(a + limit) S(x) dx`, with a negative attachment read as zero.
    fn layer(&self, limit: f64, attachment: f64) -> f64 {
        self.layer_moment(1, limit, attachment)
    }

    /// `2 ∫_a^(a + limit) (x - a) S(x) dx`, with a negative attachment read
    /// as zero.
    fn layer_second_moment(&self, limit: f64, attachment: f64) -> f64 {
        self.layer_moment(2, limit, attachment)
    }

    /// `3 ∫_a^(a + limit) (x - a)² S(x) dx`, with a negative attachment
    /// read as zero; the raw third moment for the unlimited layer from zero
    /// of a loss that is not negative, when it is known.
    fn layer_third_moment(&self, limit: f64, attachment: f64) -> f64 {
        if limit == f64::INFINITY
            && attachment <= 0.0
            && Self::lower_bound(self) >= 0.0
            && let Some(raw) = self.raw_moment(3)
        {
            return raw;
        }
        self.layer_moment(3, limit, attachment)
    }

    /// `VaR(p) + E[(X - VaR(p))⁺] / (1 - p)`; infinite with the mean, and
    /// NaN where the expected excess is ([`Severity::stop_loss`]: a mean
    /// that only just exists, `k < -0.952`).
    fn tvar(&self, p: f64) -> Result<f64> {
        if !(0.0..1.0).contains(&p) {
            return Err(invalid("p", p, "must be in [0, 1)"));
        }
        if !self.is_severity() {
            return Ok(f64::NAN);
        }
        if self.mean() == f64::INFINITY {
            return Ok(f64::INFINITY);
        }
        let var = self.quantile(p)?;
        Ok(var + self.stop_loss(var) / (1.0 - p))
    }

    /// The point where the distribution function leaves zero in floats
    /// (`ln F = -700`) and the median: the survival function is smooth, and
    /// the points are for what integrates it with the crate's shared
    /// quadrature and not with the methods above (the limited fourth
    /// moment behind policy limits, the moments of a truncation). Its
    /// panels are laid out for an integrand that falls from its start, and
    /// from a lower end many scales below the losses it was up to `1.5e-4`
    /// off; from these two points it is not. Empty for a kappa
    /// distribution that is not a severity.
    fn breaks(&self) -> Vec<f64> {
        if !self.is_severity() {
            return Vec::new();
        }
        vec![
            self.quantile_ln(-700.0),
            self.quantile_ln(-std::f64::consts::LN_2),
        ]
    }

    /// `μ³ + 3 μ σ² + skewness σ³`; infinite where `3k <= -1`.
    fn third_moment(&self) -> Option<f64> {
        self.raw_moment(3)
    }

    /// `μ⁴ + 6 μ² σ² + 4 μ skewness σ³ + (excess kurtosis + 3) σ⁴`;
    /// infinite where `4k <= -1`.
    fn fourth_moment(&self) -> Option<f64> {
        self.raw_moment(4)
    }
}

#[cfg(test)]
mod tests {
    use prospicio_core::StreamRng;

    use super::*;
    use crate::evt::Gpd;
    use crate::{Affine, Dist, Grid, Mixture, PolicyLimits, SeverityDist, Truncated};

    const EULER: f64 = prospicio_math::special::EULER_GAMMA;

    fn kappa(xi: f64, alpha: f64, k: f64, h: f64) -> Kappa {
        Kappa::new(xi, alpha, k, h).unwrap()
    }

    /// The distance of `got` from `want` as a part of `want`.
    fn rel(got: f64, want: f64) -> f64 {
        if got == want {
            0.0
        } else {
            (got - want).abs() / want.abs()
        }
    }

    /// Every size of a shape that the tests of this module visit, from the
    /// smallest to the largest that is covered.
    const SIZES: [f64; 8] = [1e-300, 1e-12, 1e-8, 1e-4, 0.2, 1.0, 7.0, 50.0];

    /// Zero and both signs of each size.
    fn shapes() -> Vec<f64> {
        let mut out = vec![0.0];
        for size in SIZES {
            out.extend([size, -size]);
        }
        out
    }

    #[test]
    fn each_parameter_must_be_finite_and_the_scale_positive() {
        assert!(Kappa::new(0.0, 1.0, 0.0, 0.0).is_ok());
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(Kappa::new(bad, 1.0, 0.1, 0.1).is_err());
            assert!(Kappa::new(0.0, bad, 0.1, 0.1).is_err());
            assert!(Kappa::new(0.0, 1.0, bad, 0.1).is_err());
            assert!(Kappa::new(0.0, 1.0, 0.1, bad).is_err());
        }
        assert!(Kappa::new(0.0, 0.0, 0.1, 0.1).is_err());
        assert!(Kappa::new(0.0, -1.0, 0.1, 0.1).is_err());
        let d = kappa(-2.0, 3.0, -0.2, 0.5);
        assert_eq!((d.xi(), d.alpha(), d.k(), d.h()), (-2.0, 3.0, -0.2, 0.5));
        // A probability outside [0, 1] is an error whatever the parameters.
        assert!(d.quantile(1.5).is_err() && d.quantile_upper(-0.1).is_err());
    }

    #[test]
    fn outside_the_covered_range_every_function_is_nan() {
        let outside = [
            kappa(0.0, 1.0, 50.000_001, 0.5),
            kappa(0.0, 1.0, -0.2, -50.5),
            kappa(0.0, 1.0, 9e-301, 1.0),
            kappa(0.0, 1.0, -0.2, -9e-301),
            kappa(0.0, 1.0, 5e-324, 1.0),
            kappa(0.0, 9e-301, -0.2, 0.5),
            kappa(0.0, 1.1e300, -0.2, 0.5),
            kappa(1.1e300, 1.0, -0.2, 0.5),
            kappa(-1.1e300, 1.0, -0.2, 0.5),
        ];
        for d in outside {
            assert!(!d.is_covered() && !d.is_severity(), "{d:?}");
            let values = [
                d.cdf(0.5),
                d.survival(0.5),
                d.ln_pdf(0.5),
                d.quantile(0.5).unwrap(),
                d.quantile_upper(0.5).unwrap(),
                Kappa::lower_bound(&d),
                d.upper_bound(),
                d.mean(),
                d.variance(),
                d.std_dev(),
                d.skewness(),
                d.excess_kurtosis(),
                d.lev(1.0),
                d.stop_loss(1.0),
                d.layer(1.0, 0.5),
                d.layer_second_moment(1.0, 0.5),
                d.sample_one(&mut StreamRng::new(1, 2)),
            ];
            assert!(values.iter().all(|v| v.is_nan()), "{d:?}: {values:?}");
            assert!(d.third_moment().is_none() && d.fourth_moment().is_none());
            let any = Dist::from(d);
            assert!(any.as_severity().is_none() && any.skewness().is_nan());
        }
        // The ends of the range themselves are covered.
        let ends = [
            kappa(1e300, 1e300, 50.0, -50.0),
            kappa(-1e300, 1e-300, 1e-300, -1e-300),
            kappa(0.0, 1.0, -50.0, 50.0),
            kappa(0.0, 1.0, -1e-300, 1e-300),
        ];
        for d in ends {
            assert!(d.is_covered(), "{d:?}");
            assert!(!d.cdf(d.xi()).is_nan() && !d.mean().is_nan(), "{d:?}");
            assert!(!d.quantile(0.5).unwrap().is_nan(), "{d:?}");
        }
    }

    #[test]
    fn the_ends_of_the_support_are_hoskings() {
        // Hosking (1994), page 253.
        let (xi, alpha) = (-2.0, 3.0);
        for k in shapes() {
            for h in shapes() {
                let d = kappa(xi, alpha, k, h);
                let lower = if h > 0.0 {
                    if k == 0.0 {
                        xi + alpha * h.ln()
                    } else {
                        xi + alpha * -(-k * h.ln()).exp_m1() / k
                    }
                } else if k < 0.0 {
                    xi + alpha / k
                } else {
                    f64::NEG_INFINITY
                };
                let upper = if k > 0.0 {
                    xi + alpha / k
                } else {
                    f64::INFINITY
                };
                let (low, high) = (Kappa::lower_bound(&d), d.upper_bound());
                assert!(rel(low, lower) < 1e-13, "{k} {h}: {low} {lower}");
                assert!(rel(high, upper) < 1e-13, "{k} {h}: {high} {upper}");
                // The quantiles at 0 and 1 are the same numbers, bit for bit,
                // from either probability.
                assert_eq!(d.quantile(0.0).unwrap().to_bits(), low.to_bits());
                assert_eq!(d.quantile(1.0).unwrap().to_bits(), high.to_bits());
                assert_eq!(d.quantile_upper(1.0).unwrap().to_bits(), low.to_bits());
                assert_eq!(d.quantile_upper(0.0).unwrap().to_bits(), high.to_bits());
                assert_eq!(Distribution::lower_bound(&d).to_bits(), low.to_bits());
                // Clear of a finite end, on its far side: a part in a
                // thousand of its size, or of the scale.
                if low.is_finite() {
                    let x = low - 1e-3 * low.abs().max(alpha);
                    assert_eq!((d.cdf(x), d.survival(x)), (0.0, 1.0), "{k} {h}");
                    assert_eq!(d.ln_pdf(x), f64::NEG_INFINITY);
                }
                if high.is_finite() {
                    let x = high + 1e-3 * high.abs().max(alpha);
                    assert_eq!((d.cdf(x), d.survival(x)), (1.0, 0.0), "{k} {h}");
                    assert_eq!(d.ln_pdf(x), f64::NEG_INFINITY);
                }
                assert_eq!(d.cdf(f64::NEG_INFINITY), 0.0, "{k} {h}");
                assert_eq!(d.cdf(f64::INFINITY), 1.0, "{k} {h}");
                assert_eq!(d.survival(f64::INFINITY), 0.0, "{k} {h}");
                assert!(d.cdf(f64::NAN).is_nan() && d.ln_pdf(f64::NAN).is_nan());
            }
        }
    }

    #[test]
    fn the_distribution_function_and_the_quantile_are_inverse() {
        // Over every sign of the two shapes and every size from 1e-300 to
        // 50. `F(Q(p)) = p` is asserted where the rounding of `x = Q(p)`
        // cannot move it far: with `e = |x| f(x) / F(x)`, the relative
        // change of `F` for one of `x`, where `e <= 100`; and the same for
        // the survival function at the quantile from the probability
        // above. Both to 1e-12. A quantile that rounds to an end of the
        // support, where the density is given as zero, is left out too.
        let below = [1e-300, 1e-20, 1e-6, 0.01, 0.2, 0.5, 0.8, 0.99];
        let above = [1e-300, 1e-20, 1e-6, 0.01, 0.2];
        let (mut checked, mut skipped) = (0, 0);
        for k in shapes() {
            for h in shapes() {
                let d = kappa(0.0, 1.0, k, h);
                for p in below {
                    let x = d.quantile(p).unwrap();
                    let e = x.abs() * d.ln_pdf(x).exp() / p;
                    let at_end = d.ln_pdf(x) == f64::NEG_INFINITY;
                    if !x.is_finite() || at_end || e.is_nan() || e > 100.0 {
                        skipped += 1;
                        continue;
                    }
                    assert!(rel(d.cdf(x), p) < 1e-12, "{k} {h} {p}: {}", d.cdf(x));
                    checked += 1;
                }
                for u in above {
                    let x = d.quantile_upper(u).unwrap();
                    let e = x.abs() * d.ln_pdf(x).exp() / u;
                    let at_end = d.ln_pdf(x) == f64::NEG_INFINITY;
                    if !x.is_finite() || at_end || e.is_nan() || e > 100.0 {
                        skipped += 1;
                        continue;
                    }
                    assert!(
                        rel(d.survival(x), u) < 1e-12,
                        "{k} {h} {u}: {}",
                        d.survival(x)
                    );
                    checked += 1;
                }
            }
        }
        // Two thirds of the 3,757 points are well conditioned and finite.
        assert!(checked >= 2400, "{checked} {skipped}");
    }

    #[test]
    fn a_shape_near_zero_is_near_its_limit() {
        // The quantile and the distribution function are continuous in each
        // shape at zero, with a slope of order 1: at a shape of 1e-12 they
        // are within 1e-10 of the limit, and at 1e-300 within rounding. The
        // direct form (1 - F^h) / h has lost six digits by h = 1e-10.
        let probabilities = [0.001, 0.1, 0.5, 0.9, 0.999];
        for (tiny, tolerance) in [(1e-12, 1e-10), (1e-300, 1e-14)] {
            for sign in [1.0, -1.0] {
                for other in [-0.2, 0.0, 0.3] {
                    let zero_h = kappa(0.0, 1.0, other, 0.0);
                    let near_h = kappa(0.0, 1.0, other, sign * tiny);
                    let zero_k = kappa(0.0, 1.0, 0.0, other);
                    let near_k = kappa(0.0, 1.0, sign * tiny, other);
                    for p in probabilities {
                        for (near, zero) in [(near_h, zero_h), (near_k, zero_k)] {
                            let (a, b) = (near.quantile(p).unwrap(), zero.quantile(p).unwrap());
                            assert!((a - b).abs() < tolerance * (1.0 + b.abs()), "{near:?} {p}");
                            let (a, b) = (near.cdf(b), zero.cdf(b));
                            assert!((a - b).abs() < tolerance, "{near:?} {p}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn products_that_leave_the_floats_range_are_formed_in_logarithms() {
        use std::f64::consts::LN_10;
        // w overflows under a negative h: F = (1 + 50 e^1000)^(-1/50), which
        // is exp(-(1000 + ln 50) / 50) to the last digit; from w it was 0.
        let d = kappa(0.0, 1.0, 0.0, -50.0);
        let want = (-(1000.0 + 50f64.ln()) / 50.0).exp();
        assert!(rel(d.cdf(-1000.0), want) < 1e-13, "{}", d.cdf(-1000.0));
        // F^h overflows and y^k does not: y = (1e15000 - 1) / 50, and
        // z = -(y^0.01 - 1) / 0.01.
        let d = kappa(0.0, 1.0, 0.01, -50.0);
        let ln_y = 300.0 * 50.0 * LN_10 - 50f64.ln();
        let want = -(0.01 * ln_y).exp_m1() / 0.01;
        let got = d.quantile(1e-300).unwrap();
        assert!(rel(got, want) < 1e-12, "{got} {want}");
        // y^k overflows and y^k / k does not: k ln y is between 709.78 and
        // 713.7 for k = 50.
        let d = kappa(0.0, 1.0, 50.0, -50.0);
        let p: f64 = 0.6957;
        let ln_y = ((-50.0 * p.ln()).exp_m1() / 50.0).ln();
        let c = 50.0 * ln_y;
        assert!(c > 709.8 && c < 713.6 && c.exp_m1().is_infinite(), "{c}");
        let want = -(c - 50f64.ln()).exp();
        let got = d.quantile(p).unwrap();
        assert!(got.is_finite() && rel(got, want) < 1e-11, "{got} {want}");
        // (x - xi) / alpha overflows: z = 1e310 at k = -50 and h = 1, where
        // S = (1 + 50 z)^(-1/50) = exp(-(ln 50 + 310 ln 10) / 50).
        let d = kappa(0.0, 1e-300, -50.0, 1.0);
        let want = (-(50f64.ln() + 310.0 * LN_10) / 50.0).exp();
        assert!(rel(d.survival(1e10), want) < 1e-13, "{}", d.survival(1e10));
        // k z overflows with z finite: z = 1e307.
        let d = kappa(0.0, 1e-297, -50.0, 1.0);
        let want = (-(50f64.ln() + 307.0 * LN_10) / 50.0).exp();
        assert!(rel(d.survival(1e10), want) < 1e-13, "{}", d.survival(1e10));
        // And beyond the end of a positive k the answer is the end's.
        let d = kappa(0.0, 1e-300, 50.0, 1.0);
        assert_eq!((d.cdf(1e10), d.cdf(-1e10)), (1.0, 0.0));
        // x - xi itself overflows.
        let d = kappa(-1e300, 1e300, -0.2, 1.0);
        let x = f64::MAX;
        assert!((x - d.xi()).is_infinite());
        let z = x / 1e300 + 1.0;
        let want = (-(0.2 * z).ln_1p() / 0.2).exp();
        assert!(rel(d.survival(x), want) < 1e-13, "{}", d.survival(x));
        // k z below the smallest normal number: with h = 1, F = 1 - e^-z,
        // which is the exponential of a logarithm near -46 and right to
        // its rounding, 4e-15, where ln(1 - k z) / k from the subnormal
        // product is 5e-4 off.
        let d = kappa(0.0, 1.0, 1e-300, 1.0);
        assert!(rel(d.cdf(1e-20), 1e-20) < 1e-13, "{}", d.cdf(1e-20));
        let d = kappa(0.0, 1.0, -1e-300, 1.0);
        assert!(rel(d.cdf(1e-20), 1e-20) < 1e-13, "{}", d.cdf(1e-20));
        // h w below the smallest normal number: S = 1 - exp(-w) with
        // w = e^-50.
        for h in [1e-300, -1e-300] {
            let d = kappa(0.0, 1.0, 0.0, h);
            let w = (-50f64).exp();
            assert!(rel(d.survival(50.0), -(-w).exp_m1()) < 1e-13, "{h}");
        }
        // h ln F below the smallest normal number, or zero: the quantile is
        // that of h = 0, bit for bit.
        let zero = kappa(0.0, 1.0, -0.2, 0.0);
        for h in [1e-300, -1e-300] {
            let d = kappa(0.0, 1.0, -0.2, h);
            for u in [1e-10, 1e-30] {
                let (a, b) = (
                    d.quantile_upper(u).unwrap(),
                    zero.quantile_upper(u).unwrap(),
                );
                assert_eq!(a.to_bits(), b.to_bits(), "{h} {u}");
            }
        }
        // k ln y below the smallest normal number: that of k = 0.
        let zero = kappa(0.0, 1.0, 0.0, 0.0);
        let d = kappa(0.0, 1.0, 1e-300, 0.0);
        let p = (-1.0f64 - 1e-12).exp();
        assert!((d.k() * d.ln_y(p.ln())).abs() < f64::MIN_POSITIVE);
        assert_eq!(
            d.quantile(p).unwrap().to_bits(),
            zero.quantile(p).unwrap().to_bits()
        );
    }

    #[test]
    fn location_and_scale_move_and_stretch_the_distribution() {
        // By a power of two the scale is exact, and the location is where
        // the standard quantile is zero.
        let standard = kappa(0.0, 1.0, -0.2, 0.5);
        let scale = 2f64.powi(900);
        for (xi, alpha) in [
            (0.0, scale),
            (0.0, 1.0 / scale),
            (-1e300, scale),
            (1e300, 1.0),
        ] {
            let d = kappa(xi, alpha, -0.2, 0.5);
            for p in [0.01, 0.3, 0.9] {
                let z = standard.quantile(p).unwrap();
                let x = d.quantile(p).unwrap();
                assert_eq!(x.to_bits(), (xi + alpha * z).to_bits());
                if xi == 0.0 {
                    assert_eq!(d.cdf(x).to_bits(), standard.cdf(z).to_bits());
                    assert!((d.ln_pdf(x) - (standard.ln_pdf(z) - alpha.ln())).abs() < 1e-12);
                }
            }
            assert_eq!(d.mean().to_bits(), (xi + alpha * standard.mean()).to_bits());
            assert_eq!(
                d.std_dev().to_bits(),
                (alpha * standard.std_dev()).to_bits()
            );
            assert_eq!(d.skewness().to_bits(), standard.skewness().to_bits());
            assert_eq!(
                d.excess_kurtosis().to_bits(),
                standard.excess_kurtosis().to_bits()
            );
        }
        // A location of 1e300 under a scale of 1: every quantile is the
        // location to the last digit, and the distribution function at it
        // is that of the standard distribution at zero.
        let d = kappa(1e300, 1.0, -0.2, 0.5);
        assert_eq!(d.cdf(1e300).to_bits(), standard.cdf(0.0).to_bits());
    }

    #[test]
    fn the_standard_deviation_holds_where_the_variance_leaves_the_range() {
        let standard = kappa(0.0, 1.0, 0.1, 0.5);
        let large = kappa(0.0, 1e300, 0.1, 0.5);
        assert_eq!(large.variance(), f64::INFINITY);
        assert!(rel(large.std_dev(), 1e300 * standard.std_dev()) < 1e-13);
        let small = kappa(0.0, 1e-300, 0.1, 0.5);
        assert_eq!(small.variance(), 0.0);
        assert!(rel(small.std_dev(), 1e-300 * standard.std_dev()) < 1e-13);
        // Through the enum and the severity wrapper as well.
        let any = Dist::from(large);
        assert_eq!(any.std_dev().to_bits(), large.std_dev().to_bits());
        let severity = SeverityDist::try_from(any).unwrap();
        assert_eq!(severity.std_dev().to_bits(), large.std_dev().to_bits());
    }

    /// The mean, the standard deviation, the skewness and the excess
    /// kurtosis of the generalised Pareto distribution with location 0,
    /// scale 1 and Hosking's shape `k` (the shape `-k` of the extreme value
    /// literature): `1 / (1 + k)`, `1 / ((1 + k) sqrt(1 + 2k))`,
    /// `2 (1 - k) sqrt(1 + 2k) / (1 + 3k)` and
    /// `3 (1 + 2k) (3 - k + 2k²) / ((1 + 3k) (1 + 4k)) - 3`.
    fn pareto_moments(k: f64) -> [f64; 4] {
        let root = (1.0 + 2.0 * k).sqrt();
        [
            1.0 / (1.0 + k),
            1.0 / ((1.0 + k) * root),
            2.0 * (1.0 - k) * root / (1.0 + 3.0 * k),
            3.0 * (1.0 + 2.0 * k) * (3.0 - k + 2.0 * k * k) / ((1.0 + 3.0 * k) * (1.0 + 4.0 * k))
                - 3.0,
        ]
    }

    #[test]
    fn at_h_one_the_moments_are_the_generalised_paretos() {
        // Every route of the moments at h = 1, against closed forms that
        // hold no gamma function: a short argument and a long one, the
        // quadrature of the quantile function (|k| up to 1) and the closed
        // raw moments (a heavy tail, and a large k), and shapes from the
        // smallest to the largest.
        let ks = [
            -0.2499, -0.24, -0.2, -0.1, -0.06, -0.04, -1e-3, -1e-8, -1e-12, -1e-300, 0.0, 1e-300,
            1e-12, 1e-8, 1e-3, 0.04, 0.06, 0.1, 0.15, 0.3, 0.9, 1.0, 1.1, 5.0, 50.0,
        ];
        for k in ks {
            let d = kappa(0.0, 1.0, k, 1.0);
            let [mean, sd, skew, kurt] = pareto_moments(k);
            assert!(rel(d.mean(), mean) < 1e-12, "{k}: mean {}", d.mean());
            assert!(rel(d.std_dev(), sd) < 1e-12, "{k}: sd {}", d.std_dev());
            assert!(rel(d.variance(), sd * sd) < 1e-12, "{k}");
            let got = d.skewness();
            assert!(
                (got - skew).abs() < 1e-10 * skew.abs().max(1.0),
                "{k}: skew {got} {skew}"
            );
            let got = d.excess_kurtosis();
            assert!(
                (got - kurt).abs() < 1e-10 * kurt.abs().max(1.0),
                "{k}: kurt {got} {kurt}"
            );
            // The enum's statistics are the family's.
            let any = Dist::from(d);
            assert_eq!(any.skewness().to_bits(), d.skewness().to_bits());
            assert_eq!(
                any.excess_kurtosis().to_bits(),
                d.excess_kurtosis().to_bits()
            );
        }
    }

    #[test]
    fn the_gumbel_the_logistic_and_the_generalised_logistic_have_their_moments() {
        use std::f64::consts::PI;
        // Gumbel (h = 0, k = 0): mean γ, variance π²/6, skewness
        // 12 sqrt(6) ζ(3) / π³, excess kurtosis 12/5.
        let g = kappa(0.0, 1.0, 0.0, 0.0);
        let zeta3 = 1.202_056_903_159_594_2;
        assert!(rel(g.mean(), EULER) < 1e-13);
        assert!(rel(g.std_dev(), PI / 6f64.sqrt()) < 1e-13);
        assert!((g.skewness() - 12.0 * 6f64.sqrt() * zeta3 / PI.powi(3)).abs() < 1e-11);
        assert!((g.excess_kurtosis() - 2.4).abs() < 1e-11);
        // Logistic (h = -1, k = 0): mean 0, variance π²/3, skewness 0,
        // excess kurtosis 6/5.
        let l = kappa(0.0, 1.0, 0.0, -1.0);
        assert!(l.mean().abs() < 1e-13);
        assert!(rel(l.std_dev(), PI / 3f64.sqrt()) < 1e-13);
        assert!(l.skewness().abs() < 1e-11);
        assert!((l.excess_kurtosis() - 1.2).abs() < 1e-11);
        // Generalised logistic (h = -1): E[y^s] = Γ(1 + s) Γ(1 - s)
        // = π s / sin(π s), with no gamma function.
        let g = |s: f64| PI * s / (PI * s).sin();
        for k in [-0.2, -0.1, 0.1, 0.2] {
            let d = kappa(0.0, 1.0, k, -1.0);
            let (m1, m2) = (g(k), g(2.0 * k));
            assert!(rel(d.mean(), (1.0 - m1) / k) < 1e-12, "{k}");
            assert!(
                rel(d.std_dev(), (m2 - m1 * m1).sqrt() / k.abs()) < 1e-12,
                "{k}"
            );
            let (m3, m4) = (g(3.0 * k), g(4.0 * k));
            let v = m2 - m1 * m1;
            let skew = -k.signum() * (m3 - 3.0 * m1 * m2 + 2.0 * m1.powi(3)) / v.powf(1.5);
            let kurt = (m4 - 4.0 * m1 * m3 + 6.0 * m1 * m1 * m2 - 3.0 * m1.powi(4)) / (v * v) - 3.0;
            assert!(
                (d.skewness() - skew).abs() < 1e-9 * skew.abs().max(1.0),
                "{k}"
            );
            assert!(
                (d.excess_kurtosis() - kurt).abs() < 1e-9 * kurt.abs().max(1.0),
                "{k}"
            );
        }
    }

    #[test]
    fn the_moments_are_continuous_at_a_shape_of_zero() {
        // At a shape of 1e-300 every statistic is that of the limit to
        // rounding, and at 1e-8 within 1e-6 of it (the slope is of order 1).
        let stats = |d: &Kappa| [d.mean(), d.std_dev(), d.skewness(), d.excess_kurtosis()];
        for other in [-0.2, -1e-3, 0.0, 0.3, 2.0] {
            for (tiny, tolerance) in [(1e-300, 1e-12), (1e-8, 1e-6)] {
                for sign in [1.0, -1.0] {
                    let pairs = [
                        (
                            kappa(0.0, 1.0, other, sign * tiny),
                            kappa(0.0, 1.0, other, 0.0),
                        ),
                        (
                            kappa(0.0, 1.0, sign * tiny, other),
                            kappa(0.0, 1.0, 0.0, other),
                        ),
                    ];
                    for (near, zero) in pairs {
                        for (a, b) in stats(&near).into_iter().zip(stats(&zero)) {
                            if b.is_nan() {
                                assert!(a.is_nan(), "{near:?}");
                            } else {
                                assert!(
                                    (a - b).abs() < tolerance * b.abs().max(1.0),
                                    "{near:?}: {a} {b}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn the_moments_cease_to_exist_at_hoskings_orders() {
        // The moment of order r exists for r k > -1 and, under a negative
        // h, for r k < -1/h. Just inside each boundary the statistic of
        // that order is finite and large; at it and just outside, the mean
        // is infinite with the sign of the heavy tail, the standard
        // deviation infinite and the shape statistics NaN.
        let stat = |d: &Kappa, r: i32| match r {
            1 => d.mean(),
            2 => d.std_dev(),
            3 => d.skewness(),
            _ => d.excess_kurtosis(),
        };
        let missing = |v: f64, r: i32, sign: f64| match r {
            1 => v == sign * f64::INFINITY,
            2 => v == f64::INFINITY,
            _ => v.is_nan(),
        };
        for r in 1..=4 {
            let edge = -1.0 / f64::from(r);
            // The upper tail of a negative k, under every sign of h.
            for h in [-1.0, 0.0, 1.0] {
                let inside = kappa(0.0, 1.0, edge * (1.0 - 1e-9), h);
                let v = stat(&inside, r);
                assert!(v.is_finite() && v.abs() > 1e3, "{r} {h}: {v}");
                for k in [edge, edge * (1.0 + 1e-9), 2.0 * edge] {
                    let v = stat(&kappa(0.0, 1.0, k, h), r);
                    assert!(missing(v, r, 1.0), "{r} {h} {k}: {v}");
                }
                // The orders below it are not touched.
                for lower in 1..r {
                    let v = stat(&kappa(0.0, 1.0, edge, h), lower);
                    assert!(v.is_finite(), "{r} {lower} {h}: {v}");
                }
            }
            // The lower tail of a positive k under h = -2: r k < 1/2.
            let edge = 0.5 / f64::from(r);
            let inside = kappa(0.0, 1.0, edge * (1.0 - 1e-9), -2.0);
            let v = stat(&inside, r);
            assert!(v.is_finite() && v.abs() > 1e3, "{r}: {v}");
            for k in [edge, edge * (1.0 + 1e-9), 2.0 * edge] {
                let v = stat(&kappa(0.0, 1.0, k, -2.0), r);
                assert!(missing(v, r, -1.0), "{r} {k}: {v}");
            }
        }
        // At h = 1 the mean just inside is 1 / (1 + k).
        let k = -1.0 + 1e-9;
        assert!(rel(kappa(0.0, 1.0, k, 1.0).mean(), 1.0 / (1.0 + k)) < 1e-12);
        // With k >= 0 and h >= 0 every moment exists.
        let d = kappa(0.0, 1.0, 50.0, 50.0);
        assert!((1..=4).all(|r| stat(&d, r).is_finite()));
    }

    #[test]
    fn every_shape_statistic_whose_moment_exists_has_a_value() {
        // Over 57 values of each shape (zero and both signs of 28 sizes
        // from 1e-300 to 50), no skewness or excess kurtosis whose moment
        // exists is NaN: the quadrature's check of its first two moments
        // passes wherever the quadrature is used, and the closed raw
        // moments do not cancel where it is not.
        let sizes = [
            1e-300, 1e-12, 1e-6, 1e-3, 0.01, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.24, 0.3, 0.33,
            0.4, 0.5, 0.7, 0.9, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 35.0, 50.0,
        ];
        let mut values = vec![0.0];
        for size in sizes {
            values.extend([size, -size]);
        }
        let mut count = 0;
        for &k in &values {
            for &h in &values {
                let d = kappa(0.0, 1.0, k, h);
                if d.exists(3.0) {
                    assert!(d.skewness().is_finite(), "{k} {h}");
                    count += 1;
                }
                if d.exists(4.0) {
                    assert!(d.excess_kurtosis().is_finite(), "{k} {h}");
                    count += 1;
                }
            }
        }
        assert!(count > 4000, "{count}");
    }

    #[test]
    fn the_distribution_function_and_the_quantile_are_monotone_to_rounding() {
        // For a positive h the distribution function changes its form
        // where h w = 1/2, which is at 1 - k z = (2h)^-k. Over 4,000
        // arguments half a unit in the last place apart across that
        // point it steps back by at most 4.4 units in the last place
        // (h = 0.3), and by 1 or less at h = 1; the test allows 20.
        for (k, h) in [
            (0.0, 1.0),
            (0.0, 0.3),
            (-0.2, 5.0),
            (0.3, 1.0),
            (0.3, 0.3),
            (-0.2, 50.0),
        ] {
            let d = kappa(0.0, 1.0, k, h);
            let l: f64 = (2.0 * h).ln();
            let z = if k == 0.0 { l } else { -(-k * l).exp_m1() / k };
            let at = |i: i32| d.cdf(z + f64::from(i) * z.abs() * f64::EPSILON * 0.5);
            let mut last = at(-2001);
            for i in -2000..2000 {
                let f = at(i);
                assert!(
                    last - f <= 20.0 * f64::EPSILON * f,
                    "{k} {h} {i}: {last} {f}"
                );
                last = f;
            }
        }
        // The quantile, over 199 probabilities and 200 neighbours of each
        // a unit in the last place apart, steps back by at most 2 units in
        // the last place of the scale; the test allows 8.
        for (k, h) in [
            (0.0, 1.0),
            (-0.2, 1.0),
            (0.3, 0.5),
            (0.0, -1.0),
            (0.3, -2.0),
            (-0.2, 2.0),
        ] {
            let d = kappa(0.0, 1.0, k, h);
            for j in 1..200 {
                let p = f64::from(j) / 200.0;
                let mut last = d.quantile(p).unwrap();
                for i in 1..200 {
                    let q = d.quantile(p + f64::from(i) * p * f64::EPSILON).unwrap();
                    assert!(
                        last - q <= 8.0 * f64::EPSILON,
                        "{k} {h} {p} {i}: {last} {q}"
                    );
                    last = q;
                }
            }
        }
    }

    #[test]
    fn the_density_is_the_slope_of_the_distribution_function() {
        let cases = [
            (-0.2, -1.0),
            (0.3, -0.5),
            (-0.2, 0.0),
            (-0.2, 0.5),
            (0.0, 0.5),
            (0.3, 1.0),
            (0.0, 0.0),
        ];
        for (k, h) in cases {
            let d = kappa(-2.0, 3.0, k, h);
            for p in [0.05, 0.3, 0.6, 0.95] {
                let x = d.quantile(p).unwrap();
                let step = 1e-5;
                let slope = (d.cdf(x + step) - d.cdf(x - step)) / (2.0 * step);
                assert!(rel(d.ln_pdf(x).exp(), slope) < 1e-8, "{k} {h} {p}");
            }
        }
        // f = F^(1 - h) (1 - k z)^(1/k - 1) / alpha at a point, by hand:
        // k = 0.5, h = 2, z = 1: w = 0.25, F = sqrt(0.5), and
        // f = F^-1 * 0.5 / 3.
        let d = kappa(-2.0, 3.0, 0.5, 2.0);
        let want = 0.5f64.sqrt().recip() * 0.5 / 3.0;
        assert!(rel(d.ln_pdf(1.0).exp(), want) < 1e-13);
    }

    #[test]
    fn draws_are_the_quantiles_of_the_uniforms() {
        let d = kappa(-2.0, 3.0, 0.1, 0.5);
        let (mut drawn, mut uniforms) = (StreamRng::new(1338, 4), StreamRng::new(1338, 4));
        let draws = d.sample(&mut drawn, 20_000);
        for &x in &draws {
            let q = d.quantile(uniforms.next_open01()).unwrap();
            assert_eq!(x.to_bits(), q.to_bits());
        }
        let mut one = StreamRng::new(1338, 4);
        assert_eq!(d.sample_one(&mut one).to_bits(), draws[0].to_bits());
        let any = Dist::from(d);
        let again = any.sample(&mut StreamRng::new(1338, 4), 20_000);
        assert_eq!(again, draws);
        let (low, high) = (Kappa::lower_bound(&d), d.upper_bound());
        assert!(draws.iter().all(|&x| x > low && x < high));
        let mean = draws.iter().sum::<f64>() / draws.len() as f64;
        assert!((mean - d.mean()).abs() < 4.0 * d.std_dev() / (draws.len() as f64).sqrt());
    }

    #[test]
    fn at_h_one_the_severity_is_the_generalised_pareto_from_its_location() {
        // The generalised Pareto from a location of either sign has closed
        // limited values, layers and raw moments of the loss as it is; the
        // kappa's are quadratures of its survival function.
        let near =
            |got: f64, want: f64| got == want || (got - want).abs() < 1e-8 * want.abs().max(1.0);
        for (xi, alpha) in [(-2.0, 3.0), (5.0, 2.0), (0.0, 1.0)] {
            for k in [-0.15, 0.0, 0.3] {
                let d = kappa(xi, alpha, k, 1.0);
                let g = Gpd::new(-k, alpha).unwrap().shifted(xi).unwrap();
                assert!(d.is_severity());
                for limit in [-3.0, -1.0, 0.0, 0.5, 2.0, 6.0, 30.0, f64::INFINITY] {
                    assert!(near(d.lev(limit), g.lev(limit)), "{xi} {k} lev {limit}");
                    assert!(
                        near(d.stop_loss(limit), g.stop_loss(limit)),
                        "{xi} {k} excess {limit}"
                    );
                }
                for a in [-1.0, 0.0, 1.0, 4.0, 7.0] {
                    for l in [0.5, 3.0, 1e-5, f64::INFINITY] {
                        assert!(
                            near(d.layer(l, a), g.layer(l, a)),
                            "{xi} {k} layer {l} xs {a}"
                        );
                        assert!(
                            near(d.layer_second_moment(l, a), g.layer_second_moment(l, a)),
                            "{xi} {k} second {l} xs {a}"
                        );
                        assert!(
                            near(d.layer_third_moment(l, a), g.layer_third_moment(l, a)),
                            "{xi} {k} third {l} xs {a}"
                        );
                    }
                }
                assert!(near(d.third_moment().unwrap(), g.third_moment().unwrap()));
                assert!(near(d.fourth_moment().unwrap(), g.fourth_moment().unwrap()));
                assert!(near(d.tvar(0.9).unwrap(), Severity::tvar(&g, 0.9).unwrap()));
            }
        }
        // A tail too heavy for the moment: infinite, as the family's.
        let d = kappa(1.0, 1.0, -0.4, 1.0);
        assert_eq!(d.third_moment(), Some(f64::INFINITY));
        assert_eq!(d.fourth_moment(), Some(f64::INFINITY));
        assert_eq!(d.layer_third_moment(f64::INFINITY, 2.0), f64::INFINITY);
        assert!(d.layer_second_moment(f64::INFINITY, 2.0).is_finite());
        let d = kappa(1.0, 1.0, -0.6, 1.0);
        assert_eq!(d.layer_second_moment(f64::INFINITY, 2.0), f64::INFINITY);
        assert!(d.layer_second_moment(10.0, 2.0).is_finite());
        let d = kappa(1.0, 1.0, -1.5, 1.0);
        assert_eq!(d.stop_loss(3.0), f64::INFINITY);
        assert_eq!(d.layer(f64::INFINITY, 3.0), f64::INFINITY);
        assert_eq!(d.lev(f64::INFINITY), f64::INFINITY);
        assert!(d.lev(3.0).is_finite() && d.tvar(0.5).unwrap() == f64::INFINITY);
    }

    #[test]
    fn the_severity_methods_are_of_the_loss_as_it_is() {
        // A kappa that is no generalised Pareto, from a negative lower end
        // (-3.94) and from a positive one, bounded above and not.
        for d in [
            kappa(-2.0, 3.0, -0.2, 0.5),
            kappa(1000.0, 400.0, -0.1, 0.5),
            kappa(2.0, 3.0, 0.3, 0.8),
            kappa(1.0, 2.0, -0.3, -1.5),
        ] {
            assert!(d.is_severity(), "{d:?}");
            let (low, high) = (Kappa::lower_bound(&d), d.upper_bound());
            let (mean, sd) = (d.mean(), d.std_dev());
            // At or below the lower end.
            assert_eq!(d.lev(low - 1.0), low - 1.0);
            assert!(rel(d.stop_loss(low - 1.0), mean - low + 1.0) < 1e-13);
            assert_eq!(d.lev(f64::INFINITY).to_bits(), mean.to_bits());
            for p in [0.01, 0.2, 0.5, 0.9, 0.999] {
                let x = d.quantile(p).unwrap();
                // The two parts of the mean.
                let sum = d.lev(x) + d.stop_loss(x);
                assert!((sum - mean).abs() < 1e-8 * sd, "{d:?} {p}: {sum} {mean}");
                // A layer is a difference of two expected excesses, from an
                // attachment that is not negative.
                let a = x.max(0.0);
                let layer = d.layer(sd, a);
                let want = d.stop_loss(a) - d.stop_loss(a + sd);
                assert!(
                    (layer - want).abs() < 1e-8 * sd,
                    "{d:?} {p}: {layer} {want}"
                );
                // A negative attachment is read as zero.
                assert_eq!(d.layer(sd, -5.0).to_bits(), d.layer(sd, 0.0).to_bits());
                // The second moment of a layer is below its width times
                // its mean, and above the square of its mean.
                let second = d.layer_second_moment(sd, a);
                assert!(second <= sd * layer * (1.0 + 1e-9) && second >= layer * layer);
            }
            if high.is_finite() {
                assert_eq!(d.stop_loss(high + 1.0), 0.0);
                assert_eq!(d.layer(1.0, high.max(0.0) + 1.0), 0.0);
                assert!((d.lev(high + 1.0) - mean).abs() < 1e-8 * sd);
            }
            // The raw third and fourth moments against the survival
            // function integrated from the lower end: E[(X - low)^j].
            let shifted = |j: i32| survival_moment(&d, j, low, high - low, None);
            let (y1, y2, y3, y4) = (mean - low, shifted(2), shifted(3), shifted(4));
            let third = low.powi(3) + 3.0 * low * low * y1 + 3.0 * low * y2 + y3;
            let fourth =
                low.powi(4) + 4.0 * low.powi(3) * y1 + 6.0 * low * low * y2 + 4.0 * low * y3 + y4;
            if d.exists(3.0) {
                let got = d.third_moment().unwrap();
                assert!(
                    (got - third).abs() < 1e-8 * (y3 + low.abs().powi(3)),
                    "{d:?}: {got} {third}"
                );
            }
            if d.exists(4.0) {
                let got = d.fourth_moment().unwrap();
                assert!(
                    (got - fourth).abs() < 1e-8 * (y4 + low.powi(4)),
                    "{d:?}: {got} {fourth}"
                );
            }
        }
    }

    #[test]
    fn the_severity_methods_hold_at_the_ends_of_their_range() {
        // Over every severity among shapes of zero and of 1e-300 to 1 in
        // size: the limited value is the limit less the integral of F below
        // it and the expected excess the integral of S above it, so the
        // error of their sum against the mean is measured against those
        // two integrals, from the 1e-6 quantile to that of 1 - 1e-9. The
        // worst found is 1e-15. A lower end far below the losses (-3e90
        // at h = 1e-300 with k = 0.3, -1e12 at k = -1e-12) costs nothing
        // there; arguments further out are in the tests of a limit far
        // above the losses and of a retention far below them.
        let sizes = [1e-300, 1e-12, 1e-4, 0.05, 0.3, 0.7, 1.0];
        let mut values = vec![0.0];
        for size in sizes {
            values.extend([size, -size]);
        }
        let mut count = 0;
        for &k in &values {
            for &h in &values {
                let d = kappa(0.0, 1.0, k, h);
                let mean = d.mean();
                if !d.is_severity() || !mean.is_finite() {
                    continue;
                }
                for p in [1e-6, 0.001, 0.2, 0.5, 0.9, 0.999, 1.0 - 1e-9] {
                    let x = d.quantile(p).unwrap();
                    let (lev, excess) = (d.lev(x), d.stop_loss(x));
                    let rounding = 16.0 * f64::EPSILON * (x.abs() + mean.abs());
                    let allowed = 1e-10 * ((x - lev) + excess) + rounding;
                    assert!(
                        (lev + excess - mean).abs() <= allowed,
                        "{k} {h} {p}: {lev} {excess} {mean}"
                    );
                    count += 1;
                }
                // Location and scale: by a power of two the methods scale
                // exactly, since they integrate the standard distribution
                // (unless the scale takes the lower end out of the floats'
                // range, which ends the severity).
                let scale = 2f64.powi(990);
                for alpha in [scale, 1.0 / scale] {
                    let moved = kappa(0.0, alpha, k, h);
                    if !moved.is_severity() {
                        continue;
                    }
                    let x = d.quantile(0.7).unwrap();
                    assert_eq!(moved.lev(alpha * x).to_bits(), (alpha * d.lev(x)).to_bits());
                    assert_eq!(
                        moved.stop_loss(alpha * x).to_bits(),
                        (alpha * d.stop_loss(x)).to_bits()
                    );
                }
                // A location of 1e300 in size under a scale of 1e300: the
                // limited value to the rounding of the location, and the
                // expected excess, which the location does not enter, to
                // what the rounding of the argument moves it by.
                for xi in [1e300, -1e300] {
                    let moved = kappa(xi, 1e300, k, h);
                    if !moved.is_severity() {
                        continue;
                    }
                    let x = d.quantile(0.7).unwrap();
                    let at = xi + 1e300 * x;
                    let lev = xi + 1e300 * d.lev(x);
                    assert!((moved.lev(at) - lev).abs() <= 1e-12 * (xi.abs() + lev.abs()));
                    assert!(rel(moved.stop_loss(at), 1e300 * d.stop_loss(x)) < 1e-11);
                }
            }
        }
        assert!(count > 700, "{count}");
        // Both shapes negative with a product above 1, where F leaves the
        // lower end in the power 1 / (k h), below 1 (Mielke's theta below
        // 1): the same sum to 1e-9 of the two integrals, from the 1e-12
        // quantile. The worst found is 3.7e-12, at k = -0.5 and h = -50.
        for k in [-0.05, -0.3, -0.5, -0.9] {
            for h in [-4.0, -10.0, -50.0] {
                let d = kappa(0.0, 1.0, k, h);
                let mean = d.mean();
                assert!(d.is_severity() && mean.is_finite());
                for p in [1e-12, 1e-6, 0.001, 0.05, 0.2, 0.5, 0.9, 0.999, 1.0 - 1e-9] {
                    let x = d.quantile(p).unwrap();
                    let (lev, excess) = (d.lev(x), d.stop_loss(x));
                    let allowed = 1e-9 * ((x - lev) + excess);
                    assert!(
                        (lev + excess - mean).abs() <= allowed,
                        "{k} {h} {p}: {lev} {excess} {mean}"
                    );
                }
            }
        }
        // At h = 1 against the generalised Pareto's closed forms, for every
        // k of at most 1 in size that has a mean: the limited value, the
        // expected excess and three layer moments to 1e-7 (the worst
        // found is 3.2e-9, the second moment of a layer at the top of the
        // uniform distribution, k = 1).
        for k in [
            -0.7, -0.3, -1e-4, -1e-12, -1e-300, 0.0, 1e-300, 1e-12, 1e-4, 0.3, 0.7, 1.0,
        ] {
            let d = kappa(0.0, 1.0, k, 1.0);
            let g = Gpd::new(-k, 1.0).unwrap();
            let width = if k > -0.5 { d.std_dev() } else { 1.0 };
            for p in [1e-6, 0.001, 0.2, 0.5, 0.9, 0.999, 1.0 - 1e-9] {
                let x = d.quantile(p).unwrap();
                let pairs = [
                    (d.lev(x), g.lev(x)),
                    (d.stop_loss(x), g.stop_loss(x)),
                    (d.layer(width, x), g.layer(width, x)),
                    (
                        d.layer_second_moment(width, x),
                        g.layer_second_moment(width, x),
                    ),
                    (
                        d.layer_third_moment(width, x),
                        g.layer_third_moment(width, x),
                    ),
                ];
                for (i, (got, want)) in pairs.into_iter().enumerate() {
                    assert!(rel(got, want) < 1e-7, "{k} {p} {i}: {got} {want}");
                }
            }
        }
    }

    /// The closed limited value of the generalised Pareto from zero with
    /// scale 1 and Hosking's `k <= 0`: `∫_0^l (1 - k x)^(1/k) dx`, which is
    /// `(1 - (1 - k l)^(1 + 1/k)) / (1 + k)`, `ln(1 + l)` at `k = -1` and
    /// `1 - e^-l` at `k = 0`.
    fn pareto_lev(k: f64, l: f64) -> f64 {
        if k == 0.0 {
            -(-l).exp_m1()
        } else if k == -1.0 {
            l.ln_1p()
        } else {
            -((1.0 + 1.0 / k) * (-k * l).ln_1p()).exp_m1() / (1.0 + k)
        }
    }

    #[test]
    fn a_limit_far_above_the_losses_has_its_value() {
        // Integrated down from the limit in one piece, F was 1 over nearly
        // all of the range and fell within a few scales at its far end: the
        // exponential member gave 0.5 at a limit of 5000, 0 at 1e100 and
        // NaN at the largest float.
        let d = kappa(0.0, 1.0, 0.0, 1.0);
        for l in [20.0, 2e3, 5e3, 1e6, 1e100, f64::MAX] {
            assert!(rel(d.lev(l), pareto_lev(0.0, l)) < 1e-13, "{l}");
        }
        // At h = 1 against the closed form, with a mean and without one
        // (k <= -1, where the limited value does not read the mean), from
        // limits of 1000 scales to 1e15.
        let mut worst = 0.0f64;
        for k in [-1.5, -1.0, -0.95, -0.7, -0.1, -1e-12, 0.0] {
            let d = kappa(0.0, 1.0, k, 1.0);
            for e in [3, 6, 9, 12, 15] {
                let l = 10f64.powi(e);
                worst = worst.max(rel(d.lev(l), pareto_lev(k, l)));
            }
        }
        assert!(worst < 1e-12, "{worst}");
        // A loss from 732 with a mean of 1365.07, whose limited value at
        // 1e7 came out as 1109.47.
        let d = kappa(1000.0, 400.0, -0.1, 0.5);
        let mean = d.mean();
        for l in [1e6, 1e7, 1e8, 1e12] {
            assert!(rel(d.lev(l) + d.stop_loss(l), mean) < 1e-13, "{l}");
            assert!(rel(d.lev(l), mean) < 1e-4);
        }
        // What calls the limited value has it: policy limits with one
        // limit far up, and a mixture with an exponential of mean 1.
        let severity = SeverityDist::try_from(Dist::from(d)).unwrap();
        let capped = PolicyLimits::new(severity, vec![1e8], vec![1.0]).unwrap();
        assert!(rel(capped.mean(), d.lev(1e8)) < 1e-13);
        assert!(rel(capped.mean(), mean) < 1e-8);
        let other: Box<dyn Severity + Send + Sync> = Box::new(kappa(0.0, 1.0, 0.0, 1.0));
        let mixture = Mixture::new(vec![(0.5, Box::new(d)), (0.5, other)]).unwrap();
        assert!(rel(mixture.lev(1e8), 0.5 * (d.lev(1e8) + 1.0)) < 1e-13);
        // Over every severity with a mean among the shapes, from 10 scales
        // above the median to 1e15: the limited value and the expected
        // excess, which no longer share an integral, sum to the mean.
        let sizes = [1e-300, 1e-8, 1e-4, 0.05, 0.3, 0.7, 0.95, 1.0];
        let mut values = vec![0.0];
        for size in sizes {
            values.extend([size, -size]);
        }
        let (mut count, mut refused, mut worst) = (0, 0, 0.0f64);
        for &k in &values {
            for &h in &values {
                let d = kappa(0.0, 1.0, k, h);
                let mean = d.mean();
                if !d.is_severity() || !mean.is_finite() {
                    continue;
                }
                let median = d.quantile(0.5).unwrap();
                for e in [1, 2, 3, 4, 6, 9, 12, 15] {
                    let x = median + 10f64.powi(e);
                    let (lev, mut excess) = (d.lev(x), d.stop_loss(x));
                    if excess.is_nan() {
                        // The expected excess from a retention at which
                        // the survival function is below 1e-260 and the
                        // excess not zero in floats: k = -0.05 from 1e15
                        // scales, where it is 5e-261. The limited value is
                        // the mean there.
                        assert!(d.survival(x) < 1e-260 && k == -0.05 && e == 15);
                        excess = 0.0;
                        refused += 1;
                    }
                    let error = (lev + excess - mean).abs() / (1.0 + mean.abs());
                    assert!(error < 1e-11, "{k} {h} {e}: {lev} {excess} {mean}");
                    worst = worst.max(error);
                    count += 1;
                }
            }
        }
        // 1,528 values, the worst 2.2e-15; the expected excess of 17 of
        // them is NaN.
        assert!(
            count > 1500 && refused < 20 && worst < 1e-12,
            "{count} {refused} {worst}"
        );
    }

    #[test]
    fn a_retention_far_below_the_losses_has_its_value() {
        // Integrated up from the retention in one piece, S was 1 over
        // nearly all of the first panels and fell inside one of them: these
        // were 0.21 low, 0.38 high and 0.40 high.
        let from_zero = kappa(10_000.0, 1.0, -1e-4, 0.0);
        assert_eq!(Kappa::lower_bound(&from_zero), 0.0);
        let cases = [
            (from_zero, 1000.0),
            (kappa(0.0, 1.0, -1e-4, 0.0), -9000.0),
            (kappa(0.0, 1.0, -1e-4, 0.0), -1000.0),
            (kappa(0.0, 1.0, 0.3, 1e-300), -1e6),
            (kappa(0.0, 1.0, 0.0, 1e-300), -500.0),
        ];
        for (d, r) in cases {
            assert!(Kappa::lower_bound(&d) < r && d.cdf(r) == 0.0);
            assert!(rel(d.stop_loss(r), d.mean() - r) < 1e-13, "{d:?} {r}");
            assert_eq!(d.lev(r), r);
        }
        assert!(
            rel(
                from_zero.layer(f64::INFINITY, 1000.0),
                from_zero.mean() - 1000.0
            ) < 1e-13
        );
        // The unlimited layer moments from an attachment below which F is
        // zero in floats are the moments about the attachment, known from
        // the mean, the standard deviation and the skewness; and a layer
        // that ends below the losses pays its width.
        for (xi, a) in [(10_000.0, 1000.0), (50.0, 0.0), (50.0, 12.0)] {
            for (k, h) in [(-1e-4, 0.0), (-0.1, 0.5), (0.2, 1e-300), (-0.2, -1.5)] {
                let d = kappa(xi, 1.0, k, h);
                assert!(d.is_severity() && d.cdf(a + 5.0) < 1e-300, "{xi} {k} {h}");
                let (mu, sd, skew) = (d.mean() - a, d.std_dev(), d.skewness());
                let second = sd * sd + mu * mu;
                let third = skew * sd.powi(3) + 3.0 * mu * sd * sd + mu.powi(3);
                let inf = f64::INFINITY;
                assert!(rel(d.layer(inf, a), mu) < 1e-13, "{xi} {a} {k} {h}");
                assert!(rel(d.layer_second_moment(inf, a), second) < 1e-13);
                assert!(rel(d.layer_third_moment(inf, a), third) < 1e-13);
                assert!(rel(d.layer(5.0, a), 5.0) < 1e-13);
                assert!(rel(d.layer_second_moment(5.0, a), 25.0) < 1e-13);
                assert!(rel(d.layer_third_moment(5.0, a), 125.0) < 1e-13);
            }
        }
    }

    #[test]
    fn the_layer_moments_agree_across_the_median() {
        // A layer w xs a is integrated in two parts when it holds the
        // median: with y the excess over a, min(y, w)^j is
        // y^j - (y - w)^j - j w (y - w)^(j-1) - ... for y >= w, so a layer
        // moment is a sum of unlimited ones from a and from a + w, which
        // are split elsewhere or not at all.
        let inf = f64::INFINITY;
        let mut worst = 0.0f64;
        for d in [
            kappa(20.0, 1.0, -0.05, 0.5),
            kappa(20.0, 1.0, 0.2, 1.0),
            kappa(20.0, 1.0, -0.2, -1.5),
            kappa(20.0, 1.0, 0.0, 1e-300),
            kappa(20.0, 1.0, -1e-12, 0.0),
        ] {
            assert!(d.is_severity() && d.exists(3.0));
            let median = d.quantile(0.5).unwrap();
            let sd = d.std_dev();
            // Wholly below the median, across it and wholly above.
            for (a, w) in [
                (median - 3.0 * sd, sd),
                (median - 2.0 * sd, 1.5 * sd),
                (median - sd, 3.0 * sd),
                (median - 1e-3 * sd, 2.0 * sd),
                (median + 0.5 * sd, 2.0 * sd),
                (0.0, 1e-3),
                (0.0, 50.0),
            ] {
                assert!(a >= 0.0);
                let b = a + w;
                let (m1, m2, m3) = (
                    d.layer(inf, a) - d.layer(inf, b),
                    d.layer_second_moment(inf, a)
                        - d.layer_second_moment(inf, b)
                        - 2.0 * w * d.layer(inf, b),
                    d.layer_third_moment(inf, a)
                        - d.layer_third_moment(inf, b)
                        - 3.0 * w * d.layer_second_moment(inf, b)
                        - 3.0 * w * w * d.layer(inf, b),
                );
                // The differences cancel: measured against their terms.
                let size = |j: i32| (d.mean() - a).abs().max(sd).powi(j);
                for (j, got, want) in [
                    (1, d.layer(w, a), m1),
                    (2, d.layer_second_moment(w, a), m2),
                    (3, d.layer_third_moment(w, a), m3),
                ] {
                    let error = (got - want).abs() / size(j);
                    assert!(error < 1e-11, "{d:?} {a} {w} {j}: {got} {want}");
                    worst = worst.max(error);
                }
            }
            // No step at the median: each method just below it and just
            // above differs by what its slope allows.
            let step = 1e-9 * sd;
            let (below, above) = (median - step, median + step);
            let lipschitz = |got: f64, bound: f64| got.abs() <= bound * (1.0 + 1e-3) + 1e-13 * sd;
            assert!(lipschitz(d.lev(above) - d.lev(below) - step, 1e-3 * step));
            assert!(lipschitz(
                d.stop_loss(above) - d.stop_loss(below) + step,
                1e-3 * step
            ));
            for w in [0.5 * sd, f64::INFINITY] {
                let moved = d.layer(w, above) - d.layer(w, below);
                assert!(lipschitz(moved, 2.0 * step), "{d:?} {w}: {moved}");
                let moved = d.layer_second_moment(w, above) - d.layer_second_moment(w, below);
                assert!(moved.abs() <= 1e-7 * sd * sd, "{d:?} {w}: {moved}");
                let moved = d.layer_third_moment(w, above) - d.layer_third_moment(w, below);
                assert!(moved.abs() <= 1e-7 * sd.powi(3), "{d:?} {w}: {moved}");
            }
        }
        // The worst found is 3.8e-15.
        assert!(worst < 1e-12, "{worst}");
    }

    /// The logarithm of `j ∫_0^l y^(j-1) S(a + y) dy` for the exponential
    /// distribution with mean `alpha`: `e^(-a/alpha) alpha^j j γ(j, w)` with
    /// `w = l / alpha` and γ the lower incomplete gamma function, which is
    /// `1 - e^-w`, `1 - e^-w (1 + w)` and `2 - e^-w (w² + 2w + 2)`; below
    /// `w = 1`, where those cancel, `l^j` times the series
    /// `j Σ_n (-w)^n / (n! (n + j))`.
    fn ln_exponential_layer(j: i32, alpha: f64, l: f64, a: f64) -> f64 {
        let w = l / alpha;
        let jf = f64::from(j);
        let core = if w < 1.0 {
            let (mut sum, mut term) = (0.0, 1.0);
            for n in 0..40 {
                sum += term / (f64::from(n) + jf);
                term *= -w / f64::from(n + 1);
            }
            jf * l.ln() + (jf * sum).ln()
        } else {
            let e = (-w).exp();
            let gamma = match j {
                1 => 1.0 - e,
                2 => 1.0 - e * (1.0 + w).min(f64::MAX),
                _ => {
                    2.0 - if e == 0.0 {
                        0.0
                    } else {
                        e * (w * w + 2.0 * w + 2.0)
                    }
                }
            };
            jf * alpha.ln() + (jf * gamma).ln()
        };
        core - a / alpha
    }

    /// The same for the generalised Pareto with Hosking's `k = -1/2`, whose
    /// survival function is `(1 + x / (2 alpha))^-2`: with
    /// `r = alpha / (alpha + a/2)`, `beta = 2 alpha + a` and `v = l / beta`
    /// it is `r² beta^j I_j(v)`, where `I_j(v) = j ∫_0^v t^(j-1) (1 + t)^-2 dt`
    /// is `v / (1 + v)`, `2 (ln(1 + v) - v / (1 + v))` and
    /// `3 (v - 2 ln(1 + v) + v / (1 + v))`; below `v = 1/4`, where those
    /// cancel, `l^j` times the series `j Σ_n (-1)^n (n + 1) v^n / (n + j)`.
    fn ln_pareto_layer(j: i32, alpha: f64, l: f64, a: f64) -> f64 {
        let ln_r = alpha.ln() - (alpha + 0.5 * a).ln();
        let beta = 2.0 * alpha + a;
        let v = l / beta;
        let jf = f64::from(j);
        let core = if v < 0.25 {
            let (mut sum, mut term) = (0.0, 1.0);
            for n in 0..90 {
                sum += term * f64::from(n + 1) / (f64::from(n) + jf);
                term *= -v;
            }
            jf * l.ln() + (jf * sum).ln()
        } else {
            let part = if v.is_finite() { v / (1.0 + v) } else { 1.0 };
            let integral = match j {
                1 => part,
                _ if v == f64::INFINITY => f64::INFINITY,
                2 => 2.0 * (v.ln_1p() - part),
                _ => 3.0 * (v - 2.0 * v.ln_1p() + part),
            };
            jf * beta.ln() + integral.ln()
        };
        2.0 * ln_r + core
    }

    #[test]
    fn a_limit_or_an_attachment_not_tied_to_the_scale_is_right_or_nan() {
        // Scales over the covered range against limits and attachments
        // that are ordinary numbers: the reduced width is then tiny or
        // huge, and its powers left the floats' range (a second layer
        // moment of 1 came out infinite under a scale of 1e160 and NaN
        // under 1e200) while the moment itself is an ordinary number. Each
        // value is right, or NaN where the documentation says so; never
        // infinite or zero for a moment that is neither.
        let scales = [
            1e-300, 1e-200, 1e-160, 1e-110, 1e-10, 1.0, 1e10, 1e110, 1e160, 1e200, 1e300,
        ];
        let limits = [1e-200, 1e-10, 1.0, 1e10, 1e200, f64::INFINITY];
        let attachments = [0.0, 1e-10, 1.0, 1e10];
        let (mut right, mut nan, mut worst) = (0, 0, 0.0f64);
        for (k, truth) in [
            (0.0, ln_exponential_layer as fn(i32, f64, f64, f64) -> f64),
            (-0.5, ln_pareto_layer),
        ] {
            for alpha in scales {
                let d = kappa(0.0, alpha, k, 1.0);
                for limit in limits {
                    for attachment in attachments {
                        let got = [
                            d.layer(limit, attachment),
                            d.layer_second_moment(limit, attachment),
                            d.layer_third_moment(limit, attachment),
                        ];
                        let (a, w) = (attachment / alpha, limit / alpha);
                        for (j, got) in (1..).zip(got) {
                            let ln_want = truth(j, alpha, limit, attachment);
                            let at =
                                format!("k {k} scale {alpha:e} {limit:e} xs {attachment:e} j {j}");
                            // What the documentation gives as NaN: a
                            // reduced attachment or width that is not
                            // finite, a width below the normal range, a
                            // quadrature that would leave out more than
                            // 1e-12 of the value (a top where the survival
                            // function is not a normal number under a tail
                            // of j k < -0.9 or from an attachment up the
                            // tail, a moment without a limit from an
                            // attachment where the survival function is
                            // below 1e-260), and a moment beyond the
                            // floats' range.
                            let standard = d.standard();
                            let start = standard.survival(a);
                            let room = 1.0 + f64::from(j) * k;
                            let faded = if w.is_finite() {
                                !standard.survival(a + w).is_normal()
                                    && (f64::from(j) * k < -0.9
                                        || !start.is_normal()
                                        || room * (start.ln() + 744.44) < 27.63)
                            } else {
                                start < 1e-260
                            };
                            let stated = !a.is_finite()
                                || (limit.is_finite() && !w.is_normal())
                                || faded
                                || ln_want.abs() > 700.0;
                            if got.is_nan() {
                                assert!(stated, "{at}: NaN");
                                nan += 1;
                                continue;
                            }
                            if ln_want == f64::INFINITY {
                                assert_eq!(got, f64::INFINITY, "{at}");
                            } else if ln_want > 700.0 {
                                assert!(got > 1e300, "{at}: {got}");
                            } else if ln_want < -700.0 {
                                assert!((0.0..1e-300).contains(&got), "{at}: {got}");
                            } else {
                                let error = rel(got, ln_want.exp());
                                assert!(error < 1e-9, "{at}: {got} {}", ln_want.exp());
                                worst = worst.max(error);
                                right += 1;
                            }
                        }
                    }
                }
                // The limited value from a lower end of zero is the layer
                // from zero, and the expected excess the unlimited one.
                for limit in limits {
                    let (got, ln_want) = (d.lev(limit), truth(1, alpha, limit, 0.0));
                    if got.is_nan() {
                        assert!(limit.is_finite() && !(limit / alpha).is_normal());
                        nan += 1;
                    } else if ln_want.abs() < 700.0 {
                        assert!(
                            rel(got, ln_want.exp()) < 1e-9,
                            "{k} {alpha} lev {limit}: {got}"
                        );
                        right += 1;
                    }
                }
                for retention in attachments {
                    let got = d.stop_loss(retention);
                    let ln_want = truth(1, alpha, f64::INFINITY, retention);
                    if got.is_nan() {
                        let r = retention / alpha;
                        assert!(!r.is_finite() || d.standard().survival(r) < 1e-260);
                        nan += 1;
                    } else if ln_want.abs() < 700.0 {
                        assert!(
                            rel(got, ln_want.exp()) < 1e-9,
                            "{k} {alpha} excess {retention}"
                        );
                        right += 1;
                    }
                }
            }
        }
        // Of 1,804 values 888 are right, the worst to 8.9e-14, 468 are
        // NaN and the others lie beyond the floats' range with their
        // truth.
        assert!(
            right > 850 && nan < 500 && worst < 1e-9,
            "{right} {nan} {worst}"
        );
        // The rows that first showed it: 1 each, and the mean.
        assert!(
            rel(
                kappa(0.0, 1e160, -0.6, 1.0).layer_second_moment(1.0, 0.0),
                1.0
            ) < 1e-12
        );
        assert!(
            rel(
                kappa(0.0, 1e200, -0.3, 1.0).layer_second_moment(1.0, 0.0),
                1.0
            ) < 1e-12
        );
        assert!(
            rel(
                kappa(0.0, 1e110, -0.3, 1.0).layer_third_moment(1.0, 0.0),
                1.0
            ) < 1e-12
        );
        let small = kappa(0.0, 1e-300, -0.3, 1.0);
        assert!(rel(small.lev(1.0), small.mean()) < 1e-12);
        // A limit that is finite and whose reduced value is not: NaN, and
        // not the unlimited value (the mean, infinite here).
        let d = kappa(0.0, 1e-300, -1.5, 1.0);
        assert!(d.lev(1e10).is_nan() && d.layer(1e10, 0.0).is_nan());
        assert!(d.lev(1e-10).is_finite() && d.lev(f64::INFINITY) == f64::INFINITY);
        assert!(kappa(1e10, 1e-300, -0.2, 1.0).stop_loss(1.0).is_nan());
        assert!(kappa(1e10, 1e-300, -0.2, 1.0).layer(1.0, 0.0).is_nan());
    }

    #[test]
    fn a_layer_that_ends_where_a_heavy_tail_has_underflowed_is_nan() {
        // The second moment of the layer l xs 0 at h = 1, alpha = 1 and
        // k = -0.6, where the unlimited one is infinite: with
        // p = 1/0.6 and v = 0.6 l it is
        // (2 / 0.36) (((1 + v)^(2-p) - 1) / (2 - p) - ((1 + v)^(1-p) - 1) / (1 - p)).
        // The survival function is below the smallest normal number from
        // 1e185 on, and the quadrature, which stops where it is zero,
        // returned 9.2e65 at a limit of 1e200 for 6.5e67.
        let d = kappa(0.0, 1.0, -0.6, 1.0);
        let closed = |l: f64| {
            let (p, v) = (1.0 / 0.6, 0.6 * l);
            let power = |e: f64| (e * v.ln_1p()).exp_m1() / e;
            2.0 / 0.36 * (power(2.0 - p) - power(1.0 - p))
        };
        for l in [1e3, 1e50, 1e150, 1e180] {
            let got = d.layer_second_moment(l, 0.0);
            assert!(rel(got, closed(l)) < 1e-11, "{l}: {got} {}", closed(l));
        }
        for l in [1e190, 1e200, 1e250] {
            assert!(d.survival(l) < f64::MIN_POSITIVE);
            assert!(d.layer_second_moment(l, 0.0).is_nan(), "{l}");
            // The first moment's tail is light enough (k > -0.9).
            assert!(rel(d.layer(l, 0.0), d.mean()) < 1e-12);
        }
        assert!(
            kappa(0.0, 1e-155, -0.6, 1.0)
                .layer_second_moment(1e150, 0.0)
                .is_nan()
        );
        // On either side of j k = -0.9, at a limit of 1e200, where both
        // survival functions have underflowed: at k = -0.44 the part of
        // the unlimited second moment, 2 / ((1 + k) (1 + 2k)), beyond the
        // limit is 1e-54 of it; at k = -0.46 nothing shows what is lost.
        let light = kappa(0.0, 1.0, -0.44, 1.0);
        assert_eq!(light.survival(1e200), 0.0);
        let unlimited = 2.0 / (0.56 * 0.12);
        assert!(rel(light.layer_second_moment(1e200, 0.0), unlimited) < 1e-11);
        let heavy = kappa(0.0, 1.0, -0.46, 1.0);
        assert!(heavy.layer_second_moment(1e200, 0.0).is_nan());
        assert!(rel(heavy.layer_second_moment(1e100, 0.0), 2.0 / (0.54 * 0.08)) < 1e-9);
        // The limited value under k < -0.9: right while the survival
        // function is a normal number, NaN from there on, and NaN beyond
        // 1e290 scales for a tail that has not underflowed there.
        let d = kappa(0.0, 1.0, -0.95, 1.0);
        assert!(rel(d.lev(1e280), pareto_lev(-0.95, 1e280)) < 1e-11);
        assert!(d.lev(1e295).is_nan() && d.lev(f64::MAX).is_nan());
        let d = kappa(0.0, 1.0, -1.5, 1.0);
        assert!(rel(d.lev(1e280), pareto_lev(-1.5, 1e280)) < 1e-11);
        assert!(d.lev(1e295).is_nan());
        // A layer with a limit whose moment leaves the floats' range in
        // the units of the scale is NaN and not infinite: the third moment
        // of the layer 1e200 xs 0 at k = -0.9, about 1e378 scales cubed,
        // is about 1e78 under a scale of 1e-100.
        for alpha in [1.0, 1e-100] {
            let d = kappa(0.0, alpha, -0.9, 1.0);
            assert!(d.survival(1e200 * alpha) > f64::MIN_POSITIVE);
            assert!(d.layer_third_moment(1e200 * alpha, 0.0).is_nan());
            assert!(d.layer(1e200 * alpha, 0.0).is_finite());
        }
    }

    #[test]
    fn mielkes_lower_end_is_zero_only_to_rounding() {
        // Mielke's kappa distribution (a, b, theta) is Hosking's with
        // xi = b, alpha = b / (a theta), k = -1 / (a theta) and h = -a,
        // whose lower end xi + alpha / k is zero in exact arithmetic. In
        // floats it is zero for about four in five parameter sets and one
        // unit in the last place of b off for the others, below zero for
        // half of those: about one set in ten is refused by what needs a
        // loss from zero up (the open item [kappa-zero-origin]). The
        // parameters and the end are formed by sums, products and
        // quotients alone, so the counts are the same on every platform.
        let mut rng = StreamRng::new(1338, 0);
        let (mut below, mut zero, mut above) = (0, 0, 0);
        let total = 10_000;
        for _ in 0..total {
            let a = 0.2 + 5.0 * rng.next_open01();
            let b = 0.5 + 999.5 * rng.next_open01();
            let theta = 0.2 + 5.0 * rng.next_open01();
            let d = kappa(b, b / (a * theta), -1.0 / (a * theta), -a);
            let low = Kappa::lower_bound(&d);
            assert!(
                low.abs() <= 4.0 * f64::EPSILON * b,
                "{a} {b} {theta}: {low}"
            );
            if low < 0.0 {
                below += 1;
                assert!(d.require_non_negative("severity").is_err());
            } else if low == 0.0 {
                zero += 1;
                assert!(d.require_non_negative("severity").is_ok());
            } else {
                above += 1;
            }
        }
        assert_eq!((below, zero, above), (1049, 7910, 1041));
    }

    #[test]
    fn a_kappa_without_a_lower_end_is_a_distribution_and_not_a_severity() {
        // h <= 0 with k >= 0: the Gumbel, the logistic, a generalised
        // extreme value distribution bounded above.
        let unbounded = [
            (0.0, 0.0),
            (0.0, -1.0),
            (0.3, 0.0),
            (0.3, -0.5),
            (1e-300, -1e-300),
        ];
        for (k, h) in unbounded {
            let d = kappa(3.0, 1.5, k, h);
            assert_eq!(Kappa::lower_bound(&d), f64::NEG_INFINITY);
            assert!(d.is_covered() && !d.is_severity());
            let nan = [
                d.lev(1.0),
                d.stop_loss(1.0),
                d.layer(1.0, 0.5),
                d.layer_second_moment(1.0, 0.5),
                d.layer_third_moment(1.0, 0.5),
            ];
            assert!(nan.iter().all(|v| v.is_nan()), "{k} {h}: {nan:?}");
            assert!(d.third_moment().is_none() && d.fourth_moment().is_none());
            assert!(d.tvar(0.9).unwrap().is_nan() && d.tvar(1.0).is_err());
            // It is a distribution like any other.
            let any = Dist::from(d);
            assert_eq!(any.family(), "kappa");
            assert!(any.mean().is_finite() && any.skewness().is_finite());
            assert!(any.as_severity().is_none());
            let back = SeverityDist::try_from(any).unwrap_err();
            assert_eq!(back.family(), "kappa");
            assert!(d.require_non_negative("severity").is_err());
        }
        // A shape above 1, or a lower end beyond the floats' range, is no
        // severity either.
        for (alpha, k, h) in [(1.5, 1.5, 1.0), (1.5, 0.3, 2.0), (1.5, -0.2, 1.000_001)] {
            let d = kappa(3.0, alpha, k, h);
            assert!(Kappa::lower_bound(&d).is_finite() && !d.is_severity());
            assert!(d.lev(4.0).is_nan() && Dist::from(d).as_severity().is_none());
            assert!(d.mean().is_finite() && d.skewness().is_finite());
        }
        let far = kappa(0.0, 1e300, -1e-300, 0.0);
        assert_eq!(Kappa::lower_bound(&far), f64::NEG_INFINITY);
        assert!(!far.is_severity() && far.stop_loss(1.0).is_nan());
        // With a finite lower end and shapes of at most 1 it is one, of
        // either sign.
        for (xi, k, h) in [
            (3.0, -0.2, 0.0),
            (3.0, 0.3, 0.5),
            (-3.0, 0.0, 1.0),
            (3.0, 1.0, 1.0),
        ] {
            let d = kappa(xi, 1.5, k, h);
            let any = Dist::from(d);
            assert!(d.is_severity() && any.as_severity().is_some());
            let severity = SeverityDist::try_from(any).unwrap();
            assert_eq!(severity.lev(4.0).to_bits(), d.lev(4.0).to_bits());
            assert_eq!(
                severity.lower_bound().to_bits(),
                Kappa::lower_bound(&d).to_bits()
            );
        }
    }

    #[test]
    fn what_needs_a_loss_from_zero_up_refuses_a_kappa_that_can_be_negative() {
        let severity = |d: Kappa| SeverityDist::try_from(Dist::from(d)).unwrap();
        // From -3.94.
        let negative = kappa(-2.0, 3.0, -0.2, 0.5);
        assert!(Kappa::lower_bound(&negative) < -3.9);
        let error = negative.require_non_negative("severity").unwrap_err();
        assert!(error.to_string().contains("severity = -3.94"), "{error}");
        let refused = [
            Truncated::new(severity(negative), 0.0, 10.0).unwrap_err(),
            PolicyLimits::new(severity(negative), vec![5.0], vec![1.0]).unwrap_err(),
            Affine::new(severity(negative), 2.0, 1.0).unwrap_err(),
            Grid::rounding(&negative, 0.1, 256).unwrap_err(),
        ];
        // The same error from each, under the name of its own argument.
        let reason = "needs a loss that is not negative";
        assert!(error.to_string().contains(reason), "{error}");
        for other in refused {
            let text = other.to_string();
            assert!(text.contains(" = -3.94") && text.contains(reason), "{text}");
        }
        // From 732: an ordinary loss.
        let positive = kappa(1000.0, 400.0, -0.1, 0.5);
        assert!(Kappa::lower_bound(&positive) > 700.0);
        assert!(positive.require_non_negative("severity").is_ok());
        let window = Truncated::new(severity(positive), 800.0, 2000.0).unwrap();
        assert!(window.mean() > 800.0 && window.mean() < 2000.0);
        assert!(PolicyLimits::new(severity(positive), vec![1500.0], vec![1.0]).is_ok());
        assert!(Affine::new(severity(positive), 2.0, -100.0).is_ok());
        assert!(Grid::rounding(&positive, 10.0, 4096).is_ok());
    }

    #[test]
    fn what_reads_the_survival_function_through_the_shared_quadrature_is_split_at_the_median() {
        // The limited fourth moment behind policy limits and the third and
        // fourth moments of a truncation integrate the survival function
        // from zero or from the window's lower end with the crate's shared
        // quadrature. Without the points of `breaks()` a loss around 10,000
        // with a standard deviation of 1.28, whose lower end is zero, had
        // its limited fourth moment at 10,010 above the unlimited one
        // (1.5e-4 off), and a truncation to (0, 1e5) a third moment 6.3e-5
        // off. The values are mpmath's, at 40 digits, from a quadrature
        // with break points at steps that double away from the location.
        let severity = |d: Kappa| SeverityDist::try_from(Dist::from(d)).unwrap();
        let limited = |d: Kappa, l: f64| crate::severity::limited_fourth(&severity(d), l);
        let window = |d: Kappa, a: f64, b: f64| {
            let t = Truncated::new(severity(d), a, b).unwrap();
            (t.third_moment().unwrap(), t.fourth_moment().unwrap())
        };
        let mut worst = 0.0f64;
        let mut check = |got: f64, want: f64, at: &str| {
            let error = rel(got, want);
            assert!(error < 1e-12, "{at}: {got} {want}");
            worst = worst.max(error);
        };
        let d = kappa(10_000.0, 1.0, -1e-4, 0.0);
        assert_eq!(Kappa::lower_bound(&d), 0.0);
        check(limited(d, 10_010.0), 1.000_231_026_241_848_5e16, "a");
        check(limited(d, 10_000.0), 9.999_122_620_788_75e15, "b");
        check(limited(d, 1e5), 1.000_231_044_573_023_7e16, "c");
        assert!(limited(d, 10_010.0) < d.fourth_moment().unwrap());
        for (a, b, third, fourth) in [
            (
                0.0,
                1e5,
                1.000_173_253_739_019_9e12,
                1.000_231_044_573_023_7e16,
            ),
            (
                9000.0,
                1e5,
                1.000_173_253_739_019_9e12,
                1.000_231_044_573_023_7e16,
            ),
            (
                5000.0,
                10_001.0,
                9.999_708_819_385_989e11,
                9.999_611_843_934_566e15,
            ),
        ] {
            let got = window(d, a, b);
            check(got.0, third, "window third");
            check(got.1, fourth, "window fourth");
        }
        // The same from 990,000, where the lower end is an end of the
        // support far below the losses.
        let d = kappa(1e6, 1.0, -1e-4, 0.0);
        check(limited(d, 1_000_010.0), 1.000_002_309_087_476_2e24, "d");
        check(limited(d, 1e6), 9.999_991_225_045_722e23, "e");
        check(limited(d, 1e7), 1.000_002_309_270_190_3e24, "f");
        let got = window(d, 999_000.0, 2e6);
        check(got.0, 1.000_001_731_949_674_7e18, "g");
        check(got.1, 1.000_002_309_270_190_3e24, "h");
        // An ordinary loss from 732, which was right before.
        let d = kappa(1000.0, 400.0, -0.1, 0.5);
        check(limited(d, 1500.0), 2.710_551_474_153_992e12, "i");
        check(limited(d, 1e5), 1.000_466_425_695_368e13, "j");
        let got = window(d, 800.0, 2000.0);
        check(got.0, 2.251_881_511_685_207e9, "k");
        check(got.1, 3.283_839_899_496_387e12, "l");
        // Policy limits take their fourth moment from the same function.
        let capped = PolicyLimits::new(severity(d), vec![1500.0], vec![1.0]).unwrap();
        check(
            capped.fourth_moment().unwrap(),
            2.710_551_474_153_992e12,
            "m",
        );
        // The worst found is 6.0e-16.
        assert!(worst < 1e-13, "{worst}");
        // Two points for a severity, where F leaves zero in floats and the
        // median, and none for a kappa that is no severity.
        assert_eq!(d.breaks().len(), 2);
        assert!(kappa(0.0, 1.0, 0.0, 0.0).breaks().is_empty());
    }

    /// The `j`-th moment of the excess over `a` of the generalised Pareto
    /// from zero with scale 1 and Hosking's `k > -1/j`, up to the end of
    /// its support: the excess over `a` is a generalised Pareto with scale
    /// `1 - k a`, whose `j`-th moment is `(1 - k a)^j j! / Π_i (1 + i k)`,
    /// and the survival function at `a` is `(1 - k a)^(1/k)` (`e^-a` at
    /// `k = 0`).
    fn pareto_excess(j: i32, k: f64, a: f64) -> f64 {
        let stretch = (-k * a).ln_1p();
        let mut value = if k == 0.0 {
            (-a).exp()
        } else {
            ((1.0 / k + f64::from(j)) * stretch).exp()
        };
        for i in 1..=j {
            value *= f64::from(i) / f64::from(i).mul_add(k, 1.0);
        }
        value
    }

    /// The expected excess and the second and third moments of the layer
    /// without a limit from `a`.
    fn unlimited(d: &Kappa, j: i32, a: f64) -> f64 {
        match j {
            1 => d.stop_loss(a),
            2 => d.layer_second_moment(f64::INFINITY, a),
            _ => d.layer_third_moment(f64::INFINITY, a),
        }
    }

    #[test]
    fn a_moment_without_a_limit_is_right_or_nan_near_the_order_at_which_it_ceases_to_exist() {
        // The shared quadrature stops where S has fallen to 1e-250 of its
        // start and carries the integrand on as a power law, which is
        // (1e-250)^(1 + j k) of the integral. What it carries on was lost
        // for some arguments: 56% of the second moment at k = -0.4995 and
        // h = 0.5, 0.3% of the third at k = -0.33 and h = -1, and with
        // 1 + j k below 1e-7 the result was infinite for a moment that
        // exists. So the methods give a value where that part is below
        // 1e-12, from 1 + j k = 0.048, and NaN below.
        let mut worst = 0.0f64;
        for j in 1..=3 {
            for room in [0.9, 0.3, 0.1, 0.06, 0.05] {
                let k = (room - 1.0) / f64::from(j);
                let d = kappa(0.0, 1.0, k, 1.0);
                for a in [0.0, 0.5, 10.0, 1e6] {
                    let (got, want) = (unlimited(&d, j, a), pareto_excess(j, k, a));
                    let error = rel(got, want);
                    assert!(error < 1e-11, "{j} {room} {a}: {got} {want}");
                    worst = worst.max(error);
                }
            }
            for room in [0.047, 0.03, 0.01, 1e-3, 1e-5, 1e-7, 1e-8] {
                let k = (room - 1.0) / f64::from(j);
                let d = kappa(0.0, 1.0, k, 1.0);
                assert!(d.exists(f64::from(j)), "{j} {room}");
                for a in [0.5, 10.0, 1e6, 1e30] {
                    assert!(unlimited(&d, j, a).is_nan(), "{j} {room} {a}");
                }
                // A layer with a limit has its value.
                let layer = match j {
                    1 => d.layer(10.0, 0.5),
                    2 => d.layer_second_moment(10.0, 0.5),
                    _ => d.layer_third_moment(10.0, 0.5),
                };
                assert!(layer > 0.0 && layer < 1000.0, "{j} {room}: {layer}");
            }
        }
        // 60 values, the worst 4.0e-13; a row at 1 + j k = 0.05 may lose
        // the part carried on, 3.2e-13.
        assert!(worst < 1e-11, "{worst}");
        // A mean that only just exists: finite and closed, and so is the
        // expected excess at the lower end; above it the expected excess
        // and the tail value at risk are NaN, where they were infinite.
        let d = kappa(0.0, 1.0, -0.999_999_9, 1.0);
        let mean = d.mean();
        assert!(mean > 9.99e6 && mean < 1.001e7);
        assert_eq!(d.stop_loss(0.0).to_bits(), mean.to_bits());
        assert!(d.stop_loss(10.0).is_nan() && d.layer(f64::INFINITY, 1e6).is_nan());
        assert!(d.tvar(0.99).unwrap().is_nan());
        // The limited value, (1 - 11^((1 + k) / k)) / (1 + k) at h = 1, does
        // not need the mean.
        let k = d.k();
        let want = -((1.0 + k) / k * (-k * 10.0).ln_1p()).exp_m1() / (1.0 + k);
        assert!(rel(d.lev(10.0), want) < 1e-11);
        let d = kappa(0.0, 1.0, -0.94, 1.0);
        assert!(rel(d.stop_loss(10.0), pareto_excess(1, -0.94, 10.0)) < 1e-11);
        let var = d.quantile(0.99).unwrap();
        let tvar = var + pareto_excess(1, -0.94, var) / 0.01;
        assert!(rel(d.tvar(0.99).unwrap(), tvar) < 1e-11);
        // The rows that showed it, each beside one at the same h that is
        // kept, against mpmath at 120 digits (the series of S in
        // w = (1 - k x)^(1/k) integrated term by term, which a direct
        // quadrature confirms): 1743.94 for 3994.01, and 2511.64 for
        // 2519.98.
        let inf = f64::INFINITY;
        let d = kappa(0.0, 1.0, -0.4995, 0.5);
        assert!(d.layer_second_moment(inf, 0.5).is_nan());
        let d = kappa(0.0, 1.0, -0.47, 0.5);
        assert!(rel(d.layer_second_moment(inf, 0.5), 61.029_512_151_398_82) < 1e-11);
        let d = kappa(0.0, 1.0, -0.33, -1.0);
        assert!(d.layer_third_moment(inf, 10.0).is_nan());
        let d = kappa(0.0, 1.0, -0.31, -1.0);
        assert!(rel(d.layer_third_moment(inf, 10.0), 237.692_971_012_282_65) < 1e-11);
    }

    #[test]
    fn a_moment_without_a_limit_from_far_up_the_tail_is_right_zero_or_nan() {
        // From a start at which S is below about 1e-58 the shared
        // quadrature cuts at the smallest normal number, 2.2e-308, and not
        // at 1e-250 of the start: fewer octaves, and a larger part carried
        // on, (2.2e-308 / S(a))^(1 + j k). Below S(a) = 1e-260 it carries on
        // a tail that is not there (the exponential's expected excess over
        // 670 was 6e-8 off, over 700 2% off, and its third moment from 702
        // infinite). So: a value where (1 + j k) ln(S(a) / 2.2e-308) is at
        // least ln 1e12 and S(a) at least 1e-260, zero where the moment up
        // to the end of the support is below the smallest float, and NaN
        // between.
        let inf = f64::INFINITY;
        let mut worst = 0.0f64;
        let mut right = |got: f64, want: f64, at: &str| {
            let error = rel(got, want);
            assert!(error < 1e-11, "{at}: {got} {want}");
            worst = worst.max(error);
        };
        // The exponential: S(598) = 2.0e-260.
        let d = kappa(0.0, 1.0, 0.0, 1.0);
        for j in 1..=3 {
            for a in [100.0, 500.0, 590.0, 598.0] {
                right(unlimited(&d, j, a), pareto_excess(j, 0.0, a), "exponential");
            }
            for a in [599.0, 660.0, 700.0, 702.288_453_363_184, 744.0] {
                assert!(unlimited(&d, j, a).is_nan(), "{j} {a}");
            }
            for a in [750.0, 1e3, 1e10, f64::MAX] {
                assert_eq!(unlimited(&d, j, a), 0.0, "{j} {a}");
            }
        }
        // Zero is of the value and not of the survival function: 800
        // scales up, where S is zero in floats, the expected excess is
        // 1e300 e^-800 = 3.7e-48 under a scale of 1e300.
        assert!(
            kappa(0.0, 1e300, 0.0, 1.0)
                .stop_loss(800.0 * 1e300)
                .is_nan()
        );
        assert_eq!(kappa(0.0, 1e-300, 0.0, 1.0).stop_loss(700.0 * 1e-300), 0.0);
        // k = -0.5: S(1e129) = 4e-258. The expected excess over 1e150 was
        // 8.7e-8 off, over 1e153 10% off and over 1e160 zero for 4e-160.
        let d = kappa(0.0, 1.0, -0.5, 1.0);
        for a in [1e60, 1e120, 1e129] {
            right(d.stop_loss(a), pareto_excess(1, -0.5, a), "k = -0.5");
        }
        for a in [1e131, 1e145, 1e150, 1e153, 1e160, 1e200, f64::MAX] {
            assert!(d.stop_loss(a).is_nan() && d.layer(inf, a).is_nan(), "{a}");
        }
        // k = -0.95, where 1 + k is 0.05: a value from S(a) of 2e-68 up
        // (1e64 scales), NaN beyond (1.5% off at 1e289, and zero at the
        // largest float for 1.2e-15).
        let d = kappa(0.0, 1.0, -0.95, 1.0);
        for a in [1e3, 1e30, 1e60] {
            right(d.stop_loss(a), pareto_excess(1, -0.95, a), "k = -0.95");
        }
        for a in [1e70, 1e100, 1e289, 1.1e290, f64::MAX] {
            assert!(d.stop_loss(a).is_nan(), "{a}");
        }
        // k = -0.3 from the point where S is 1e-305: 2.4% high, 157% high
        // and infinite.
        let d = kappa(0.0, 1.0, -0.3, 1.0);
        for j in 1..=3 {
            assert!(unlimited(&d, j, 1.054_092_553_389_467_2e92).is_nan(), "{j}");
        }
        // The second moment at k = -0.42 from the point where S is 1e-250,
        // which was 8.2e-10 off (0.16 ln(1e-250 / 2.2e-308) = 21.2), and
        // from where it is 1e-200 (39.7). Far up the tail the survival
        // function is (1 - k x)^(1/k) to rounding at every h; the values
        // are mpmath's, at 120 digits.
        for h in [1.0, -1.0] {
            let d = kappa(0.0, 1.0, -0.42, h);
            assert!(
                d.layer_second_moment(inf, 2.380_952_380_952_361_3e105)
                    .is_nan()
            );
            right(
                d.layer_second_moment(inf, 2.380_952_380_952_381e84),
                2.155_172_413_793_066_3e-31,
                "k = -0.42",
            );
        }
        for h in [0.5, -1.0] {
            // S(1e60) = 5.5e-199: the third moment's part is
            // 0.1 ln(S / 2.2e-308) = 25.2, below ln 1e12.
            let d = kappa(0.0, 1.0, -0.3, h);
            right(d.stop_loss(1e60), 2.371_113_622_516_978_8e-139, "h");
            right(
                d.layer_second_moment(inf, 1e60),
                3.556_670_433_775_467_6e-79,
                "h",
            );
            assert!(d.layer_third_moment(inf, 1e60).is_nan());
            let d = kappa(0.0, 1.0, -0.5, h);
            right(d.stop_loss(1e120), 4e-120, "h");
        }
        let d = kappa(0.0, 1.0, 0.0, 0.5);
        right(d.stop_loss(590.0), 5.837_886_901_742_308e-257, "h = 0.5");
        right(
            d.layer_third_moment(inf, 590.0),
            3.502_732_141_045_384_7e-256,
            "h = 0.5",
        );
        let d = kappa(0.0, 1.0, -1e-4, -1.0);
        right(
            d.layer_third_moment(inf, 590.0),
            7.825_257_959_249_896e-249,
            "h = -1",
        );
        // A positive k, whose support ends at 1 / k = 100: the quadrature
        // runs to the end and carries nothing on, so it is right while the
        // survival function at the start is a normal number (1e-200 at
        // 99), and NaN or zero from there (2e-310 at 99.92, where the
        // expected excess is 2e-313, and 1e-330 at 99.95, where it is
        // zero in floats).
        let d = kappa(0.0, 1.0, 0.01, 1.0);
        for j in 1..=3 {
            right(
                unlimited(&d, j, 99.0),
                pareto_excess(j, 0.01, 99.0),
                "k > 0",
            );
            assert!(unlimited(&d, j, 99.92).is_nan(), "{j}");
            assert_eq!(unlimited(&d, j, 99.95), 0.0, "{j}");
        }
        let d = kappa(0.0, 1.0, 0.2, 0.5);
        right(
            d.layer_second_moment(inf, 4.99),
            1.523_809_523_808_999_7e-19,
            "k = 0.2",
        );
        // The worst found is 2.8e-13; the row at k = -0.95 from 1e60 may
        // lose the part carried on, 5.9e-13.
        assert!(worst < 1e-11, "{worst}");
    }

    #[test]
    fn a_layer_from_up_the_tail_that_ends_beyond_the_underflow_is_right_zero_or_nan() {
        // The quadrature of a layer with a limit stops where S is zero in
        // floats, and leaves out (5e-324 / S(a))^(1 + j k) of the layer:
        // little from the bulk for j k >= -0.9, more from an attachment up
        // the tail. The second moment at k = -0.45 of a layer that ends at
        // 1e200 was right to 5.5e-16 from the point where S is 1e-100 and
        // to 5.2e-13 from 1e-200, and 5.2e-8, 5.2e-5 and 5.2e-3 off from
        // 1e-250, 1e-280 and 1e-300. The values are mpmath's, at 120
        // digits.
        for h in [1.0, -1.0] {
            let d = kappa(0.0, 1.0, -0.45, h);
            assert_eq!(d.survival(1e200), 0.0);
            let got = d.layer_second_moment(1e200, 2.222e45);
            assert!(rel(got, 3.636_444_449_383_103_4e-9) < 1e-11, "{h}: {got}");
        }
        for h in [1.0, 0.5] {
            let d = kappa(0.0, 1.0, -0.45, h);
            // 0.1 ln(1e-200 / 5e-324) = 28.4.
            let got = d.layer_second_moment(1e200, 2.222e90);
            assert!(rel(got, 3.636_444_449_383_124e-19) < 1e-11, "{h}: {got}");
            for a in [7.027e112, 2.222e126, 7.027e130, 2.222e135] {
                assert!(d.layer_second_moment(1e200, a).is_nan(), "{h} {a}");
            }
        }
        // The first moment at k = -0.85 of a layer that ends at 1e289,
        // from the points where S is 1e-200 and 1e-250.
        for h in [1.0, -1.0] {
            let d = kappa(0.0, 1.0, -0.85, h);
            let got = d.layer(1e289, 1.176_470_588_235_294_2e170);
            assert!(rel(got, 6.666_666_666_666_585e-30) < 1e-11, "{h}: {got}");
            assert!(d.layer(1e289, 3.72e212).is_nan());
        }
        // An attachment at which the survival function is not a normal
        // number: NaN where the layer is not zero (the layer 1e200 xs
        // 1e200 at k = -0.5 was 0 for 2e-200, and the layer from the point
        // where S is 1e-320 at k = -0.1 was 5e-4 off), and zero where the
        // whole tail above the attachment is below the smallest float.
        assert!(kappa(0.0, 1.0, -0.5, 1.0).layer(1e200, 1e200).is_nan());
        let d = kappa(0.0, 1.0, -0.1, 1.0);
        assert!(d.survival(1e33) > 0.0 && d.survival(1e33) < f64::MIN_POSITIVE);
        assert!(d.layer(1e33, 1e33).is_nan());
        let d = kappa(0.0, 1.0, 0.0, 1.0);
        assert!(d.layer(10.0, 740.0).is_nan());
        assert_eq!(d.layer(10.0, 1000.0), 0.0);
        assert_eq!(d.layer_third_moment(10.0, 1000.0), 0.0);
        // A light tail from a start where S is a normal number: the layer
        // 100 xs 700 of the exponential, e^-700 (1 - e^-100).
        assert!(rel(d.layer(100.0, 700.0), (-700f64).exp()) < 1e-11);
    }

    #[test]
    fn the_expected_excess_at_the_lower_end_and_beside_the_median_keeps_its_digits() {
        // At or below the lower end the expected excess is the mean less
        // the retention. Formed from the mean, it carried the rounding of
        // the location: 1e-6 off for the uniform distribution on
        // (1e300, 1e300 + 1e290), and 6% off with a location of 1e12 under
        // a scale of 1e-3.
        let d = kappa(1e300, 1e290, 1.0, 1.0);
        assert!(rel(d.stop_loss(1e300), 5e289) < 1e-13);
        let d = kappa(1e12, 1e-3, 1.0, 1.0);
        assert!(rel(d.stop_loss(1e12), 5e-4) < 1e-13);
        assert!(rel(d.stop_loss(1e12 - 1.0), 1.0005) < 1e-13);
        assert_eq!(d.stop_loss(f64::NEG_INFINITY), f64::INFINITY);
        // The generalised logistic with k = -0.5 from -2, whose median is
        // zero: S(z) = 1 / (1 + (1 + z/2)²), so the expected excess over
        // zero is π/2 and the mean π - 2. A retention or a limit within
        // the smallest normal number of the median was NaN.
        let d = kappa(0.0, 1.0, -0.5, -1.0);
        let half_pi = std::f64::consts::FRAC_PI_2;
        assert_eq!(Kappa::lower_bound(&d), -2.0);
        assert!(rel(d.mean(), std::f64::consts::PI - 2.0) < 1e-13);
        for r in [
            0.0,
            -f64::MIN_POSITIVE,
            -2.225_073_858_507_201e-308,
            -1.5e-323,
            5e-324,
            f64::MIN_POSITIVE,
        ] {
            assert!(rel(d.stop_loss(r), half_pi) < 1e-13, "{r:e}");
            assert!(rel(d.lev(r), half_pi - 2.0) < 1e-13, "{r:e}");
        }
        // A layer attaches at zero, the median, or above.
        assert!(rel(d.layer(f64::INFINITY, 0.0), half_pi) < 1e-13);
    }
}

//! The Kumaraswamy distribution, scaled to `[0, θ]`.

use prospicio_core::{Error, Result};
use prospicio_math::integrate::gauss_legendre;
use prospicio_math::special::{beta_fraction, digamma, ln_gamma, trigamma};

use crate::distribution::{Distribution, check_probability};
use crate::severity::{Moments, severity_from_moments};

/// Kumaraswamy distribution with shapes `a`, `b` on `[0, θ]`: with
/// `z = (x / θ)^a`, `P(X <= x) = 1 - (1 - z)^b` (Kumaraswamy 1980, Journal
/// of Hydrology 46; Jones 2009, Statistical Methodology 6). A bounded
/// severity beside the [`Beta`](crate::Beta), for a loss
/// as a share of a sum insured or a damage ratio, whose distribution
/// function and quantile are closed, so it samples by inverse transform at
/// the cost of two powers. `z` is a beta variable with shapes 1 and `b`:
/// `a = 1` gives the beta with shapes 1 and `b`, and `b = 1` the power
/// distribution `P(X <= x) = (x / θ)^a`, a beta with shapes `a` and 1.
///
/// `E[X^k] = θ^k b B(1 + k/a, b)`, with `B` the beta function, and
/// `E[min(X, u)^k] = E[X^k] I_z(k/a, b + 1)`, with `I` the regularized
/// incomplete beta function.
///
/// ```
/// use prospicio_prob::{Distribution, Kumaraswamy, Severity};
///
/// // Shapes 1 and 1 on [0, 10] are uniform.
/// let d = Kumaraswamy::new(1.0, 1.0, 10.0).unwrap();
/// assert!((d.mean() - 5.0).abs() < 1e-12);
/// assert!((d.lev(4.0) - (4.0 - 0.8)).abs() < 1e-12);
/// // The quantile is closed: 1 - (1 - z)^3 = 0.875 at z = (x / 10)^2 = 0.5.
/// let d = Kumaraswamy::new(2.0, 3.0, 10.0).unwrap();
/// assert!((d.quantile(0.875).unwrap() - 50f64.sqrt()).abs() < 1e-12);
/// assert_eq!(d.quantile(1.0).unwrap(), 10.0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Kumaraswamy {
    a: f64,
    b: f64,
    scale: f64,
}

/// `ln(1 - e^t)` for `t <= 0`: by `exp_m1` where `e^t` is above a half and
/// by `ln_1p` below, so that neither end loses digits.
fn ln_one_minus_exp(t: f64) -> f64 {
    if t > -std::f64::consts::LN_2 {
        (-t.exp_m1()).ln()
    } else {
        (-t.exp()).ln_1p()
    }
}

/// From this argument on the difference of two log-gammas is taken from
/// Stirling's series, whose sixth term is below `1e-17` there.
const STIRLING_FROM: f64 = 20.0;

/// `ln(Γ(1 + r) Γ(1 + b) / Γ(1 + r + b))`, the logarithm of `E[(X / θ)^k]`
/// at `r = k/a`; it is symmetric in `r` and `b`.
///
/// With `x` one more than the larger of the two and `s` the smaller, it is
/// `ln Γ(1 + s) + ln Γ(x) - ln Γ(x + s)`. The two log-gammas at `x` are of
/// size `x ln x` and their difference of size `s ln x`, so their rounding
/// would be the whole of the moment from `x` near `1e14` (a large `b`, the
/// family's Weibull limit, or a small `a`). From [`STIRLING_FROM`] the
/// difference is therefore written out from Stirling's series,
/// `ln Γ(x) = (x - 1/2) ln x - x + ln(2π)/2 + 1/(12x) - 1/(360x³) + ...`:
/// `-(x - 1/2) ln_1p(s/x) - s ln(x + s) + s` and the difference of the two
/// tails, in which nothing is larger than `s ln(x + s)`.
fn ln_moment(r: f64, b: f64) -> f64 {
    let (s, larger) = if r < b { (r, b) } else { (b, r) };
    let x = 1.0 + larger;
    if x < STIRLING_FROM {
        return ln_gamma(1.0 + r) + ln_gamma(1.0 + b) - ln_gamma(1.0 + r + b);
    }
    let tail = |x: f64| {
        let f = 1.0 / (x * x);
        let odd = -1.0 / 360.0 + f * (1.0 / 1260.0 + f * (-1.0 / 1680.0 + f / 1188.0));
        (1.0 / 12.0 + f * odd) / x
    };
    ln_gamma(1.0 + s) - (x - 0.5) * (s / x).ln_1p() - s * (x + s).ln() + s + tail(x) - tail(x + s)
}

/// A step in `1/a` or in `b` below this is short: [`ln_second_ratio`] takes
/// a difference of log-gammas over it as the integral of the derivative.
const SHORT_STEP: f64 = 0.25;

/// `ψ''(x)`, the derivative of the trigamma function, for `x > 0`: the
/// recurrence `ψ''(x) = ψ''(x + 1) - 2/x³` up to 20, then the asymptotic
/// series, whose first omitted term is below `1e-15` of the whole there.
fn tetragamma(x: f64) -> f64 {
    let mut x = x;
    let mut acc = 0.0;
    while x < 20.0 {
        acc -= 2.0 / (x * x * x);
        x += 1.0;
    }
    let f = 1.0 / (x * x);
    let high = 1.0 / 6.0 + f * (-1.0 / 6.0 + f * (3.0 / 10.0 - f * 5.0 / 6.0));
    acc - f * (1.0 + 1.0 / x + f * (0.5 - f * high))
}

/// `∫_0^hi f`, for an `f` with no singularity within 1 of the range and a
/// range of at most [`SHORT_STEP`], which the 8-point rule integrates to
/// rounding.
fn short_integral(f: impl Fn(f64) -> f64, hi: f64) -> f64 {
    let done: std::result::Result<f64, std::convert::Infallible> =
        gauss_legendre(|x| Ok(f(x)), 0.0, hi);
    done.unwrap_or(f64::NAN)
}

/// `D = ln E[X²] - 2 ln E[X]` at `r = 1/a`, the logarithm of one more than
/// the squared coefficient of variation, where `E[X²] - E[X]²` would
/// cancel; `None` where it does not (both steps long).
///
/// With `f(t) = ln Γ(1 + t) - ln Γ(1 + t + b)`, `D = f(2r) - 2 f(r) + f(0)`:
/// a second difference in `t` with step `r` of a first difference in the
/// argument with step `b`, so
/// `D = -∫_0^b ∫_0^r ∫_0^r ψ''(1 + v + s + t) ds dt dv`, whose integrand has
/// one sign. `D` is small when `r` is (a large `a`, the loss within `θ/a`
/// of the top: of order `r²`) or when `b` is (the loss at the top but for a
/// probability of order `b`), and the differences then cancel: at `b = 1`
/// they left the variance `1e-6` off at `a = 1e5` and a tenth off at
/// `1e8`. A short step is therefore integrated and a long one differenced:
/// `ψ'(1 + s) - ψ'(1 + b + s)` across a long `b`,
/// `ψ(1 + v + 2r) - 2 ψ(1 + v + r) + ψ(1 + v)` across a long `r`. The square
/// `[0, r]²` is the integral over `s` in `[0, r]` of `s` times the sum of
/// the integrand at `s` and at `2r - s`.
fn ln_second_ratio(r: f64, b: f64) -> Option<f64> {
    let across_b = |s: f64| {
        if b < SHORT_STEP {
            -short_integral(|v| tetragamma(1.0 + s + v), b)
        } else {
            trigamma(1.0 + s) - trigamma(1.0 + b + s)
        }
    };
    if r < SHORT_STEP {
        Some(short_integral(
            |s| s * (across_b(s) + across_b(2.0 * r - s)),
            r,
        ))
    } else if b < SHORT_STEP {
        let across_r = |x: f64| digamma(x + 2.0 * r) - 2.0 * digamma(x + r) + digamma(x);
        Some(-short_integral(|v| across_r(1.0 + v), b))
    } else {
        None
    }
}

impl Kumaraswamy {
    /// Kumaraswamy with shapes `a > 0`, `b > 0` on `[0, θ]`, `θ > 0`.
    pub fn new(a: f64, b: f64, scale: f64) -> Result<Self> {
        for (name, v) in [("a", a), ("b", b), ("scale", scale)] {
            if !(v.is_finite() && v > 0.0) {
                return Err(Error::InvalidParameter {
                    name,
                    value: v,
                    reason: "must be finite and positive",
                });
            }
        }
        Ok(Self { a, b, scale })
    }

    /// First shape `a`, the power of `x / θ`.
    pub fn a(&self) -> f64 {
        self.a
    }

    /// Second shape `b`, the power of `1 - (x / θ)^a`.
    pub fn b(&self) -> f64 {
        self.b
    }

    /// Scale `θ`, the top of the support.
    pub fn scale(&self) -> f64 {
        self.scale
    }

    /// Log density at `x`,
    /// `ln(a b / θ) + (a - 1) ln(x / θ) + (b - 1) ln(1 - (x / θ)^a)`; `-inf`
    /// outside the support. At zero the density is infinite for `a < 1`
    /// and zero for `a > 1`, and at `θ` it is infinite for `b < 1` and zero
    /// for `b > 1`.
    ///
    /// ```
    /// use prospicio_prob::Kumaraswamy;
    ///
    /// // Shapes 2 and 1 on [0, 4]: f(x) = 2 x / 16.
    /// let d = Kumaraswamy::new(2.0, 1.0, 4.0).unwrap();
    /// assert!((d.ln_pdf(3.0) - (6.0f64 / 16.0).ln()).abs() < 1e-14);
    /// ```
    pub fn ln_pdf(&self, x: f64) -> f64 {
        if !(0.0..=self.scale).contains(&x) {
            return f64::NEG_INFINITY;
        }
        let (a, b) = (self.a, self.b);
        let front = (a * b / self.scale).ln();
        // At an end the other factor is 1, and the end's own is 1 as well
        // when its shape is 1.
        let end = |shape: f64| {
            if shape < 1.0 {
                f64::INFINITY
            } else if shape == 1.0 {
                front
            } else {
                f64::NEG_INFINITY
            }
        };
        if x == 0.0 {
            return end(a);
        }
        if x == self.scale {
            return end(b);
        }
        let (z, y) = self.powers(x);
        // A factor whose shape is 1 is 1 whatever its base, and is left
        // out: a base that rounds to zero would make it `0 * -inf`.
        let power = |shape: f64, ln_base: f64| {
            if shape == 1.0 {
                0.0
            } else {
                (shape - 1.0) * ln_base
            }
        };
        front + power(a, self.ln_ratio(x)) + power(b, ln_complement(z, y))
    }

    /// `ln(x / θ)` for `0 < x < θ`. In the upper half of the support it is
    /// `ln_1p` of the distance to the top over `θ`, a difference that is
    /// exact, where the logarithm of the rounded ratio would keep fewer
    /// digits the nearer `x` is to `θ`. A ratio below the smallest normal
    /// number has lost digits or is zero, and the two logarithms are
    /// taken apart.
    fn ln_ratio(&self, x: f64) -> f64 {
        let ratio = x / self.scale;
        if x > 0.5 * self.scale {
            ((x - self.scale) / self.scale).ln_1p()
        } else if ratio < f64::MIN_POSITIVE {
            x.ln() - self.scale.ln()
        } else {
            ratio.ln()
        }
    }

    /// `z = (x / θ)^a` and `1 - z` for `0 < x < θ`, each to its own digits:
    /// where `z` is above a half, `1 - z` is `-exp_m1(a ln(x / θ))`, which
    /// the difference from 1 would round. Below a half `z` is the power of
    /// the ratio, or the exponential of its logarithm where the ratio is
    /// below the smallest normal number ([`Kumaraswamy::ln_ratio`]).
    fn powers(&self, x: f64) -> (f64, f64) {
        let t = self.a * self.ln_ratio(x);
        if t > -std::f64::consts::LN_2 {
            (t.exp(), -t.exp_m1())
        } else {
            let ratio = x / self.scale;
            let z = if ratio < f64::MIN_POSITIVE {
                t.exp()
            } else {
                ratio.powf(self.a)
            };
            (z, 1.0 - z)
        }
    }

    /// `E[X^k] = θ^k b B(1 + k/a, b) = θ^k Γ(1 + k/a) Γ(b + 1) / Γ(1 + k/a + b)`.
    fn raw_moment(&self, k: f64) -> f64 {
        self.scale.powf(k) * ln_moment(k / self.a, self.b).exp()
    }

    /// Where the incomplete beta function with shapes `p = j/a` and
    /// `q = b + 1` changes from its own continued fraction to its
    /// complement's: `(p + 1) / (p + q + 2)`, as `1 / (1 + (q + 1) / (p + 1))`
    /// for an infinite `p`.
    fn centre(&self, j: i32) -> f64 {
        1.0 / (1.0 + (self.b + 2.0) / (f64::from(j) / self.a + 1.0))
    }

    /// `E[min(X, u)^j]` and `E[X^j; X > u] - u^j S(u)` for `0 < u < θ`, which
    /// sum to `E[X^j]`: its parts below and above `z = (u / θ)^a` in the
    /// incomplete beta integral with shapes `p = j/a` and `q = b + 1`.
    ///
    /// The part on whose side of the centre of that beta distribution `z`
    /// lies is one term, and the other is `E[X^j]` less it. `E[X^j]` is
    /// `θ^j p B(p, q)`, and the incomplete beta function's front factor
    /// divides by `B(p, q)`, so the term needs no beta function:
    /// `E[X^j] I_z(p, q) = u^j (1 - z)^q C(p, q; z)` below the centre and
    /// `E[X^j] I_{1-z}(q, p) = u^j (1 - z)^q (p/q) C(q, p; 1 - z)` above,
    /// with `C` the continued fraction
    /// ([`beta_fraction`](prospicio_math::special::beta_fraction)), which
    /// takes `z` and `1 - z` each to its own digits
    /// ([`Kumaraswamy::powers`]). A beta function as a difference of
    /// log-gammas would be off by `2^-52 b ln b`. Where `z` has underflowed
    /// to zero the first term is `u^j`, as it should be.
    fn parts(&self, j: i32, u: f64) -> (f64, f64) {
        let (z, y) = self.powers(u);
        let (p, q) = (f64::from(j) / self.a, self.b + 1.0);
        let whole = self.raw_moment(f64::from(j));
        let front = u.powi(j) * (q * ln_complement(z, y)).exp();
        // A part within rounding of the whole leaves a difference of
        // either sign; a NaN stays one.
        let rest = |part: f64| {
            let rest = whole - part;
            if rest < 0.0 { 0.0 } else { rest }
        };
        if z < self.centre(j) {
            let limited = front * beta_fraction(p, q, z, y);
            (limited, rest(limited))
        } else {
            let tail = front * (p / q) * beta_fraction(q, p, y, z);
            (rest(tail), tail)
        }
    }
}

/// `ln(1 - z)` from `z` and `1 - z` as [`Kumaraswamy::powers`] gives them:
/// the logarithm of the complement where it is below a half, and `ln_1p`
/// of `-z` where `z` is, which a `z` below the rounding of 1 needs.
fn ln_complement(z: f64, y: f64) -> f64 {
    if y < 0.5 { y.ln() } else { (-z).ln_1p() }
}

/// With `w = (x / θ)^a`, `j ∫ x^(j-1) S(x) dx = θ^j (j/a) ∫ w^(j/a - 1)
/// (1 - w)^b dw`, an incomplete beta integral with shapes `j/a` and
/// `b + 1` whose whole is `E[X^j]`. The limited moment and the tail moment
/// are therefore the parts of `E[X^j]` below and above `z = (u / θ)^a`
/// ([`Kumaraswamy::parts`]), and the tail moment is not formed as the
/// difference of `E[X^j; X > u]` and `u^j S(u)`, which cancels near the top
/// of the support.
impl Moments for Kumaraswamy {
    fn third(&self) -> f64 {
        self.raw_moment(3.0)
    }

    fn fourth(&self) -> Option<f64> {
        Some(self.raw_moment(4.0))
    }

    /// `E[X^j] I_z(j/a, b + 1)`.
    fn limited(&self, j: i32, u: f64) -> f64 {
        if u <= 0.0 {
            return 0.0;
        }
        if u >= self.scale {
            return self.raw_moment(f64::from(j));
        }
        self.parts(j, u).0
    }

    /// `E[X^j] I_{1-z}(b + 1, j/a)`.
    fn tail(&self, j: i32, u: f64) -> f64 {
        if u <= 0.0 {
            return self.raw_moment(f64::from(j));
        }
        if u >= self.scale {
            return 0.0;
        }
        self.parts(j, u).1
    }

    /// Where `z` is the centre at which [`Kumaraswamy::parts`] changes
    /// sides, so that a layer integral takes limited moments where those
    /// are the one term and tail moments where these are. The mean is not
    /// that point: with a small `a` it lies far below it, and a limit
    /// between the two had its limited moment as the whole less a tail
    /// moment that is the whole to rounding.
    fn pivot(&self, j: i32) -> Option<f64> {
        Some(self.scale * (self.centre(j).ln() / self.a).exp())
    }
}

severity_from_moments!(Kumaraswamy);

impl Distribution for Kumaraswamy {
    /// `θ b B(1 + 1/a, b)`.
    fn mean(&self) -> f64 {
        self.raw_moment(1.0)
    }

    /// `θ² b B(1 + 2/a, b)` less the square of the mean, or the square of
    /// the mean times `exp_m1` of `ln E[X²] - 2 ln E[X]` where that
    /// difference cancels (`a` above 4 or `b` below a quarter). A logarithm
    /// that is not finite (`2/a` overflows) is left to the difference,
    /// which is NaN there.
    fn variance(&self) -> f64 {
        let m = self.mean();
        match ln_second_ratio(1.0 / self.a, self.b) {
            Some(d) if d.is_finite() => m * m * d.exp_m1(),
            _ => self.raw_moment(2.0) - m * m,
        }
    }

    /// `1 - (1 - z)^b` as `-exp_m1(b ln(1 - z))`.
    fn cdf(&self, x: f64) -> f64 {
        if x <= 0.0 {
            return 0.0;
        }
        if x >= self.scale {
            return 1.0;
        }
        let (z, y) = self.powers(x);
        -(self.b * ln_complement(z, y)).exp_m1()
    }

    /// `(1 - z)^b`.
    fn survival(&self, x: f64) -> f64 {
        if x <= 0.0 {
            return 1.0;
        }
        if x >= self.scale {
            return 0.0;
        }
        let (z, y) = self.powers(x);
        (self.b * ln_complement(z, y)).exp()
    }

    /// `θ (1 - (1 - p)^(1/b))^(1/a)`, in logarithms: with
    /// `s = ln_1p(-p) / b`, the logarithm of `1 - z`, it is
    /// `θ exp(ln(1 - e^s) / a)`, with `ln θ` inside the exponential where
    /// the ratio to the scale is below the smallest normal number.
    fn quantile(&self, p: f64) -> Result<f64> {
        check_probability(p)?;
        if p == 0.0 {
            return Ok(0.0);
        }
        if p == 1.0 {
            return Ok(self.scale);
        }
        let s = (-p).ln_1p() / self.b;
        let ln_ratio = ln_one_minus_exp(s) / self.a;
        let ratio = ln_ratio.exp();
        Ok(if ratio < f64::MIN_POSITIVE {
            (self.scale.ln() + ln_ratio).exp()
        } else {
            self.scale * ratio
        })
    }
}

#[cfg(test)]
mod tests {
    use prospicio_core::StreamRng;
    use prospicio_math::special::beta_inc;

    use super::*;
    use crate::{Beta, Dist, Severity};

    /// `∫_lo^hi f` on panels that halve towards both ends, 60 times each,
    /// so that an end where `f` has an unbounded derivative (a power
    /// below 1) is resolved; what is left beyond the last panel is `2^-61`
    /// of the range.
    fn integral(f: &dyn Fn(f64) -> f64, lo: f64, hi: f64) -> f64 {
        let panel = |from: f64, to: f64| {
            (0..8)
                .map(|i| {
                    let at = |k: i32| from + (to - from) * f64::from(k) / 8.0;
                    prospicio_math::integrate::gauss_legendre(
                        |x| Ok::<_, ()>(f(x)),
                        at(i),
                        at(i + 1),
                    )
                    .unwrap()
                })
                .sum::<f64>()
        };
        let half = 0.5 * (hi - lo);
        (1..=60)
            .map(|k| {
                let (near, far) = (half * 0.5f64.powi(k), half * 0.5f64.powi(k - 1));
                panel(lo + near, lo + far) + panel(hi - far, hi - near)
            })
            .sum()
    }

    const SHAPES: [f64; 6] = [0.2, 0.5, 1.0, 2.0, 7.0, 50.0];

    #[test]
    fn the_distribution_function_and_the_quantile_are_inverse() {
        // Each composition is tested where it is well conditioned. With
        // `e = x f(x) / F(x)`, the relative change of `F` per relative
        // change of `x`, a rounding of `x` moves `F(Q(p))` by `e` units in
        // the last place and a rounding of `F` moves `Q(F(x))` by `1 / e`:
        // near the top with `b < 1`, `x` cannot hold the digits of `p`
        // (at `a = 50`, `b = 0.2`, `p = 0.99`, `e` is about `1e9`), and
        // where `F` is flat `p` cannot hold those of `x`. So `F(Q(p)) = p`
        // is asserted where `e <= 1` and `Q(F(x)) = x` where `e >= 1`.
        let (mut forward, mut backward) = (0, 0);
        for a in SHAPES {
            for b in SHAPES {
                let d = Kumaraswamy::new(a, b, 1000.0).unwrap();
                let elasticity = |x: f64| d.ln_pdf(x).exp() * x / d.cdf(x);
                for p in [
                    1e-9,
                    1e-4,
                    0.01,
                    0.1,
                    0.3,
                    0.5,
                    0.7,
                    0.9,
                    0.99,
                    0.9999,
                    1.0 - 1e-9,
                ] {
                    let x = d.quantile(p).unwrap();
                    assert!((0.0..=1000.0).contains(&x), "{a} {b} {p}: {x}");
                    if x > 0.0 && x < 1000.0 && elasticity(x) <= 1.0 {
                        assert!((d.cdf(x) / p - 1.0).abs() < 1e-12, "{a} {b} {p}");
                        forward += 1;
                    }
                }
                for share in [1e-12, 1e-6, 0.001, 0.05, 0.2, 0.5, 0.8, 0.95, 0.999] {
                    let x = 1000.0 * share;
                    let p = d.cdf(x);
                    assert!((d.survival(x) + p - 1.0).abs() < 1e-14, "{a} {b} {x}");
                    if p > 0.0 && p < 1.0 && elasticity(x) >= 1.0 {
                        let back = d.quantile(p).unwrap();
                        assert!((back / x - 1.0).abs() < 1e-12, "{a} {b} {x}");
                        backward += 1;
                    }
                }
            }
        }
        // Both kinds of point are met many times over the grid. Where `e`
        // is 1 exactly (the uniform, shapes 1 and 1) rounding decides the
        // side, so the counts may differ by a few between platforms.
        assert!(forward > 100 && backward > 100, "{forward} {backward}");
        let d = Kumaraswamy::new(2.0, 3.0, 1000.0).unwrap();
        assert_eq!(d.quantile(0.0).unwrap(), 0.0);
        assert_eq!(d.quantile(1.0).unwrap(), 1000.0);
        assert!(d.quantile(-0.1).is_err() && d.quantile(1.1).is_err());
        assert!(d.quantile(f64::NAN).is_err());
        assert_eq!((d.cdf(-1.0), d.cdf(0.0), d.cdf(1000.0)), (0.0, 0.0, 1.0));
        assert_eq!((d.survival(0.0), d.survival(2000.0)), (1.0, 0.0));
    }

    #[test]
    fn the_powers_keep_their_digits_at_extreme_shapes() {
        let ln2 = std::f64::consts::LN_2;
        // At `(x / θ)^a = 1/2` the survival function is `2^-b`. With
        // `a = 1e-3` that is `x = 2^-1000`.
        let x = 0.5f64.powi(1000);
        for (b, survival) in [(1e3, 0.5f64.powi(1000)), (1e-3, (-1e-3 * ln2).exp())] {
            let d = Kumaraswamy::new(1e-3, b, 1.0).unwrap();
            assert!((d.survival(x) / survival - 1.0).abs() < 1e-12, "{b}");
        }
        // The distribution function there, at `b = 1e-3`, is
        // `1 - 2^-b = h (1 - h/2 + h²/6 - h³/24)` with `h = b ln 2`, the
        // next term being `h^4 / 120 = 2e-15` of it: `1 - (1 - z)^b` formed
        // from the power would keep twelve digits of it.
        let h = 1e-3 * ln2;
        let small = h * (1.0 - h / 2.0 + h * h / 6.0 - h * h * h / 24.0);
        let d = Kumaraswamy::new(1e-3, 1e-3, 1.0).unwrap();
        assert!((d.cdf(x) / small - 1.0).abs() < 1e-13);
        assert!((d.quantile(d.cdf(x)).unwrap() / x - 1.0).abs() < 1e-11);
        // With `a = 1e3`, `z = 0.9^1000 = 1.7e-46` at `x = 0.9`, below the
        // rounding of 1: `F = 1 - (1 - z)^b = b z` to forty digits, which
        // `1 - z` formed first would return as zero.
        let z = 0.9f64.powi(1000);
        for b in [1e-3, 1.0, 1e3] {
            let d = Kumaraswamy::new(1e3, b, 1.0).unwrap();
            assert!((d.cdf(0.9) / (b * z) - 1.0).abs() < 1e-12, "{b}");
            assert!(
                (d.quantile(b * z).unwrap() / 0.9 - 1.0).abs() < 1e-13,
                "{b}"
            );
            assert_eq!(d.survival(0.9), 1.0);
        }
        // Near the top of `[0, 3]`, with `g = 1 - x / θ = 1e-12` and
        // `a = 1e-3`: `ln(x / θ) = -g (1 + g/2)`, so `1 - z = a g (1 + g/2)`
        // to a part in `1e15` and `S` is its square at `b = 2`. The
        // difference `θ - x` is exact; the ratio `x / θ` rounds to a part
        // in `1e16`, which is a part in `1e4` of its logarithm.
        let top = 3.0 * (1.0 - 1e-12);
        let gap: f64 = (3.0 - top) / 3.0;
        let d = Kumaraswamy::new(1e-3, 2.0, 3.0).unwrap();
        let want = (1e-3 * gap * (1.0 + 0.5 * gap)).powi(2);
        assert!((d.survival(top) / want - 1.0).abs() < 1e-12);
        let rounded = (1e-3 * (top / 3.0).ln()).powi(2);
        assert!((rounded / want - 1.0).abs() > 1e-6);
        // Both shapes large: a narrow distribution just below the top,
        // whose median has `1 - z = 2^(-1/b)`.
        let d = Kumaraswamy::new(1e3, 1e3, 1.0).unwrap();
        let median = d.quantile(0.5).unwrap();
        let want = (-(-ln2 / 1e3).exp_m1()).powf(1e-3);
        assert!((median / want - 1.0).abs() < 1e-13);
        assert!((d.cdf(median) / 0.5 - 1.0).abs() < 1e-12);
    }

    #[test]
    fn the_moments_agree_with_the_quantile_integrated() {
        for (a, b) in [
            (2.0, 3.0),
            (0.7, 1.5),
            (5.0, 0.8),
            (0.3, 4.0),
            (1.0, 1.0),
            (12.0, 9.0),
        ] {
            let d = Kumaraswamy::new(a, b, 10.0).unwrap();
            // `E[X^k] = ∫_0^1 Q(p)^k dp`, and `θ^k b B(1 + k/a, b)` with
            // the beta function written out in gamma functions.
            let numeric = |k: i32| integral(&|p| d.quantile(p).unwrap().powi(k), 0.0, 1.0);
            let closed = |k: i32| {
                let r = f64::from(k) / a;
                let ln_beta = ln_gamma(1.0 + r) + ln_gamma(b) - ln_gamma(1.0 + r + b);
                10f64.powi(k) * b * ln_beta.exp()
            };
            let moments = [
                d.mean(),
                d.variance() + d.mean().powi(2),
                d.third_moment().unwrap(),
                d.fourth_moment().unwrap(),
            ];
            for (k, got) in (1..).zip(moments) {
                assert!((got / numeric(k) - 1.0).abs() < 1e-12, "{a} {b} {k}");
                assert!((got / closed(k) - 1.0).abs() < 1e-13, "{a} {b} {k}");
            }
            let variance = closed(2) - closed(1).powi(2);
            assert!((d.variance() / variance - 1.0).abs() < 1e-11, "{a} {b}");
            assert_eq!(d.layer_third_moment(f64::INFINITY, 0.0), moments[2]);
        }
        // Shapes 1 and 1 are uniform on [0, θ]: θ/2 and θ²/12.
        let uniform = Kumaraswamy::new(1.0, 1.0, 10.0).unwrap();
        assert!((uniform.mean() - 5.0).abs() < 1e-13);
        assert!((uniform.variance() - 100.0 / 12.0).abs() < 1e-12);
        // A power distribution with `a = 2`: `E[X^k] = θ^k a / (a + k)`.
        let power = Kumaraswamy::new(2.0, 1.0, 10.0).unwrap();
        assert!((power.mean() - 20.0 / 3.0).abs() < 1e-13);
        assert!((power.fourth_moment().unwrap() / (1e4 / 3.0) - 1.0).abs() < 1e-13);
    }

    #[test]
    fn the_shape_statistics_come_from_the_closed_moments() {
        // Uniform: skewness 0 and excess kurtosis -6/5.
        let uniform = Dist::from(Kumaraswamy::new(1.0, 1.0, 10.0).unwrap());
        assert!(uniform.skewness().abs() < 1e-12);
        assert!((uniform.excess_kurtosis() + 1.2).abs() < 1e-12);
        // The power distribution with `a = 2` is a beta with shapes
        // `p = 2` and `q = 1`, whose skewness is
        // `2 (q - p) sqrt(p + q + 1) / ((p + q + 2) sqrt(p q))`
        // `= -4 / (5 sqrt(2))` and whose excess kurtosis is
        // `6 ((p - q)² (p + q + 1) - p q (p + q + 2)) /
        // (p q (p + q + 2) (p + q + 3)) = 6 (4 - 10) / 60`.
        let power = Dist::from(Kumaraswamy::new(2.0, 1.0, 10.0).unwrap());
        assert!((power.skewness() + 4.0 / (5.0 * 2f64.sqrt())).abs() < 1e-12);
        assert!((power.excess_kurtosis() + 0.6).abs() < 1e-12);
        // And any member against its central moments from the quantile.
        let d = Kumaraswamy::new(0.7, 1.5, 10.0).unwrap();
        let mean = d.mean();
        let central = |k: i32| integral(&|p| (d.quantile(p).unwrap() - mean).powi(k), 0.0, 1.0);
        let sd = central(2).sqrt();
        let any = Dist::from(d);
        assert!((any.skewness() - central(3) / sd.powi(3)).abs() < 1e-10);
        assert!((any.excess_kurtosis() - (central(4) / sd.powi(4) - 3.0)).abs() < 1e-10);
    }

    #[test]
    fn shape_one_is_a_beta() {
        // `a = 1` is the beta with shapes 1 and `b`, and `b = 1` the power
        // distribution, the beta with shapes `a` and 1.
        for shape in [0.3, 1.0, 2.5, 40.0] {
            for (k, beta) in [
                (
                    Kumaraswamy::new(1.0, shape, 100.0).unwrap(),
                    Beta::new(1.0, shape, 100.0).unwrap(),
                ),
                (
                    Kumaraswamy::new(shape, 1.0, 100.0).unwrap(),
                    Beta::new(shape, 1.0, 100.0).unwrap(),
                ),
            ] {
                let close = |got: f64, want: f64, what: &str| {
                    assert!(
                        (got / want - 1.0).abs() < 1e-10,
                        "{what} {shape}: {got} {want}"
                    );
                };
                for x in [0.5, 10.0, 37.0, 80.0, 99.0] {
                    close(k.cdf(x), beta.cdf(x), "cdf");
                    close(k.survival(x), beta.survival(x), "survival");
                    close(k.lev(x), beta.lev(x), "lev");
                }
                for p in [0.01, 0.3, 0.5, 0.9, 0.999] {
                    close(
                        k.quantile(p).unwrap(),
                        beta.quantile(p).unwrap(),
                        "quantile",
                    );
                }
                close(k.mean(), beta.mean(), "mean");
                close(k.variance(), beta.variance(), "variance");
                close(k.layer(20.0, 30.0), beta.layer(20.0, 30.0), "layer");
                close(
                    k.layer_second_moment(20.0, 30.0),
                    beta.layer_second_moment(20.0, 30.0),
                    "second moment",
                );
                close(
                    k.third_moment().unwrap(),
                    beta.third_moment().unwrap(),
                    "third",
                );
            }
        }
    }

    #[test]
    fn the_tail_moments_do_not_cancel_near_the_top() {
        // With `a = 1` the survival function is `(1 - x / θ)^b`, so
        // `E[(X - u)+] = θ (1 - u / θ)^(b + 1) / (b + 1)` and
        // `E[((X - u)+)²] = 2 θ² (1 - u / θ)^(b + 2) / ((b + 1) (b + 2))`.
        // At `b = 40` and `u = 0.99 θ` the first is `2.4e-82` against a
        // mean of `2.4`: the one-term tail moment holds it, where a
        // difference of `E[X; X > u]` and `u S(u)` keeps ten digits.
        for (b, u) in [(40.0, 99.0), (2.5, 99.999), (0.3, 50.0), (40.0, 5.0)] {
            let d = Kumaraswamy::new(1.0, b, 100.0).unwrap();
            // The difference first: it is exact, where `1 - u / 100` rounds.
            let y: f64 = (100.0 - u) / 100.0;
            let stop = 100.0 * y.powf(b + 1.0) / (b + 1.0);
            let second = 2e4 * y.powf(b + 2.0) / ((b + 1.0) * (b + 2.0));
            assert!((d.stop_loss(u) / stop - 1.0).abs() < 1e-12, "{b} {u}");
            let wide = d.layer(f64::INFINITY, u);
            assert!((wide / stop - 1.0).abs() < 1e-12, "{b} {u}");
            let got = d.layer_second_moment(f64::INFINITY, u);
            assert!((got / second - 1.0).abs() < 1e-9, "{b} {u}: {got}");
        }
    }

    #[test]
    fn the_limited_moments_are_the_partial_moments_and_the_rectangle() {
        // `E[X^k; X <= x] = θ^k b B(z; 1 + k/a, b) = E[X^k] I_z(1 + k/a, b)`
        // with `z = (x / θ)^a`, so `E[min(X, u)^k]` is that and
        // `u^k S(u)`; and against the survival function integrated,
        // `E[min(X, u)^k] = k ∫_0^u x^(k-1) S(x) dx`.
        for (a, b) in [(2.0, 3.0), (0.7, 1.5), (5.0, 0.8), (0.3, 4.0), (12.0, 9.0)] {
            let d = Kumaraswamy::new(a, b, 10.0).unwrap();
            for u in [0.01, 0.5, 3.0, 7.0, 9.5] {
                let z = (u / 10.0f64).powf(a);
                for k in [1, 2] {
                    let kf = f64::from(k);
                    let partial = d.raw_moment(kf) * beta_inc(1.0 + kf / a, b, z);
                    let want = partial + u.powi(k) * d.survival(u);
                    let got = d.limited(k, u);
                    assert!((got / want - 1.0).abs() < 1e-12, "{a} {b} {u} {k}");
                    let numeric = kf * integral(&|x| x.powi(k - 1) * d.survival(x), 0.0, u);
                    assert!((got / numeric - 1.0).abs() < 1e-12, "{a} {b} {u} {k}");
                }
                assert_eq!(d.lev(u), d.limited(1, u));
                let total = d.lev(u) + d.stop_loss(u);
                assert!((total / d.mean() - 1.0).abs() < 1e-13, "{a} {b} {u}");
            }
            let stacked = d.layer(5.0, 0.0) + d.layer(15.0, 5.0);
            assert!((stacked / d.layer(20.0, 0.0) - 1.0).abs() < 1e-12);
            let m2 = d.layer_second_moment(f64::INFINITY, 0.0);
            assert!((m2 / (d.variance() + d.mean().powi(2)) - 1.0).abs() < 1e-12);
            assert_eq!(d.layer(1.0, 10.0), 0.0);
            assert_eq!(d.lev(-1.0), -1.0);
            assert_eq!(d.lev(f64::INFINITY), d.mean());
            assert!(d.lev(f64::NAN).is_nan() && d.stop_loss(f64::NAN).is_nan());
        }
    }

    #[test]
    fn the_density_is_the_slope_of_the_distribution_function() {
        for (a, b) in [(2.0, 3.0), (0.7, 1.5), (5.0, 0.8), (1.0, 1.0)] {
            let d = Kumaraswamy::new(a, b, 10.0).unwrap();
            for (lo, hi) in [(0.5, 2.0), (2.0, 6.0), (6.0, 9.5)] {
                let mass = integral(&|x| d.ln_pdf(x).exp(), lo, hi);
                let want = d.cdf(hi) - d.cdf(lo);
                assert!((mass / want - 1.0).abs() < 1e-12, "{a} {b} {lo}");
            }
            assert_eq!(d.ln_pdf(-1.0), f64::NEG_INFINITY);
            assert_eq!(d.ln_pdf(10.5), f64::NEG_INFINITY);
            assert_eq!(d.ln_pdf(f64::NAN), f64::NEG_INFINITY);
        }
        // At the ends: infinite for a shape below 1, zero above, and the
        // other factor alone at 1.
        let d = Kumaraswamy::new(0.5, 2.0, 10.0).unwrap();
        assert_eq!(d.ln_pdf(0.0), f64::INFINITY);
        assert_eq!(d.ln_pdf(10.0), f64::NEG_INFINITY);
        let d = Kumaraswamy::new(1.0, 3.0, 10.0).unwrap();
        assert!((d.ln_pdf(0.0) - 0.3f64.ln()).abs() < 1e-14);
        let d = Kumaraswamy::new(3.0, 1.0, 10.0).unwrap();
        assert!((d.ln_pdf(10.0) - 0.3f64.ln()).abs() < 1e-14);
    }

    #[test]
    fn a_ratio_to_the_scale_below_the_smallest_number_keeps_its_logarithm() {
        // `x / θ = 1e-330` rounds to zero. With `a = 1` the density is
        // `(b / θ) (1 - x / θ)^(b - 1) = 2 / θ` there, and `0 * ln(0)` is
        // not formed.
        let (x, scale) = (1e-30f64, 1e300f64);
        let d = Kumaraswamy::new(1.0, 2.0, scale).unwrap();
        assert!((d.ln_pdf(x) - (2.0 / scale).ln()).abs() < 1e-12);
        // With `a = 2`, `f = (2 b / θ) (x / θ)`, the second factor from
        // the two logarithms.
        let d = Kumaraswamy::new(2.0, 2.0, scale).unwrap();
        let want = (4.0 / scale).ln() + x.ln() - scale.ln();
        assert!((d.ln_pdf(x) / want - 1.0).abs() < 1e-14);
        // With `a = 1e-3`, `z = (1e-330)^0.001 = 10^-0.33` is far from
        // zero: `F = 1 - (1 - z)²`, and `Q(F)` returns to `x`.
        let d = Kumaraswamy::new(1e-3, 2.0, scale).unwrap();
        let z = 10f64.powf(-0.33);
        assert!((d.cdf(x) / (z * (2.0 - z)) - 1.0).abs() < 1e-12);
        assert!((d.survival(x) / (1.0 - z).powi(2) - 1.0).abs() < 1e-12);
        let back = d.quantile(d.cdf(x)).unwrap();
        assert!((back / x - 1.0).abs() < 1e-9, "{back}");
    }

    #[test]
    fn draws_are_the_quantiles_of_the_uniforms() {
        let d = Kumaraswamy::new(2.0, 3.0, 10.0).unwrap();
        let (mut drawn, mut uniforms) = (StreamRng::new(1337, 4), StreamRng::new(1337, 4));
        let draws = d.sample(&mut drawn, 20_000);
        for &x in &draws {
            let q = d.quantile(uniforms.next_open01()).unwrap();
            assert_eq!(x.to_bits(), q.to_bits());
        }
        let mut one = StreamRng::new(1337, 4);
        assert_eq!(d.sample_one(&mut one).to_bits(), draws[0].to_bits());
        let any = Dist::from(d);
        let again = any.sample(&mut StreamRng::new(1337, 4), 20_000);
        assert_eq!(again, draws);
        assert!(draws.iter().all(|&x| x > 0.0 && x < 10.0));
        let mean = draws.iter().sum::<f64>() / draws.len() as f64;
        assert!((mean / d.mean() - 1.0).abs() < 0.01);
    }

    #[test]
    fn each_parameter_must_be_finite_and_positive() {
        let name = |d: Result<Kumaraswamy>| match d {
            Err(Error::InvalidParameter { name, .. }) => name,
            other => panic!("{other:?}"),
        };
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(name(Kumaraswamy::new(bad, 1.0, 1.0)), "a");
            assert_eq!(name(Kumaraswamy::new(1.0, bad, 1.0)), "b");
            assert_eq!(name(Kumaraswamy::new(1.0, 1.0, bad)), "scale");
        }
        let d = Kumaraswamy::new(2.0, 3.0, 5000.0).unwrap();
        assert_eq!((d.a(), d.b(), d.scale()), (2.0, 3.0, 5000.0));
        let any = Dist::from(d);
        assert_eq!(any.family(), "kumaraswamy");
        assert_eq!(any.as_severity().unwrap().lev(700.0), d.lev(700.0));
    }

    #[test]
    fn the_limited_moments_hold_where_the_power_underflows() {
        // With `a = 1e3`, `z = (u / θ)^a` is zero at `u = 0.4 θ` and below
        // the smallest normal number at `0.48 θ`: `S = 1` on `[0, u]` to
        // rounding, so `E[min(X, u)] = u` and a layer below `u` is paid in
        // full. A limited moment formed as `E[X] I_z` was zero there.
        let d = Kumaraswamy::new(1e3, 2.0, 1.0).unwrap();
        let close = |got: f64, want: f64| assert!((got / want - 1.0).abs() < 1e-14, "{got} {want}");
        close(d.lev(0.4), 0.4);
        close(d.lev(0.48), 0.48);
        close(d.stop_loss(0.4), d.mean() - 0.4);
        close(d.layer(0.2, 0.2), 0.2);
        close(d.layer(0.24, 0.24), 0.24);
        close(d.layer_second_moment(0.24, 0.24), 0.24 * 0.24);
        assert!(d.layer_variance(0.24, 0.24).abs() < 1e-15);
        for j in [1, 2] {
            assert!(d.limited(j, f64::NAN).is_nan() && d.tail(j, f64::NAN).is_nan());
        }
        close(Kumaraswamy::new(200.0, 3.0, 1.0).unwrap().lev(0.02), 0.02);
        close(Kumaraswamy::new(50.0, 2.0, 1.0).unwrap().lev(1e-7), 1e-7);
        // With `b = 1` on `[0, 1]`, `S = 1 - x^a`, so
        // `E[min(X, u)] = u (1 - u^a / (a + 1)) = u (a + 1 - u^a) / (a + 1)`,
        // with `1 - u^a` as `-exp_m1(a ln u)`, and the mean is
        // `a / (a + 1)`. The expected excess is their difference, taken
        // here from the distance to the top, which is exact:
        // `(1 - u) - (1 - u^(a + 1)) / (a + 1)`.
        for (a, u) in [
            (1e3, 0.4),
            (1e3, 0.9),
            (1e3, 0.999),
            (1e4, 0.9),
            (1e6, 0.999),
            (1e-3, 1e-300),
            (1e-3, 0.5),
        ] {
            let d = Kumaraswamy::new(a, 1.0, 1.0).unwrap();
            let ln_power = a * f64::ln(u);
            let power = ln_power.exp();
            let got = d.lev(u);
            let lev = u * (a - ln_power.exp_m1()) / (a + 1.0);
            assert!((got / lev - 1.0).abs() < 1e-14, "{a} {u}: {got} {lev}");
            let stop = (1.0 - u) - (1.0 - u * power) / (a + 1.0);
            let got = d.stop_loss(u);
            assert!((got / stop - 1.0).abs() < 1e-11, "{a} {u}: {got} {stop}");
            let total = d.lev(u) + d.stop_loss(u);
            assert!((total / d.mean() - 1.0).abs() < 1e-14, "{a} {u}");
        }
    }

    #[test]
    fn the_moments_keep_their_digits_at_a_large_b_and_a_small_a() {
        // With `a = 1`, `E[X^k] = k! / ((b + 1) ... (b + k))` on `[0, 1]`.
        // The two log-gammas at `b` are of size `b ln b`, and their
        // difference left the mean `4e-3` off at `b = 1e13`.
        for b in [25.0, 1e3, 1e7, 1e9, 1e11, 1e13, 1e15] {
            let d = Kumaraswamy::new(1.0, b, 1.0).unwrap();
            let closed = |k: i32| (1..=k).map(|i| f64::from(i) / (b + f64::from(i))).product();
            let moments = [
                d.mean(),
                d.raw_moment(2.0),
                d.third_moment().unwrap(),
                d.fourth_moment().unwrap(),
            ];
            for (k, got) in (1..).zip(moments) {
                let want: f64 = closed(k);
                assert!((got / want - 1.0).abs() < 1e-13, "{b} {k}: {got}");
            }
        }
        // With `b = 1`, `E[X^k] = a / (a + k)`: the same difference with
        // `k/a` the large argument.
        for a in [0.04, 1e-2, 1e-5, 1e-9, 1e-11, 1e-15] {
            let d = Kumaraswamy::new(a, 1.0, 1.0).unwrap();
            for k in [1.0, 2.0, 3.0, 4.0] {
                let got = d.raw_moment(k);
                assert!((got * (a + k) / a - 1.0).abs() < 1e-13, "{a} {k}: {got}");
            }
        }
        // A step that is not an integer, by the recurrence in `b`: with
        // `r = k/a`, `E[X^k]` at `b + 1` is `(b + 1) / (b + 1 + r)` times
        // that at `b`. From `b = 15.3`, where the log-gammas are taken
        // directly, over the change to the series at 19 and on to
        // `1015.3`.
        let moment = |b: f64, k: f64| Kumaraswamy::new(2.0, b, 1.0).unwrap().raw_moment(k);
        for k in [1.0, 3.0] {
            let r = k / 2.0;
            let mut want = moment(15.3, k);
            for i in 1..=1000 {
                let b = 15.3 + f64::from(i);
                want *= b / (b + r);
                if [1, 3, 4, 5, 30, 1000].contains(&i) {
                    assert!((moment(b, k) / want - 1.0).abs() < 1e-12, "{b} {k}");
                }
            }
        }
    }

    #[test]
    fn the_limited_moments_keep_their_digits_at_a_large_b() {
        // With `a = 1` on `[0, 1]`, `S = (1 - x)^b`, so
        // `E[(X - u)+] = (1 - u)^(b + 1) / (b + 1)` and `E[min(X, u)]` is
        // `1 / (b + 1)` less it. A beta function from log-gammas at `b`
        // left both `1e-3` off at `b = 1e13`; `u b` of 1 is below the
        // centre of the incomplete beta integral and 3 above it.
        for b in [1e3, 1e7, 1e9, 1e11, 1e13] {
            let d = Kumaraswamy::new(1.0, b, 1.0).unwrap();
            for scaled in [0.01, 1.0, 3.0, 30.0] {
                let u = scaled / b;
                let ln_power = (b + 1.0) * (-u).ln_1p();
                let lev = -ln_power.exp_m1() / (b + 1.0);
                let stop = ln_power.exp() / (b + 1.0);
                assert!((d.lev(u) / lev - 1.0).abs() < 1e-13, "{b} {scaled}");
                assert!((d.stop_loss(u) / stop - 1.0).abs() < 1e-13, "{b} {scaled}");
                // `E[min(X, u)²] = 2 ∫_0^u x (1 - x)^b dx`
                // `= 2 (1 - (1 - u)^(b + 1) (1 + (b + 1) u)) / ((b + 1) (b + 2))`,
                // the bracket as `-exp_m1` of its logarithm.
                let bracket = -(ln_power + ((b + 1.0) * u).ln_1p()).exp_m1();
                let second = 2.0 * bracket / ((b + 1.0) * (b + 2.0));
                let got = d.layer_second_moment(u, 0.0);
                // At `u b = 0.01` the bracket is `5e-5`, a difference of
                // terms near 1.
                assert!((got / second - 1.0).abs() < 1e-10, "{b} {scaled}: {got}");
            }
        }
    }

    #[test]
    fn the_shape_statistics_hold_at_a_large_b() {
        // `a = 1` is the beta with shapes 1 and `b`: skewness
        // `2 (b - 1) sqrt(b + 2) / ((b + 3) sqrt(b))` and excess kurtosis
        // `6 ((b - 1)² (b + 2) - b (b + 3)) / (b (b + 3) (b + 4))`, near
        // the exponential's 2 and 6. Moments `1e-4` off gave 1.9989 and
        // 6.005 at `b = 1e11`, finite.
        for b in [1e7, 1e9, 1e11, 1e13, 1e15] {
            let any = Dist::from(Kumaraswamy::new(1.0, b, 1.0).unwrap());
            let skewness = 2.0 * (b - 1.0) * (b + 2.0).sqrt() / ((b + 3.0) * b.sqrt());
            let kurtosis =
                6.0 * ((b - 1.0).powi(2) * (b + 2.0) - b * (b + 3.0)) / (b * (b + 3.0) * (b + 4.0));
            assert!((any.skewness() - skewness).abs() < 1e-9, "{b}");
            assert!((any.excess_kurtosis() - kurtosis).abs() < 1e-9, "{b}");
        }
        // As `b` grows, `b (X / θ)^a` tends to an exponential variable with
        // mean 1, its density `(1 - t / b)^(b - 1)` being `e^-t` to a part
        // in `b`: the family's Weibull limit, with shape `a`.
        // At shape 15 the coefficient of variation is 8%, below which the
        // general route gives no excess kurtosis.
        for (a, fourth) in [(2.0, true), (15.0, false)] {
            let any = Dist::from(Kumaraswamy::new(a, 1e9, 1.0).unwrap());
            let limit = Dist::from(crate::Weibull::new(a, 1.0).unwrap());
            let (got, want) = (any.skewness(), limit.skewness());
            assert!((got - want).abs() < 1e-7, "{a}: {got} {want}");
            if fourth {
                let (got, want) = (any.excess_kurtosis(), limit.excess_kurtosis());
                assert!((got - want).abs() < 1e-7, "{a}: {got} {want}");
            }
        }
    }

    #[test]
    fn a_limit_between_the_mean_and_the_centre_keeps_its_second_moment() {
        // With a small `a` the mean is far below the point where the
        // incomplete beta integral changes sides: at `a = 0.001`, `b = 7`
        // on `[0, 2500]` the mean is `1e-13` and that point within 1% of
        // the top. A limit between the two, with the layer integral split
        // at the mean, had `E[min(X, u)²]` as the whole less a tail moment
        // that is the whole to rounding, 27% off at `u = 2.5e-9`.
        for (a, u) in [
            (0.001, 2.5e-9),
            (0.01, 2.5e-6),
            (0.005, 2.5e-6),
            (0.3, 40.0),
        ] {
            let d = Kumaraswamy::new(a, 7.0, 2500.0).unwrap();
            assert!(d.mean() < u && u < d.pivot(2).unwrap(), "{a}");
            let numeric = 2.0 * integral(&|x| x * d.survival(x), 0.0, u);
            let got = d.layer_second_moment(u, 0.0);
            assert!((got / numeric - 1.0).abs() < 1e-11, "{a}: {got} {numeric}");
            let first = integral(&|x| d.survival(x), 0.0, u);
            assert!((d.layer(u, 0.0) / first - 1.0).abs() < 1e-11, "{a}");
        }
        // The split is where `z` is the centre, for either order.
        let d = Kumaraswamy::new(2.0, 3.0, 10.0).unwrap();
        for j in [1, 2] {
            let pivot = d.pivot(j).unwrap();
            let z = (pivot / 10.0f64).powi(2);
            let p = f64::from(j) / 2.0;
            assert!((z / ((p + 1.0) / (p + 6.0)) - 1.0).abs() < 1e-14, "{j}");
        }
        // A power `a` near the smallest number leaves the top itself.
        let d = Kumaraswamy::new(1e-300, 3.0, 10.0).unwrap();
        assert_eq!(d.pivot(1), Some(10.0));
    }
    #[test]
    fn the_variance_does_not_cancel_at_a_large_a_or_a_small_b() {
        let close = |got: f64, want: f64, tol: f64, what: &str| {
            assert!((got / want - 1.0).abs() < tol, "{what}: {got} {want}");
        };
        // `b = 1` is the power distribution, with variance
        // `θ² a / ((a + 1)² (a + 2))`. `E[X²] - E[X]²` was `1e-6` off at
        // `a = 1e5` and returned `1.1e-16` for `1e-18` at `a = 1e9`.
        for a in [3.0, 5.0, 1e3, 1e5, 1e6, 1e7, 1e8, 1e9, 1e12] {
            let d = Kumaraswamy::new(a, 1.0, 1.0).unwrap();
            let want = a / ((a + 1.0).powi(2) * (a + 2.0));
            close(d.variance(), want, 1e-13, &format!("a = {a}"));
        }
        // `a = 1` is the beta with shapes 1 and `b`, with variance
        // `θ² b / ((b + 1)² (b + 2))`; on `[0, 2500]` here.
        for b in [1e-12, 1e-6, 1e-3, 0.1, 0.24, 0.26, 5.0, 1e9] {
            let d = Kumaraswamy::new(1.0, b, 2500.0).unwrap();
            let want = 6.25e6 * b / ((b + 1.0).powi(2) * (b + 2.0));
            close(d.variance(), want, 1e-13, &format!("b = {b}"));
        }
        // Both steps short, from the recurrence in `b`: `E[X^k]` at `b` is
        // `(b + 1 + k r) / (b + 1)` times that at `b + 1`, with `r = 1/a`,
        // so one more than the squared coefficient of variation is that
        // at `b + 1` times `(1 + 2ρ) / (1 + ρ)² = 1 - ρ² / (1 + ρ)²`, with
        // `ρ = r / (b + 1)`. At `b + 1` the step in `b` is long.
        let squared_cv = |a: f64, b: f64| {
            let d = Kumaraswamy::new(a, b, 1.0).unwrap();
            d.variance() / d.mean().powi(2)
        };
        for (a, b) in [(1e3, 0.2), (40.0, 0.1), (1e6, 0.05), (4.5, 0.24)] {
            let rho: f64 = 1.0 / (a * (b + 1.0));
            let step = (-(rho / (1.0 + rho)).powi(2)).ln_1p();
            let want = (squared_cv(a, b + 1.0).ln_1p() + step).exp_m1();
            close(squared_cv(a, b), want, 1e-11, &format!("{a} {b}"));
        }
        // As `b` falls to zero the squared coefficient of variation is
        // `b (2 ψ(1 + r) - ψ(1 + 2r) - ψ(1))` to a part in `1 / b`. At
        // `a = 2` the bracket is `3 - 4 ln 2`; as `r` falls to zero too it
        // is `-ψ''(1) r² = 2 ζ(3) r²` to a part of order `r`.
        let want = 1e-12 * (3.0 - 4.0 * std::f64::consts::LN_2);
        close(squared_cv(2.0, 1e-12), want, 1e-11, "a = 2");
        let zeta3 = 1.202_056_903_159_594_2;
        close(squared_cv(1e9, 1e-12), 2.0 * zeta3 * 1e-30, 1e-7, "a = 1e9");
        assert!((tetragamma(1.0) / (-2.0 * zeta3) - 1.0).abs() < 1e-14);
        // Where `2/a` overflows the logarithm is not finite, and the
        // variance is not minus the square of the mean.
        let v = Kumaraswamy::new(7e-309, 0.1, 1e300).unwrap().variance();
        assert!(v.is_nan() || v.is_sign_positive(), "{v}");
    }
}

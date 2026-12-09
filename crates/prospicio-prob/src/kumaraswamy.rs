//! The Kumaraswamy distribution, scaled to `[0, θ]`.

use prospicio_core::{Error, Result};
use prospicio_math::special::{beta_inc, ln_gamma};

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

/// `I_x(p, q)` and `1 - I_x(p, q)`, from `x` and `complement = 1 - x`, each
/// given to its own digits. The one on whose side of the centre of the
/// beta distribution the argument lies is evaluated directly, from its own
/// argument, and the other is one less it: neither `x` nor its complement
/// is read off a rounded `1 - x`. A small value is then a difference from
/// 1 only where `p` is far below 1, since `I_x(p, q)` is near 1 there at a
/// small `x` already.
fn beta_inc_pair(p: f64, q: f64, x: f64, complement: f64) -> (f64, f64) {
    if x < (p + 1.0) / (p + q + 2.0) {
        let lower = beta_inc(p, q, x);
        (lower, 1.0 - lower)
    } else {
        let upper = beta_inc(q, p, complement);
        (1.0 - upper, upper)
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
        let r = k / self.a;
        let ln = ln_gamma(1.0 + r) + ln_gamma(self.b + 1.0) - ln_gamma(1.0 + r + self.b);
        self.scale.powf(k) * ln.exp()
    }

    /// `I_z(j/a, b + 1)` and one less it at `z = (u / θ)^a`, for
    /// `0 < u < θ`: the shares of `E[X^j]` that `E[min(X, u)^j]` and
    /// `E[X^j; X > u] - u^j S(u)` are.
    fn shares(&self, j: f64, u: f64) -> (f64, f64) {
        let (z, y) = self.powers(u);
        beta_inc_pair(j / self.a, self.b + 1.0, z, y)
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
/// are therefore each one term, the part of `E[X^j]` below and above
/// `z = (u / θ)^a`, and the tail moment is not formed as the difference of
/// `E[X^j; X > u]` and `u^j S(u)`, which cancels near the top of the
/// support.
impl Moments for Kumaraswamy {
    fn third(&self) -> f64 {
        self.raw_moment(3.0)
    }

    fn fourth(&self) -> Option<f64> {
        Some(self.raw_moment(4.0))
    }

    /// `E[X^j] I_z(j/a, b + 1)`.
    fn limited(&self, j: i32, u: f64) -> f64 {
        let jf = f64::from(j);
        if u <= 0.0 {
            return 0.0;
        }
        if u >= self.scale {
            return self.raw_moment(jf);
        }
        self.raw_moment(jf) * self.shares(jf, u).0
    }

    /// `E[X^j] I_{1-z}(b + 1, j/a)`.
    fn tail(&self, j: i32, u: f64) -> f64 {
        let jf = f64::from(j);
        if u <= 0.0 {
            return self.raw_moment(jf);
        }
        if u >= self.scale {
            return 0.0;
        }
        self.raw_moment(jf) * self.shares(jf, u).1
    }

    fn pivot(&self, _j: i32) -> Option<f64> {
        Some(self.mean())
    }
}

severity_from_moments!(Kumaraswamy);

impl Distribution for Kumaraswamy {
    /// `θ b B(1 + 1/a, b)`.
    fn mean(&self) -> f64 {
        self.raw_moment(1.0)
    }

    /// `θ² b B(1 + 2/a, b)` less the square of the mean.
    fn variance(&self) -> f64 {
        let m = self.mean();
        self.raw_moment(2.0) - m * m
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
}

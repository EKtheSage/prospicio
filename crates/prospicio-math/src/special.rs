//! Special functions.

use std::f64::consts::{FRAC_1_SQRT_2, LN_2, PI};

/// Euler's constant `γ`, the double `std::f64::consts::EULER_GAMMA`.
///
/// The standard library has had it since Rust 1.94. The R package's CRAN
/// tarball builds these sources with an older compiler
/// (`docs/release.md`, "The CRAN submission"), so they use this copy.
#[allow(clippy::approx_constant)]
pub const EULER_GAMMA: f64 = 0.577_215_664_901_532_9;

/// Standard normal density.
pub fn norm_pdf(x: f64) -> f64 {
    (-0.5 * x * x).exp() / (2.0 * PI).sqrt()
}

/// Standard normal distribution function, accurate in both tails.
pub fn norm_cdf(x: f64) -> f64 {
    0.5 * libm::erfc(-x * FRAC_1_SQRT_2)
}

/// Natural log of the gamma function, `ln Γ(x)` for `x > 0`.
///
/// ```
/// use prospicio_math::special::ln_gamma;
///
/// // Γ(5) = 4! = 24.
/// assert!((ln_gamma(5.0) - 24f64.ln()).abs() < 1e-14);
/// ```
pub fn ln_gamma(x: f64) -> f64 {
    libm::lgamma(x)
}

/// Digamma function `ψ(x) = d ln Γ(x) / dx` for `x > 0`: the recurrence
/// `ψ(x) = ψ(x + 1) - 1/x` up to `x ≥ 10`, then the asymptotic series.
///
/// ```
/// use prospicio_math::special::{EULER_GAMMA, digamma};
///
/// // ψ(1) = -γ (Euler's constant).
/// assert!((digamma(1.0) + EULER_GAMMA).abs() < 1e-14);
/// ```
pub fn digamma(x: f64) -> f64 {
    if x.is_nan() || x <= 0.0 {
        return f64::NAN;
    }
    let mut x = x;
    let mut acc = 0.0;
    while x < 10.0 {
        acc -= 1.0 / x;
        x += 1.0;
    }
    let f = 1.0 / (x * x);
    let series = f
        * (-1.0 / 12.0
            + f * (1.0 / 120.0
                + f * (-1.0 / 252.0
                    + f * (1.0 / 240.0 + f * (-1.0 / 132.0 + f * 691.0 / 32760.0)))));
    acc + x.ln() - 0.5 / x + series
}

/// Trigamma function `ψ'(x)`, the derivative of [`digamma`], for `x > 0`:
/// the recurrence `ψ'(x) = ψ'(x + 1) + 1/x²` up to 20, then the
/// asymptotic series, whose first omitted term is below `1e-15` there.
///
/// ```
/// use prospicio_math::special::trigamma;
///
/// // ψ'(1) = π²/6.
/// assert!((trigamma(1.0) - std::f64::consts::PI.powi(2) / 6.0).abs() < 1e-14);
/// ```
pub fn trigamma(x: f64) -> f64 {
    if x.is_nan() || x <= 0.0 {
        return f64::NAN;
    }
    let mut x = x;
    let mut acc = 0.0;
    while x < 20.0 {
        acc += 1.0 / (x * x);
        x += 1.0;
    }
    let f = 1.0 / (x * x);
    let series = f / x * (1.0 / 6.0 + f * (-1.0 / 30.0 + f * (1.0 / 42.0 + f * (-1.0 / 30.0))));
    acc + 1.0 / x + 0.5 * f + series
}

/// Standard normal quantile (inverse of [`norm_cdf`]).
///
/// Returns `-inf` at 0, `+inf` at 1 and NaN outside `[0, 1]`. Starts from
/// Abramowitz & Stegun 26.2.23 (error below 4.5e-4) and polishes with Newton
/// steps on `ln Phi`, which keeps full relative accuracy deep in the tail.
///
/// ```
/// use prospicio_math::special::norm_quantile;
///
/// assert!((norm_quantile(0.975) - 1.959963984540054).abs() < 1e-14);
/// ```
pub fn norm_quantile(p: f64) -> f64 {
    if p.is_nan() || !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    if p == 0.0 {
        return f64::NEG_INFINITY;
    }
    if p == 1.0 {
        return f64::INFINITY;
    }
    if p > 0.5 {
        return -lower_quantile(1.0 - p);
    }
    lower_quantile(p)
}

/// Quantile for `0 < p <= 0.5`.
fn lower_quantile(p: f64) -> f64 {
    let t = (-2.0 * p.ln()).sqrt();
    let mut x = -(t
        - (2.515517 + 0.802853 * t + 0.010328 * t * t)
            / (1.0 + 1.432788 * t + 0.189269 * t * t + 0.001308 * t * t * t));
    let target = p.ln();
    for _ in 0..8 {
        let cdf = norm_cdf(x);
        let step = (cdf.ln() - target) * cdf / norm_pdf(x);
        x -= step;
        if step.abs() <= 1e-15 * x.abs().max(1.0) {
            break;
        }
    }
    x
}

/// Regularized incomplete beta function `I_x(a, b)` for `a, b > 0` and
/// `x` in `[0, 1]`; NaN outside that domain.
///
/// Evaluated by the continued fraction for `I_x(a, b)` (modified Lentz),
/// switching to `1 - I_{1-x}(b, a)` where that converges faster; relative
/// accuracy is about `1e-14` away from underflow.
///
/// ```
/// use prospicio_math::special::beta_inc;
///
/// // I_x(1, 1) = x and I_x(a, 1) = x^a.
/// assert!((beta_inc(1.0, 1.0, 0.3) - 0.3).abs() < 1e-15);
/// assert!((beta_inc(2.5, 1.0, 0.3) - 0.3f64.powf(2.5)).abs() < 1e-15);
/// ```
pub fn beta_inc(a: f64, b: f64, x: f64) -> f64 {
    if !(a > 0.0 && b > 0.0) || x.is_nan() || !(0.0..=1.0).contains(&x) {
        return f64::NAN;
    }
    if x == 0.0 || x == 1.0 {
        return x;
    }
    // x^a (1 - x)^b / (a B(a, b)), in logs.
    let ln_front = a * x.ln() + b * (-x).ln_1p() + ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b);
    if x < (a + 1.0) / (a + b + 2.0) {
        (ln_front.exp() / a) * beta_cf(a, b, x)
    } else {
        1.0 - (ln_front.exp() / b) * beta_cf(b, a, 1.0 - x)
    }
}

/// The continued fraction `C` of the incomplete beta function, for a
/// caller that forms the front factor itself:
/// `I_x(a, b) = x^a y^b / (a B(a, b)) * C` with `y = 1 - x`, for `a, b > 0`
/// and `0 <= x < (a + 1) / (a + b + 2)`, above which
/// `I_x(a, b) = 1 - I_y(b, a)` is the one to form. `y` is an argument so
/// that it comes with its own digits when `x` is near 1. NaN for a shape
/// that is not positive, an argument outside `[0, 1]` and from
/// `x = (a + 1) / (a + b)`, where the first denominator is no longer
/// positive. Between the end of the domain and that point a value comes
/// back that is not held to any accuracy (the fraction converges slowly
/// there and may stop early), and `y` is not checked against `1 - x`: both
/// are the caller's to keep.
///
/// Where the front factor cancels against another factor, the product
/// needs no beta function: `B(a, b)` as a difference of log-gammas is off
/// by about `2^-52 max(a, b) ln max(a, b)`, which is all of it from a shape
/// near `1e14`.
///
/// This is the fraction of DiDonato and Morris (1992, ACM Transactions on
/// Mathematical Software 18, Algorithm 708, `BFRAC`), the even part of
/// the one [`beta_inc`] sums. Its terms are built from `x`, `y` and
/// `λ = a - (a + b) x` (as `(a + b) y - b` where `a` is the larger shape),
/// so a shape of `1e13` with `x` within `1e-12` of 1 keeps its digits,
/// where the other's first step, `1 - (a + b) x / (a + 1)`, is a rounded
/// difference. It settles in a few terms away from the end of its domain
/// (in 2 to 18 at a tenth below it, for equal shapes from 10 to `1e13`).
/// Just below the end it takes about `5.5 a^(1/3)` terms at equal shapes
/// `a`: 56 at `1e3`, 257 at `1e5`, 2,548 at `1e8` and 9,695 at `6e9`. NaN if
/// it has not settled within 10,000, which is there from shapes of about
/// `7e9` each, and NaN where a convergent leaves the floats' range, from
/// a shape near `1e154`.
///
/// ```
/// use prospicio_math::special::beta_fraction;
///
/// // I_x(1, b) = 1 - y^b and B(1, b) = 1 / b, so C = (1 - y^b) / (b x y^b):
/// // 148 / 81 at b = 3, x = 1/4.
/// assert!((beta_fraction(1.0, 3.0, 0.25, 0.75) - 148.0 / 81.0).abs() < 1e-14);
/// assert_eq!(beta_fraction(2.5, 4.0, 0.0, 1.0), 1.0);
/// ```
pub fn beta_fraction(a: f64, b: f64, x: f64, y: f64) -> f64 {
    if !(a > 0.0 && b > 0.0 && (0.0..=1.0).contains(&x) && y > 0.0 && y <= 1.0) {
        return f64::NAN;
    }
    let lambda = if a > b {
        (a + b) * y - b
    } else {
        a - (a + b) * x
    };
    // Positive below the end of the domain, where it is 2 (a + 1) / (a + b + 2).
    let c = 1.0 + lambda;
    if c.is_nan() || c <= 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return 1.0;
    }
    let (c0, c1, yp1) = (b / a, 1.0 + 1.0 / a, y + 1.0);
    let (mut n, mut p, mut s) = (0.0, 1.0, a + 1.0);
    // Two successive numerators and denominators of the convergents,
    // scaled after each step so that the last denominator is 1.
    let (mut an, mut bn, mut anp1, mut bnp1) = (0.0, 1.0, 1.0, c / c1);
    let mut r = c1 / c;
    for _ in 0..10_000 {
        n += 1.0;
        let t = n / a;
        let w = n * (b - n) * x;
        let e = a / s;
        let alpha = (p * e) * ((p + c0) * e) * (w * x);
        let e = (1.0 + t) / (c1 + t + t);
        let beta = n + w / s + e * (c + n * yp1);
        p = 1.0 + t;
        s += 2.0;
        let next = alpha * an + beta * anp1;
        (an, anp1) = (anp1, next);
        let next = alpha * bn + beta * bnp1;
        (bn, bnp1) = (bnp1, next);
        let before = r;
        r = anp1 / bnp1;
        // The fraction is at least 1, so `r` is at least `1 / a`: a zero,
        // an infinity or a NaN is a convergent that left the floats' range.
        if !(r.is_finite() && r > 0.0) {
            return f64::NAN;
        }
        if (r - before).abs() <= 2.0 * f64::EPSILON * r {
            return a * r;
        }
        an /= bnp1;
        bn /= bnp1;
        anp1 = r;
        bnp1 = 1.0;
    }
    f64::NAN
}

/// Continued fraction for the incomplete beta (Numerical Recipes `betacf`),
/// by the modified Lentz method.
fn beta_cf(a: f64, b: f64, x: f64) -> f64 {
    const TINY: f64 = 1e-300;
    let (qab, qap, qam) = (a + b, a + 1.0, a - 1.0);
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < TINY {
        d = TINY;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..=10_000 {
        let m = f64::from(m);
        let m2 = 2.0 * m;
        let aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = 1.0 + aa / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        h *= d * c;
        let aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = 1.0 + aa / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let delta = d * c;
        h *= delta;
        if (delta - 1.0).abs() < 1e-16 {
            break;
        }
    }
    h
}

/// Student's t distribution function with `nu > 0` degrees of freedom.
///
/// Uses `P(T > |t|) = I_{nu / (nu + t^2)}(nu / 2, 1 / 2) / 2`, so both
/// tails keep full relative accuracy.
///
/// ```
/// use prospicio_math::special::student_t_cdf;
///
/// // With one degree of freedom, t is Cauchy: F(1) = 3/4.
/// assert!((student_t_cdf(1.0, 1.0) - 0.75).abs() < 1e-15);
/// ```
pub fn student_t_cdf(t: f64, nu: f64) -> f64 {
    if t.is_nan() || nu.is_nan() || nu <= 0.0 {
        return f64::NAN;
    }
    if t.is_infinite() {
        return if t > 0.0 { 1.0 } else { 0.0 };
    }
    let x = nu / (nu + t * t);
    let tail = 0.5 * beta_inc(0.5 * nu, 0.5, x);
    if t > 0.0 { 1.0 - tail } else { tail }
}

/// Quantile of Student's t with `nu > 0` degrees of freedom: the inverse
/// of [`student_t_cdf`], by the Illinois method on a bracket doubled out
/// from the origin. NaN for `p` outside `[0, 1]`; `-inf` and `inf` at the
/// ends.
///
/// ```
/// use prospicio_math::special::student_t_quantile;
///
/// // With two degrees of freedom, (2p - 1) / sqrt(2 p (1 - p)).
/// let p: f64 = 0.9;
/// let want = (2.0 * p - 1.0) / (2.0 * p * (1.0 - p)).sqrt();
/// assert!((student_t_quantile(p, 2.0) - want).abs() < 1e-12);
/// ```
pub fn student_t_quantile(p: f64, nu: f64) -> f64 {
    if !(0.0..=1.0).contains(&p) || nu.is_nan() || nu <= 0.0 {
        return f64::NAN;
    }
    if p == 0.0 {
        return f64::NEG_INFINITY;
    }
    if p == 1.0 {
        return f64::INFINITY;
    }
    if p == 0.5 {
        return 0.0;
    }
    // Solve in the upper half and reflect: the quantile is odd about 1/2.
    let (q, sign) = if p > 0.5 { (p, 1.0) } else { (1.0 - p, -1.0) };
    if let Some(x) = t_quantile_newton(q, nu) {
        return sign * x;
    }
    let f = |x: f64| student_t_cdf(x, nu) - q;
    let mut hi = 1.0;
    while f(hi) < 0.0 && hi < 1e300 {
        hi *= 2.0;
    }
    let lo = hi / 2.0;
    let (lo, f_lo) = if hi == 1.0 {
        (0.0, f(0.0))
    } else {
        (lo, f(lo))
    };
    sign * crate::roots::illinois(lo, hi, f_lo, f(hi), f)
}

/// The upper-half t quantile (`q` in `(1/2, 1)`) by Newton's method on
/// the density from a Cornish–Fisher start (Hill, 1970), each step kept
/// inside a bracket that it narrows, to a relative `4 ε`; `None` when it
/// does not converge in 60 steps, for the bracketing search to take over.
fn t_quantile_newton(q: f64, nu: f64) -> Option<f64> {
    if nu == 1.0 {
        return Some((std::f64::consts::PI * (q - 0.5)).tan());
    }
    if nu == 2.0 {
        return Some((2.0 * q - 1.0) / (2.0 * q * (1.0 - q)).sqrt());
    }
    let z = norm_quantile(q);
    let (z2, z3) = (z * z, z * z * z);
    let g1 = (z3 + z) / 4.0;
    let g2 = (5.0 * z3 * z2 + 16.0 * z3 + 3.0 * z) / 96.0;
    let g3 = (3.0 * z3 * z2 * z2 + 19.0 * z3 * z2 + 17.0 * z3 - 15.0 * z) / 384.0;
    let mut x = z + g1 / nu + g2 / (nu * nu) + g3 / (nu * nu * nu);
    if !(x.is_finite() && x > 0.0) {
        x = 1.0;
    }
    // ln of the density's constant.
    let c =
        ln_gamma(0.5 * (nu + 1.0)) - ln_gamma(0.5 * nu) - 0.5 * (nu * std::f64::consts::PI).ln();
    let (mut lo, mut hi) = (0.0f64, f64::INFINITY);
    for _ in 0..60 {
        let f = student_t_cdf(x, nu) - q;
        if f < 0.0 {
            lo = lo.max(x);
        } else {
            hi = hi.min(x);
        }
        let dens = (c - 0.5 * (nu + 1.0) * (x * x / nu).ln_1p()).exp();
        let mut next = x - f / dens;
        if !(next > lo && next < hi) {
            next = if hi.is_finite() {
                0.5 * (lo + hi)
            } else {
                2.0 * x.max(1.0)
            };
        }
        if (next - x).abs() <= 4.0 * f64::EPSILON * next.abs() {
            return Some(next);
        }
        x = next;
    }
    None
}

/// Regularized incomplete gamma functions `(P(a, x), Q(a, x))`, the lower
/// and upper parts, for shape `a > 0` and `x >= 0`: `P(a, x)` is the
/// distribution function of a unit-scale gamma with shape `a` at `x`, and
/// `Q = 1 - P`.
///
/// The smaller of the two is computed directly, so both tails keep their
/// relative precision; the other is `1` minus it. Up to shape
/// `TEMME_SHAPE` (10⁴) it is the power series below `x = a + 1` and
/// Lentz's continued fraction above, with the common factor
/// `x^a e^(-x) / Γ(a)` in Stirling form for `a >= 10`. Both need about
/// `9 √a` terms near `x = a`, so above `TEMME_SHAPE` it is Temme's uniform
/// asymptotic expansion (DLMF 8.12.3 to 8.12.8),
/// `Q = ½ erfc(η √(a/2)) + e^(-aη²/2) / √(2πa) Σ_k c_k(η) a^(-k)` with
/// `η²/2 = x/a - 1 - ln(x/a)`, whose seven terms leave an error below
/// `10⁻²⁸` of the leading one there; a tail whose `aη²/2` exceeds 760 is 0
/// (it is below the smallest double). Before, the series stopped after
/// 10⁵ terms whether or not it had converged, which truncated it beyond
/// shapes of about 10⁸ (`P(2·10¹², 2·10¹²)` is `0.5 + 9.40·10⁻⁸`; a
/// Tweedie at power 1.5 built on such shapes had its distribution
/// function at the mean at 0.386). NaN for invalid arguments, and if a
/// series or continued fraction fails to converge.
///
/// ```
/// use prospicio_math::special::gamma_inc;
///
/// // Shape 1 is the exponential: P(1, x) = 1 - e^(-x).
/// let (p, q) = gamma_inc(1.0, 2.0);
/// assert!((p - (1.0 - (-2f64).exp())).abs() < 1e-15);
/// assert!((q - (-2f64).exp()).abs() < 1e-16);
/// ```
pub fn gamma_inc(a: f64, x: f64) -> (f64, f64) {
    if a.is_nan() || x.is_nan() || a <= 0.0 || x < 0.0 || a == f64::INFINITY {
        return (f64::NAN, f64::NAN);
    }
    if x == 0.0 {
        return (0.0, 1.0);
    }
    if x == f64::INFINITY {
        return (1.0, 0.0);
    }
    if a > TEMME_SHAPE {
        return gamma_inc_temme(a, x);
    }
    let factor = gamma_inc_factor(a, x).exp();
    if x < a + 1.0 {
        // P = factor × Σ_n x^n / (a (a+1) ⋯ (a+n)).
        let mut term = 1.0 / a;
        let mut sum = term;
        let mut converged = false;
        for n in 1..100_000 {
            term *= x / (a + f64::from(n));
            sum += term;
            if term <= sum * 1e-17 {
                converged = true;
                break;
            }
        }
        if !converged {
            return (f64::NAN, f64::NAN);
        }
        let p = (factor * sum).min(1.0);
        (p, 1.0 - p)
    } else {
        // Q = factor / (x + 1 - a - 1(1 - a) / (x + 3 - a - 2(2 - a) / ⋯)).
        const TINY: f64 = 1e-300;
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / TINY;
        let mut d = 1.0 / b;
        let mut h = d;
        let mut converged = false;
        for i in 1..100_000 {
            let an = -f64::from(i) * (f64::from(i) - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < TINY {
                d = TINY;
            }
            c = b + an / c;
            if c.abs() < TINY {
                c = TINY;
            }
            d = 1.0 / d;
            let delta = d * c;
            h *= delta;
            if (delta - 1.0).abs() <= 1e-16 {
                converged = true;
                break;
            }
        }
        if !converged {
            return (f64::NAN, f64::NAN);
        }
        let q = (factor * h).min(1.0);
        (1.0 - q, q)
    }
}

/// The shape above which [`gamma_inc`] uses Temme's expansion. Below it
/// the series and continued fraction need at most about 900 terms near
/// `x = a`; above it the expansion's Taylor polynomials are needed only
/// for `|η| <= √(1520 / a) < 0.39`, a ninth of their radius `2√π`.
const TEMME_SHAPE: f64 = 1e4;

/// `(P(a, x), Q(a, x))` by Temme's uniform expansion, for `a > TEMME_SHAPE`.
/// The coefficients `c_k(η)` are Taylor polynomials, exact rationals from
/// `c_0 = 1/(λ - 1) - 1/η` and `c_k = c'_(k-1) / η + (-1)^k g_k / (λ - 1)`
/// (`g_k` Stirling's coefficients of `Γ`), rounded; at `|η| < 0.39` the
/// omitted Taylor terms are below `10⁻¹⁶` and the omitted `c_7 / a⁷` below
/// `10⁻²⁸`.
fn gamma_inc_temme(a: f64, x: f64) -> (f64, f64) {
    let u = (x - a) / a;
    // η²/2 = u - ln(1 + u) >= 0.
    let half_eta2 = -ln1p_minus(u, x / a);
    if a * half_eta2 > 760.0 {
        return if u < 0.0 { (0.0, 1.0) } else { (1.0, 0.0) };
    }
    let eta = (2.0 * half_eta2).sqrt().copysign(u);
    let mut sum = 0.0;
    let mut power = 1.0;
    for coefficients in &TEMME {
        let c = coefficients.iter().rev().fold(0.0, |acc, &c| acc * eta + c);
        sum += c * power;
        power /= a;
    }
    let r = (-a * half_eta2).exp() / (2.0 * PI * a).sqrt() * sum;
    let w = eta * (0.5 * a).sqrt();
    if u < 0.0 {
        let p = (0.5 * libm::erfc(-w) - r).clamp(0.0, 1.0);
        (p, 1.0 - p)
    } else {
        let q = (0.5 * libm::erfc(w) + r).clamp(0.0, 1.0);
        (1.0 - q, q)
    }
}

/// Temme's coefficients `c_k(η)`, `k = 0..6`, as Taylor series in `η` to degree 31
const TEMME: [[f64; 32]; 7] = [
    [
        -0.3333333333333333,
        0.08333333333333333,
        -0.014814814814814815,
        0.0011574074074074073,
        0.0003527336860670194,
        -0.0001787551440329218,
        3.919263178522438e-05,
        -2.185448510679992e-06,
        -1.85406221071516e-06,
        8.296711340953087e-07,
        -1.7665952736826078e-07,
        6.707853543401498e-09,
        1.0261809784240309e-08,
        -4.382036018453353e-09,
        9.14769958223679e-10,
        -2.5514193994946248e-11,
        -5.830772132550426e-11,
        2.4361948020667415e-11,
        -5.0276692801141755e-12,
        1.1004392031956135e-13,
        3.371763262400985e-13,
        -1.392388722418162e-13,
        2.8534893807047445e-14,
        -5.139111834242572e-16,
        -1.9752288294349442e-15,
        8.099521156704561e-16,
        -1.6522531216398162e-16,
        2.5305430097478883e-18,
        1.1686939738559576e-17,
        -4.770037049820485e-18,
        9.699126059056237e-19,
        -1.2932565538038175e-20,
    ],
    [
        -0.001851851851851852,
        -0.003472222222222222,
        0.0026455026455026454,
        -0.0009902263374485596,
        0.00020576131687242798,
        -4.018775720164609e-07,
        -1.8098550334489977e-05,
        7.64916091608111e-06,
        -1.6120900894563446e-06,
        4.647127802807434e-09,
        1.378633446915721e-07,
        -5.752545603517705e-08,
        1.1951628599778148e-08,
        -1.7543241719747647e-11,
        -1.0091543710600413e-09,
        4.162792991842583e-10,
        -8.56390702649298e-11,
        6.067215101604758e-14,
        7.1624989648114856e-12,
        -2.933186643771437e-12,
        5.996696365683689e-13,
        -2.1671786527323313e-16,
        -4.978339972369262e-14,
        2.0291628823713425e-14,
        -4.13125571381061e-15,
        8.286516239883097e-19,
        3.4100308869333327e-16,
        -1.3854195302893971e-16,
        2.812346653228875e-17,
        -3.406444194143029e-21,
        -2.3109797315115572e-18,
        9.366757064132256e-19,
    ],
    [
        0.004133597883597883,
        -0.0026813271604938273,
        0.0007716049382716049,
        2.0093878600823047e-06,
        -0.0001073665322636516,
        5.2923448829120125e-05,
        -1.2760635188618728e-05,
        3.423578734096138e-08,
        1.3721957309062934e-06,
        -6.298992138380055e-07,
        1.4280614206064242e-07,
        -2.0477098421990866e-10,
        -1.409252991086752e-08,
        6.228974084922022e-09,
        -1.3670488396617114e-09,
        9.428356159014678e-13,
        1.2872252400089318e-10,
        -5.5645956134363323e-11,
        1.197593554636698e-11,
        -4.1689782251838634e-15,
        -1.0940640427884595e-12,
        4.662239946390136e-13,
        -9.905105763906907e-14,
        1.8931876768373515e-17,
        8.859221872591127e-15,
        -3.737820398046405e-15,
        7.868833639035156e-16,
        -9.000027395741211e-20,
        -6.928881229347671e-17,
        2.9020384270164786e-17,
        -6.067854696810877e-18,
        4.472120729796853e-22,
    ],
    [
        0.0006494341563786008,
        0.00022947209362139917,
        -0.0004691894943952557,
        0.00026772063206283885,
        -7.561801671883977e-05,
        -2.396505113867297e-07,
        1.1082654115347302e-05,
        -5.6749528269915965e-06,
        1.4230900732435883e-06,
        -2.7861080291528143e-11,
        -1.6958404091930278e-07,
        8.099464905388083e-08,
        -1.9111168485973655e-08,
        2.3928620439808118e-12,
        2.0620131815488797e-09,
        -9.460496661855133e-10,
        2.1541049775774907e-10,
        -1.388823336813903e-14,
        -2.1894761681963938e-11,
        9.790998951171684e-12,
        -2.178219188018096e-12,
        6.208819573407901e-17,
        2.126978363279737e-13,
        -9.344688791517433e-14,
        2.045367122678285e-14,
        -2.58260790403495e-19,
        -1.9405297673344544e-15,
        8.415979290484816e-16,
        -1.8200430439538226e-16,
        1.0735443641247309e-21,
        1.6896828315252834e-17,
        -7.256111746942148e-18,
    ],
    [
        -0.0008618882909167117,
        0.0007840392217200666,
        -0.0002990724803031902,
        -1.4638452578843418e-06,
        6.641498215465122e-05,
        -3.968365047179435e-05,
        1.1375726970678419e-05,
        2.507497226237533e-10,
        -1.6954149536558305e-06,
        8.907507532205309e-07,
        -2.292934834000805e-07,
        2.956794137544049e-11,
        2.8865829742708783e-08,
        -1.4189739437803219e-08,
        3.4463580499464896e-09,
        -2.3024517174528067e-13,
        -3.9409233028046403e-10,
        1.86023389685045e-10,
        -4.356323005056618e-11,
        1.278600101629623e-15,
        4.67927502665792e-12,
        -2.149246470613483e-12,
        4.908815614809652e-13,
        -6.33859148489156e-18,
        -5.045332069080094e-14,
        2.2722958222901286e-14,
        -5.096082608472402e-15,
        3.0552097557171355e-20,
        5.069021676310552e-16,
        -2.249383695648181e-16,
        4.9751114221314184e-17,
        -1.4903016393517331e-22,
    ],
    [
        -0.00033679855336635813,
        -6.972813758365857e-05,
        0.0002772753244959392,
        -0.00019932570516188847,
        6.797780477937208e-05,
        1.419062920643967e-07,
        -1.3594048189768693e-05,
        8.018470256334202e-06,
        -2.291481176508095e-06,
        -3.252473551298454e-10,
        3.4652846491085265e-07,
        -1.8447187191171344e-07,
        4.8240967037894184e-08,
        -1.7989466721743514e-14,
        -6.306194500013523e-09,
        3.162417628774568e-09,
        -7.840924253697429e-10,
        5.192679165254041e-15,
        9.358944242306784e-11,
        -4.513426216163278e-11,
        1.0799129993116828e-11,
        -3.661886712685252e-17,
        -1.210902069055155e-12,
        5.680743584990564e-13,
        -1.3249659916340829e-13,
        1.8987240764284076e-19,
        1.4193390236794701e-14,
        -6.523214701424697e-15,
        1.4925242636202885e-15,
        -8.800389458732369e-22,
        -1.544022252303382e-16,
        6.984341350227234e-17,
    ],
    [
        0.0005313079364639922,
        -0.0005921664373536939,
        0.0002708782096718045,
        7.902353232660328e-07,
        -8.153969367561969e-05,
        5.61168275310625e-05,
        -1.8329116582843375e-05,
        -3.0796134506033047e-09,
        3.465155368803609e-06,
        -2.0291327396058603e-06,
        5.788792863149004e-07,
        2.338630673826657e-13,
        -8.828600746330484e-08,
        4.7435958880408125e-08,
        -1.2545415020710383e-08,
        8.649648858010293e-14,
        1.6846058979264062e-09,
        -8.575492823577594e-10,
        2.1598224929232125e-10,
        -7.613230520476153e-16,
        -2.6639822008536144e-11,
        1.3065700536611057e-11,
        -3.1799163902367977e-12,
        4.710976121367431e-18,
        3.6902800842763465e-13,
        -1.7612674046201426e-13,
        4.179066786051478e-14,
        -2.5344679379178804e-20,
        -4.632065942001605e-15,
        2.165145485964643e-15,
        -5.037651764097622e-16,
        1.288867868779697e-22,
    ],
];

/// `ln(1 + u) - u` for `u > -1`, given `ratio = 1 + u` as computed from its
/// parts: a series for `|u| < 0.5`, where `ln(1 + u)` and `u` nearly cancel,
/// and `ln(ratio) - u` otherwise, since `1 + u` would lose `ratio`'s
/// precision when it is small.
fn ln1p_minus(u: f64, ratio: f64) -> f64 {
    if u.abs() < 0.5 {
        // ln(1 + u) - u = Σ_{k≥2} (-1)^(k+1) u^k / k.
        let mut sum = 0.0;
        let mut power = u * u;
        for k in 2..200 {
            let term = power / f64::from(k);
            sum += if k % 2 == 0 { -term } else { term };
            if term.abs() <= 1e-17 * sum.abs() {
                break;
            }
            power *= u;
        }
        sum
    } else {
        ratio.ln() - u
    }
}

/// The unnormalized lower incomplete beta
/// `B(a, b; x) = ∫_0^x t^(a-1) (1-t)^(b-1) dt` for `a > 0`, any `b`, and
/// `0 <= x < 1` (finite for every `b`, since `x < 1`).
///
/// For `b > 0` it is `I_x(a, b) B(a, b)`. Otherwise it steps `b` up to a
/// positive value (or zero) and back down by
/// `B(a, b; x) = ((a + b) B(a, b + 1; x) - x^a (1 - x)^b) / b`. These are
/// the limited moments of Pareto-tailed severities beyond the moments that
/// exist (loglogistic, Burr).
///
/// ```
/// use prospicio_math::special::beta_lower;
///
/// // B(1, 0; x) = -ln(1 - x) and B(1, -1; x) = x / (1 - x).
/// assert!((beta_lower(1.0, 0.0, 0.5) / 2f64.ln() - 1.0).abs() < 1e-14);
/// assert!((beta_lower(1.0, -1.0, 0.75) - 3.0).abs() < 1e-14);
/// ```
pub fn beta_lower(a: f64, b: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if b > 0.0 {
        let ln_b = ln_gamma(a) + ln_gamma(b) - ln_gamma(a + b);
        return beta_inc(a, b, x) * ln_b.exp();
    }
    // The smallest c = b + n that is positive, or zero.
    let steps = (-b).floor();
    let c = b + steps;
    let (mut value, mut c) = if c == 0.0 {
        (beta_zero(a, x), 0.0)
    } else {
        let c = c + 1.0;
        let ln_b = ln_gamma(a) + ln_gamma(c) - ln_gamma(a + c);
        (beta_inc(a, c, x) * ln_b.exp(), c)
    };
    while c > b {
        c -= 1.0;
        value = ((a + c) * value - x.powf(a) * (c * (-x).ln_1p()).exp()) / c;
    }
    value
}

/// `B(a, 0; x) = ∫_0^x t^(a-1) / (1 - t) dt`: the series
/// `Σ x^(a+n) / (a+n)` below `x = 1/2`; above it, with `y = 1 - x`,
/// `-ln y - ψ(a) - γ - Σ_{k≥1} (-1)^k C(a-1, k) y^k / k`, from
/// `∫_0^1 (1 - t^(a-1)) / (1 - t) dt = ψ(a) + γ`. For integer `a` the sum
/// stops and this is `-ln(1 - x) - Σ_{k<a} x^k / k`.
fn beta_zero(a: f64, x: f64) -> f64 {
    if x < 0.5 {
        let mut sum = 0.0;
        let mut power = x.powf(a);
        for n in 0..4000 {
            let add = power / (a + f64::from(n));
            sum += add;
            if add < 1e-17 * sum {
                break;
            }
            power *= x;
        }
        sum
    } else {
        let y = 1.0 - x;
        let mut sum = 0.0;
        // c_k = (-1)^k C(a - 1, k) y^k.
        let mut c = 1.0;
        for k in 1..4000 {
            let kf = f64::from(k);
            c *= -(a - kf) / kf * y;
            let add = c / kf;
            sum += add;
            if c == 0.0 || add.abs() < 1e-17 * sum.abs() {
                break;
            }
        }
        -y.ln() - digamma(a) - EULER_GAMMA - sum
    }
}

/// The unnormalized upper incomplete gamma `Γ(s, z) = ∫_z^∞ t^(s-1) e^(-t) dt`
/// for any real `s` and `z > 0` (for `s <= 0` it is finite only because
/// `z > 0`). NaN for `z <= 0` with `s <= 0`.
///
/// For `s > 0` it is `Γ(s) Q(s, z)`. Otherwise it starts from `s + n` in
/// `(0, 1)`, or from the exponential integral `E_1(z) = Γ(0, z)` when `s`
/// is an integer, and steps down by `Γ(c, z) = (Γ(c + 1, z) - z^c e^(-z)) / c`.
/// These are the limited moments of the inverse gamma beyond the moments
/// that exist.
///
/// ```
/// use prospicio_math::special::gamma_upper;
///
/// // Γ(1, z) = e^(-z); Γ(-1, z) = e^(-z)/z - E_1(z).
/// assert!((gamma_upper(1.0, 2.0) - (-2f64).exp()).abs() < 1e-16);
/// let e1 = gamma_upper(0.0, 2.0);
/// assert!((gamma_upper(-1.0, 2.0) - ((-2f64).exp() / 2.0 - e1)).abs() < 1e-15);
/// ```
pub fn gamma_upper(s: f64, z: f64) -> f64 {
    if s.is_nan() || z.is_nan() || z < 0.0 {
        return f64::NAN;
    }
    if s > 0.0 {
        return ln_gamma(s).exp() * gamma_inc(s, z).1;
    }
    if z == 0.0 {
        return f64::NAN;
    }
    let steps = (-s).floor();
    let c = s + steps;
    let (mut value, mut c) = if c == 0.0 {
        (expint_e1(z), 0.0)
    } else {
        let c = c + 1.0;
        (ln_gamma(c).exp() * gamma_inc(c, z).1, c)
    };
    while c > s {
        c -= 1.0;
        value = (value - (c * z.ln() - z).exp()) / c;
    }
    value
}

/// The exponential integral `E_1(z) = ∫_z^∞ e^(-t) / t dt` for `z > 0`:
/// the power series up to `z = 1`, Lentz's continued fraction above.
///
/// ```
/// use prospicio_math::special::expint_e1;
///
/// // SciPy: scipy.special.exp1(1.0).
/// assert!((expint_e1(1.0) / 0.21938393439552029 - 1.0).abs() < 1e-14);
/// ```
pub fn expint_e1(z: f64) -> f64 {
    if z.is_nan() || z < 0.0 {
        return f64::NAN;
    }
    if z == 0.0 {
        return f64::INFINITY;
    }
    if z == f64::INFINITY {
        return 0.0;
    }
    if z <= 1.0 {
        // -γ - ln z - Σ_{k≥1} (-z)^k / (k k!).
        let mut sum = 0.0;
        let mut term = 1.0;
        for k in 1..200 {
            let kf = f64::from(k);
            term *= -z / kf;
            let add = term / kf;
            sum += add;
            if add.abs() < 1e-17 * sum.abs() {
                break;
            }
        }
        -EULER_GAMMA - z.ln() - sum
    } else {
        const TINY: f64 = 1e-300;
        let mut b = z + 1.0;
        let mut c = 1.0 / TINY;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..10_000 {
            let an = -f64::from(i) * f64::from(i);
            b += 2.0;
            d = 1.0 / (an * d + b);
            c = b + an / c;
            let delta = c * d;
            h *= delta;
            if (delta - 1.0).abs() < 1e-16 {
                break;
            }
        }
        h * (-z).exp()
    }
}

/// The logarithm of the modified Bessel function of the second kind,
/// `ln K_ν(x)`, for real order `ν` and `x > 0`, from its integral
/// `K_ν(x) = ∫_0^∞ exp(-x cosh t) cosh(ν t) dt` by the trapezoidal rule.
/// The integrand is analytic in a strip about the real axis and decays
/// doubly exponentially, so the rule converges geometrically in the step,
/// which is sized to the integrand's peak; the sum is taken on a log
/// scale, so the value is finite where `K_ν(x)` itself overflows (small
/// `x`, large `ν`) or underflows (large `x`). `K_{-ν} = K_ν`.
///
/// ```
/// use prospicio_math::special::ln_bessel_k;
///
/// // K_{1/2}(x) = √(π / (2x)) e^(-x).
/// let x = 3.0_f64;
/// let exact = 0.5 * (std::f64::consts::PI / (2.0 * x)).ln() - x;
/// assert!((ln_bessel_k(0.5, x) - exact).abs() < 1e-14);
/// // mpmath: log(besselk(10, 0.2)).
/// assert!((ln_bessel_k(10.0, 0.2) / 35.13342019549504 - 1.0).abs() < 1e-14);
/// ```
pub fn ln_bessel_k(nu: f64, x: f64) -> f64 {
    if nu.is_nan() || x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::INFINITY;
    }
    if x == f64::INFINITY {
        return f64::NEG_INFINITY;
    }
    let nu = nu.abs();
    // The exponent of the integrand relative to e^(-x):
    // -x (cosh t - 1) + ln cosh(ν t), which peaks at sinh t = ν / x with
    // curvature √(x² + ν²) there.
    let exponent = |t: f64| {
        let y = nu * t;
        -x * (2.0 * (0.5 * t).sinh().powi(2)) + y + (-2.0 * y).exp().ln_1p() - LN_2
    };
    let peak = (nu / x).asinh();
    let width = (x * x + nu * nu).powf(-0.25);
    let h = (0.5 * width).min(0.1);
    let top = exponent(peak);
    // Terms below e^-40 of the peak's change nothing at double precision.
    let mut sum = 0.5 * (exponent(0.0) - top).exp();
    let mut j = 1u32;
    loop {
        let t = f64::from(j) * h;
        let r = (exponent(t) - top).exp();
        sum += r;
        if t > peak && r < 1e-18 * sum {
            break;
        }
        j += 1;
        if j > 10_000_000 {
            break;
        }
    }
    -x + top + (h * sum).ln()
}

/// Mills ratio `R(t) = Φ(-t) / φ(t)` for `t >= 0`, the normal tail
/// relative to the density, finite where both underflow: directly below
/// `t = 10`, by the continued fraction `1 / (t + 1 / (t + 2 / (t + ⋯)))`
/// above.
///
/// ```
/// use prospicio_math::special::{mills_ratio, norm_cdf, norm_pdf};
///
/// assert!((mills_ratio(1.0) - norm_cdf(-1.0) / norm_pdf(1.0)).abs() < 1e-15);
/// // R(t) ~ 1/t far in the tail.
/// assert!((mills_ratio(1e6) * 1e6 - 1.0).abs() < 1e-11);
/// ```
pub fn mills_ratio(t: f64) -> f64 {
    if t.is_nan() {
        return f64::NAN;
    }
    if t < 10.0 {
        return norm_cdf(-t) / norm_pdf(t);
    }
    if t == f64::INFINITY {
        return 0.0;
    }
    // Backward evaluation of the continued fraction; 200 levels are far
    // more than t >= 10 needs.
    let mut v = 0.0;
    for k in (1..=200).rev() {
        v = f64::from(k) / (t + v);
    }
    1.0 / (t + v)
}

/// `ln(x^a e^(-x) / Γ(a))`. For `a >= 10`, as
/// `a (ln(1 + u) - u) + ln(a / 2π) / 2 - c(a)` with `u = (x - a) / a` and
/// `c` the Stirling series remainder of `ln Γ(a)`, so the large, nearly
/// cancelling terms `a ln x`, `x` and `ln Γ(a)` are never formed.
fn gamma_inc_factor(a: f64, x: f64) -> f64 {
    if a < 10.0 {
        return a * x.ln() - x - ln_gamma(a);
    }
    let u = (x - a) / a;
    let log1pmx = ln1p_minus(u, x / a);
    let inv = 1.0 / a;
    let inv2 = inv * inv;
    // ln Γ(a) - ((a - 1/2) ln a - a + ln(2π)/2), to about 1e-17 at a = 10.
    let stirling_remainder = inv
        * (1.0 / 12.0
            - inv2
                * (1.0 / 360.0
                    - inv2
                        * (1.0 / 1260.0
                            - inv2
                                * (1.0 / 1680.0
                                    - inv2
                                        * (1.0 / 1188.0
                                            - inv2 * (691.0 / 360_360.0 - inv2 / 156.0))))));
    a * log1pmx + 0.5 * (a / (2.0 * PI)).ln() - stirling_remainder
}

/// Gauss–Legendre nodes (negative half) and weights on `[-1, 1]` for 6, 12
/// and 20 points, as in Genz's BVND.
const GL6: ([f64; 3], [f64; 3]) = (
    [
        -0.932_469_514_203_152_2,
        -0.661_209_386_466_264_5,
        -0.238_619_186_083_197,
    ],
    [
        0.171_324_492_379_170_5,
        0.360_761_573_048_138_4,
        0.467_913_934_572_690_4,
    ],
);
const GL12: ([f64; 6], [f64; 6]) = (
    [
        -0.981_560_634_246_719_1,
        -0.904_117_256_370_475,
        -0.769_902_674_194_305,
        -0.587_317_954_286_617_1,
        -0.367_831_498_998_180_2,
        -0.125_233_408_511_469_2,
    ],
    [
        0.047_175_336_386_511_77,
        0.106_939_325_995_318_3,
        0.160_078_328_543_346_4,
        0.203_167_426_723_065_9,
        0.233_492_536_538_354_7,
        0.249_147_045_813_402_9,
    ],
);
const GL20: ([f64; 10], [f64; 10]) = (
    [
        -0.993_128_599_185_094_9,
        -0.963_971_927_277_913_8,
        -0.912_234_428_251_326,
        -0.839_116_971_822_218_8,
        -0.746_331_906_460_150_8,
        -0.636_053_680_726_515,
        -0.510_867_001_950_827_1,
        -0.373_706_088_715_419_6,
        -0.227_785_851_141_645_1,
        -0.076_526_521_133_497_33,
    ],
    [
        0.017_614_007_139_152_12,
        0.040_601_429_800_386_94,
        0.062_672_048_334_109_06,
        0.083_276_741_576_704_75,
        0.101_930_119_817_240_4,
        0.118_194_531_961_518_4,
        0.131_688_638_449_176_6,
        0.142_096_109_318_382_1,
        0.149_172_986_472_603_7,
        0.152_753_387_130_725_9,
    ],
);

/// The standard bivariate normal distribution function
/// `Φ₂(x, y; ρ) = P(X ≤ x, Y ≤ y)` for standard normals with correlation
/// `ρ` in `[-1, 1]`, by Genz's BVND (Drezner and Wesolowsky's method,
/// Gauss–Legendre on 6, 12 or 20 points as `|ρ|` grows): about `1e-15`
/// absolute.
///
/// ```
/// use prospicio_math::special::{bivariate_norm_cdf, norm_cdf};
///
/// // Independent at ρ = 0; P(X ≤ 0, Y ≤ 0) = 1/4 + asin(ρ) / (2π).
/// assert!((bivariate_norm_cdf(0.5, -1.0, 0.0) - norm_cdf(0.5) * norm_cdf(-1.0)).abs() < 1e-15);
/// let rho: f64 = 0.6;
/// let want = 0.25 + rho.asin() / (2.0 * std::f64::consts::PI);
/// assert!((bivariate_norm_cdf(0.0, 0.0, rho) - want).abs() < 1e-15);
/// ```
pub fn bivariate_norm_cdf(x: f64, y: f64, rho: f64) -> f64 {
    if x.is_nan() || y.is_nan() || rho.is_nan() {
        return f64::NAN;
    }
    if x == f64::NEG_INFINITY || y == f64::NEG_INFINITY {
        return 0.0;
    }
    if x == f64::INFINITY {
        return norm_cdf(y);
    }
    if y == f64::INFINITY {
        return norm_cdf(x);
    }
    bvn_upper(-x, -y, rho.clamp(-1.0, 1.0))
}

/// `P(X > h, Y > k)` for standard normals with correlation `r` (Genz's
/// BVNU).
fn bvn_upper(h: f64, k: f64, r: f64) -> f64 {
    let (nodes, weights): (&[f64], &[f64]) = if r.abs() < 0.3 {
        (&GL6.0, &GL6.1)
    } else if r.abs() < 0.75 {
        (&GL12.0, &GL12.1)
    } else {
        (&GL20.0, &GL20.1)
    };
    let two_pi = 2.0 * PI;
    let mut hk = h * k;
    let mut bvn = 0.0;
    if r.abs() < 0.925 {
        let hs = (h * h + k * k) / 2.0;
        let asr = r.asin();
        for (&x, &w) in nodes.iter().zip(weights) {
            for side in [-1.0, 1.0] {
                let sn = (asr * (side * x + 1.0) / 2.0).sin();
                bvn += w * ((sn * hk - hs) / (1.0 - sn * sn)).exp();
            }
        }
        return bvn * asr / (2.0 * two_pi) + norm_cdf(-h) * norm_cdf(-k);
    }
    let mut k = k;
    if r < 0.0 {
        k = -k;
        hk = -hk;
    }
    if r.abs() < 1.0 {
        let a2 = (1.0 - r) * (1.0 + r);
        let mut a = a2.sqrt();
        let bs = (h - k) * (h - k);
        let c = (4.0 - hk) / 8.0;
        let d = (12.0 - hk) / 16.0;
        let asr = -(bs / a2 + hk) / 2.0;
        if asr > -100.0 {
            bvn = a
                * asr.exp()
                * (1.0 - c * (bs - a2) * (1.0 - d * bs / 5.0) / 3.0 + c * d * a2 * a2 / 5.0);
        }
        if hk > -100.0 {
            let b = bs.sqrt();
            bvn -= (-hk / 2.0).exp()
                * two_pi.sqrt()
                * norm_cdf(-b / a)
                * b
                * (1.0 - c * bs * (1.0 - d * bs / 5.0) / 3.0);
        }
        a /= 2.0;
        for (&x, &w) in nodes.iter().zip(weights) {
            for side in [-1.0, 1.0] {
                let xs = (a * (side * x + 1.0)).powi(2);
                let rs = (1.0 - xs).sqrt();
                let asr = -(bs / xs + hk) / 2.0;
                if asr > -100.0 {
                    bvn += a
                        * w
                        * asr.exp()
                        * ((-hk * (1.0 - rs) / (2.0 * (1.0 + rs))).exp() / rs
                            - (1.0 + c * xs * (1.0 + d * xs)));
                }
            }
        }
        bvn = -bvn / two_pi;
    }
    if r > 0.0 {
        bvn + norm_cdf(-h.max(k))
    } else {
        let mut v = -bvn;
        if k > h {
            v += norm_cdf(k) - norm_cdf(h);
        }
        v.max(0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ln_bessel_k_matches_mpmath() {
        // mpmath 1.3, 30 digits: log(besselk(nu, x)).
        let cases = [
            (0.0, 1.0, -0.8650643989067881),
            (0.3, 0.01, 1.930085981618933),
            (2.5, 3.0, -2.476216931302124),
            (-1.7, 0.5, 1.4915900467181742),
            (10.0, 0.2, 35.13342019549504),
            (0.5, 1000.0, -1003.2280862868463),
            (4.2, 2500.0, -2503.6827543489107),
            (30.0, 5.0, 42.860473318170534),
            (0.1, 1e-6, 2.9467464507698966),
        ];
        for (nu, x, want) in cases {
            let got = ln_bessel_k(nu, x);
            assert!(
                (got - want).abs() < 2e-15 * want.abs().max(1.0),
                "{nu} {x}: {got} {want}"
            );
        }
        // The recurrence K_{ν+1} = K_{ν-1} + (2ν / x) K_ν.
        let (nu, x) = (1.3, 0.7);
        let k = |n: f64| ln_bessel_k(n, x).exp();
        assert!((k(nu + 1.0) / (k(nu - 1.0) + 2.0 * nu / x * k(nu)) - 1.0).abs() < 1e-14);
    }

    #[test]
    fn digamma_matches_the_derivative_of_ln_gamma() {
        assert_eq!(EULER_GAMMA, std::f64::consts::EULER_GAMMA);
        // ψ(1/2) = -γ - 2 ln 2; ψ(n) = H_{n-1} - γ.
        let gamma = EULER_GAMMA;
        assert!((digamma(0.5) + gamma + 2.0 * 2f64.ln()).abs() < 1e-14);
        assert!((digamma(10.0) - (7129.0 / 2520.0 - gamma)).abs() < 1e-14);
        for x in [0.01, 0.3, 2.7, 45.0, 1e4] {
            let h = 1e-5 * x;
            let numeric = (ln_gamma(x + h) - ln_gamma(x - h)) / (2.0 * h);
            assert!(
                (digamma(x) - numeric).abs() < 1e-7 * numeric.abs().max(1.0),
                "{x}"
            );
        }
        assert!(digamma(0.0).is_nan());
    }

    #[test]
    fn quantile_inverts_cdf() {
        for &p in &[
            1e-300,
            1e-100,
            1e-20,
            1e-8,
            0.001,
            0.1,
            0.3,
            0.5,
            0.7,
            0.99,
            1.0 - 1e-12,
        ] {
            let x = norm_quantile(p);
            let back = norm_cdf(x);
            assert!(
                ((back - p) / p).abs() < 1e-13,
                "p = {p}, x = {x}, back = {back}"
            );
        }
    }

    #[test]
    fn quantile_known_values() {
        // SciPy 1.x: scipy.stats.norm.ppf.
        let cases = [
            (0.5, 0.0),
            (0.995, 2.5758293035489004),
            (0.001, -3.090232306167813),
            (1e-10, -6.361340902404056),
        ];
        for (p, want) in cases {
            let got = norm_quantile(p);
            assert!(
                (got - want).abs() < 1e-13,
                "p = {p}: got {got}, want {want}"
            );
        }
    }

    #[test]
    fn quantile_edges() {
        assert_eq!(norm_quantile(0.0), f64::NEG_INFINITY);
        assert_eq!(norm_quantile(1.0), f64::INFINITY);
        assert!(norm_quantile(1.5).is_nan());
        assert!(norm_quantile(f64::NAN).is_nan());
    }

    #[test]
    fn beta_fraction_gives_the_incomplete_beta_and_keeps_large_shapes() {
        // Against `beta_inc` with the front factor it stands for.
        for (a, b, x) in [
            (2.5f64, 4.0f64, 0.2f64),
            (0.001, 3.0, 0.1),
            (0.5, 0.5, 0.3),
            (50.0, 0.3, 0.9),
            (300.0, 40.0, 0.85),
        ] {
            let y = 1.0 - x;
            let ln_front =
                a * x.ln() + b * y.ln() + ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) - a.ln();
            let got = ln_front.exp() * beta_fraction(a, b, x, y);
            assert!((got / beta_inc(a, b, x) - 1.0).abs() < 1e-12, "{a} {b} {x}");
        }
        // `I_x(1, b) = 1 - y^b` gives `C = (y^-b - 1) / (b x)`, here at a
        // shape of `1e13` on both sides of `x = a / (a + b)`.
        let b = 1e13f64;
        for x in [1e-15f64, 1e-13, 1.9e-13] {
            let want = (-b * (-x).ln_1p()).exp_m1() / (b * x);
            let got = beta_fraction(1.0, b, x, 1.0 - x);
            assert!((got / want - 1.0).abs() < 1e-14, "{x}: {got} {want}");
        }
        // `I_x(a, 1) = x^a` gives `C = 1 / y`: the large shape first, with
        // `x` within `3e-13` of 1 and `y` to its own digits.
        for y in [3e-13, 3e-12, 1e-9] {
            let got = beta_fraction(1e13, 1.0, 1.0 - y, y);
            assert!((got * y - 1.0).abs() < 1e-14, "{y}: {got}");
        }
        // Outside the domain.
        assert!(beta_fraction(1.0, 3.0, 0.5, 0.5).is_nan());
        assert!(beta_fraction(0.0, 3.0, 0.1, 0.9).is_nan());
        assert!(beta_fraction(1.0, 3.0, f64::NAN, 0.9).is_nan());
        assert!(beta_fraction(1.0, 3.0, 0.1, f64::NAN).is_nan());
        assert!(beta_fraction(1.0, 3.0, 1.0, 0.0).is_nan());
        // Equal shapes one float below the centre, where `I_x(a, a)` is a
        // half and the fraction `a B(a, a) 4^a / 2`, which is `sqrt(π a)`
        // to a part in `8 a`. It takes about `5.5 a^(1/3)` terms there:
        // 2,548 at `1e8`, and more than the 10,000 it is given at `1e10`.
        let x = f64::from_bits(0.5f64.to_bits() - 1);
        let got = beta_fraction(1e8, 1e8, x, 1.0 - x);
        assert!((got / (PI * 1e8).sqrt() - 1.0).abs() < 1e-7, "{got}");
        assert!(beta_fraction(1e10, 1e10, x, 1.0 - x).is_nan());
        // A convergent that leaves the floats' range, from a shape near
        // `1e154`: zero came back where the fraction is 2.
        assert!(beta_fraction(1e300, 2.0, 0.5, 0.5).is_nan());
    }

    #[test]
    fn beta_inc_closed_forms_and_symmetry() {
        for &x in &[1e-10, 0.01, 0.2, 0.5, 0.8, 0.999] {
            // I_x(a, b) = 1 - I_{1-x}(b, a); skipped where rounding 1 - x
            // alone moves the result by more than the tolerance.
            for &(a, b) in &[(0.5, 0.5), (2.0, 3.0), (10.0, 0.7), (50.0, 40.0)] {
                if x < 1e-3 {
                    continue;
                }
                let s = beta_inc(a, b, x) + beta_inc(b, a, 1.0 - x);
                assert!((s - 1.0).abs() < 1e-13, "a = {a}, b = {b}, x = {x}");
            }
            // I_x(1/2, 1/2) = (2 / pi) asin(sqrt(x)).
            let arcsine = 2.0 / PI * x.sqrt().asin();
            assert!((beta_inc(0.5, 0.5, x) - arcsine).abs() < 1e-14 * arcsine.max(1e-300));
        }
        assert!(beta_inc(0.0, 1.0, 0.5).is_nan());
        assert!(beta_inc(1.0, 1.0, 1.5).is_nan());
        assert_eq!(beta_inc(2.0, 3.0, 0.0), 0.0);
        assert_eq!(beta_inc(2.0, 3.0, 1.0), 1.0);
    }

    #[test]
    fn student_t_quantile_inverts_the_cdf() {
        for &nu in &[1.0, 2.0, 3.5, 30.0] {
            for &p in &[1e-6, 0.01, 0.3, 0.5, 0.77, 0.999_999] {
                let x = student_t_quantile(p, nu);
                assert!(
                    (student_t_cdf(x, nu) - p).abs() < 1e-12 * p.max(1e-3),
                    "{nu} {p}"
                );
            }
        }
        // Cauchy: tan(pi (p - 1/2)).
        let p: f64 = 0.01;
        assert!((student_t_quantile(p, 1.0) / (PI * (p - 0.5)).tan() - 1.0).abs() < 1e-10);
        assert!(student_t_quantile(1.5, 2.0).is_nan());
        assert_eq!(student_t_quantile(0.0, 2.0), f64::NEG_INFINITY);
    }

    #[test]
    fn trigamma_matches_known_values() {
        // ψ'(1/2) = π²/2, ψ'(2) = π²/6 − 1, and ψ' is the slope of ψ.
        assert!((trigamma(0.5) - PI * PI / 2.0).abs() < 1e-13);
        assert!((trigamma(2.0) - (PI * PI / 6.0 - 1.0)).abs() < 1e-14);
        let (x, h) = (3.7, 1e-5);
        let slope = (digamma(x + h) - digamma(x - h)) / (2.0 * h);
        assert!((trigamma(x) - slope).abs() < 1e-8);
        assert!(trigamma(0.0).is_nan());
    }

    #[test]
    fn student_t_limits() {
        // nu = 2 has a closed form: F(t) = 1/2 + t / (2 sqrt(2 + t^2)).
        for &t in &[-30.0, -2.0, -0.1, 0.0, 0.7, 5.0] {
            let want = 0.5 + t / (2.0 * (2.0f64 + t * t).sqrt());
            assert!((student_t_cdf(t, 2.0) - want).abs() < 1e-15, "t = {t}");
        }
        // Large nu approaches the normal.
        assert!((student_t_cdf(1.3, 1e7) - norm_cdf(1.3)).abs() < 1e-7);
        assert_eq!(student_t_cdf(f64::INFINITY, 3.0), 1.0);
        assert_eq!(student_t_cdf(f64::NEG_INFINITY, 3.0), 0.0);
        assert!(student_t_cdf(1.0, 0.0).is_nan());
    }

    /// mpmath 1.4.1 at 30 digits: `quad` of the integrand for `B(a, b; x)`,
    /// `gammainc(s, z)` for `Γ(s, z)`, `e1(z)` for `E_1(z)`.
    #[test]
    fn beta_lower_matches_mpmath() {
        for (a, b, x, want) in [
            (0.7, -2.0, 0.6, 3.598744771047808),
            (1.5, 0.5, 0.7, 0.5328990169356083),
            (2.0, -1.0, 0.9, 6.697414907005956),
            (2.25, -0.25, 0.4, 0.08655486451119004),
            (3.0, -1.0, 0.2, 0.003712897371580489),
            (2.5, 0.0, 0.3, 0.02525438280078752),
            (2.5, 0.0, 0.8, 0.6213887331578339),
            (3.0, 0.0, 0.9, 0.9975850929940459),
        ] {
            let got = beta_lower(a, b, x);
            assert!((got / want - 1.0).abs() < 1e-13, "{a} {b} {x}: {got}");
        }
    }

    /// Shapes from 2000 (the series) to 10⁷ (Temme's expansion), on both
    /// sides of the switch at 10⁴, from 37 standard deviations below the
    /// mean to 37 above, against mpmath's power series in arbitrary
    /// precision (`validation/scripts/gamma_large_shape.py`). Each value is
    /// the smaller of `P` and `Q`; those below the smallest double are 0.
    #[test]
    fn gamma_inc_at_large_shapes_matches_an_arbitrary_precision_series() {
        for (a, x, want) in [
            (2000.0, 345.3096966501555, 0.0),
            (2000.0, 1105.5728090000841, 7.223780205834194e-129),
            (2000.0, 1642.2291236000337, 7.548103248016056e-18),
            (2000.0, 1910.5572809000084, 0.021529603500735264),
            (2000.0, 1986.5835921350013, 0.38467866781672094),
            (2000.0, 2000.0, 0.49702645155579744),
            (2000.0, 2013.4164078649987, 0.379504927386679),
            (2000.0, 2089.442719099992, 0.023943693630921133),
            (2000.0, 2357.7708763999663, 1.8005731136846644e-14),
            (2000.0, 2894.427190999916, 8.29424616225459e-70),
            (2000.0, 3654.6903033498447, 1.123090358864256e-197),
            (9999.5, 6299.592501156279, 0.0),
            (9999.5, 7999.550000625015, 6.129755904745459e-103),
            (9999.5, 9199.520000250006, 1.0130439545246789e-16),
            (9999.5, 9799.505000062501, 0.022207530182333513),
            (9999.5, 9969.500750009376, 0.38324612854215795),
            (9999.5, 9999.5, 0.4986701584135526),
            (9999.5, 10029.499249990624, 0.3809323150849206),
            (9999.5, 10199.494999937499, 0.023287335495381388),
            (9999.5, 10799.479999749994, 3.1099380427723493e-15),
            (9999.5, 11999.449999374985, 3.328886126147027e-79),
            (9999.5, 13699.40749884372, 2.236116316745046e-242),
            (10000.5, 6300.407501156221, 0.0),
            (10000.5, 8000.450000624985, 6.141145904277154e-103),
            (10000.5, 9200.480000249994, 1.0131418128143897e-16),
            (10000.5, 9800.495000062498, 0.022207557444579782),
            (10000.5, 9970.499250009374, 0.38324607063372135),
            (10000.5, 10000.5, 0.49867022490404356),
            (10000.5, 10030.500749990626, 0.3809323728645511),
            (10000.5, 10200.504999937502, 0.0232873087728144),
            (10000.5, 10800.519999750006, 3.1097018945732003e-15),
            (10000.5, 12000.549999375016, 3.3255198255316396e-79),
            (10000.5, 13700.59249884378, 2.224461428542723e-242),
            (100000.0, 88299.572657377, 0.0),
            (100000.0, 93675.44467966324, 3.932625047958639e-93),
            (100000.0, 97470.1778718653, 3.5899904413646246e-16),
            (100000.0, 99367.54446796632, 0.02257912822001477),
            (100000.0, 99905.13167019495, 0.3824544786848136),
            (100000.0, 100000.0, 0.4995794778896348),
            (100000.0, 100094.86832980505, 0.3817228057318999),
            (100000.0, 100632.45553203368, 0.022920595778153613),
            (100000.0, 102529.8221281347, 1.0561434323529743e-15),
            (100000.0, 106324.55532033676, 8.644924638428654e-86),
            (100000.0, 111700.427342623, 1.2155908672366893e-278),
            (1000000.0, 963000.0, 1.6419438707764203e-307),
            (1000000.0, 980000.0, 1.8371857329071327e-90),
            (1000000.0, 992000.0, 5.24012281543083e-16),
            (1000000.0, 998000.0, 0.022696114006736802),
            (1000000.0, 999700.0, 0.3822042718895688),
            (1000000.0, 1000000.0, 0.4998670192391274),
            (1000000.0, 1000300.0, 0.38197289661199185),
            (1000000.0, 1002000.0, 0.022804095898769864),
            (1000000.0, 1008000.0, 7.370278579605256e-16),
            (1000000.0, 1020000.0, 3.8098103227133604e-88),
            (1000000.0, 1037000.0, 7.815172448166054e-293),
            (10000000.0, 9882995.72657377, 2.620929683945077e-302),
            (10000000.0, 9936754.446796633, 1.1801471862986283e-89),
            (10000000.0, 9974701.778718652, 5.893732333612203e-16),
            (10000000.0, 9993675.444679663, 0.02273305580654286),
            (10000000.0, 9999051.316701949, 0.38212516209808123),
            (10000000.0, 10000000.0, 0.4999579477912763),
            (10000000.0, 10000948.683298051, 0.3820519948117567),
            (10000000.0, 10006324.555320337, 0.02276720269069765),
            (10000000.0, 10025298.221281348, 6.565012241407431e-16),
            (10000000.0, 10063245.553203367, 6.37380368784434e-89),
            (10000000.0, 10117004.27342623, 1.1388896925389375e-297),
        ] {
            let (p, q) = gamma_inc(a, x);
            assert!((p + q - 1.0).abs() <= 2.0 * f64::EPSILON, "{a} {x}");
            let got = if x < a { p } else { q };
            let z: f64 = (x - a) / a.sqrt();
            if want < 1e-323 {
                assert_eq!(got, 0.0, "{a} {x}");
            } else {
                // The tails are conditioned like aη²/2 ≈ z²/2 times the
                // rounding of η.
                let tolerance = 1e-14 * (4.0 + z * z);
                assert!(
                    (got / want - 1.0).abs() <= tolerance,
                    "{a} {x}: {got:e} against {want:e}, relative {:e}",
                    got / want - 1.0
                );
            }
        }
        // Integer shapes: P(n, n) = 1/2 + 1/(3 √(2πn)) + O(1/n), so at
        // n = 2·10¹² P - 1/2 is 9.4032e-8; the series had stopped at 0.386.
        let n = 2e12;
        let (p, q) = gamma_inc(n, n);
        let lead = 1.0 / (3.0 * (2.0 * PI * n).sqrt());
        assert!((p - 0.5 - lead).abs() < 1e-15, "{p}");
        assert!((q - 0.5 + lead).abs() < 1e-15, "{q}");
    }

    #[test]
    fn gamma_upper_matches_mpmath() {
        assert!((expint_e1(0.1) / 1.8229239584193908 - 1.0).abs() < 1e-14);
        assert!((expint_e1(5.0) / 0.0011482955912753257 - 1.0).abs() < 1e-14);
        assert!((expint_e1(50.0) / 3.783264029550459e-24 - 1.0).abs() < 1e-13);
        for (s, z, want) in [
            (-0.5, 0.3, 1.1503670473551644),
            (-1.5, 2.0, 0.011832994103345996),
            (-2.0, 0.7, 0.3389003309406555),
            (0.4, 1.5, 0.13628632343383457),
            (-0.25, 4.0, 0.0025577114691076545),
        ] {
            let got = gamma_upper(s, z);
            assert!((got / want - 1.0).abs() < 1e-13, "{s} {z}: {got}");
        }
    }

    #[test]
    fn mills_ratio_is_continuous_at_the_switch() {
        let below = norm_cdf(-10.0) / norm_pdf(10.0);
        assert!((mills_ratio(10.0) / below - 1.0).abs() < 1e-13);
        assert!((mills_ratio(0.0) - (PI / 2.0).sqrt()).abs() < 1e-15);
    }
    #[test]
    fn bivariate_normal_edges_and_symmetry() {
        let (x, y) = (0.7, -0.4);
        // ρ = 1: P(X ≤ min(x, y)); ρ = −1: P(−y ≤ X ≤ x) or 0.
        assert!((bivariate_norm_cdf(x, y, 1.0) - norm_cdf(y)).abs() < 1e-15);
        assert!((bivariate_norm_cdf(x, y, -1.0) - (norm_cdf(x) - norm_cdf(-y))).abs() < 1e-15);
        assert_eq!(bivariate_norm_cdf(-1.0, 0.5, -1.0), 0.0);
        assert_eq!(bivariate_norm_cdf(f64::NEG_INFINITY, y, 0.3), 0.0);
        assert_eq!(bivariate_norm_cdf(f64::INFINITY, y, 0.3), norm_cdf(y));
        assert!(bivariate_norm_cdf(f64::NAN, y, 0.3).is_nan());
        for r in [-0.99, -0.6, -0.2, 0.0, 0.4, 0.8, 0.95, 0.999] {
            let c = bivariate_norm_cdf(x, y, r);
            assert!((c - bivariate_norm_cdf(y, x, r)).abs() < 1e-15, "{r}");
            // P(X ≤ x, Y ≤ y) + P(X ≤ x, Y > y) = Φ(x), with −Y.
            let rest = bivariate_norm_cdf(x, -y, -r);
            assert!((c + rest - norm_cdf(x)).abs() < 1e-14, "{r}");
            assert!((0.0..=1.0).contains(&c));
        }
    }
}

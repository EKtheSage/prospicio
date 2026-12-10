//! Extreme value tails: a generalized Pareto distribution (GPD) fitted to
//! the exceedances over a threshold, for VaR and TVaR beyond the draws.
//!
//! Peaks over threshold: above a high threshold `u`, `X - u` given
//! `X > u` is approximately GPD (Pickands–Balkema–de Haan). The tail model
//! is `P(X > x) = p_u (1 + ξ (x - u) / β)^(-1/ξ)` for `x >= u`, with `p_u`
//! the share of draws above `u` (see `docs/design/risk.md`).

use prospicio_core::{Error, Result};
use prospicio_math::roots::bisect;

use crate::distribution::{Distribution, check_probability};
use crate::severity::Severity;

/// The generalized Pareto distribution with shape `xi`, scale `beta` and
/// location `u` (0 unless set), on `x >= u` (and `x <= u - beta / xi`
/// when `xi < 0`), as SciPy's `genpareto(c=xi, loc=u, scale=beta)`.
///
/// `P(X > x) = (1 + xi (x - u) / beta)^(-1/xi)`, and
/// `exp(-(x - u) / beta)` at `xi = 0`.
///
/// As a [`Severity`] it has closed-form layer means and second moments
/// for every `xi`, so it also serves as Riegel's generalized Pareto for
/// treaty pricing ([`Gpd::riegel`]).
///
/// ```
/// use prospicio_prob::{Distribution, evt::Gpd};
///
/// let g = Gpd::new(0.5, 2.0).unwrap();
/// assert!((g.mean() - 4.0).abs() < 1e-12); // beta / (1 - xi)
/// assert!((g.cdf(g.quantile(0.99).unwrap()) - 0.99).abs() < 1e-12);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gpd {
    xi: f64,
    beta: f64,
    location: f64,
}

impl Gpd {
    pub fn new(xi: f64, beta: f64) -> Result<Self> {
        if !xi.is_finite() {
            return Err(invalid("xi", xi, "must be finite"));
        }
        if !beta.is_finite() || beta <= 0.0 {
            return Err(invalid("beta", beta, "must be finite and positive"));
        }
        Ok(Self {
            xi,
            beta,
            location: 0.0,
        })
    }

    /// The same distribution shifted to start at `location` (finite).
    pub fn shifted(self, location: f64) -> Result<Self> {
        if !location.is_finite() {
            return Err(invalid("location", location, "must be finite"));
        }
        Ok(Self { location, ..self })
    }

    /// Riegel's generalized Pareto with threshold `t`, initial alpha
    /// `alpha_ini` and tail alpha `alpha_tail` (all positive):
    ///
    /// ```text
    /// P(X > x) = (1 + (alpha_ini / alpha_tail) (x / t - 1))^(-alpha_tail),  x >= t,
    /// ```
    ///
    /// whose local Pareto alpha moves from `alpha_ini` at `t` to
    /// `alpha_tail` as `x` grows. It is this GPD with `xi = 1/alpha_tail`,
    /// `beta = t/alpha_ini` and location `t`, and matches
    /// `pGenPareto(x, t, alpha_ini, alpha_tail)` in the R package Pareto.
    ///
    /// ```
    /// use prospicio_prob::{Distribution, Severity, evt::Gpd};
    ///
    /// let g = Gpd::riegel(1000.0, 2.0, 1.5).unwrap();
    /// // P(X > 2000) = (1 + 2/1.5)^-1.5.
    /// assert!((g.survival(2000.0) - (7.0f64 / 3.0).powf(-1.5)).abs() < 1e-15);
    /// assert!(g.layer(4000.0, 1000.0) > 0.0);
    /// ```
    pub fn riegel(t: f64, alpha_ini: f64, alpha_tail: f64) -> Result<Self> {
        if !t.is_finite() || t <= 0.0 {
            return Err(invalid("t", t, "must be finite and positive"));
        }
        if !alpha_ini.is_finite() || alpha_ini <= 0.0 {
            return Err(invalid(
                "alpha_ini",
                alpha_ini,
                "must be finite and positive",
            ));
        }
        if !alpha_tail.is_finite() || alpha_tail <= 0.0 {
            return Err(invalid(
                "alpha_tail",
                alpha_tail,
                "must be finite and positive",
            ));
        }
        Self::new(1.0 / alpha_tail, t / alpha_ini)?.shifted(t)
    }

    /// Shape `ξ`: heavier tails as it grows; moments of order `1/ξ` and
    /// above are infinite.
    pub fn xi(&self) -> f64 {
        self.xi
    }

    /// Scale `β`.
    pub fn beta(&self) -> f64 {
        self.beta
    }

    /// Location `u`, where the support starts.
    pub fn location(&self) -> f64 {
        self.location
    }

    /// `P(X > x)`.
    fn survival_at(&self, x: f64) -> f64 {
        self.excess_survival(x - self.location)
    }

    /// `P(X − u > z)`.
    fn excess_survival(&self, x: f64) -> f64 {
        if x <= 0.0 {
            return 1.0;
        }
        let z = self.xi * x / self.beta;
        if self.xi == 0.0 {
            return (-x / self.beta).exp();
        }
        if z <= -1.0 {
            return 0.0;
        }
        (-z.ln_1p() / self.xi).exp()
    }

    /// Maximum likelihood fit to exceedances (values over a threshold,
    /// minus the threshold), all non-negative.
    ///
    /// Maximizes the profile likelihood in `θ = ξ / β` (Grimshaw 1993):
    /// for fixed `θ` the likelihood is maximized by
    /// `ξ(θ) = mean(ln(1 + θ y))`, leaving a one-dimensional search: a scan
    /// over `θ` finds the maximum, then bisection on the score pins it. `ξ` is restricted to
    /// `ξ > -1`, where the maximum likelihood estimate exists. Needs at
    /// least 3 exceedances, not all equal.
    ///
    /// ```
    /// use prospicio_core::StreamRng;
    /// use prospicio_prob::{Distribution, evt::Gpd};
    ///
    /// let truth = Gpd::new(0.3, 10.0).unwrap();
    /// let y = truth.sample(&mut StreamRng::new(1, 0), 20_000);
    /// let fit = Gpd::fit(&y).unwrap();
    /// assert!((fit.xi() - 0.3).abs() < 0.05);
    /// assert!((fit.beta() / 10.0 - 1.0).abs() < 0.05);
    /// ```
    pub fn fit(exceedances: &[f64]) -> Result<Self> {
        let y = exceedances;
        let n = y.len();
        if n < 3 {
            return Err(invalid("exceedances", n as f64, "needs at least 3 values"));
        }
        if let Some(&bad) = y.iter().find(|v| !v.is_finite() || **v < 0.0) {
            return Err(invalid(
                "exceedances",
                bad,
                "must be finite and non-negative",
            ));
        }
        let max = y.iter().copied().fold(0.0, f64::max);
        let mean = y.iter().sum::<f64>() / n as f64;
        if max == 0.0 || y.iter().all(|&v| v == y[0]) {
            return Err(invalid("exceedances", max, "must not all be equal"));
        }

        // Profile log-likelihood per observation in θ; θ = 0 is the
        // exponential limit.
        let profile = |theta: f64| -> f64 {
            if theta == 0.0 {
                return -mean.ln() - 1.0;
            }
            let xi = y.iter().map(|&v| (theta * v).ln_1p()).sum::<f64>() / n as f64;
            if !xi.is_finite() || xi <= -1.0 || xi == 0.0 {
                return f64::NEG_INFINITY;
            }
            let beta = xi / theta;
            if beta <= 0.0 {
                return f64::NEG_INFINITY;
            }
            -beta.ln() - (1.0 + xi)
        };

        // θ ranges over (-1/max, ∞). Scan it on log scales in units of
        // 1/max: positive θ from 1e-8 to 1e12, negative θ from -1e-8 to
        // within 1e-12 of the -1/max boundary, ascending.
        // Twenty points a decade.
        let decade = |j: i32| 10f64.powf(f64::from(j) / 20.0);
        let mut thetas: Vec<f64> = Vec::with_capacity(800);
        thetas.extend((1..=240).rev().map(|j| -(1.0 - decade(-j)) / max));
        thetas.extend((-160..=-1).rev().map(|j| -decade(j) / max));
        thetas.extend((-160..=240).map(|j| decade(j) / max));
        let (mut best_k, mut best) = (0, f64::NEG_INFINITY);
        for (k, &theta) in thetas.iter().enumerate() {
            let v = profile(theta);
            if v > best {
                best = v;
                best_k = k;
            }
        }
        if best <= profile(0.0) {
            return Self::new(0.0, mean);
        }

        // Refine by bisection on the score (the derivative of the profile
        // likelihood) between the scan's neighbours of the best point. A
        // search on the likelihood value would pin the maximum only to
        // about sqrt(eps); the score pins it to rounding.
        let score = |theta: f64| -> f64 {
            let (mut xi, mut dxi) = (0.0, 0.0);
            for &v in y {
                xi += (theta * v).ln_1p();
                dxi += v / (1.0 + theta * v);
            }
            let (xi, dxi) = (xi / n as f64, dxi / n as f64);
            -dxi / xi + 1.0 / theta - dxi
        };
        let theta_at = |k: usize| thetas[k];
        let mut a = theta_at(best_k.saturating_sub(1));
        let mut b = theta_at((best_k + 1).min(thetas.len() - 1));
        // The scan skips θ = 0, so a bracket never straddles it unless the
        // best point is next to it on both sides.
        if a < 0.0 && b > 0.0 {
            if theta_at(best_k) > 0.0 {
                a = theta_at(best_k) * 1e-3;
            } else {
                b = theta_at(best_k) * 1e-3;
            }
        }
        let theta = if score(a) > 0.0 && score(b) < 0.0 {
            bisect(a, b, |t| score(t) > 0.0)
        } else {
            // The maximum is at the edge of the scan; keep the best point.
            theta_at(best_k)
        };
        let xi = y.iter().map(|&v| (theta * v).ln_1p()).sum::<f64>() / n as f64;
        Self::new(xi, xi / theta)
    }

    /// [`fit`](Self::fit), with the covariance matrix of `(ξ, β)`: the
    /// inverse of the observed information (the negative Hessian of the
    /// log-likelihood at the estimate), as R's `ismev::gpd.fit` reports
    /// it from a numerical Hessian. The second derivatives are analytic,
    /// with a series near `ξ = 0`.
    ///
    /// The normal approximation holds for `ξ > -1/2` (Smith 1985); below
    /// it, or where the information is not positive definite, the
    /// covariance is NaN.
    ///
    /// ```
    /// use prospicio_core::StreamRng;
    /// use prospicio_prob::{Distribution, evt::Gpd};
    ///
    /// let y = Gpd::new(0.2, 1.0).unwrap().sample(&mut StreamRng::new(2, 0), 5_000);
    /// let (fit, cov) = Gpd::fit_with_covariance(&y).unwrap();
    /// // Close to the expected information's (1 + ξ)² / n.
    /// let n = y.len() as f64;
    /// assert!((cov[0][0] / ((1.0 + fit.xi()).powi(2) / n) - 1.0).abs() < 0.1);
    /// ```
    pub fn fit_with_covariance(exceedances: &[f64]) -> Result<(Self, [[f64; 2]; 2])> {
        let fit = Self::fit(exceedances)?;
        Ok((fit, fit.covariance(exceedances)))
    }

    /// The inverse observed information of `(ξ, β)` at this GPD for the
    /// exceedances `y`; NaN below `ξ = -1/2` or if not positive definite.
    fn covariance(&self, y: &[f64]) -> [[f64; 2]; 2] {
        const NAN: [[f64; 2]; 2] = [[f64::NAN; 2]; 2];
        let (xi, beta) = (self.xi, self.beta);
        if xi <= -0.5 {
            return NAN;
        }
        // Information: minus the second derivatives of the log-likelihood
        // ℓ = -ln β - (1 + 1/ξ) ln(1 + ξ t), t = y / β, w = 1 + ξ t:
        //   ℓ_ββ = (1 - (1 + ξ) t (2 + ξ t) / w²) / β²
        //   ℓ_ξβ = t (1 - t) / (β w²)
        //   ℓ_ξξ = t² / w² + t³ f(ξ t),
        // with f(s) = [2 (s / (1 + s) - ln(1 + s)) + s² / (1 + s)²] / s³
        //           = Σ_{k≥3} (-1)^k (k-1)(k-2)/k s^(k-3), -2/3 at s = 0.
        let f = |s: f64| -> f64 {
            if s.abs() < 0.05 {
                let mut sum = 0.0;
                let mut pow = 1.0;
                for k in 3..40 {
                    let k = k as f64;
                    let sign = if (k as u32).is_multiple_of(2) {
                        1.0
                    } else {
                        -1.0
                    };
                    sum += sign * (k - 1.0) * (k - 2.0) / k * pow;
                    pow *= s;
                }
                sum
            } else {
                let w = 1.0 + s;
                (2.0 * (s / w - s.ln_1p()) + s * s / (w * w)) / (s * s * s)
            }
        };
        let (mut i_xx, mut i_xb, mut i_bb) = (0.0, 0.0, 0.0);
        for &v in y {
            let t = v / beta;
            let w = 1.0 + xi * t;
            if w <= 0.0 {
                return NAN;
            }
            let w2 = w * w;
            i_bb -= (1.0 - (1.0 + xi) * t * (2.0 + xi * t) / w2) / (beta * beta);
            i_xb -= t * (1.0 - t) / (beta * w2);
            i_xx -= t * t / w2 + t * t * t * f(xi * t);
        }
        let det = i_xx * i_bb - i_xb * i_xb;
        if !(i_xx > 0.0 && det > 0.0) {
            return NAN;
        }
        [[i_bb / det, -i_xb / det], [-i_xb / det, i_xx / det]]
    }
}

impl Distribution for Gpd {
    /// `u + beta / (1 - xi)`; infinite for `xi >= 1`.
    fn mean(&self) -> f64 {
        if self.xi >= 1.0 {
            f64::INFINITY
        } else {
            self.location + self.beta / (1.0 - self.xi)
        }
    }

    /// `beta^2 / ((1 - xi)^2 (1 - 2 xi))`; infinite for `xi >= 1/2`.
    fn variance(&self) -> f64 {
        if self.xi >= 0.5 {
            f64::INFINITY
        } else {
            self.beta * self.beta / ((1.0 - self.xi).powi(2) * (1.0 - 2.0 * self.xi))
        }
    }

    fn cdf(&self, x: f64) -> f64 {
        1.0 - self.survival_at(x)
    }

    fn survival(&self, x: f64) -> f64 {
        self.survival_at(x)
    }

    fn quantile(&self, p: f64) -> Result<f64> {
        check_probability(p)?;
        // -ln(1 - p), accurate for small p.
        let e = -(-p).ln_1p();
        if self.xi == 0.0 {
            return Ok(self.location + self.beta * e);
        }
        Ok(self.location + self.beta * (self.xi * e).exp_m1() / self.xi)
    }
}

impl Gpd {
    /// End of the support above the location: `-beta / xi` for `xi < 0`.
    fn excess_end(&self) -> f64 {
        if self.xi < 0.0 {
            -self.beta / self.xi
        } else {
            f64::INFINITY
        }
    }

    /// `(∫_m^b S dx, ∫_m^b (x − m) S dx)` for `u ≤ m ≤ b ≤ ∞`.
    ///
    /// Above `m` the excess is again a GPD, with scale `beta + xi (m − u)`
    /// and weight `S(m)`, so both integrals start at 0 of that GPD.
    fn excess_moments(&self, m: f64, b: f64) -> (f64, f64) {
        let z0 = m - self.location;
        let s0 = self.excess_survival(z0);
        if s0 == 0.0 || m >= b {
            return (0.0, 0.0);
        }
        let beta = self.beta + self.xi * z0;
        let c = (b - m).min(self.excess_end() - z0);
        let (k0, k1) = gpd_partial_moments(self.xi, beta, c);
        (s0 * k0, s0 * k1)
    }
}

impl Severity for Gpd {
    /// From `E[Y^k] = β^k k! / Π_{i≤k} (1 − iξ)` for the excess `Y` over
    /// the location `u`; infinite for `ξ ≥ 1/3`.
    fn third_moment(&self) -> Option<f64> {
        let (xi, b, u) = (self.xi, self.beta, self.location);
        if xi >= 1.0 / 3.0 {
            return Some(f64::INFINITY);
        }
        let m1 = b / (1.0 - xi);
        let m2 = 2.0 * b * b / ((1.0 - xi) * (1.0 - 2.0 * xi));
        let m3 = 6.0 * b.powi(3) / ((1.0 - xi) * (1.0 - 2.0 * xi) * (1.0 - 3.0 * xi));
        Some(u.powi(3) + 3.0 * u * u * m1 + 3.0 * u * m2 + m3)
    }

    /// From the same excess moments; infinite for `ξ ≥ 1/4`.
    fn fourth_moment(&self) -> Option<f64> {
        let (xi, b, u) = (self.xi, self.beta, self.location);
        if xi >= 0.25 {
            return Some(f64::INFINITY);
        }
        let m1 = b / (1.0 - xi);
        let m2 = 2.0 * b * b / ((1.0 - xi) * (1.0 - 2.0 * xi));
        let m3 = 6.0 * b.powi(3) / ((1.0 - xi) * (1.0 - 2.0 * xi) * (1.0 - 3.0 * xi));
        let m4 = 24.0 * b.powi(4)
            / ((1.0 - xi) * (1.0 - 2.0 * xi) * (1.0 - 3.0 * xi) * (1.0 - 4.0 * xi));
        Some(u.powi(4) + 4.0 * u.powi(3) * m1 + 6.0 * u * u * m2 + 4.0 * u * m3 + m4)
    }

    /// `E[min(X, limit)]` of the loss as it is: from a negative location
    /// `u` it is `u + ∫_u^limit S(x) dx`, and the limit itself below `u`
    /// (as [`crate::Affine`] under a negative shift).
    fn lev(&self, limit: f64) -> f64 {
        if limit.is_nan() {
            return f64::NAN;
        }
        let floor = self.location.min(0.0);
        if limit <= floor {
            return limit;
        }
        if floor < 0.0 {
            return floor + self.excess_moments(floor, limit).0;
        }
        self.layer(limit, 0.0)
    }

    /// `E[(X − retention)⁺]` of the loss as it is: `mean − retention` where
    /// no loss lies below the retention, which from a negative location is
    /// below the location and not below zero.
    fn stop_loss(&self, retention: f64) -> f64 {
        if retention.is_nan() {
            return f64::NAN;
        }
        if retention <= self.location.min(0.0) {
            return self.mean() - retention;
        }
        if retention <= 0.0 {
            return self.excess_moments(retention, f64::INFINITY).0;
        }
        self.layer(f64::INFINITY, retention)
    }

    /// `∫_a^b S(x) dx`: the part below the location pays in full. A
    /// negative attachment is read as zero, so from a negative location the
    /// layer from zero pays the positive part of the loss.
    fn layer(&self, limit: f64, attachment: f64) -> f64 {
        if limit.is_nan() || attachment.is_nan() {
            return f64::NAN;
        }
        let a = attachment.max(0.0);
        if let Some(m) = crate::severity::narrow_layer(self, 1, limit, a) {
            return m;
        }
        let b = a + limit;
        let below = (b.min(self.location) - a).max(0.0);
        below + self.excess_moments(a.max(self.location), b).0
    }

    /// `2 ∫_a^b (x − a) S(x) dx`.
    fn layer_second_moment(&self, limit: f64, attachment: f64) -> f64 {
        if limit.is_nan() || attachment.is_nan() {
            return f64::NAN;
        }
        let a = attachment.max(0.0);
        if let Some(m) = crate::severity::narrow_layer(self, 2, limit, a) {
            return m;
        }
        let b = a + limit;
        let below = (b.min(self.location) - a).max(0.0);
        let m = a.max(self.location);
        let (k0, k1) = self.excess_moments(m, b);
        below * below + 2.0 * (k1 + (m - a) * k0)
    }
}

/// `(∫_0^c S(w) dw, ∫_0^c w S(w) dw)` for the GPD with shape `xi`, scale
/// `beta` and location 0, for `0 ≤ c ≤` the end of the support.
///
/// With `y = 1 + xi c / beta` and `L = ln y`, the first is
/// `(beta / xi) L exprel((1 − 1/xi) L)` (no cancellation for any `xi`),
/// and the second is
/// `(beta / xi)^2 L (exprel((2 − 1/xi) L) − exprel((1 − 1/xi) L))`. For
/// `|xi| < 1/4` the second is written without `1/xi` as
/// `beta^2 (1 − A (1 + (1 − xi) c / beta)) / ((1 − xi)(1 − 2 xi))` with
/// `A = S(c) y`, which is also the `xi = 0` (exponential) case. For
/// `c / beta` small both forms cancel, so the second uses its Taylor
/// series there.
///
/// For `xi < 0` the support ends at `-beta / xi`, where `y` is zero. A `c`
/// that is the end to rounding can fall one unit below `-beta / xi` while
/// `xi c / beta` rounds to -1 or below it, and `ln y` is then of zero or of
/// a negative number: such a `c` is read as the end, which it is to
/// rounding (the part of each integral beyond a `y` of `2^-52` is of the
/// order of `2^-52` of the whole or less for any `xi < 0`).
fn gpd_partial_moments(xi: f64, beta: f64, c: f64) -> (f64, f64) {
    let full = c == f64::INFINITY || (xi < 0.0 && (c >= -beta / xi || xi * (c / beta) <= -1.0));
    if full {
        let k0 = if xi < 1.0 {
            beta / (1.0 - xi)
        } else {
            f64::INFINITY
        };
        let k1 = if xi < 0.5 {
            beta * beta / ((1.0 - xi) * (1.0 - 2.0 * xi))
        } else {
            f64::INFINITY
        };
        return (k0, k1);
    }
    if c <= 0.0 {
        return (0.0, 0.0);
    }
    let r = c / beta;
    let l = (xi * r).ln_1p();
    let k0 = if xi == 0.0 {
        beta * -(-r).exp_m1()
    } else {
        beta / xi * l * exprel((1.0 - 1.0 / xi) * l)
    };
    let k1 = if r * xi.abs().max(1.0) < 0.05 {
        // S(w) = Σ_n (−1)^n Π_{j<n} (1 + j xi) (w/beta)^n / n!, integrated
        // against w: terms shrink by at most 0.05 each.
        let mut coef = 1.0;
        let mut sum = 0.0;
        for n in 0..14 {
            sum += coef / (f64::from(n) + 2.0);
            coef *= -(1.0 + f64::from(n) * xi) * r / (f64::from(n) + 1.0);
        }
        c * c * sum
    } else if xi.abs() < 0.25 {
        let a = if xi == 0.0 {
            (-r).exp()
        } else {
            ((1.0 - 1.0 / xi) * l).exp()
        };
        beta * beta * (1.0 - a * (1.0 + (1.0 - xi) * r)) / ((1.0 - xi) * (1.0 - 2.0 * xi))
    } else {
        let q = 1.0 - 1.0 / xi;
        (beta / xi).powi(2) * l * (exprel((q + 1.0) * l) - exprel(q * l))
    };
    (k0, k1)
}

/// `(e^z − 1) / z`, and 1 at `z = 0`.
fn exprel(z: f64) -> f64 {
    if z == 0.0 { 1.0 } else { z.exp_m1() / z }
}

/// A peaks-over-threshold tail: draws above `threshold` modelled by a GPD.
///
/// `P(X > x) = p_u · S_GPD(x - u)` for `x >= u`, where `p_u` is the share
/// of draws above the threshold. VaR and TVaR at levels `p >= 1 - p_u`
/// come from the GPD, so they extend smoothly past the largest draw.
///
/// ```
/// use prospicio_core::StreamRng;
/// use prospicio_prob::{Distribution, Lognormal, Sampled, evt::PotTail};
///
/// let d = Lognormal::new(0.0, 1.0).unwrap();
/// let s = Sampled::new(d.sample(&mut StreamRng::new(3, 0), 100_000)).unwrap();
/// let tail = PotTail::fit(&s, 0.95).unwrap();
/// // The 99.9% quantile of LN(0, 1) is 21.98.
/// let q = tail.var(0.999).unwrap();
/// assert!((q / 21.98 - 1.0).abs() < 0.05, "{q}");
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct PotTail {
    threshold: f64,
    p_exceed: f64,
    gpd: Gpd,
}

impl PotTail {
    /// Fits a GPD to the draws above the empirical `level` quantile of
    /// `draws` (for example `0.95` for the top 5%).
    pub fn fit(draws: &impl crate::Empirical, level: f64) -> Result<Self> {
        check_probability(level)?;
        let sorted = draws.sorted();
        let threshold = crate::risk::var_sorted(sorted, level)?;
        let above: Vec<f64> = sorted
            .iter()
            .filter(|&&x| x > threshold)
            .map(|&x| x - threshold)
            .collect();
        let gpd = Gpd::fit(&above)?;
        Ok(Self {
            threshold,
            p_exceed: above.len() as f64 / sorted.len() as f64,
            gpd,
        })
    }

    /// A tail from known parts; `gpd` models the exceedances, so its
    /// location must be 0.
    pub fn new(threshold: f64, p_exceed: f64, gpd: Gpd) -> Result<Self> {
        if gpd.location != 0.0 {
            return Err(invalid(
                "location",
                gpd.location,
                "the exceedance GPD must have location 0",
            ));
        }
        if !threshold.is_finite() {
            return Err(invalid("threshold", threshold, "must be finite"));
        }
        if !(p_exceed > 0.0 && p_exceed <= 1.0) {
            return Err(invalid("p_exceed", p_exceed, "must be in (0, 1]"));
        }
        Ok(Self {
            threshold,
            p_exceed,
            gpd,
        })
    }

    pub fn threshold(&self) -> f64 {
        self.threshold
    }

    /// Share of draws above the threshold, `p_u`.
    pub fn p_exceed(&self) -> f64 {
        self.p_exceed
    }

    pub fn gpd(&self) -> &Gpd {
        &self.gpd
    }

    /// `P(X > x)` for `x >= threshold`.
    pub fn survival(&self, x: f64) -> f64 {
        self.p_exceed * self.gpd.survival(x - self.threshold)
    }

    /// VaR at `p`, for `p >= 1 - p_exceed`:
    /// `u + β ((p_u / (1 - p))^ξ - 1) / ξ`.
    pub fn var(&self, p: f64) -> Result<f64> {
        self.check_level(p)?;
        // P(Y > y) = (1 - p) / p_u for the exceedance Y.
        // Clamped: at p = 1 - p_u rounding can leave q a hair below 0.
        let q = (1.0 - (1.0 - p) / self.p_exceed).max(0.0);
        Ok(self.threshold + self.gpd.quantile(q)?)
    }

    /// TVaR at `p`, for `p >= 1 - p_exceed` and `ξ < 1`:
    /// `(VaR + β - ξ u) / (1 - ξ)`, the GPD's mean excess added to the VaR.
    pub fn tvar(&self, p: f64) -> Result<f64> {
        let var = self.var(p)?;
        let (xi, beta) = (self.gpd.xi, self.gpd.beta);
        if xi >= 1.0 {
            return Ok(f64::INFINITY);
        }
        Ok(var + (beta + xi * (var - self.threshold)) / (1.0 - xi))
    }

    fn check_level(&self, p: f64) -> Result<()> {
        check_probability(p)?;
        if p < 1.0 - self.p_exceed {
            return Err(invalid(
                "p",
                p,
                "is below the tail: must be at least 1 - p_exceed",
            ));
        }
        Ok(())
    }
}

fn invalid(name: &'static str, value: f64, reason: &'static str) -> Error {
    Error::InvalidParameter {
        name,
        value,
        reason,
    }
}

/// The empirical mean-excess function `e(u) = E[X - u | X > u]` at each
/// threshold, with the number of draws above it: `(u, e(u), n_u)`, `e(u)`
/// NaN where no draw exceeds `u`.
///
/// Above a threshold where a GPD fits, `e(u)` is linear in `u` with slope
/// `ξ / (1 - ξ)`, so the plot of `e(u)` against `u` is the classic aid to
/// choosing a threshold: pick `u` where it turns straight.
///
/// ```
/// use prospicio_prob::evt::mean_excess;
///
/// let e = mean_excess(&[1.0, 2.0, 3.0, 4.0], &[2.0, 4.0]);
/// assert_eq!(e[0], (2.0, 1.5, 2)); // (3 - 2 + 4 - 2) / 2
/// assert_eq!(e[1].2, 0);
/// ```
pub fn mean_excess(draws: &[f64], thresholds: &[f64]) -> Vec<(f64, f64, usize)> {
    let mut sorted = draws.to_vec();
    sorted.sort_by(f64::total_cmp);
    // Suffix sums from the top, so each threshold costs a binary search.
    let mut suffix = vec![0.0; sorted.len() + 1];
    for i in (0..sorted.len()).rev() {
        suffix[i] = suffix[i + 1] + sorted[i];
    }
    thresholds
        .iter()
        .map(|&u| {
            let first = sorted.partition_point(|&x| x <= u);
            let n = sorted.len() - first;
            let e = if n == 0 {
                f64::NAN
            } else {
                suffix[first] / n as f64 - u
            };
            (u, e, n)
        })
        .collect()
}

/// What [`threshold_diagnostics`] reports at one threshold `u`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThresholdDiagnostic {
    /// The threshold `u`.
    pub threshold: f64,
    /// The number of draws above `u`.
    pub n_above: usize,
    /// The empirical mean excess `e(u) = E[X - u | X > u]`; NaN with no
    /// draw above `u`.
    pub mean_excess: f64,
    /// Its standard error, the sample standard deviation of the
    /// exceedances over `sqrt(n_above)`, as `ismev::mrl.plot`'s bands;
    /// NaN with fewer than 2 draws above `u`.
    pub mean_excess_se: f64,
    /// The shape `ξ` of the GPD fitted to the exceedances; NaN with
    /// fewer than 3 exceedances or all equal.
    pub xi: f64,
    /// The standard error of `ξ` (observed information).
    pub xi_se: f64,
    /// The fitted scale `β`.
    pub beta: f64,
    /// The modified scale `β* = β - ξ u`, constant in `u` above a
    /// threshold where a GPD fits (the scale at `u` of the GPD above a
    /// lower threshold is `β + ξ (u - u₀)`).
    pub modified_scale: f64,
    /// Its standard error by the delta method,
    /// `sqrt(Var β - 2 u Cov(ξ, β) + u² Var ξ)`.
    pub modified_scale_se: f64,
}

/// Threshold diagnostics for peaks over threshold: at each threshold the
/// mean excess and the GPD fitted to the exceedances, with standard
/// errors, the numbers behind the mean residual life plot and the
/// parameter stability plots (Coles 2001, section 4.3.4) that R's
/// `ismev::mrl.plot` and `ismev::gpd.fitrange` draw.
///
/// Above a threshold where a GPD fits, the mean excess is linear in `u`
/// and the shape `ξ` and modified scale `β - ξ u` are constant, up to
/// their sampling error: choose the lowest threshold above which the
/// estimates are stable, then fit [`PotTail`] there. Choosing it stays the
/// caller's job. A threshold with too few draws above it gives NaN in the
/// fields it cannot estimate, not an error.
///
/// ```
/// use prospicio_prob::evt::{Gpd, threshold_diagnostics};
/// use prospicio_prob::Distribution;
///
/// // Exact GPD(0.25, 1) quantiles: every threshold fits ξ near 0.25.
/// let g = Gpd::new(0.25, 1.0).unwrap();
/// let n = 4_000;
/// let x: Vec<f64> = (1..=n).map(|i| g.quantile((i as f64 - 0.5) / n as f64).unwrap()).collect();
/// let d = threshold_diagnostics(&x, &[0.5, 1.0, 2.0]);
/// for row in &d {
///     assert!((row.xi - 0.25).abs() < 2.0 * row.xi_se);
///     assert!((row.modified_scale - 1.0).abs() < 2.0 * row.modified_scale_se);
/// }
/// assert_eq!(d[0].n_above, x.iter().filter(|&&v| v > 0.5).count());
/// ```
pub fn threshold_diagnostics(draws: &[f64], thresholds: &[f64]) -> Vec<ThresholdDiagnostic> {
    let mut sorted = draws.to_vec();
    sorted.sort_by(f64::total_cmp);
    thresholds
        .iter()
        .map(|&u| {
            let first = sorted.partition_point(|&x| x <= u);
            let y: Vec<f64> = sorted[first..].iter().map(|&x| x - u).collect();
            let n = y.len();
            let (mean_excess, mean_excess_se) = match n {
                0 => (f64::NAN, f64::NAN),
                _ => {
                    let mean = y.iter().sum::<f64>() / n as f64;
                    let se = if n < 2 {
                        f64::NAN
                    } else {
                        let ss = y.iter().map(|v| (v - mean).powi(2)).sum::<f64>();
                        (ss / (n - 1) as f64 / n as f64).sqrt()
                    };
                    (mean, se)
                }
            };
            let (xi, beta, cov) = match Gpd::fit_with_covariance(&y) {
                Ok((g, cov)) => (g.xi, g.beta, cov),
                Err(_) => (f64::NAN, f64::NAN, [[f64::NAN; 2]; 2]),
            };
            let ms_var = cov[1][1] - 2.0 * u * cov[0][1] + u * u * cov[0][0];
            ThresholdDiagnostic {
                threshold: u,
                n_above: n,
                mean_excess,
                mean_excess_se,
                xi,
                xi_se: cov[0][0].sqrt(),
                beta,
                modified_scale: beta - xi * u,
                modified_scale_se: ms_var.sqrt(),
            }
        })
        .collect()
}

/// Hill estimates of the tail index `ξ` (`1/α` for a Pareto tail) from the
/// `k` largest draws, for each `k` in `ks`:
/// `ξ̂_k = (1/k) Σ_{i=1..k} ln X_(n-i+1) - ln X_(n-k)`.
///
/// A plot of `ξ̂_k` against `k` that settles over a range of `k` suggests
/// a heavy (Pareto-type) tail with that index. Fails if a `k` is 0 or
/// leaves no draw below the top `k`, or the `k + 1` largest draws are not
/// all positive.
///
/// ```
/// use prospicio_prob::evt::hill;
///
/// // Exact Pareto quantiles with α = 2: ξ̂ is close to 1/2.
/// let n = 10_000;
/// let x: Vec<f64> = (1..=n).map(|i| (1.0 - (i as f64 - 0.5) / n as f64).powf(-0.5)).collect();
/// let xi = hill(&x, &[1000]).unwrap()[0];
/// assert!((xi - 0.5).abs() < 0.01);
/// ```
pub fn hill(draws: &[f64], ks: &[usize]) -> Result<Vec<f64>> {
    let mut sorted = draws.to_vec();
    sorted.sort_by(|a, b| b.total_cmp(a)); // descending
    ks.iter()
        .map(|&k| {
            if k == 0 || k >= sorted.len() {
                return Err(Error::InvalidParameter {
                    name: "k",
                    value: k as f64,
                    reason: "must be at least 1 and below the number of draws",
                });
            }
            if sorted[k].is_nan() || sorted[k] <= 0.0 {
                return Err(Error::InvalidParameter {
                    name: "draws",
                    value: sorted[k],
                    reason: "the k + 1 largest must be positive",
                });
            }
            let threshold = sorted[k].ln();
            Ok(sorted[..k].iter().map(|x| x.ln() - threshold).sum::<f64>() / k as f64)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use prospicio_core::StreamRng;

    /// The log-likelihood of `(ξ, β)` for exceedances `y`.
    fn loglik(xi: f64, beta: f64, y: &[f64]) -> f64 {
        y.iter()
            .map(|&v| {
                let s = xi * v / beta;
                if xi == 0.0 {
                    -beta.ln() - v / beta
                } else {
                    -beta.ln() - (1.0 + 1.0 / xi) * s.ln_1p()
                }
            })
            .sum()
    }

    #[test]
    fn gpd_covariance_inverts_the_numerical_hessian() {
        for (xi0, beta0, xi, beta) in [
            (0.3, 2.0, 0.31, 2.05),
            (-0.2, 1.0, -0.19, 1.02),
            (0.01, 1.0, 1e-3, 1.0),
            (0.01, 1.0, 1e-7, 1.0),
            (1.2, 0.5, 1.1, 0.55),
        ] {
            let g = Gpd::new(xi0, beta0).unwrap();
            let y: Vec<f64> = (1..=300)
                .map(|i| g.quantile((i as f64 - 0.5) / 300.0).unwrap())
                .collect();
            // The covariance at an arbitrary point, against central
            // differences of the log-likelihood there.
            let at = Gpd::new(xi, beta).unwrap();
            let cov = at.covariance(&y);
            let (hx, hb) = (1e-4, 1e-4 * beta);
            let l = |a: f64, b: f64| loglik(a, b, &y);
            let lxx = (l(xi + hx, beta) - 2.0 * l(xi, beta) + l(xi - hx, beta)) / (hx * hx);
            let lbb = (l(xi, beta + hb) - 2.0 * l(xi, beta) + l(xi, beta - hb)) / (hb * hb);
            let lxb = (l(xi + hx, beta + hb) - l(xi + hx, beta - hb) - l(xi - hx, beta + hb)
                + l(xi - hx, beta - hb))
                / (4.0 * hx * hb);
            let det = lxx * lbb - lxb * lxb;
            let num = [[-lbb / det, lxb / det], [lxb / det, -lxx / det]];
            for i in 0..2 {
                for j in 0..2 {
                    let rel = (cov[i][j] / num[i][j] - 1.0).abs();
                    assert!(
                        rel < 1e-5,
                        "xi {xi}: cov[{i}][{j}] {} vs {}",
                        cov[i][j],
                        num[i][j]
                    );
                }
            }
        }
        // ξ = 0 exactly takes the series' constant term.
        let y = [0.5, 1.0, 2.0, 3.5];
        let c0 = Gpd::new(0.0, 1.5).unwrap().covariance(&y);
        let c1 = Gpd::new(1e-9, 1.5).unwrap().covariance(&y);
        assert!((c0[0][0] / c1[0][0] - 1.0).abs() < 1e-7);
        assert!(
            Gpd::new(-0.6, 1.0)
                .unwrap()
                .covariance(&[0.1, 0.2])
                .iter()
                .flatten()
                .all(|v| v.is_nan())
        );
    }

    #[test]
    fn threshold_diagnostics_handle_few_exceedances() {
        let d = threshold_diagnostics(&[1.0, 2.0, 3.0, 4.0, 5.0], &[2.5, 3.5, 4.5, 5.0]);
        assert_eq!(d[0].n_above, 3);
        assert!((d[0].mean_excess - 1.5).abs() < 1e-15);
        assert!((d[0].mean_excess_se - (1.0f64 / 3.0).sqrt()).abs() < 1e-15);
        assert!(d[0].xi.is_finite());
        assert_eq!(d[1].n_above, 2);
        assert!(d[1].mean_excess_se.is_finite() && d[1].xi.is_nan());
        assert_eq!(d[2].n_above, 1);
        assert!(d[2].mean_excess_se.is_nan());
        assert_eq!(d[3].n_above, 0);
        assert!(d[3].mean_excess.is_nan());
    }

    #[test]
    fn gpd_closed_forms() {
        let g = Gpd::new(0.25, 4.0).unwrap();
        assert!((g.mean() - 4.0 / 0.75).abs() < 1e-12);
        assert!((g.variance() - 16.0 / (0.5625 * 0.5)).abs() < 1e-12);
        // Exponential limit.
        let e = Gpd::new(0.0, 2.0).unwrap();
        assert!((e.cdf(2.0) - (1.0 - (-1f64).exp())).abs() < 1e-15);
        assert!((e.quantile(0.5).unwrap() - 2.0 * 2f64.ln()).abs() < 1e-15);
        // Bounded support for xi < 0: x <= beta / |xi|.
        let b = Gpd::new(-0.5, 1.0).unwrap();
        assert_eq!(b.survival(2.0), 0.0);
        assert!((b.quantile(1.0).unwrap() - 2.0).abs() < 1e-15);
        assert_eq!(Gpd::new(1.5, 1.0).unwrap().mean(), f64::INFINITY);
        for p in [1e-12, 0.1, 0.5, 0.99, 1.0 - 1e-12] {
            let x = g.quantile(p).unwrap();
            assert!((g.cdf(x) - p).abs() < 1e-12 * p.max(1e-3), "p = {p}");
        }
        assert!(Gpd::new(0.1, 0.0).is_err());
    }

    #[test]
    fn fit_recovers_parameters() {
        for (xi, beta) in [(0.5, 1.0), (0.0, 3.0), (-0.3, 2.0), (1.2, 0.5)] {
            let truth = Gpd::new(xi, beta).unwrap();
            let y = truth.sample(&mut StreamRng::new(11, 0), 50_000);
            let fit = Gpd::fit(&y).unwrap();
            assert!((fit.xi() - xi).abs() < 0.03, "xi {xi}: {fit:?}");
            assert!(
                (fit.beta() / beta - 1.0).abs() < 0.04,
                "beta {beta}: {fit:?}"
            );
        }
    }

    #[test]
    fn fit_rejects_degenerate_input() {
        assert!(Gpd::fit(&[1.0, 2.0]).is_err());
        assert!(Gpd::fit(&[1.0, 1.0, 1.0]).is_err());
        assert!(Gpd::fit(&[1.0, -1.0, 2.0]).is_err());
    }

    #[test]
    fn pot_tail_is_exact_for_a_gpd_tail() {
        // A tail from known parts: VaR and TVaR from the closed forms.
        let tail = PotTail::new(10.0, 0.05, Gpd::new(0.25, 2.0).unwrap()).unwrap();
        // At p = 0.95 the VaR is the threshold.
        assert!((tail.var(0.95).unwrap() - 10.0).abs() < 1e-12);
        // TVaR at the threshold is u + mean excess = 10 + 2 / 0.75.
        assert!((tail.tvar(0.95).unwrap() - (10.0 + 2.0 / 0.75)).abs() < 1e-12);
        // P(X > VaR(p)) = 1 - p.
        for p in [0.96, 0.99, 0.9999] {
            let v = tail.var(p).unwrap();
            assert!((tail.survival(v) - (1.0 - p)).abs() < 1e-14);
        }
        assert!(tail.var(0.9).is_err());
    }

    fn close(a: f64, b: f64, rel: f64) -> bool {
        (a - b).abs() <= rel * b.abs().max(1e-300)
    }

    /// `∫_a^b x^k S(x) dx` by composite Gauss–Legendre on a log scale,
    /// split at the kink at the location.
    fn quad(g: &Gpd, k: i32, a: f64, b: f64) -> f64 {
        let u = g.location();
        if a < u && u < b {
            return quad_smooth(g, k, a, u) + quad_smooth(g, k, u, b);
        }
        quad_smooth(g, k, a, b)
    }

    fn quad_smooth(g: &Gpd, k: i32, a: f64, b: f64) -> f64 {
        // 5-point Gauss–Legendre nodes and weights on [-1, 1].
        const X: [f64; 5] = [
            0.0,
            -0.538_469_310_105_683_1,
            0.538_469_310_105_683_1,
            -0.906_179_845_938_664,
            0.906_179_845_938_664,
        ];
        const W: [f64; 5] = [
            0.568_888_888_888_888_9,
            0.478_628_670_499_366_5,
            0.478_628_670_499_366_5,
            0.236_926_885_056_189_1,
            0.236_926_885_056_189_1,
        ];
        let n = 4000;
        let (la, lb) = (a.ln(), b.ln());
        let h = (lb - la) / f64::from(n);
        let mut sum = 0.0;
        for i in 0..n {
            let mid = la + (f64::from(i) + 0.5) * h;
            for (x, w) in X.iter().zip(W) {
                let v = (mid + 0.5 * h * x).exp();
                sum += w * 0.5 * h * v * v.powi(k) * g.survival(v);
            }
        }
        sum
    }

    #[test]
    fn riegel_matches_its_definition() {
        let g = Gpd::riegel(1000.0, 2.0, 1.5).unwrap();
        assert!(close(g.xi(), 1.0 / 1.5, 1e-15));
        assert!(close(g.beta(), 500.0, 1e-15));
        assert_eq!(g.location(), 1000.0);
        for x in [1000.0, 1500.0, 1e4, 1e7] {
            let want = (1.0f64 + (2.0 / 1.5) * (x / 1000.0 - 1.0)).powf(-1.5);
            assert!(close(g.survival(x), want, 1e-14));
        }
        assert_eq!(g.survival(999.0), 1.0);
        assert!(close(g.cdf(g.quantile(0.9).unwrap()), 0.9, 1e-14));
        assert!(close(g.mean(), 1000.0 + 500.0 / (1.0 - 1.0 / 1.5), 1e-15));
        // Equal alphas give the Pareto.
        let p = crate::Pareto::new(1000.0, 2.5).unwrap();
        let r = Gpd::riegel(1000.0, 2.5, 2.5).unwrap();
        for (l, a) in [(4000.0f64, 1000.0), (1e5, 5e4), (f64::INFINITY, 2000.0)] {
            assert!(close(r.layer(l, a), p.layer(l, a), 1e-13));
            assert!(close(
                r.layer_second_moment(l.min(1e9), a),
                p.layer_second_moment(l.min(1e9), a),
                1e-12
            ));
        }
        assert!(Gpd::riegel(0.0, 1.0, 1.0).is_err());
        assert!(Gpd::riegel(1.0, 0.0, 1.0).is_err());
        assert!(Gpd::riegel(1.0, 1.0, -1.0).is_err());
        assert!(PotTail::new(0.0, 0.1, r).is_err());
    }

    #[test]
    fn layer_moments_match_quadrature() {
        for (xi, beta, u) in [
            (0.0, 100.0, 0.0),
            (1e-9, 100.0, 0.0),
            (0.1, 100.0, 50.0),
            (-0.2, 100.0, 0.0),
            (-0.6, 100.0, 10.0),
            (0.25, 100.0, 0.0),
            (0.5, 100.0, 0.0),
            (0.8, 100.0, 0.0),
            (1.0, 100.0, 0.0),
            (1.7, 100.0, 20.0),
        ] {
            let g = Gpd::new(xi, beta).unwrap().shifted(u).unwrap();
            for (l, a) in [
                (1.0f64, 30.0f64),
                (10.0, 30.0),
                (200.0, 30.0),
                (500.0, 100.0),
                (2e4, 1e3),
            ] {
                let b = (a + l).min(u + g.excess_end());
                if a >= b {
                    assert_eq!(g.layer(l, a), 0.0);
                    continue;
                }
                let m1 = quad(&g, 0, a, b);
                let m2 = 2.0 * (quad(&g, 1, a, b) - a * m1);
                assert!(close(g.layer(l, a), m1, 1e-12), "{xi} {l} xs {a}");
                assert!(
                    close(g.layer_second_moment(l, a), m2, 1e-11),
                    "{xi} {l} xs {a}: {} {m2}",
                    g.layer_second_moment(l, a)
                );
            }
        }
    }

    #[test]
    fn partial_moments_are_continuous_across_branches() {
        // Series below r = 0.05, rational form for |xi| < 1/4, exprel form above.
        for xi in [-0.3, -0.25, -0.2, 0.0, 0.2, 0.25, 0.3, 2.0] {
            let below =
                gpd_partial_moments(xi, 1.0, 0.05 / f64::max(1.0, f64::abs(xi)) * (1.0 - 1e-9));
            let above =
                gpd_partial_moments(xi, 1.0, 0.05 / f64::max(1.0, f64::abs(xi)) * (1.0 + 1e-9));
            assert!(close(below.1, above.1, 1e-8), "{xi} {below:?} {above:?}");
        }
        for c in [0.1, 1.0, 3.0] {
            let lo = gpd_partial_moments(0.25 * (1.0 - 1e-12), 1.0, c);
            let hi = gpd_partial_moments(0.25, 1.0, c);
            assert!(close(lo.1, hi.1, 1e-11), "{c}");
        }
        // Exponential: ∫_0^c w e^-w dw = 1 − e^-c (1 + c).
        let (k0, k1) = gpd_partial_moments(0.0, 1.0, 2.0);
        assert!(close(k0, 1.0 - (-2.0f64).exp(), 1e-15));
        assert!(close(k1, 1.0 - 3.0 * (-2.0f64).exp(), 1e-15));
    }

    #[test]
    fn severity_identities() {
        for g in [
            Gpd::riegel(1000.0, 1.2, 2.5).unwrap(),
            Gpd::new(-0.3, 50.0).unwrap(),
            Gpd::new(0.0, 50.0).unwrap().shifted(10.0).unwrap(),
        ] {
            for d in [5.0, 100.0, 1500.0, 1e4] {
                assert!(
                    close(g.lev(d) + g.stop_loss(d), g.mean(), 1e-12),
                    "{g:?} {d}"
                );
            }
            let m2 = g.layer_second_moment(f64::INFINITY, 0.0);
            let loc = g.location();
            let raw2 = g.variance() + g.mean() * g.mean();
            assert!(close(m2, raw2, 1e-12), "{g:?} {m2} {raw2} {loc}");
        }
        let heavy = Gpd::riegel(1.0, 1.0, 0.9).unwrap();
        assert_eq!(heavy.stop_loss(10.0), f64::INFINITY);
        assert!(heavy.layer(10.0, 10.0).is_finite());
    }

    /// A bounded generalised Pareto (`xi < 0`) from a retention inside its
    /// support: the excess above it is again a generalised Pareto, so the
    /// expected excess is `S(r) (beta + xi r) / (1 - xi)`. The width left
    /// to the end of the support, `-beta / xi - r`, and the end of the
    /// excess's own support, `-(beta + xi r) / xi`, are equal but round
    /// apart, and the logarithm of the last probability was then taken
    /// of zero or of a negative number (NaN on one platform at the median
    /// of `xi = -0.7`, found by the kappa distribution's tests, #1338).
    #[test]
    fn a_bounded_gpd_from_any_retention_has_an_expected_excess() {
        let mut worst: f64 = 0.0;
        for xi in [-0.7, -0.3, -1.0 / 3.0, -0.1, -1.0, -2.5, -1e-3] {
            for beta in [1.0, 0.37, 1234.5] {
                let g = Gpd::new(xi, beta).unwrap();
                let end = -beta / xi;
                for i in 1..4000 {
                    let r = end * f64::from(i) / 4000.0;
                    for r in [r, r.next_up(), r.next_down()] {
                        let want = g.survival(r) * (beta + xi * r) / (1.0 - xi);
                        let got = g.stop_loss(r);
                        assert!(got.is_finite(), "{xi} {beta} {r}: {got}");
                        let err = (got - want).abs() / want.max(f64::MIN_POSITIVE);
                        worst = worst.max(err);
                        assert!(err < 1e-12, "{xi} {beta} {r}: {got} {want}");
                        // The limited value (right before the fix too)
                        // and the expected excess sum to the mean, and a
                        // layer that reaches the end is the unlimited one.
                        assert!((g.lev(r) + got - g.mean()).abs() < 1e-13 * g.mean());
                        assert_eq!(g.layer(2.0 * end, r).to_bits(), got.to_bits());
                        let second = g.layer_second_moment(f64::INFINITY, r);
                        assert!(second.is_finite() && second >= 0.0, "{xi} {beta} {r}");
                    }
                }
            }
        }
        assert!(worst < 1e-12, "{worst}");
    }
}

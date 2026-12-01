//! The systematic factor behind a [`Panel`]'s defaults
//! (`docs/design/reinsurer-default.md`, decision (g) and "Tail
//! dependence"): Vasicek's Gaussian factor, which has no tail dependence,
//! or a Student t or Clayton factor, which put more of the defaults in the
//! very worst years (wrong-way risk in the tail) without changing how often
//! each reinsurer defaults.

use prospicio_core::StreamRng;
use prospicio_math::special::{norm_cdf, norm_quantile, student_t_cdf, student_t_quantile};
use prospicio_prob::{Distribution, Gamma};

use super::panel::BELOW_ONE;
use super::*;

/// Above this many degrees of freedom a t factor's quantiles are the
/// normal's: `student_t_cdf` drifts there (about 1e-3 relative at 1e12),
/// while the t and the normal differ by less than 1e-6 relative out to 8
/// standard deviations.
const NU_NORMAL: f64 = 1e10;

/// Below this probability (or above 1 less it) a t quantile is found by
/// bisection on the lower tail of `student_t_cdf`, which keeps its relative
/// accuracy there, instead of by `student_t_quantile`, which reflects
/// through `1 - p`.
const T_TAIL: f64 = 1e-6;

/// `ln` of the largest `|t|` whose square stays finite in
/// `student_t_cdf`: about 1.3e154.
const LN_T_MAX: f64 = 354.0;

/// The fewest degrees of freedom a t factor takes. At 0.25 the tails are
/// already four times heavier than the Cauchy's (1 degree of freedom, no
/// mean), and every quantile the panel takes, down to `2^-53` from either
/// end of (0, 1), is below about 1e65 in size, so its square stays well
/// within `f64` and keeps its relative accuracy; the mixing variable's
/// Gamma shapes stay at least 1/8. Far below it (1e-12) the quantiles
/// leave `f64`'s range and the later periods' mixing variable underflows,
/// and a reinsurer with `p = 0.01` defaulted in a quarter of the years.
const MIN_STUDENT_T_DF: f64 = 0.25;

/// The systematic factor that makes a [`Panel`]'s reinsurers default
/// together, and together with the worst years (`reinsurer-default.md`,
/// decision (g)).
///
/// Every factor keeps each reinsurer's one-year probability of default `p`
/// and ranks the years by their driver (the gross loss, or
/// [`Panel::driver`]), so that a year's rank `U` (near 1 in the worst
/// years) sets how likely the reinsurers are to default in it. They differ
/// in the tail. Under every factor a reinsurer with `rho > 0` is more
/// likely to default the worse the year, and certain to in the limit; but
/// the Gaussian factor has no tail dependence (the chance that a reinsurer
/// is among its own worst `q` given that the year is among the worst `q`
/// tends to 0 with `q`), so at realistic probabilities of default (0.05%
/// to 1%) and `rho < 1` its defaults in the 1-in-100 or 1-in-200 years,
/// and its joint defaults of several reinsurers, are far rarer than under
/// the t and Clayton factors, which have upper tail dependence.
///
/// - [`Gaussian`](Self::Gaussian), the default: Vasicek's one-factor model,
///   with each reinsurer's [`correlation`](Reinsurer::correlation) its
///   loading `rho`; `rho = 0` is independent default.
/// - [`StudentT`](Self::StudentT) (by [`student_t`](Self::student_t)):
///   the same model with the factor and the reinsurers' own terms divided
///   by one chi-square mixing variable a year, a Student t copula with `df`
///   degrees of freedom between the year's rank and each reinsurer with
///   `rho > 0`, at correlation `sqrt(rho)` with the rank and `sqrt(rho_r
///   rho_s)` between reinsurers `r` and `s`. Its upper tail dependence with
///   the rank is `2 t_{df+1}(-sqrt((df + 1)(1 - sqrt(rho)) / (1 +
///   sqrt(rho))))`. A reinsurer with `rho = 0` defaults independently, as
///   under the Gaussian factor.
/// - [`Clayton`](Self::Clayton) (by [`clayton`](Self::clayton)): a Clayton
///   copula with parameter `theta` between `1 - U` and every reinsurer on
///   the panel, so that defaults cluster in the worst years with upper tail
///   dependence `2^(-1/theta)` (Kendall's tau `theta / (theta + 2)`).
///   `theta` is the panel's one dependence parameter: the reinsurers'
///   [`correlation`](Reinsurer::correlation)s are not used, and no
///   reinsurer defaults independently of the others.
///
/// The [`Panel`] documents the random numbers each factor draws.
///
/// ```
/// use prospicio_aggregate::DefaultFactor;
///
/// let t = DefaultFactor::student_t(4.0).unwrap();
/// assert!(matches!(t, DefaultFactor::StudentT { df, .. } if df == 4.0));
/// assert!(DefaultFactor::student_t(0.0).is_err());
/// assert!(DefaultFactor::student_t(0.24).is_err());
/// assert!(DefaultFactor::clayton(f64::INFINITY).is_err());
/// assert_eq!(DefaultFactor::default(), DefaultFactor::Gaussian);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[non_exhaustive]
pub enum DefaultFactor {
    /// Vasicek's one-factor Gaussian model, without tail dependence.
    #[default]
    Gaussian,
    /// A Student t factor with `df` degrees of freedom: build it with
    /// [`DefaultFactor::student_t`].
    #[non_exhaustive]
    StudentT {
        /// Degrees of freedom, finite and at least 0.25; the smaller, the
        /// stronger the tail dependence.
        df: f64,
    },
    /// A Clayton copula with parameter `theta` across the whole panel:
    /// build it with [`DefaultFactor::clayton`].
    #[non_exhaustive]
    Clayton {
        /// The Clayton parameter, finite and at least `f64::MIN_POSITIVE`;
        /// the larger, the stronger the dependence.
        theta: f64,
    },
}

impl DefaultFactor {
    /// A Student t factor with `df` degrees of freedom: fails unless `df`
    /// is finite and at least 0.25 (tails four times heavier than the
    /// Cauchy's; below it the t quantiles and the mixing variable leave
    /// `f64`'s range and the reinsurers stop keeping their probabilities
    /// of default).
    ///
    /// Under it each reinsurer's [`correlation`](Reinsurer::correlation)
    /// `rho` is its loading on the factor, as under the Gaussian factor;
    /// `rho = 0` is independent default. A small `df` (3 to 10) gives
    /// strong tail dependence, and as `df` grows the factor tends to the
    /// Gaussian. Above `1e10` degrees of freedom the t quantiles are taken
    /// as the normal's (they differ by less than the t distribution
    /// function's own rounding there), while the mixing variable is still
    /// drawn.
    pub fn student_t(df: f64) -> Result<Self> {
        let f = Self::StudentT { df };
        f.check()?;
        Ok(f)
    }

    /// A Clayton factor with parameter `theta`: fails unless `theta` is
    /// finite and at least `f64::MIN_POSITIVE` (about 2.2e-308).
    ///
    /// `theta` governs every reinsurer on the panel, and the reinsurers'
    /// [`correlation`](Reinsurer::correlation)s are not used: a panel
    /// whose reinsurers carry correlations draws the same defaults under a
    /// Clayton factor as one whose reinsurers carry none. Kendall's tau
    /// between the year's rank and a reinsurer's default variable is `theta
    /// / (theta + 2)`, and the upper tail dependence `2^(-1/theta)`.
    pub fn clayton(theta: f64) -> Result<Self> {
        let f = Self::Clayton { theta };
        f.check()?;
        Ok(f)
    }

    /// Checks the factor's parameter.
    pub(crate) fn check(&self) -> Result<()> {
        match *self {
            Self::Gaussian => Ok(()),
            Self::StudentT { df } if !(df.is_finite() && df >= MIN_STUDENT_T_DF) => {
                Err(invalid("df", df, "must be finite and at least 0.25"))
            }
            Self::Clayton { theta } if !(theta.is_finite() && theta >= f64::MIN_POSITIVE) => {
                Err(invalid(
                    "theta",
                    theta,
                    "must be finite and at least f64::MIN_POSITIVE",
                ))
            }
            _ => Ok(()),
        }
    }

    /// The provenance parameter `default_factor`.
    pub(crate) fn describe(&self) -> String {
        match *self {
            Self::Gaussian => "Gaussian".into(),
            Self::StudentT { df } => format!("Student t, {df} degrees of freedom"),
            Self::Clayton { theta } => format!("Clayton, theta {theta}"),
        }
    }
}

/// A Gamma(`shape`, 1) draw in logs, kept finite where the draw itself
/// would underflow to 0: below shape 1, Marsaglia and Tsang's boost, a draw
/// `G` at `shape + 1` times `V^(1/shape)` with `V` uniform, comes back as
/// `(ln G, V)`, so that the caller scales `ln V` itself (and a Clayton
/// factor can compare `V` with a probability exactly).
#[derive(Debug)]
pub(super) struct LnGamma {
    boost: bool,
    /// Gamma(`shape`, 1), or Gamma(`shape + 1`, 1) below shape 1.
    gamma: Gamma,
}

impl LnGamma {
    fn new(shape: f64) -> Result<Self> {
        let boost = shape < 1.0;
        Ok(Self {
            boost,
            gamma: Gamma::new(if boost { shape + 1.0 } else { shape }, 1.0)?,
        })
    }

    /// `(ln G, V)`, `V` 1 at shape 1 and above: the gamma variate's
    /// uniforms, then below shape 1 one more uniform. `ln G` is kept
    /// finite, so a sum with an infinite term is never NaN.
    fn draw(&self, rng: &mut StreamRng) -> (f64, f64) {
        let g = self.gamma.sample_one(rng).ln().max(-f64::MAX);
        let v = if self.boost { rng.next_open01() } else { 1.0 };
        (g, v)
    }
}

/// A non-Gaussian factor's constants for a panel, computed once before the
/// years.
#[derive(Debug)]
pub(super) enum Tail {
    StudentT {
        nu: f64,
        sqrt_nu: f64,
        ln_nu: f64,
        /// The mixing variable given the year's rank: shape `(nu + 1) / 2`.
        ranked: LnGamma,
        /// The mixing variable in a payout's later periods: shape `nu / 2`.
        free: LnGamma,
        /// Each reinsurer's probability of default.
        p: Vec<f64>,
        /// Each reinsurer's t quantile `t_nu^{-1}(p)`, kept within
        /// `±f64::MAX`.
        q: Vec<f64>,
        /// `sqrt(rho)` and `sqrt(1 - rho)` by reinsurer.
        sqrt_rho: Vec<f64>,
        sqrt_rest: Vec<f64>,
    },
    Clayton {
        theta: f64,
        /// The frailty given the year's rank, before its scale `s^theta`:
        /// shape `1 / theta + 1`.
        ranked: LnGamma,
        /// The frailty in a payout's later periods: shape `1 / theta`.
        free: LnGamma,
        /// Each reinsurer's probability of default.
        p: Vec<f64>,
        /// `ln(1 - p^theta)` by reinsurer.
        ln_rest: Vec<f64>,
    },
}

/// One year's (or settlement period's) draw of a non-Gaussian factor, from
/// which each reinsurer's probability of default follows.
#[derive(Debug, Clone, Copy)]
pub(super) enum TailDraw {
    /// Given the year's rank: `sqrt(2 G)`, `1 / h` and `y_0 / h`, with `h =
    /// sqrt(nu + y_0^2)` (so that `sqrt(W) = sqrt(2 G) / h`).
    TRanked { scale: f64, inv_h: f64, y_h: f64 },
    /// A payout's later period: `sqrt(W)` and the Gaussian factor `z`.
    TFree { sqrt_w: f64, z: f64 },
    /// The frailty `exp(ln_g) v^theta`: given the year's rank `ln G` and
    /// `s`; in a payout's later periods `ln Lambda` and 1, or below shape 1
    /// the boost's `ln G` and `V`. `v` is kept as it is, not in logs, so
    /// that its ratio to a probability of default near it keeps its sign
    /// ([`ln_ratio`]).
    Clayton { ln_g: f64, v: f64 },
}

impl Tail {
    /// The constants for `factor` and `reinsurers`; `None` for the Gaussian
    /// factor.
    pub(super) fn new(factor: DefaultFactor, reinsurers: &[Reinsurer]) -> Result<Option<Self>> {
        factor.check()?;
        let p: Vec<f64> = reinsurers.iter().map(|r| r.probability).collect();
        Ok(match factor {
            DefaultFactor::Gaussian => None,
            DefaultFactor::StudentT { df: nu } => Some(Self::StudentT {
                nu,
                sqrt_nu: nu.sqrt(),
                ln_nu: nu.ln(),
                ranked: LnGamma::new(0.5 * (nu + 1.0))?,
                free: LnGamma::new(0.5 * nu)?,
                q: p.iter()
                    .map(|&p| t_quantile(p, nu).clamp(-f64::MAX, f64::MAX))
                    .collect(),
                p,
                sqrt_rho: reinsurers.iter().map(|r| r.correlation.sqrt()).collect(),
                sqrt_rest: reinsurers
                    .iter()
                    .map(|r| (1.0 - r.correlation).sqrt())
                    .collect(),
            }),
            DefaultFactor::Clayton { theta } => Some(Self::Clayton {
                theta,
                ranked: LnGamma::new(1.0 / theta + 1.0)?,
                free: LnGamma::new(1.0 / theta)?,
                ln_rest: p.iter().map(|&p| ln_one_less_power(p, theta)).collect(),
                p,
            }),
        })
    }

    /// The factor given a year's rank `u` (below 1): the mixing variable's
    /// uniforms.
    pub(super) fn ranked(&self, rng: &mut StreamRng, u: f64) -> TailDraw {
        // `1 - U`, kept below 1 so that the t quantile stays finite.
        let s = (1.0 - u).min(BELOW_ONE);
        match self {
            Self::StudentT {
                nu,
                sqrt_nu,
                ranked,
                ..
            } => {
                // `y_0 = -t^{-1}(U) = t^{-1}(1 - U)`, low in the worst years.
                let y0 = t_quantile(s, *nu).clamp(-f64::MAX, f64::MAX);
                // `hypot` keeps `sqrt(nu + y_0^2)` finite for any finite
                // `y_0`, so `y_0 / h` is in [-1, 1]: the product `sqrt(W)
                // y_0` stays finite even when `y_0^2` would overflow.
                let h = sqrt_nu.hypot(y0);
                // `G` Gamma((nu + 1) / 2, 1), its shape at least 1/2.
                let (g, v) = ranked.draw(rng);
                let ln_g = g + v.ln() / (0.5 * (nu + 1.0));
                TailDraw::TRanked {
                    scale: (0.5 * (std::f64::consts::LN_2 + ln_g)).exp(),
                    inv_h: 1.0 / h,
                    y_h: y0 / h,
                }
            }
            Self::Clayton { ranked, .. } => {
                // Shape `1 / theta + 1` is at least 1: no boost.
                let (ln_g, _) = ranked.draw(rng);
                TailDraw::Clayton { ln_g, v: s }
            }
        }
    }

    /// The factor in a payout's later periods, independent of the year's
    /// rank: under a t factor a uniform for the normal factor and then the
    /// mixing variable's uniforms, under a Clayton factor the frailty's.
    pub(super) fn free(&self, rng: &mut StreamRng) -> TailDraw {
        match self {
            Self::StudentT {
                nu, ln_nu, free, ..
            } => {
                let z = -norm_quantile(rng.next_open01().min(BELOW_ONE));
                // `W = 2 Lambda / nu`, `Lambda` Gamma(nu / 2, 1); a `ln V /
                // (nu / 2)` of `-inf` gives `sqrt(W) = 0`, not NaN.
                let (g, v) = free.draw(rng);
                let ln_w = std::f64::consts::LN_2 + g + v.ln() / (0.5 * nu) - ln_nu;
                TailDraw::TFree {
                    sqrt_w: (0.5 * ln_w).exp(),
                    z,
                }
            }
            Self::Clayton { free, .. } => {
                // Below shape 1 (`theta > 1`) `Lambda = G V^theta`, the
                // same form as given the rank with `V` for `s`.
                let (ln_g, v) = free.draw(rng);
                TailDraw::Clayton { ln_g, v }
            }
        }
    }

    /// Reinsurer `r`'s probability of default given the draw `d`: exactly
    /// `p` when `p` is 0 or 1 (and under a t factor when its correlation is
    /// 0), and never NaN.
    pub(super) fn given(&self, r: usize, d: &TailDraw) -> f64 {
        match (self, *d) {
            (
                Self::StudentT {
                    p,
                    q,
                    sqrt_rho,
                    sqrt_rest,
                    ..
                },
                d,
            ) => {
                let p = p[r];
                if p == 0.0 || p == 1.0 || sqrt_rho[r] == 0.0 {
                    return p;
                }
                let x = match d {
                    // `sqrt(W) (q - sqrt(rho) y_0)`, with `sqrt(W) =
                    // scale / h`: `q / h` may overflow to an infinity, but
                    // `y_0 / h` is finite, so there is no `inf - inf`.
                    TailDraw::TRanked { scale, inv_h, y_h } => {
                        scale * (q[r] * inv_h - sqrt_rho[r] * y_h)
                    }
                    TailDraw::TFree { sqrt_w, z } => sqrt_w * q[r] - sqrt_rho[r] * z,
                    TailDraw::Clayton { .. } => unreachable!("a t factor draws t factors"),
                };
                norm_cdf(x / sqrt_rest[r])
            }
            (
                Self::Clayton {
                    theta, p, ln_rest, ..
                },
                TailDraw::Clayton { ln_g, v },
            ) => {
                let p = p[r];
                if p == 0.0 || p == 1.0 {
                    return p;
                }
                // `exp(-Lambda (p^{-theta} - 1))` with `Lambda = e^{ln_g}
                // v^theta`, the exponent in logs: `ln_g + theta ln(v / p) +
                // ln(1 - p^theta)`, whose only term that can be infinite is
                // the middle one, so it is never NaN; an infinite exponent
                // gives 0 and a vanishing one 1. `ln(v / p)` keeps the sign
                // of `v - p` however close they are, so that at a huge
                // `theta` a `v` just below `p` defaults surely and one just
                // above never does.
                (-(ln_g + theta * ln_ratio(v, p) + ln_rest[r]).exp()).exp()
            }
            (Self::Clayton { .. }, _) => unreachable!("a Clayton factor draws frailties"),
        }
    }
}

/// `ln(v / p)` for positive `v` and `p`, with the sign of `v - p` even
/// when they are a rounding apart: within a factor 2 of each other `v - p`
/// is exact (Sterbenz's lemma) and the log comes from `ln_1p`, where the
/// difference `ln v - ln p` could round both logs to the same number and
/// give 0; beyond a factor 2 the logs differ by at least `ln 2` and their
/// difference keeps its sign.
fn ln_ratio(v: f64, p: f64) -> f64 {
    if 0.5 * p <= v && v <= 2.0 * p {
        ((v - p) / p).ln_1p()
    } else {
        v.ln() - p.ln()
    }
}

/// `ln(1 - p^theta)` for `p` in (0, 1), finite for any `theta` the factor
/// accepts: from `expm1`, and when `theta ln p` is tiny as `ln(theta) +
/// ln(-ln p) + ln(expm1(x) / x)`, so that an `x = theta ln p` that
/// underflows to 0 does not give `-inf`. 0 for `p` of 0 or 1, which never
/// use it.
fn ln_one_less_power(p: f64, theta: f64) -> f64 {
    if p <= 0.0 || p >= 1.0 {
        return 0.0;
    }
    let ln_p = p.ln();
    let x = theta * ln_p;
    if x < -1e-3 {
        (-x.exp_m1()).ln()
    } else {
        let ratio = if x == 0.0 { 1.0 } else { x.exp_m1() / x };
        theta.ln() + (-ln_p).ln() + ratio.ln()
    }
}

/// The t quantile `t_nu^{-1}(p)` for `p` in [0, 1]: the normal's above
/// [`NU_NORMAL`] degrees of freedom, bisection on the lower tail within
/// [`T_TAIL`] of either end, and `student_t_quantile` between; `-inf` (or
/// `inf`) when it is beyond about `±1.3e154`.
pub(super) fn t_quantile(p: f64, nu: f64) -> f64 {
    if nu > NU_NORMAL {
        return norm_quantile(p);
    }
    if p < T_TAIL {
        lower_t_quantile(p, nu)
    } else if p > 1.0 - T_TAIL {
        // `1 - p` is exact for `p` above 1/2.
        -lower_t_quantile(1.0 - p, nu)
    } else {
        student_t_quantile(p, nu)
    }
}

/// The t quantile for `p` below [`T_TAIL`], by bisection in `ln|x|` on
/// `student_t_cdf(-|x|) = p`, which keeps its relative accuracy in the
/// lower tail; `-inf` beyond `exp(LN_T_MAX)`.
fn lower_t_quantile(p: f64, nu: f64) -> f64 {
    if p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    // `F(-e^eta)` falls in `eta`; `F(-1)` is above 0.15 > T_TAIL.
    let f = |eta: f64| student_t_cdf(-eta.exp(), nu);
    let (mut lo, mut hi) = (0.0f64, LN_T_MAX);
    if f(hi) > p {
        return f64::NEG_INFINITY;
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            break;
        }
        if f(mid) > p {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    -(0.5 * (lo + hi)).exp()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{EventSet, Layer, Panel, Payout, Setoff, Tower};
    use prospicio_math::special::student_t_cdf;
    use prospicio_prob::{KeyValue, PredictiveDistribution};

    fn tower() -> Tower {
        Tower::new(vec![
            Layer::xol("a", 10.0, 10.0).unwrap(),
            Layer::xol("b", 20.0, 20.0).unwrap(),
        ])
        .unwrap()
    }

    /// Annual losses from 0 to 60, many of them 0 (tied).
    fn losses(n: usize) -> Vec<f64> {
        (0..n)
            .map(|i| {
                if i % 3 == 0 {
                    0.0
                } else {
                    (i * 37 % 61) as f64
                }
            })
            .collect()
    }

    fn panel(p: f64, rho: f64) -> Panel {
        Panel::new(vec![
            Reinsurer::new("X", p, 0.3)
                .unwrap()
                .collateral(2.0)
                .unwrap()
                .correlation(rho)
                .unwrap(),
            Reinsurer::new("Y", 0.5 * p, 0.5).unwrap(),
            Reinsurer::new("Z", 1.0, 0.1)
                .unwrap()
                .correlation(0.6)
                .unwrap(),
        ])
        .unwrap()
        .line("X", "a", 0.6)
        .unwrap()
        .line("Y", "a", 0.4)
        .unwrap()
        .line("X", "b", 0.5)
        .unwrap()
        .line("Z", "b", 0.5)
        .unwrap()
    }

    fn term(n: usize, n_years: usize) -> PredictiveDistribution {
        let years: Vec<EventSet> = (0..n_years)
            .map(|t| {
                let l = losses(n + 7 * t);
                EventSet::from_years(l[7 * t..].iter().map(|&x| vec![x]).collect(), t as u64)
                    .unwrap()
            })
            .collect();
        tower().apply_term(&years).unwrap()
    }

    fn payout() -> Payout {
        Payout::new(vec![0.5, 0.3, 0.2])
            .unwrap()
            .layer("b", vec![0.1, 0.2, 0.3, 0.4])
            .unwrap()
    }

    fn bits(pd: &PredictiveDistribution) -> Vec<u64> {
        pd.draw_matrix().iter().map(|x| x.to_bits()).collect()
    }

    /// Every method's result: one-year, by reinsurer, over a term and over
    /// a payout.
    fn every(p: &Panel, seed: u64) -> Vec<PredictiveDistribution> {
        let years = tower().apply_annual(&losses(300)).unwrap();
        let paths = term(120, 3);
        vec![
            p.apply(&years, seed).unwrap(),
            p.by_reinsurer(&years, seed).unwrap(),
            p.apply_term(&paths, 3, seed).unwrap(),
            p.by_reinsurer_term(&paths, 3, seed).unwrap(),
            p.apply_payout(&years, &payout(), seed).unwrap(),
            p.by_reinsurer_payout(&years, &payout(), seed).unwrap(),
        ]
    }

    fn t(df: f64) -> DefaultFactor {
        DefaultFactor::student_t(df).unwrap()
    }

    fn clayton(theta: f64) -> DefaultFactor {
        DefaultFactor::clayton(theta).unwrap()
    }

    #[test]
    fn the_gaussian_factor_draws_as_no_factor_bit_for_bit() {
        let plain = panel(0.2, 0.4);
        assert_eq!(plain.factor_model(), DefaultFactor::Gaussian);
        let gaussian = plain.clone().factor(DefaultFactor::Gaussian).unwrap();
        assert_eq!(gaussian, plain);
        for (a, b) in every(&plain, 5).iter().zip(every(&gaussian, 5)) {
            assert_eq!(bits(a), bits(&b));
            assert_eq!(a.provenance(), b.provenance());
            assert!(!format!("{:?}", a.provenance()).contains("default_factor"));
        }
    }

    #[test]
    fn tail_factors_change_the_draws_and_say_so() {
        let plain = every(&panel(0.2, 0.4), 5);
        for (factor, text) in [
            (t(4.0), "Student t, 4 degrees of freedom"),
            (clayton(2.5), "Clayton, theta 2.5"),
        ] {
            let tailed = every(&panel(0.2, 0.4).factor(factor).unwrap(), 5);
            for (a, b) in plain.iter().zip(&tailed) {
                assert_ne!(bits(a), bits(b));
                let p = format!("{:?}", b.provenance());
                assert!(p.contains("default_factor") && p.contains(text), "{p}");
                // The components are the Gaussian's: only the draws move.
                assert_eq!(a.components(), b.components());
            }
        }
    }

    #[test]
    fn bad_factors_are_refused() {
        for bad in [
            0.0,
            -1.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            1e-310,
        ] {
            assert!(DefaultFactor::student_t(bad).is_err(), "{bad}");
            assert!(DefaultFactor::clayton(bad).is_err(), "{bad}");
            // A factor built in the crate without its constructor is
            // refused by the panel too.
            for f in [
                DefaultFactor::StudentT { df: bad },
                DefaultFactor::Clayton { theta: bad },
            ] {
                assert!(panel(0.1, 0.2).factor(f).is_err(), "{f:?}");
                assert!(Tail::new(f, &[]).is_err());
            }
        }
        // Below 0.25 degrees of freedom the t quantiles leave f64's range.
        for bad in [0.24, 0.25_f64.next_down(), 1e-3, 1e-12, f64::MIN_POSITIVE] {
            assert!(DefaultFactor::student_t(bad).is_err(), "{bad}");
            assert!(
                panel(0.1, 0.2)
                    .factor(DefaultFactor::StudentT { df: bad })
                    .is_err()
            );
            assert!(Tail::new(DefaultFactor::StudentT { df: bad }, &[]).is_err());
        }
        for good in [0.25, 0.5, 3.0, 1e8, f64::MAX] {
            assert!(DefaultFactor::student_t(good).is_ok(), "{good}");
        }
        for good in [f64::MIN_POSITIVE, 1e-8, 0.5, 3.0, 1e8, f64::MAX] {
            assert!(DefaultFactor::clayton(good).is_ok(), "{good}");
        }
    }

    #[test]
    fn extreme_factors_never_give_nan() {
        let factors = [
            t(0.25),
            t(0.5),
            t(3.0),
            t(1e6),
            t(1e8),
            t(1e9),
            t(1e10),
            t(1e12),
            t(f64::MAX),
            clayton(f64::MIN_POSITIVE),
            clayton(1e-8),
            clayton(1e-6),
            clayton(1.0),
            clayton(200.0),
            clayton(f64::MAX),
        ];
        let ps = [0.0, 1e-300, 1e-20, 1e-6, 0.01, 0.5, 1.0 - 1e-12, 1.0];
        let rhos = [0.0, 1e-12, 0.3, 0.999_999];
        let reinsurers: Vec<Reinsurer> = ps
            .iter()
            .flat_map(|&p| {
                rhos.iter().enumerate().map(move |(k, &rho)| {
                    Reinsurer::new(&format!("{p} {k}"), p, 0.5)
                        .unwrap()
                        .correlation(rho)
                        .unwrap()
                })
            })
            .collect();
        let us = [1e-300, 1e-17, 1e-9, 0.5, 1.0 - 1e-9, BELOW_ONE];
        let years = tower().apply_annual(&losses(300)).unwrap();
        for f in factors {
            let tail = Tail::new(f, &reinsurers).unwrap().unwrap();
            let mut rng = StreamRng::new(1, 2);
            for _ in 0..40 {
                let mut draws: Vec<TailDraw> =
                    us.iter().map(|&u| tail.ranked(&mut rng, u)).collect();
                draws.push(tail.free(&mut rng));
                draws.push(tail.free(&mut rng));
                for d in &draws {
                    for (r, re) in reinsurers.iter().enumerate() {
                        let p = tail.given(r, d);
                        assert!((0.0..=1.0).contains(&p), "{f:?} {re:?} {d:?}: {p}");
                        if re.probability == 0.0 || re.probability == 1.0 {
                            assert_eq!(p, re.probability);
                        }
                    }
                }
            }
            // Through a panel: every amount finite and the credit loss
            // non-negative.
            let tailed = panel(0.3, 0.5).factor(f).unwrap();
            for pd in every(&tailed, 9) {
                assert!(pd.draw_matrix().iter().all(|x| x.is_finite()), "{f:?}");
            }
            let after = tailed.apply(&years, 9).unwrap();
            for l in ["a", "b"] {
                let key = vec![KeyValue::from("credit_loss"), KeyValue::from(l)];
                let credit =
                    prospicio_prob::Empirical::draws(&after.marginal(&key).unwrap()).to_vec();
                assert!(credit.iter().all(|&c| c >= 0.0), "{f:?}");
            }
        }
    }

    /// The mean of `given` over `n` draws of `draw`, and its standard error.
    fn mean_given(
        tail: &Tail,
        r: usize,
        n: usize,
        mut draw: impl FnMut(&mut StreamRng) -> TailDraw,
    ) -> (f64, f64) {
        let mut rng = StreamRng::new(17, 4);
        let xs: Vec<f64> = (0..n).map(|_| tail.given(r, &draw(&mut rng))).collect();
        let mean = xs.iter().sum::<f64>() / n as f64;
        let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1) as f64;
        (mean, (var / n as f64).sqrt())
    }

    #[test]
    fn the_t_draw_given_the_rank_averages_to_the_conditional_t() {
        // `P(Y_r < q | Y_0 = y_0)` is a t with `nu + 1` degrees of freedom,
        // location `sqrt(rho) y_0` and scale `sqrt((1 - rho)(nu + y_0^2) /
        // (nu + 1))`.
        for (nu, p, rho) in [
            (3.0, 0.02, 0.4),
            (0.5, 0.01, 0.2),
            (0.25, 0.01, 0.3),
            (40.0, 0.1, 0.7),
        ] {
            let re = [Reinsurer::new("R", p, 0.5)
                .unwrap()
                .correlation(rho)
                .unwrap()];
            let tail = Tail::new(t(nu), &re).unwrap().unwrap();
            let q = t_quantile(p, nu);
            for u in [0.3, 0.9, 0.999] {
                let y0 = t_quantile(1.0 - u, nu);
                let want = student_t_cdf(
                    (q - rho.sqrt() * y0) * ((nu + 1.0) / ((1.0 - rho) * (nu + y0 * y0))).sqrt(),
                    nu + 1.0,
                );
                let (got, se) = mean_given(&tail, 0, 40_000, |rng| tail.ranked(rng, u));
                if want * 40_000.0 < 1.0 {
                    // Too rare for 40,000 draws to see (at 0.25 degrees of
                    // freedom in a good year, 1e-8, carried by a few
                    // mixing draws in 1e10), so the sample's standard
                    // error is no guide: only check it stays small.
                    assert!(got < 1e-4, "{nu} {u}: {got} {want}");
                    continue;
                }
                assert!(
                    (got - want).abs() < 4.0 * se + 1e-12,
                    "{nu} {u}: {got} {want} {se}"
                );
            }
            // In a payout's later periods, the reinsurer's own probability.
            let (got, se) = mean_given(&tail, 0, 40_000, |rng| tail.free(rng));
            assert!((got - p).abs() < 4.0 * se, "{nu}: {got} {p} {se}");
        }
    }

    #[test]
    fn the_clayton_draw_given_the_rank_averages_to_the_copulas_derivative() {
        // `dC(s, p) / ds = (1 + s^theta (p^{-theta} - 1))^{-1/theta - 1}`.
        for (theta, p) in [(0.5, 0.02), (2.0, 0.05), (200.0, 0.1), (1e-6, 0.03)] {
            let re = [Reinsurer::new("R", p, 0.5).unwrap()];
            let tail = Tail::new(clayton(theta), &re).unwrap().unwrap();
            for u in [0.3, 0.9, 0.999] {
                let s: f64 = 1.0 - u;
                let want = (1.0 + s.powf(theta) * (p.powf(-theta) - 1.0)).powf(-1.0 / theta - 1.0);
                let (got, se) = mean_given(&tail, 0, 40_000, |rng| tail.ranked(rng, u));
                assert!(
                    (got - want).abs() < 4.0 * se + 1e-12,
                    "{theta} {u}: {got} {want}"
                );
            }
            // In a payout's later periods the frailty is Gamma(1 / theta),
            // well below shape 1 at theta = 200, where a draw taken out of
            // logs would underflow to 0 and default every reinsurer.
            let (got, se) = mean_given(&tail, 0, 40_000, |rng| tail.free(rng));
            assert!((got - p).abs() < 4.0 * se, "{theta}: {got} {p} {se}");
        }
    }

    #[test]
    fn clayton_ignores_the_correlations() {
        let years = tower().apply_annual(&losses(300)).unwrap();
        let f = clayton(3.0);
        let a = panel(0.2, 0.0).factor(f).unwrap().by_reinsurer(&years, 4);
        let b = panel(0.2, 0.5).factor(f).unwrap().by_reinsurer(&years, 4);
        assert_eq!(bits(&a.unwrap()), bits(&b.unwrap()));
    }

    #[test]
    fn a_t_factor_draws_the_documented_stream() {
        // With every correlation 0 each reinsurer defaults with its own
        // probability, but the year still draws its mixing variable
        // between the rank and the reinsurers' uniforms.
        let years = tower().apply_annual(&losses(300)).unwrap();
        // At 5 degrees of freedom the shape is `(5 + 1) / 2 = 3`, with no
        // boost uniform; at 0.5 it is 0.75, drawn at 1.75 then one more
        // uniform.
        for (df, at, boost) in [(5.0, 3.0, false), (0.5, 1.75, true)] {
            let independent = Panel::new(vec![
                Reinsurer::new("X", 0.3, 0.3).unwrap(),
                Reinsurer::new("Y", 0.15, 0.5).unwrap(),
            ])
            .unwrap()
            .line("X", "a", 0.6)
            .unwrap()
            .line("Y", "a", 0.4)
            .unwrap()
            .factor(t(df))
            .unwrap();
            let by = independent.by_reinsurer(&years, 4).unwrap();
            let ps = [0.3, 0.15];
            let gamma = Gamma::new(at, 1.0).unwrap();
            for i in 0..years.n_sims() {
                let mut rng = StreamRng::new(4, (3 << 62) + i as u64);
                let _v = rng.next_open01();
                let _g = gamma.sample_one(&mut rng);
                if boost {
                    let _u = rng.next_open01();
                }
                for (k, &p) in ps.iter().enumerate() {
                    let want = f64::from(u8::from(rng.next_open01() < p));
                    assert_eq!(by.row(i).unwrap()[2 * ps.len() + k], want, "year {i}");
                }
            }
        }
    }

    #[test]
    fn a_set_off_with_nothing_owed_is_no_set_off_under_a_tail_factor() {
        let years = tower().apply_annual(&losses(300)).unwrap();
        for f in [t(3.0), clayton(2.0)] {
            let plain = panel(0.3, 0.3).factor(f).unwrap();
            let netted = plain
                .clone()
                .setoff(Setoff::counterparty().reinstatement_premiums());
            assert_eq!(
                bits(&plain.by_reinsurer(&years, 6).unwrap()),
                bits(&netted.by_reinsurer(&years, 6).unwrap())
            );
        }
    }

    #[test]
    fn a_huge_theta_keeps_which_side_of_p_the_rank_is() {
        // At `theta = f64::MAX` the conditional probability of default is
        // 1 when `s = 1 - U` is below `p` and 0 when above, however close:
        // `ln s - ln p` rounded both logs to the same number one ulp apart
        // and gave 0.546 for both. With `s = 0.125` (`U = 0.875`) and with
        // the smallest `s` the panel draws (`U = BELOW_ONE`).
        let tail_for = |p: f64| {
            let re = [Reinsurer::new("R", p, 0.5).unwrap()];
            Tail::new(clayton(f64::MAX), &re).unwrap().unwrap()
        };
        for u in [0.875, BELOW_ONE] {
            let s = 1.0 - u;
            for (p, want) in [(s.next_up(), 1.0), (s.next_down(), 0.0), (s, f64::NAN)] {
                let tail = tail_for(p);
                let mut rng = StreamRng::new(3, 9);
                for _ in 0..50 {
                    let got = tail.given(0, &tail.ranked(&mut rng, u));
                    if want.is_nan() {
                        // At `s = p` the exponent's middle term is 0.
                        assert!((0.0..=1.0).contains(&got), "{u} {p}: {got}");
                    } else {
                        assert_eq!(got, want, "{u} {p}");
                    }
                }
            }
        }
        // The ratio keeps its sign a rounding apart, and is the plain
        // difference of logs further away.
        for p in [0.125, 1e-300, 0.5, 2f64.powi(-53)] {
            assert!(ln_ratio(p.next_down(), p) < 0.0, "{p}");
            assert!(ln_ratio(p.next_up(), p) > 0.0, "{p}");
            assert_eq!(ln_ratio(p, p), 0.0);
            assert_eq!(ln_ratio(4.0 * p, p), (4.0 * p).ln() - p.ln());
        }
    }

    #[test]
    fn t_quantiles_stay_finite_at_the_smallest_df() {
        // Every probability the panel takes a t quantile of, `2^-53` from
        // either end of (0, 1), gives a finite quantile at 0.25 degrees of
        // freedom whose square is finite and which reads back.
        let tiny = 2f64.powi(-53);
        for p in [tiny, 1e-12, 1e-6, 0.01, 0.5, 1.0 - 1e-6, 1.0 - tiny] {
            let x = t_quantile(p, 0.25);
            assert!(x.is_finite() && (x * x).is_finite(), "{p}: {x}");
            assert!(x.abs() < 1e65, "{p}: {x}");
            let back = if p < 0.5 {
                student_t_cdf(x, 0.25) / p
            } else {
                student_t_cdf(-x, 0.25) / (1.0 - p)
            };
            assert!((back - 1.0).abs() < 1e-9, "{p}: {x} {back}");
        }
    }

    #[test]
    fn t_quantiles_keep_their_tails() {
        for nu in [0.5, 1.0, 3.0, 30.0, 1e4] {
            for p in [1e-20, 1e-12, 1e-7, 1e-3, 0.3] {
                let x = t_quantile(p, nu);
                let back = student_t_cdf(x, nu);
                assert!((back / p - 1.0).abs() < 1e-9, "{nu} {p}: {x} {back}");
            }
        }
        // Beyond about 1.3e154 the quantile is infinite, and above 1e10
        // degrees of freedom it is the normal's.
        assert_eq!(t_quantile(1e-300, 0.5), f64::NEG_INFINITY);
        assert_eq!(t_quantile(0.01, 1e11), norm_quantile(0.01));
        assert_eq!(t_quantile(0.0, 3.0), f64::NEG_INFINITY);
    }
}

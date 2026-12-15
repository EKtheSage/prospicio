//! A severity conditioned on a window, and splicing by mixing such pieces.

use std::sync::Arc;

use prospicio_core::{Error, Result};

use crate::dist::{Dist, SeverityDist};
use crate::distribution::{Distribution, bisect_quantile, check_probability};
use crate::mixture::Mixture;
use crate::severity::Severity;

/// A severity conditioned on `lower < X <= upper`: its distribution
/// function is `(F(x) - F(lower)) / (F(upper) - F(lower))` on the window,
/// as `aggregate`'s `sev_lb` and `sev_ub` with `sev_conditional`. An
/// upper bound alone truncates a tail; a lower bound alone gives the
/// losses above a threshold, from zero (not excess of it).
///
/// Splicing a body and a tail is a [`Mixture`] of truncated pieces with
/// disjoint windows: [`Truncated::splice`].
///
/// Layer moments come from the inner severity's: below `lower` the
/// survival is 1, on the window it is `(S(x) - S(upper)) / p` with
/// `p = S(lower) - S(upper)`, so `∫ S_T` over a layer is a length plus an
/// inner layer less a rectangle, all over `p`.
///
/// ```
/// use prospicio_prob::{Distribution, Lognormal, Severity, SeverityDist, Truncated};
///
/// let ln = SeverityDist::try_from(prospicio_prob::Dist::from(
///     Lognormal::from_mean_cv(1000.0, 1.0).unwrap(),
/// ))
/// .unwrap();
/// let t = Truncated::new(ln, 0.0, 5000.0).unwrap();
/// assert_eq!(t.cdf(5000.0), 1.0);
/// assert!(t.mean() < 1000.0);
/// assert!((t.lev(f64::INFINITY) - t.mean()).abs() < 1e-9);
/// ```
#[derive(Debug, Clone)]
pub struct Truncated {
    inner: SeverityDist,
    lower: f64,
    upper: f64,
    /// `F(lower)`, `S(lower)` and `S(upper)` of the inner severity.
    f_lower: f64,
    s_lower: f64,
    s_upper: f64,
    /// `P(lower < X <= upper)`.
    p: f64,
}

impl Truncated {
    /// `inner` conditioned on `lower < X <= upper`, for
    /// `0 <= lower < upper <= ∞`; fails when the window has no probability,
    /// and for an `inner` that can be negative
    /// ([`Distribution::require_non_negative`]). That refusal is a rule and
    /// not a finding of wrong numbers: a truncation is of a loss from zero
    /// up, and its methods were not checked over one that can be negative.
    pub fn new(inner: SeverityDist, lower: f64, upper: f64) -> Result<Self> {
        inner.require_non_negative("inner")?;
        if !(lower.is_finite() && lower >= 0.0) {
            return Err(Error::InvalidParameter {
                name: "lower",
                value: lower,
                reason: "must be finite and non-negative",
            });
        }
        if upper.is_nan() || upper <= lower {
            return Err(Error::InvalidParameter {
                name: "upper",
                value: upper,
                reason: "must be above lower",
            });
        }
        let f_lower = inner.cdf(lower);
        let s_lower = inner.survival(lower);
        let s_upper = if upper == f64::INFINITY {
            0.0
        } else {
            inner.survival(upper)
        };
        let p = if f_lower < 0.5 && upper < f64::INFINITY {
            inner.cdf(upper) - f_lower
        } else {
            s_lower - s_upper
        };
        if p.is_nan() || p <= 0.0 {
            return Err(Error::InvalidParameter {
                name: "upper",
                value: upper,
                reason: "the window (lower, upper] must have positive probability",
            });
        }
        Ok(Self {
            inner,
            lower,
            upper,
            f_lower,
            s_lower,
            s_upper,
            p,
        })
    }

    /// A splice: piece `i` is component `i` conditioned on
    /// `(breaks[i], breaks[i + 1]]`, with weight `weights[i]`. `breaks` has
    /// one more entry than there are components, starts at 0 and
    /// increases; it may end at infinity.
    ///
    /// ```
    /// use prospicio_prob::{Dist, Distribution, Lognormal, Pareto, SeverityDist, Truncated};
    ///
    /// let body = SeverityDist::try_from(Dist::from(Lognormal::from_mean_cv(50.0, 1.0).unwrap())).unwrap();
    /// let tail = SeverityDist::try_from(Dist::from(Pareto::new(100.0, 1.8).unwrap())).unwrap();
    /// let s = Truncated::splice(vec![(0.9, body), (0.1, tail)], &[0.0, 100.0, f64::INFINITY]).unwrap();
    /// assert!((s.cdf(100.0) - 0.9).abs() < 1e-12);
    /// ```
    pub fn splice(parts: Vec<(f64, SeverityDist)>, breaks: &[f64]) -> Result<Mixture> {
        if breaks.len() != parts.len() + 1 {
            return Err(Error::InvalidParameter {
                name: "breaks",
                value: breaks.len() as f64,
                reason: "must have one more entry than there are components",
            });
        }
        if breaks[0] != 0.0 {
            return Err(Error::InvalidParameter {
                name: "breaks",
                value: breaks[0],
                reason: "must start at 0",
            });
        }
        let pieces = parts
            .into_iter()
            .zip(breaks.windows(2))
            .map(|((w, d), b)| {
                let t = Self::new(d, b[0], b[1])?;
                let s = SeverityDist::try_from(Dist::from(t)).expect("a truncated severity");
                Ok((w, s))
            })
            .collect::<Result<Vec<_>>>()?;
        Mixture::from_dists(pieces)
    }

    /// The severity before conditioning.
    pub fn inner(&self) -> &SeverityDist {
        &self.inner
    }

    /// Lower end of the window (excluded).
    pub fn lower(&self) -> f64 {
        self.lower
    }

    /// Upper end of the window (included), possibly infinite.
    pub fn upper(&self) -> f64 {
        self.upper
    }

    /// `P(lower < X <= upper)` under the inner severity.
    pub fn probability(&self) -> f64 {
        self.p
    }

    /// A bound on the rounding error of the distribution function on the
    /// window, as a probability: it is a difference of two of the inner
    /// severity's values over `p`, each right to about one unit in its last
    /// place (and to the smallest positive number, for a value that has
    /// underflowed). The values are `F` when the window lies below the
    /// inner median, `S` when it lies above it, and either across it. A
    /// window that holds little of them keeps few digits: the moments by
    /// quadrature stop at this error ([`Truncated::censored`]), and a fit to
    /// target statistics takes a candidate past `1e-7` as no fit.
    ///
    /// Over a severity that is itself on a window ([`window_rounding`]),
    /// the two values carry that window's error too, which this window
    /// divides by its own probability: a window inside a window keeps as
    /// few digits as the one window that both leave.
    pub(crate) fn rounding(&self) -> f64 {
        let terms = if self.s_upper >= 0.5 {
            self.f_lower + self.p
        } else if self.f_lower >= 0.5 {
            self.s_lower
        } else {
            1.0
        };
        let own = 4.0 * (f64::EPSILON * terms + f64::from_bits(1));
        (own + 2.0 * window_rounding(self.inner.dist())) / self.p
    }

    /// `[a', b']`: `[a, b]` clamped to the window.
    fn clamp(&self, a: f64, b: f64) -> (f64, f64) {
        (
            a.clamp(self.lower, self.upper),
            b.clamp(self.lower, self.upper),
        )
    }
}

/// A bound on the rounding error of the distribution function of `dist`
/// that the truncations in it leave ([`Truncated::rounding`]), as a
/// probability: a scale and a shift and policy limits pass on that of the
/// severity under them, and a mixture has at most the largest of its
/// components'. Zero for a distribution with no truncation in it.
pub(crate) fn window_rounding(dist: &Dist) -> f64 {
    match dist {
        Dist::Truncated(d) => d.rounding(),
        Dist::Affine(d) => window_rounding(d.inner().dist()),
        Dist::PolicyLimits(d) => window_rounding(d.base().dist()),
        Dist::Mixture(d) => d.dists().map_or(0.0, |parts| {
            let each = parts.iter().map(|part| window_rounding(part.dist()));
            each.fold(0.0, f64::max)
        }),
        _ => 0.0,
    }
}

impl From<Truncated> for Dist {
    fn from(t: Truncated) -> Self {
        Self::Truncated(Arc::new(t))
    }
}

impl Distribution for Truncated {
    fn mean(&self) -> f64 {
        self.layer(f64::INFINITY, 0.0)
    }

    /// The variance of the whole window, [`Severity::layer_variance`] of
    /// the unlimited layer from zero.
    fn variance(&self) -> f64 {
        self.layer_variance(f64::INFINITY, 0.0)
    }

    fn cdf(&self, x: f64) -> f64 {
        if x <= self.lower {
            return 0.0;
        }
        if x >= self.upper {
            return 1.0;
        }
        let v = if self.f_lower < 0.5 {
            self.inner.cdf(x) - self.f_lower
        } else {
            self.s_lower - self.inner.survival(x)
        };
        (v / self.p).clamp(0.0, 1.0)
    }

    fn survival(&self, x: f64) -> f64 {
        if x <= self.lower {
            return 1.0;
        }
        if x >= self.upper {
            return 0.0;
        }
        ((self.inner.survival(x) - self.s_upper) / self.p).clamp(0.0, 1.0)
    }

    fn quantile(&self, p: f64) -> Result<f64> {
        check_probability(p)?;
        if p == 0.0 {
            return Ok(self.lower);
        }
        if p == 1.0 {
            return Ok(self.upper);
        }
        let start = if self.upper.is_finite() {
            self.upper
        } else {
            (2.0 * self.lower)
                .max(self.inner.quantile(0.5)?)
                .max(1e-300)
        };
        // Below the inner median the survival function is a difference of
        // two values near 1, and the distribution function one of values of
        // the window's own size: every quantile is bisected on that one.
        let below_median = self.s_upper >= 0.5;
        Ok(bisect_quantile(
            p,
            self.lower,
            start,
            self.upper,
            |x| self.cdf(x),
            |x| {
                if below_median {
                    1.0 - self.cdf(x)
                } else {
                    self.survival(x)
                }
            },
        ))
    }

    fn is_parallel_safe(&self) -> bool {
        self.inner.is_parallel_safe()
    }
}

impl Severity for Truncated {
    fn lev(&self, limit: f64) -> f64 {
        if limit.is_nan() {
            return f64::NAN;
        }
        if limit <= 0.0 {
            return limit;
        }
        self.layer(limit, 0.0)
    }

    fn stop_loss(&self, retention: f64) -> f64 {
        if retention.is_nan() {
            return f64::NAN;
        }
        if retention <= 0.0 {
            return self.mean() - retention;
        }
        self.layer(f64::INFINITY, retention)
    }

    /// `c + E[Z]`, with `c = (min(b, lower) - a)⁺` the part below the
    /// window and `Z` the loss to the layer clipped to the window
    /// (integrated from its median where the inner moments would cancel).
    fn layer(&self, limit: f64, attachment: f64) -> f64 {
        if limit.is_nan() || attachment.is_nan() {
            return f64::NAN;
        }
        self.layer_moments(limit, attachment).0
    }

    /// `Var(Z) + (c + E[Z])²`, a sum of non-negative terms that does not
    /// cancel however far from zero the window lies.
    fn layer_second_moment(&self, limit: f64, attachment: f64) -> f64 {
        if limit.is_nan() || attachment.is_nan() {
            return f64::NAN;
        }
        let (mean, var) = self.layer_moments(limit, attachment);
        if var == f64::INFINITY {
            return f64::INFINITY;
        }
        var + mean * mean
    }

    /// `Var(Z)`: the part below the window is a constant.
    fn layer_variance(&self, limit: f64, attachment: f64) -> f64 {
        if limit.is_nan() || attachment.is_nan() {
            return f64::NAN;
        }
        self.layer_moments(limit, attachment).1
    }

    /// The inner severity's points and ends that lie inside the window.
    fn breaks(&self) -> Vec<f64> {
        let mut points = crate::severity::breaks_and_ends(&self.inner);
        points.retain(|&x| x > self.lower && x < self.upper);
        points
    }

    /// Four units in the last place of `S(lower)` over the probability of
    /// the window: the survival function is `(S(x) - S(upper)) / p`, a
    /// difference of two values that are at most `S(lower)`, each right to
    /// about a unit in its last place and to the inner severity's own
    /// error.
    fn survival_rounding(&self) -> f64 {
        let own = 4.0 * f64::EPSILON * self.s_lower;
        (own + 2.0 * self.inner.survival_rounding()) / self.p
    }

    /// `E[X³]` of the loss in the window: the inner severity's on the
    /// window `(0, ∞)`, and otherwise from the moments of `X - lower`, the
    /// third by quadrature of this distribution's survival function.
    /// Infinite when it diverges, which only an infinite `upper` allows.
    fn third_moment(&self) -> Option<f64> {
        Some(self.raw_moment(3))
    }

    /// `E[X⁴]` of the loss in the window, as the third moment.
    fn fourth_moment(&self) -> Option<f64> {
        Some(self.raw_moment(4))
    }
}

impl Truncated {
    /// `E[X^k]` for `k` of 3 or 4, infinite when it diverges, which only an
    /// infinite `upper` allows.
    ///
    /// The window `(0, ∞)` leaves the inner severity's moment, over the
    /// probability of a positive loss, when the inner severity has it in
    /// closed form. Otherwise the moment is `Σ C(k, i) lower^(k - i) E[Y^i]`
    /// with `Y = X - lower`, a sum of terms that are not negative: `E[Y]`
    /// and `E[Y²]` are the layer moments above `lower`, and the higher ones
    /// are `i ∫ u^(i-1) S(lower + u) du` by quadrature of this
    /// distribution's own survival function
    /// ([`crate::severity::survival_moment`], relative accuracy about
    /// `1e-10`, except across a jump that the inner severity does not list
    /// in [`Severity::breaks`]: a [`crate::Grid`]'s steps, a
    /// [`crate::Custom`] severity's). The inner severity's layer moments
    /// less the rectangle under `S(upper)` would cancel on a window far
    /// from zero.
    fn raw_moment(&self, k: i32) -> f64 {
        let inner = if k == 3 {
            self.inner.third_moment()
        } else {
            self.inner.fourth_moment()
        };
        if self.upper == f64::INFINITY
            && let Some(m) = inner
        {
            if m == f64::INFINITY {
                return m;
            }
            if self.lower == 0.0 {
                return m / self.p;
            }
        }
        let a = self.lower;
        let first = self.stop_loss(a);
        if a == 0.0 {
            return crate::severity::survival_moment(self, k, 0.0, self.upper, Some(first));
        }
        let mut total = 0.0;
        let mut binomial = 1.0;
        for i in (1..=k).rev() {
            // `binomial` is `C(k, i)`.
            let moment = match i {
                1 => first,
                2 => self.layer_second_moment(f64::INFINITY, a),
                _ => crate::severity::survival_moment(self, i, a, self.upper - a, Some(first)),
            };
            total += binomial * a.powi(k - i) * moment;
            binomial *= f64::from(i) / f64::from(k - i + 1);
        }
        total + a.powi(k)
    }
    /// The mean and the variance of the loss `c + Z` to the layer `limit`
    /// xs `attachment`, where `c = (min(b, lower) - a)⁺` is the part below
    /// the window, which every loss reaches, and `Z = clamp(X, a', b') - a'`
    /// with `[a', b']` the layer clamped to the window.
    ///
    /// On a finite window that is narrow against its distance from zero, or
    /// whose probability is small against `S(upper)`, the inner layer
    /// moments would cancel: the moments of `Z` are then integrated in
    /// distance from its median ([`Truncated::censored`]). Otherwise they
    /// come from the inner layer moments, less the rectangle under
    /// `S(upper)`, over `p`.
    fn layer_moments(&self, limit: f64, attachment: f64) -> (f64, f64) {
        let a = attachment.max(0.0);
        let b = a + limit;
        // Where `a + limit` rounds, the window clamped from it would lose
        // the limit's low bits (all of a limit below `ulp(a)`); otherwise
        // the moments centred at the median keep their accuracy against the
        // rounding noise in `S` that a quadrature from `a` would carry.
        if b - a != limit {
            let narrow = |j| crate::severity::narrow_layer(self, j, limit, a);
            if let (Some(first), Some(second)) = (narrow(1), narrow(2)) {
                return (first, (second - first * first).max(0.0));
            }
        }
        let c = (b.min(self.lower) - a).max(0.0);
        let (lo, hi) = self.clamp(a, b);
        if hi <= lo {
            return (c, 0.0);
        }
        if hi.is_finite() && (hi - lo <= lo || self.p <= self.s_upper) {
            let (mean, var) = self.censored(lo, hi);
            return (c + mean, var);
        }
        let w = hi - lo;
        let mut first = self.inner.layer(w, lo);
        let mut second = self.inner.layer_second_moment(w, lo);
        if self.s_upper > 0.0 {
            first -= self.s_upper * w;
            second -= self.s_upper * w * w;
        }
        let first = first.max(0.0) / self.p;
        if second == f64::INFINITY {
            return (c + first, f64::INFINITY);
        }
        let second = second.max(0.0) / self.p;
        (c + first, (second - first * first).max(0.0))
    }

    /// The mean and the variance of `clamp(X, lo, hi) - lo` for
    /// `lower <= lo < hi <= upper`, `hi` finite. Centred at the median `m`
    /// of the clamped loss, the squared mean displacement is at most the
    /// variance, so `E[(Y - m)²] - (E[Y] - m)²` is well-conditioned; the
    /// two tails are integrated in distance from `m`, on panels at the
    /// distances to quantiles of the window that double from there, piece
    /// by piece between the points where the inner severity's survival
    /// function jumps or bends ([`Severity::breaks`]): a panel with a
    /// policy limit's atom inside it is wrong by an amount its rule does
    /// not see.
    fn censored(&self, lo: f64, hi: f64) -> (f64, f64) {
        let quantile = |p: f64| self.quantile(p).expect("a valid probability").clamp(lo, hi);
        let center = quantile(0.5);
        let (breaks, noise) = (self.breaks(), self.rounding());
        // `toward` is the side's direction: -1 below the median, 1 above.
        let side = |extent: f64, levels: &[f64], toward: f64, tail: &dyn Fn(f64) -> f64| {
            let cuts: Vec<f64> = levels
                .iter()
                .map(|&p| (quantile(p) - center).abs())
                .collect();
            let step = cuts
                .iter()
                .copied()
                .filter(|&d| d > 0.0)
                .fold(extent, f64::min);
            let mut ends: Vec<f64> = breaks
                .iter()
                .map(|&x| toward * (x - center))
                .filter(|&d| d > 0.0 && d < extent)
                .collect();
            ends.sort_by(f64::total_cmp);
            ends.dedup();
            ends.push(extent);
            let (mut first, mut second, mut from) = (0.0, 0.0, 0.0);
            for to in ends {
                let width = to - from;
                let step = (step / 4.0).min(width);
                let cuts: Vec<f64> = cuts.iter().map(|c| c - from).collect();
                let moved = |v: f64| tail(from + v);
                first += crate::severity::decaying_noisy(&moved, width, step, &cuts, noise);
                let weighted = |v: f64| 2.0 * (from + v) * tail(from + v);
                second += crate::severity::decaying_noisy(&weighted, width, step, &cuts, noise);
                from = to;
            }
            (first, second)
        };
        let lows: Vec<f64> = [2, 4, 8, 12, 16, 24, 32]
            .iter()
            .map(|&k| 0.5f64.powi(k))
            .collect();
        let highs: Vec<f64> = lows.iter().map(|p| 1.0 - p).collect();
        let (left, left2) = side(center - lo, &lows, -1.0, &|d| self.cdf(center - d));
        let (right, right2) = side(hi - center, &highs, 1.0, &|d| {
            if self.s_upper >= 0.5 {
                1.0 - self.cdf(center + d)
            } else {
                self.survival(center + d)
            }
        });
        let shift = right - left;
        (
            center - lo + shift,
            (left2 + right2 - shift * shift).max(0.0),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Gamma, Lognormal, Pareto};

    fn sev(d: impl Into<Dist>) -> SeverityDist {
        SeverityDist::try_from(d.into()).unwrap()
    }

    /// `∫ S_T` and `2 ∫ (x - a) S_T` over a layer by the midpoint rule.
    fn numeric(t: &Truncated, a: f64, b: f64) -> (f64, f64) {
        let n = 200_000;
        let h = (b - a) / f64::from(n);
        let (mut m1, mut m2) = (0.0, 0.0);
        for i in 0..n {
            let x = a + (f64::from(i) + 0.5) * h;
            let s = t.survival(x);
            m1 += s * h;
            m2 += 2.0 * (x - a) * s * h;
        }
        (m1, m2)
    }

    #[test]
    fn layers_match_integration() {
        let g = sev(Gamma::new(2.0, 500.0).unwrap());
        for (lo, hi) in [(0.0, 3000.0), (400.0, 2500.0), (800.0, f64::INFINITY)] {
            let t = Truncated::new(g.clone(), lo, hi).unwrap();
            for (a, b) in [
                (0.0, 300.0),
                (200.0, 1200.0),
                (1000.0, 2000.0),
                (0.0, 6000.0),
            ] {
                let (m1, m2) = numeric(&t, a, b);
                let got1 = t.layer(b - a, a);
                let got2 = t.layer_second_moment(b - a, a);
                assert!((got1 - m1).abs() < 1e-6 * m1.max(1.0), "{lo} {hi} {a} {b}");
                assert!((got2 - m2).abs() < 1e-6 * m2.max(1.0), "{lo} {hi} {a} {b}");
            }
            let total = t.lev(1500.0) + t.stop_loss(1500.0);
            assert!((total / t.mean() - 1.0).abs() < 1e-12);
            for p in [0.01, 0.5, 0.99] {
                let x = t.quantile(p).unwrap();
                assert!((t.cdf(x) - p).abs() < 1e-12, "{lo} {hi} {p}");
            }
        }
    }

    #[test]
    fn splice_puts_the_weights_on_the_pieces() {
        let body = sev(Lognormal::from_mean_cv(50.0, 1.0).unwrap());
        let tail = sev(Pareto::new(100.0, 2.5).unwrap());
        let s = Truncated::splice(vec![(0.9, body), (0.1, tail)], &[0.0, 100.0, f64::INFINITY])
            .unwrap();
        assert!((s.cdf(100.0) - 0.9).abs() < 1e-12);
        assert!((s.survival(400.0) - 0.1 * 0.25f64.powf(2.5)).abs() < 1e-14);
        assert!(s.quantile(0.95).unwrap() > 100.0);
        assert!(Truncated::splice(vec![], &[0.0]).is_err());
    }

    #[test]
    fn rejects_bad_windows() {
        let g = sev(Gamma::new(2.0, 500.0).unwrap());
        assert!(Truncated::new(g.clone(), 10.0, 10.0).is_err());
        assert!(Truncated::new(g.clone(), -1.0, 10.0).is_err());
        let p = sev(Pareto::new(100.0, 2.0).unwrap());
        assert!(Truncated::new(p, 0.0, 50.0).is_err());
    }

    #[test]
    fn a_narrow_window_over_a_jump_or_a_bend_keeps_its_first_two_moments() {
        use crate::{Exponential, PolicyLimits};
        // A window narrower than its lower end integrates its first two
        // moments from the median, in both directions.
        //
        // A Pareto from 100 with index 10.5 in the window (60, 110], which
        // opens below the threshold: the loss is the Pareto cut at 110, with
        // E[X^k] = alpha t^k ((T / t)^(k - alpha) - 1) / ((k - alpha) (1 - (t / T)^alpha)).
        // The variance of the closed form keeps 1e-12 (it is 1e-3 of the
        // second moment).
        let (t, top, alpha) = (100.0_f64, 110.0_f64, 10.5_f64);
        let raw = [1, 2].map(|k| {
            let kf = f64::from(k);
            alpha * t.powi(k) * ((top / t).powf(kf - alpha) - 1.0)
                / ((kf - alpha) * (1.0 - (t / top).powf(alpha)))
        });
        let window = Truncated::new(sev(Pareto::new(t, alpha).unwrap()), 60.0, top).unwrap();
        assert!((window.mean() / raw[0] - 1.0).abs() < 1e-14);
        let variance = raw[1] - raw[0] * raw[0];
        assert!((window.variance() / variance - 1.0).abs() < 1e-11);

        // An exponential with mean θ = 40 under two limits, in the window
        // (1000, 1100]. With no memory, Y = X - 1000 given X > 1000 is the
        // exponential again. A band with a limit L <= 1100 is in the window
        // whenever X > 1000, and its loss above 1000 is Y capped at
        // c = L - 1000: with u = c / θ, E = θ (1 - e^-u) and
        // E² = 2 θ² (1 - e^-u (1 + u)). A band with a higher limit is in
        // the window when Y <= 100, with probability 1 - e^-u for u = 100 / θ,
        // and there ∫_0^100 y^k e^(-y / θ) / θ dy is θ (1 - e^-u (1 + u)) and
        // θ² (2 - e^-u (u² + 2 u + 2)). The bands mix by their weights and
        // the whole is divided by the probability of the window. The atom
        // of a limit lies inside the range of an integral wherever no
        // quantile of the levels the panels are cut at falls in it: with a
        // limit of 1061 for 30% of the policies and none for the rest, the
        // mean above 1000 was off by 2.5e-4 and the variance by 7.9e-4.
        let theta = 40.0_f64;
        let band = |limit: f64| -> ([f64; 2], f64) {
            if limit <= 1100.0 {
                let u = (limit - 1000.0) / theta;
                let first = theta * -(-u).exp_m1();
                let second = 2.0 * theta * theta * (1.0 - (-u).exp() * (1.0 + u));
                ([first, second], 1.0)
            } else {
                let u = 100.0 / theta;
                let first = theta * (1.0 - (-u).exp() * (1.0 + u));
                let second = theta * theta * (2.0 - (-u).exp() * (u * u + 2.0 * u + 2.0));
                ([first, second], -(-u).exp_m1())
            }
        };
        for low in [1003.0, 1005.0, 1013.0, 1020.0, 1037.0, 1061.0, 1088.0] {
            for w in [0.003, 0.01, 0.05, 0.1, 0.3, 0.7] {
                for high in [1050.0, 1095.0, f64::INFINITY] {
                    let ((a, pa), (b, pb)) = (band(low), band(high));
                    let inside = w * pa + (1.0 - w) * pb;
                    let first = (w * a[0] + (1.0 - w) * b[0]) / inside;
                    let second = (w * a[1] + (1.0 - w) * b[1]) / inside;
                    let base = sev(Exponential::new(theta).unwrap());
                    let capped = PolicyLimits::new(base, vec![low, high], vec![w, 1.0 - w]);
                    let window = Truncated::new(sev(capped.unwrap()), 1000.0, 1100.0).unwrap();
                    let mean = window.mean() - 1000.0;
                    assert!((mean / first - 1.0).abs() < 1e-12, "{low} {w} {high}");
                    let variance = window.variance() / (second - first * first);
                    assert!((variance - 1.0).abs() < 1e-12, "{low} {w} {high}");
                }
            }
        }
    }

    #[test]
    fn a_window_with_little_of_the_probability_keeps_what_its_rounding_allows() {
        // A lognormal with a very large sdlog has a density proportional to
        // 1 / x on a window far narrower than its spread (the exponent
        // changes by 1e-8 or less across this one), so the loss in (a, b]
        // has mean (b - a) / ln(b / a) and second moment
        // (b² - a²) / (2 ln(b / a)). The window holds 4e-6 to 1e-9 of the
        // probability, and the distribution function on it, a difference of
        // two values near a half, keeps that many digits fewer: the moments
        // are right to that, without the quadrature halving its panels to
        // resolve the rounding.
        let (a, b) = (1000.0_f64, 1100.0_f64);
        let log = (b / a).ln();
        let mean = (b - a) / log;
        let sd = ((b * b - a * a) / (2.0 * log) - mean * mean).sqrt();
        for sdlog in [1e4, 1e6, 3e7] {
            let inner = sev(Lognormal::new(-2.485, sdlog).unwrap());
            let t = Truncated::new(inner, a, b).unwrap();
            let rounding = t.rounding();
            assert!(rounding > 1e-11 && rounding < 1e-6, "{sdlog}: {rounding}");
            assert!((t.mean() / mean - 1.0).abs() < 1e-9 + rounding, "{sdlog}");
            let got = t.variance().sqrt();
            assert!(
                (got / sd - 1.0).abs() < 1e-8 + 10.0 * rounding,
                "{sdlog}: {got}"
            );
        }
        // A window in a tail keeps its digits however little it holds: the
        // values subtracted are of the window's own size.
        let tail = Truncated::new(sev(Lognormal::new(0.0, 1.0).unwrap()), 1e6, 2e6).unwrap();
        assert!(tail.probability() < 1e-40 && tail.rounding() < 1e-14);
        // Below the smallest normal number the values have lost digits.
        let lost = Truncated::new(sev(Lognormal::new(8.054, 0.0275).unwrap()), a, b).unwrap();
        assert!(lost.probability() < 1e-300 && lost.rounding() > 1e-7);
    }

    #[test]
    fn the_quantiles_of_a_window_below_the_median_invert_its_distribution_function() {
        // A window far below the inner median holds a small part of the
        // probability, and its distribution function is a difference of
        // the inner one's values, which are of the window's own size. The
        // survival function there is a difference of two values near 1 and
        // keeps few digits: bisected on it, the 90% quantile on (0, 0.1]
        // was off by 5e-4 and that on (0, 0.05] was zero.
        let inner = sev(Lognormal::new(7.0, 1.2).unwrap());
        for upper in [1.0, 0.3, 0.1, 0.05] {
            let t = Truncated::new(inner.clone(), 0.0, upper).unwrap();
            assert!(t.rounding() < 1e-14);
            for p in [0.1, 0.5, 0.6, 0.9, 0.999] {
                let x = t.quantile(p).unwrap();
                assert!(x > 0.0 && x < upper, "{upper} {p}: {x}");
                assert!((t.cdf(x) / p - 1.0).abs() < 1e-12, "{upper} {p}: {x}");
            }
        }
    }
}

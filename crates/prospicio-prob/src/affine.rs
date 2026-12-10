//! A severity scaled and shifted, `Y = scale · X + shift`: `aggregate`'s
//! `10 * lognorm 1 + 20`, with the continuous form kept (#318).

use std::sync::Arc;

use prospicio_core::{Error, Result, StreamRng};

use crate::dist::{Dist, SeverityDist};
use crate::distribution::{Distribution, check_probability};
use crate::severity::Severity;

/// `Y = scale · X + shift` for a severity `X` that is not negative,
/// `scale > 0` and any finite `shift`.
///
/// Its distribution function is `F((y − shift) / scale)`, and its layer
/// moments come from the inner severity's: below `shift` the survival is 1,
/// and above it `S_Y(y) = S_X((y − shift) / scale)`, so a layer of `Y` is a
/// length plus `scale` times a layer of `X`.
///
/// With a negative shift `Y` can be negative (a lognormal or a gamma with
/// its origin below zero), and its support starts at
/// [`lower_bound`](Distribution::lower_bound). The mean, the variance, the
/// raw moments, the distribution function, the quantiles and the draws are
/// those of `Y` as it is. So are [`lev`](Severity::lev) and
/// [`stop_loss`](Severity::stop_loss) at any argument, negative or not:
/// `lev(l) = shift + scale · lev_X((l − shift) / scale)`, which is `l`
/// below the support, and `lev(l) + stop_loss(l) = mean()`, so the tail
/// value at risk holds where the quantile is negative. A layer attaches at
/// zero or above: a negative attachment is read as zero, as it always was
/// here and as the generalised Pareto reads it, the layer from zero pays
/// the positive part of `Y`, and
/// `layer(l, a) = lev(a + l) − lev(a)` for `a >= 0` (`lev(0)` is then
/// negative). What needs a loss from zero up refuses such a severity
/// ([`Distribution::require_non_negative`]): a truncation, policy limits,
/// another `Affine` over it, and a discretisation onto a grid.
///
/// ```
/// use prospicio_prob::{Affine, Dist, Distribution, Lognormal, Severity, SeverityDist};
///
/// let x = Lognormal::new(0.0, 1.0).unwrap();
/// let y = Affine::new(SeverityDist::try_from(Dist::from(x)).unwrap(), 10.0, 20.0).unwrap();
/// assert!((y.mean() - (10.0 * x.mean() + 20.0)).abs() < 1e-9);
/// assert!((y.layer(30.0, 40.0) - 10.0 * x.layer(3.0, 2.0)).abs() < 1e-9);
///
/// // A lognormal whose origin is at -100.
/// let z = Affine::new(SeverityDist::try_from(Dist::from(x)).unwrap(), 1.0, -100.0).unwrap();
/// assert_eq!(z.lower_bound(), -100.0);
/// assert_eq!(z.lev(-150.0), -150.0);
/// assert!((z.lev(-50.0) + z.stop_loss(-50.0) - z.mean()).abs() < 1e-12);
/// ```
#[derive(Debug, Clone)]
pub struct Affine {
    inner: SeverityDist,
    scale: f64,
    shift: f64,
}

impl Affine {
    /// `scale · X + shift`, `scale` finite and positive, `shift` finite, of
    /// either sign. Fails for an `inner` that can be negative itself (an
    /// `Affine` with a negative shift, a generalised Pareto from a negative
    /// location): give one `Affine` the whole shift.
    pub fn new(inner: SeverityDist, scale: f64, shift: f64) -> Result<Self> {
        if !(scale.is_finite() && scale > 0.0) {
            return Err(Error::InvalidParameter {
                name: "scale",
                value: scale,
                reason: "must be finite and positive",
            });
        }
        if !shift.is_finite() {
            return Err(Error::InvalidParameter {
                name: "shift",
                value: shift,
                reason: "must be finite",
            });
        }
        // The layers below take the survival as 1 below the shift.
        inner.require_non_negative("inner")?;
        Ok(Self {
            inner,
            scale,
            shift,
        })
    }

    /// The severity before scaling and shifting.
    pub fn inner(&self) -> &SeverityDist {
        &self.inner
    }

    /// The scale.
    pub fn scale(&self) -> f64 {
        self.scale
    }

    /// The shift.
    pub fn shift(&self) -> f64 {
        self.shift
    }

    /// The part of `[a, b]` below the shift, where `S_Y = 1`, and the part
    /// above it as `(lo, hi)`.
    fn split(&self, a: f64, b: f64) -> (f64, f64, f64) {
        let below = (b.min(self.shift) - a).max(0.0);
        (below, a.max(self.shift), b)
    }
}

impl From<Affine> for Dist {
    fn from(t: Affine) -> Self {
        Self::Affine(Arc::new(t))
    }
}

impl Distribution for Affine {
    fn mean(&self) -> f64 {
        self.scale * self.inner.mean() + self.shift
    }

    fn variance(&self) -> f64 {
        self.scale * self.scale * self.inner.variance()
    }

    fn cdf(&self, x: f64) -> f64 {
        self.inner.cdf((x - self.shift) / self.scale)
    }

    fn survival(&self, x: f64) -> f64 {
        self.inner.survival((x - self.shift) / self.scale)
    }

    fn quantile(&self, p: f64) -> Result<f64> {
        check_probability(p)?;
        Ok(self.scale * self.inner.quantile(p)? + self.shift)
    }

    fn sample_one(&self, rng: &mut StreamRng) -> f64 {
        self.scale * self.inner.sample_one(rng) + self.shift
    }

    fn sample(&self, rng: &mut StreamRng, n: usize) -> Vec<f64> {
        self.inner
            .sample(rng, n)
            .into_iter()
            .map(|x| self.scale * x + self.shift)
            .collect()
    }

    fn is_parallel_safe(&self) -> bool {
        self.inner.is_parallel_safe()
    }

    /// The inner severity's, scaled and shifted: negative under a negative
    /// shift, unless the inner severity starts far enough above zero.
    fn lower_bound(&self) -> f64 {
        self.scale * self.inner.lower_bound() + self.shift
    }
}

impl Severity for Affine {
    /// `E[min(Y, limit)]` of the loss as it is. Under a negative shift it
    /// is `shift + scale · lev_X(t)` with `t = (limit − shift) / scale`,
    /// and the limit itself where no loss lies below it.
    fn lev(&self, limit: f64) -> f64 {
        if limit.is_nan() {
            return f64::NAN;
        }
        if self.shift < 0.0 {
            let t = (limit - self.shift) / self.scale;
            if t <= 0.0 {
                return limit;
            }
            return self.shift + self.scale * self.inner.lev(t);
        }
        if limit <= 0.0 {
            return limit;
        }
        self.layer(limit, 0.0)
    }

    /// `E[(Y − retention)⁺]` of the loss as it is. Under a negative shift
    /// it is `scale · stop_loss_X(t)` with `t = (retention − shift) / scale`,
    /// from the inner severity's tail, and `mean − retention` where no loss
    /// lies below the retention.
    fn stop_loss(&self, retention: f64) -> f64 {
        if retention.is_nan() {
            return f64::NAN;
        }
        if self.shift < 0.0 {
            let t = (retention - self.shift) / self.scale;
            if t <= 0.0 {
                return self.mean() - retention;
            }
            return self.scale * self.inner.stop_loss(t);
        }
        if retention <= 0.0 {
            return self.mean() - retention;
        }
        self.layer(f64::INFINITY, retention)
    }

    /// `(min(b, shift) − a)⁺ + scale · layer_X((hi − lo) / scale, (lo − shift) / scale)`,
    /// with a negative attachment read as zero: under a negative shift the
    /// first term is zero and the layer from zero pays the positive part.
    fn layer(&self, limit: f64, attachment: f64) -> f64 {
        if limit.is_nan() || attachment.is_nan() {
            return f64::NAN;
        }
        let a = attachment.max(0.0);
        if let Some(m) = crate::severity::narrow_layer(self, 1, limit, a) {
            return m;
        }
        let (below, lo, hi) = self.split(a, a + limit);
        if hi <= lo {
            return below;
        }
        let s = self.scale;
        below + s * self.inner.layer((hi - lo) / s, (lo - self.shift) / s)
    }

    /// `2 ∫_a^b (y − a) S_Y(y) dy`: `c²` below the shift, and above it
    /// `s² m₂ + 2 (lo − a) s m₁` with `m₁`, `m₂` the inner layer's moments
    /// over `y = shift + s t`.
    fn layer_second_moment(&self, limit: f64, attachment: f64) -> f64 {
        if limit.is_nan() || attachment.is_nan() {
            return f64::NAN;
        }
        let a = attachment.max(0.0);
        if let Some(m) = crate::severity::narrow_layer(self, 2, limit, a) {
            return m;
        }
        let (c, lo, hi) = self.split(a, a + limit);
        if hi <= lo {
            return c * c;
        }
        let s = self.scale;
        let (w, t0) = ((hi - lo) / s, (lo - self.shift) / s);
        let m2 = self.inner.layer_second_moment(w, t0);
        if m2 == f64::INFINITY {
            return f64::INFINITY;
        }
        let mut v = c * c + s * s * m2;
        if lo > a {
            v += 2.0 * (lo - a) * s * self.inner.layer(w, t0);
        }
        v
    }

    /// The inner severity's points and ends, scaled and shifted.
    fn breaks(&self) -> Vec<f64> {
        crate::severity::breaks_and_ends(&self.inner)
            .into_iter()
            .map(|x| self.scale * x + self.shift)
            .collect()
    }

    fn survival_rounding(&self) -> f64 {
        self.inner.survival_rounding()
    }

    /// `E[(sX + b)³] = s³ m₃ + 3 s² b m₂ + 3 s b² m₁ + b³`, infinite when
    /// the inner third moment is (a zero shift would multiply an infinite
    /// lower moment into a NaN).
    fn third_moment(&self) -> Option<f64> {
        let m3 = self.inner.third_moment()?;
        if m3 == f64::INFINITY {
            return Some(f64::INFINITY);
        }
        let (s, b) = (self.scale, self.shift);
        let m1 = self.inner.mean();
        let m2 = self.inner.variance() + m1 * m1;
        Some(s.powi(3) * m3 + 3.0 * s * s * b * m2 + 3.0 * s * b * b * m1 + b.powi(3))
    }

    /// `E[(sX + b)⁴] = s⁴ m₄ + 4 s³ b m₃ + 6 s² b² m₂ + 4 s b³ m₁ + b⁴`,
    /// infinite when the inner fourth moment is, as the third.
    fn fourth_moment(&self) -> Option<f64> {
        let m4 = self.inner.fourth_moment()?;
        if m4 == f64::INFINITY {
            return Some(f64::INFINITY);
        }
        let m3 = self.inner.third_moment()?;
        let (s, b) = (self.scale, self.shift);
        let m1 = self.inner.mean();
        let m2 = self.inner.variance() + m1 * m1;
        Some(
            s.powi(4) * m4
                + 4.0 * s.powi(3) * b * m3
                + 6.0 * s * s * b * b * m2
                + 4.0 * s * b.powi(3) * m1
                + b.powi(4),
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

    /// `∫ S_Y` and `2 ∫ (y − a) S_Y` over a layer by the midpoint rule.
    fn numeric(t: &Affine, a: f64, b: f64) -> (f64, f64) {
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
        for (s, b) in [(1.0, 0.0), (10.0, 20.0), (0.5, 800.0)] {
            let t = Affine::new(g.clone(), s, b).unwrap();
            for (a, top) in [
                (0.0, 300.0),
                (200.0, 1200.0),
                (700.0, 2000.0),
                (0.0, 9000.0),
            ] {
                let (m1, m2) = numeric(&t, a, top);
                let got1 = t.layer(top - a, a);
                let got2 = t.layer_second_moment(top - a, a);
                assert!((got1 - m1).abs() < 1e-6 * m1.max(1.0), "{s} {b} {a} {top}");
                assert!((got2 - m2).abs() < 1e-6 * m2.max(1.0), "{s} {b} {a} {top}");
            }
            assert!((t.lev(1500.0) + t.stop_loss(1500.0) - t.mean()).abs() < 1e-9 * t.mean());
            let m2 = t.layer_second_moment(f64::INFINITY, 0.0);
            assert!((m2 - t.variance() - t.mean().powi(2)).abs() < 1e-9 * m2);
            for p in [0.01, 0.5, 0.99] {
                let y = t.quantile(p).unwrap();
                assert!((t.cdf(y) - p).abs() < 1e-12, "{s} {b} {p}");
            }
        }
    }

    #[test]
    fn moments_and_the_shift() {
        let x = Lognormal::new(0.0, 1.0).unwrap();
        let y = Affine::new(sev(x), 10.0, 20.0).unwrap();
        assert!((y.mean() - (10.0 * x.mean() + 20.0)).abs() < 1e-12);
        assert!((y.variance() - 100.0 * x.variance()).abs() < 1e-9);
        // Below the shift the loss is sure.
        assert_eq!(y.cdf(20.0), 0.0);
        assert_eq!(y.lev(15.0), 15.0);
        assert!((y.layer(10.0, 15.0) - (5.0 + 10.0 * x.lev(0.5))).abs() < 1e-12);
        let m3 = x.third_moment().unwrap();
        let want = 1000.0 * m3
            + 3.0 * 100.0 * 20.0 * (x.variance() + x.mean().powi(2))
            + 3.0 * 10.0 * 400.0 * x.mean()
            + 8000.0;
        assert!((y.third_moment().unwrap() / want - 1.0).abs() < 1e-12);
        let mut r1 = StreamRng::new(3, 0);
        let mut r2 = StreamRng::new(3, 0);
        let d = y.sample(&mut r1, 4);
        let e = x.sample(&mut r2, 4);
        for (a, b) in d.iter().zip(&e) {
            assert!((a - (10.0 * b + 20.0)).abs() < 1e-9);
        }
        // An infinite variance stays infinite.
        let p = Affine::new(sev(Pareto::new(100.0, 1.5).unwrap()), 2.0, 5.0).unwrap();
        assert_eq!(p.layer_second_moment(f64::INFINITY, 0.0), f64::INFINITY);
    }

    #[test]
    fn a_moment_that_diverges_is_infinite_whatever_the_shift() {
        // With a zero shift the lower moments enter with a factor of zero,
        // and zero times an infinite moment is NaN.
        let infinite = Some(f64::INFINITY);
        for shift in [0.0, 5.0] {
            let scaled = |alpha: f64| {
                Affine::new(sev(Pareto::new(100.0, alpha).unwrap()), 2.0, shift).unwrap()
            };
            // No variance, no third moment and no fourth moment in turn.
            assert_eq!(scaled(1.5).third_moment(), infinite, "{shift}");
            assert_eq!(scaled(1.5).fourth_moment(), infinite, "{shift}");
            assert_eq!(scaled(2.5).third_moment(), infinite, "{shift}");
            assert_eq!(scaled(2.5).fourth_moment(), infinite, "{shift}");
            assert!(scaled(3.5).third_moment().unwrap().is_finite());
            assert_eq!(scaled(3.5).fourth_moment(), infinite, "{shift}");
        }
        // E[(2 X)³] = 8 alpha t³ / (alpha - 3) with alpha 3.5 and t 100.
        let y = Affine::new(sev(Pareto::new(100.0, 3.5).unwrap()), 2.0, 0.0).unwrap();
        assert!((y.third_moment().unwrap() / 5.6e7 - 1.0).abs() < 1e-14);
    }

    #[test]
    fn a_layer_third_moment_is_split_at_the_inner_points_scaled_and_shifted() {
        use crate::Mixture;
        // Y = 2 X + 100 for X a Pareto from 100 with index 4.5 or one from
        // 300 with index 5.5, by halves. The layer of Y above 2 d + 100
        // pays 2 (X - d)+, so its third moment is 8 E[(X - d)+³]. For the
        // first Pareto, whose threshold t is at or below d,
        // E[(X - d)+³] = 6 t^alpha d^(3 - alpha) / ((alpha - 1) (alpha - 2) (alpha - 3)),
        // from 3 ∫ (x - d)² (t / x)^alpha dx above d. The second lies above
        // d altogether: E[(X - d)³] = m3 - 3 d m2 + 3 d² m1 - d³ with
        // m_k = alpha t^k / (alpha - k). The survival function of Y bends
        // at 2 * 300 + 100 = 700, inside the range of the integral: without
        // that point the layer from the lower end, 300, was 6e-6 off.
        let mixed = Mixture::from_dists(vec![
            (0.5, sev(Pareto::new(100.0, 4.5).unwrap())),
            (0.5, sev(Pareto::new(300.0, 5.5).unwrap())),
        ]);
        let y = Affine::new(sev(mixed.unwrap()), 2.0, 100.0).unwrap();
        let mut points = y.breaks();
        points.sort_by(f64::total_cmp);
        points.dedup();
        assert_eq!(points, [300.0, 700.0]);
        let (t, a) = (100.0_f64, 4.5_f64);
        for d in [100.0_f64, 120.0, 200.0] {
            let low = 6.0 * t.powf(a) * d.powf(3.0 - a) / ((a - 1.0) * (a - 2.0) * (a - 3.0));
            let m = |k: i32| 5.5 * 300.0_f64.powi(k) / (5.5 - f64::from(k));
            let high = m(3) - 3.0 * d * m(2) + 3.0 * d * d * m(1) - d.powi(3);
            let want = 8.0 * 0.5 * (low + high);
            let got = y.layer_third_moment(f64::INFINITY, 2.0 * d + 100.0);
            assert!(
                (got / want - 1.0).abs() < 1e-12,
                "{d}: {got} against {want}"
            );
        }
    }

    #[test]
    fn rejects_bad_parameters() {
        let g = sev(Gamma::new(2.0, 500.0).unwrap());
        assert!(Affine::new(g.clone(), 0.0, 1.0).is_err());
        assert!(Affine::new(g.clone(), f64::INFINITY, 1.0).is_err());
        // A negative shift is a loss whose origin lies below zero (#1340).
        assert!(Affine::new(g.clone(), 1.0, -1.0).is_ok());
        assert!(Affine::new(g.clone(), 1.0, f64::NEG_INFINITY).is_err());
        assert!(Affine::new(g, 1.0, f64::NAN).is_err());
    }
}

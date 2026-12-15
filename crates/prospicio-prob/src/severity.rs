//! Operations on a loss severity that are exact for parametric (and later
//! discretized) distributions: limited expected values, stop-loss and layers.
//!
//! `Sampled` does not implement [`Severity`]; an estimate from draws is
//! [`crate::Empirical::mean_of`]. See `docs/design/distributions.md`.

use crate::distribution::Distribution;

/// A loss severity with exact limited moments.
///
/// A loss is not negative, with some exceptions whose support starts below
/// zero ([`Distribution::lower_bound`]): an [`Affine`](crate::Affine) with
/// a negative shift, a generalised Pareto from a negative location
/// ([`Gpd::shifted`](crate::evt::Gpd::shifted)) and a
/// [`Kappa`](crate::Kappa) whose parameters put its finite lower end below
/// zero, a [`Custom`](crate::Custom) law with signed support, and a
/// mixture that holds one. For those too, `lev` and `stop_loss`
/// are of the loss as it is, and a layer from zero pays the positive part
/// of the loss. What needs a loss from zero up refuses them
/// ([`Distribution::require_non_negative`]).
///
/// The first three methods are related by `lev(d) + stop_loss(d) = mean()`
/// and, for an attachment that is not negative,
/// `layer(l, a) = stop_loss(a) - stop_loss(a + l)`. A layer attaches at
/// zero or above. At a negative attachment the families differ: those with
/// closed limited moments, the generalised Pareto, the kappa, `Affine`,
/// `Truncated` and policy limits read it as zero in every layer method, while the
/// lognormal, a size-of-loss table, a grid, an ogive and a cdf-only custom severity
/// take the first layer moment from the attachment given. Implementations should
/// compute `stop_loss` directly rather than as `mean() - lev(d)`, which
/// loses all precision for retentions far in the tail.
pub trait Severity: Distribution {
    /// Limited expected value `E[min(X, limit)]`.
    ///
    /// A limit at or below the lower end of the support gives the limit
    /// itself (`limit <= 0` for a loss that is never below 0), and
    /// `limit = +inf` gives the mean.
    fn lev(&self, limit: f64) -> f64;

    /// Expected excess over a retention, `E[max(X - retention, 0)]`:
    /// `mean() - retention` at or below the lower end of the support.
    fn stop_loss(&self, retention: f64) -> f64 {
        if retention.is_nan() {
            return f64::NAN;
        }
        self.mean() - self.lev(retention)
    }

    /// Expected loss to the layer `limit` xs `attachment`,
    /// `E[min(max(X - attachment, 0), limit)]`, for an attachment that is
    /// not negative (the trait's doc says what a negative one gives).
    fn layer(&self, limit: f64, attachment: f64) -> f64 {
        if limit.is_nan() || attachment.is_nan() {
            return f64::NAN;
        }
        if let Some(m) = narrow_layer(self, 1, limit, attachment.max(0.0)) {
            return m;
        }
        self.stop_loss(attachment) - self.stop_loss(attachment + limit)
    }

    /// Second moment of the loss to the layer `limit` xs `attachment`,
    /// `E[min(max(X - attachment, 0), limit)^2]`. `limit = +inf` gives the
    /// unlimited layer (infinite if the second moment is).
    fn layer_second_moment(&self, limit: f64, attachment: f64) -> f64;

    /// Variance of the loss to the layer `limit` xs `attachment`.
    fn layer_variance(&self, limit: f64, attachment: f64) -> f64 {
        if limit.is_nan() || attachment.is_nan() {
            return f64::NAN;
        }
        let m = self.layer(limit, attachment);
        self.layer_second_moment(limit, attachment) - m * m
    }

    /// Third moment of the loss to the layer `limit` xs `attachment`,
    /// `E[min(max(X - attachment, 0), limit)^3] = 3 ∫_a^(a+l) (x - a)² S(x) dx`,
    /// by adaptive Gauss–Legendre quadrature of the survival function
    /// (relative accuracy about `1e-10`), on panels that start at the scale
    /// of the loss above `a` and double, so that a finite limit far wider
    /// than that scale keeps its accuracy, piece by piece between the
    /// points of [`Severity::breaks`]. The accuracy does not hold across a
    /// jump that the severity does not list there: the steps of a
    /// [`crate::Grid`] under a wrapper (the grid itself sums over its
    /// points) and whatever a [`crate::Custom`] severity's survival
    /// function does. NaN in either argument gives NaN.
    /// `limit = +inf` gives the unlimited layer, infinite when the third
    /// moment is; `layer_third_moment(u, 0)`
    /// is the limited third moment `E[min(X, u)^3]`.
    ///
    /// ```
    /// use prospicio_prob::{Gamma, Severity};
    ///
    /// // An exponential with mean 2: E[min(X, u)^3] = 6 θ³ P(3, u / θ).
    /// let x = Gamma::new(1.0, 2.0).unwrap();
    /// let u: f64 = 3.0;
    /// let t = u / 2.0;
    /// let want = 48.0 * (1.0 - (-t).exp() * (1.0 + t + t * t / 2.0));
    /// assert!((x.layer_third_moment(u, 0.0) / want - 1.0).abs() < 1e-10);
    /// assert!((x.layer_third_moment(f64::INFINITY, 0.0) / 48.0 - 1.0).abs() < 1e-10);
    /// ```
    fn layer_third_moment(&self, limit: f64, attachment: f64) -> f64 {
        if limit.is_nan() || attachment.is_nan() {
            return f64::NAN;
        }
        if limit <= 0.0 || attachment == f64::INFINITY {
            return 0.0;
        }
        let a = attachment.max(0.0);
        if limit == f64::INFINITY {
            let third = self.third_moment();
            if third == Some(f64::INFINITY) || self.mean() == f64::INFINITY {
                return f64::INFINITY;
            }
            // A ground-up layer pays the positive part of a shifted loss.
            // `quantile(0)` is not the lower end of every support (policy
            // limits below their base's give the base's), so the lower
            // bound is asked as well.
            if a == 0.0
                && let Some(raw) = third
                && raw.is_finite()
                && self.quantile(0.0).is_ok_and(|lower| lower >= 0.0)
                && self.lower_bound() >= 0.0
            {
                return raw;
            }
        }
        // Beyond the support the integrand is zero. The width is clamped
        // directly: `(a + limit) - a` drops a limit below `ulp(a)`.
        let upper = self.quantile(1.0).unwrap_or(f64::INFINITY);
        if a >= upper {
            return 0.0;
        }
        survival_moment(self, 3, a, limit.min(upper - a), Some(self.stop_loss(a)))
    }

    /// The third raw moment `E[X^3]` (not central): `Some(f64::INFINITY)`
    /// when it diverges, `None` when the family has no closed form for it.
    /// Compound moments to third order and the skewness need it.
    fn third_moment(&self) -> Option<f64> {
        None
    }

    /// The fourth raw moment `E[X^4]` (not central): `Some(f64::INFINITY)`
    /// when it diverges, `None` when the family has no closed form for it.
    /// The excess kurtosis needs it ([`crate::Dist::excess_kurtosis`]).
    fn fourth_moment(&self) -> Option<f64> {
        None
    }

    /// The points inside the support at which the survival function jumps
    /// or bends: the atoms at policy limits and at the band averages of a
    /// size-of-loss table, the lower ends of a mixture's later components,
    /// the thresholds of a piecewise Pareto. Empty for a
    /// severity whose survival function is smooth between the ends of its
    /// support, which is the default. The ends themselves (`quantile(0)`
    /// and `quantile(1)`) need not be listed.
    ///
    /// The quadratures of the survival function split their range at these
    /// points and at the ends ([`Severity::layer_third_moment`]), so that no
    /// panel holds one: a rule that takes the integrand as smooth is wrong
    /// across a jump by an amount it cannot see. A severity with a jump or
    /// a bend that it does not list here is integrated across it: a
    /// [`crate::Custom`] one, and a [`crate::Grid`] under a wrapper, whose
    /// steps would be thousands of pieces.
    ///
    /// ```
    /// use prospicio_prob::{Dist, Pareto, PolicyLimits, Severity, SeverityDist};
    ///
    /// let x = SeverityDist::try_from(Dist::from(Pareto::new(100.0, 2.0).unwrap())).unwrap();
    /// let capped = PolicyLimits::new(x, vec![1000.0, 5000.0], vec![3.0, 1.0]).unwrap();
    /// // The two limits, and the Pareto's threshold, where its survival
    /// // function leaves 1.
    /// let mut points = capped.breaks();
    /// points.sort_by(f64::total_cmp);
    /// assert_eq!(points, [100.0, 1000.0, 5000.0]);
    /// ```
    fn breaks(&self) -> Vec<f64> {
        Vec::new()
    }

    /// A bound on the rounding error of the survival function, as a
    /// probability, where it is more than the last digits of a value
    /// computed directly: zero, the default, for a severity whose survival
    /// function is. A [`crate::Truncated`] forms its own as a difference of
    /// two of the inner severity's values over the probability of the
    /// window, which keeps fewer digits the less of the probability above
    /// its lower end the window holds; a wrapper passes on its inner
    /// severity's, and a mixture the largest of its components'.
    ///
    /// The quadratures of the survival function do not halve their panels
    /// to resolve what is below this error
    /// ([`Severity::layer_third_moment`]): without it a window with a
    /// millionth of that probability takes every panel to its depth limit,
    /// hundreds of times the work, for digits that are not there. The
    /// shape statistics count it in the error of their moments
    /// ([`crate::Dist::skewness`]).
    ///
    /// ```
    /// use prospicio_prob::{Dist, Lognormal, Severity, SeverityDist, Truncated};
    ///
    /// let x = SeverityDist::try_from(Dist::from(Lognormal::new(7.0, 1.2).unwrap())).unwrap();
    /// assert_eq!(x.survival_rounding(), 0.0);
    /// // A window 0.01 wide at 1000 holds 6e-6 of the probability above 1000.
    /// let window = Truncated::new(x, 1000.0, 1000.01).unwrap();
    /// let rounding = window.survival_rounding();
    /// assert!(rounding > 1e-11 && rounding < 1e-9);
    /// ```
    fn survival_rounding(&self) -> f64 {
        0.0
    }

    /// Tail value at risk at level `p` in `[0, 1)`, the mean of the worst
    /// `1 − p` of outcomes: `VaR(p) + E[(X − VaR(p))+] / (1 − p)`, with
    /// `VaR(p)` the lower quantile. The formula holds with atoms as well,
    /// splitting an atom at the VaR. Infinite where the mean is.
    ///
    /// ```
    /// use prospicio_prob::{Pareto, Severity};
    ///
    /// // A Pareto's TVaR is its VaR times α / (α − 1).
    /// let p = Pareto::new(100.0, 2.5).unwrap();
    /// let var = 100.0 * 0.01f64.powf(-1.0 / 2.5);
    /// assert!((p.tvar(0.99).unwrap() - var * 2.5 / 1.5).abs() < 1e-9);
    /// ```
    fn tvar(&self, p: f64) -> prospicio_core::Result<f64> {
        if !(0.0..1.0).contains(&p) {
            return Err(prospicio_core::Error::InvalidParameter {
                name: "p",
                value: p,
                reason: "must be in [0, 1)",
            });
        }
        if self.mean() == f64::INFINITY {
            return Ok(f64::INFINITY);
        }
        let var = self.quantile(p)?;
        if p == 0.0 && var == f64::NEG_INFINITY {
            // A law unbounded below would give -inf + inf.
            return Ok(self.mean());
        }
        Ok(var + self.stop_loss(var) / (1.0 - p))
    }
}

impl<T: Severity + ?Sized> Severity for Box<T> {
    fn lev(&self, limit: f64) -> f64 {
        (**self).lev(limit)
    }

    fn stop_loss(&self, retention: f64) -> f64 {
        (**self).stop_loss(retention)
    }

    fn layer(&self, limit: f64, attachment: f64) -> f64 {
        (**self).layer(limit, attachment)
    }

    fn layer_second_moment(&self, limit: f64, attachment: f64) -> f64 {
        (**self).layer_second_moment(limit, attachment)
    }

    fn layer_variance(&self, limit: f64, attachment: f64) -> f64 {
        (**self).layer_variance(limit, attachment)
    }

    fn third_moment(&self) -> Option<f64> {
        (**self).third_moment()
    }

    fn fourth_moment(&self) -> Option<f64> {
        (**self).fourth_moment()
    }

    fn layer_third_moment(&self, limit: f64, attachment: f64) -> f64 {
        (**self).layer_third_moment(limit, attachment)
    }

    fn breaks(&self) -> Vec<f64> {
        (**self).breaks()
    }

    fn survival_rounding(&self) -> f64 {
        (**self).survival_rounding()
    }

    fn tvar(&self, p: f64) -> prospicio_core::Result<f64> {
        (**self).tvar(p)
    }
}

/// `∫_lo^hi f` by Gauss–Legendre panels halved until two levels agree to
/// `1e-12` relative or to `floor` absolute (shared out between the halves),
/// 40 levels deep or after 4096 halvings in all. The floor and the budget
/// stop the halving where rounding noise in `f` leaves nothing to resolve.
/// A NaN or infinite estimate is returned at once.
pub(crate) fn adaptive(f: &dyn Fn(f64) -> f64, lo: f64, hi: f64, floor: f64) -> f64 {
    struct Args<'a> {
        f: &'a dyn Fn(f64) -> f64,
        budget: std::cell::Cell<u32>,
    }
    fn go(args: &Args<'_>, lo: f64, hi: f64, whole: f64, floor: f64, depth: u32) -> f64 {
        let f = args.f;
        let mid = 0.5 * (lo + hi);
        let left = panel(f, lo, mid);
        let right = panel(f, mid, hi);
        let both = left + right;
        if !both.is_finite()
            || depth >= 40
            || args.budget.get() == 0
            || (both - whole).abs() <= 1e-12 * both.abs() + floor + f64::MIN_POSITIVE
        {
            return both;
        }
        args.budget.set(args.budget.get() - 1);
        go(args, lo, mid, left, 0.5 * floor, depth + 1)
            + go(args, mid, hi, right, 0.5 * floor, depth + 1)
    }
    fn panel(f: &dyn Fn(f64) -> f64, lo: f64, hi: f64) -> f64 {
        prospicio_math::integrate::gauss_legendre(|x| Ok::<_, ()>(f(x)), lo, hi).unwrap_or(f64::NAN)
    }
    if lo.is_nan() || hi.is_nan() {
        return f64::NAN;
    }
    if hi <= lo {
        return 0.0;
    }
    let whole = panel(f, lo, hi);
    if !whole.is_finite() {
        return whole;
    }
    let args = Args {
        f,
        budget: std::cell::Cell::new(4096),
    };
    go(&args, lo, hi, whole, floor.max(0.0), 0)
}

/// The points of [`Severity::breaks`] of `d` and the two ends of its
/// support, those that are finite: where its survival function may jump or
/// bend. A wrapper maps its inner severity's through its own transformation.
pub(crate) fn breaks_and_ends<D: Severity + ?Sized>(d: &D) -> Vec<f64> {
    let mut points = d.breaks();
    points.extend([0.0, 1.0].into_iter().filter_map(|p| d.quantile(p).ok()));
    points.retain(|x| x.is_finite());
    points
}

/// `j ∫_0^w u^(j-1) S(a + u) du`, the `j`-th moment of the loss to the layer
/// `w` xs `a` (`w` may be infinite), by quadrature of the survival function
/// on panels that resolve every scale of the loss above `a`.
///
/// The range is split at the points where `S` jumps or bends
/// ([`breaks_and_ends`]) and each piece is integrated on its own
/// ([`survival_piece`]): a panel with such a point inside it can pass the
/// test of its two halves against the whole while it is wrong (an atom just
/// inside the end of a panel lies beyond its outermost nodes). A range
/// without such a point is one piece. The panels are not halved to resolve
/// the rounding error the severity states for its survival function
/// ([`Severity::survival_rounding`]).
pub(crate) fn survival_moment<D: Severity + ?Sized>(
    d: &D,
    j: i32,
    a: f64,
    w: f64,
    excess: Option<f64>,
) -> f64 {
    if a.is_nan() || w.is_nan() {
        return f64::NAN;
    }
    if w <= 0.0 {
        return 0.0;
    }
    // In distance from `a`, strictly inside the range.
    let mut points: Vec<f64> = breaks_and_ends(d)
        .into_iter()
        .filter(|&x| x > a)
        .map(|x| x - a)
        .filter(|&u| u > 0.0 && u < w)
        .collect();
    let noise = d.survival_rounding();
    if points.is_empty() {
        return survival_piece(d, j, a, 0.0, w, excess, noise);
    }
    points.sort_by(f64::total_cmp);
    points.dedup();
    points.push(w);
    let (mut total, mut from) = (0.0, 0.0);
    for to in points {
        // The mean excess is known at `a` alone; a later piece takes its
        // scale from the quantiles above its start.
        let excess = if from == 0.0 { excess } else { None };
        let part = survival_piece(d, j, a, from, to - from, excess, noise);
        if !part.is_finite() {
            return part;
        }
        total += part;
        from = to;
    }
    total
}

/// `j ∫_from^(from + w) u^(j-1) S(a + u) du`, one piece of
/// [`survival_moment`] (`w` may be infinite), on which `S` is smooth.
///
/// A single panel far wider than the scale on which `S` falls places every
/// node where `S` is zero, and returns zero. The panels here start at a
/// fraction of the mean excess over the start of the piece (`excess` over
/// `S` there, when finite) and of the distance to the quantiles at which
/// `S` has fallen to `2^-k` of its value at the start, and double from
/// there ([`decaying_noisy`], with `noise` the rounding error of `S`).
fn survival_piece<D: Distribution + ?Sized>(
    d: &D,
    j: i32,
    a: f64,
    from: f64,
    w: f64,
    excess: Option<f64>,
    noise: f64,
) -> f64 {
    let start = a + from;
    let s_a = d.survival(start);
    if s_a.is_nan() {
        return f64::NAN;
    }
    if s_a <= 0.0 {
        return 0.0;
    }
    let mut cuts = Vec::new();
    for k in [1, 3, 6, 10, 16, 24, 32, 40, 48] {
        let p = 1.0 - s_a * 0.5f64.powi(k);
        if p >= 1.0 {
            break;
        }
        if let Ok(q) = d.quantile(p)
            && q.is_finite()
            && q > start
            && q - start < w
        {
            cuts.push(q - start);
        }
    }
    let mean_excess = excess.map_or(f64::NAN, |e| e / s_a);
    let mut step = cuts.iter().copied().fold(f64::INFINITY, f64::min);
    if mean_excess.is_finite() && mean_excess > 0.0 {
        step = step.min(mean_excess);
    }
    if !step.is_finite() {
        step = if w.is_finite() { w } else { start.max(1.0) };
    }
    let jf = f64::from(j);
    if w == f64::INFINITY {
        // The support is unbounded (`layer_third_moment` clamps to
        // `quantile(1)`), so a survival function that reaches zero has
        // underflowed, which a power-law tail does long before the octaves
        // stop contributing. It is cut at `floor`, still a normal number,
        // and `decaying_faded` carries the octaves on from there.
        let floor = (s_a * 1e-250).max(f64::MIN_POSITIVE);
        let g = |u: f64| {
            let s = d.survival(start + u);
            if s <= floor {
                0.0
            } else {
                jf * (from + u).powi(j - 1) * s
            }
        };
        // Faded rather than cut off: `S` was already near the floor half
        // way back, as it is not where the support ends from a moderate `S`.
        let faded = |u: f64| d.survival(start + 0.5 * u) <= floor * 1e50;
        return decaying_faded(&g, w, step / 4.0, &cuts, &faded, noise);
    }
    let g = |u: f64| {
        let s = d.survival(start + u);
        if s == 0.0 {
            0.0
        } else {
            jf * (from + u).powi(j - 1) * s
        }
    };
    decaying_noisy(&g, w, step / 4.0, &cuts, noise)
}

/// The limited fourth moment `E[min(X, limit)^4]`, as
/// [`Severity::layer_third_moment`] gives the third from the ground up: the
/// closed raw moment at an infinite limit when the family has one, and
/// `4 ∫_0^limit x³ S(x) dx` by quadrature otherwise. Infinite when the
/// moment is.
pub(crate) fn limited_fourth<D: Severity + ?Sized>(d: &D, limit: f64) -> f64 {
    if limit.is_nan() {
        return f64::NAN;
    }
    if limit <= 0.0 {
        return 0.0;
    }
    if limit == f64::INFINITY {
        let fourth = d.fourth_moment();
        if fourth == Some(f64::INFINITY) || d.mean().is_infinite() {
            return f64::INFINITY;
        }
        if let Some(raw) = fourth
            && raw.is_finite()
            && d.quantile(0.0).is_ok_and(|lower| lower >= 0.0)
        {
            return raw;
        }
    }
    let upper = d.quantile(1.0).unwrap_or(f64::INFINITY);
    survival_moment(d, 4, 0.0, limit.min(upper), Some(d.mean()))
}

/// The `j`-th moment of the layer `limit` xs `a` when the layer is narrow
/// against its attachment (`0 < limit < 1e-3 a`), integrated in distance
/// from `a` ([`survival_moment`]); `None` for a wider layer. There `a + limit`
/// drops the low bits of `limit` (all of them below `ulp(a)`), and closed
/// forms in `a` and `a + limit` cancel.
pub(crate) fn narrow_layer<D: Severity + ?Sized>(d: &D, j: i32, limit: f64, a: f64) -> Option<f64> {
    (limit > 0.0 && limit < 1e-3 * a).then(|| survival_moment(d, j, a, limit, Some(d.stop_loss(a))))
}

/// `∫_0^extent g(u) du` for an integrand that vanishes from wherever it first
/// does (a survival function times a power), on panels at `step 2^k` and at
/// `cuts`. An infinite `extent` is followed until the panels stop
/// contributing; an integral that keeps growing is infinite.
///
/// `noise` is the rounding error the integrand is known to carry, as a
/// part of its own size (a distribution function formed as a difference of
/// two nearly equal values), and zero for one right to its last digits:
/// the panels are not halved to resolve what is below that, which would
/// take every panel to its depth limit and give nothing.
pub(crate) fn decaying_noisy(
    g: &dyn Fn(f64) -> f64,
    extent: f64,
    step: f64,
    cuts: &[f64],
    noise: f64,
) -> f64 {
    decaying_with(g, extent, step, cuts, &|_| false, noise)
}

/// [`decaying_noisy`], where on an infinite `extent` an integrand that has
/// `faded` to zero at `u` (rather than ended there) is carried on as a
/// power law: on `S(u) ~ c u^-α` whole octaves fall by `r = 2^(j - α)`, so
/// the octave in which `g` faded is replaced by the geometric series from
/// the octave before it, `o r / (1 - r)`, and `r >= 1` diverges. `noise` is
/// the integrand's relative rounding error ([`decaying_noisy`]; zero for
/// an integrand right to its last digits).
pub(crate) fn decaying_faded(
    g: &dyn Fn(f64) -> f64,
    extent: f64,
    step: f64,
    cuts: &[f64],
    faded: &dyn Fn(f64) -> bool,
    noise: f64,
) -> f64 {
    decaying_with(g, extent, step, cuts, faded, noise)
}

/// The panels behind [`decaying_noisy`] and [`decaying_faded`].
fn decaying_with(
    g: &dyn Fn(f64) -> f64,
    extent: f64,
    step: f64,
    cuts: &[f64],
    faded: &dyn Fn(f64) -> bool,
    noise: f64,
) -> f64 {
    if extent.is_nan() || step.is_nan() {
        return f64::NAN;
    }
    if extent <= 0.0 {
        return 0.0;
    }
    // At most about 2000 doublings across a finite extent.
    let mut step = if step > 0.0 && step.is_finite() {
        step
    } else if extent.is_finite() {
        extent
    } else {
        1.0
    };
    if extent.is_finite() {
        step = step.max(extent * 1e-300).min(extent);
    }
    let mut cuts: Vec<f64> = cuts
        .iter()
        .copied()
        .filter(|&c| c > 0.0 && c < extent)
        .collect();
    cuts.sort_by(f64::total_cmp);
    let mut cuts = cuts.into_iter().peekable();
    let (mut total, mut lo, mut next) = (0.0, 0.0, step);
    let mut octave = 0.0;
    let mut falling = 0;
    let mut last = f64::INFINITY;
    // The last three whole octaves past the cuts, oldest first.
    let mut octaves = [f64::NAN; 3];
    for _ in 0..8192 {
        if lo >= extent {
            return total;
        }
        if extent == f64::INFINITY && !next.is_finite() {
            return f64::INFINITY;
        }
        let mut hi = next.min(extent);
        let span = hi - lo;
        while let Some(&c) = cuts.peek() {
            if c <= lo + 0.0625 * span {
                cuts.next();
            } else if c < hi - 0.0625 * span {
                hi = c;
                break;
            } else {
                break;
            }
        }
        if lo > 0.0 && g(lo) == 0.0 {
            if extent == f64::INFINITY && faded(lo) {
                let [older, before, partial] = octaves;
                let r = before / older;
                if r >= 1.0 - 1e-7 {
                    return f64::INFINITY;
                }
                if r > 0.0 {
                    return total - partial + before * r / (1.0 - r);
                }
            }
            return total;
        }
        // Rounding noise in `g` (a survival function formed as a
        // difference) is about `1e-16` of the integral; resolving it would
        // halve the panel to the depth limit.
        let coarse = prospicio_math::integrate::gauss_legendre(|x| Ok::<_, ()>(g(x)), lo, hi)
            .unwrap_or(f64::NAN);
        let floor = noise.max(1e-13) * total.abs().max(coarse.abs());
        let part = adaptive(g, lo, hi, floor);
        if !part.is_finite() {
            return part;
        }
        total += part;
        octave += part;
        lo = hi;
        while cuts.peek().is_some_and(|&c| c <= lo) {
            cuts.next();
        }
        if hi >= next {
            if extent == f64::INFINITY && cuts.peek().is_none() {
                falling = if octave < last { falling + 1 } else { 0 };
                last = octave;
                octaves = [octaves[1], octaves[2], octave];
                if falling >= 4 && octave <= 1e-17 * total {
                    return total;
                }
            }
            octave = 0.0;
            next *= 2.0;
        }
    }
    if extent == f64::INFINITY {
        f64::INFINITY
    } else {
        total
    }
}

/// Limited moments of a family with closed forms, from which
/// [`severity_from_moments!`] builds the [`Severity`] methods.
///
/// Layer integrals `∫_a^b x^(j-1) S(x) dx` are differences of limited
/// moments `E[min(X, u)^j]` below the pivot (where those are small) and of
/// tail moments `E[X^j; X > u] - u^j S(u)` above it (where limited moments
/// are close to the full moment and would cancel). Without a finite `j`-th
/// moment there is no tail form and limited moments are used throughout.
pub(crate) trait Moments: Distribution {
    /// `E[min(X, u)^j]` for `u >= 0`, `j` in 1 and 2; the full moment
    /// (possibly infinite) at `u = ∞`.
    fn limited(&self, j: i32, u: f64) -> f64;

    /// `E[X^j; X > u] - u^j S(u)` for `u >= 0`, called only when the `j`-th
    /// moment is finite; zero at `u = ∞`.
    fn tail(&self, j: i32, u: f64) -> f64;

    /// Where the layer integral switches from limited to tail moments, or
    /// `None` when the `j`-th moment is infinite.
    fn pivot(&self, j: i32) -> Option<f64>;

    /// `E[X^3]`, infinite when it diverges ([`Severity::third_moment`]).
    fn third(&self) -> f64;

    /// `E[X^4]`, infinite when it diverges, or `None` without a closed form
    /// ([`Severity::fourth_moment`]).
    fn fourth(&self) -> Option<f64> {
        None
    }

    /// `∫_a^b x^(j-1) S(x) dx` for `0 <= a <= b <= ∞`.
    fn partial(&self, j: i32, a: f64, b: f64) -> f64 {
        if b <= a {
            return 0.0;
        }
        let jf = f64::from(j);
        let lim = |u: f64| self.limited(j, u);
        let tail = |u: f64| self.tail(j, u);
        match self.pivot(j) {
            None => (lim(b) - lim(a)) / jf,
            Some(m) if b <= m => (lim(b) - lim(a)) / jf,
            Some(m) if a >= m => (tail(a) - tail(b)) / jf,
            Some(m) => (lim(m) - lim(a) + tail(m) - tail(b)) / jf,
        }
    }
}

/// Implements [`Severity`] for a type that implements [`Moments`].
macro_rules! severity_from_moments {
    ($ty:ty) => {
        impl $crate::severity::Severity for $ty {
            fn lev(&self, limit: f64) -> f64 {
                if limit.is_nan() {
                    return f64::NAN;
                }
                use $crate::severity::Moments;
                if limit <= 0.0 {
                    return limit;
                }
                self.limited(1, limit)
            }

            /// From the tail, so it does not cancel against the mean;
            /// infinite with the mean.
            fn stop_loss(&self, retention: f64) -> f64 {
                if retention.is_nan() {
                    return f64::NAN;
                }
                use $crate::severity::Moments;
                if retention <= 0.0 {
                    return $crate::Distribution::mean(self) - retention;
                }
                if self.pivot(1).is_none() {
                    return f64::INFINITY;
                }
                self.tail(1, retention)
            }

            /// `∫_a^(a+l) S(x) dx`.
            fn layer(&self, limit: f64, attachment: f64) -> f64 {
                if limit.is_nan() || attachment.is_nan() {
                    return f64::NAN;
                }
                use $crate::severity::Moments;
                let a = attachment.max(0.0);
                if let Some(m) = $crate::severity::narrow_layer(self, 1, limit, a) {
                    return m;
                }
                self.partial(1, a, a + limit)
            }

            /// `2 ∫_a^b (x - a) S(x) dx` with `b = a + limit`, as
            /// `2 (p2 - a p1)` from the closed forms unless that cancels
            /// (a layer narrow against `a`, or a loss above `a` small
            /// against `a`), when `2 (x - a) S(x)` is integrated directly.
            fn layer_second_moment(&self, limit: f64, attachment: f64) -> f64 {
                if limit.is_nan() || attachment.is_nan() {
                    return f64::NAN;
                }
                use $crate::severity::Moments;
                let a = attachment.max(0.0);
                if let Some(m) = $crate::severity::narrow_layer(self, 2, limit, a) {
                    return m;
                }
                let b = a + limit;
                let p1 = self.partial(1, a, b);
                if p1 == 0.0 {
                    return 0.0;
                }
                let p2 = self.partial(2, a, b);
                if p2 == f64::INFINITY {
                    return f64::INFINITY;
                }
                let excess = p2 - a * p1;
                if excess <= 1e-3 * p2.abs() {
                    let stop = $crate::severity::Severity::stop_loss(self, a);
                    return $crate::severity::survival_moment(self, 2, a, limit, Some(stop));
                }
                2.0 * excess
            }

            fn third_moment(&self) -> Option<f64> {
                Some($crate::severity::Moments::third(self))
            }

            fn fourth_moment(&self) -> Option<f64> {
                $crate::severity::Moments::fourth(self)
            }
        }
    };
}
pub(crate) use severity_from_moments;

#[cfg(test)]
mod tests {
    /// [`super::decaying_noisy`] for an integrand right to its last digits.
    fn decaying(g: &dyn Fn(f64) -> f64, extent: f64, step: f64, cuts: &[f64]) -> f64 {
        super::decaying_noisy(g, extent, step, cuts, 0.0)
    }

    #[test]
    fn decaying_ignores_ulp_sliver_before_doubling_boundary() {
        // On glibc libm, Gamma(1, 2)'s 1 - 2^-16 quantile lands 1 ulp below
        // the doubling boundary 16 * 2 ln 2; a 1-ulp sub-panel used to trip
        // the infinite-tail stopping rule at 47.946102 instead of 48.
        let step = 0.5 * 2.0f64.ln();
        let boundary = step * 64.0;
        let cuts = [
            step * 4.0,
            step * 12.0,
            step * 24.0,
            step * 40.0,
            f64::from_bits(boundary.to_bits() - 1),
            step * 96.0,
        ];
        let got = decaying(
            &|u| 3.0 * u * u * (-0.5 * u).exp(),
            f64::INFINITY,
            step,
            &cuts,
        );
        assert!((got / 48.0 - 1.0).abs() < 1e-12, "{got}");

        // Divergent integral returns +inf once octave boundaries overflow f64.
        let div = decaying(&|u| 1.0 / (1.0 + u).sqrt(), f64::INFINITY, 1.0, &[]);
        assert_eq!(div, f64::INFINITY);
    }

    #[test]
    fn a_stated_rounding_error_bounds_the_work() {
        // exp(-u) with an error of 1e-7 of its size that changes from point
        // to point, as a distribution function formed by a difference has:
        // ∫_0^10 is 1 - exp(-10). Told nothing, the panels are halved to
        // their limits after an agreement the error does not allow; told
        // the error, the same integral takes a small part of the work.
        let calls = std::cell::Cell::new(0u64);
        let g = |u: f64| {
            calls.set(calls.get() + 1);
            (-u).exp() * (1.0 + 1e-7 * (u * 1e9).sin())
        };
        let want = -(-10.0_f64).exp_m1();
        let plain = decaying(&g, 10.0, 1.0, &[]);
        let untold = calls.replace(0);
        let noisy = super::decaying_noisy(&g, 10.0, 1.0, &[], 1e-7);
        let told = calls.get();
        assert!((plain / want - 1.0).abs() < 1e-6 && (noisy / want - 1.0).abs() < 1e-6);
        assert!(told < 2000 && untold > 50 * told, "{told} against {untold}");
        // A smooth integrand is integrated as before, to the last bit.
        let smooth = |u: f64| (-u).exp();
        let same = super::decaying_noisy(&smooth, 10.0, 1.0, &[], 0.0);
        assert_eq!(same.to_bits(), decaying(&smooth, 10.0, 1.0, &[]).to_bits());
    }

    #[test]
    fn the_moments_are_split_at_the_breaks() {
        use crate::{Dist, Distribution, Pareto, PolicyLimits, Severity, SeverityDist};
        // A Pareto from 100 with alpha 2 under limits of 150 and 300 by
        // halves. E[min(X, L)^3] of the Pareto is
        // 100³ (1 + 3 (L / 100 - 1)) = 3 100² L - 2 100³, so the third
        // moment is 1e4 * 1.5 * (150 + 300) - 2e6 = 4.75e6. The integral
        // from zero passes the threshold, where the survival function
        // leaves 1, and the atom at 150.
        let pareto = SeverityDist::try_from(Dist::from(Pareto::new(100.0, 2.0).unwrap()));
        let capped = PolicyLimits::new(pareto.unwrap(), vec![150.0, 300.0], vec![1.0, 1.0]);
        let capped = capped.unwrap();
        let whole = super::survival_moment(&capped, 3, 0.0, 300.0, Some(capped.mean()));
        assert!((whole / 4.75e6 - 1.0).abs() < 1e-13, "{whole}");
        // The same through a box, which forwards the break points.
        let boxed: Box<dyn Severity + Send + Sync> = Box::new(capped);
        assert_eq!(boxed.breaks().len(), 3);
        let again = super::survival_moment(&boxed, 3, 0.0, 300.0, Some(boxed.mean()));
        assert_eq!(again.to_bits(), whole.to_bits());
    }

    /// A uniform loss on `(0, 10]` whose survival function carries an error
    /// of `1e-7` that changes from point to point, as that of a window with
    /// little of the probability does, and which states `stated` as its
    /// rounding error.
    struct Rough {
        calls: std::cell::Cell<u64>,
        stated: f64,
    }

    impl crate::Distribution for Rough {
        fn mean(&self) -> f64 {
            5.0
        }

        fn variance(&self) -> f64 {
            100.0 / 12.0
        }

        fn cdf(&self, x: f64) -> f64 {
            1.0 - self.survival(x)
        }

        fn survival(&self, x: f64) -> f64 {
            self.calls.set(self.calls.get() + 1);
            if x <= 0.0 {
                1.0
            } else if x >= 10.0 {
                0.0
            } else {
                (1.0 - 0.1 * x + 1e-7 * (x * 1e9).sin()).clamp(0.0, 1.0)
            }
        }

        fn quantile(&self, p: f64) -> prospicio_core::Result<f64> {
            Ok(10.0 * p)
        }
    }

    impl crate::Severity for Rough {
        fn lev(&self, limit: f64) -> f64 {
            let u = limit.clamp(0.0, 10.0);
            u - 0.05 * u * u
        }

        fn layer_second_moment(&self, _limit: f64, _attachment: f64) -> f64 {
            f64::NAN
        }

        fn survival_rounding(&self) -> f64 {
            self.stated
        }
    }

    #[test]
    fn a_stated_rounding_of_the_survival_function_bounds_the_work_of_a_moment() {
        use crate::Severity;
        // E[X³] = 10³ / 4 for the uniform loss on (0, 10]. With an error
        // of 1e-7 in the survival function that the severity does not
        // state, the panels are halved to their limits; with four times
        // that stated, as a window states four units in the last place for
        // values right to about one, the third moment takes a small part
        // of the work, also through a box, and is as near.
        let want = 250.0_f64;
        let moment = |stated: f64| {
            let rough = Rough {
                calls: std::cell::Cell::new(0),
                stated,
            };
            let direct = super::survival_moment(&rough, 3, 0.0, 10.0, Some(5.0));
            let calls = rough.calls.replace(0);
            let boxed: Box<dyn Severity> = Box::new(rough);
            assert_eq!(boxed.survival_rounding(), stated);
            let third = boxed.layer_third_moment(10.0, 0.0);
            assert_eq!(third.to_bits(), direct.to_bits());
            (third, calls)
        };
        let (plain, untold) = moment(0.0);
        let (noisy, told) = moment(4e-7);
        assert!((plain / want - 1.0).abs() < 4e-7, "{plain}");
        assert!((noisy / want - 1.0).abs() < 4e-7, "{noisy}");
        assert!(told < 5000 && untold > 50 * told, "{told} against {untold}");
    }
}

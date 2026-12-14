//! Choosing the FFT grid: the bucket size and the number of points.
//!
//! [`recommend_grid`] sizes a 0-based grid for a compound distribution from
//! the frequency and severity alone, as `aggregate`'s `Aggregate.update`
//! does when no `bs` is given (`docs/design/aggregate.md`, "Grid sizing").
//! [`fft_auto`] sizes, discretizes the severity by rounding, and runs the
//! FFT. [`recommend_portfolio_grid`] sizes one grid for several independent
//! units. [`audit_grid`] and [`audit_portfolio_grid`] audit a grid after the
//! fact, as `aggregate`'s `sharpen`: they rebuild the distribution on
//! neighbouring steps and sizes, score each by how well it reproduces the
//! exact moments, and pick the best one that costs no more points (#317).

use prospicio_core::{Error, Result};
use prospicio_prob::{Counting, Distribution, Gamma, Grid, Lognormal, Severity};

use crate::compound::CompoundReport;
use crate::fft::{aliasing_error, compound_pair, fft_scored, fft_with_source};

/// Rounds a bucket size *up* to a "nice" value, as `aggregate`'s
/// `round_bucket`: at 1 and above, the smallest of `{1, 2, 4, 5, 8} × 10^k`
/// at least `bs`; below 1, the smallest power of two at least `bs` (exact in
/// floating point). Every rung is at most twice the one below, so the
/// result is less than `2 bs`.
///
/// ```
/// use prospicio_aggregate::round_bucket;
///
/// assert_eq!(round_bucket(3.4).unwrap(), 4.0);
/// assert_eq!(round_bucket(5.5).unwrap(), 8.0);
/// assert_eq!(round_bucket(2412.0).unwrap(), 4000.0);
/// assert_eq!(round_bucket(0.3).unwrap(), 0.5);
/// ```
pub fn round_bucket(bs: f64) -> Result<f64> {
    if !(bs.is_finite() && bs > 0.0) {
        return Err(Error::InvalidParameter {
            name: "bs",
            value: bs,
            reason: "must be finite and positive",
        });
    }
    if bs >= 1.0 {
        let base = 10f64.powf(bs.log10().floor());
        let m = bs / base;
        for rung in [1.0, 2.0, 4.0, 5.0, 8.0, 10.0] {
            if m <= rung * (1.0 + 1e-9) {
                return Ok(rung * base);
            }
        }
        return Ok(10.0 * base);
    }
    // The largest power of two at most floor(1/bs), inverted.
    let n = (1.0 / bs).floor();
    Ok(2f64.powi(-(n.log2().floor() as i32)))
}

/// The dyadic step of the lattice the `atoms` lie on, `aggregate` 2.1.0's
/// `_dyadic_lattice_step`: with `M` the largest `|x|`, the powers of two
/// `2^-r` are searched from the coarsest at or below `M` down to `2^-depth
/// M`, and at the first where every atom is within `1e-12 M` of a multiple,
/// the step is the greatest common divisor of the multiples times `2^-r`.
/// Returns `(step, residual)`, the residual the largest distance of an
/// atom from its lattice point; `(1, 0)` when every atom is 0; `None` with
/// no atom, an atom not finite, or no dyadic lattice within `depth` levels
/// (decimal atoms such as 0.1 have none). The lattice is linear, 0
/// included.
///
/// ```
/// use prospicio_aggregate::dyadic_lattice_step;
///
/// assert_eq!(dyadic_lattice_step(&[3.0, 6.0, 9.0], 16), Some((3.0, 0.0)));
/// assert_eq!(dyadic_lattice_step(&[0.75, 1.5], 16), Some((0.75, 0.0)));
/// assert_eq!(dyadic_lattice_step(&[1.0, 2.5], 16), Some((0.5, 0.0)));
/// assert_eq!(dyadic_lattice_step(&[0.1, 0.2], 16), None);
/// ```
pub fn dyadic_lattice_step(atoms: &[f64], depth: u32) -> Option<(f64, f64)> {
    if atoms.is_empty() || atoms.iter().any(|x| !x.is_finite()) {
        return None;
    }
    let m = atoms.iter().fold(0.0f64, |a, x| a.max(x.abs()));
    if m == 0.0 {
        return Some((1.0, 0.0));
    }
    let tol = 1e-12 * m;
    let e = m.log2().floor() as i32;
    let r_hi = ((depth as f64 - m.log2()).floor() as i32).min(52 - e);
    for r in -e..=r_hi {
        let scale = 2f64.powi(r);
        let scaled: Vec<f64> = atoms.iter().map(|x| x * scale).collect();
        if scaled.iter().all(|v| (v - v.round()).abs() <= tol * scale) {
            let g = scaled
                .iter()
                .map(|v| v.round().abs() as u64)
                .fold(0u64, gcd);
            let step = g as f64 / scale;
            let residual = atoms
                .iter()
                .zip(&scaled)
                .fold(0.0f64, |a, (x, v)| a.max((x - v.round() / scale).abs()));
            return Some((step, residual));
        }
    }
    None
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// The buckets [`lattice_bucket`] tries for a lattice step `h`, in order,
/// `aggregate` 2.1.0's `_lattice_candidates`: the largest "nice" bucket
/// dividing `h` (a power of two `2^-s` for a step `n / 2^s` with `n` odd;
/// for a whole step the largest `{1, 2, 4, 5, 8} × 10^k` dividing it), then
/// `h` itself when that differs. The nice bucket is preferred, the exact
/// step used only when the nice one would need a larger grid.
///
/// ```
/// use prospicio_aggregate::lattice_candidates;
///
/// assert_eq!(lattice_candidates(3.0), [1.0, 3.0]);
/// assert_eq!(lattice_candidates(0.75), [0.25, 0.75]);
/// assert_eq!(lattice_candidates(1000.0), [1000.0]);
/// ```
pub fn lattice_candidates(h: f64) -> Vec<f64> {
    let nice = if h.fract() != 0.0 {
        // h = n / 2^s with n odd: the power of two 2^-s.
        let mut den = 1.0;
        while (h * den).fract() != 0.0 && den < 2f64.powi(60) {
            den *= 2.0;
        }
        1.0 / den
    } else {
        let n = h as u64;
        let mut best = 1u64;
        let mut k = 1u64;
        while k <= n {
            for rung in [1u64, 2, 4, 5, 8] {
                let v = rung * k;
                if v <= n && n.is_multiple_of(v) && v > best {
                    best = v;
                }
            }
            k = k.saturating_mul(10);
            if k == 0 {
                break;
            }
        }
        best as f64
    };
    if nice == h { vec![h] } else { vec![nice, h] }
}

/// The bucket [`lattice_bucket`] chose for a discrete severity.
#[derive(Debug, Clone, PartialEq)]
pub struct LatticeBucket {
    /// The bucket size.
    pub step: f64,
    /// `2^log2` points hold the extent at `step`.
    pub log2: u32,
    /// The atoms' dyadic lattice step and residual, when they have one.
    pub lattice: Option<(f64, f64)>,
    /// Whether every atom is a multiple of `step`.
    pub on_lattice: bool,
    /// The `log2` the lattice would need at its finest candidate, when
    /// `log2` was too small to hold it.
    pub log2_required: Option<u32>,
    /// Set when the atoms have a lattice the grid misses: `aggregate`'s
    /// `LatticeGridWarning` text.
    pub warning: Option<String>,
}

/// A bucket for a compound distribution of a discrete severity on the
/// `atoms`, covering `extent` within `2^log2` points, `aggregate` 2.1.0's
/// lattice rule: when the atoms lie on a [`dyadic_lattice_step`], the
/// first of its [`lattice_candidates`] whose grid holds the extent within
/// `2^log2` points, so every atom sits on a grid point and the
/// discretization is exact; when none fits, [`round_bucket`]`(extent /
/// (2^log2 - 1))` with a warning naming the `log2` needed (`aggregate`'s
/// `LatticeGridWarning`); without a lattice, that bucket and no warning.
///
/// ```
/// use prospicio_aggregate::lattice_bucket;
///
/// // aggregate: dsev [1000 3000 7000] fits on bs 1000 at log2 9, not 8.
/// let b = lattice_bucket(&[1000.0, 3000.0, 7000.0], 300_000.0, 9).unwrap();
/// assert_eq!((b.step, b.on_lattice, b.warning.is_none()), (1000.0, true, true));
/// let tight = lattice_bucket(&[1000.0, 3000.0, 7000.0], 300_000.0, 8).unwrap();
/// assert_eq!((tight.step, tight.on_lattice, tight.log2_required), (2000.0, false, Some(9)));
/// assert!(tight.warning.unwrap().contains("log2 >= 9"));
/// ```
pub fn lattice_bucket(atoms: &[f64], extent: f64, log2: u32) -> Result<LatticeBucket> {
    if !(1..=30).contains(&log2) {
        return Err(Error::InvalidParameter {
            name: "log2",
            value: f64::from(log2),
            reason: "must be in 1..=30",
        });
    }
    if !(extent.is_finite() && extent > 0.0) {
        return Err(Error::InvalidParameter {
            name: "extent",
            value: extent,
            reason: "must be finite and positive",
        });
    }
    let depth = log2.max(16);
    let lattice = dyadic_lattice_step(atoms, depth);
    let on = |step: f64| {
        atoms
            .iter()
            .all(|x| ((x / step) - (x / step).round()).abs() <= 1e-12 * (x / step).abs().max(1.0))
    };
    if let Some((h, _)) = lattice {
        for c in lattice_candidates(h) {
            let need = need_log2(extent, c).max(1);
            if need <= log2 {
                return Ok(LatticeBucket {
                    step: c,
                    log2: need,
                    lattice,
                    on_lattice: true,
                    log2_required: None,
                    warning: None,
                });
            }
        }
    }
    let step = round_bucket(extent / ((1u64 << log2) - 1) as f64)?;
    let step_log2 = need_log2(extent, step).clamp(1, log2);
    let on_lattice = on(step);
    let (log2_required, warning) = match lattice {
        Some((h, _)) if !on_lattice => {
            let finest = *lattice_candidates(h).last().unwrap_or(&h);
            let need = need_log2(extent, finest);
            (
                Some(need),
                Some(format!(
                    "the severity atoms are on the lattice of step {h} and the grid needs log2 >= \
                     {need} at bs {finest}; log2 {log2} was given, so bs {step} is used and the \
                     atoms do not sit on the grid"
                )),
            )
        }
        _ => (None, None),
    };
    Ok(LatticeBucket {
        step,
        log2: step_log2,
        lattice,
        on_lattice,
        log2_required,
        warning,
    })
}

/// What sized the grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SizingMethod {
    /// A lognormal or gamma fitted to the aggregate's mean and variance, at
    /// probability `p`.
    Moments,
    /// One large claim on a typical bulk, `E[S] - E[X] + q_X(p**)`: at
    /// probability `p` when it reaches past the moment extent (or the
    /// variance is infinite), or at `p_star` when that fits at the same
    /// bucket.
    SingleBigJump,
}

/// The settings [`recommend_grid`] sizes with; the defaults are
/// `aggregate`'s (1.0.1 to 2.1.0, unchanged).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sizing {
    /// The grid has at most `2^log2` points. Default 16.
    pub log2: u32,
    /// Probability of the moment extent. Default `1 - 1e-5`
    /// (`aggregate`'s `bucket_sizing_p`).
    pub p: f64,
    /// Aggregate probability the single big jump covers. Default
    /// `1 - 1e-12` (`aggregate`'s `window_nines`).
    pub p_star: f64,
    /// Floor on the severity tail probability `(1 - p_star) / E[N]` the
    /// single big jump probes, so its quantile stays finite. Default `1e-14`.
    pub tail_floor: f64,
}

impl Default for Sizing {
    fn default() -> Self {
        Self {
            log2: 16,
            p: 1.0 - 1e-5,
            p_star: 1.0 - 1e-12,
            tail_floor: 1e-14,
        }
    }
}

/// A recommended FFT grid and how it was found.
#[derive(Debug, Clone, PartialEq)]
pub struct GridSize {
    /// Number of points below zero. The first point is `-zero_index * step`.
    pub zero_index: usize,
    /// Bucket size, a [`round_bucket`] rung.
    pub step: f64,
    /// Number of points, a power of two at most `2^log2`.
    pub points: usize,
    /// The extent the grid was sized to cover.
    pub extent: f64,
    pub method: SizingMethod,
    /// The moment extent, when the variance is finite.
    pub moment_extent: Option<f64>,
    /// The single-big-jump extent, when the severity quantile it needs is
    /// finite.
    pub jump_extent: Option<f64>,
    /// `min(1, E[N] S_X(top))` at the grid's top `points × step`: roughly
    /// the aggregate probability beyond the grid, from one claim alone. Large
    /// when the single big jump did not fit; raise `log2` then.
    pub tail_estimate: f64,
}

/// A 0-based grid for the compound distribution of `frequency` claims of
/// `severity`, as `aggregate` (1.0.1 to 2.1.0) sizes one when no bucket is given.
///
/// 1. The aggregate mean `E[N] E[X]` and variance
///    `E[N] Var X + Var N E[X]²`; the moment extent is the larger of the
///    lognormal's and the gamma's `p` quantile at that mean and coefficient
///    of variation (`aggregate` fits shifted lognormal and gamma to three
///    moments; [`Severity`] stops at two).
/// 2. The single big jump at the same `p`,
///    `E[S] - E[X] + q_X(1 - (1 - p)/E[N])`, when it is larger: one claim
///    alone then leaves about `1 - p` beyond the grid. (`aggregate` sizes by
///    its three-moment fits only, which reach further on skewed books.)
/// 3. `step = round_bucket(extent / 2^log2)`, and the fewest points
///    `2^k`, `k <= log2`, that cover `extent / step + 1` buckets; when even
///    `2^log2` do not, `step = round_bucket(extent / (2^log2 - 1))`.
/// 4. The single big jump `E[S] - E[X] + q_X(1 - max((1 - p*)/E[N], floor))`,
///    capped at the severity's top: when it reaches past the moment extent
///    and fits at the same step within `2^log2` points, the grid grows to
///    cover it. A far tail never coarsens the step.
/// 5. With an infinite variance, the single big jump at `p` alone sizes
///    the bulk (`aggregate` refuses such books without an explicit step).
///
/// Fails when the mean is not finite and positive (an infinite mean needs
/// a step chosen by hand) or `log2` is not in `1..=30`, and for a severity
/// that can be negative: the grid starts at zero
/// ([`Distribution::require_non_negative`]), as in every function of this
/// module that takes a severity.
///
/// ```
/// use prospicio_aggregate::{Sizing, SizingMethod, recommend_grid};
/// use prospicio_prob::{Gamma, Poisson};
///
/// let g = recommend_grid(&Poisson::new(10.0).unwrap(), &Gamma::new(2.0, 50.0).unwrap(),
///                        &Sizing::default()).unwrap();
/// assert_eq!(g.method, SizingMethod::Moments);
/// assert!(g.points.is_power_of_two() && g.points <= 1 << 16);
/// assert!(g.step * g.points as f64 > g.extent);
/// ```
pub fn recommend_grid<N, X>(frequency: &N, severity: &X, sizing: &Sizing) -> Result<GridSize>
where
    N: Counting + ?Sized,
    X: Severity + ?Sized,
{
    check_sizing(sizing)?;
    severity.require_non_negative("severity")?;
    let en = frequency.mean();
    let mx = severity.mean();
    let mean = en * mx;
    if !(mean.is_finite() && mean > 0.0) {
        return Err(Error::InvalidParameter {
            name: "severity",
            value: mean,
            reason: "the aggregate mean must be finite and positive; choose the step by hand",
        });
    }
    let variance = en * severity.variance() + frequency.variance() * mx * mx;
    let moment_extent = if variance.is_finite() {
        Some(moment_extent(mean, variance, sizing.p)?)
    } else {
        None
    };
    // One big claim at the bulk's own probability: the grid must hold it
    // too, so one claim leaves about 1 - p beyond the top.
    let bulk_jump = jump_extent(en, mx, severity, sizing.p, sizing.tail_floor);
    let jump_extent = jump_extent(en, mx, severity, sizing.p_star, sizing.tail_floor);
    finish(
        moment_extent,
        bulk_jump,
        jump_extent,
        variance,
        sizing,
        |top| (en * severity.survival(top)).min(1.0),
    )
}

/// Choose a two-sided window containing zero, the aggregate mean plus
/// and minus a central normal span at `p`, and a large jump on each side
/// at `p_star`, both alone and on top of the other claims. The span is a
/// sizing heuristic. Inspect the returned grid's moment and tail checks.
///
/// `extent` is the target width. `tail_estimate` counts single jumps beyond
/// either endpoint. A law with zero mean can have a nonzero span.
pub fn recommend_signed_grid<N: Counting + ?Sized, X: Severity + ?Sized>(
    frequency: &N,
    severity: &X,
    sizing: &Sizing,
) -> Result<GridSize> {
    check_sizing(sizing)?;
    if sizing.log2 < 2 || !(sizing.tail_floor > 0.0 && sizing.tail_floor < 0.5) {
        return Err(Error::Data(
            "signed sizing needs log2 >= 2 and tail_floor in (0, 0.5)".into(),
        ));
    }
    let n = frequency.mean();
    let m = severity.mean();
    let mean = n * m;
    if !mean.is_finite() || !m.is_finite() {
        return Err(Error::Data(
            "signed sizing needs a finite severity and compound mean".into(),
        ));
    }
    let variance = n * severity.variance() + frequency.variance() * m * m;
    let z = -prospicio_math::special::norm_quantile(0.5 * (1.0 - sizing.p));
    let span = z * variance.sqrt();
    let mut lo = mean.min(0.0);
    let mut hi = mean.max(0.0);
    let moment_extent = if span.is_finite() {
        lo = lo.min(mean - span);
        hi = hi.max(mean + span);
        Some(hi - lo)
    } else {
        None
    };
    let tail = ((1.0 - sizing.p_star) / (2.0 * n.max(1.0)))
        .max(sizing.tail_floor)
        .max(f64::EPSILON);
    let left = severity.quantile(tail)?;
    let right = severity.quantile(1.0 - tail)?;
    if !(left.is_finite() && right.is_finite() && left <= right) {
        return Err(Error::Data(
            "choose the signed grid explicitly for nonfinite tail quantiles".into(),
        ));
    }
    let bulk = if n >= 1.0 { mean - m } else { 0.0 };
    let jump_lo = left.min(bulk + left).min(0.0);
    let jump_hi = right.max(bulk + right).max(0.0);
    let method = if jump_lo < lo || jump_hi > hi || moment_extent.is_none() {
        SizingMethod::SingleBigJump
    } else {
        SizingMethod::Moments
    };
    lo = lo.min(jump_lo);
    hi = hi.max(jump_hi);
    let extent = hi - lo;
    let cap = 1usize << sizing.log2;
    // Leave a step for each endpoint before rounding the two lengths up.
    let step = if extent == 0.0 {
        1.0
    } else {
        round_bucket(extent / (cap - 2) as f64)?
    };
    if !(step.is_finite() && step > 0.0) {
        return Err(Error::Data(
            "no representable bucket for this signed span".into(),
        ));
    }
    let below = ((-lo / step).ceil() as usize).max(1);
    let above = ((hi / step).ceil() as usize).max(1);
    let need = below + above + 1;
    let points = need.next_power_of_two();
    if points > cap {
        return Err(Error::Data("increase log2 for this signed span".into()));
    }
    let zero_index = below + (points - need) / 2;
    let bottom = -(zero_index as f64) * step;
    let top = (points - 1 - zero_index) as f64 * step;
    let tail_estimate = (n * (severity.cdf(bottom.next_down()) + severity.survival(top))).min(1.0);
    Ok(GridSize {
        step,
        points,
        zero_index,
        extent,
        method,
        moment_extent,
        jump_extent: Some(jump_hi - jump_lo),
        tail_estimate,
    })
}

/// Size, round and compound a signed severity. Both windows use the same
/// step, length and zero point. `report.validation` checks the original law.
pub fn fft_signed_auto<N: Counting + ?Sized, X: Severity + ?Sized>(
    frequency: &N,
    severity: &X,
    sizing: &Sizing,
) -> Result<(Grid, CompoundReport, GridSize)> {
    let size = recommend_signed_grid(frequency, severity, sizing)?;
    let (sev, _) = Grid::rounding_on(severity, size.step, size.points, size.zero_index)?;
    let (grid, report) = crate::fft::fft_window(
        frequency,
        &sev,
        size.points,
        size.zero_index,
        Some(exact_raw(severity)),
        VALIDATION_EPS,
    )?;
    Ok((grid, report, size))
}

/// [`validate_grid`] on a window starting at `-step * zero_index`.
/// Moving mass to either endpoint contributes to the deficit check.
pub fn validate_signed_grid<N: Counting + ?Sized, X: Severity + ?Sized>(
    frequency: &N,
    severity: &X,
    step: f64,
    points: usize,
    zero_index: usize,
    eps: f64,
) -> Result<Validation> {
    if !(eps.is_finite() && eps > 0.0) {
        return Err(Error::InvalidParameter {
            name: "eps",
            value: eps,
            reason: "must be finite and positive",
        });
    }
    let (sev, _) = Grid::rounding_on(severity, step, points, zero_index)?;
    let (_, report) = crate::fft::fft_window(
        frequency,
        &sev,
        points,
        zero_index,
        Some(exact_raw(severity)),
        eps,
    )?;
    Ok(report.validation)
}

/// [`audit_grid`] keeping zero at the same relative position as the
/// candidate length changes. Each cell reports the actual zero index.
pub fn audit_signed_grid<N: Counting + ?Sized, X: Severity + ?Sized>(
    frequency: &N,
    severity: &X,
    step: f64,
    log2: u32,
    zero_index: usize,
    settings: &AuditSettings,
) -> Result<GridAudit> {
    if !(2..=30).contains(&log2) || zero_index == 0 || zero_index >= 1usize << log2 {
        return Err(Error::Data("a signed audit needs log2 in 2..=30 and a zero index inside the grid after its first point".into()));
    }
    if !(settings.eps.is_finite() && settings.eps > 0.0) {
        return Err(Error::InvalidParameter {
            name: "eps",
            value: settings.eps,
            reason: "must be finite and positive",
        });
    }
    let relative = zero_index as f64 / ((1usize << log2) - 1) as f64;
    let exact = exact_raw(severity);
    audit(step, log2, settings, |h, points| {
        let zero_index = ((relative * (points - 1) as f64).round() as usize).clamp(1, points - 1);
        let (sev, _) = Grid::rounding_on(severity, h, points, zero_index)?;
        let (_, report) = crate::fft::fft_window(
            frequency,
            &sev,
            points,
            zero_index,
            Some(exact),
            settings.eps,
        )?;
        Ok(CellBuild {
            zero_index,
            validation: report.validation,
            aliasing_error: report.aliasing_error,
        })
    })
}

/// The larger of the lognormal's and the gamma's `p` quantile with the
/// given mean and variance; the mean itself for a point mass.
fn moment_extent(mean: f64, variance: f64, p: f64) -> Result<f64> {
    if variance <= 0.0 {
        return Ok(mean);
    }
    let cv = variance.sqrt() / mean;
    let ln = Lognormal::from_mean_cv(mean, cv)?.quantile(p)?;
    let ga = Gamma::from_mean_cv(mean, cv)?.quantile(p)?;
    Ok(ln.max(ga))
}

/// `E[S] - E[X] + q_X(p**)` with `1 - p** = max((1 - p)/E[N], floor)`,
/// the quantile capped at the severity's top; `None` without a finite
/// quantile or with fewer than one expected claim.
fn jump_extent<X: Severity + ?Sized>(
    en: f64,
    mx: f64,
    severity: &X,
    p: f64,
    floor: f64,
) -> Option<f64> {
    if !(en.is_finite() && en >= 1.0) {
        return None;
    }
    let tail = ((1.0 - p) / en).max(floor);
    let q = severity.quantile(1.0 - tail).ok()?;
    let top = severity.quantile(1.0).ok().unwrap_or(f64::INFINITY);
    let q = q.min(top);
    q.is_finite().then_some(en * mx - mx + q)
}

/// `(step, log2)` for a 0-based window of width `extent`, as `aggregate`'s
/// `_size`: the resolution `round_bucket(extent / 2^cap)`, then the fewest
/// points that cover it, coarsening to `extent / (2^cap - 1)` when the cap
/// is not enough.
fn size(extent: f64, cap: usize, log2: u32) -> Result<(f64, u32)> {
    if extent <= 0.0 {
        return Ok((1.0, 1));
    }
    let step = round_bucket(extent / cap as f64)?;
    let need = need_log2(extent, step);
    if need <= log2 {
        return Ok((step, need.max(1)));
    }
    Ok((round_bucket(extent / (cap - 1) as f64)?, log2))
}

/// `ceil(log2(span / step + 1))`: the power of two a closed window of
/// width `span` needs at `step`.
fn need_log2(span: f64, step: f64) -> u32 {
    let ratio = (span / step + 1.0).max(1.0);
    if !ratio.is_finite() {
        return u32::MAX;
    }
    ratio.log2().ceil() as u32
}

/// The compound distribution on a grid [`recommend_grid`] chooses: the
/// severity discretized by rounding (`aggregate`'s default) on that step
/// and number of points, then [`crate::fft()`].
///
/// ```
/// use prospicio_aggregate::{Sizing, fft_auto};
/// use prospicio_prob::{Distribution, Lognormal, Poisson};
///
/// let sev = Lognormal::from_mean_cv(100.0, 1.0).unwrap();
/// let (agg, report, size) = fft_auto(&Poisson::new(5.0).unwrap(), &sev, &Sizing::default()).unwrap();
/// assert!(report.aliasing_error < 1e-12);
/// assert!((agg.mean() / 500.0 - 1.0).abs() < 1e-3);
/// assert_eq!(agg.probs().len(), size.points);
/// ```
pub fn fft_auto<N, X>(
    frequency: &N,
    severity: &X,
    sizing: &Sizing,
) -> Result<(Grid, CompoundReport, GridSize)>
where
    N: Counting + ?Sized,
    X: Severity,
{
    let size = recommend_grid(frequency, severity, sizing)?;
    let (sev, _) = Grid::rounding(severity, size.step, size.points)?;
    let (agg, report) = fft_with_source(frequency, &sev, size.points, severity)?;
    Ok((agg, report, size))
}

/// A grid for the sum of independent compound units, as `aggregate`
/// sizes a `Portfolio`: [`recommend_grid`]'s steps on the total. The
/// moment extent is the larger of the lognormal's and the gamma's `p`
/// quantile at the total's mean and variance (the units' added); the
/// single big jump is the largest over the units of the total mean less
/// that unit's severity mean plus its severity quantile, so one large claim
/// on any unit, on a typical rest of the book, fits.
///
/// Each unit is `(frequency, severity)`. Fails as [`recommend_grid`] does,
/// or when there are no units.
///
/// ```
/// use prospicio_aggregate::{Sizing, recommend_portfolio_grid};
/// use prospicio_prob::{Counting, Gamma, Lognormal, Poisson, Severity};
///
/// let (n1, x1) = (Poisson::new(10.0).unwrap(), Gamma::new(2.0, 50.0).unwrap());
/// let (n2, x2) = (Poisson::new(2.0).unwrap(), Lognormal::from_mean_cv(500.0, 2.0).unwrap());
/// let units: [(&dyn Counting, &dyn Severity); 2] = [(&n1, &x1), (&n2, &x2)];
/// let g = recommend_portfolio_grid(&units, &Sizing::default()).unwrap();
/// assert!(g.points.is_power_of_two() && g.step * g.points as f64 > g.extent);
/// ```
pub fn recommend_portfolio_grid(
    units: &[(&dyn Counting, &dyn Severity)],
    sizing: &Sizing,
) -> Result<GridSize> {
    if units.is_empty() {
        return Err(Error::Data("a portfolio needs at least one unit".into()));
    }
    check_sizing(sizing)?;
    let (mut mean, mut variance) = (0.0, 0.0);
    for (n, x) in units {
        x.require_non_negative("severity")?;
        let (en, mx) = (n.mean(), x.mean());
        mean += en * mx;
        variance += en * x.variance() + n.variance() * mx * mx;
    }
    if !(mean.is_finite() && mean > 0.0) {
        return Err(Error::InvalidParameter {
            name: "severity",
            value: mean,
            reason: "the total mean must be finite and positive; choose the step by hand",
        });
    }
    let moment_extent = if variance.is_finite() {
        Some(moment_extent(mean, variance, sizing.p)?)
    } else {
        None
    };
    // One large claim on one unit, the rest of the book at its mean.
    let jump = |p: f64| {
        units
            .iter()
            .filter_map(|(n, x)| {
                let (en, mx) = (n.mean(), x.mean());
                jump_extent(en.max(1.0), mx, *x, p, sizing.tail_floor)
                    .map(|j| j - en.max(1.0) * mx + mean)
            })
            .reduce(f64::max)
    };
    let tail_at = |top: f64| {
        units
            .iter()
            .map(|(n, x)| n.mean() * x.survival(top))
            .sum::<f64>()
            .min(1.0)
    };
    finish(
        moment_extent,
        jump(sizing.p),
        jump(sizing.p_star),
        variance,
        sizing,
        tail_at,
    )
}

fn check_sizing(sizing: &Sizing) -> Result<()> {
    if !(1..=30).contains(&sizing.log2) {
        return Err(Error::InvalidParameter {
            name: "log2",
            value: f64::from(sizing.log2),
            reason: "must be in 1..=30",
        });
    }
    for (name, v) in [("p", sizing.p), ("p_star", sizing.p_star)] {
        if !(v > 0.0 && v < 1.0) {
            return Err(Error::InvalidParameter {
                name,
                value: v,
                reason: "must be in (0, 1)",
            });
        }
    }
    Ok(())
}

/// Steps 3 to 5 of [`recommend_grid`], from the extents.
fn finish(
    moment_extent: Option<f64>,
    bulk_jump: Option<f64>,
    jump_extent: Option<f64>,
    variance: f64,
    sizing: &Sizing,
    tail_at: impl Fn(f64) -> f64,
) -> Result<GridSize> {
    let cap = 1usize << sizing.log2;
    let (base, mut method) = match (moment_extent, bulk_jump) {
        (Some(m), Some(j)) if j > m => (j, SizingMethod::SingleBigJump),
        (Some(m), _) => (m, SizingMethod::Moments),
        (None, Some(j)) => (j, SizingMethod::SingleBigJump),
        (None, None) => {
            return Err(Error::InvalidParameter {
                name: "severity",
                value: variance,
                reason: "infinite variance and no finite severity quantile to size the grid by",
            });
        }
    };
    let (step, mut need) = size(base, cap, sizing.log2)?;
    let mut extent = base;
    if let Some(jump) = jump_extent.filter(|&j| j > base) {
        let k = need_log2(jump, step);
        if k <= sizing.log2 {
            need = need.max(k);
            extent = jump;
            method = SizingMethod::SingleBigJump;
        }
    }
    let points = 1usize << need.max(1);
    let tail_estimate = tail_at(points as f64 * step);
    Ok(GridSize {
        zero_index: 0,
        step,
        points,
        extent,
        method,
        moment_extent,
        jump_extent,
        tail_estimate,
    })
}

/// The settings of [`audit_grid`]; the defaults are `aggregate`'s
/// `sharpen` (1.2.0 to 2.1.0, unchanged).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AuditSettings {
    /// The validation tolerance: a relative moment error of `eps` on a
    /// mean, `10 eps` on a cv and `100 eps` on a skewness scores 1.
    /// Default `1e-4`.
    pub eps: f64,
    /// The power mean that combines the terms. Default 2.
    pub power: f64,
    /// The target score. A center at or below it (and sound) is not
    /// probed; the number of points grows only when no cell at the
    /// center's size or smaller reaches it. Default 0.5.
    pub good_enough: f64,
    /// The line search doubles or halves the step at most this many times
    /// each way. Default 4 (`aggregate`'s `bs_limit = 16`).
    pub max_doublings: u32,
    /// The number of points never grows past `2^log2_cap`. Default 20.
    pub log2_cap: u32,
    /// The row with half the points is searched only when the center has
    /// more than `2^log2_floor`. Default 8.
    pub log2_floor: u32,
}

impl Default for AuditSettings {
    fn default() -> Self {
        Self {
            eps: 1e-4,
            power: 2.0,
            good_enough: 0.5,
            max_doublings: 4,
            log2_cap: 20,
            log2_floor: 8,
        }
    }
}

/// Moment errors in units of their tolerance, `|error| / (k eps)`; `None`
/// for a term whose exact value is not finite or is zero (a symmetric
/// severity's skewness), which no grid can be scored on.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ScoreTerms {
    pub severity_mean: Option<f64>,
    pub severity_cv: Option<f64>,
    pub severity_skew: Option<f64>,
    pub aggregate_mean: Option<f64>,
    pub aggregate_cv: Option<f64>,
    pub aggregate_skew: Option<f64>,
}

impl ScoreTerms {
    fn all(&self) -> [Option<f64>; 6] {
        [
            self.severity_mean,
            self.severity_cv,
            self.severity_skew,
            self.aggregate_mean,
            self.aggregate_cv,
            self.aggregate_skew,
        ]
    }

    /// `(mean u^power)^(1 / power)` over the live terms, the largest for an
    /// infinite power; NaN with none.
    pub fn score(&self, power: f64) -> f64 {
        let live: Vec<f64> = self.all().into_iter().flatten().collect();
        if live.is_empty() {
            return f64::NAN;
        }
        if live.iter().any(|u| u.is_infinite()) {
            return f64::INFINITY;
        }
        if power.is_infinite() {
            return live.iter().copied().fold(0.0, f64::max);
        }
        (live.iter().map(|u| u.powf(power)).sum::<f64>() / live.len() as f64).powf(1.0 / power)
    }
}

/// One grid the audit built.
#[derive(Debug, Clone, PartialEq)]
pub struct GridCell {
    /// Number of points below zero on this candidate window.
    pub zero_index: usize,
    /// Doublings of the step from the center (negative halves it).
    pub d_step: i32,
    /// Change of `log2` from the center.
    pub d_log2: i32,
    pub step: f64,
    pub log2: u32,
    /// The combined score, NaN when the cell failed to build.
    pub score: f64,
    pub terms: ScoreTerms,
    /// Checks on this cell, absent only when the cell failed to build.
    pub validation: Option<Validation>,
    /// Total mass moved from outside the grid to its endpoints.
    pub tail_mass: f64,
    pub aliasing_error: f64,
    /// Mass beyond the grid above `1e-12`: such a cell is chosen only when
    /// no sound one scored.
    pub defective: bool,
    pub selected: bool,
    /// Why the line search stopped here, or why the cell failed.
    pub note: String,
}

/// The cells an audit built and the one it chose.
#[derive(Debug, Clone, PartialEq)]
pub struct GridAudit {
    /// Every cell, the center first.
    pub cells: Vec<GridCell>,
    /// The index of the chosen cell.
    pub selected: usize,
    /// False when the center met the target and nothing was probed.
    pub probed: bool,
    /// True when the chosen cell has more points than the center.
    pub grew: bool,
    /// Why that cell.
    pub reason: String,
}

impl GridAudit {
    /// The chosen cell.
    pub fn best(&self) -> &GridCell {
        &self.cells[self.selected]
    }
}

/// What one cell's build reports.
struct CellBuild {
    zero_index: usize,
    validation: Validation,
    aliasing_error: f64,
}

/// Errors below this are arithmetic dust, as `aggregate`'s
/// `VALIDATION_NOISE`.
const NOISE: f64 = 1e-12;
/// Scores within this factor of the best are a tie, broken by fewer
/// points and then a smaller move (`aggregate`'s `SHARPEN_FALLBACK_SLACK`).
const SLACK: f64 = 1.25;

/// `|error| / (k eps)`: the relative error, absolute when the exact value is
/// within the noise of 0; `None` for an exact value that cannot be scored.
fn term(empirical: f64, exact: f64, k: f64, eps: f64) -> Option<f64> {
    if !(exact.is_finite() && exact.abs() > NOISE) {
        return None;
    }
    let e = empirical / exact - 1.0;
    Some(if e.is_finite() {
        e.abs() / (k * eps)
    } else {
        f64::INFINITY
    })
}

/// Mean, cv and skewness from the first three raw moments.
fn shape(m1: f64, m2: f64, m3: f64) -> (f64, f64, f64) {
    let var = (m2 - m1 * m1).max(0.0);
    let k3 = m3 - 3.0 * m1 * m2 + 2.0 * m1 * m1 * m1;
    (m1, var.sqrt() / m1, k3 / var.powf(1.5))
}

fn raw_moments(g: &Grid) -> (f64, f64, f64) {
    let (mut m1, mut m2, mut m3) = (0.0, 0.0, 0.0);
    for (j, &p) in g.probs().iter().enumerate() {
        let x = g.x(j);
        m1 += x * p;
        m2 += x * x * p;
        m3 += x * x * x * p;
    }
    (m1, m2, m3)
}

/// The exact first three raw moments of a severity: its closed-form third
/// moment, or the quadrature of the unlimited layer's.
pub(crate) fn exact_raw<X: Severity + ?Sized>(x: &X) -> (f64, f64, f64) {
    let m1 = x.mean();
    let m2 = x.variance() + m1 * m1;
    let m3 = x.third_moment().unwrap_or_else(|| {
        // The unlimited layer at attachment zero integrates X_+ cubed.
        // It cannot supply a missing third moment on a signed law.
        if x.require_non_negative("severity").is_ok() {
            x.layer_third_moment(f64::INFINITY, 0.0)
        } else {
            f64::NAN
        }
    });
    (m1, m2, m3)
}

fn severity_terms(t: &mut ScoreTerms, grid: (f64, f64, f64), exact: (f64, f64, f64), eps: f64) {
    let (gm, gc, gs) = shape(grid.0, grid.1, grid.2);
    let (xm, xc, xs) = shape(exact.0, exact.1, exact.2);
    t.severity_mean = term(gm, xm, 1.0, eps);
    t.severity_cv = term(gc, xc, 10.0, eps);
    t.severity_skew = term(gs, xs, 100.0, eps);
}

fn aggregate_terms(t: &mut ScoreTerms, agg: &Grid, exact: (f64, f64, f64), eps: f64) -> f64 {
    let (m1, m2, m3) = raw_moments(agg);
    let (gm, gc, gs) = shape(m1, m2, m3);
    let (mean, var, k3) = exact;
    t.aggregate_mean = term(gm, mean, 1.0, eps);
    t.aggregate_cv = term(gc, var.sqrt() / mean, 10.0, eps);
    t.aggregate_skew = term(gs, k3 / var.powf(1.5), 100.0, eps);
    m1
}

/// Audits the grid `(step, 2^log2)` for `frequency` claims of `severity`,
/// as `aggregate`'s `sharpen` does (1.2.0 to 2.1.0; #317).
///
/// Each cell discretizes the severity by rounding on its step and number
/// of points, runs [`crate::fft()`], and is scored by six moment errors: the
/// severity's and the aggregate's mean, cv and skewness against their exact
/// values, each divided by its tolerance (`eps`, `10 eps`, `100 eps`) and
/// combined by a power mean ([`ScoreTerms::score`]). A score of 1 is
/// `aggregate`'s validation boundary. Small is good.
///
/// 1. A center that scores at or below `good_enough`, with no mass beyond
///    the grid, is kept and nothing else is built.
/// 2. Otherwise the step is doubled until the score stops improving, then
///    halved until it stops improving, at most `max_doublings` times each
///    way, at the center's size and at half of it (above
///    `2^log2_floor`). At a fixed size the score is single-troughed in the
///    step (a larger step buys extent and loses resolution), so the first
///    worse cell ends each walk.
/// 3. The choice is the best sound score among those cells, scores within
///    a factor 1.25 counting as tied and ties going to fewer points, then
///    to a smaller move. Only when that misses the target is the row with
///    twice the points searched (up to `2^log2_cap`), and taken if it
///    reaches it; failing that, the best cell anywhere.
///
/// The exact moments need the severity's third moment: its closed form,
/// or else the quadrature of `E[X³]` (finite for any limited severity).
///
/// ```
/// use prospicio_aggregate::{AuditSettings, audit_grid};
/// use prospicio_prob::{Dist, Lognormal, PolicyLimits, Poisson, SeverityDist};
///
/// // aggregate's `100 claims 1000 xs 0 sev lognorm 100 cv 1.5`, from a step of 1
/// // on 2^13 points: the grid ends at 8,192, short of the book.
/// let ln = SeverityDist::try_from(Dist::from(Lognormal::from_mean_cv(100.0, 1.5).unwrap())).unwrap();
/// let capped = PolicyLimits::new(ln, vec![1000.0], vec![1.0]).unwrap();
/// let audit = audit_grid(&Poisson::new(100.0).unwrap(), &capped, 1.0, 13, &AuditSettings::default())
///     .unwrap();
/// assert_eq!((audit.best().step, audit.best().log2), (4.0, 13));
/// assert!(audit.best().score < 0.5 && audit.cells[0].score > 500.0);
/// ```
pub fn audit_grid<N, X>(
    frequency: &N,
    severity: &X,
    step: f64,
    log2: u32,
    settings: &AuditSettings,
) -> Result<GridAudit>
where
    N: Counting + ?Sized,
    X: Severity,
{
    severity.require_non_negative("severity")?;
    let exact_sev = exact_raw(severity);
    audit(step, log2, settings, |h, points| {
        let (sev, _) = Grid::rounding(severity, h, points)?;
        let (_, report) = fft_scored(frequency, &sev, points, Some(exact_sev), settings.eps)?;
        Ok(CellBuild {
            zero_index: 0,
            validation: report.validation,
            aliasing_error: report.aliasing_error,
        })
    })
}

/// A failure [`validate_grid`] can report.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ValidationFlag {
    /// The discretized severity's mean is more than `eps` from the exact one.
    SeverityMean,
    /// Its cv more than `10 eps`.
    SeverityCv,
    /// Its skewness more than `100 eps`.
    SeveritySkew,
    /// The aggregate's mean more than `eps` from the exact compound mean.
    AggregateMean,
    /// Its cv more than `10 eps`.
    AggregateCv,
    /// Its skewness more than `100 eps`.
    AggregateSkew,
    /// The FFT moved the mean: `|E[A] − E[N] E[X_grid]|` above `1e-5` of
    /// `E[N] E[X_grid]` with no mass beyond the grid (wrap-around).
    Aliasing,
    /// More than `1e-4` of the aggregate lies beyond the grid.
    Defective,
}

impl ValidationFlag {
    /// `aggregate`'s name: `SEV_MEAN`, `SEV_CV`, `SEV_SKEW`, `AGG_MEAN`,
    /// `AGG_CV`, `AGG_SKEW`, `ALIASING` or `DEFECTIVE`.
    pub fn name(self) -> &'static str {
        match self {
            Self::SeverityMean => "SEV_MEAN",
            Self::SeverityCv => "SEV_CV",
            Self::SeveritySkew => "SEV_SKEW",
            Self::AggregateMean => "AGG_MEAN",
            Self::AggregateCv => "AGG_CV",
            Self::AggregateSkew => "AGG_SKEW",
            Self::Aliasing => "ALIASING",
            Self::Defective => "DEFECTIVE",
        }
    }
}

/// The verdict on a compound distribution on a grid, `aggregate` 2.1.0's
/// `valid` and `Validation`: the failures found, empty when the grid is
/// "not unreasonable". A pass does not prove the grid right; a failure says
/// it is suspect.
#[derive(Debug, Clone, PartialEq)]
pub struct Validation {
    /// The failures, in the order of [`ValidationFlag`].
    pub flags: Vec<ValidationFlag>,
    /// The six moment errors in units of their tolerance (above 1 fails).
    pub terms: ScoreTerms,
    /// `|E[A] − E[N] E[X_grid]| / |E[N] E[X_grid]|`, the error the
    /// convolution alone added. Signed grids use the larger of the
    /// absolute compound mean and standard deviation as the scale.
    pub convolution_residual: f64,
    /// Total mass moved from outside the grid to its endpoints.
    pub tail_mass: f64,
    /// The tolerance the terms were scored with.
    pub eps: f64,
}

impl Validation {
    /// Whether no failure is set, `aggregate`'s `Validation.passes`.
    pub fn passes(&self) -> bool {
        self.flags.is_empty()
    }

    /// One line: "not unreasonable", or the failures by `aggregate`'s names.
    pub fn description(&self) -> String {
        if self.passes() {
            "not unreasonable".into()
        } else {
            let names: Vec<&str> = self.flags.iter().map(|f| f.name()).collect();
            format!("fails {}", names.join(", "))
        }
    }
}

/// The validation tolerance `aggregate` uses, `1e-4`.
pub const VALIDATION_EPS: f64 = 1e-4;

/// The verdict on the compound distribution of `frequency` claims of
/// `severity` on the grid `(step, points)`, as `aggregate` 2.1.0's
/// `valid_aggregate` checks a built `Aggregate`: the severity is
/// discretized by rounding and compounded by [`crate::fft()`], and
///
/// - the severity's and the aggregate's mean, cv and skewness on the grid
///   are compared with their exact values at `eps`, `10 eps` and `100 eps`
///   relative (absolute for an exact value within `1e-12` of 0, and not at
///   all for one that is not finite or is 0, a symmetric severity's
///   skewness);
/// - `Aliasing` fails when the aggregate's mean differs from `E[N]` times
///   the discretized severity's mean by more than `1e-5` relative while no
///   mass lies beyond the grid;
/// - `Defective` fails when more than `1e-4` lies beyond the grid.
///
/// The terms are [`audit_grid`]'s, whose scores match `aggregate`'s
/// `sharpen`; [`audit_grid`] then searches for a better grid.
///
/// ```
/// use prospicio_aggregate::{VALIDATION_EPS, validate_grid};
/// use prospicio_prob::{Gamma, Poisson};
///
/// let n = Poisson::new(50.0).unwrap();
/// let x = Gamma::from_mean_cv(10.0, 0.5).unwrap();
/// // A fine grid passes; a coarse one fails on the severity's shape.
/// assert!(validate_grid(&n, &x, 0.5, 1 << 11, VALIDATION_EPS).unwrap().passes());
/// let coarse = validate_grid(&n, &x, 4.0, 1 << 9, VALIDATION_EPS).unwrap();
/// assert!(!coarse.passes() && coarse.description().starts_with("fails"));
/// ```
pub fn validate_grid<N, X>(
    frequency: &N,
    severity: &X,
    step: f64,
    points: usize,
    eps: f64,
) -> Result<Validation>
where
    N: Counting + ?Sized,
    X: Severity,
{
    if !(eps.is_finite() && eps > 0.0) {
        return Err(Error::InvalidParameter {
            name: "eps",
            value: eps,
            reason: "must be finite and positive",
        });
    }
    severity.require_non_negative("severity")?;
    let (sev, _) = Grid::rounding(severity, step, points)?;
    let (_, report) = fft_scored(frequency, &sev, points, Some(exact_raw(severity)), eps)?;
    Ok(report.validation)
}

/// Compare the two grids we already have. Without a separate severity
/// model the supplied discrete law itself is the reference.
pub(crate) fn check_compound<N: Counting + ?Sized>(
    frequency: &N,
    severity: &Grid,
    aggregate: &Grid,
    tail_mass: f64,
    reference: Option<(f64, f64, f64)>,
    eps: f64,
) -> Validation {
    let sev = raw_moments(severity);
    let exact = reference.unwrap_or(sev);
    let mut terms = ScoreTerms::default();
    let predicted = frequency.mean() * sev.0;
    let model = compound_moments_from(frequency, exact);
    if severity.zero_index() > 0 || aggregate.zero_index() > 0 {
        let (a, b, c) = signed_terms(severity, central(sev), central(exact), eps);
        terms.severity_mean = a;
        terms.severity_cv = b;
        terms.severity_skew = c;
        let annual = central(raw_moments(aggregate));
        let (a, b, c) = signed_terms(aggregate, annual, model, eps);
        terms.aggregate_mean = a;
        terms.aggregate_cv = b;
        terms.aggregate_skew = c;
        let sd = compound_moments_from(frequency, sev).1.max(0.0).sqrt();
        let scale = predicted.abs().max(sd);
        return verdict(terms, annual.0 - predicted, scale, tail_mass, eps);
    }
    severity_terms(&mut terms, sev, exact, eps);
    let mean = aggregate_terms(&mut terms, aggregate, model, eps);
    verdict(terms, mean - predicted, predicted.abs(), tail_mass, eps)
}

fn central((m, m2, m3): (f64, f64, f64)) -> (f64, f64, f64) {
    let v = (m2 - m * m).max(0.0);
    (m, v, m3 - 3.0 * m * v - m * m * m)
}

/// Compare the signed mean on the larger of its magnitude and the SD.
/// The CV has no stable denominator at break-even. There the spread check
/// uses SD directly. Compare symmetric skewness in absolute units.
fn signed_terms(
    grid: &Grid,
    (gm, gv, gk): (f64, f64, f64),
    (m, v, k): (f64, f64, f64),
    eps: f64,
) -> (Option<f64>, Option<f64>, Option<f64>) {
    let scaled = |diff: f64, scale: f64, multiplier: f64| {
        if !scale.is_finite() {
            return None;
        }
        if scale == 0.0 {
            return Some(if diff == 0.0 { 0.0 } else { f64::INFINITY });
        }
        Some(diff.abs() / scale / (eps * multiplier))
    };
    let sd = v.max(0.0).sqrt();
    let gsd = gv.max(0.0).sqrt();
    let mean = scaled(gm - m, m.abs().max(sd), 1.0);
    let spread = if !v.is_finite() {
        None
    } else if sd == 0.0 {
        // A deterministic law has no CV to divide by. Check whether
        // it stayed on one atom. Roundoff at distant FFT points can
        // give even a point mass a small positive second moment.
        let concentrated = grid.probs().iter().any(|&p| p >= 1.0 - NOISE);
        Some(if concentrated { 0.0 } else { f64::INFINITY })
    } else if m.abs() <= eps * sd {
        scaled(gsd - sd, sd, 10.0)
    } else {
        term(gsd / gm, sd / m, 10.0, eps)
    };
    let skew = k / sd.powi(3);
    let shape = if skew.is_finite() {
        scaled(gk / gsd.powi(3) - skew, skew.abs().max(1.0), 100.0)
    } else {
        None
    };
    (mean, spread, shape)
}

fn verdict(terms: ScoreTerms, difference: f64, scale: f64, tail_mass: f64, eps: f64) -> Validation {
    let convolution_residual = if scale != 0.0 && scale.is_finite() {
        difference.abs() / scale
    } else if difference == 0.0 {
        0.0
    } else {
        f64::NAN
    };
    let fails = |t: Option<f64>| t.is_some_and(|u| u.is_nan() || u > 1.0);
    let mut flags = Vec::new();
    for (t, f) in [
        (terms.severity_mean, ValidationFlag::SeverityMean),
        (terms.severity_cv, ValidationFlag::SeverityCv),
        (terms.severity_skew, ValidationFlag::SeveritySkew),
        (terms.aggregate_mean, ValidationFlag::AggregateMean),
        (terms.aggregate_cv, ValidationFlag::AggregateCv),
        (terms.aggregate_skew, ValidationFlag::AggregateSkew),
    ] {
        if fails(t) {
            flags.push(f);
        }
    }
    if convolution_residual > 1e-5 && tail_mass <= NOISE {
        flags.push(ValidationFlag::Aliasing);
    }
    if tail_mass > 1e-4 {
        flags.push(ValidationFlag::Defective);
    }
    Validation {
        flags,
        terms,
        convolution_residual,
        tail_mass,
        eps,
    }
}

/// The exact compound mean, variance and third cumulant from the
/// severity's raw moments.
fn compound_moments_from<N: Counting + ?Sized>(
    n: &N,
    (m1, m2, m3): (f64, f64, f64),
) -> (f64, f64, f64) {
    let vx = m2 - m1 * m1;
    let k3x = m3 - 3.0 * m1 * vx - m1 * m1 * m1;
    let (n1, vn, k3n) = (n.mean(), n.variance(), n.third_cumulant());
    (
        n1 * m1,
        n1 * vx + vn * m1 * m1,
        n1 * k3x + 3.0 * vn * m1 * vx + k3n * m1 * m1 * m1,
    )
}

/// [`audit_grid`] for the sum of independent units, each
/// `(frequency, severity)`, on one grid. The severity terms score the
/// claim-weighted mixture of the units' severities (`aggregate`'s total
/// severity), the aggregate terms the total.
///
/// ```
/// use prospicio_aggregate::{AuditSettings, Sizing, audit_portfolio_grid, recommend_portfolio_grid};
/// use prospicio_prob::{Counting, Gamma, Poisson, Severity};
///
/// let (n1, x1) = (Poisson::new(10.0).unwrap(), Gamma::new(2.0, 50.0).unwrap());
/// let (n2, x2) = (Poisson::new(2.0).unwrap(), Gamma::new(0.5, 1000.0).unwrap());
/// let units: [(&dyn Counting, &dyn Severity); 2] = [(&n1, &x1), (&n2, &x2)];
/// let g = recommend_portfolio_grid(&units, &Sizing { log2: 12, ..Sizing::default() }).unwrap();
/// let audit = audit_portfolio_grid(&units, g.step, g.points.trailing_zeros(), &AuditSettings::default())
///     .unwrap();
/// assert!(audit.best().score < 0.5);
/// ```
pub fn audit_portfolio_grid(
    units: &[(&dyn Counting, &dyn Severity)],
    step: f64,
    log2: u32,
    settings: &AuditSettings,
) -> Result<GridAudit> {
    if units.is_empty() {
        return Err(Error::Data("a portfolio needs at least one unit".into()));
    }
    for (_, x) in units {
        x.require_non_negative("severity")?;
    }
    let eps = settings.eps;
    let exact: Vec<(f64, f64, f64)> = units.iter().map(|(_, x)| exact_raw(*x)).collect();
    let claims: f64 = units.iter().map(|(n, _)| n.mean()).sum();
    let mix = |raw: &[(f64, f64, f64)]| {
        let w = |i: usize| units[i].0.mean() / claims;
        raw.iter().enumerate().fold((0.0, 0.0, 0.0), |a, (i, r)| {
            (a.0 + w(i) * r.0, a.1 + w(i) * r.1, a.2 + w(i) * r.2)
        })
    };
    let exact_mix = mix(&exact);
    let total = units
        .iter()
        .zip(&exact)
        .map(|((n, _), &r)| compound_moments_from(*n, r))
        .fold((0.0, 0.0, 0.0), |a, m| (a.0 + m.0, a.1 + m.1, a.2 + m.2));
    audit(step, log2, settings, |h, points| {
        let base = (2 * points).next_power_of_two();
        let mut sev_raw = Vec::with_capacity(units.len());
        let (mut coarse, mut fine) = (vec![1.0; 0], vec![1.0; 0]);
        for (n, x) in units {
            let (sev, _) = Grid::rounding(*x, h, points)?;
            sev_raw.push(raw_moments(&sev));
            let (c, f) = compound_pair(*n, sev.probs(), base);
            coarse = if coarse.is_empty() {
                c
            } else {
                circular(&coarse, &c)
            };
            fine = if fine.is_empty() {
                f
            } else {
                circular(&fine, &f)
            };
        }
        let aliasing_error = aliasing_error(&coarse, &fine, points);
        let (probs, tail_mass) = crate::compound::lump_tail(fine[..points].to_vec());
        let agg = Grid::new(h, probs)?;
        let mut terms = ScoreTerms::default();
        let mixture = mix(&sev_raw);
        severity_terms(&mut terms, mixture, exact_mix, eps);
        let mean = aggregate_terms(&mut terms, &agg, total, eps);
        Ok(CellBuild {
            zero_index: 0,
            validation: verdict(
                terms,
                mean - claims * mixture.0,
                (claims * mixture.0).abs(),
                tail_mass,
                eps,
            ),
            aliasing_error,
        })
    })
}

/// The circular convolution of two buffers of the same length, by FFT.
fn circular(a: &[f64], b: &[f64]) -> Vec<f64> {
    use prospicio_math::fft::{Complex64, RealPlan};
    let len = a.len();
    // Three transforms of one length.
    let mut plan = RealPlan::new(len);
    let half = plan.spectrum_len();
    let mut transform = |v: &[f64]| {
        let mut signal = v.to_vec();
        let mut spectrum = vec![Complex64::new(0.0, 0.0); half];
        plan.forward(&mut signal, &mut spectrum);
        (signal, spectrum)
    };
    let (mut out, mut x) = transform(a);
    let (_, y) = transform(b);
    for (u, v) in x.iter_mut().zip(&y) {
        *u *= v;
    }
    plan.inverse(&mut x, &mut out);
    out.iter_mut().for_each(|p| *p = (*p / len as f64).max(0.0));
    out
}

/// The search of [`audit_grid`], on any build.
fn audit(
    step: f64,
    log2: u32,
    s: &AuditSettings,
    mut build: impl FnMut(f64, usize) -> Result<CellBuild>,
) -> Result<GridAudit> {
    if !(step.is_finite() && step > 0.0) {
        return Err(Error::InvalidParameter {
            name: "step",
            value: step,
            reason: "must be finite and positive",
        });
    }
    if !(1..=30).contains(&log2) || s.log2_cap > 30 {
        return Err(Error::InvalidParameter {
            name: "log2",
            value: f64::from(log2),
            reason: "log2 and log2_cap must be in 1..=30",
        });
    }
    let mut cells: Vec<GridCell> = Vec::new();
    let mut cell = |k: i32, j: i32, cells: &mut Vec<GridCell>| -> f64 {
        let h = step * 2f64.powi(k);
        let l = (log2 as i32 + j) as u32;
        let c = match build(h, 1usize << l) {
            Ok(b) => {
                let score = b.validation.terms.score(s.power);
                GridCell {
                    zero_index: b.zero_index,
                    d_step: k,
                    d_log2: j,
                    step: h,
                    log2: l,
                    score,
                    terms: b.validation.terms,
                    tail_mass: b.validation.tail_mass,
                    aliasing_error: b.aliasing_error,
                    defective: b.validation.tail_mass > NOISE,
                    validation: Some(b.validation),
                    selected: false,
                    note: String::new(),
                }
            }
            Err(e) => GridCell {
                zero_index: 0,
                d_step: k,
                d_log2: j,
                step: h,
                log2: l,
                score: f64::NAN,
                terms: ScoreTerms::default(),
                validation: None,
                tail_mass: f64::NAN,
                aliasing_error: f64::NAN,
                defective: false,
                selected: false,
                note: format!("failed: {e}"),
            },
        };
        let score = c.score;
        cells.push(c);
        score
    };
    let center = cell(0, 0, &mut cells);
    cells[0].note = "center".into();
    if center.is_finite() && center <= s.good_enough && !cells[0].defective {
        cells[0].selected = true;
        cells[0].note = "center; meets the target and is sound, so nothing was probed".into();
        return Ok(GridAudit {
            cells,
            selected: 0,
            probed: false,
            grew: false,
            reason: "the center meets the target".into(),
        });
    }
    let max_k = s.max_doublings as i32;
    let search_row = |cell: &mut dyn FnMut(i32, i32, &mut Vec<GridCell>) -> f64,
                      j: i32,
                      anchor: f64,
                      cells: &mut Vec<GridCell>| {
        for dir in [1i32, -1] {
            let (mut prev, mut k) = (anchor, dir);
            let mut stopped = false;
            while k.abs() <= max_k {
                let score = cell(k, j, cells);
                // A failed cell or anchor (a NaN score) stops the walk too.
                if score.partial_cmp(&prev) != Some(std::cmp::Ordering::Less) {
                    let last = cells.last_mut().expect("a cell was just pushed");
                    if last.note.is_empty() {
                        last.note = "stopped: no better than the previous step".into();
                    }
                    stopped = true;
                    break;
                }
                prev = score;
                k += dir;
            }
            if !stopped {
                cells.last_mut().expect("a cell was just pushed").note =
                    "stopped: step limit reached, still improving".into();
            }
        }
    };
    search_row(&mut cell, 0, center, &mut cells);
    if log2 > s.log2_floor && log2 > 1 {
        let anchor = cell(0, -1, &mut cells);
        search_row(&mut cell, -1, anchor, &mut cells);
    }
    let thrifty = pick(&cells, |_| true);
    let (selected, grew, reason) = match thrifty {
        None => (
            0,
            false,
            "every cell failed, so the center stays".to_string(),
        ),
        Some(i) if cells[i].score <= s.good_enough => (
            i,
            false,
            "the best sound score at the center's size or smaller meets the target".into(),
        ),
        Some(i) if log2 >= s.log2_cap => (
            i,
            false,
            "nothing at the center's size or smaller meets the target, and log2 is at its cap"
                .into(),
        ),
        Some(_) => {
            let anchor = cell(0, 1, &mut cells);
            search_row(&mut cell, 1, anchor, &mut cells);
            match pick(&cells, |c| c.d_log2 == 1 && c.score <= s.good_enough && !c.defective) {
                Some(i) => (
                    i,
                    true,
                    "nothing sound at the center's size or smaller meets the target, so log2 grew by one"
                        .into(),
                ),
                None => {
                    let i = pick(&cells, |_| true).unwrap_or(0);
                    (
                        i,
                        cells[i].d_log2 == 1,
                        "no cell meets the target, so the best was taken; audit again from it to go on"
                            .into(),
                    )
                }
            }
        }
    };
    cells[selected].selected = true;
    Ok(GridAudit {
        cells,
        selected,
        probed: true,
        grew,
        reason,
    })
}

/// The best cell among those `keep` accepts: sound before defective, then
/// within [`SLACK`] of the best score, fewest points, smallest move, best
/// score.
fn pick(cells: &[GridCell], keep: impl Fn(&GridCell) -> bool) -> Option<usize> {
    let finite: Vec<usize> = (0..cells.len())
        .filter(|&i| cells[i].score.is_finite() && keep(&cells[i]))
        .collect();
    let clean: Vec<usize> = finite
        .iter()
        .copied()
        .filter(|&i| !cells[i].defective)
        .collect();
    let pool = if clean.is_empty() { finite } else { clean };
    let best = pool
        .iter()
        .map(|&i| cells[i].score)
        .fold(f64::INFINITY, f64::min);
    pool.into_iter()
        .filter(|&i| cells[i].score <= best * SLACK)
        .min_by(|&a, &b| {
            let (x, y) = (&cells[a], &cells[b]);
            x.log2
                .cmp(&y.log2)
                .then(x.d_step.abs().cmp(&y.d_step.abs()))
                .then(x.score.total_cmp(&y.score))
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use prospicio_prob::{NegativeBinomial, Pareto, Poisson};

    #[test]
    fn round_bucket_matches_aggregate_rungs() {
        // aggregate's docstring cases (1.0.1 to 2.1.0).
        for (x, want) in [
            (1.0, 1.0),
            (1.1, 2.0),
            (2.5, 4.0),
            (9.9, 10.0),
            (13.0, 20.0),
            (457.0, 500.0),
            (57_000.0, 80_000.0),
            (0.1, 0.125),
            (0.5, 0.5),
            (1.0 / 457.0, 1.0 / 256.0),
        ] {
            assert_eq!(round_bucket(x).unwrap(), want, "{x}");
        }
        assert!(round_bucket(0.0).is_err());
    }

    #[test]
    fn heavy_tails_grow_by_the_single_big_jump() {
        // Pareto alpha 1.5: infinite variance, so the jump sizes alone.
        let p = Pareto::new(100.0, 1.5).unwrap();
        let g = recommend_grid(&Poisson::new(20.0).unwrap(), &p, &Sizing::default()).unwrap();
        assert_eq!(g.method, SizingMethod::SingleBigJump);
        assert!(g.moment_extent.is_none());
        assert!(g.step * g.points as f64 > g.extent);
        // A light severity stays on its moments.
        let ga = Gamma::new(5.0, 20.0).unwrap();
        let n = NegativeBinomial::new(4.0, 2.0).unwrap();
        let g = recommend_grid(&n, &ga, &Sizing::default()).unwrap();
        assert_eq!(g.method, SizingMethod::Moments);
        assert!(g.tail_estimate < 1e-10);
    }

    #[test]
    fn fewer_points_when_the_cap_is_not_needed() {
        let g = recommend_grid(
            &Poisson::new(2.0).unwrap(),
            &Gamma::new(2.0, 1.0).unwrap(),
            &Sizing {
                log2: 10,
                ..Sizing::default()
            },
        )
        .unwrap();
        assert!(g.points <= 1 << 10);
        assert!(g.step < 1.0);
        let bad = Sizing {
            log2: 0,
            ..Sizing::default()
        };
        assert!(
            recommend_grid(
                &Poisson::new(2.0).unwrap(),
                &Gamma::new(2.0, 1.0).unwrap(),
                &bad
            )
            .is_err()
        );
    }

    #[test]
    fn a_portfolio_of_one_unit_audits_as_the_unit() {
        let (n, x) = (Poisson::new(20.0).unwrap(), Pareto::new(10.0, 4.5).unwrap());
        let s = AuditSettings::default();
        let one = audit_grid(&n, &x, 0.5, 9, &s).unwrap();
        let units: [(&dyn Counting, &dyn Severity); 1] = [(&n, &x)];
        let book = audit_portfolio_grid(&units, 0.5, 9, &s).unwrap();
        assert_eq!(one.cells.len(), book.cells.len());
        assert_eq!(one.selected, book.selected);
        for (a, b) in one.cells.iter().zip(&book.cells) {
            assert_eq!((a.step, a.log2), (b.step, b.log2));
            assert!(
                (a.score - b.score).abs() <= 1e-6 * a.score.abs().max(1.0),
                "{a:?} {b:?}"
            );
        }
    }

    #[test]
    fn a_sound_center_on_target_is_kept_without_probing() {
        let (n, x) = (Poisson::new(5.0).unwrap(), Pareto::new(10.0, 4.0).unwrap());
        let g = recommend_grid(&n, &x, &Sizing::default()).unwrap();
        let a = audit_grid(
            &n,
            &x,
            g.step,
            g.points.trailing_zeros(),
            &AuditSettings::default(),
        )
        .unwrap();
        if a.cells[0].score <= 0.5 && !a.cells[0].defective {
            assert!(!a.probed && a.cells.len() == 1 && a.selected == 0);
        } else {
            assert!(a.probed && a.cells.len() > 1);
        }
        assert!(audit_grid(&n, &x, -1.0, 10, &AuditSettings::default()).is_err());
        assert!(audit_grid(&n, &x, 1.0, 31, &AuditSettings::default()).is_err());
    }
}

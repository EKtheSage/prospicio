//! Aggregate lane: wrappers over `prospicio_aggregate` for the R `aggregate.R`
//! API (compound distributions and simulated events).

use extendr_api::prelude::*;
use extendr_api::{Error, Result};
use prospicio_aggregate::{
    CompoundMethod, CompoundReport, EventLossTable, EventSet as EventSetInner,
};
use prospicio_prob::{Counting, Severity, SeverityDist};

use crate::distributions::{
    Grid, NegativeBinomial, Poisson, PredictiveDistribution, severity_from_robj,
};
use crate::{row_major, to_r, whole};

/// A claim count accepted by the aggregation functions.
pub(crate) enum AnyCount {
    Poisson(prospicio_prob::Poisson),
    NegativeBinomial(prospicio_prob::NegativeBinomial),
    Binomial(prospicio_prob::Binomial),
    Other(prospicio_prob::count_families::CountDist),
}

impl AnyCount {
    pub(crate) fn from_robj(obj: &Robj) -> Result<Self> {
        if let Ok(n) = <&Poisson>::try_from(obj) {
            return Ok(Self::Poisson(n.inner));
        }
        if let Ok(n) = <&NegativeBinomial>::try_from(obj) {
            return Ok(Self::NegativeBinomial(n.inner));
        }
        if let Ok(n) = <&crate::pareto::Binomial>::try_from(obj) {
            return Ok(Self::Binomial(n.inner));
        }
        if let Ok(n) = <&crate::counts::ClaimCount>::try_from(obj) {
            return Ok(Self::Other(n.inner.clone()));
        }
        Err(Error::Other(
            "frequency must be a poisson_count, negative_binomial_count, binomial_count or \
             claim_count_dist"
                .into(),
        ))
    }

    pub(crate) fn as_counting(&self) -> &(dyn Counting + Sync) {
        match self {
            Self::Poisson(n) => n,
            Self::NegativeBinomial(n) => n,
            Self::Binomial(n) => n,
            Self::Other(n) => n,
        }
    }
}

impl Counting for AnyCount {
    fn pmf(&self, k: u64) -> f64 {
        self.as_counting().pmf(k)
    }
    fn mean(&self) -> f64 {
        self.as_counting().mean()
    }
    fn variance(&self) -> f64 {
        self.as_counting().variance()
    }
    fn panjer_ab(&self) -> Option<(f64, f64)> {
        self.as_counting().panjer_ab()
    }
    fn pgf(&self, z: f64) -> f64 {
        self.as_counting().pgf(z)
    }
    fn pgf_complex(&self, z: (f64, f64)) -> (f64, f64) {
        self.as_counting().pgf_complex(z)
    }
    fn third_moment(&self) -> f64 {
        self.as_counting().third_moment()
    }
    fn third_cumulant(&self) -> f64 {
        self.as_counting().third_cumulant()
    }
}

pub(crate) fn compound_list(r: &CompoundReport) -> List {
    compound_report(r, None)
}

fn compound_report(r: &CompoundReport, size: Option<&prospicio_aggregate::GridSize>) -> List {
    let method = match r.method {
        CompoundMethod::Panjer => "panjer",
        CompoundMethod::Fft => "fft",
    };
    // Keep the original fields first, including sizing at position 8 for compound_auto.
    let mut fields: Vec<(&str, Robj)> = vec![
        ("method", method.into()),
        ("points", (r.points as f64).into()),
        ("tail_mass", r.tail_mass.into()),
        ("aliasing_error", r.aliasing_error.into()),
        ("expected_mean", r.expected_mean.into()),
        ("grid_mean", r.grid_mean.into()),
        ("mean_error", r.mean_error().into()),
    ];
    if let Some(size) = size {
        fields.push(("sizing", grid_size_list(size).into()));
    }
    fields.push(("lower_tail_mass", r.lower_tail_mass.into()));
    fields.push(("validation", validation_list(&r.validation).into()));
    List::from_pairs(fields)
}

/// Compound distribution of `S = X_1 + ... + X_N` on the severity grid's
/// step; `method` is "panjer" or "fft".
#[extendr]
fn compound(
    frequency: Robj,
    severity: Robj,
    points: f64,
    method: &str,
    source: Robj,
    zero_index: f64,
) -> Result<Grid> {
    let n = AnyCount::from_robj(&frequency)?;
    let sev = <&Grid>::try_from(&severity)
        .map_err(|_| Error::Other("severity must be a grid_distribution".into()))?;
    let points = whole(points, "points")? as usize;
    let (inner, report) = match method {
        "panjer" => prospicio_aggregate::panjer(n.as_counting(), &sev.inner, points),
        "fft" if !zero_index.is_nan() => {
            let reference = if source.is_null() {
                None
            } else {
                Some(severity_from_robj(&source)?)
            };
            prospicio_aggregate::fft_on(
                n.as_counting(),
                &sev.inner,
                points,
                whole(zero_index, "zero_index")? as usize,
                reference
                    .as_ref()
                    .map(|x| x as &dyn prospicio_prob::Severity),
            )
        }
        "fft" if !source.is_null() => {
            let reference = severity_from_robj(&source)?;
            prospicio_aggregate::fft_with_source(n.as_counting(), &sev.inner, points, &reference)
        }
        "fft" => prospicio_aggregate::fft(n.as_counting(), &sev.inner, points),
        other => {
            return Err(Error::Other(format!(
                "method must be panjer or fft, got {other}"
            )));
        }
    }
    .map_err(to_r)?;
    Ok(Grid::with_report(inner, compound_list(&report)))
}

fn sizing(log2: f64, p: f64, p_star: f64) -> Result<prospicio_aggregate::Sizing> {
    Ok(prospicio_aggregate::Sizing {
        log2: whole(log2, "log2")? as u32,
        p,
        p_star,
        ..prospicio_aggregate::Sizing::default()
    })
}

fn grid_size_list(g: &prospicio_aggregate::GridSize) -> List {
    let method = match g.method {
        prospicio_aggregate::SizingMethod::Moments => "moments",
        prospicio_aggregate::SizingMethod::SingleBigJump => "single_big_jump",
    };
    list!(
        step = g.step,
        points = g.points as f64,
        extent = g.extent,
        method = method,
        moment_extent = g.moment_extent.unwrap_or(f64::NAN),
        jump_extent = g.jump_extent.unwrap_or(f64::NAN),
        tail_estimate = g.tail_estimate,
        zero_index = g.zero_index as f64,
        origin = -(g.zero_index as f64) * g.step
    )
}

/// `aggregate`'s `round_bucket`, elementwise.
#[extendr]
fn round_bucket_rust(bs: &[f64]) -> Result<Vec<f64>> {
    bs.iter()
        .map(|&b| prospicio_aggregate::round_bucket(b).map_err(to_r))
        .collect()
}

/// The recommended FFT grid as a list.
#[extendr]
fn recommend_grid_rust(
    frequency: Robj,
    severity: Robj,
    log2: f64,
    p: f64,
    p_star: f64,
    signed: bool,
) -> Result<List> {
    let n = AnyCount::from_robj(&frequency)?;
    let sev = crate::distributions::severity_from_robj(&severity)?;
    let control = sizing(log2, p, p_star)?;
    let g = if signed {
        prospicio_aggregate::recommend_signed_grid(n.as_counting(), &sev, &control)
    } else {
        prospicio_aggregate::recommend_grid(n.as_counting(), &sev, &control)
    }
    .map_err(to_r)?;
    Ok(grid_size_list(&g))
}

fn units_from_lists(
    frequencies: &List,
    severities: &List,
) -> Result<Vec<(AnyCount, SeverityDist)>> {
    if frequencies.len() != severities.len() {
        return Err(Error::Other(format!(
            "{} frequencies but {} severities",
            frequencies.len(),
            severities.len()
        )));
    }
    frequencies
        .values()
        .zip(severities.values())
        .map(|(n, x)| Ok((AnyCount::from_robj(&n)?, severity_from_robj(&x)?)))
        .collect()
}

fn unit_refs(units: &[(AnyCount, SeverityDist)]) -> Vec<(&dyn Counting, &dyn Severity)> {
    units
        .iter()
        .map(|(n, x)| (n.as_counting() as &dyn Counting, x as &dyn Severity))
        .collect()
}

/// The recommended FFT grid for a sum of independent units as a list.
#[extendr]
fn recommend_portfolio_grid_rust(
    frequencies: List,
    severities: List,
    log2: f64,
    p: f64,
    p_star: f64,
) -> Result<List> {
    let units = units_from_lists(&frequencies, &severities)?;
    let g = prospicio_aggregate::recommend_portfolio_grid(
        &unit_refs(&units),
        &sizing(log2, p, p_star)?,
    )
    .map_err(to_r)?;
    Ok(grid_size_list(&g))
}

/// `settings` is `eps, power, good_enough, max_doublings, log2_cap, log2_floor`.
fn audit_settings(settings: &[f64]) -> Result<prospicio_aggregate::AuditSettings> {
    let [eps, power, good_enough, doublings, cap, floor] = settings else {
        return Err(Error::Other("the audit takes six settings".into()));
    };
    Ok(prospicio_aggregate::AuditSettings {
        eps: *eps,
        power: *power,
        good_enough: *good_enough,
        max_doublings: whole(*doublings, "max_doublings")? as u32,
        log2_cap: whole(*cap, "log2_cap")? as u32,
        log2_floor: whole(*floor, "log2_floor")? as u32,
    })
}

/// The center: `step` and `log2` when given (NaN when not), else the
/// recommended grid at `log2` (16 when not given).
fn audit_center(
    step: f64,
    log2: f64,
    recommend: impl FnOnce(
        &prospicio_aggregate::Sizing,
    ) -> prospicio_core::Result<prospicio_aggregate::GridSize>,
) -> Result<(f64, u32)> {
    let log2 = if log2.is_nan() {
        16
    } else {
        whole(log2, "log2")? as u32
    };
    if !step.is_nan() {
        return Ok((step, log2));
    }
    let s = prospicio_aggregate::Sizing {
        log2,
        ..prospicio_aggregate::Sizing::default()
    };
    let g = recommend(&s).map_err(to_r)?;
    Ok((g.step, g.points.trailing_zeros()))
}

/// The audit as a list: the cells as columns, the chosen cell's 1-based
/// index, and the verdict.
fn grid_audit_list(a: &prospicio_aggregate::GridAudit) -> List {
    let col = |f: &dyn Fn(&prospicio_aggregate::GridCell) -> f64| -> Vec<f64> {
        a.cells.iter().map(f).collect()
    };
    let term = |f: &dyn Fn(&prospicio_aggregate::ScoreTerms) -> Option<f64>| -> Vec<f64> {
        a.cells
            .iter()
            .map(|c| f(&c.terms).unwrap_or(f64::NAN))
            .collect()
    };
    let cells = list!(
        d_step = col(&|c| f64::from(c.d_step)),
        d_log2 = col(&|c| f64::from(c.d_log2)),
        step = col(&|c| c.step),
        log2 = col(&|c| f64::from(c.log2)),
        score = col(&|c| c.score),
        severity_mean = term(&|t| t.severity_mean),
        severity_cv = term(&|t| t.severity_cv),
        severity_skew = term(&|t| t.severity_skew),
        aggregate_mean = term(&|t| t.aggregate_mean),
        aggregate_cv = term(&|t| t.aggregate_cv),
        aggregate_skew = term(&|t| t.aggregate_skew),
        tail_mass = col(&|c| c.tail_mass),
        aliasing_error = col(&|c| c.aliasing_error),
        defective = a.cells.iter().map(|c| c.defective).collect::<Vec<_>>(),
        selected = a.cells.iter().map(|c| c.selected).collect::<Vec<_>>(),
        note = a.cells.iter().map(|c| c.note.as_str()).collect::<Vec<_>>(),
        zero_index = col(&|c| c.zero_index as f64)
    );
    let b = a.best();
    list!(
        cells = cells,
        selected = (a.selected + 1) as f64,
        step = b.step,
        log2 = f64::from(b.log2),
        score = b.score,
        probed = a.probed,
        grew = a.grew,
        reason = a.reason.as_str(),
        validation = List::from_values(a.cells.iter().map(|c| -> Robj {
            match &c.validation {
                Some(v) => validation_list(v).into(),
                None => ().into(),
            }
        })),
        zero_index = b.zero_index as f64
    )
}

/// `aggregate`'s `sharpen` audit of one compound distribution's grid.
#[extendr]
fn audit_grid_rust(
    frequency: Robj,
    severity: Robj,
    step: f64,
    log2: f64,
    settings: &[f64],
    zero_index: f64,
) -> Result<List> {
    let n = AnyCount::from_robj(&frequency)?;
    let sev = severity_from_robj(&severity)?;
    let s = audit_settings(settings)?;
    let zero = whole(zero_index, "zero_index")? as usize;
    let (step, log2) = audit_center(step, log2, |z| {
        if zero > 0 {
            prospicio_aggregate::recommend_signed_grid(n.as_counting(), &sev, z)
        } else {
            prospicio_aggregate::recommend_grid(n.as_counting(), &sev, z)
        }
    })?;
    let a = if zero > 0 {
        prospicio_aggregate::audit_signed_grid(n.as_counting(), &sev, step, log2, zero, &s)
    } else {
        prospicio_aggregate::audit_grid(n.as_counting(), &sev, step, log2, &s)
    }
    .map_err(to_r)?;
    Ok(grid_audit_list(&a))
}

/// The verdict on a compound distribution on a grid (`aggregate`'s `valid`).
#[extendr]
fn validate_grid_rust(
    frequency: Robj,
    severity: Robj,
    step: f64,
    points: f64,
    eps: f64,
    zero_index: f64,
) -> Result<List> {
    let n = AnyCount::from_robj(&frequency)?;
    let sev = severity_from_robj(&severity)?;
    let points = whole(points, "points")? as usize;
    let zero = whole(zero_index, "zero_index")? as usize;
    let v = if zero > 0 {
        prospicio_aggregate::validate_signed_grid(n.as_counting(), &sev, step, points, zero, eps)
    } else {
        prospicio_aggregate::validate_grid(n.as_counting(), &sev, step, points, eps)
    }
    .map_err(to_r)?;
    Ok(validation_list(&v))
}

fn validation_list(v: &prospicio_aggregate::Validation) -> List {
    let t = &v.terms;
    let terms: Vec<f64> = [
        t.severity_mean,
        t.severity_cv,
        t.severity_skew,
        t.aggregate_mean,
        t.aggregate_cv,
        t.aggregate_skew,
    ]
    .iter()
    .map(|x| x.unwrap_or(f64::NAN))
    .collect();
    let flags: Vec<&str> = v.flags.iter().map(|f| f.name()).collect();
    list!(
        passes = v.passes(),
        flags = flags,
        description = v.description(),
        terms = terms,
        convolution_residual = v.convolution_residual,
        tail_mass = v.tail_mass,
        eps = v.eps
    )
}

/// `c(step, residual)` of the atoms' dyadic lattice, or NULL.
#[extendr]
fn dyadic_lattice_step_rust(atoms: &[f64], depth: f64) -> Result<Robj> {
    let depth = whole(depth, "depth")? as u32;
    Ok(
        match prospicio_aggregate::dyadic_lattice_step(atoms, depth) {
            Some((s, r)) => Robj::from(vec![s, r]),
            None => Robj::from(()),
        },
    )
}

#[extendr]
fn lattice_candidates_rust(h: f64) -> Vec<f64> {
    prospicio_aggregate::lattice_candidates(h)
}

#[extendr]
fn lattice_bucket_rust(atoms: &[f64], extent: f64, log2: f64) -> Result<List> {
    let log2 = whole(log2, "log2")? as u32;
    let b = prospicio_aggregate::lattice_bucket(atoms, extent, log2).map_err(to_r)?;
    Ok(list!(
        step = b.step,
        log2 = b.log2,
        lattice = b.lattice.map(|(s, r)| vec![s, r]).unwrap_or_default(),
        on_lattice = b.on_lattice,
        log2_required = b.log2_required.map_or(f64::NAN, f64::from),
        warning = b.warning.unwrap_or_default()
    ))
}

/// The same audit for a sum of independent units.
#[extendr]
fn audit_portfolio_grid_rust(
    frequencies: List,
    severities: List,
    step: f64,
    log2: f64,
    settings: &[f64],
) -> Result<List> {
    let units = units_from_lists(&frequencies, &severities)?;
    let refs = unit_refs(&units);
    let s = audit_settings(settings)?;
    let (step, log2) = audit_center(step, log2, |z| {
        prospicio_aggregate::recommend_portfolio_grid(&refs, z)
    })?;
    let a = prospicio_aggregate::audit_portfolio_grid(&refs, step, log2, &s).map_err(to_r)?;
    Ok(grid_audit_list(&a))
}

/// The compound distribution by FFT on the recommended grid; its report
/// also holds the grid's sizing under `sizing`.
#[extendr]
fn compound_auto_rust(
    frequency: Robj,
    severity: Robj,
    log2: f64,
    p: f64,
    p_star: f64,
    signed: bool,
) -> Result<Grid> {
    let n = AnyCount::from_robj(&frequency)?;
    let sev = crate::distributions::severity_from_robj(&severity)?;
    let control = sizing(log2, p, p_star)?;
    let (inner, report, size) = if signed {
        prospicio_aggregate::fft_signed_auto(n.as_counting(), &sev, &control)
    } else {
        prospicio_aggregate::fft_auto(n.as_counting(), &sev, &control)
    }
    .map_err(to_r)?;
    Ok(Grid::with_report(
        inner,
        compound_report(&report, Some(&size)),
    ))
}

/// Simulated years of individual losses.
#[extendr]
pub(crate) struct EventSet {
    pub(crate) inner: EventSetInner,
}

#[extendr]
impl EventSet {
    fn to_json(&self) -> String {
        self.inner.to_json()
    }

    fn write_ipc(&self, path: &str) -> Result<()> {
        let file = std::fs::File::create(path).map_err(|e| Error::Other(e.to_string()))?;
        self.inner
            .write_ipc(std::io::BufWriter::new(file))
            .map_err(|e| Error::Other(e.to_string()))
    }

    fn simulate(frequency: Robj, severity: Robj, n_sims: f64, seed: f64) -> Result<Self> {
        let n = AnyCount::from_robj(&frequency)?;
        let sev = severity_from_robj(&severity)?;
        let n_sims = whole(n_sims, "n_sims")? as usize;
        let inner = crate::progress::with_progress(|obs| {
            prospicio_aggregate::simulate_events_observed(
                n.as_counting(),
                &sev,
                n_sims,
                whole(seed, "seed")?,
                obs,
            )
            .map_err(to_r)
        })?;
        Ok(Self { inner })
    }

    /// `n_years` years of a Hawkes process's events with their times.
    #[allow(clippy::too_many_arguments)]
    fn hawkes(
        baseline: f64,
        alpha: f64,
        beta: f64,
        severity: Robj,
        n_years: f64,
        burn_in: f64,
        seed: f64,
    ) -> Result<Self> {
        let h = prospicio_aggregate::Hawkes::new(baseline, alpha, beta).map_err(to_r)?;
        let sev = severity_from_robj(&severity)?;
        let inner = h
            .event_set(
                &sev,
                whole(n_years, "n_years")? as usize,
                burn_in,
                whole(seed, "seed")?,
            )
            .map_err(to_r)?;
        Ok(Self { inner })
    }

    /// Years from a proposal with their likelihood ratios: `list(events,
    /// weights)`. `count` NULL for the count itself, `tail_threshold` NaN
    /// for no tail mixture.
    fn simulate_weighted(
        frequency: Robj,
        severity: Robj,
        n_sims: f64,
        seed: f64,
        count: Robj,
        tail_threshold: f64,
        tail_share: f64,
    ) -> Result<List> {
        let n = AnyCount::from_robj(&frequency)?;
        let q = if count.is_null() {
            None
        } else {
            Some(AnyCount::from_robj(&count)?)
        };
        let sev = severity_from_robj(&severity)?;
        let tail = (!tail_threshold.is_nan()).then_some(prospicio_aggregate::TailMixture {
            threshold: tail_threshold,
            share: tail_share,
        });
        let (inner, w) = prospicio_aggregate::simulate_events_weighted(
            n.as_counting(),
            &sev,
            whole(n_sims, "n_sims")? as usize,
            q.as_ref().map(AnyCount::as_counting),
            tail,
            whole(seed, "seed")?,
        )
        .map_err(to_r)?;
        Ok(list!(events = Self { inner }, weights = w))
    }

    /// `years` is a list of numeric vectors; `sums_insured` and `times`
    /// NULL or lists of the same shape.
    fn from_years(years: List, sums_insured: Robj, seed: f64, times: Robj) -> Result<Self> {
        let to_vecs = |l: &List, what: &str| -> Result<Vec<Vec<f64>>> {
            l.values()
                .map(|v| {
                    v.as_real_vector()
                        .or_else(|| (v.len() == 0).then(Vec::new))
                        .ok_or_else(|| Error::Other(format!("{what} must be numeric vectors")))
                })
                .collect()
        };
        let years = to_vecs(&years, "years")?;
        let shape: Vec<usize> = years.iter().map(Vec::len).collect();
        let mut inner = EventSetInner::from_years(years, whole(seed, "seed")?).map_err(to_r)?;
        if !sums_insured.is_null() {
            let list = List::try_from(sums_insured)
                .map_err(|_| Error::Other("sums_insured must be a list or NULL".into()))?;
            let si = to_vecs(&list, "sums_insured")?;
            if si.iter().map(Vec::len).ne(shape.iter().copied()) {
                return Err(Error::Other(
                    "sums_insured must have the shape of years".into(),
                ));
            }
            inner = inner
                .with_sums_insured(si.into_iter().flatten().collect())
                .map_err(to_r)?;
        }
        if !times.is_null() {
            let list = List::try_from(times)
                .map_err(|_| Error::Other("times must be a list or NULL".into()))?;
            let t = to_vecs(&list, "times")?;
            if t.iter().map(Vec::len).ne(shape.iter().copied()) {
                return Err(Error::Other("times must have the shape of years".into()));
            }
            inner = inner
                .with_times(t.into_iter().flatten().collect())
                .map_err(to_r)?;
        }
        Ok(Self { inner })
    }

    /// Years in long form: `years` from 1 to `n_years`, one per loss;
    /// labels `label_values[[d]]` in dimension `label_dims[d]`, one per row
    /// (none when `label_dims` is empty); `occurrence_ids` NULL or one per
    /// row, NA for a row that is its own occurrence.
    fn from_long(
        years: &[f64],
        losses: &[f64],
        n_years: f64,
        seed: f64,
        label_dims: Vec<String>,
        label_values: List,
        occurrence_ids: Robj,
    ) -> Result<Self> {
        let years = years
            .iter()
            .map(|&y| {
                let y = whole(y, "years")?;
                if y == 0 {
                    return Err(Error::Other("years run from 1".into()));
                }
                Ok(y as usize - 1)
            })
            .collect::<Result<Vec<_>>>()?;
        let (n_years, seed) = (whole(n_years, "n_years")? as usize, whole(seed, "seed")?);
        let ids = occurrence_ids_from(&occurrence_ids)?;
        let inner = if ids.is_some() {
            let labels = if label_dims.is_empty() {
                Vec::new()
            } else {
                labels_from(label_dims, label_values)?
            };
            EventSetInner::from_long_with(&years, losses, n_years, seed, labels, ids)
        } else if label_dims.is_empty() {
            EventSetInner::from_long(&years, losses, n_years, seed)
        } else {
            let labels = labels_from(label_dims, label_values)?;
            EventSetInner::from_long_labeled(&years, losses, labels, n_years, seed)
        }
        .map_err(to_r)?;
        Ok(Self { inner })
    }

    /// A year loss table's columns, checked and expanded: `years` from 1,
    /// `slots` NULL or one per row, `times` NULL or one per row (fractions
    /// of the year), labels as in `from_long`, `n_years` and
    /// `n_sims` NULL for their defaults, `expand` "tile" or "resample",
    /// `unique_by` NULL for every label dimension, the values allowed in
    /// `expected_dims[d]` in `expected_values[[d]]`, `source_hash` NULL or a
    /// string.
    #[allow(clippy::too_many_arguments)]
    fn from_ylt(
        years: &[f64],
        losses: &[f64],
        slots: Robj,
        times: Nullable<Vec<f64>>,
        label_dims: Vec<String>,
        label_values: List,
        n_years: Nullable<f64>,
        n_sims: Nullable<f64>,
        expand: &str,
        seed: f64,
        unique_by: Robj,
        expected_dims: Vec<String>,
        expected_values: List,
        source_hash: Robj,
        losses_negative: bool,
        occurrence_ids: Robj,
    ) -> Result<Self> {
        use prospicio_aggregate::ylt::Expansion;
        let seed = whole(seed, "seed")?;
        let expansion = match expand {
            "tile" => Expansion::Tile,
            "resample" => Expansion::Resample { seed },
            other => {
                return Err(Error::Other(format!(
                    "expand must be \"tile\" or \"resample\", not {other:?}"
                )));
            }
        };
        let has_slots = !slots.is_null();
        let dims = label_dims.clone();
        let ylt = ylt_table(
            years,
            losses,
            slots,
            times,
            label_dims,
            label_values,
            n_years,
            source_hash,
            losses_negative,
            occurrence_ids,
        )?;
        if has_slots {
            let by: Vec<String> = if unique_by.is_null() {
                dims
            } else {
                unique_by
                    .as_string_vector()
                    .ok_or_else(|| Error::Other("unique_by must be character or NULL".into()))?
            };
            ylt.check_unique(&by.iter().map(String::as_str).collect::<Vec<_>>())
                .map_err(to_r)?;
        }
        for (dim, values) in labels_from(expected_dims, expected_values)? {
            ylt.check_values(&dim, &values.iter().map(String::as_str).collect::<Vec<_>>())
                .map_err(to_r)?;
        }
        let n_sims = match n_sims {
            Nullable::NotNull(n) => Some(whole(n, "n_sims")? as usize),
            Nullable::Null => None,
        };
        Ok(Self {
            inner: ylt.events(n_sims, expansion).map_err(to_r)?,
        })
    }

    /// Labels `values[[d]]` in dimension `dims[d]`, one per loss.
    fn with_labels(&self, dims: Vec<String>, values: List) -> Result<Self> {
        let labels = labels_from(dims, values)?;
        Ok(Self {
            inner: self.inner.clone().with_labels(labels).map_err(to_r)?,
        })
    }

    fn label_dims(&self) -> Vec<String> {
        self.inner.label_dims().to_vec()
    }

    /// The label combinations as columns, one character vector per
    /// dimension.
    fn label_combinations(&self) -> List {
        let combinations = self.inner.label_combinations();
        List::from_values((0..self.inner.label_dims().len()).map(|d| {
            Robj::from(
                combinations
                    .iter()
                    .map(|c| c[d].clone())
                    .collect::<Vec<String>>(),
            )
        }))
    }

    /// Year `sim`'s labels (1-based), one character vector per dimension;
    /// empty when there are none.
    fn labels(&self, sim: f64) -> Result<List> {
        let sim = whole(sim, "sim")? as usize;
        if sim == 0 || sim > self.inner.n_sims() {
            return Err(Error::Other(format!(
                "year {sim} out of range for {} simulated years",
                self.inner.n_sims()
            )));
        }
        let Some(year) = self.inner.labels(sim - 1) else {
            return Ok(List::new(0));
        };
        Ok(List::from_values((0..self.inner.label_dims().len()).map(
            |d| Robj::from(year.iter().map(|v| v[d].clone()).collect::<Vec<String>>()),
        )))
    }

    fn with_aggregate_part(&self, part: &PredictiveDistribution) -> Result<Self> {
        Ok(Self {
            inner: self
                .inner
                .clone()
                .with_aggregate_part(&part.inner)
                .map_err(to_r)?,
        })
    }

    fn has_aggregate_part(&self) -> bool {
        self.inner.has_aggregate_part()
    }

    /// Year `sim`'s aggregate part (1-based), one amount per column;
    /// empty without one.
    fn aggregate_part(&self, sim: f64) -> Result<Vec<f64>> {
        let sim = whole(sim, "sim")? as usize;
        if sim == 0 || sim > self.inner.n_sims() {
            return Err(Error::Other(format!(
                "year {sim} out of range for {} simulated years",
                self.inner.n_sims()
            )));
        }
        Ok(self
            .inner
            .aggregate_part(sim - 1)
            .map_or_else(Vec::new, <[f64]>::to_vec))
    }

    /// The aggregate part's columns' labels, one character vector per
    /// dimension; empty without a part or labels.
    fn aggregate_part_labels(&self) -> List {
        let Some(columns) = self.inner.aggregate_part_labels() else {
            return List::new(0);
        };
        List::from_values((0..self.inner.label_dims().len()).map(|d| {
            Robj::from(
                columns
                    .iter()
                    .map(|c| c[d].clone())
                    .collect::<Vec<String>>(),
            )
        }))
    }

    fn merge(&self, other: &EventSet) -> Result<Self> {
        Ok(Self {
            inner: self.inner.merge(&other.inner).map_err(to_r)?,
        })
    }

    /// The losses whose label `label` takes one of `values`, every year
    /// kept.
    fn filter(&self, label: &str, values: Vec<String>) -> Result<Self> {
        let values: Vec<&str> = values.iter().map(String::as_str).collect();
        Ok(Self {
            inner: self.inner.filter(label, &values).map_err(to_r)?,
        })
    }

    /// The events regrouped into contract years from `start`; `partial`
    /// "drop" or "keep" (`R/aggregate.R`'s `contract_years()`).
    fn contract_years(&self, start: f64, partial: &str) -> Result<Self> {
        let partial = match partial {
            "drop" => prospicio_aggregate::PartialYears::Drop,
            "keep" => prospicio_aggregate::PartialYears::Keep,
            other => {
                return Err(Error::Other(format!(
                    "partial must be \"drop\" or \"keep\", not {other:?}"
                )));
            }
        };
        Ok(Self {
            inner: self.inner.contract_years(start, partial).map_err(to_r)?,
        })
    }

    /// The years in another order: year `i` of the result is year
    /// `index[i]` (1-based) of this set.
    fn permute(&self, index: &[f64]) -> Result<Self> {
        let index = index
            .iter()
            .map(|&i| {
                if i.fract() == 0.0 && i >= 1.0 {
                    Ok(i as usize - 1)
                } else {
                    Err(Error::Other(format!(
                        "index must hold whole numbers from 1, not {i}"
                    )))
                }
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            inner: self.inner.permute(&index).map_err(to_r)?,
        })
    }

    /// A list of `n_years` event sets, the term's consecutive blocks.
    fn term_years(&self, n_years: f64) -> Result<List> {
        let years = self
            .inner
            .term_years(whole(n_years, "n_years")? as usize)
            .map_err(to_r)?;
        Ok(List::from_values(
            years.into_iter().map(|inner| Robj::from(Self { inner })),
        ))
    }

    /// A list of `n_years` event sets whose totals have the correlation
    /// `correlation` (one value or a row-major matrix).
    fn correlated_years(
        &self,
        n_years: f64,
        correlation: &[f64],
        kind: &str,
        draws: &str,
        seed: f64,
    ) -> Result<List> {
        let years = self
            .inner
            .correlated_years(
                whole(n_years, "n_years")? as usize,
                correlation,
                correlation_kind(kind)?,
                year_draws(draws)?,
                whole(seed, "seed")?,
            )
            .map_err(to_r)?;
        Ok(List::from_values(
            years.into_iter().map(|inner| Robj::from(Self { inner })),
        ))
    }

    /// The calibration: `correlation`, `ratio` and the `years`.
    fn calibrate_year_correlation(
        &self,
        n_years: f64,
        ratio: f64,
        kind: &str,
        draws: &str,
        seed: f64,
    ) -> Result<List> {
        let fit = self
            .inner
            .calibrate_year_correlation(
                whole(n_years, "n_years")? as usize,
                ratio,
                correlation_kind(kind)?,
                year_draws(draws)?,
                whole(seed, "seed")?,
            )
            .map_err(to_r)?;
        Ok(list!(
            correlation = fit.correlation,
            ratio = fit.ratio,
            years = List::from_values(
                fit.years
                    .into_iter()
                    .map(|inner| Robj::from(Self { inner }))
            )
        ))
    }

    /// The hours clause, labels `"drop"`, `"agree"` or `"largest"`, within
    /// each value of label dimension `by` when given (`"drop"` then read as
    /// `"agree"`).
    fn grouped(&self, window_hours: f64, labels: &str, by: Nullable<String>) -> Result<Self> {
        use prospicio_aggregate::GroupLabels;
        let by = match by {
            Nullable::NotNull(d) => Some(d),
            Nullable::Null => None,
        };
        let rule = match (labels, &by) {
            ("drop", None) => GroupLabels::Drop,
            ("drop" | "agree", _) => GroupLabels::Agree,
            ("largest", _) => GroupLabels::Largest,
            (other, _) => {
                return Err(Error::Other(format!(
                    "labels must be \"drop\", \"agree\" or \"largest\", not {other:?}"
                )));
            }
        };
        let inner = match by {
            Some(dim) => self.inner.grouped_by(&dim, window_hours, rule),
            None => self.inner.grouped_with(window_hours, rule),
        };
        Ok(Self {
            inner: inner.map_err(to_r)?,
        })
    }

    fn with_uniform_times(&self) -> Self {
        Self {
            inner: self.inner.clone().with_uniform_times(),
        }
    }

    fn with_seasonal_times(&self, weights: Vec<f64>) -> Result<Self> {
        Ok(Self {
            inner: self
                .inner
                .clone()
                .with_seasonal_times(&weights)
                .map_err(to_r)?,
        })
    }

    fn has_times(&self) -> bool {
        self.inner.has_times()
    }

    /// Year `sim`'s times (1-based); empty when not known.
    fn times(&self, sim: f64) -> Result<Vec<f64>> {
        let sim = whole(sim, "sim")? as usize;
        if sim == 0 || sim > self.inner.n_sims() {
            return Err(Error::Other(format!(
                "year {sim} out of range for {} simulated years",
                self.inner.n_sims()
            )));
        }
        Ok(self
            .inner
            .times(sim - 1)
            .map(<[f64]>::to_vec)
            .unwrap_or_default())
    }

    fn has_sums_insured(&self) -> bool {
        self.inner.has_sums_insured()
    }

    /// Year `sim`'s sums insured (1-based); empty when not known.
    fn sums_insured(&self, sim: f64) -> Result<Vec<f64>> {
        let sim = whole(sim, "sim")? as usize;
        if sim == 0 || sim > self.inner.n_sims() {
            return Err(Error::Other(format!(
                "year {sim} out of range for {} simulated years",
                self.inner.n_sims()
            )));
        }
        Ok(self
            .inner
            .sums_insured(sim - 1)
            .map(<[f64]>::to_vec)
            .unwrap_or_default())
    }

    fn n_sims(&self) -> f64 {
        self.inner.n_sims() as f64
    }

    // R's own inputs are below 2^53. Years imported from Rust or
    // Python can carry any u64, including adjacent values that would
    // round to the same double.
    fn seed(&self) -> Robj {
        let key = self.inner.seed();
        if key < 1u64 << 53 {
            Robj::from(key as f64)
        } else {
            Robj::from(key.to_string())
        }
    }

    /// The hash of the years' source, or NULL.
    fn input_hash(&self) -> Nullable<String> {
        match self.inner.input_hash() {
            Some(h) => Nullable::NotNull(h.to_string()),
            None => Nullable::Null,
        }
    }

    /// Year `sim`'s losses; `sim` is 1-based, as in R.
    fn events(&self, sim: f64) -> Result<Vec<f64>> {
        let sim = whole(sim, "sim")? as usize;
        if sim == 0 || sim > self.inner.n_sims() {
            return Err(Error::Other(format!(
                "year {sim} out of range for {} simulated years",
                self.inner.n_sims()
            )));
        }
        Ok(self.inner.events(sim - 1).to_vec())
    }

    fn counts(&self) -> Vec<f64> {
        self.inner.counts().into_iter().map(|c| c as f64).collect()
    }

    /// The same events with occurrence ids (#1383), one per loss, `NA` for
    /// a loss that is its own occurrence.
    fn with_occurrence_ids(&self, ids: Robj) -> Result<Self> {
        let ids = occurrence_ids_from(&ids)?
            .ok_or_else(|| Error::Other("give one occurrence id per loss".into()))?;
        Ok(Self {
            inner: self.inner.clone().with_occurrence_ids(ids).map_err(to_r)?,
        })
    }

    fn without_occurrence_ids(&self) -> Self {
        Self {
            inner: self.inner.clone().without_occurrence_ids(),
        }
    }

    fn has_occurrence_ids(&self) -> bool {
        self.inner.has_occurrence_ids()
    }

    /// Year `sim`'s occurrence ids (1-based `sim`), `NULL` without ids.
    fn occurrence_ids(&self, sim: f64) -> Result<Robj> {
        let sim = year_index(&self.inner, sim)?;
        Ok(occurrence_ids_robj(
            self.inner.occurrence_ids(sim).as_deref(),
        ))
    }

    fn occurrence_counts(&self) -> Vec<f64> {
        self.inner
            .occurrence_counts()
            .into_iter()
            .map(|c| c as f64)
            .collect()
    }

    /// Year `sim`'s occurrence totals (1-based `sim`).
    fn occurrence_losses(&self, sim: f64) -> Result<Vec<f64>> {
        let sim = year_index(&self.inner, sim)?;
        Ok(self.inner.occurrence_losses(sim).into_owned())
    }

    fn totals(&self) -> Result<PredictiveDistribution> {
        let inner = self.inner.totals().map_err(to_r)?;
        Ok(PredictiveDistribution { inner })
    }

    fn maxima(&self) -> Result<PredictiveDistribution> {
        let inner = self.inner.maxima().map_err(to_r)?;
        Ok(PredictiveDistribution { inner })
    }
}

/// Simulated attritional losses by class (#1344), `copula` `NULL` for
/// independent classes; `R/aggregate.R`'s `attritional_losses()` documents
/// the arguments.
#[extendr]
fn attritional_losses_rust(
    names: Vec<String>,
    premiums: &[f64],
    loss_ratios: List,
    n_sims: f64,
    seed: f64,
    copula: Robj,
) -> Result<PredictiveDistribution> {
    if premiums.len() != names.len() || loss_ratios.len() != names.len() {
        return Err(Error::Other(format!(
            "{} names, {} premiums and {} loss ratios; one of each per class",
            names.len(),
            premiums.len(),
            loss_ratios.len()
        )));
    }
    let classes = names
        .into_iter()
        .zip(premiums)
        .zip(loss_ratios.values())
        .map(|((name, &premium), ratio)| {
            let ratio = severity_from_robj(&ratio)?;
            prospicio_aggregate::AttritionalClass::new(name, premium, ratio).map_err(to_r)
        })
        .collect::<Result<Vec<_>>>()?;
    let copula = if copula.is_null() {
        None
    } else {
        Some(
            <&crate::risk::RiskCopula>::try_from(&copula)
                .map_err(|_| Error::Other("copula must be a copula".into()))?,
        )
    };
    let inner = prospicio_aggregate::attritional_losses(
        &classes,
        copula.map(|c| c.inner.as_copula()),
        whole(n_sims, "n_sims")? as usize,
        whole(seed, "seed")?,
    )
    .map_err(to_r)?;
    Ok(PredictiveDistribution { inner })
}

/// A hash of the file at `path`, as `ylt::hash_bytes` gives it.
#[extendr]
fn ylt_file_hash_rust(path: &str) -> Result<String> {
    let bytes = std::fs::read(path).map_err(|e| Error::Other(format!("{path}: {e}")))?;
    Ok(prospicio_aggregate::ylt::hash_bytes(&bytes))
}

/// The program's tower and view, or `None` for the gross curve.
fn program(
    tower: &Robj,
    view: &str,
) -> Result<
    Option<(
        prospicio_aggregate::Tower,
        prospicio_aggregate::OccurrenceView,
    )>,
> {
    if tower.is_null() {
        return Ok(None);
    }
    let t = <&crate::reinsurance::ReinsuranceTower>::try_from(tower)
        .map_err(|_| Error::Other("expected a reinsurance_tower".into()))?;
    let view = prospicio_aggregate::OccurrenceView::from_name(view).map_err(to_r)?;
    Ok(Some((t.inner.clone(), view)))
}

/// The occurrence exceedance `1 − G_N(F(x))` at each `x`, of a program's
/// ceded or net loss with a tower.
#[extendr]
fn occurrence_exceedance_rust(
    frequency: Robj,
    severity: Robj,
    x: &[f64],
    tower: Robj,
    view: &str,
) -> Result<Vec<f64>> {
    let n = AnyCount::from_robj(&frequency)?;
    let sev = severity_from_robj(&severity)?;
    match program(&tower, view)? {
        None => Ok(x
            .iter()
            .map(|&x| prospicio_aggregate::occurrence_exceedance(n.as_counting(), &sev, x))
            .collect()),
        Some((t, v)) => x
            .iter()
            .map(|&x| {
                prospicio_aggregate::program_occurrence_exceedance(n.as_counting(), &sev, &t, v, x)
                    .map_err(to_r)
            })
            .collect(),
    }
}

/// The occurrence PML at each annual probability, as columns.
#[extendr]
fn occurrence_pml_rust(
    frequency: Robj,
    severity: Robj,
    p: &[f64],
    tower: Robj,
    view: &str,
) -> Result<List> {
    let n = AnyCount::from_robj(&frequency)?;
    let sev = severity_from_robj(&severity)?;
    let prog = program(&tower, view)?;
    let pmls = p
        .iter()
        .map(|&p| {
            match &prog {
                None => prospicio_aggregate::occurrence_pml(n.as_counting(), &sev, p),
                Some((t, v)) => {
                    prospicio_aggregate::program_occurrence_pml(n.as_counting(), &sev, t, *v, p)
                }
            }
            .map_err(to_r)
        })
        .collect::<Result<Vec<_>>>()?;
    let column = |f: fn(&prospicio_aggregate::OccurrencePml) -> f64| -> Vec<f64> {
        pmls.iter().map(f).collect()
    };
    Ok(list!(
        probability = column(|x| x.probability),
        loss = column(|x| x.loss),
        severity_survival = column(|x| x.severity_survival),
        occurrence_return_period = column(|x| x.occurrence_return_period),
        annual_return_period = column(|x| x.annual_return_period)
    ))
}

/// `c(mean, variance, third_cumulant, cv, skew)` of the compound sum.
#[extendr]
fn compound_moments_rust(frequency: Robj, severity: Robj) -> Result<Vec<f64>> {
    let n = AnyCount::from_robj(&frequency)?;
    let sev = severity_from_robj(&severity)?;
    let m = prospicio_aggregate::compound_moments(n.as_counting(), &sev).map_err(to_r)?;
    Ok(vec![m.mean, m.variance, m.third_cumulant, m.cv(), m.skew()])
}

fn approximation(moments: &[f64], kind: &str) -> Result<prospicio_aggregate::Approximation> {
    use prospicio_aggregate::ApproximationKind as K;
    let kind = K::from_name(kind).ok_or_else(|| crate::unknown_name("kind", kind, K::NAMES))?;
    let [mean, variance, third_cumulant] = moments else {
        return Err(Error::Other(
            "moments must be c(mean, variance, third_cumulant)".into(),
        ));
    };
    prospicio_aggregate::CompoundMoments {
        mean: *mean,
        variance: *variance,
        third_cumulant: *third_cumulant,
    }
    .approximate(kind)
    .map_err(to_r)
}

/// The fitted parameters, named.
#[extendr]
fn approximation_parameters_rust(moments: &[f64], kind: &str) -> Result<List> {
    use prospicio_aggregate::Approximation as A;
    Ok(match approximation(moments, kind)? {
        A::Normal { mean, sd } => list!(mean = mean, sd = sd),
        A::Gamma { shape, scale } => list!(shape = shape, scale = scale),
        A::Lognormal { meanlog, sdlog } => list!(meanlog = meanlog, sdlog = sdlog),
        A::ShiftedGamma {
            shape,
            scale,
            shift,
        } => list!(shape = shape, scale = scale, shift = shift),
        A::ShiftedLognormal {
            meanlog,
            sdlog,
            shift,
        } => list!(meanlog = meanlog, sdlog = sdlog, shift = shift),
        A::NormalPower { mean, sd, skew } | A::WilsonHilferty { mean, sd, skew } => {
            list!(mean = mean, sd = sd, skew = skew)
        }
    })
}

/// The approximation's cdf at `x`, or its quantiles at `p` when `quantile`.
#[extendr]
fn approximation_eval_rust(
    moments: &[f64],
    kind: &str,
    values: &[f64],
    quantile: bool,
) -> Result<Vec<f64>> {
    let a = approximation(moments, kind)?;
    values
        .iter()
        .map(|&v| if quantile { a.quantile(v) } else { a.cdf(v) }.map_err(to_r))
        .collect()
}

/// Eventual ruin by Pollaczeck–Khinchine: `part` is "all", "cap",
/// "excess" or "stop_loss" with its `value`; `points` 0 for the
/// severity's. Capitals at each `p`, NA where the grid does not reach.
#[extendr]
fn eventual_ruin_rust(
    severity: Robj,
    rho: f64,
    points: f64,
    part: &str,
    value: f64,
    p: &[f64],
) -> Result<List> {
    use prospicio_aggregate::SeverityPart;
    let sev = <&Grid>::try_from(&severity)
        .map_err(|_| Error::Other("the severity must be a grid_distribution".into()))?;
    let part = match part {
        "all" => SeverityPart::All,
        "cap" => SeverityPart::AtMost(value),
        "excess" => SeverityPart::Above(value),
        "stop_loss" => SeverityPart::StopLoss(value),
        other => return Err(Error::Other(format!("unknown severity part {other:?}"))),
    };
    let points = match whole(points, "points")? as usize {
        0 => sev.inner.len(),
        n => n,
    };
    let ruin =
        prospicio_aggregate::pollaczeck_khinchine(&sev.inner, rho, points, part).map_err(to_r)?;
    let h = ruin.step();
    let na = |v: Option<f64>| v.unwrap_or(f64::NAN);
    Ok(list!(
        u = (0..ruin.psi().len())
            .map(|j| j as f64 * h)
            .collect::<Vec<f64>>(),
        psi = ruin.psi().to_vec(),
        capital = p.iter().map(|&p| na(ruin.capital(p))).collect::<Vec<f64>>(),
        capital_interpolated = p
            .iter()
            .map(|&p| na(ruin.capital_interpolated(p)))
            .collect::<Vec<f64>>(),
        lundberg_exponent = na(ruin.lundberg_exponent()),
        severity_mean = ruin.severity_mean(),
        aliasing_error = ruin.report().aliasing_error
    ))
}

/// Finite-horizon ruin for R's `finite_horizon_ruin()`: a `count`
/// (`frequency`) or a Poisson `rate` split into `sub_periods`; `points` 0
/// for the severity's. `psi` column-major, one column per period;
/// `capital` and `capital_interpolated` likewise, one row per `p`.
#[extendr]
#[allow(clippy::too_many_arguments)]
fn finite_horizon_ruin_rust(
    severity: Robj,
    premium: f64,
    periods: f64,
    frequency: Robj,
    rate: f64,
    sub_periods: f64,
    points: f64,
    p: &[f64],
) -> Result<List> {
    let sev = <&Grid>::try_from(&severity)
        .map_err(|_| Error::Other("the severity must be a grid_distribution".into()))?;
    let periods = whole(periods, "periods")? as usize;
    let sub_periods = whole(sub_periods, "sub_periods")? as usize;
    let points = match whole(points, "points")? as usize {
        0 => sev.inner.len(),
        n => n,
    };
    let ruin = if frequency.is_null() {
        prospicio_aggregate::finite_horizon_poisson(
            &sev.inner,
            rate,
            premium,
            periods,
            sub_periods,
            points,
        )
    } else {
        let n = AnyCount::from_robj(&frequency)?;
        prospicio_aggregate::finite_horizon(&sev.inner, n.as_counting(), premium, periods, points)
    }
    .map_err(to_r)?;
    let h = ruin.step();
    let na = |v: Option<f64>| v.unwrap_or(f64::NAN);
    let mut psi = Vec::with_capacity(points * periods);
    let mut cap = Vec::with_capacity(p.len() * periods);
    let mut cap_i = Vec::with_capacity(p.len() * periods);
    for t in 1..=periods {
        psi.extend_from_slice(ruin.psi(t).map_err(to_r)?);
        for &q in p {
            cap.push(na(ruin.capital(q, t).map_err(to_r)?));
            cap_i.push(na(ruin.capital_interpolated(q, t).map_err(to_r)?));
        }
    }
    Ok(list!(
        u = (0..points).map(|j| j as f64 * h).collect::<Vec<f64>>(),
        psi = psi,
        capital = cap,
        capital_interpolated = cap_i,
        step = h,
        aliasing_error = ruin.report().aliasing_error
    ))
}

/// Eventual ruin for renewal claims by Wiener–Hopf: `list(u, psi, maximum,
/// capital, capital_interpolated, premium_rate, severity_mean, mean_step)`.
/// `points` 0 for the severity's.
#[extendr]
fn wiener_hopf_rust(severity: Robj, wait: Robj, rho: f64, points: f64, p: &[f64]) -> Result<List> {
    let sev = <&Grid>::try_from(&severity)
        .map_err(|_| Error::Other("the severity must be a grid_distribution".into()))?;
    let wait = crate::distributions::dist_from_robj(&wait)?;
    let points = match whole(points, "points")? as usize {
        0 => sev.inner.len(),
        n => n,
    };
    let ruin = prospicio_aggregate::wiener_hopf(&sev.inner, &wait, rho, points).map_err(to_r)?;
    let h = ruin.step();
    let na = |v: Option<f64>| v.unwrap_or(f64::NAN);
    Ok(list!(
        u = (0..ruin.psi().len())
            .map(|j| j as f64 * h)
            .collect::<Vec<f64>>(),
        psi = ruin.psi().to_vec(),
        maximum = ruin.maximum().to_vec(),
        capital = p.iter().map(|&p| na(ruin.capital(p))).collect::<Vec<f64>>(),
        capital_interpolated = p
            .iter()
            .map(|&p| na(ruin.capital_interpolated(p)))
            .collect::<Vec<f64>>(),
        premium_rate = ruin.premium_rate(),
        severity_mean = ruin.severity_mean(),
        mean_step = ruin.mean_step()
    ))
}

/// Layer loss picks: `list(severity, straight_bottom, layers)`.
#[extendr]
fn layer_loss_picks_rust(
    severity: Robj,
    attachments: &[f64],
    picks: &[f64],
    claims: f64,
) -> Result<List> {
    let sev = <&Grid>::try_from(&severity)
        .map_err(|_| Error::Other("the severity must be a grid_distribution".into()))?;
    let p = prospicio_aggregate::layer_loss_picks(&sev.inner, attachments, picks, claims)
        .map_err(to_r)?;
    let col = |f: fn(&prospicio_aggregate::PickedLayer) -> f64| -> Vec<f64> {
        p.layers.iter().map(f).collect()
    };
    let layers = list!(
        bottom = col(|x| x.bottom),
        top = col(|x| x.top),
        before = col(|x| x.before),
        target = col(|x| x.target),
        weight = col(|x| x.weight),
        above = col(|x| x.above)
    );
    Ok(list!(
        severity = Grid::wrap(p.severity.clone()),
        straight_bottom = p.straight_bottom,
        layers = layers
    ))
}

fn elt(
    rate: &[f64],
    mean: &[f64],
    sd_independent: &[f64],
    sd_correlated: &[f64],
    exposure: &[f64],
) -> Result<EventLossTable> {
    EventLossTable::new(rate, mean, sd_independent, sd_correlated, exposure).map_err(to_r)
}

/// An event loss table's rate, expected annual loss, and at each of `x` its
/// exceedance frequency and OEP, and at each of `p` its occurrence PML.
#[extendr]
#[allow(clippy::too_many_arguments)]
fn aggregate_elt_values(
    rate: &[f64],
    mean: &[f64],
    sd_independent: &[f64],
    sd_correlated: &[f64],
    exposure: &[f64],
    x: &[f64],
    p: &[f64],
) -> Result<List> {
    let t = elt(rate, mean, sd_independent, sd_correlated, exposure)?;
    let pml = p
        .iter()
        .map(|&q| t.occurrence_pml(q).map_err(to_r))
        .collect::<Result<Vec<f64>>>()?;
    Ok(list!(
        rate = t.rate(),
        expected_annual_loss = t.expected_annual_loss(),
        exceedance_frequency = x
            .iter()
            .map(|&v| t.exceedance_frequency(v))
            .collect::<Vec<_>>(),
        oep = x.iter().map(|&v| t.oep(v)).collect::<Vec<_>>(),
        pml = pml
    ))
}

/// Event loss tables of several units: the rolled columns, each unit's
/// columns, the units, events, the count of shared events and the long table
/// as stored (each row with its event's rate).
#[extendr]
#[allow(clippy::too_many_arguments)]
fn aggregate_elt_units(
    event: Vec<String>,
    unit: Vec<String>,
    rate: &[f64],
    mean: &[f64],
    sd_independent: &[f64],
    sd_correlated: &[f64],
    exposure: &[f64],
) -> Result<List> {
    let ev: Vec<&str> = event.iter().map(String::as_str).collect();
    let un: Vec<&str> = unit.iter().map(String::as_str).collect();
    let t = prospicio_aggregate::UnitEventLossTables::new(
        &ev,
        &un,
        rate,
        mean,
        sd_independent,
        sd_correlated,
        exposure,
    )
    .map_err(to_r)?;
    let cols = |c: [Vec<f64>; 5]| {
        let [rate, mean, sdi, sdc, exposure] = c;
        list!(
            rate = rate,
            mean = mean,
            sd_independent = sdi,
            sd_correlated = sdc,
            exposure = exposure
        )
    };
    let mut per_unit = Vec::new();
    for u in t.units() {
        let (_, c) = t.unit_columns(u).map_err(to_r)?;
        per_unit.push(Robj::from(cols(c)));
    }
    let (long_event, long_unit, [rate, mean, sdi, sdc, exposure]) = t.long_columns();
    Ok(list!(
        units = t.units().to_vec(),
        events = t.events().to_vec(),
        shared_events = t.shared_events() as f64,
        rolled = cols(t.rolled_columns()),
        unit_columns = List::from_values(per_unit),
        long = list!(
            event = long_event,
            unit = long_unit,
            rate = rate,
            mean = mean,
            sd_independent = sdi,
            sd_correlated = sdc,
            exposure = exposure
        )
    ))
}

/// A 1-based year of `events` as an index, or an error out of range.
fn year_index(events: &EventSetInner, sim: f64) -> Result<usize> {
    let sim = whole(sim, "sim")? as usize;
    if sim == 0 || sim > events.n_sims() {
        return Err(Error::Other(format!(
            "year {sim} out of range for {} simulated years",
            events.n_sims()
        )));
    }
    Ok(sim - 1)
}

/// Occurrence ids from R (#1383): `NULL` for none, otherwise a double
/// vector, `NA` for a loss that is an occurrence of its own and whole
/// numbers for the rest (the core refuses one at or above 2^53).
fn occurrence_ids_from(ids: &Robj) -> Result<Option<Vec<Option<u64>>>> {
    if ids.is_null() {
        return Ok(None);
    }
    let values = ids
        .as_real_vector()
        .ok_or_else(|| Error::Other("occurrence ids must be numeric or NULL".into()))?;
    values
        .iter()
        .enumerate()
        .map(|(k, &x)| {
            if x.is_nan() {
                Ok(None)
            } else if x.is_finite() && x >= 0.0 && x.fract() == 0.0 {
                Ok(Some(x as u64))
            } else {
                Err(Error::Other(format!(
                    "occurrence id {} is {x}, not a non-negative whole number or NA",
                    k + 1
                )))
            }
        })
        .collect::<Result<Vec<_>>>()
        .map(Some)
}

/// Occurrence ids for R: `NULL` for none, otherwise doubles with `NA` for
/// a loss that is its own occurrence (every id is below 2^53, so exact).
fn occurrence_ids_robj(ids: Option<&[Option<u64>]>) -> Robj {
    match ids {
        None => NULL.into(),
        Some(ids) => Doubles::from_values(
            ids.iter()
                .map(|id| id.map_or(Rfloat::na(), |i| Rfloat::from(i as f64))),
        )
        .into(),
    }
}

/// A year loss table from R's columns, as `EventSet$from_ylt` and
/// `aggregate_ylt_to_json` take them.
#[allow(clippy::too_many_arguments)]
fn ylt_table(
    years: &[f64],
    losses: &[f64],
    slots: Robj,
    times: Nullable<Vec<f64>>,
    label_dims: Vec<String>,
    label_values: List,
    n_years: Nullable<f64>,
    source_hash: Robj,
    losses_negative: bool,
    occurrence_ids: Robj,
) -> Result<prospicio_aggregate::ylt::YearLossTable> {
    use prospicio_aggregate::ylt::YearLossTable;
    let years = years
        .iter()
        .map(|&y| whole(y, "years").map(|y| y as usize))
        .collect::<Result<Vec<_>>>()?;
    let mut ylt = if losses_negative {
        YearLossTable::from_negative_losses(&years, losses)
    } else {
        YearLossTable::new(&years, losses)
    }
    .map_err(to_r)?;
    if !slots.is_null() {
        let slots = slots
            .as_real_vector()
            .or_else(|| {
                slots
                    .as_integer_vector()
                    .map(|v| v.into_iter().map(f64::from).collect())
            })
            .ok_or_else(|| Error::Other("slots must be numeric or NULL".into()))?
            .into_iter()
            .map(|s| whole(s, "slots"))
            .collect::<Result<Vec<_>>>()?;
        ylt = ylt.with_slots(slots).map_err(to_r)?;
    }
    if let Nullable::NotNull(times) = times {
        ylt = ylt.with_times(times).map_err(to_r)?;
    }
    if !label_dims.is_empty() {
        ylt = ylt
            .with_labels(labels_from(label_dims, label_values)?)
            .map_err(to_r)?;
    }
    if let Nullable::NotNull(n_years) = n_years {
        ylt = ylt
            .with_n_years(whole(n_years, "n_years")? as usize)
            .map_err(to_r)?;
    }
    if !source_hash.is_null() {
        let h = source_hash
            .as_str()
            .ok_or_else(|| Error::Other("source_hash must be a string or NULL".into()))?;
        ylt = ylt.with_source_hash(h);
    }
    if let Some(ids) = occurrence_ids_from(&occurrence_ids)? {
        ylt = ylt.with_occurrence_ids(ids).map_err(to_r)?;
    }
    Ok(ylt)
}

/// A year loss table's `risk_rs.year_loss_table` document, from the
/// columns `EventSet$from_ylt` takes.
#[extendr]
#[allow(clippy::too_many_arguments)]
fn aggregate_ylt_to_json(
    years: &[f64],
    losses: &[f64],
    slots: Robj,
    times: Nullable<Vec<f64>>,
    label_dims: Vec<String>,
    label_values: List,
    n_years: Nullable<f64>,
    source_hash: Robj,
    losses_negative: bool,
    occurrence_ids: Robj,
) -> Result<String> {
    Ok(ylt_table(
        years,
        losses,
        slots,
        times,
        label_dims,
        label_values,
        n_years,
        source_hash,
        losses_negative,
        occurrence_ids,
    )?
    .to_json())
}

/// A year loss table document's columns: `years`, `losses`, `slots` and
/// `times` (NULL when not set), `label_dims` and `label_values` (the values
/// of each dimension), `n_years`, `source_hash` and `occurrence_ids` (NULL
/// when not set).
#[extendr]
fn aggregate_ylt_from_json(text: &str) -> Result<List> {
    let ylt = prospicio_aggregate::ylt::YearLossTable::from_json(text).map_err(to_r)?;
    // R holds whole numbers exactly only below 2^53, the bound `whole`
    // applies on the way in: a larger year or slot is refused, not rounded.
    let exact = |x: u64, name: &str| -> Result<f64> {
        if x >= 1u64 << 53 {
            return Err(Error::Other(format!(
                "{name} {x} is at or above 2^53, which R cannot hold exactly"
            )));
        }
        Ok(x as f64)
    };
    let years = ylt
        .years()
        .into_iter()
        .map(|y| exact(y as u64, "year"))
        .collect::<Result<Vec<f64>>>()?;
    let slots: Robj = match ylt.slots() {
        Some(s) => s
            .iter()
            .map(|&x| exact(x, "slot"))
            .collect::<Result<Vec<f64>>>()?
            .into(),
        None => NULL.into(),
    };
    let times: Robj = match ylt.times() {
        Some(t) => t.to_vec().into(),
        None => NULL.into(),
    };
    let dims: Vec<String> = ylt.labels().iter().map(|(d, _)| d.clone()).collect();
    let values = List::from_values(ylt.labels().iter().map(|(_, v)| v.clone()));
    let hash: Robj = match ylt.source_hash() {
        Some(h) => h.into(),
        None => NULL.into(),
    };
    Ok(list!(
        years = years,
        losses = ylt.losses().to_vec(),
        slots = slots,
        times = times,
        label_dims = dims,
        label_values = values,
        n_years = ylt.n_years() as f64,
        source_hash = hash,
        occurrence_ids = occurrence_ids_robj(ylt.occurrence_ids())
    ))
}

/// An event loss table's `risk_rs.event_loss_table` document.
#[extendr]
fn aggregate_elt_to_json(
    rate: &[f64],
    mean: &[f64],
    sd_independent: &[f64],
    sd_correlated: &[f64],
    exposure: &[f64],
) -> Result<String> {
    Ok(elt(rate, mean, sd_independent, sd_correlated, exposure)?.to_json())
}

/// Unit event loss tables' `risk_rs.unit_event_loss_tables` document, from
/// the long table.
#[extendr]
#[allow(clippy::too_many_arguments)]
fn aggregate_unit_elt_to_json(
    event: Vec<String>,
    unit: Vec<String>,
    rate: &[f64],
    mean: &[f64],
    sd_independent: &[f64],
    sd_correlated: &[f64],
    exposure: &[f64],
) -> Result<String> {
    let ev: Vec<&str> = event.iter().map(String::as_str).collect();
    let un: Vec<&str> = unit.iter().map(String::as_str).collect();
    Ok(prospicio_aggregate::UnitEventLossTables::new(
        &ev,
        &un,
        rate,
        mean,
        sd_independent,
        sd_correlated,
        exposure,
    )
    .map_err(to_r)?
    .to_json())
}

/// The columns of an event loss table document (`unit = FALSE`) or of a
/// unit event loss tables document, the latter with each row's `event` and
/// `unit` first.
#[extendr]
fn aggregate_elt_from_json(text: &str, unit: bool) -> Result<List> {
    if unit {
        let t = prospicio_aggregate::UnitEventLossTables::from_json(text).map_err(to_r)?;
        let (event, unit, [rate, mean, sdi, sdc, exposure]) = t.long_columns();
        Ok(list!(
            event = event,
            unit = unit,
            rate = rate,
            mean = mean,
            sd_independent = sdi,
            sd_correlated = sdc,
            exposure = exposure
        ))
    } else {
        let t = EventLossTable::from_json(text).map_err(to_r)?;
        Ok(list!(
            rate = t.rates().to_vec(),
            mean = t.means().to_vec(),
            sd_independent = t.sd_independent().to_vec(),
            sd_correlated = t.sd_correlated().to_vec(),
            exposure = t.exposures().to_vec()
        ))
    }
}

/// The first three raw moments of one event's loss given that it occurs.
#[extendr]
fn aggregate_elt_severity_moments(
    rate: &[f64],
    mean: &[f64],
    sd_independent: &[f64],
    sd_correlated: &[f64],
    exposure: &[f64],
) -> Result<Vec<f64>> {
    Ok(elt(rate, mean, sd_independent, sd_correlated, exposure)?
        .severity_moments()
        .to_vec())
}

fn elt_bucketing(name: &str) -> Result<prospicio_aggregate::EltBucketing> {
    prospicio_aggregate::EltBucketing::from_name(name).ok_or_else(|| {
        crate::unknown_name("bucketing", name, prospicio_aggregate::EltBucketing::NAMES)
    })
}

fn elt_grid_list(r: &prospicio_aggregate::EltGridReport) -> List {
    list!(
        bucketing = r.bucketing.name(),
        rate_above = r.rate_above,
        severity_mean = r.severity_mean,
        grid_mean = r.grid_mean
    )
}

/// An event loss table's severity on a grid (`list(severity, report)`) and,
/// with `annual`, the annual total by FFT (`list(annual, severity_report)`).
#[extendr]
#[allow(clippy::too_many_arguments)]
fn aggregate_elt_grid(
    rate: &[f64],
    mean: &[f64],
    sd_independent: &[f64],
    sd_correlated: &[f64],
    exposure: &[f64],
    step: f64,
    points: f64,
    bucketing: &str,
    annual: bool,
) -> Result<List> {
    let t = elt(rate, mean, sd_independent, sd_correlated, exposure)?;
    let points = whole(points, "points")? as usize;
    let rule = elt_bucketing(bucketing)?;
    if annual {
        let (g, report, sev) = t.aggregate_grid(step, points, rule).map_err(to_r)?;
        Ok(list!(
            annual = Grid::with_report(g, compound_list(&report)),
            severity_report = elt_grid_list(&sev)
        ))
    } else {
        let (g, report) = t.severity_grid(step, points, rule).map_err(to_r)?;
        Ok(list!(
            severity = Grid::wrap(g),
            report = elt_grid_list(&report)
        ))
    }
}

/// Simulated years from an event loss table: `list(events, ids)`, with
/// `ids` a list per year of each loss's event row, from 1.
#[extendr]
#[allow(clippy::too_many_arguments)]
fn aggregate_elt_simulate(
    rate: &[f64],
    mean: &[f64],
    sd_independent: &[f64],
    sd_correlated: &[f64],
    exposure: &[f64],
    n_years: f64,
    seed: f64,
) -> Result<List> {
    let t = elt(rate, mean, sd_independent, sd_correlated, exposure)?;
    let (inner, ids) = t
        .simulate(whole(n_years, "n_years")? as usize, whole(seed, "seed")?)
        .map_err(to_r)?;
    let ids = List::from_values(
        ids.into_iter()
            .map(|y| y.into_iter().map(|k| k as i32 + 1).collect::<Vec<i32>>()),
    );
    Ok(list!(events = EventSet { inner }, ids = ids))
}

/// Simulated years from event loss tables of several units (#1383): the
/// rolled table's draws split by unit pro rata to their means, labelled
/// `unit`, the units of one draw sharing an occurrence id; `list(events,
/// ids)` with `ids` a list per year of each draw's event, from 1, in the
/// order of the tables' events.
#[extendr]
#[allow(clippy::too_many_arguments)]
fn aggregate_unit_elt_simulate(
    event: Vec<String>,
    unit: Vec<String>,
    rate: &[f64],
    mean: &[f64],
    sd_independent: &[f64],
    sd_correlated: &[f64],
    exposure: &[f64],
    n_years: f64,
    seed: f64,
) -> Result<List> {
    let ev: Vec<&str> = event.iter().map(String::as_str).collect();
    let un: Vec<&str> = unit.iter().map(String::as_str).collect();
    let t = prospicio_aggregate::UnitEventLossTables::new(
        &ev,
        &un,
        rate,
        mean,
        sd_independent,
        sd_correlated,
        exposure,
    )
    .map_err(to_r)?;
    let (inner, ids) = t
        .simulate(whole(n_years, "n_years")? as usize, whole(seed, "seed")?)
        .map_err(to_r)?;
    let ids = List::from_values(
        ids.into_iter()
            .map(|y| y.into_iter().map(|k| k as i32 + 1).collect::<Vec<i32>>()),
    );
    Ok(list!(events = EventSet { inner }, ids = ids))
}

/// A joint grid's results for R: the density row by row with its shape and
/// steps, both marginals and the total as grids, and the moments.
pub(crate) fn joint_list(
    joint: &prospicio_aggregate::JointGrid,
    report: Option<&prospicio_aggregate::BivariateReport>,
) -> Result<List> {
    let [rows, cols] = joint.shape();
    let [ha, hb] = joint.steps();
    let report: Robj = match report {
        Some(r) => list!(
            tail_mass = r.tail_mass.to_vec(),
            aliasing_mass = r.aliasing_mass.to_vec(),
            expected_means = r.expected_means.to_vec(),
            grid_means = r.grid_means.to_vec()
        )
        .into(),
        None => ().into(),
    };
    Ok(list!(
        probs = row_major(joint.probs(), cols),
        rows = rows as f64,
        cols = cols as f64,
        steps = vec![ha, hb],
        marginal_a = Grid::wrap(joint.marginal(0).map_err(to_r)?),
        marginal_b = Grid::wrap(joint.marginal(1).map_err(to_r)?),
        total = Grid::wrap(joint.total().map_err(to_r)?),
        means = vec![joint.mean(0), joint.mean(1)],
        variances = vec![joint.variance(0), joint.variance(1)],
        covariance = joint.covariance(),
        correlation = joint.correlation(),
        report = report
    ))
}

/// Conditional mean using the density returned by a joint calculation.
#[extendr]
fn joint_mean_above_rust(
    probs: &[f64],
    rows: f64,
    cols: f64,
    steps: &[f64],
    axis: f64,
    threshold: f64,
) -> Result<f64> {
    let steps: [f64; 2] = steps
        .try_into()
        .map_err(|_| Error::Other("joint grid needs two steps".into()))?;
    let shape = [whole(rows, "rows")? as usize, whole(cols, "cols")? as usize];
    let joint = prospicio_aggregate::JointGrid::new(steps, shape, probs.to_vec()).map_err(to_r)?;
    let axis = match whole(axis, "axis")? {
        1 => 0,
        2 => 1,
        _ => return Err(Error::Other("axis must be 1 or 2".into())),
    };
    joint.conditional_mean_above(axis, threshold).map_err(to_r)
}

/// The joint annual loss of two lines by a 2-D FFT; `probs` is the
/// per-event severity row by row (`rows` points of line A).
#[extendr]
#[allow(clippy::too_many_arguments)]
fn fft_bivariate_rust(
    frequency: Robj,
    probs: &[f64],
    rows: f64,
    cols: f64,
    step_a: f64,
    step_b: f64,
    points_a: f64,
    points_b: f64,
) -> Result<List> {
    let n = AnyCount::from_robj(&frequency)?;
    let shape = [whole(rows, "rows")? as usize, whole(cols, "cols")? as usize];
    let sev = prospicio_aggregate::JointGrid::new([step_a, step_b], shape, probs.to_vec())
        .map_err(to_r)?;
    let points = [
        whole(points_a, "points")? as usize,
        whole(points_b, "points")? as usize,
    ];
    let (joint, report) =
        prospicio_aggregate::fft_bivariate(n.as_counting(), &sev, points).map_err(to_r)?;
    joint_list(&joint, Some(&report))
}

fn clash_from(counts: &[f64]) -> Result<prospicio_aggregate::Clash> {
    match counts {
        [a, b, c] => prospicio_aggregate::Clash::new(*a, *b, *c).map_err(to_r),
        _ => Err(Error::Other("a clash model takes three counts".into())),
    }
}

fn grid_arg(obj: &Robj, name: &str) -> Result<prospicio_prob::Grid> {
    <&Grid>::try_from(obj)
        .map(|g| g.inner.clone())
        .map_err(|_| Error::Other(format!("{name} must be a grid_distribution")))
}

/// The clash model from its counts: `c(neither, events, trigger_a, trigger_b)`.
#[extendr]
fn clash_rust(counts: &[f64]) -> Result<Vec<f64>> {
    let c = clash_from(counts)?;
    Ok(vec![c.neither(), c.events(), c.trigger_a(), c.trigger_b()])
}

/// The clash model's per-event severity, or with `frequency` its joint
/// annual loss.
#[extendr]
fn clash_aggregate_rust(
    counts: &[f64],
    frequency: Robj,
    a: Robj,
    b: Robj,
    points_a: f64,
    points_b: f64,
) -> Result<List> {
    let clash = clash_from(counts)?;
    let (a, b) = (grid_arg(&a, "a")?, grid_arg(&b, "b")?);
    if frequency.is_null() {
        return joint_list(&clash.severity(&a, &b).map_err(to_r)?, None);
    }
    let n = AnyCount::from_robj(&frequency)?;
    let points = [
        whole(points_a, "points")? as usize,
        whole(points_b, "points")? as usize,
    ];
    let (joint, report) = clash
        .aggregate(n.as_counting(), &a, &b, points)
        .map_err(to_r)?;
    joint_list(&joint, Some(&report))
}

/// The per-event severity of two losses coupled by a copula, each line hit
/// with its trigger probability.
#[extendr]
fn copula_severity_rust(
    a: Robj,
    b: Robj,
    copula: Robj,
    trigger_a: f64,
    trigger_b: f64,
) -> Result<List> {
    use prospicio_aggregate::bivariate::{JointGrid, triggered};
    let (a, b) = (grid_arg(&a, "a")?, grid_arg(&b, "b")?);
    let copula = <&crate::risk::RiskCopula>::try_from(&copula)
        .map_err(|_| Error::Other("copula must be a copula".into()))?;
    let a = triggered(&a, trigger_a).map_err(to_r)?;
    let b = triggered(&b, trigger_b).map_err(to_r)?;
    let joint = JointGrid::from_copula(&a, &b, copula.inner.as_copula()).map_err(to_r)?;
    joint_list(&joint, None)
}

fn hawkes_new(baseline: f64, alpha: f64, beta: f64) -> Result<prospicio_aggregate::Hawkes> {
    prospicio_aggregate::Hawkes::new(baseline, alpha, beta).map_err(to_r)
}

/// `c(branching_ratio, stationary_rate)`, or an error for bad parameters.
#[extendr]
fn hawkes_check_rust(baseline: f64, alpha: f64, beta: f64) -> Result<Vec<f64>> {
    let h = hawkes_new(baseline, alpha, beta)?;
    Ok(vec![h.branching_ratio(), h.stationary_rate()])
}

/// `c(mean_count, stationary_count_variance)` over `horizon` years.
#[extendr]
fn hawkes_moments_rust(baseline: f64, alpha: f64, beta: f64, horizon: f64) -> Result<Vec<f64>> {
    let h = hawkes_new(baseline, alpha, beta)?;
    Ok(vec![
        h.mean_count(horizon),
        h.stationary_count_variance(horizon),
    ])
}

#[extendr]
fn hawkes_simulate_rust(
    baseline: f64,
    alpha: f64,
    beta: f64,
    horizon: f64,
    seed: f64,
    stream: f64,
) -> Result<Vec<f64>> {
    let h = hawkes_new(baseline, alpha, beta)?;
    let mut rng = prospicio_core::StreamRng::new(whole(seed, "seed")?, whole(stream, "stream")?);
    h.simulate(&mut rng, horizon).map_err(to_r)
}

#[extendr]
fn hawkes_counts_rust(
    baseline: f64,
    alpha: f64,
    beta: f64,
    n_years: f64,
    burn_in: f64,
    seed: f64,
) -> Result<Vec<f64>> {
    let h = hawkes_new(baseline, alpha, beta)?;
    let c = h
        .annual_counts(
            whole(n_years, "n_years")? as usize,
            burn_in,
            whole(seed, "seed")?,
        )
        .map_err(to_r)?;
    Ok(c.into_iter().map(|k| k as f64).collect())
}

fn hawkes_periods(periods: &List) -> Result<Vec<Vec<f64>>> {
    periods
        .values()
        .map(|v| {
            if v.is_null() {
                return Ok(Vec::new());
            }
            v.as_real_vector()
                .or_else(|| {
                    v.as_integer_vector()
                        .map(|x| x.into_iter().map(f64::from).collect())
                })
                .ok_or_else(|| Error::Other("each period must be a numeric vector of times".into()))
        })
        .collect()
}

#[extendr]
fn hawkes_log_likelihood_rust(
    baseline: f64,
    alpha: f64,
    beta: f64,
    periods: List,
    horizon: f64,
) -> Result<f64> {
    let h = hawkes_new(baseline, alpha, beta)?;
    Ok(h.log_likelihood(&hawkes_periods(&periods)?, horizon))
}

/// `list(baseline, alpha, beta, log_likelihood, std_errors, n_events,
/// converged, branching_ratio, aic)`.
#[extendr]
fn hawkes_fit_rust(periods: List, horizon: f64) -> Result<List> {
    let f = prospicio_aggregate::Hawkes::fit(&hawkes_periods(&periods)?, horizon).map_err(to_r)?;
    Ok(list!(
        baseline = f.baseline,
        alpha = f.alpha,
        beta = f.beta,
        log_likelihood = f.log_likelihood,
        std_errors = f.std_errors.to_vec(),
        n_events = f.n_events as f64,
        converged = f.converged,
        branching_ratio = f.branching_ratio(),
        aic = f.aic()
    ))
}

/// Each row's time of loss from its day and hour (#838): the core's
/// `ylt::day_hour_times`; `hours` empty for the start of each day.
#[extendr]
fn day_hour_times_rust(days: &[f64], hours: &[f64]) -> Result<Vec<f64>> {
    let hours = (!hours.is_empty()).then_some(hours);
    prospicio_aggregate::ylt::day_hour_times(days, hours).map_err(to_r)
}

extendr_module! {
    mod aggregate;
    fn day_hour_times_rust;
    fn hawkes_check_rust;
    fn hawkes_moments_rust;
    fn hawkes_simulate_rust;
    fn hawkes_counts_rust;
    fn hawkes_log_likelihood_rust;
    fn hawkes_fit_rust;
    fn copula_severity_rust;
    fn layer_loss_picks_rust;
    fn eventual_ruin_rust;
    fn finite_horizon_ruin_rust;
    fn wiener_hopf_rust;
    fn fft_bivariate_rust;
    fn joint_mean_above_rust;
    fn clash_rust;
    fn clash_aggregate_rust;
    fn compound_moments_rust;
    fn approximation_parameters_rust;
    fn approximation_eval_rust;
    fn compound;
    fn compound_auto_rust;
    fn recommend_grid_rust;
    fn recommend_portfolio_grid_rust;
    fn audit_grid_rust;
    fn validate_grid_rust;

    fn dyadic_lattice_step_rust;
    fn lattice_candidates_rust;
    fn lattice_bucket_rust;
    fn audit_portfolio_grid_rust;
    fn round_bucket_rust;
    fn occurrence_exceedance_rust;
    fn occurrence_pml_rust;
    fn attritional_losses_rust;
    fn ylt_file_hash_rust;
    fn year_correlation_for_ratio_rust;
    fn exposure_uniform_rust;
    impl EventSet;
    impl Timeline;
    fn aggregate_elt_values;
    fn aggregate_elt_units;
    fn aggregate_elt_to_json;
    fn aggregate_unit_elt_to_json;
    fn aggregate_elt_from_json;
    fn aggregate_ylt_to_json;
    fn aggregate_ylt_from_json;
    fn aggregate_elt_severity_moments;
    fn aggregate_elt_grid;
    fn aggregate_elt_simulate;
    fn aggregate_unit_elt_simulate;
}

/// Labels from dimension names and a list of character vectors.
fn labels_from(dims: Vec<String>, values: List) -> Result<Vec<(String, Vec<String>)>> {
    if dims.len() != values.len() {
        return Err(Error::Other(format!(
            "{} label names for {} label vectors",
            dims.len(),
            values.len()
        )));
    }
    dims.into_iter()
        .zip(values.values())
        .map(|(dim, v)| {
            let v: Vec<String> = v
                .as_string_vector()
                .ok_or_else(|| Error::Other(format!("label {dim:?} must be character")))?;
            Ok((dim, v))
        })
        .collect()
}

fn correlation_kind(kind: &str) -> Result<prospicio_prob::portfolio::CorrelationKind> {
    use prospicio_prob::portfolio::CorrelationKind;
    CorrelationKind::from_name(kind)
        .ok_or_else(|| crate::unknown_name("kind", kind, CorrelationKind::NAMES))
}

fn year_draws(draws: &str) -> Result<prospicio_aggregate::term::YearDraws> {
    use prospicio_aggregate::term::YearDraws;
    match draws {
        "same" => Ok(YearDraws::Same),
        "blocks" => Ok(YearDraws::Blocks),
        _ => Err(Error::Other(format!(
            "draws must be \"same\" or \"blocks\", not {draws:?}"
        ))),
    }
}

/// `(T r² − 1) / (T − 1)`.
#[extendr]
fn year_correlation_for_ratio_rust(n_years: f64, ratio: f64) -> Result<f64> {
    prospicio_aggregate::term::year_correlation_for_ratio(
        whole(n_years, "n_years")? as usize,
        ratio,
    )
    .map_err(to_r)
}

pub(crate) fn cover_basis(basis: &str) -> Result<prospicio_aggregate::timeline::CoverBasis> {
    use prospicio_aggregate::timeline::CoverBasis;
    CoverBasis::from_name(basis)
        .ok_or_else(|| crate::unknown_name("basis", basis, CoverBasis::NAMES))
}

/// An exposure from its shares, row-major over `n_years` rows.
pub(crate) fn exposure(
    shares: &[f64],
    n_years: f64,
) -> Result<prospicio_aggregate::timeline::Exposure> {
    let n = whole(n_years, "n_years")? as usize;
    if n == 0 || !shares.len().is_multiple_of(n) {
        return Err(Error::Other(format!(
            "{} shares do not make {n} rows",
            shares.len()
        )));
    }
    let rows = shares
        .chunks(shares.len() / n)
        .map(<[f64]>::to_vec)
        .collect();
    prospicio_aggregate::timeline::Exposure::new(rows).map_err(to_r)
}

/// The events of a term once, in accident months, with the aggregate
/// part by accident period.
#[extendr]
pub(crate) struct Timeline {
    pub(crate) inner: prospicio_aggregate::timeline::Timeline,
}

#[extendr]
impl Timeline {
    /// The timeline of `events` over `months`, the aggregate part spread
    /// by `pattern` (twelve weights, or `NULL` for uniform).
    fn new(events: Robj, months: f64, pattern: Nullable<Vec<f64>>) -> Result<Self> {
        let events = <&EventSet>::try_from(&events)
            .map_err(|_| Error::Other("events must be an event_set".into()))?;
        let inner = prospicio_aggregate::timeline::Timeline::new(
            events.inner.clone(),
            whole(months, "months")? as usize,
        )
        .map_err(to_r)?;
        Self::patterned(inner, pattern)
    }

    /// A timeline stitched from one event set per accident year.
    fn from_years(years: List, pattern: Nullable<Vec<f64>>) -> Result<Self> {
        let years = years
            .values()
            .map(|y| {
                <&EventSet>::try_from(&y)
                    .map(|e| e.inner.clone())
                    .map_err(|_| Error::Other("each year must be an event_set".into()))
            })
            .collect::<Result<Vec<_>>>()?;
        let inner = prospicio_aggregate::timeline::Timeline::from_years(&years).map_err(to_r)?;
        Self::patterned(inner, pattern)
    }

    /// The events, without the aggregate part.
    fn events(&self) -> EventSet {
        EventSet {
            inner: self.inner.events().clone(),
        }
    }

    fn months(&self) -> f64 {
        self.inner.months() as f64
    }

    fn aggregate_pattern(&self) -> Vec<f64> {
        self.inner.aggregate_pattern().to_vec()
    }

    fn has_aggregate_part(&self) -> bool {
        self.inner.has_aggregate_part()
    }

    /// The contract years under `basis`, with the exposure's shares
    /// row-major over `n_years` rows; with `sources`, a list of `years`
    /// and `sources` (each loss's index among the timeline's losses, from
    /// 1).
    fn years(&self, basis: &str, shares: &[f64], n_years: f64, sources: bool) -> Result<Robj> {
        let exposure = exposure(shares, n_years)?;
        let basis = cover_basis(basis)?;
        let (years, src) = if sources {
            let (y, s) = self
                .inner
                .years_with_sources(basis, &exposure)
                .map_err(to_r)?;
            (y, Some(s))
        } else {
            (self.inner.years(basis, &exposure).map_err(to_r)?, None)
        };
        let years = List::from_values(
            years
                .into_iter()
                .map(|inner| Robj::from(EventSet { inner })),
        );
        Ok(match src {
            None => years.into(),
            Some(src) => list!(
                years = years,
                sources = List::from_values(
                    src.into_iter()
                        .map(|s| { s.into_iter().map(|i| i as f64 + 1.0).collect::<Vec<f64>>() })
                )
            )
            .into(),
        })
    }
}

impl Timeline {
    fn patterned(
        inner: prospicio_aggregate::timeline::Timeline,
        pattern: Nullable<Vec<f64>>,
    ) -> Result<Self> {
        let inner = match pattern {
            Nullable::NotNull(p) => inner.with_aggregate_pattern(&p).map_err(to_r)?,
            Nullable::Null => inner,
        };
        Ok(Self { inner })
    }
}

/// `Exposure::uniform`'s shares, a year a row, with its `months`.
#[extendr]
fn exposure_uniform_rust(n_years: f64, policy_months: f64) -> Result<List> {
    let e = prospicio_aggregate::timeline::Exposure::uniform(
        whole(n_years, "n_years")? as usize,
        whole(policy_months, "policy_months")? as usize,
    )
    .map_err(to_r)?;
    let shares = e.shares();
    Ok(list!(
        shares = RMatrix::new_matrix(shares.len(), e.months(), |r, c| shares[r][c]),
        months = e.months() as f64
    ))
}

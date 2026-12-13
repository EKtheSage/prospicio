//! The completed triangle of a fit (`reserving-v02.md`, decision 38, issue
//! #1245): the observed cumulative cells and, below the diagonal, the
//! cells the fit projects, each row ending at the fit's own ultimate.
//!
//! A method with a point estimate fills each projected cell with its
//! expected cumulative value. The chain ladder develops the latest value by
//! its factors,
//!
//! ```text
//! C(i, k) = latest_i × CDF(latest age) / CDF(age k)
//! ```
//!
//! and a method with its own ultimate (expected loss, Bornhuetter-Ferguson,
//! Benktander, Cape Cod) lets its reserve emerge by the same pattern,
//!
//! ```text
//! C(i, k) = latest_i + reserve_i × (1/CDF(k) − 1/CDF(l)) / (1 − 1/CDF(l))
//! ```
//!
//! with `l` the origin's latest age, which for the Bornhuetter-Ferguson
//! method is `latest_i + expected loss_i × (1/CDF(k) − 1/CDF(l))` and for
//! the chain ladder the first formula. With a tail the grid has one more
//! age, one development period past the oldest, where every row is at its
//! ultimate.
//!
//! A method with a distribution also gives each projected cell a standard
//! deviation and percentiles ([`CellSpread`]) of the simulated cumulative
//! value, at the levels the user asks for ([`DEFAULT_LEVELS`] by default).
//! The bootstraps read them from the cells that
//! [`OdpBootstrap::fit_with_cells`](crate::OdpBootstrap::fit_with_cells) and
//! [`MackBootstrap::fit_with_cells`](crate::MackBootstrap::fit_with_cells)
//! keep; the draws themselves stay in the fit's `cells`.

use std::fmt;

use prospicio_core::{Lag, Period};
use prospicio_prob::risk::var_sorted;
use prospicio_prob::{KeyValue, PredictiveDistribution};

use crate::apc::ApcGlmFit;
use crate::bootstrap::{OdpBootstrapFit, OdpBootstrapFits};
use crate::chain_ladder::ChainLadderFit;
use crate::clark::ClarkFit;
use crate::error::{Error, Result};
use crate::expected_loss::{CapeCodFit, ExpectedLossFit};
use crate::mack::MackFit;
use crate::mack_bootstrap::{MackBootstrapFit, MackBootstrapFits};
use crate::odp_glm::OdpGlmFit;
use crate::pattern_draws::pattern_ages;
use crate::segments::{FitTable, SegmentFits};
use crate::triangle::{Segment, Triangle};
use crate::view::{MAX_COLS, MAX_ROWS, grid_html, grid_text};

/// The percentile levels of a cell when none are given: 5%, 50% and 95%.
pub const DEFAULT_LEVELS: [f64; 3] = [0.05, 0.5, 0.95];

/// What a cell of a [`CompletedTriangle`] holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CellStatus {
    /// A value of the triangle the fit was made on.
    Observed,
    /// A value the fit projects, after the origin's latest observed age.
    Projected,
    /// No value: a cell the triangle does not observe at or before the
    /// origin's latest age. A completed triangle does not fill holes.
    Missing,
}

/// The spread of each projected cell of a [`CompletedTriangle`] from a
/// method with a distribution: the standard deviation and percentiles of
/// the cell's simulated cumulative value.
#[derive(Debug, Clone, PartialEq)]
pub struct CellSpread {
    /// The percentile levels, each in `[0, 1]`, in the order asked for.
    pub levels: Vec<f64>,
    /// The number of simulations behind each cell.
    pub n_sims: usize,
    /// Standard deviation of each cell, row-major over origin × age as
    /// [`CompletedTriangle::values`]; `None` where the cell is not
    /// projected.
    pub std_dev: Vec<Option<f64>>,
    /// Percentiles of each cell, cell by cell in the same order and within
    /// a cell level by level (`percentiles[cell * levels.len() + level]`);
    /// `None` where the cell is not projected. A percentile is the
    /// smallest simulated value with at least that share of the
    /// simulations at or below it.
    pub percentiles: Vec<Option<f64>>,
}

/// A fit's completed triangle of one segment and measure: cumulative
/// values over origin × development age, observed up to each origin's
/// latest age and projected after it.
///
/// ```
/// use prospicio_reserving::{CellStatus, ChainLadder, DevelopmentColumn, Grain, Long, Month, Triangle};
///
/// let origin = [2020, 2020, 2021].map(Month::january);
/// let tri = Triangle::from_long(&Long {
///     keys: &[],
///     origin: &origin,
///     development: DevelopmentColumn::Age(&[12, 24, 12]),
///     values: &[("paid", &[100.0, 150.0, 200.0])],
///     origin_grain: Grain::Year,
///     development_grain: Grain::Year,
///     cumulative: true,
/// })?;
/// let fit = ChainLadder::default().fit(&tri, "paid")?;
/// let full = fit.completed(&tri, "paid")?;
/// assert_eq!(full.development, [12, 24]);
/// // 2021 is observed at 12 months and projected at 24, at its ultimate.
/// assert_eq!(full.get(1, 0), Some(200.0));
/// assert_eq!(full.get(1, 1), Some(300.0));
/// assert_eq!(full.status(1, 1), CellStatus::Projected);
/// assert_eq!(full.get(1, 1), Some(fit.ultimate[1]));
/// # Ok::<(), prospicio_reserving::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct CompletedTriangle {
    /// The measure column.
    pub column: String,
    /// Origin periods, oldest first.
    pub origins: Vec<Period>,
    /// Development ages in months, youngest first: the fit's ages and,
    /// when [`has_tail_age`](Self::has_tail_age), one more for the tail.
    pub development: Vec<Lag>,
    /// Whether the last age is the tail's, one development period past
    /// the triangle's oldest age, where every projected row is at its
    /// ultimate.
    pub has_tail_age: bool,
    /// Development position of each origin's latest observed value (0 for
    /// an origin with no observed cell, as a compartmental model's
    /// population origins, whose reserve is then its last value).
    pub latest_position: Vec<usize>,
    /// Cumulative values, row-major over origin × age; `None` where
    /// [`CellStatus::Missing`]. A projected cell of a method with a
    /// distribution is the mean of its simulated values.
    pub values: Vec<Option<f64>>,
    /// What each cell holds, laid out as `values`.
    pub status: Vec<CellStatus>,
    /// The ultimate each row ends at: the fit's, or for a method with a
    /// distribution the mean of the simulated ultimates.
    pub ultimate: Vec<f64>,
    /// The projected cells' standard deviations and percentiles, from a
    /// method with a distribution; `None` from a point estimate.
    pub spread: Option<CellSpread>,
    /// Each projected cell's analytic root mean squared error of
    /// prediction, row-major as [`values`](Self::values) (`None` where the
    /// cell is not projected), from a model with a closed form: the ODP
    /// and APC GLMs (parameter error by the delta method and process
    /// error, of the cumulative value given the latest). `None` from the
    /// others.
    pub prediction_error: Option<Vec<Option<f64>>>,
}

impl CompletedTriangle {
    fn at(&self, origin: usize, dev: usize) -> Option<usize> {
        (origin < self.origins.len() && dev < self.development.len())
            .then(|| origin * self.development.len() + dev)
    }

    /// The cumulative value at `origin`, `dev`; `None` where missing or
    /// out of range.
    pub fn get(&self, origin: usize, dev: usize) -> Option<f64> {
        self.values[self.at(origin, dev)?]
    }

    /// What the cell at `origin`, `dev` holds; [`CellStatus::Missing`]
    /// out of range.
    pub fn status(&self, origin: usize, dev: usize) -> CellStatus {
        self.at(origin, dev)
            .map_or(CellStatus::Missing, |at| self.status[at])
    }

    /// The incremental value at `origin`, `dev`: the cumulative value less
    /// the one at the age before (the value itself at the first age);
    /// `None` where either is missing.
    pub fn incremental(&self, origin: usize, dev: usize) -> Option<f64> {
        let value = self.get(origin, dev)?;
        match dev {
            0 => Some(value),
            _ => Some(value - self.get(origin, dev - 1)?),
        }
    }

    /// The standard deviation of the projected cell at `origin`, `dev`;
    /// `None` for any other cell and from a point estimate.
    pub fn std_dev(&self, origin: usize, dev: usize) -> Option<f64> {
        self.spread.as_ref()?.std_dev[self.at(origin, dev)?]
    }

    /// The analytic root mean squared error of prediction of the projected
    /// cell at `origin`, `dev`; `None` for any other cell and from a model
    /// without one.
    pub fn rmsep(&self, origin: usize, dev: usize) -> Option<f64> {
        self.prediction_error.as_ref()?[self.at(origin, dev)?]
    }

    /// The percentile at position `level` of the spread's levels of the
    /// projected cell at `origin`, `dev`; `None` for any other cell, from
    /// a point estimate and for a level out of range.
    pub fn percentile(&self, origin: usize, dev: usize, level: usize) -> Option<f64> {
        let spread = self.spread.as_ref()?;
        if level >= spread.levels.len() {
            return None;
        }
        spread.percentiles[self.at(origin, dev)? * spread.levels.len() + level]
    }

    /// The projected values alone, summed by origin less the latest value:
    /// each origin's reserve as the completed triangle has it (its last
    /// value less its latest observed one).
    pub fn reserves(&self) -> Vec<f64> {
        let last = self.development.len() - 1;
        (0..self.origins.len())
            .map(|o| {
                let latest = match self.status(o, self.latest_position[o]) {
                    CellStatus::Observed => self.get(o, self.latest_position[o]),
                    // An origin with no observed cell starts from nothing.
                    _ => Some(0.0),
                }
                .unwrap_or(f64::NAN);
                self.get(o, last).map_or(0.0, |v| v - latest)
            })
            .collect()
    }

    /// One row per cell that has a value, origin by origin and age by age:
    /// `origin`, `age`, then `value` (cumulative), `incremental` (NaN after
    /// a missing cell), `projected` (1 for a projected cell, 0 for an
    /// observed one), from a model with an analytic prediction error
    /// `rmsep`, and from a method with a distribution `std_dev` and one
    /// column per level named as [`level_name`] (`q05`, `q50`, `q95`), NaN
    /// on observed rows.
    pub fn to_long(&self) -> FitTable {
        let nd = self.development.len();
        let cells: Vec<(usize, usize)> = (0..self.origins.len())
            .flat_map(|o| (0..nd).map(move |d| (o, d)))
            .filter(|&(o, d)| self.get(o, d).is_some())
            .collect();
        let column = |f: &dyn Fn(usize, usize) -> Option<f64>| -> Vec<f64> {
            cells
                .iter()
                .map(|&(o, d)| f(o, d).unwrap_or(f64::NAN))
                .collect()
        };
        let mut values = vec![
            ("value".to_string(), column(&|o, d| self.get(o, d))),
            (
                "incremental".to_string(),
                column(&|o, d| self.incremental(o, d)),
            ),
            (
                "projected".to_string(),
                column(&|o, d| {
                    Some(f64::from(u8::from(
                        self.status(o, d) == CellStatus::Projected,
                    )))
                }),
            ),
        ];
        if self.prediction_error.is_some() {
            values.push(("rmsep".to_string(), column(&|o, d| self.rmsep(o, d))));
        }
        if let Some(spread) = &self.spread {
            values.push(("std_dev".to_string(), column(&|o, d| self.std_dev(o, d))));
            for (j, &level) in spread.levels.iter().enumerate() {
                values.push((level_name(level), column(&|o, d| self.percentile(o, d, j))));
            }
        }
        FitTable {
            keys: Vec::new(),
            origin: Some(cells.iter().map(|&(o, _)| self.origins[o]).collect()),
            age: Some(cells.iter().map(|&(_, d)| self.development[d]).collect()),
            values,
        }
    }

    /// The grid as text: a title line, then the origins down and the ages
    /// across, blank where a cell is missing, with at most `max_rows`
    /// origins and `max_cols` ages around a `...` (0 for no limit). The
    /// values right of each origin's latest age are the projected ones.
    pub fn to_text(&self, max_rows: usize, max_cols: usize) -> String {
        grid_text(
            &self.title(),
            &self.origins,
            &self.development,
            &self.values,
            max_rows,
            max_cols,
        )
    }

    /// The grid as an HTML table, truncated as [`to_text`](Self::to_text).
    pub fn to_html(&self, max_rows: usize, max_cols: usize) -> String {
        grid_html(
            &self.title(),
            &self.origins,
            &self.development,
            &self.values,
            max_rows,
            max_cols,
        )
    }

    fn title(&self) -> String {
        format!(
            "Completed triangle: {} (cumulative, projected after each origin's latest age{})",
            self.column,
            if self.has_tail_age {
                ", the last age the tail's"
            } else {
                ""
            }
        )
    }
}

impl fmt::Display for CompletedTriangle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_text(MAX_ROWS, MAX_COLS))
    }
}

/// The column name of a percentile level in the long table: `q` and the
/// level in percent, two digits before the decimal point and no trailing
/// zeros (`q05`, `q50`, `q95`, `q99.5`).
pub fn level_name(level: f64) -> String {
    let percent = format!("{:.6}", level * 100.0);
    let percent = percent.trim_end_matches('0').trim_end_matches('.');
    let whole = percent.split('.').next().map_or(0, str::len);
    format!("q{}{percent}", "0".repeat(2usize.saturating_sub(whole)))
}

pub(crate) fn err(why: String) -> Error {
    Error::Completed(why)
}

/// The triangle's segment of `column`, checked to be the one `fit` was
/// made on: the same origins and ages and each origin's latest value.
pub(crate) fn history(fit: &ChainLadderFit, triangle: &Triangle, column: &str) -> Result<Segment> {
    let segment = triangle.segment(column)?;
    let ages = &fit.development.development;
    if segment.origins != fit.origins || &segment.ages != ages {
        return Err(err(format!(
            "the triangle's column {column:?} has {} origins and ages {:?}, the fit {} origins \
             and ages {:?}: give the triangle and column the fit was made on (a fit of a latest \
             diagonal, whose ages are its pattern's grid, takes its diagonal: completed_diagonal)",
            segment.origins.len(),
            segment.ages,
            fit.origins.len(),
            ages
        )));
    }
    for (o, origin) in fit.origins.iter().enumerate() {
        if segment.latest(o)? != (fit.latest_position[o], fit.latest[o]) {
            return Err(err(format!(
                "origin {origin}'s latest value in column {column:?} is not the fit's: give the \
                 triangle and column the fit was made on"
            )));
        }
    }
    Ok(segment)
}

/// The observed part of a completed triangle on `n_dev` ages (the
/// segment's, and one more with a tail age): values and statuses.
pub(crate) fn observed(
    segment: &Segment,
    latest: &[usize],
    n_dev: usize,
) -> (Vec<Option<f64>>, Vec<CellStatus>) {
    let mut values = vec![None; segment.n_origins * n_dev];
    let mut status = vec![CellStatus::Missing; values.len()];
    for o in 0..segment.n_origins {
        for d in 0..=latest[o] {
            if let Some(v) = segment.get(o, d) {
                values[o * n_dev + d] = Some(v);
                status[o * n_dev + d] = CellStatus::Observed;
            }
        }
    }
    (values, status)
}

/// The completed triangle of a point estimate: `fit`'s pattern and
/// `ultimate` per origin (the chain ladder's own, or another method's),
/// on the triangle the fit was made on.
///
/// Each origin's reserve emerges by the pattern's shares `1 / cdf` from
/// its latest age on, and its last cell is the ultimate exactly. An origin
/// the pattern has fully developed at its latest age (a factor to
/// ultimate of exactly 1) has nothing left to emerge: its later cells
/// stay at the latest value, whatever the method's ultimate.
pub(crate) fn from_pattern(
    fit: &ChainLadderFit,
    ultimate: &[f64],
    triangle: &Triangle,
    column: &str,
) -> Result<CompletedTriangle> {
    let segment = history(fit, triangle, column)?;
    Ok(project(fit, ultimate, column, |nd| {
        observed(&segment, &fit.latest_position, nd)
    }))
}

/// [`from_pattern`] on the observed cells `observed(n_dev)` lays out over
/// the grid's `n_dev` ages: the triangle's history, or a latest diagonal's
/// latest cells alone.
pub(crate) fn project(
    fit: &ChainLadderFit,
    ultimate: &[f64],
    column: &str,
    observed: impl FnOnce(usize) -> (Vec<Option<f64>>, Vec<CellStatus>),
) -> CompletedTriangle {
    let ages = &fit.development.development;
    let has_tail_age = fit.cdf.last().is_some_and(|f| (f - 1.0).abs() > 1e-12);
    let development = pattern_ages(ages, has_tail_age);
    let nd = development.len();
    let (mut values, mut status) = observed(nd);
    // The share of the ultimate emerged at each age; 1 at the tail's.
    let share = |k: usize| fit.cdf.get(k).map_or(1.0, |f| 1.0 / f);
    for (o, &l) in fit.latest_position.iter().enumerate() {
        let latest = fit.latest[o];
        let reserve = ultimate[o] - latest;
        let left = 1.0 - share(l);
        for k in l + 1..nd {
            let value = if left == 0.0 {
                latest
            } else if k == nd - 1 {
                ultimate[o]
            } else {
                latest + reserve * ((share(k) - share(l)) / left)
            };
            values[o * nd + k] = Some(value);
            status[o * nd + k] = CellStatus::Projected;
        }
    }
    CompletedTriangle {
        column: column.to_string(),
        origins: fit.origins.clone(),
        development,
        has_tail_age,
        latest_position: fit.latest_position.clone(),
        values,
        status,
        ultimate: ultimate.to_vec(),
        spread: None,
        prediction_error: None,
    }
}

/// The projected cells of a bootstrap fit summarised without their draws
/// (`reserving-v02.md` decision 38 item 12, #1246): for each cell after an
/// origin's latest age, the mean, standard deviation and percentiles of
/// its simulated cumulative value, the latest value plus the simulation's
/// increments up to the cell. [`OdpBootstrap`](crate::OdpBootstrap) and
/// [`MackBootstrap`](crate::MackBootstrap) keep one per segment at their
/// `cell_levels` (5%, 50% and 95% by default) and drop the draws, unless
/// the fit keeps its cells; a fit's `completed` reads it.
#[derive(Debug, Clone, PartialEq)]
pub struct CellSummary {
    /// The percentile levels, each in `[0, 1]`, in the order asked for.
    pub levels: Vec<f64>,
    /// The number of simulations behind each cell.
    pub n_sims: usize,
    /// Each projected cell's origin and age in months, origin by origin and
    /// within an origin age by age; with a tail, one more age per origin
    /// one development period past the oldest. Empty when no cell is
    /// projected (a fully developed triangle with no tail).
    pub cells: Vec<(Period, Lag)>,
    /// The mean of each cell's simulated cumulative value.
    pub mean: Vec<f64>,
    /// The standard deviation of each cell's simulated cumulative value.
    pub std_dev: Vec<f64>,
    /// The percentiles, cell by cell and within a cell level by level
    /// (`percentiles[cell * levels.len() + level]`), each the smallest
    /// simulated value with at least that share of the simulations at or
    /// below it.
    pub percentiles: Vec<f64>,
}

impl CellSummary {
    /// The summary of no cell.
    pub(crate) fn empty(levels: &[f64], n_sims: usize) -> Self {
        Self {
            levels: levels.to_vec(),
            n_sims,
            cells: Vec::new(),
            mean: Vec::new(),
            std_dev: Vec::new(),
            percentiles: Vec::new(),
        }
    }

    /// The summary of one segment's incremental `cells` (dimensions
    /// `origin` and `development`, after any key dimensions, as the
    /// bootstraps write them), each origin's values accumulated from
    /// `fit`'s latest value. Fails with [`Error::InvalidSetting`] for a
    /// level outside `[0, 1]`.
    pub(crate) fn of_cells(
        origins: &[Period],
        latest: &[f64],
        cells: &PredictiveDistribution,
        levels: &[f64],
    ) -> Result<Self> {
        let key = |j: usize| -> Result<(Period, Lag)> {
            // A segment's cells of a fit over segments lead with its key values.
            match &cells.components()[j][..] {
                [.., KeyValue::Period(origin), KeyValue::Int(age)] => Ok((*origin, *age as Lag)),
                _ => Err(err(
                    "the cells are not keyed by origin and development age: give one segment's \
                     cells"
                        .into(),
                )),
            }
        };
        let keys = (0..cells.n_components())
            .map(key)
            .collect::<Result<Vec<_>>>()?;
        let n = cells.n_components();
        let rows = cells.draw_matrix();
        Self::of_draws(
            origins,
            latest,
            &keys,
            cells.n_sims(),
            |i, j| rows[i * n + j],
            levels,
        )
    }

    /// The summary of one segment's incremental cells `keys` (origin and
    /// age), `value(i, j)` the draw of simulation `i` for cell `j`, each
    /// origin of `origins` accumulated from its `latest` value in the order
    /// of `keys`.
    pub(crate) fn of_draws(
        origins: &[Period],
        latest: &[f64],
        keys: &[(Period, Lag)],
        n_sims: usize,
        value: impl Fn(usize, usize) -> f64,
        levels: &[f64],
    ) -> Result<Self> {
        Self::summarise(origins, Some(latest), keys, n_sims, value, levels)
    }

    /// The summary of one segment's cumulative cells `keys` (origin and
    /// age), `value(i, j)` the cumulative value of simulation `i` at cell
    /// `j`: the draws of a model that simulates the cumulative values
    /// themselves.
    #[cfg(feature = "bayes")]
    pub(crate) fn of_cumulative(
        origins: &[Period],
        keys: &[(Period, Lag)],
        n_sims: usize,
        value: impl Fn(usize, usize) -> f64,
        levels: &[f64],
    ) -> Result<Self> {
        Self::summarise(origins, None, keys, n_sims, value, levels)
    }

    /// [`of_draws`](Self::of_draws) with `latest`, each draw an increment;
    /// [`of_cumulative`](Self::of_cumulative) without, each draw the value.
    fn summarise(
        origins: &[Period],
        latest: Option<&[f64]>,
        keys: &[(Period, Lag)],
        n_sims: usize,
        value: impl Fn(usize, usize) -> f64,
        levels: &[f64],
    ) -> Result<Self> {
        check_levels(levels)?;
        let at =
            keys.iter()
                .map(|(origin, _)| {
                    origins.iter().position(|p| p == origin).ok_or_else(|| {
                        err(format!("a cell's origin {origin} is not one of the fit's"))
                    })
                })
                .collect::<Result<Vec<_>>>()?;
        let mut summary = Self::empty(levels, n_sims);
        let mut sorted = vec![0.0; n_sims];
        for (o, origin) in origins.iter().enumerate() {
            let mut running = vec![latest.map_or(0.0, |l| l[o]); n_sims];
            for (j, &(_, age)) in keys.iter().enumerate().filter(|&(j, _)| at[j] == o) {
                for (i, total) in running.iter_mut().enumerate() {
                    match latest {
                        Some(_) => *total += value(i, j),
                        None => *total = value(i, j),
                    }
                }
                if running.iter().any(|x| !x.is_finite()) {
                    return Err(err(format!(
                        "origin {origin}'s simulated cells are not finite"
                    )));
                }
                // As `Sampled`: the mean, the two-pass variance and the
                // percentiles of the sorted draws.
                let n = n_sims as f64;
                let mean = running.iter().sum::<f64>() / n;
                let variance = running.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n;
                sorted.copy_from_slice(&running);
                sorted.sort_unstable_by(f64::total_cmp);
                summary.cells.push((*origin, age));
                summary.mean.push(mean);
                summary.std_dev.push(variance.sqrt());
                for &level in levels {
                    summary.percentiles.push(var_sorted(&sorted, level)?);
                }
            }
        }
        Ok(summary)
    }

    /// The position in [`levels`](Self::levels) of each of `asked`, or an
    /// error naming the levels kept.
    fn positions(&self, asked: &[f64]) -> Result<Vec<usize>> {
        asked
            .iter()
            .map(|level| {
                self.levels.iter().position(|l| l == level).ok_or_else(|| {
                    err(format!(
                        "the fit kept the percentiles at {:?}, not at {level}: ask for those, or \
                         fit with cell_levels including it, or keep the cells to read any level",
                        self.levels
                    ))
                })
            })
            .collect()
    }
}

/// Each level in `[0, 1]`, or [`Error::InvalidSetting`].
pub(crate) fn check_levels(levels: &[f64]) -> Result<()> {
    match levels.iter().find(|p| !(0.0..=1.0).contains(*p)) {
        Some(bad) => Err(Error::InvalidSetting {
            name: "levels",
            value: *bad,
            expected: "each percentile level in [0, 1]",
        }),
        None => Ok(()),
    }
}

/// The completed triangle of a bootstrap from its cell summary: each
/// projected cell the summary's mean, with its standard deviation and its
/// percentiles at `levels`, which must be among the summary's (all of them,
/// in its order, when `levels` is empty).
pub(crate) fn from_summary(
    fit: &ChainLadderFit,
    summary: &CellSummary,
    levels: &[f64],
    triangle: &Triangle,
    column: &str,
) -> Result<CompletedTriangle> {
    let segment = history(fit, triangle, column)?;
    let ages = &fit.development.development;
    let oldest = ages.last().copied().unwrap_or(0);
    let has_tail_age = summary.cells.iter().any(|&(_, age)| age > oldest);
    let rows = Rows {
        origins: &fit.origins,
        latest: &fit.latest,
        latest_position: &fit.latest_position,
        development: pattern_ages(ages, has_tail_age),
        has_tail_age,
    };
    fill(&segment, rows, summary, levels, column)
}

/// The rows of a completed triangle: each origin's latest value and its
/// position, and the ages of the grid, past the observed ones those the
/// fit projects to.
pub(crate) struct Rows<'a> {
    pub(crate) origins: &'a [Period],
    pub(crate) latest: &'a [f64],
    pub(crate) latest_position: &'a [usize],
    pub(crate) development: Vec<Lag>,
    pub(crate) has_tail_age: bool,
}

/// The completed triangle of the observed `segment` on the grid of `rows`,
/// each projected cell from `summary` at `levels` as [`from_summary`].
pub(crate) fn fill(
    segment: &Segment,
    rows: Rows<'_>,
    summary: &CellSummary,
    levels: &[f64],
    column: &str,
) -> Result<CompletedTriangle> {
    let (values, status) = observed(segment, rows.latest_position, rows.development.len());
    let starts: Vec<usize> = rows.latest_position.iter().map(|l| l + 1).collect();
    fill_grid((values, status), &starts, rows, summary, levels, column)
}

/// [`fill`] on an observed grid already laid out over `rows`' ages: each
/// origin's projected cells from position `starts[o]` on (0 for an origin
/// with no observed cell).
pub(crate) fn fill_grid(
    observed: (Vec<Option<f64>>, Vec<CellStatus>),
    starts: &[usize],
    rows: Rows<'_>,
    summary: &CellSummary,
    levels: &[f64],
    column: &str,
) -> Result<CompletedTriangle> {
    let levels = if levels.is_empty() {
        &summary.levels[..]
    } else {
        levels
    };
    check_levels(levels)?;
    let picks = summary.positions(levels)?;
    let Rows {
        origins,
        latest,
        latest_position,
        development,
        has_tail_age,
    } = rows;
    let nd = development.len();
    let (mut values, mut status) = observed;
    let nl = summary.levels.len();
    let mut std_dev = vec![None; values.len()];
    let mut percentiles = vec![None; values.len() * levels.len()];
    let mut ultimate = latest.to_vec();
    let mut next_cell = 0;
    for (o, &start) in starts.iter().enumerate() {
        let mut next = start;
        while let Some(&(origin, age)) = summary.cells.get(next_cell) {
            if origin != origins[o] {
                break;
            }
            if development.get(next) != Some(&age) {
                return Err(err(format!(
                    "origin {}'s cells are not its ages after the latest in order (age {age} \
                     where {:?} was expected): give the cells of the fit the triangle was fitted \
                     with",
                    origins[o],
                    development.get(next)
                )));
            }
            let at = o * nd + next;
            values[at] = Some(summary.mean[next_cell]);
            status[at] = CellStatus::Projected;
            std_dev[at] = Some(summary.std_dev[next_cell]);
            for (q, &p) in picks.iter().enumerate() {
                percentiles[at * levels.len() + q] = Some(summary.percentiles[next_cell * nl + p]);
            }
            ultimate[o] = summary.mean[next_cell];
            next_cell += 1;
            next += 1;
        }
        if next != nd {
            return Err(err(format!(
                "origin {} has {} cells after its latest age, not {}: give the cells of the fit \
                 the triangle was fitted with",
                origins[o],
                next - start,
                nd - start
            )));
        }
    }
    if next_cell != summary.cells.len() {
        return Err(err(
            "the cells' origins are not the fit's, in order: give the cells of the fit the \
             triangle was fitted with"
                .into(),
        ));
    }
    Ok(CompletedTriangle {
        column: column.to_string(),
        origins: origins.to_vec(),
        development,
        has_tail_age,
        latest_position: latest_position.to_vec(),
        values,
        status,
        ultimate,
        spread: Some(CellSpread {
            levels: levels.to_vec(),
            n_sims: summary.n_sims,
            std_dev,
            percentiles,
        }),
        prediction_error: None,
    })
}

/// The completed triangle of a bootstrap from its kept cells, at any
/// `levels` ([`DEFAULT_LEVELS`] when empty).
pub(crate) fn from_cell_draws(
    fit: &ChainLadderFit,
    cells: &PredictiveDistribution,
    levels: &[f64],
    triangle: &Triangle,
    column: &str,
) -> Result<CompletedTriangle> {
    let levels = if levels.is_empty() {
        &DEFAULT_LEVELS[..]
    } else {
        levels
    };
    let summary = CellSummary::of_cells(&fit.origins, &fit.latest, cells, levels)?;
    from_summary(fit, &summary, levels, triangle, column)
}

/// The error of a bootstrap fit that kept neither its cells nor their
/// summary.
pub(crate) fn no_cells(method: &'static str) -> Error {
    Error::NotSupported {
        setting: "cell_levels",
        method,
        reason: "the fit kept neither the cells' summary (its cell_levels were empty) nor the \
                 cells, which the cells' percentiles are read from: fit with cell_levels, or \
                 with fit_with_cells",
    }
}

/// A bootstrap's completed triangle from its `summary` when it has every
/// level asked for (all of its own when `levels` is empty), otherwise from
/// its kept `cells`; [`no_cells`] when it has neither.
fn from_bootstrap(
    fit: &ChainLadderFit,
    cells: Option<&PredictiveDistribution>,
    summary: Option<&CellSummary>,
    levels: &[f64],
    triangle: &Triangle,
    column: &str,
    method: &'static str,
) -> Result<CompletedTriangle> {
    let covers = |s: &CellSummary| levels.iter().all(|l| s.levels.contains(l));
    match (summary, cells) {
        (Some(s), _) if covers(s) => from_summary(fit, s, levels, triangle, column),
        (_, Some(c)) => from_cell_draws(fit, c, levels, triangle, column),
        (Some(s), None) => from_summary(fit, s, levels, triangle, column),
        (None, None) => Err(no_cells(method)),
    }
}

impl ChainLadderFit {
    /// The completed triangle: the observed cumulative cells of `column`
    /// of `triangle`, which the fit was made on, and after each origin's
    /// latest age its value developed by the fit's factors,
    /// `latest × cdf(latest age) / cdf(age)`, ending at the ultimate (with
    /// a tail at one more age, one development period past the oldest).
    ///
    /// Fails with [`Error::Completed`] when the triangle's column is not
    /// the one the fit was made on (other origins, ages or latest values;
    /// a fit of a latest diagonal completes with
    /// [`completed_diagonal`](Self::completed_diagonal)), and as reading the
    /// column does (an unknown column, several segments).
    pub fn completed(&self, triangle: &Triangle, column: &str) -> Result<CompletedTriangle> {
        from_pattern(self, &self.ultimate, triangle, column)
    }
}

impl OdpGlmFit {
    /// The completed triangle of the ODP GLM (or any family of
    /// [`OdpGlm`](crate::OdpGlm)) on the triangle and column it was fitted
    /// on: each origin's latest value plus its fitted future increments
    /// ([`future_means`](Self::future_means)), so each row ends at the
    /// latest plus the reserve, and each projected cell's analytic
    /// prediction error ([`CompletedTriangle::prediction_error`]): the
    /// delta method's parameter error and the process error of the
    /// cumulative value, as [`prediction_error`](Self::prediction_error)
    /// gives the reserve's. No percentiles: those come from
    /// [`completed_simulated`](Self::completed_simulated).
    ///
    /// Fails with [`Error::Completed`] when the triangle or column is not
    /// the one the fit was made on.
    pub fn completed(&self, triangle: &Triangle, column: &str) -> Result<CompletedTriangle> {
        let (segment, latest_position, latest) = glm_history(self, triangle, column)?;
        let nd = segment.ages.len();
        let (mut values, mut status) = observed(&segment, &latest_position, nd);
        let errors = self.cell_prediction_errors()?;
        let mut prediction_error = vec![None; values.len()];
        let mut running = latest.clone();
        for (i, &(origin, age)) in self.future.iter().enumerate() {
            let (o, d) = glm_cell(self, &segment, origin, age)?;
            running[o] += self.future_means[i];
            values[o * nd + d] = Some(running[o]);
            status[o * nd + d] = CellStatus::Projected;
            prediction_error[o * nd + d] = Some(errors[i]);
        }
        Ok(CompletedTriangle {
            column: column.to_string(),
            origins: self.origins.clone(),
            development: segment.ages.clone(),
            has_tail_age: false,
            latest_position,
            values,
            status,
            ultimate: running,
            spread: None,
            prediction_error: Some(prediction_error),
        })
    }

    /// [`completed`](Self::completed) with each projected cell's
    /// standard deviation and percentiles at `levels` ([`DEFAULT_LEVELS`]
    /// when empty) over `n_sims` simulations of
    /// [`predict_distribution`](Self::predict_distribution) with `seed`:
    /// each projected value is the mean of the simulated cumulative values,
    /// and the analytic prediction errors stay beside them. The draws are
    /// not kept: [`predict_distribution`](Self::predict_distribution) with
    /// the same `n_sims` and `seed` gives the same ones.
    ///
    /// Fails as [`completed`](Self::completed), and with
    /// [`Error::InvalidSetting`] for a level outside `[0, 1]`.
    pub fn completed_simulated(
        &self,
        triangle: &Triangle,
        column: &str,
        levels: &[f64],
        n_sims: usize,
        seed: u64,
    ) -> Result<CompletedTriangle> {
        let levels = if levels.is_empty() {
            &DEFAULT_LEVELS[..]
        } else {
            levels
        };
        check_levels(levels)?;
        let point = self.completed(triangle, column)?;
        let (segment, latest_position, latest) = glm_history(self, triangle, column)?;
        let summary = if self.future.is_empty() {
            CellSummary::empty(levels, n_sims)
        } else {
            let draws = self.predict_distribution(n_sims, seed)?;
            CellSummary::of_cells(&self.origins, &latest, &draws, levels)?
        };
        let rows = Rows {
            origins: &self.origins,
            latest: &latest,
            latest_position: &latest_position,
            development: segment.ages.clone(),
            has_tail_age: false,
        };
        let mut completed = fill(&segment, rows, &summary, levels, column)?;
        completed.prediction_error = point.prediction_error;
        Ok(completed)
    }
}

impl ApcGlmFit {
    /// The completed triangle of the APC GLM, as
    /// [`OdpGlmFit::completed`] on its [`fit`](Self::fit): the future cells
    /// carry the extrapolated period effects.
    pub fn completed(&self, triangle: &Triangle, column: &str) -> Result<CompletedTriangle> {
        self.fit.completed(triangle, column)
    }

    /// The same with each projected cell's spread, as
    /// [`OdpGlmFit::completed_simulated`].
    pub fn completed_simulated(
        &self,
        triangle: &Triangle,
        column: &str,
        levels: &[f64],
        n_sims: usize,
        seed: u64,
    ) -> Result<CompletedTriangle> {
        self.fit
            .completed_simulated(triangle, column, levels, n_sims, seed)
    }
}

/// The triangle's segment of `column`, checked to be the one the GLM was
/// fitted on, with each origin's latest position and value.
fn glm_history(
    fit: &OdpGlmFit,
    triangle: &Triangle,
    column: &str,
) -> Result<(Segment, Vec<usize>, Vec<f64>)> {
    let segment = triangle.segment(column)?;
    if segment.origins != fit.origins {
        return Err(err(format!(
            "the triangle's column {column:?} has {} origins, the fit {}: give the triangle and \
             column the fit was made on",
            segment.origins.len(),
            fit.origins.len()
        )));
    }
    let mut latest_position = Vec::with_capacity(fit.origins.len());
    let mut latest = Vec::with_capacity(fit.origins.len());
    for o in 0..fit.origins.len() {
        let (position, value) = segment.latest(o)?;
        latest_position.push(position);
        latest.push(value);
    }
    // Each origin's future cells are its ages after the latest, in order.
    let mut next: Vec<usize> = latest_position.iter().map(|l| l + 1).collect();
    for &(origin, age) in &fit.future {
        let (o, d) = glm_cell(fit, &segment, origin, age)?;
        if d != next[o] {
            return Err(err(format!(
                "origin {origin}'s future cell at {age} months is not the age after its latest \
                 in column {column:?}: give the triangle and column the fit was made on"
            )));
        }
        next[o] += 1;
    }
    if let Some(o) = (0..next.len()).find(|&o| next[o] != segment.ages.len()) {
        return Err(err(format!(
            "origin {}'s future cells do not reach the triangle's last age in column \
             {column:?}: give the triangle and column the fit was made on",
            fit.origins[o]
        )));
    }
    Ok((segment, latest_position, latest))
}

/// The origin and age positions of a GLM's future cell.
fn glm_cell(
    fit: &OdpGlmFit,
    segment: &Segment,
    origin: Period,
    age: Lag,
) -> Result<(usize, usize)> {
    let o = fit
        .origins
        .iter()
        .position(|p| *p == origin)
        .ok_or_else(|| {
            err(format!(
                "the future cell's origin {origin} is not the fit's"
            ))
        })?;
    let d = segment.ages.iter().position(|a| *a == age).ok_or_else(|| {
        err(format!(
            "the future cell at {age} months is at none of the triangle's ages"
        ))
    })?;
    Ok((o, d))
}

impl MackFit {
    /// The completed triangle of the chain ladder under Mack's model
    /// ([`ChainLadderFit::completed`]), with each projected cell's Mack
    /// standard error ([`CompletedTriangle::prediction_error`]): the
    /// recursions of [`standard_error`](MackFit::standard_error) stopped at
    /// the cell's age, `sqrt(process + parameter variance)` of its
    /// cumulative value, so each row's last cell (the tail's, with a tail)
    /// carries the origin's standard error. No percentiles: Mack's model
    /// gives only the first two moments; [`MackBootstrapFit::completed`]
    /// gives percentiles.
    ///
    /// Errors as [`ChainLadderFit::completed`].
    pub fn completed(&self, triangle: &Triangle, column: &str) -> Result<CompletedTriangle> {
        let mut completed = self.chain_ladder.completed(triangle, column)?;
        let nd = completed.development.len();
        let mut prediction_error = vec![None; completed.values.len()];
        for (o, row) in self.cell_standard_errors().into_iter().enumerate() {
            let start = completed.latest_position[o];
            // Step `j` ends at age `start + j + 1`; without a tail age the
            // last step (a tail of 1) ends past the grid.
            for (j, se) in row.into_iter().enumerate() {
                let d = start + j + 1;
                if d < nd && completed.status[o * nd + d] == CellStatus::Projected {
                    prediction_error[o * nd + d] = Some(se);
                }
            }
        }
        completed.prediction_error = Some(prediction_error);
        Ok(completed)
    }
}

impl ClarkFit {
    /// The completed triangle by the growth curve: the observed cumulative
    /// cells of `column` of `triangle`, which the fit was made on, and
    /// after each origin's latest age `l` its reserve emerging by the
    /// curve,
    ///
    /// ```text
    /// latest + reserve × (G(age) − G(l)) / (G(max) − G(l))
    /// ```
    ///
    /// with `G` at the curve ages ([`growth`](Self::growth)) and `max` the
    /// fit's `max_age` (infinity by default), so a Clark LDF cell is
    /// `latest × G(age) / G(l)` and a Cape Cod cell `latest + ELR ×
    /// exposure × (G(age) − G(l))`. Unless `max_age` is the triangle's last
    /// age, the grid has one more age, one development period past the
    /// oldest, holding each origin's ultimate (development to `max_age`).
    ///
    /// Each projected cell carries its standard error in
    /// [`CompletedTriangle::prediction_error`], as the fit's
    /// [`standard_error`](Self::standard_error) for the reserve: the
    /// process variance `scale` times the expected emergence from the
    /// latest age to the cell, and the delta method's parameter variance on
    /// it from [`covariance`](Self::covariance) (a negative one set to 0,
    /// NaN when the covariance is). The last cell's is the origin's
    /// standard error, R's process risk of a Clark LDF fit with `max_age`
    /// included.
    ///
    /// Errors as [`ChainLadderFit::completed`].
    pub fn completed(&self, triangle: &Triangle, column: &str) -> Result<CompletedTriangle> {
        let cl = &self.chain_ladder;
        let segment = history(cl, triangle, column)?;
        let ages = &cl.development.development;
        let last_age = f64::from(*ages.last().expect("a fit has ages"));
        let max_age = self.max_age.unwrap_or(f64::INFINITY);
        let has_tail_age = max_age > last_age;
        let development = pattern_ages(ages, has_tail_age);
        let nd = development.len();
        let (mut values, mut status) = observed(&segment, &cl.latest_position, nd);
        let mut prediction_error = vec![None; values.len()];
        let (curve, omega, theta) = (self.curve, self.omega, self.theta);
        let n_par = self.covariance.len();
        let n_groups = n_par - 2;
        let cape_cod = self.exposure.is_some();
        // The development age of grid position `k`: `max_age` at the tail.
        let age_at = |k: usize| {
            if k < ages.len() {
                f64::from(ages[k])
            } else {
                max_age
            }
        };
        let reserves = self.reserves();
        for (o, &l) in cl.latest_position.iter().enumerate() {
            let x_l = self.curve_age(age_at(l));
            let (g_l, dg_l) = (
                curve.value(x_l, omega, theta),
                curve.gradient(x_l, omega, theta),
            );
            let g_max = self.growth(max_age);
            let u = self.expected_ultimate[o];
            for k in l + 1..nd {
                let x = self.curve_age(age_at(k));
                let (g, dg) = (
                    curve.value(x, omega, theta),
                    curve.gradient(x, omega, theta),
                );
                let value = if k == nd - 1 {
                    self.ultimate[o]
                } else {
                    cl.latest[o] + reserves[o] * (g - g_l) / (g_max - g_l)
                };
                values[o * nd + k] = Some(value);
                status[o * nd + k] = CellStatus::Projected;
                // The expected emergence from the latest age to the cell
                // and its gradient in (ultimates or ELR, omega, theta).
                let mut gradient = vec![0.0; n_par];
                let (group, emerged) = if cape_cod {
                    let e = self.exposure.as_ref().expect("Cape Cod has exposure")[o];
                    (0, e * (g - g_l))
                } else {
                    (o, g - g_l)
                };
                gradient[group] = emerged;
                gradient[n_groups] = u * (dg[0] - dg_l[0]);
                gradient[n_groups + 1] = u * (dg[1] - dg_l[1]);
                // R's Clark LDF process risk to `max_age` reads the curve
                // at `max_age` itself, not at its curve age.
                let g_process = if !cape_cod && k == nd - 1 && self.max_age.is_some() {
                    curve.value(max_age, omega, theta)
                } else {
                    g
                };
                let process = self.scale * u * (g_process - g_l);
                let parameter: f64 = (0..n_par)
                    .map(|r| {
                        gradient[r]
                            * (0..n_par)
                                .map(|s| self.covariance[r][s] * gradient[s])
                                .sum::<f64>()
                    })
                    .sum();
                // `f64::max` would turn a NaN covariance's variance into 0.
                let parameter = if parameter < 0.0 { 0.0 } else { parameter };
                prediction_error[o * nd + k] = Some((process + parameter).sqrt());
            }
        }
        Ok(CompletedTriangle {
            column: column.to_string(),
            origins: cl.origins.clone(),
            development,
            has_tail_age,
            latest_position: cl.latest_position.clone(),
            values,
            status,
            ultimate: self.ultimate.clone(),
            spread: None,
            prediction_error: Some(prediction_error),
        })
    }
}

impl ExpectedLossFit {
    /// The completed triangle: the observed cumulative cells of `column`
    /// of `triangle`, which the fit was made on, and after each origin's
    /// latest age its reserve emerging by the development pattern,
    ///
    /// ```text
    /// latest + reserve × (1/cdf(age) − 1/cdf(latest age)) / (1 − 1/cdf(latest age))
    /// ```
    ///
    /// ending at this method's ultimate. For Bornhuetter-Ferguson that is
    /// `latest + expected loss × (1/cdf(age) − 1/cdf(latest age))`. An
    /// origin whose factor to ultimate is exactly 1 at its latest age has
    /// no development left: its later cells (a tail age) stay at the
    /// latest value, whatever the method's ultimate.
    ///
    /// Errors as [`ChainLadderFit::completed`].
    pub fn completed(&self, triangle: &Triangle, column: &str) -> Result<CompletedTriangle> {
        from_pattern(&self.chain_ladder, &self.ultimate, triangle, column)
    }
}

impl CapeCodFit {
    /// The completed triangle, as [`ExpectedLossFit::completed`].
    pub fn completed(&self, triangle: &Triangle, column: &str) -> Result<CompletedTriangle> {
        self.expected_loss.completed(triangle, column)
    }
}

impl OdpBootstrapFit {
    /// The completed triangle with each projected cell's spread: the mean,
    /// standard deviation and percentiles at `levels` (each in `[0, 1]`) of
    /// the cell's simulated cumulative value, the latest value plus the
    /// simulation's increments up to the cell. Each row's last mean is the
    /// latest value plus the mean simulated reserve. With a tail the grid
    /// has one more age.
    ///
    /// It reads the fit's [`cell_summary`](Self::cell_summary), kept at
    /// [`OdpBootstrap::cell_levels`](crate::OdpBootstrap::cell_levels)
    /// (5%, 50% and 95% by default), when that has every level asked for;
    /// an empty `levels` asks for all of them. Other levels are read from
    /// the cells of
    /// [`OdpBootstrap::fit_with_cells`](crate::OdpBootstrap::fit_with_cells)
    /// ([`DEFAULT_LEVELS`] when `levels` is empty and there is no summary),
    /// and without the cells are [`Error::Completed`]. A fit that kept
    /// neither fails with [`Error::NotSupported`]. Other errors as
    /// [`ChainLadderFit::completed`], and [`Error::InvalidSetting`] for a
    /// level outside `[0, 1]`.
    pub fn completed(
        &self,
        triangle: &Triangle,
        column: &str,
        levels: &[f64],
    ) -> Result<CompletedTriangle> {
        from_bootstrap(
            &self.chain_ladder,
            self.cells.as_ref(),
            self.cell_summary.as_ref(),
            levels,
            triangle,
            column,
            "OdpBootstrapFit::completed",
        )
    }
}

impl MackBootstrapFit {
    /// The completed triangle with each projected cell's spread, as
    /// [`OdpBootstrapFit::completed`], from the fit's
    /// [`cell_summary`](Self::cell_summary) or the cells of
    /// [`MackBootstrap::fit_with_cells`](crate::MackBootstrap::fit_with_cells).
    pub fn completed(
        &self,
        triangle: &Triangle,
        column: &str,
        levels: &[f64],
    ) -> Result<CompletedTriangle> {
        from_bootstrap(
            &self.mack.chain_ladder,
            self.cells.as_ref(),
            self.cell_summary.as_ref(),
            levels,
            triangle,
            column,
            "MackBootstrapFit::completed",
        )
    }
}

/// The one segment of a fit over segments, for a completed triangle; a fit
/// of several segments gives each segment's with `completed_segments`.
fn one_segment<'a, T>(fits: &'a SegmentFits<T>, method: &str) -> Result<&'a T> {
    match fits.fits.as_slice() {
        [one] => Ok(one),
        _ => Err(err(format!(
            "{method} needs a fit of one segment, and this one has {}: choose one with \
             segment() and give that segment's triangle, or complete every segment with \
             completed_segments",
            fits.len()
        ))),
    }
}

impl OdpBootstrapFits {
    /// The completed triangle of a fit of one segment, as
    /// [`OdpBootstrapFit::completed`], from the segment's
    /// [`cell_summaries`](Self::cell_summaries) or the cells of
    /// [`OdpBootstrap::fit_segments_with_cells`](crate::OdpBootstrap::fit_segments_with_cells).
    ///
    /// Fails with [`Error::Completed`] on a fit of several segments (choose
    /// one with [`segment`](Self::segment)), and as
    /// [`OdpBootstrapFit::completed`].
    pub fn completed(
        &self,
        triangle: &Triangle,
        column: &str,
        levels: &[f64],
    ) -> Result<CompletedTriangle> {
        let one = one_segment(&self.segments, "OdpBootstrapFits::completed")?;
        from_bootstrap(
            &one.chain_ladder,
            self.cells.as_ref(),
            self.cell_summaries.as_ref().and_then(|s| s.first()),
            levels,
            triangle,
            column,
            "OdpBootstrapFits::completed",
        )
    }
}

impl MackBootstrapFits {
    /// The completed triangle of a fit of one segment, as
    /// [`OdpBootstrapFits::completed`], from the segment's
    /// [`cell_summaries`](Self::cell_summaries) or the cells of
    /// [`MackBootstrap::fit_segments_with_cells`](crate::MackBootstrap::fit_segments_with_cells).
    pub fn completed(
        &self,
        triangle: &Triangle,
        column: &str,
        levels: &[f64],
    ) -> Result<CompletedTriangle> {
        let one = one_segment(&self.segments, "MackBootstrapFits::completed")?;
        from_bootstrap(
            &one.mack.chain_ladder,
            self.cells.as_ref(),
            self.cell_summaries.as_ref().and_then(|s| s.first()),
            levels,
            triangle,
            column,
            "MackBootstrapFits::completed",
        )
    }
}

#[cfg(all(test, feature = "bayes"))]
mod bayes_tests;
mod diagonal;
mod outcome;
mod over_segments;

pub use outcome::DiagonalOutcome;
#[cfg(test)]
mod tests;

#[cfg(feature = "bayes")]
impl crate::bayes::BayesOdpFit {
    /// The completed triangle with each projected cell's spread over the
    /// posterior predictive simulations, as
    /// [`OdpBootstrapFit::completed`]: each projected cell's mean,
    /// standard deviation and percentiles at `levels` of its simulated
    /// cumulative value, from the fit's
    /// [`cell_summary`](Self::cell_summary), kept at
    /// [`BayesOdp::cell_levels`](crate::bayes::BayesOdp::cell_levels), or
    /// the cells of
    /// [`BayesOdp::fit_with_cells`](crate::bayes::BayesOdp::fit_with_cells)
    /// (`reserving-v02.md` decision 38, #1247). Each row's last mean is the
    /// latest value plus the mean simulated reserve. Errors as
    /// [`OdpBootstrapFit::completed`].
    pub fn completed(
        &self,
        triangle: &Triangle,
        column: &str,
        levels: &[f64],
    ) -> Result<CompletedTriangle> {
        from_bootstrap(
            &self.chain_ladder,
            self.cells.as_ref(),
            self.cell_summary.as_ref(),
            levels,
            triangle,
            column,
            "BayesOdpFit::completed",
        )
    }
}

#[cfg(feature = "bayes")]
impl crate::bayes::BayesOdpFits {
    /// The completed triangle of a fit of one segment, as
    /// [`BayesOdpFit::completed`](crate::bayes::BayesOdpFit::completed),
    /// from the segment's [`cell_summaries`](Self::cell_summaries) or the
    /// cells of
    /// [`BayesOdp::fit_segments_with_cells`](crate::bayes::BayesOdp::fit_segments_with_cells).
    /// Fails with [`Error::Completed`] on a fit of several segments (choose
    /// one with [`segment`](Self::segment)).
    pub fn completed(
        &self,
        triangle: &Triangle,
        column: &str,
        levels: &[f64],
    ) -> Result<CompletedTriangle> {
        let one = one_segment(&self.segments, "BayesOdpFits::completed")?;
        from_bootstrap(
            &one.chain_ladder,
            self.cells.as_ref(),
            self.cell_summaries.as_ref().and_then(|s| s.first()),
            levels,
            triangle,
            column,
            "BayesOdpFits::completed",
        )
    }
}

#[cfg(feature = "bayes")]
impl crate::bayes::BayesBfFit {
    /// The completed triangle with each projected cell's spread over the
    /// posterior predictive simulations, as
    /// [`BayesOdpFit::completed`](crate::bayes::BayesOdpFit::completed),
    /// from the fit's [`cell_summary`](Self::cell_summary), kept at
    /// [`BayesBf::cell_levels`](crate::bayes::BayesBf::cell_levels), or the
    /// cells of
    /// [`BayesBf::fit_with_cells`](crate::bayes::BayesBf::fit_with_cells).
    /// Each row's last mean is the latest value plus the mean simulated
    /// reserve, this model's ultimate. Errors as
    /// [`OdpBootstrapFit::completed`].
    pub fn completed(
        &self,
        triangle: &Triangle,
        column: &str,
        levels: &[f64],
    ) -> Result<CompletedTriangle> {
        from_bootstrap(
            &self.chain_ladder,
            self.cells.as_ref(),
            self.cell_summary.as_ref(),
            levels,
            triangle,
            column,
            "BayesBfFit::completed",
        )
    }
}

#[cfg(feature = "bayes")]
impl crate::bayes::BayesBfNormalisedFit {
    /// The completed triangle with each projected cell's spread over the
    /// posterior predictive simulations, as
    /// [`BayesOdpFit::completed`](crate::bayes::BayesOdpFit::completed),
    /// from the fit's [`cell_summary`](Self::cell_summary), kept at
    /// [`BayesBfNormalised::cell_levels`](crate::bayes::BayesBfNormalised::cell_levels),
    /// or the cells of
    /// [`BayesBfNormalised::fit_with_cells`](crate::bayes::BayesBfNormalised::fit_with_cells).
    /// Errors as [`OdpBootstrapFit::completed`].
    pub fn completed(
        &self,
        triangle: &Triangle,
        column: &str,
        levels: &[f64],
    ) -> Result<CompletedTriangle> {
        from_bootstrap(
            &self.chain_ladder,
            self.cells.as_ref(),
            self.cell_summary.as_ref(),
            levels,
            triangle,
            column,
            "BayesBfNormalisedFit::completed",
        )
    }
}

#[cfg(feature = "bayes")]
impl crate::bayes::MeyersFit {
    /// The completed triangle with each projected cell's spread over the
    /// posterior predictive simulations, as
    /// [`BayesOdpFit::completed`](crate::bayes::BayesOdpFit::completed),
    /// from the fit's [`cell_summary`](Self::cell_summary), kept at
    /// [`Meyers::cell_levels`](crate::bayes::Meyers::cell_levels), or the
    /// cells of
    /// [`Meyers::fit_with_cells`](crate::bayes::Meyers::fit_with_cells). The
    /// models draw only each origin's ultimate, so a simulation's cells
    /// spread its reserve along its posterior draw's pattern
    /// (`reserving-v02.md` decision 38 item 13); each row ends at the
    /// latest value plus the mean simulated reserve, the mean ultimate.
    /// Errors as [`OdpBootstrapFit::completed`].
    pub fn completed(
        &self,
        triangle: &Triangle,
        column: &str,
        levels: &[f64],
    ) -> Result<CompletedTriangle> {
        from_bootstrap(
            &self.chain_ladder,
            self.cells.as_ref(),
            self.cell_summary.as_ref(),
            levels,
            triangle,
            column,
            "MeyersFit::completed",
        )
    }
}

#[cfg(feature = "bayes")]
impl crate::bayes::MeyersFits {
    /// The completed triangle of a fit of one segment, as
    /// [`MeyersFit::completed`](crate::bayes::MeyersFit::completed), from
    /// the segment's [`cell_summaries`](Self::cell_summaries) or the cells
    /// of
    /// [`Meyers::fit_segments_with_cells`](crate::bayes::Meyers::fit_segments_with_cells).
    /// Fails with [`Error::Completed`] on a fit of several segments (choose
    /// one with [`segment`](Self::segment)).
    pub fn completed(
        &self,
        triangle: &Triangle,
        column: &str,
        levels: &[f64],
    ) -> Result<CompletedTriangle> {
        let one = one_segment(&self.segments, "MeyersFits::completed")?;
        from_bootstrap(
            &one.chain_ladder,
            self.cells.as_ref(),
            self.cell_summaries.as_ref().and_then(|s| s.first()),
            levels,
            triangle,
            column,
            "MeyersFits::completed",
        )
    }
}

#[cfg(feature = "bayes")]
impl crate::bayes::HierarchicalBfFit {
    /// The completed triangle of one program, with each projected cell's
    /// spread over the posterior predictive simulations: `triangle` is
    /// that program's (choose it with
    /// [`Triangle::select`](crate::Triangle::select)), and its rows run to
    /// the fit's last age, [`ages`](Self::ages), the ages past the
    /// program's own projected too. The cells come from the program's
    /// [`cell_summary`](crate::bayes::HierarchicalBfProgram::cell_summary),
    /// kept at
    /// [`HierarchicalBf::cell_levels`](crate::bayes::HierarchicalBf::cell_levels),
    /// or from the cells of
    /// [`HierarchicalBf::fit_with_cells`](crate::bayes::HierarchicalBf::fit_with_cells),
    /// as [`OdpBootstrapFit::completed`] reads them; each row's last mean is
    /// the latest value plus the mean simulated reserve.
    ///
    /// Fails with [`Error::Completed`] when `triangle` is not one of the
    /// fit's programs as it was fitted, and as
    /// [`OdpBootstrapFit::completed`].
    pub fn completed(
        &self,
        triangle: &Triangle,
        column: &str,
        levels: &[f64],
    ) -> Result<CompletedTriangle> {
        let [label] = triangle.index() else {
            return Err(err(format!(
                "HierarchicalBfFit::completed needs the triangle of one program, and this one \
                 has {}: choose one with select()",
                triangle.index().len()
            )));
        };
        let program = self
            .programs
            .iter()
            .find(|p| &p.label == label)
            .ok_or_else(|| {
                err(format!(
                    "the triangle's segment {:?} is none of the fit's programs",
                    label.parts()
                ))
            })?;
        let segment = triangle.segment(column)?;
        if segment.origins != program.origins || !self.ages.starts_with(&segment.ages) {
            return Err(err(format!(
                "the triangle's column {column:?} has origins {:?} and ages {:?}, the program \
                 origins {:?} on ages {:?}: give the triangle and column the fit was made on",
                segment.origins, segment.ages, program.origins, self.ages
            )));
        }
        let mut latest_position = Vec::with_capacity(program.origins.len());
        for (o, origin) in program.origins.iter().enumerate() {
            let (position, value) = segment.latest(o)?;
            if value != program.latest[o] {
                return Err(err(format!(
                    "origin {origin}'s latest value in column {column:?} is not the fit's: give \
                     the triangle and column the fit was made on"
                )));
            }
            latest_position.push(position);
        }
        let rows = || Rows {
            origins: &program.origins,
            latest: &program.latest,
            latest_position: &latest_position,
            development: self.ages.clone(),
            has_tail_age: false,
        };
        let covers = |s: &CellSummary| levels.iter().all(|l| s.levels.contains(l));
        let part = match &self.cells {
            Some(cells) => crate::bootstrap_cells::segment_part(cells, label)?,
            None => None,
        };
        match (&program.cell_summary, part, &self.cells) {
            (Some(s), _, _) if covers(s) => fill(&segment, rows(), s, levels, column),
            (_, Some(cells), _) => {
                let levels = if levels.is_empty() {
                    &DEFAULT_LEVELS[..]
                } else {
                    levels
                };
                let summary =
                    CellSummary::of_cells(&program.origins, &program.latest, &cells, levels)?;
                fill(&segment, rows(), &summary, levels, column)
            }
            // Kept cells with none in this program: nothing to project.
            (_, None, Some(_)) => fill(
                &segment,
                rows(),
                &CellSummary::empty(levels, self.reserves.n_sims()),
                levels,
                column,
            ),
            (Some(s), None, None) => fill(&segment, rows(), s, levels, column),
            (None, None, None) => Err(no_cells("HierarchicalBfFit::completed")),
        }
    }
}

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
use prospicio_prob::{Distribution, KeyValue, PredictiveDistribution, Sampled};

use crate::bootstrap::{OdpBootstrapFit, OdpBootstrapFits};
use crate::chain_ladder::ChainLadderFit;
use crate::error::{Error, Result};
use crate::expected_loss::{CapeCodFit, ExpectedLossFit};
use crate::mack::MackFit;
use crate::mack_bootstrap::{MackBootstrapFit, MackBootstrapFits};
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
    /// Development position of each origin's latest observed value.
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
                let latest = self.get(o, self.latest_position[o]).unwrap_or(f64::NAN);
                self.get(o, last).map_or(0.0, |v| v - latest)
            })
            .collect()
    }

    /// One row per cell that has a value, origin by origin and age by age:
    /// `origin`, `age`, then `value` (cumulative), `incremental` (NaN after
    /// a missing cell), `projected` (1 for a projected cell, 0 for an
    /// observed one) and, from a method with a distribution, `std_dev` and
    /// one column per level named as [`level_name`] (`q05`, `q50`, `q95`),
    /// NaN on observed rows.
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

fn err(why: String) -> Error {
    Error::Completed(why)
}

/// The triangle's segment of `column`, checked to be the one `fit` was
/// made on: the same origins and ages and each origin's latest value.
fn history(fit: &ChainLadderFit, triangle: &Triangle, column: &str) -> Result<Segment> {
    let segment = triangle.segment(column)?;
    let ages = &fit.development.development;
    if segment.origins != fit.origins || &segment.ages != ages {
        return Err(err(format!(
            "the triangle's column {column:?} has {} origins and ages {:?}, the fit {} origins \
             and ages {:?}: give the triangle and column the fit was made on (a fit of a latest \
             diagonal or with a pattern off the triangle's ages has no completed triangle yet)",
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
fn observed(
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
    let ages = &fit.development.development;
    let has_tail_age = fit.cdf.last().is_some_and(|f| (f - 1.0).abs() > 1e-12);
    let development = pattern_ages(ages, has_tail_age);
    let nd = development.len();
    let (mut values, mut status) = observed(&segment, &fit.latest_position, nd);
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
    Ok(CompletedTriangle {
        column: column.to_string(),
        origins: fit.origins.clone(),
        development,
        has_tail_age,
        latest_position: fit.latest_position.clone(),
        values,
        status,
        ultimate: ultimate.to_vec(),
        spread: None,
    })
}

/// The completed triangle of a bootstrap: each projected cell the mean of
/// its simulated cumulative value (the latest value plus the simulation's
/// increments up to the cell), with its standard deviation and its
/// percentiles at `levels`, from the incremental `cells` of
/// `fit_with_cells` (dimensions `origin` and `development`).
pub(crate) fn from_cell_draws(
    fit: &ChainLadderFit,
    cells: &PredictiveDistribution,
    levels: &[f64],
    triangle: &Triangle,
    column: &str,
) -> Result<CompletedTriangle> {
    if let Some(bad) = levels.iter().find(|p| !(0.0..=1.0).contains(*p)) {
        return Err(Error::InvalidSetting {
            name: "levels",
            value: *bad,
            expected: "each percentile level in [0, 1]",
        });
    }
    let segment = history(fit, triangle, column)?;
    let ages = &fit.development.development;
    let key = |j: usize| -> Result<(usize, Lag)> {
        // A segment's cells of a fit over segments lead with its key values.
        match &cells.components()[j][..] {
            [.., KeyValue::Period(origin), KeyValue::Int(age)] => fit
                .origins
                .iter()
                .position(|p| p == origin)
                .map(|o| (o, *age as Lag))
                .ok_or_else(|| err(format!("a cell's origin {origin} is not one of the fit's"))),
            _ => Err(err(
                "the cells are not keyed by origin and development age: give one segment's cells"
                    .into(),
            )),
        }
    };
    let keys = (0..cells.n_components())
        .map(key)
        .collect::<Result<Vec<_>>>()?;
    let oldest = ages.last().copied().unwrap_or(0);
    let has_tail_age = keys.iter().any(|&(_, age)| age > oldest);
    let development = pattern_ages(ages, has_tail_age);
    let nd = development.len();
    let (mut values, mut status) = observed(&segment, &fit.latest_position, nd);
    let n_sims = cells.n_sims();
    let n = cells.n_components();
    let rows = cells.draw_matrix();
    let mut std_dev = vec![None; values.len()];
    let mut percentiles = vec![None; values.len() * levels.len()];
    let mut ultimate = fit.latest.clone();
    for (o, &l) in fit.latest_position.iter().enumerate() {
        // The origin's cells, in age order as the bootstraps write them.
        let mut running = vec![fit.latest[o]; n_sims];
        let mut next = l + 1;
        for (j, _) in keys.iter().enumerate().filter(|(_, k)| k.0 == o) {
            let age = keys[j].1;
            if development.get(next) != Some(&age) {
                return Err(err(format!(
                    "origin {}'s cells are not its ages after the latest in order (age {age} \
                     where {:?} was expected): give the cells of the fit the triangle was fitted \
                     with",
                    fit.origins[o],
                    development.get(next)
                )));
            }
            for (i, total) in running.iter_mut().enumerate() {
                *total += rows[i * n + j];
            }
            let draws = Sampled::new(running.clone()).map_err(|_| {
                err(format!(
                    "origin {}'s simulated cells are not finite",
                    fit.origins[o]
                ))
            })?;
            let at = o * nd + next;
            values[at] = Some(draws.mean());
            status[at] = CellStatus::Projected;
            std_dev[at] = Some(draws.std_dev());
            for (q, &level) in levels.iter().enumerate() {
                percentiles[at * levels.len() + q] = Some(draws.quantile(level)?);
            }
            ultimate[o] = draws.mean();
            next += 1;
        }
        if next != nd {
            return Err(err(format!(
                "origin {} has {} cells after its latest age, not {}: give the cells of the fit \
                 the triangle was fitted with",
                fit.origins[o],
                next - l - 1,
                nd - l - 1
            )));
        }
    }
    Ok(CompletedTriangle {
        column: column.to_string(),
        origins: fit.origins.clone(),
        development,
        has_tail_age,
        latest_position: fit.latest_position.clone(),
        values,
        status,
        ultimate,
        spread: Some(CellSpread {
            levels: levels.to_vec(),
            n_sims,
            std_dev,
            percentiles,
        }),
    })
}

/// The error of a bootstrap fit that kept no cells.
pub(crate) fn no_cells(method: &'static str) -> Error {
    Error::NotSupported {
        setting: "fit",
        method,
        reason: "the fit kept no cells, which the cells' percentiles are read from: fit with \
                 fit_with_cells",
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
    /// a fit of a latest diagonal has no completed triangle yet), and as
    /// reading the column does (an unknown column, several segments).
    pub fn completed(&self, triangle: &Triangle, column: &str) -> Result<CompletedTriangle> {
        from_pattern(self, &self.ultimate, triangle, column)
    }
}

impl MackFit {
    /// The completed triangle of the chain ladder under Mack's model
    /// ([`ChainLadderFit::completed`]): the expected values, without a
    /// standard error per cell.
    pub fn completed(&self, triangle: &Triangle, column: &str) -> Result<CompletedTriangle> {
        self.chain_ladder.completed(triangle, column)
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
    /// standard deviation and percentiles at `levels` (each in `[0, 1]`;
    /// [`DEFAULT_LEVELS`] are 5%, 50% and 95%) of the cell's simulated
    /// cumulative value, the latest value plus the simulation's increments
    /// up to the cell. Each row's last mean is the latest value plus the
    /// mean simulated reserve. With a tail the grid has one more age.
    ///
    /// It reads the cells the fit kept, so the fit must come from
    /// [`OdpBootstrap::fit_with_cells`](crate::OdpBootstrap::fit_with_cells);
    /// a fit without them fails with [`Error::NotSupported`]. Other errors
    /// as [`ChainLadderFit::completed`], and [`Error::InvalidSetting`] for
    /// a level outside `[0, 1]`.
    pub fn completed(
        &self,
        triangle: &Triangle,
        column: &str,
        levels: &[f64],
    ) -> Result<CompletedTriangle> {
        let cells = self
            .cells
            .as_ref()
            .ok_or_else(|| no_cells("OdpBootstrapFit::completed"))?;
        from_cell_draws(&self.chain_ladder, cells, levels, triangle, column)
    }
}

impl MackBootstrapFit {
    /// The completed triangle with each projected cell's spread, as
    /// [`OdpBootstrapFit::completed`], from the cells of
    /// [`MackBootstrap::fit_with_cells`](crate::MackBootstrap::fit_with_cells).
    pub fn completed(
        &self,
        triangle: &Triangle,
        column: &str,
        levels: &[f64],
    ) -> Result<CompletedTriangle> {
        let cells = self
            .cells
            .as_ref()
            .ok_or_else(|| no_cells("MackBootstrapFit::completed"))?;
        from_cell_draws(&self.mack.chain_ladder, cells, levels, triangle, column)
    }
}

/// The one segment of a fit over segments, for a completed triangle; a fit
/// of several segments is #1250.
fn one_segment<'a, T>(fits: &'a SegmentFits<T>, method: &str) -> Result<&'a T> {
    match fits.fits.as_slice() {
        [one] => Ok(one),
        _ => Err(err(format!(
            "{method} needs a fit of one segment, and this one has {}: choose one with \
             segment() and give that segment's triangle",
            fits.len()
        ))),
    }
}

impl OdpBootstrapFits {
    /// The completed triangle of a fit of one segment, as
    /// [`OdpBootstrapFit::completed`], from the cells of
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
        let cells = self
            .cells
            .as_ref()
            .ok_or_else(|| no_cells("OdpBootstrapFits::completed"))?;
        from_cell_draws(&one.chain_ladder, cells, levels, triangle, column)
    }
}

impl MackBootstrapFits {
    /// The completed triangle of a fit of one segment, as
    /// [`OdpBootstrapFits::completed`], from the cells of
    /// [`MackBootstrap::fit_segments_with_cells`](crate::MackBootstrap::fit_segments_with_cells).
    pub fn completed(
        &self,
        triangle: &Triangle,
        column: &str,
        levels: &[f64],
    ) -> Result<CompletedTriangle> {
        let one = one_segment(&self.segments, "MackBootstrapFits::completed")?;
        let cells = self
            .cells
            .as_ref()
            .ok_or_else(|| no_cells("MackBootstrapFits::completed"))?;
        from_cell_draws(&one.mack.chain_ladder, cells, levels, triangle, column)
    }
}

#[cfg(test)]
mod tests;

//! Over-dispersed Poisson (ODP) bootstrap of the chain ladder, after England
//! and Verrall (2002), as implemented by R ChainLadder's `BootChainLadder`.
//!
//! 1. Fit the chain ladder (volume-weighted unless overridden by age) and
//!    back out fitted incremental values from each origin's latest diagonal.
//! 2. Pearson residuals `(X - m) / sqrt(|m|)` on every observed cell, the
//!    scale `phi = sum(r^2) / (n - p)` and residuals adjusted by
//!    `sqrt(n / (n - p))`, with `n` observed cells and `p = origins + ages - 1`
//!    parameters.
//! 3. Per simulation: resample adjusted residuals with replacement into a
//!    pseudo triangle `m + r* sqrt(|m|)`, re-estimate the factors, project
//!    the expected future incrementals and add process error to each.
//!
//! With link ratio exclusions ([`OdpBootstrap::n_periods`],
//! [`drop_high`](OdpBootstrap::drop_high) and
//! [`drop_low`](OdpBootstrap::drop_low), decision 14) the chain ladder, the
//! fitted values and the pseudo factors follow the link ratios the chosen
//! estimator keeps. Among the later cells only those links' endpoints have
//! a residual.
//!
//! Every simulation draws from its own [`StreamRng`] stream
//! (`PredictiveDistribution::simulate`), so results do not depend on the
//! number of threads.
//!
//! With a [`Tail`] ([`OdpBootstrap::tail`]) each simulation also develops
//! past the oldest age (`docs/design/reserving-v02.md`, decision 9): an
//! estimated tail is refitted on the pseudo factors, a constant one is
//! fixed or, with a standard error, drawn from a lognormal, and the step
//! to ultimate is one more future increment with the ODP's process error.
//! A constant tail attached before the oldest age moves each factor it
//! replaces by the pseudo factor's deviation from the estimate, so those
//! ages keep their parameter error.
//!
//! With a selected pattern ([`OdpBootstrap::pattern`], decision 12) the
//! residuals, fitted values and scale are still the triangle's estimate's,
//! and each simulation blends its pseudo factors with the selection,
//! `w s + (1 - w) f*`: a fully selected factor is the same in every
//! simulation. The ODP projects from each origin's pseudo latest value, so
//! the estimation error of the origins' levels remains even with every
//! factor selected.

use prospicio_core::RunObserver;
use std::sync::Mutex;

use prospicio_core::{Lag, Period, StreamRng};
use prospicio_prob::{
    ComponentKey, Distribution, Gamma, InputHasher, KeyValue, Lognormal, PredictiveDistribution,
    Provenance, Sampled,
};

use crate::bootstrap_cells::{CellLayout, cells_provenance, segment_cells, segment_part};
use crate::chain_ladder::{ChainLadder, ChainLadderFit};
use crate::completed::{CellSummary, DEFAULT_LEVELS, check_levels};
use crate::dependence::{Resample, SegmentDependence, synchronize};
use crate::development::{Development, LinkExclusion};
use crate::error::{Error, Result};
use crate::one_year_bootstrap::Failures;
use crate::pattern::{Blend, OneYearPattern, SelectedPattern};
use crate::pattern_draws::{
    DevelopmentPatterns, PatternLayout, origin_grain, pattern_ages, write_shares,
};
use crate::segments::{FitTable, ReserveFit, SegmentFits, fit_each};
use crate::tail::Tail;
use crate::triangle::{Label, Segment, Triangle};

/// Process error added to each simulated future incremental value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ProcessDistribution {
    /// Gamma with the expected value as mean and variance `phi |m|`, signed
    /// like the mean (R's `process.distr = "gamma"`).
    #[default]
    Gamma,
    /// No process error: the expected future values of each resampled
    /// triangle, i.e. parameter error only (R's `ParamDist`).
    None,
}

impl ProcessDistribution {
    /// Every name the Python, R and Excel front ends accept, with its
    /// variant, the canonical name of each first (#990). A front end
    /// normalizes its own input (R's `match.arg` abbreviations, Excel's
    /// blank cell, trimming and case) before it looks the name up here.
    pub const NAMES: &'static [(&'static str, Self)] =
        &[("gamma", Self::Gamma), ("none", Self::None)];

    /// The process named `name` ([`NAMES`](Self::NAMES)), or `None`.
    ///
    /// ```
    /// use prospicio_reserving::ProcessDistribution;
    ///
    /// assert_eq!(ProcessDistribution::from_name("gamma"), Some(ProcessDistribution::Gamma));
    /// assert_eq!(ProcessDistribution::from_name("poisson"), None);
    /// ```
    pub fn from_name(name: &str) -> Option<Self> {
        Self::NAMES
            .iter()
            .find(|(n, _)| *n == name)
            .map(|&(_, p)| p)
    }

    /// The canonical name, `"gamma"` or `"none"`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Gamma => "gamma",
            Self::None => "none",
        }
    }
}

/// ODP bootstrap of the chain ladder.
///
/// ```
/// use prospicio_reserving::{DevelopmentColumn, Grain, Long, Month, OdpBootstrap, Triangle};
/// use prospicio_prob::Distribution;
///
/// let origin = [2020, 2020, 2020, 2020, 2021, 2021, 2021, 2022, 2022, 2023].map(Month::january);
/// let tri = Triangle::from_long(&Long {
///     keys: &[],
///     origin: &origin,
///     development: DevelopmentColumn::Age(&[12, 24, 36, 48, 12, 24, 36, 12, 24, 12]),
///     values: &[(
///         "paid",
///         &[100.0, 150.0, 165.0, 170.0, 110.0, 170.0, 180.0, 120.0, 175.0, 130.0],
///     )],
///     origin_grain: Grain::Year,
///     development_grain: Grain::Year,
///     cumulative: true,
/// })?;
/// let boot = OdpBootstrap { n_sims: 2_000, seed: 42, ..Default::default() }.fit(&tri, "paid")?;
/// assert_eq!(boot.reserves.n_components(), 4);
/// assert!(boot.reserves.mean() > 0.0);
/// # Ok::<(), prospicio_reserving::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct OdpBootstrap {
    /// Number of simulations.
    pub n_sims: usize,
    /// Seed of the simulation streams; simulation `i` uses stream `i`.
    pub seed: u64,
    /// Process error on the simulated future values.
    pub process: ProcessDistribution,
    /// Development past the oldest age in the lifetime view
    /// ([`fit`](Self::fit), [`fit_segments`](Self::fit_segments)); the
    /// default is none, the reserves running to the oldest age as R's
    /// `BootChainLadder`'s do. An estimated tail ([`Tail::Curve`],
    /// [`Tail::Bondy`], [`Tail::LogLinear`]) is refitted on each
    /// simulation's pseudo factors, which gives its parameter error; a
    /// constant one is fixed unless [`tail_std_err`](Self::tail_std_err)
    /// is given. Either way the step from the oldest age to ultimate is one
    /// more future increment, with mean the pseudo value at the oldest age
    /// times the tail factor less 1 and the process error of every other
    /// increment. The one-year view ([`one_year`](Self::one_year)) takes
    /// that step in the coming year for the origins whose tail falls in it
    /// and closes them (decision 11); its method's tail must then be this
    /// one.
    ///
    /// [`Tail::LogLinear`] refits R's rule, whose guards were written for
    /// one estimate: it is exactly 1 when the product of the third- and
    /// second-last factors is at most 1.0001, and its line leaves out every
    /// factor at or below 1. The ODP's late pseudo factors cross both
    /// often: on RAA (20,000 simulations) 5.7% have no tail at all, half
    /// the others leave a factor out and have a higher tail, and the oldest
    /// origin's mean reserve is 78% above the plug-in (decision 9). A
    /// constant tail, with a `tail_std_err` for its parameter error, has
    /// neither.
    pub tail: Tail,
    /// Standard error of a constant tail factor: each simulation draws the
    /// factor from the lognormal with the factor as mean and this standard
    /// deviation. `None` (or zero) keeps the factor fixed; the ODP has no
    /// estimate of its own, unlike Mack's extrapolated `tail.se`. Unused
    /// when the factor is 1, and an error with an estimated tail, whose
    /// refit gives its parameter error, also when a pattern past the oldest
    /// age folds that tail into a constant (decision 18). When such a
    /// pattern folds a constant tail, the standard error is the
    /// constant's: the folded factor is drawn with the constant's
    /// coefficient of variation, `tail_std_err / factor`.
    pub tail_std_err: Option<f64>,
    /// How the segments of [`fit_segments`](Self::fit_segments) and
    /// [`one_year_segments`](Self::one_year_segments) depend on each other;
    /// independent by default.
    pub dependence: SegmentDependence,
    /// Factors chosen by the user (see [`SelectedPattern`]), which each
    /// simulation blends its pseudo factors with: a fully selected factor
    /// has no parameter error, a blended one `(1 - w)` times the pseudo
    /// factor's deviation. The residuals and scale stay the triangle's.
    ///
    /// The ODP projects each origin from its pseudo latest value, so the
    /// estimation error of the origins' levels remains even with every
    /// factor selected: on RAA, with every factor selected and no process
    /// error, the reserve's standard deviation is about 73% of the
    /// unblended one. Mack's bootstrap projects from the observed latest
    /// value and has no parameter error left in that case
    /// ([`MackBootstrap::development`](crate::MackBootstrap::development)).
    ///
    /// With no [`tail`](Self::tail), a cumulative pattern to the oldest age
    /// implies a constant tail, its level there
    /// ([`ChainLadderFit::pattern_tail`]), the same in every simulation
    /// unless [`tail_std_err`](Self::tail_std_err) is given. A pattern past
    /// the oldest age folds its development there, and the tail after its
    /// end, into such a constant too, never refitted (decision 18).
    ///
    /// `None`, the default, re-estimates every factor; in the one-year view
    /// the bootstrap then takes the method's pattern, unless
    /// [`one_year_pattern`](Self::one_year_pattern) says otherwise. With a
    /// pattern of its own, the method's must select the same factors.
    pub pattern: Option<SelectedPattern>,
    /// In the one-year view ([`one_year`](Self::one_year)), with no
    /// [`pattern`](Self::pattern), whether each simulation blends its
    /// pseudo factors with the re-reserving method's pattern (the default)
    /// or simulates from the triangle's own estimated factors.
    pub one_year_pattern: OneYearPattern,
    /// Fit the volume-weighted chain ladder on the link ratios that end in
    /// the latest `n` origin periods of calendar time, as
    /// [`Development::n_periods`](crate::Development::n_periods) does, and
    /// the same ones in each simulation; `None` uses every link ratio.
    /// `Some(0)` is an error. See [`drop_high`](Self::drop_high) for what
    /// the exclusions change.
    pub n_periods: Option<usize>,
    /// Leave out the `drop_high` highest of the link ratios kept by
    /// [`n_periods`](Self::n_periods) at each age, ranked on the observed
    /// triangle (decision 14: the simulations keep the same link ratios and
    /// do not rank their pseudo link ratios again). With
    /// [`drop_low`](Self::drop_low) and `n_periods`, the fitted values are
    /// back-cast with the factors under the exclusions, and the incremental
    /// cell that follows a link ratio has a residual only when the link
    /// ratio is kept; the first age's cells always have one. The scale is
    /// `sum(r^2) / (n - p)` over the kept residuals with `n` all observed
    /// cells (chainladder-python's rule), which is biased low under
    /// exclusions: on RAA with `n_periods = 3` it is about 70% of the plain
    /// scale (694 against 984). In the one-year view the bootstrap takes the method's
    /// exclusions when it sets none, and must set the method's when it
    /// sets its own.
    pub drop_high: usize,
    /// Leave out the `drop_low` lowest link ratios; see
    /// [`drop_high`](Self::drop_high).
    pub drop_low: usize,
    /// Link ratios left out by name, as
    /// [`Development::exclude`](crate::Development::exclude) leaves them
    /// out: before `n_periods` and the drops, which rank the rest. They
    /// change the fit as [`drop_high`](Self::drop_high) says, and the
    /// simulations keep the same link ratios. In the one-year view, as the
    /// other exclusions, the bootstrap takes the method's list when it sets
    /// none of its own, and must set the method's (in any order) when it
    /// does. Empty, the default, leaves out nothing.
    pub exclude: Vec<LinkExclusion>,
    /// The percentile levels, each in `[0, 1]`, at which the lifetime fits
    /// summarise each projected cell's simulated cumulative value into the
    /// fit's `cell_summary` (or `cell_summaries` over segments), with its
    /// mean and standard deviation, for
    /// [`OdpBootstrapFit::completed`](crate::OdpBootstrapFit::completed);
    /// the draws themselves are dropped unless the fit keeps its cells
    /// (`reserving-v02.md` decision 38 item 12, #1246). The default is
    /// [`DEFAULT_LEVELS`], 5%, 50% and
    /// 95%; an empty list keeps no summary. The reserves and patterns are
    /// the same, bit for bit, at any levels. While the fit runs it holds
    /// the cells' draws, as [`fit_with_cells`](Self::fit_with_cells) does,
    /// to read the exact percentiles. The one-year view ignores it.
    pub cell_levels: Vec<f64>,
}

impl Default for OdpBootstrap {
    fn default() -> Self {
        Self {
            n_sims: 10_000,
            seed: 0,
            process: ProcessDistribution::Gamma,
            tail: Tail::default(),
            tail_std_err: None,
            dependence: SegmentDependence::Independent,
            pattern: None,
            one_year_pattern: OneYearPattern::Method,
            n_periods: None,
            drop_high: 0,
            drop_low: 0,
            exclude: Vec::new(),
            cell_levels: DEFAULT_LEVELS.to_vec(),
        }
    }
}

/// A fitted ODP bootstrap.
#[derive(Debug, Clone)]
pub struct OdpBootstrapFit {
    /// The deterministic volume-weighted chain ladder the bootstrap is
    /// centred on, with the bootstrap's tail.
    pub chain_ladder: ChainLadderFit,
    /// Fitted incremental values, row-major over origin × development; NaN
    /// where the triangle is not observed.
    pub fitted: Vec<f64>,
    /// Adjusted Pearson residuals, laid out like `fitted`; NaN where not
    /// observed or where the fitted value is zero.
    pub residuals: Vec<f64>,
    /// The scale parameter `phi`.
    pub scale: f64,
    /// Joint distribution of the reserve (sum of future incremental values)
    /// by origin: dimension `origin`, one component per origin period.
    pub reserves: PredictiveDistribution,
    /// The development pattern each simulation drew (its pseudo factors
    /// and tail), row `i` simulation `i` of `reserves`
    /// (`reserving-v02.md` decision 28).
    pub patterns: DevelopmentPatterns,
    /// Each simulation's future incremental cells, as simulated with their
    /// process error, row `i` simulation `i` of `reserves`; only
    /// [`OdpBootstrap::fit_with_cells`] sets them, [`OdpBootstrap::fit`]
    /// leaves `None`. Dimensions `origin` and `development` (the age in
    /// months at the end of the cell's development period), one component
    /// per origin and age after its latest, and with a tail one more per
    /// origin one development period past the oldest age, kept even when
    /// it is 0. Each origin's cells sum to its reserve in every simulation
    /// (`reserving-inflation.md`, decisions A to I).
    pub cells: Option<PredictiveDistribution>,
    /// Each projected cell's simulated cumulative value summarised at
    /// [`OdpBootstrap::cell_levels`], which
    /// [`completed`](Self::completed) reads; `None` when those were empty.
    pub cell_summary: Option<CellSummary>,
}

/// What the bootstrap estimates in one segment before simulating: the
/// fields of [`OdpBootstrapFit`] but the reserves.
#[derive(Debug, Clone, PartialEq)]
pub struct OdpBootstrapSegment {
    /// The volume-weighted chain ladder of the segment, with the
    /// bootstrap's tail.
    pub chain_ladder: ChainLadderFit,
    /// Fitted incremental values, row-major over origin × development.
    pub fitted: Vec<f64>,
    /// Adjusted Pearson residuals, laid out like `fitted`.
    pub residuals: Vec<f64>,
    /// The segment's scale parameter `phi`.
    pub scale: f64,
}

impl ReserveFit for OdpBootstrapSegment {
    fn chain_ladder(&self) -> &ChainLadderFit {
        &self.chain_ladder
    }

    fn total_columns(&self) -> Vec<(&'static str, f64)> {
        vec![("scale", self.scale)]
    }
}

impl Resample for OdpBootstrapSegment {
    fn residuals(&self) -> &[f64] {
        &self.residuals
    }

    /// Every observed cell, row-major: each draws a residual.
    fn draw_positions(&self) -> Vec<usize> {
        let nd = self.residuals.len() / self.chain_ladder.latest_position.len();
        self.chain_ladder
            .latest_position
            .iter()
            .enumerate()
            .flat_map(|(o, &last)| (0..=last).map(move |d| o * nd + d))
            .collect()
    }
}

/// `residuals` at `positions`, in that order: a synchronized pool.
pub(crate) fn pool_at(residuals: &[f64], positions: &[usize]) -> Vec<f64> {
    positions.iter().map(|&p| residuals[p]).collect()
}

/// An ODP bootstrap of every segment of a triangle column.
///
/// Each segment is bootstrapped with its own residuals and scale,
/// independently of the others unless [`OdpBootstrap::dependence`] says
/// otherwise. Simulation `i` uses stream `i` for every segment, in index
/// order, so the result is reproducible and does not depend on the number
/// of threads; a segment's draws differ from bootstrapping it alone. With
/// [`RankCorrelation`](crate::SegmentDependence::RankCorrelation) the
/// segments' simulations are then paired anew and put in a random order,
/// so row `i` is no longer simulation `i`.
///
/// ```
/// use prospicio_reserving::{DevelopmentColumn, Grain, Long, Month, OdpBootstrap, Triangle};
/// use prospicio_prob::Distribution;
///
/// let origin = [2020, 2020, 2020, 2021, 2021, 2022].map(Month::january);
/// let ages = [12, 24, 36, 12, 24, 12];
/// let paid = [100.0, 150.0, 165.0, 110.0, 170.0, 120.0];
/// let tri = Triangle::from_long(&Long {
///     keys: &[("lob", &[["Auto"; 6], ["Home"; 6]].concat())],
///     origin: &[origin, origin].concat(),
///     development: DevelopmentColumn::Age(&[ages, ages].concat()),
///     values: &[("paid", &[paid, paid.map(|v| v * 2.0)].concat())],
///     origin_grain: Grain::Year,
///     development_grain: Grain::Year,
///     cumulative: true,
/// })?;
/// let boot = OdpBootstrap { n_sims: 1_000, seed: 1, ..Default::default() }
///     .fit_segments(&tri, "paid")?;
/// assert_eq!(boot.reserves.dims(), ["lob", "origin"]);
/// assert_eq!(boot.reserves.n_components(), 6);
/// let by_lob = boot.reserves.aggregate(&["lob"])?;
/// assert_eq!(by_lob.n_components(), 2);
/// assert_eq!(boot.totals().column("scale").unwrap().len(), 2);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone)]
pub struct OdpBootstrapFits {
    /// Each segment's chain ladder, fitted values, residuals and scale.
    pub segments: SegmentFits<OdpBootstrapSegment>,
    /// Joint distribution of the reserve by segment and origin: the key
    /// names and `origin` are its dimensions, and its components run over
    /// the origins of each segment in turn, like the rows of
    /// [`to_long`](Self::to_long).
    pub reserves: PredictiveDistribution,
    /// Each segment's development pattern in every simulation, moving with
    /// the segment's reserves (`reserving-v02.md` decision 28).
    pub patterns: DevelopmentPatterns,
    /// Each simulation's future incremental cells, moving with the
    /// segment's reserves; only [`OdpBootstrap::fit_segments_with_cells`]
    /// sets them, [`OdpBootstrap::fit_segments`] leaves `None`. Dimensions
    /// the key names, `origin` and `development` (the age in months), its
    /// components running over each segment's cells in turn, as
    /// [`OdpBootstrapFit::cells`].
    pub cells: Option<PredictiveDistribution>,
    /// Each segment's projected cells summarised at
    /// [`OdpBootstrap::cell_levels`], in the order of
    /// [`segments`](Self::segments) (empty for a segment with no future
    /// cell), which [`completed`](Self::completed) reads; `None` when those
    /// were empty.
    pub cell_summaries: Option<Vec<CellSummary>>,
}

impl OdpBootstrapFits {
    /// One row per segment × origin: the chain ladder's `latest`,
    /// `ultimate` and `reserve`, and the `mean` and `std_dev` of the
    /// bootstrapped reserve.
    pub fn to_long(&self) -> FitTable {
        let mut table = self.segments.to_long();
        push_moments(&mut table, "", &component_sums(&self.reserves));
        table
    }

    /// One row per segment: the chain ladder's totals, the `scale`, and the
    /// `mean` and `std_dev` of the segment's bootstrapped total reserve.
    pub fn totals(&self) -> FitTable {
        let mut table = self.segments.totals();
        let totals = segment_sums(&self.segments, &self.reserves);
        push_moments(&mut table, "", &totals);
        table
    }

    /// The chain ladders' development factors, one row per segment × age.
    pub fn development_table(&self) -> FitTable {
        self.segments.development_table()
    }

    /// The one segment chosen as in [`SegmentFits::position`], with its
    /// part of the joint reserves (same dimensions).
    /// Its cells are the segment's part of [`cells`](Self::cells). They are
    /// `None` when the fit kept no cells, and also when it kept them but the
    /// segment has none (fully developed, with no tail); tell the two apart
    /// by `self.cells`.
    pub fn segment(&self, keys: &[(&str, &str)]) -> Result<Self> {
        let at = self.segments.position(keys)?;
        let (segments, reserves) = pick_segment(&self.segments, &self.reserves, keys)?;
        let patterns = self.patterns.only(&segments.labels[0]);
        let cells = match &self.cells {
            Some(cells) => segment_part(cells, &segments.labels[0])?,
            None => None,
        };
        let cell_summaries = self
            .cell_summaries
            .as_ref()
            .map(|all| vec![all[at].clone()]);
        Ok(Self {
            segments,
            reserves,
            patterns,
            cells,
            cell_summaries,
        })
    }
}

/// Positions of segment `s`'s components in a joint distribution whose
/// components run over the origins of each segment of `fits` in turn.
pub(crate) fn components_of<T: ReserveFit>(
    fits: &SegmentFits<T>,
    s: usize,
) -> std::ops::Range<usize> {
    let n_origins = |f: &T| f.chain_ladder().origins.len();
    let start: usize = fits.fits[..s].iter().map(n_origins).sum();
    start..start + n_origins(&fits.fits[s])
}

/// Per simulation, the sum of the components of `draws` in `range`.
pub(crate) fn sums(draws: &PredictiveDistribution, range: std::ops::Range<usize>) -> Sampled {
    let n = draws.n_components();
    let sums = draws
        .draw_matrix()
        .chunks_exact(n)
        .map(|row| row[range.clone()].iter().sum())
        .collect();
    Sampled::new(sums).expect("draws are finite and non-empty")
}

/// Each component of `draws` on its own, in component order.
pub(crate) fn component_sums(draws: &PredictiveDistribution) -> Vec<Sampled> {
    (0..draws.n_components())
        .map(|j| sums(draws, j..j + 1))
        .collect()
}

/// Each segment's total of `draws`, whose components run over the origins
/// of each segment of `fits` in turn.
pub(crate) fn segment_sums<T: ReserveFit>(
    fits: &SegmentFits<T>,
    draws: &PredictiveDistribution,
) -> Vec<Sampled> {
    (0..fits.len())
        .map(|s| sums(draws, components_of(fits, s)))
        .collect()
}

/// The one segment of `fits` chosen as in [`SegmentFits::position`], with
/// its part of the joint `draws` (same dimensions).
pub(crate) fn pick_segment<T: ReserveFit + Clone>(
    fits: &SegmentFits<T>,
    draws: &PredictiveDistribution,
    keys: &[(&str, &str)],
) -> Result<(SegmentFits<T>, PredictiveDistribution)> {
    let s = fits.position(keys)?;
    let range = components_of(fits, s);
    let n = draws.n_components();
    let part = draws
        .draw_matrix()
        .chunks_exact(n)
        .flat_map(|row| row[range.clone()].iter().copied())
        .collect();
    let part = PredictiveDistribution::from_draws(
        draws.dims().to_vec(),
        draws.components()[range].to_vec(),
        part,
        draws.provenance().clone(),
    )?;
    let one = SegmentFits {
        key_names: fits.key_names.clone(),
        labels: vec![fits.labels[s].clone()],
        fits: vec![fits.fits[s].clone()],
    };
    Ok((one, part))
}

/// Appends the `mean` and `std_dev` of each row's draws to `table`, their
/// names led by `prefix`.
pub(crate) fn push_moments(table: &mut FitTable, prefix: &str, draws: &[Sampled]) {
    table.values.push((
        format!("{prefix}mean"),
        draws.iter().map(|d| d.mean()).collect(),
    ));
    table.values.push((
        format!("{prefix}std_dev"),
        draws.iter().map(|d| d.std_dev()).collect(),
    ));
}

/// Appends a column `name` to `table`, row by row `f` of its columns `a`
/// and `b` (for example `ulr_mean`, `ultimate_mean` over the row's own
/// exposure), so the new column is consistent with its own row. Only the
/// Bayesian fits' tables call it.
#[cfg(feature = "bayes")]
pub(crate) fn push_combined(
    table: &mut FitTable,
    name: &str,
    a: &str,
    b: &str,
    f: impl Fn(f64, f64) -> f64,
) {
    let column = |c: &str| {
        table
            .column(c)
            .unwrap_or_else(|| panic!("the table has a `{c}` column"))
    };
    let values = column(a)
        .iter()
        .zip(column(b))
        .map(|(&x, &y)| f(x, y))
        .collect();
    table.values.push((name.to_string(), values));
}

/// The key of each origin of a segment labelled `label`: the label's parts,
/// then the origin, as the components of a joint distribution over segments.
pub(crate) fn origin_keys(label: &Label, origins: &[Period]) -> Vec<Vec<KeyValue>> {
    origins
        .iter()
        .map(|&origin| {
            let mut key: Vec<KeyValue> = label.parts().iter().map(|p| p.as_str().into()).collect();
            key.push(origin.into());
            key
        })
        .collect()
}

impl OdpBootstrap {
    /// Bootstraps `column` of a single-segment cumulative triangle. Every
    /// origin must be observed at every age from the first up to its latest.
    /// If any simulation fails during refitting or projection, the call
    /// returns [`Error::TailRefit`] with the number that failed and an
    /// example of the underlying error.
    pub fn fit(&self, triangle: &Triangle, column: &str) -> Result<OdpBootstrapFit> {
        self.fit_observed(triangle, column, false, None)
    }

    /// [`fit`](Self::fit), keeping each simulation's future incremental
    /// cells in [`OdpBootstrapFit::cells`]: the values the simulation draws
    /// with their process error and sums into each origin's reserve, so
    /// [`Indexation::reinflate_draws`](crate::Indexation::reinflate_draws)
    /// can re-inflate them. Keeping them draws no other random number: the
    /// reserves, the patterns and the reserves' provenance are
    /// [`fit`](Self::fit)'s, bit for bit; the cells' provenance is the
    /// reserves' with `cells = incremental`. The result holds `n_sims` times
    /// the number of cells; while the fit runs they are held up to three
    /// times over (in each simulation's row, copied out, then rebuilt as
    /// the distribution). Fails with [`Error::Bootstrap`] when
    /// there is no future cell (a fully developed triangle with no tail).
    ///
    /// ```
    /// use prospicio_prob::KeyValue;
    /// use prospicio_reserving::{
    ///     DevelopmentColumn, Grain, Long, Month, OdpBootstrap, Period, Triangle,
    /// };
    ///
    /// let origin = [2020, 2020, 2020, 2021, 2021, 2022].map(Month::january);
    /// let tri = Triangle::from_long(&Long {
    ///     keys: &[],
    ///     origin: &origin,
    ///     development: DevelopmentColumn::Age(&[12, 24, 36, 12, 24, 12]),
    ///     values: &[("paid", &[100.0, 150.0, 165.0, 110.0, 170.0, 120.0])],
    ///     origin_grain: Grain::Year,
    ///     development_grain: Grain::Year,
    ///     cumulative: true,
    /// })?;
    /// let boot = OdpBootstrap { n_sims: 500, seed: 1, ..Default::default() };
    /// let fit = boot.fit_with_cells(&tri, "paid")?;
    /// let cells = fit.cells.as_ref().unwrap();
    /// assert_eq!(cells.dims(), ["origin", "development"]);
    /// // 2021 at 36 months, 2022 at 24 and 36.
    /// assert_eq!(cells.n_components(), 3);
    /// assert_eq!(
    ///     cells.components()[0],
    ///     [KeyValue::Period(Period::year(2021)), KeyValue::Int(36)]
    /// );
    /// // The reserves are `fit`'s, and each simulation's cells sum to them.
    /// let plain = boot.fit(&tri, "paid")?;
    /// assert_eq!(fit.reserves.draw_matrix(), plain.reserves.draw_matrix());
    /// let (row, reserves) = (cells.row(3).unwrap(), fit.reserves.row(3).unwrap());
    /// assert_eq!(row[0], reserves[1]);
    /// assert_eq!(row[1] + row[2], reserves[2]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn fit_with_cells(&self, triangle: &Triangle, column: &str) -> Result<OdpBootstrapFit> {
        self.fit_observed(triangle, column, true, None)
    }

    /// [`fit`](Self::fit), keeping the cells when `with_cells`.
    /// Observed version of [`Self::fit`]. Set `with_cells` to keep cell draws.
    /// Progress counts simulations, in blocks of at most 256.
    pub fn fit_observed(
        &self,
        triangle: &Triangle,
        column: &str,
        with_cells: bool,
        observer: Option<&dyn RunObserver>,
    ) -> Result<OdpBootstrapFit> {
        self.fit_by_age_observed(triangle, column, &[], with_cells, observer)
    }

    /// Lifetime bootstrap with age-specific link estimators in both
    /// the observed triangle and each resample. Keys are starting ages
    /// in months. Unlisted ages use the ordinary settings. As in [`Self::fit`],
    /// a failed simulation fails the call, including when a simple average
    /// would divide by zero in the resampled triangle.
    pub fn fit_by_age(
        &self,
        triangle: &Triangle,
        column: &str,
        by_age: &[(crate::Lag, crate::AgeEstimator)],
    ) -> Result<OdpBootstrapFit> {
        self.fit_by_age_observed(triangle, column, by_age, false, None)
    }

    /// [`Self::fit_by_age`] with optional cell draws and progress reports.
    pub fn fit_by_age_observed(
        &self,
        triangle: &Triangle,
        column: &str,
        by_age: &[(crate::Lag, crate::AgeEstimator)],
        with_cells: bool,
        observer: Option<&dyn RunObserver>,
    ) -> Result<OdpBootstrapFit> {
        if self.n_sims == 0 {
            return Err(Error::Bootstrap("n_sims must be positive"));
        }
        check_levels(&self.cell_levels)?;
        let summarise = !self.cell_levels.is_empty();
        let segment = triangle.segment(column)?;
        let ages = &segment.ages;
        let exclusions = self.exclusions();
        let development = exclusions.development(self.pattern.as_ref());
        let averages = development.regression_averages(&segment, by_age, "the ODP bootstrap")?;
        let (fit, pool) = prepare_with_estimators(&segment, ages, self.tail, development, by_age)?;
        let kept = exclusions
            .development(None)
            .kept_mask_by_age(&segment, by_age)?;
        let tail = self.tail_draw(&fit.chain_ladder)?;
        let blend = Blend::of(&fit.chain_ladder.development);

        let mut hasher = InputHasher::new();
        hasher.str(column);
        hash_segment(&mut hasher, &segment, &fit.chain_ladder, ages);
        let sim = Simulation {
            segment: &segment,
            latest: &fit.chain_ladder.latest_position,
            fitted: &fit.fitted,
            pool: &pool,
            scale: fit.scale,
            process: self.process,
            tail: tail.as_ref(),
            blend: blend.as_ref(),
            kept: Some(&kept),
            averages: &averages,
        };
        let layout = PatternLayout::new(
            segment.n_origins,
            vec![(
                Label::default(),
                origin_grain(&segment.origins),
                pattern_ages(ages, tail.is_some()),
            )],
        );
        let mut components: Vec<ComponentKey> =
            segment.origins.iter().map(|&p| vec![p.into()]).collect();
        components.extend(layout.keys(1));
        let future = segment_cells(
            &segment.origins,
            &fit.chain_ladder.latest_position,
            ages,
            tail.is_some(),
        );
        // A summary needs the draws while the fit runs; a fully developed
        // triangle with no tail has none to summarise.
        let cells = if with_cells || (summarise && !future.is_empty()) {
            let cells = CellLayout::new(components.len(), vec![(Label::default(), future)])?;
            components.extend(cells.keys(1));
            Some(cells)
        } else {
            None
        };
        let (offset, width) = (layout.offset(0), layout.width(0));
        let wide = simulate_lifetime(
            vec!["origin".into()],
            components,
            self.n_sims,
            self.seed,
            crate::development::record_estimators(
                self.provenance(column, hasher),
                by_age,
                crate::AgeEstimator::of(&self.exclusions().development(None)),
            ),
            observer,
            |rng, row| {
                let (reserves, rest) = row.split_at_mut(offset);
                let (shares, values) = rest.split_at_mut(width);
                sim.run(
                    rng,
                    reserves,
                    shares,
                    cells.is_some().then_some(values),
                    None,
                )
            },
        )?;
        // Summarised in place, the cells copied out only when kept.
        let cell_summary = summarise
            .then(|| -> Result<CellSummary> {
                Ok(match &cells {
                    Some(layout) => layout
                        .summaries(&wide, |_| &fit.chain_ladder, &self.cell_levels)?
                        .swap_remove(0),
                    None => CellSummary::empty(&self.cell_levels, self.n_sims),
                })
            })
            .transpose()?;
        let cells = cells.filter(|_| with_cells).map(|c| c.take(&wide));
        let (reserves, patterns) = layout.split(wide)?;
        let cells = cells
            .map(|c| c.into_distribution(&[], cells_provenance(&reserves)))
            .transpose()?;
        let OdpBootstrapSegment {
            chain_ladder,
            fitted,
            residuals,
            scale,
        } = fit;
        Ok(OdpBootstrapFit {
            chain_ladder,
            fitted,
            residuals,
            scale,
            reserves,
            patterns,
            cells,
            cell_summary,
        })
    }

    /// Bootstraps `column` in every segment of a cumulative triangle, each
    /// with its own residuals and scale, into one joint distribution of the
    /// reserves, the segments depending on each other as
    /// [`dependence`](Self::dependence) says; see [`OdpBootstrapFits`]. A
    /// failure names its segment.
    pub fn fit_segments(&self, triangle: &Triangle, column: &str) -> Result<OdpBootstrapFits> {
        self.fit_segments_observed(triangle, column, false, None)
    }

    /// [`fit_segments`](Self::fit_segments), keeping each simulation's
    /// future incremental cells in [`OdpBootstrapFits::cells`], as
    /// [`fit_with_cells`](Self::fit_with_cells) does for one segment. Under
    /// a [`RankCorrelation`](crate::SegmentDependence::RankCorrelation) each
    /// segment's cells move with its reserves; they take no part in the
    /// ranking. The reserves and patterns are
    /// [`fit_segments`](Self::fit_segments)'s, bit for bit. Fails with
    /// [`Error::Bootstrap`] when no segment has a future cell.
    pub fn fit_segments_with_cells(
        &self,
        triangle: &Triangle,
        column: &str,
    ) -> Result<OdpBootstrapFits> {
        self.fit_segments_observed(triangle, column, true, None)
    }

    /// [`fit_segments`](Self::fit_segments), keeping the cells when
    /// `with_cells`.
    /// Observed version of [`Self::fit_segments`]. Set `with_cells` to keep cell draws.
    /// Progress counts simulations, in blocks of at most 256.
    pub fn fit_segments_observed(
        &self,
        triangle: &Triangle,
        column: &str,
        with_cells: bool,
        observer: Option<&dyn RunObserver>,
    ) -> Result<OdpBootstrapFits> {
        self.fit_segments_by_age_observed(triangle, column, &[], with_cells, observer)
    }

    /// Lifetime bootstrap with age-specific link estimators in both
    /// the observed triangle and each resample. Keys are starting ages
    /// in months. Unlisted ages use the ordinary settings.
    pub fn fit_segments_by_age(
        &self,
        triangle: &Triangle,
        column: &str,
        by_age: &[(crate::Lag, crate::AgeEstimator)],
    ) -> Result<OdpBootstrapFits> {
        self.fit_segments_by_age_observed(triangle, column, by_age, false, None)
    }

    /// [`Self::fit_segments_by_age`] with optional cell draws and progress reports.
    pub fn fit_segments_by_age_observed(
        &self,
        triangle: &Triangle,
        column: &str,
        by_age: &[(crate::Lag, crate::AgeEstimator)],
        with_cells: bool,
        observer: Option<&dyn RunObserver>,
    ) -> Result<OdpBootstrapFits> {
        if self.n_sims == 0 {
            return Err(Error::Bootstrap("n_sims must be positive"));
        }
        check_levels(&self.cell_levels)?;
        let summarise = !self.cell_levels.is_empty();
        let mut prepared = fit_each(triangle, column, |s| {
            let exclusions = self.exclusions();
            let development = exclusions.development(self.pattern.as_ref());
            let averages = development.regression_averages(s, by_age, "the ODP bootstrap")?;
            let (fit, pool) = prepare_with_estimators(s, &s.ages, self.tail, development, by_age)?;
            let kept = exclusions.development(None).kept_mask_by_age(s, by_age)?;
            let tail = self.tail_draw(&fit.chain_ladder)?;
            let blend = Blend::of(&fit.chain_ladder.development);
            Ok((fit, pool, (tail, blend, kept, averages), s.clone()))
        })?;
        let shared = match self.dependence {
            SegmentDependence::Synchronized => {
                let (shared, positions) =
                    synchronize(prepared.fits.iter().map(|(fit, _, _, s)| (s, fit)))?;
                for (fit, pool, _, _) in &mut prepared.fits {
                    *pool = pool_at(&fit.residuals, &positions);
                }
                Some(shared)
            }
            _ => None,
        };

        let keyed = !prepared.key_names.is_empty();
        let mut hasher = InputHasher::new();
        hasher.str(column);
        let mut dims = prepared.key_names.clone();
        dims.push("origin".into());
        let mut components = Vec::new();
        let mut sims = Vec::with_capacity(prepared.len());
        let mut layouts = Vec::with_capacity(prepared.len());
        let mut cell_segments = Vec::with_capacity(prepared.len());
        for (label, (fit, pool, (tail, blend, kept, averages), segment)) in prepared.iter() {
            hasher.str(&label.to_string());
            hash_segment(&mut hasher, segment, &fit.chain_ladder, &segment.ages);
            components.extend(origin_keys(label, &segment.origins));
            layouts.push((
                label.clone(),
                origin_grain(&segment.origins),
                pattern_ages(&segment.ages, tail.is_some()),
            ));
            cell_segments.push((
                label.clone(),
                segment_cells(
                    &segment.origins,
                    &fit.chain_ladder.latest_position,
                    &segment.ages,
                    tail.is_some(),
                ),
            ));
            let sim = Simulation {
                segment,
                latest: &fit.chain_ladder.latest_position,
                fitted: &fit.fitted,
                pool,
                scale: fit.scale,
                process: self.process,
                tail: tail.as_ref(),
                blend: blend.as_ref(),
                kept: Some(kept),
                averages,
            };
            sims.push((sim, keyed.then(|| label.to_string())));
        }
        let layout = PatternLayout::new(components.len(), layouts);
        let n_reserves = components.len();
        components.extend(layout.keys(dims.len()));
        let n_before_cells = components.len();
        // A summary needs the draws while the fit runs; segments with no
        // future cell have none to summarise.
        let any_future = cell_segments.iter().any(|(_, c)| !c.is_empty());
        let cells = if with_cells || (summarise && any_future) {
            let cells = CellLayout::new(n_before_cells, cell_segments)?;
            components.extend(cells.keys(dims.len()));
            Some(cells)
        } else {
            None
        };
        let wide = simulate_lifetime(
            dims,
            components,
            self.n_sims,
            self.seed,
            crate::development::record_estimators(
                self.provenance(column, hasher),
                by_age,
                crate::AgeEstimator::of(&self.exclusions().development(None)),
            )
            .param("segments", prepared.len())
            .param("dependence", format!("{:?}", self.dependence)),
            observer,
            |rng, row| {
                let picks = shared.map(|s| s.picks(rng));
                let (reserves, rest) = row.split_at_mut(n_reserves);
                let (shares, values) = rest.split_at_mut(n_before_cells - n_reserves);
                let mut start = 0;
                for (s, (sim, label)) in sims.iter().enumerate() {
                    let end = start + sim.segment.n_origins;
                    let at = layout.offset(s) - n_reserves;
                    let segment_values = cells.as_ref().map(|c| {
                        let at = c.offset(s);
                        &mut values[at..at + c.width(s)]
                    });
                    sim.run(
                        rng,
                        &mut reserves[start..end],
                        &mut shares[at..at + layout.width(s)],
                        segment_values,
                        picks.as_deref(),
                    )
                    .map_err(|e| in_segment(label, e))?;
                    start = end;
                }
                Ok(())
            },
        )?;
        // Summarised in place, the cells copied out only when kept; a
        // summary is of each cell alone, so the reordering below leaves it.
        let cell_summaries = summarise
            .then(|| match &cells {
                Some(layout) => layout.summaries(
                    &wide,
                    |s| &prepared.fits[s].0.chain_ladder,
                    &self.cell_levels,
                ),
                None => Ok(vec![
                    CellSummary::empty(&self.cell_levels, self.n_sims);
                    prepared.len()
                ]),
            })
            .transpose()?;
        let mut cells = cells.filter(|_| with_cells).map(|c| c.take(&wide));
        let (reserves, mut patterns) = layout.split(wide)?;
        let segments = prepared.map(|(fit, _, _, _)| fit.clone());
        let reserves =
            self.dependence
                .reorder_moving(reserves, &segments, self.seed, |s, source| {
                    patterns.permute(s, source);
                    if let Some(cells) = cells.as_mut() {
                        cells.permute(s, source);
                    }
                })?;
        let cells = cells
            .map(|c| c.into_distribution(&segments.key_names, cells_provenance(&reserves)))
            .transpose()?;
        Ok(OdpBootstrapFits {
            segments,
            reserves,
            patterns,
            cells,
            cell_summaries,
        })
    }

    /// `provenance` with the pattern when there is one; without one, as it
    /// was before patterns.
    pub(crate) fn with_pattern(&self, provenance: Provenance) -> Provenance {
        match &self.pattern {
            None => provenance,
            Some(p) => provenance.param("pattern", format!("{p:?}")),
        }
    }

    /// The link ratio exclusions of the lifetime view.
    pub(crate) fn exclusions(&self) -> Exclusions {
        Exclusions {
            n_periods: self.n_periods,
            drop_high: self.drop_high,
            drop_low: self.drop_low,
            exclude: normalised(&self.exclude),
        }
    }

    /// `provenance` with the exclusions that are set; without any, as it
    /// was before them.
    fn with_exclusions(&self, provenance: Provenance) -> Provenance {
        let provenance = match self.n_periods {
            None => provenance,
            Some(n) => provenance.param("n_periods", n),
        };
        let provenance = match self.drop_high {
            0 => provenance,
            n => provenance.param("drop_high", n),
        };
        let provenance = match self.drop_low {
            0 => provenance,
            n => provenance.param("drop_low", n),
        };
        if self.exclude.is_empty() {
            provenance
        } else {
            provenance.param("exclude", format!("{:?}", normalised(&self.exclude)))
        }
    }

    /// The tail each simulation draws, `None` without one; see
    /// [`tail`](Self::tail).
    pub(crate) fn tail_draw(&self, cl: &ChainLadderFit) -> Result<Option<TailDraw>> {
        TailDraw::new(self.tail, cl, self.tail_std_err)
    }

    fn provenance(&self, column: &str, hasher: InputHasher) -> Provenance {
        let provenance = Provenance::new("odp_bootstrap")
            .param("n_sims", self.n_sims)
            .param("process", format!("{:?}", self.process));
        // Without a tail, the provenance is as it was before tails; with a
        // pattern, which may imply a tail, the tail settings are named.
        let provenance = if self.tail.is_none() && self.pattern.is_none() {
            provenance
        } else {
            provenance
                .param("tail", format!("{:?}", self.tail))
                .param("tail_std_err", format!("{:?}", self.tail_std_err))
        };
        self.with_exclusions(self.with_pattern(provenance))
            .param("column", column)
            .version("prospicio-reserving", env!("CARGO_PKG_VERSION"))
            .input_hash(hasher.finish())
    }
}

/// `exclude` sorted and without repeats, so that two lists that leave out
/// the same link ratios compare equal whatever their order.
pub(crate) fn normalised(exclude: &[LinkExclusion]) -> Vec<LinkExclusion> {
    let mut out = exclude.to_vec();
    out.sort_unstable();
    out.dedup();
    out
}

/// The link ratio exclusions of a bootstrap: [`Development`]'s
/// `n_periods`, `drop_high`, `drop_low` and `exclude` (sorted, without
/// repeats) for the volume-weighted chain ladder it is centred on.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Exclusions {
    pub(crate) n_periods: Option<usize>,
    pub(crate) drop_high: usize,
    pub(crate) drop_low: usize,
    pub(crate) exclude: Vec<LinkExclusion>,
}

impl Exclusions {
    /// The exclusions `development` sets.
    pub(crate) fn of(development: &Development) -> Self {
        Self {
            n_periods: development.n_periods,
            drop_high: development.drop_high,
            drop_low: development.drop_low,
            exclude: normalised(&development.exclude),
        }
    }

    /// Whether none is set.
    pub(crate) fn is_none(&self) -> bool {
        *self == Self::default()
    }

    /// Sets these exclusions on `development`.
    pub(crate) fn apply(&self, development: &mut Development) {
        development.n_periods = self.n_periods;
        development.drop_high = self.drop_high;
        development.drop_low = self.drop_low;
        development.exclude.clone_from(&self.exclude);
    }

    /// The exclusions a bootstrap simulates the one-year view of a method
    /// with: the method's when it sets none. A bootstrap that sets its own
    /// must set the method's, since the re-reserving that closes
    /// each simulation would otherwise move the mean of the claims
    /// development result for a reason the user did not choose.
    pub(crate) fn for_method(&self, method: &Development) -> Result<Self> {
        let theirs = Self::of(method);
        if self.is_none() || *self == theirs {
            return Ok(theirs);
        }
        let write = |e: &Self| {
            let mut text = format!(
                "n_periods = {:?}, drop_high = {}, drop_low = {}",
                e.n_periods, e.drop_high, e.drop_low
            );
            if !e.exclude.is_empty() {
                text.push_str(&format!(", exclude = {:?}", e.exclude));
            }
            text
        };
        Err(Error::ExclusionsMismatch {
            bootstrap: write(self),
            method: write(&theirs),
        })
    }

    /// The volume-weighted [`Development`] with these exclusions and
    /// `pattern`.
    pub(crate) fn development(&self, pattern: Option<&SelectedPattern>) -> Development {
        Development {
            pattern: pattern.cloned(),
            n_periods: self.n_periods,
            drop_high: self.drop_high,
            drop_low: self.drop_low,
            exclude: self.exclude.clone(),
            ..Default::default()
        }
    }

    /// The link ratios the chain ladder keeps, indexed by `origin * (n_dev
    /// - 1) + link` ([`Development::kept_mask`]).
    pub(crate) fn kept(&self, segment: &Segment) -> Result<Vec<bool>> {
        self.development(None).kept_mask(segment)
    }
}

/// The tail of a bootstrap's lifetime view, drawn in each simulation from
/// its pseudo factors (`docs/design/reserving-v02.md`, decision 9).
#[derive(Debug, Clone)]
pub(crate) struct TailDraw {
    tail: Tail,
    /// The ages the tail is fitted between.
    ages: Vec<Lag>,
    /// The factors estimated on the observed triangle, against which a
    /// constant tail attached before the oldest age measures the pseudo
    /// factors' deviations.
    estimated: Vec<f64>,
    /// For a constant tail with a standard error, the lognormal its factor
    /// to ultimate is drawn from; `None` keeps the fitted factor: a
    /// constant one fixed, an estimated one refitted.
    constant: Option<Lognormal>,
}

impl TailDraw {
    /// The tail of `cl` (fitted with `tail`), `None` when there is none.
    /// `std_err` is the standard error of a constant tail factor (`None`
    /// or zero keeps it fixed), and must be `None` for an estimated tail,
    /// whose parameter error comes from refitting it.
    pub(crate) fn new(
        tail: Tail,
        cl: &ChainLadderFit,
        std_err: Option<f64>,
    ) -> Result<Option<Self>> {
        // With no tail, the constant one a cumulative pattern implies; a
        // pattern past the oldest age folds the given tail into a constant
        // (decision 18).
        let in_use = cl.tail_in_use(tail);
        if in_use.is_none() {
            return Ok(None);
        }
        let factor = cl.tail.factor;
        // The standard error is read against the tail given, not the one
        // in use: an estimated tail folded into a constant is still an
        // estimated tail, and a given constant's standard error is its
        // own. The fold multiplies that constant by the pattern's fixed
        // development past the oldest age, so the folded factor keeps the
        // constant's coefficient of variation.
        let folded = !tail.is_none() && cl.pattern_tail.is_some();
        let constant = match (tail, std_err) {
            (_, Some(se)) if !se.is_finite() || se < 0.0 => {
                return Err(Error::Tail(
                    "a tail standard error must be finite and non-negative",
                ));
            }
            (Tail::Curve(_) | Tail::Bondy(_) | Tail::LogLinear, Some(_)) => {
                return Err(Error::Tail(
                    "an estimated tail's parameter error comes from refitting it on each \
                     simulation: a standard error is for a constant tail",
                ));
            }
            (Tail::Constant(t), Some(se)) if se > 0.0 && factor != 1.0 => {
                let cv = if folded { se / t.factor } else { se / factor };
                Some(Lognormal::from_mean_cv(factor, cv)?)
            }
            _ => None,
        };
        Ok(Some(Self {
            tail: in_use,
            ages: cl.development.development.clone(),
            estimated: cl.development.ldf.clone(),
            constant,
        }))
    }

    /// One simulation's selected factors within the triangle (its pseudo
    /// factors `pseudo`, with the tail's from its attachment on) and its
    /// factor from the oldest age to ultimate.
    ///
    /// A refitted tail's factors from its attachment on move with the
    /// pseudo factors; a constant tail's do not. So a constant attached
    /// before the oldest age moves each of its factors within the triangle
    /// by the pseudo factor's deviation from its estimate, `f*_k - f_k`:
    /// those ages keep their estimates' parameter error, which Mack's
    /// analytic standard error charges on the selected factors too.
    pub(crate) fn draw(&self, pseudo: &[f64], rng: &mut StreamRng) -> Result<(Vec<f64>, f64)> {
        let (attachment, mut ldf, factor) = self.tail.select(pseudo, &self.ages)?;
        ldf.truncate(pseudo.len());
        if let Tail::Constant(_) = self.tail {
            for ((f, p), e) in ldf
                .iter_mut()
                .zip(pseudo)
                .zip(&self.estimated)
                .skip(attachment)
            {
                *f += p - e;
            }
        }
        let factor = match &self.constant {
            Some(lognormal) => lognormal.sample_one(rng),
            None => factor,
        };
        Ok((ldf, factor))
    }
}

/// `error`, inside the segment `label` when there are several.
pub(crate) fn in_segment(label: &Option<String>, error: Error) -> Error {
    match label {
        Some(label) => Error::InSegment {
            label: label.clone(),
            source: Box::new(error),
        },
        None => error,
    }
}

/// [`PredictiveDistribution::simulate`] for a lifetime view whose
/// simulations can fail during refitting or projection. The row of a
/// failed simulation is zeroed. Once all simulations have run, the call
/// returns [`Error::TailRefit`] with the number that failed
/// and the failure whose message sorts first, so the error does not depend
/// on the threads. Without failures the draws are `simulate`'s.
pub(crate) fn simulate_lifetime(
    dims: Vec<String>,
    components: Vec<ComponentKey>,
    n_sims: usize,
    seed: u64,
    provenance: Provenance,
    observer: Option<&dyn RunObserver>,
    run: impl Fn(&mut StreamRng, &mut [f64]) -> Result<()> + Sync,
) -> Result<PredictiveDistribution> {
    let failures = Mutex::new(Failures::default());
    let draws = PredictiveDistribution::simulate_observed(
        true,
        dims,
        components,
        n_sims,
        seed,
        provenance,
        observer,
        |rng, row| {
            if let Err(e) = run(rng, row) {
                // Keep the draws finite; the failure is reported.
                row.fill(0.0);
                failures
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .record(e);
            }
        },
    )?;
    let failures = failures
        .into_inner()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    match failures.first {
        Some((_, source)) => Err(Error::TailRefit {
            failed: failures.count,
            n_sims,
            source: Box::new(source),
        }),
        None => Ok(draws),
    }
}

/// Hashes the observed cells of `segment` that the bootstrap uses.
pub(crate) fn hash_segment(
    hasher: &mut InputHasher,
    segment: &Segment,
    cl: &ChainLadderFit,
    ages: &[Lag],
) {
    for (o, &last) in cl.latest_position.iter().enumerate() {
        hasher.str(&segment.origins[o].to_string());
        for (d, &age) in ages[..=last].iter().enumerate() {
            hasher.i64(age as i64);
            hasher.f64s(&[segment.get(o, d).expect("checked when prepared")]);
        }
    }
}

/// The chain ladder (with `tail`, which leaves the fitted values and
/// residuals as they are), fitted values, residuals and scale of one
/// segment, and the pool of residuals to resample. Without a selected
/// pattern: the Bayesian models' starting point and the tests; the
/// bootstraps call [`prepare_selected`].
#[cfg(any(test, feature = "bayes"))]
pub(crate) fn prepare(
    segment: &Segment,
    ages: &[Lag],
    tail: Tail,
) -> Result<(OdpBootstrapSegment, Vec<f64>)> {
    prepare_selected(segment, ages, tail, None, &Exclusions::default())
}

/// [`prepare`] with a selected pattern, which the chain ladder projects
/// with; the fitted values and residuals stay the estimate's. With
/// `exclusions` (decision 14), the chain ladder and the fitted values use
/// the link ratios they keep, only the cells those link ratios end in (and
/// the first age's) have a residual, and the scale divides the kept
/// residuals' squares by the degrees of freedom of every observed cell.
pub(crate) fn prepare_selected(
    segment: &Segment,
    ages: &[Lag],
    tail: Tail,
    pattern: Option<&SelectedPattern>,
    exclusions: &Exclusions,
) -> Result<(OdpBootstrapSegment, Vec<f64>)> {
    prepare_with_estimators(segment, ages, tail, exclusions.development(pattern), &[])
}

pub(crate) fn prepare_with_estimators(
    segment: &Segment,
    ages: &[Lag],
    tail: Tail,
    development: Development,
    by_age: &[(Lag, crate::AgeEstimator)],
) -> Result<(OdpBootstrapSegment, Vec<f64>)> {
    let (no, nd) = (segment.n_origins, segment.n_dev);
    if segment.is_latest_diagonal_only() {
        return Err(Error::LatestDiagonalOnly {
            method: "the ODP bootstrap",
        });
    }
    let kept = development.kept_mask_by_age(segment, by_age)?;
    let chain_ladder =
        ChainLadder { tail, development }.fit_segment_by_age(segment, ages, by_age)?;
    if chain_ladder.development.has_missing_factor() {
        return Err(Error::NotSupported {
            setting: "an age whose own factor could not be estimated (a fully selected sparse age)",
            method: "the ODP bootstrap",
            reason: "the bootstrap resamples the residuals of every age's own link ratios",
        });
    }
    let ldf = &chain_ladder.development.ldf;
    let latest = &chain_ladder.latest_position;
    for (o, &last) in latest.iter().enumerate() {
        if (0..=last).any(|d| segment.get(o, d).is_none()) {
            return Err(Error::Bootstrap(
                "every origin must be observed from the first age to its latest",
            ));
        }
    }

    // Fitted cumulative values back from the latest diagonal, then
    // incrementals.
    let mut fitted = vec![f64::NAN; no * nd];
    let mut observed = vec![f64::NAN; no * nd];
    for o in 0..no {
        let mut cum = vec![0.0; latest[o] + 1];
        cum[latest[o]] = chain_ladder.latest[o];
        for d in (0..latest[o]).rev() {
            cum[d] = cum[d + 1] / ldf[d];
        }
        let mut previous_fit = 0.0;
        let mut previous_obs = 0.0;
        for d in 0..=latest[o] {
            let obs = segment.get(o, d).expect("checked above");
            fitted[o * nd + d] = cum[d] - previous_fit;
            observed[o * nd + d] = obs - previous_obs;
            previous_fit = cum[d];
            previous_obs = obs;
        }
    }

    let n_obs = fitted.iter().filter(|m| !m.is_nan()).count();
    let n_params = no + nd - 1;
    if n_obs <= n_params {
        return Err(Error::Bootstrap(
            "too few observed cells: degrees of freedom must be positive",
        ));
    }
    let unscaled: Vec<f64> = fitted
        .iter()
        .zip(&observed)
        .enumerate()
        .map(|(i, (&m, &x))| {
            // The cell after a link ratio is that link ratio's numerator.
            let has_link = i % nd == 0 || kept[(i / nd) * (nd - 1) + i % nd - 1];
            if m.is_nan() || m == 0.0 || !has_link {
                f64::NAN
            } else {
                (x - m) / m.abs().sqrt()
            }
        })
        .collect();
    let dof = (n_obs - n_params) as f64;
    let scale = unscaled
        .iter()
        .filter(|r| !r.is_nan())
        .map(|r| r * r)
        .sum::<f64>()
        / dof;
    let adjust = (n_obs as f64 / dof).sqrt();
    let residuals: Vec<f64> = unscaled.iter().map(|r| r * adjust).collect();
    let pool: Vec<f64> = residuals.iter().copied().filter(|r| !r.is_nan()).collect();
    if pool.is_empty() {
        return Err(Error::Bootstrap("no residuals to resample"));
    }
    Ok((
        OdpBootstrapSegment {
            chain_ladder,
            fitted,
            residuals,
            scale,
        },
        pool,
    ))
}

/// Inputs shared by every simulation.
pub(crate) struct Simulation<'a> {
    pub(crate) segment: &'a Segment,
    pub(crate) latest: &'a [usize],
    pub(crate) fitted: &'a [f64],
    pub(crate) pool: &'a [f64],
    pub(crate) scale: f64,
    pub(crate) process: ProcessDistribution,
    /// The lifetime view's tail; `None` in the one-year view, which draws
    /// the tail itself.
    pub(crate) tail: Option<&'a TailDraw>,
    /// The lifetime view's selected pattern; `None` without one, and in
    /// the one-year view, which blends itself.
    pub(crate) blend: Option<&'a Blend>,
    /// The link ratios the pseudo factors average, as
    /// [`Exclusions::kept`] lays them out; `None` keeps every observed one.
    pub(crate) kept: Option<&'a [bool]>,
    /// Estimator for each pseudo factor. Empty keeps the volume rule.
    pub(crate) averages: &'a [crate::Average],
}

impl Simulation<'_> {
    /// One bootstrap replicate: fills `reserves` with each origin's
    /// simulated reserve; `picks` as in [`resample`](Self::resample). With
    /// a tail, the selected pseudo factors and the tail factor are drawn
    /// after the pseudo triangle, and the step to ultimate is each origin's
    /// last increment; it fails when the tail cannot be refitted on the
    /// pseudo factors. A synchronized bootstrap shares only the residuals'
    /// positions: the tail is refitted on this segment's pseudo factors
    /// (so it follows the shared residuals), and a constant tail's
    /// lognormal draw is this segment's own.
    ///
    /// `shares` takes the simulation's development pattern, the cumulative
    /// share at each age from its factors and tail (`reserving-v02.md`
    /// decision 28), which draws no random number. `cells`, when given,
    /// takes each future increment as drawn, origin by origin, ages
    /// increasing, the tail step last (`bootstrap_cells::segment_cells`);
    /// the reserves are what they are without it.
    fn run(
        &self,
        rng: &mut StreamRng,
        reserves: &mut [f64],
        shares: &mut [f64],
        mut cells: Option<&mut [f64]>,
        picks: Option<&[usize]>,
    ) -> Result<()> {
        let nd = self.segment.n_dev;
        let (pseudo, factors) = self.resample(rng, picks)?;
        let factors = match self.blend {
            Some(blend) => blend.apply(&factors),
            None => factors,
        };
        let (factors, tail) = match self.tail {
            None => (factors, None),
            Some(tail) => {
                let (selected, factor) = tail.draw(&factors, rng)?;
                (selected, Some(factor))
            }
        };
        write_shares(&factors, tail, shares);
        let mut at = 0;
        for (o, reserve) in reserves.iter_mut().enumerate() {
            let mut cum = pseudo[o * nd + self.latest[o]];
            let mut total = 0.0;
            for f in factors[self.latest[o]..].iter().chain(&tail) {
                let next = cum * f;
                let increment = self.with_process(next - cum, rng)?;
                total += increment;
                if let Some(cells) = cells.as_deref_mut() {
                    cells[at] = increment;
                }
                at += 1;
                cum = next;
            }
            *reserve = total;
        }
        debug_assert!(cells.is_none_or(|c| c.len() == at));
        Ok(())
    }

    /// A pseudo cumulative triangle from resampled residuals, row-major
    /// over origin × development (zero where not observed), and its
    /// factors under the selected estimators. A failed refit is reported
    /// before a factor can reach the tail or process sampler. The
    /// residual of the `c`-th observed cell (row-major) is drawn from `rng`,
    /// or, synchronized, is `pool[picks[c]]`.
    pub(crate) fn resample(
        &self,
        rng: &mut StreamRng,
        picks: Option<&[usize]>,
    ) -> Result<(Vec<f64>, Vec<f64>)> {
        let (no, nd) = (self.segment.n_origins, self.segment.n_dev);

        // Pseudo cumulative triangle from resampled residuals.
        let mut pseudo = vec![0.0; no * nd];
        let mut cell = 0;
        for o in 0..no {
            let mut cum = 0.0;
            for d in 0..=self.latest[o] {
                let m = self.fitted[o * nd + d];
                let k = match picks {
                    Some(picks) => picks[cell],
                    None => ((rng.next_open01() * self.pool.len() as f64) as usize)
                        .min(self.pool.len() - 1),
                };
                cell += 1;
                cum += m + self.pool[k] * m.abs().sqrt();
                pseudo[o * nd + d] = cum;
            }
        }

        // The volume and regression estimators use 1 for a zero total
        // weight. A simple average needs each retained ratio to be defined.
        let factors = (0..nd.saturating_sub(1))
            .map(|k| {
                let (mut num, mut den) = (0.0, 0.0);
                let kept = |o: usize| self.kept.is_none_or(|m| m[o * (nd - 1) + k]);
                for o in (0..no).filter(|&o| self.latest[o] > k && kept(o)) {
                    let x = pseudo[o * nd + k];
                    let y = pseudo[o * nd + k + 1];
                    match self.averages.get(k).copied().unwrap_or_default() {
                        crate::Average::Volume => {
                            num += y;
                            den += x;
                        }
                        crate::Average::Simple => {
                            if x == 0.0 {
                                return Err(Error::Factor {
                                    age: k,
                                    reason: "a resampled link starts at zero under simple averaging",
                                });
                            }
                            num += y / x;
                            den += 1.0;
                        }
                        crate::Average::Regression => {
                            num += x * y;
                            den += x * x;
                        }
                        crate::Average::Geometric => unreachable!("regression checked"),
                    }
                }
                let factor = if den == 0.0 { 1.0 } else { num / den };
                if !factor.is_finite() {
                    return Err(Error::Factor {
                        age: k,
                        reason: "a resampled development factor is not finite",
                    });
                }
                Ok(factor)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok((pseudo, factors))
    }

    /// An incremental value with expected value `mean` and the process
    /// error of [`ProcessDistribution`].
    pub(crate) fn with_process(&self, mean: f64, rng: &mut StreamRng) -> Result<f64> {
        if self.process == ProcessDistribution::Gamma && !self.scale.is_finite() {
            return Err(Error::Bootstrap("the gamma scale is not finite"));
        }
        let draw = try_process_draw(self.process, self.scale, mean, rng)?;
        if !draw.is_finite() {
            return Err(Error::Bootstrap("a simulated increment is not finite"));
        }
        Ok(draw)
    }
}

/// An incremental value with expected value `mean` and the process error of
/// `process` at scale `scale`: for [`ProcessDistribution::Gamma`], shape
/// `|mean| / scale` and scale `scale` (variance `scale |mean|`), signed like
/// the mean. The Bayesian models call this wrapper. The bootstrap uses
/// the fallible form to count failures across simulations.
#[cfg(feature = "bayes")]
pub(crate) fn process_draw(
    process: ProcessDistribution,
    scale: f64,
    mean: f64,
    rng: &mut StreamRng,
) -> f64 {
    try_process_draw(process, scale, mean, rng).expect("shape and scale are finite and positive")
}

// In a bootstrap the resampled mean and fitted scale can differ enough
// for their ratio to overflow even when both are finite.
fn try_process_draw(
    process: ProcessDistribution,
    scale: f64,
    mean: f64,
    rng: &mut StreamRng,
) -> Result<f64> {
    match process {
        ProcessDistribution::None => Ok(mean),
        ProcessDistribution::Gamma => {
            // A mean so small that its shape underflows draws itself.
            let shape = mean.abs() / scale;
            if mean == 0.0 || scale == 0.0 || shape == 0.0 {
                return Ok(mean);
            }
            let gamma = Gamma::new(shape, scale).map_err(|_| {
                Error::Bootstrap("the gamma shape and scale must be finite and positive")
            })?;
            Ok(mean.signum() * gamma.sample_one(rng))
        }
    }
}

#[cfg(test)]
mod age_estimators;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::triangle::tests::{annual, raa};
    use crate::{DevelopmentFit, TailConstant};
    use prospicio_core::Period;

    /// The doc example of [`OdpBootstrap::fit_with_cells`], as a unit test.
    #[test]
    fn fit_with_cells_doc_example() {
        use crate::{DevelopmentColumn, Grain, Long, Month};
        let origin = [2020, 2020, 2020, 2021, 2021, 2022].map(Month::january);
        let tri = Triangle::from_long(&Long {
            keys: &[],
            origin: &origin,
            development: DevelopmentColumn::Age(&[12, 24, 36, 12, 24, 12]),
            values: &[("paid", &[100.0, 150.0, 165.0, 110.0, 170.0, 120.0])],
            origin_grain: Grain::Year,
            development_grain: Grain::Year,
            cumulative: true,
        })
        .unwrap();
        let boot = OdpBootstrap {
            n_sims: 500,
            seed: 1,
            ..Default::default()
        };
        let fit = boot.fit_with_cells(&tri, "paid").unwrap();
        let cells = fit.cells.as_ref().unwrap();
        assert_eq!(cells.dims(), ["origin", "development"]);
        // 2021 at 36 months, 2022 at 24 and 36.
        assert_eq!(cells.n_components(), 3);
        assert_eq!(
            cells.components()[0],
            [KeyValue::Period(Period::year(2021)), KeyValue::Int(36)]
        );
        // The reserves are `fit`'s, and each simulation's cells sum to them.
        let plain = boot.fit(&tri, "paid").unwrap();
        assert_eq!(fit.reserves.draw_matrix(), plain.reserves.draw_matrix());
        let (row, reserves) = (cells.row(3).unwrap(), fit.reserves.row(3).unwrap());
        assert_eq!(row[0], reserves[1]);
        assert_eq!(row[1] + row[2], reserves[2]);
        assert!(plain.cells.is_none());
    }

    #[test]
    fn bootstrap_cells_with_a_tail_sum_to_the_reserves() {
        let boot = OdpBootstrap {
            n_sims: 200,
            seed: 3,
            tail: Tail::Constant(TailConstant {
                factor: 1.05,
                ..Default::default()
            }),
            ..Default::default()
        };
        let fit = boot.fit_with_cells(&raa(), "values").unwrap();
        let plain = boot.fit(&raa(), "values").unwrap();
        assert_eq!(fit.reserves.draw_matrix(), plain.reserves.draw_matrix());
        assert_eq!(fit.patterns, plain.patterns);
        let cells = fit.cells.unwrap();
        // 45 cells within the triangle and one tail cell per origin.
        assert_eq!(cells.n_components(), 45 + 10);
        let n = cells.n_components();
        for (row, reserves) in cells.draw_matrix().chunks_exact(n).zip(
            fit.reserves
                .draw_matrix()
                .chunks_exact(fit.reserves.n_components()),
        ) {
            let mut at = 0;
            for (o, &reserve) in reserves.iter().enumerate() {
                let k = o + 1;
                let sum = row[at..at + k].iter().fold(0.0, |s, x| s + x);
                assert_eq!(sum, reserve);
                at += k;
            }
        }
    }

    fn boot(process: ProcessDistribution, n_sims: usize) -> OdpBootstrapFit {
        OdpBootstrap {
            n_sims,
            seed: 7,
            process,
            ..Default::default()
        }
        .fit(&raa(), "values")
        .unwrap()
    }

    #[test]
    fn raa_residuals_and_scale() {
        // R ChainLadder BootChainLadder(RAA): sum of squared unscaled
        // residuals / 36 degrees of freedom.
        let fit = boot(ProcessDistribution::None, 10);
        assert_eq!(fit.residuals.iter().filter(|r| !r.is_nan()).count(), 55);
        // The fitted values reproduce each origin's latest cumulative.
        for o in 0..10 {
            let sum: f64 = fit.fitted[o * 10..o * 10 + 10 - o].iter().sum();
            assert!((sum - fit.chain_ladder.latest[o]).abs() < 1e-6);
        }
        // Corners fit exactly: the oldest origin's last cell, the newest's
        // first.
        assert!(fit.residuals[9].abs() < 1e-9);
        assert!(fit.residuals[90].abs() < 1e-9);
        assert!(fit.scale > 0.0);
    }

    #[test]
    fn parameter_only_mean_is_near_chain_ladder() {
        let fit = boot(ProcessDistribution::None, 4_000);
        let cl = fit.chain_ladder.total_reserve();
        let mean = fit.reserves.total().mean();
        assert!((mean / cl - 1.0).abs() < 0.05, "{mean} vs {cl}");
        assert_eq!(
            fit.reserves
                .marginal(&vec![Period::year(1981).into()])
                .unwrap()
                .mean(),
            0.0
        );
    }

    #[test]
    fn reproducible_by_seed() {
        let a = boot(ProcessDistribution::Gamma, 300);
        let b = boot(ProcessDistribution::Gamma, 300);
        assert_eq!(a.reserves.draw_matrix(), b.reserves.draw_matrix());
        let c = OdpBootstrap {
            n_sims: 300,
            seed: 8,
            process: ProcessDistribution::Gamma,
            ..Default::default()
        }
        .fit(&raa(), "values")
        .unwrap();
        assert_ne!(a.reserves.draw_matrix(), c.reserves.draw_matrix());
        assert_eq!(a.reserves.provenance().model, "odp_bootstrap");
    }

    #[test]
    fn process_error_widens_the_distribution() {
        let param = boot(ProcessDistribution::None, 2_000);
        let full = boot(ProcessDistribution::Gamma, 2_000);
        assert!(full.reserves.total().std_dev() > param.reserves.total().std_dev());
    }

    #[test]
    fn rejects_holes_and_tiny_triangles() {
        use crate::{DevelopmentColumn, Grain, Long, Month};
        let origin = [2019, 2019, 2019, 2020, 2020, 2021].map(Month::january);
        let holes = Triangle::from_long(&Long {
            keys: &[],
            origin: &origin,
            development: DevelopmentColumn::Age(&[12, 24, 36, 12, 36, 12]),
            values: &[("paid", &[1.0, 2.0, 3.0, 1.0, 3.0, 1.0])],
            origin_grain: Grain::Year,
            development_grain: Grain::Year,
            cumulative: true,
        })
        .unwrap();
        let b = OdpBootstrap::default();
        assert!(matches!(b.fit(&holes, "paid"), Err(Error::Bootstrap(_))));
        let tiny = annual(2020, &[&[1.0, 2.0], &[1.0]]);
        assert!(matches!(b.fit(&tiny, "values"), Err(Error::Bootstrap(_))));
        let none = OdpBootstrap {
            n_sims: 0,
            ..Default::default()
        };
        assert!(matches!(
            none.fit(&raa(), "values"),
            Err(Error::Bootstrap(_))
        ));
    }

    /// RAA's bootstrap with this tail and process, and simulation `i`'s
    /// pseudo triangle and factors, drawn as the bootstrap draws them.
    fn tailed(tail: Tail, tail_std_err: Option<f64>, process: ProcessDistribution) -> OdpBootstrap {
        OdpBootstrap {
            n_sims: 2_000,
            seed: 11,
            process,
            tail,
            tail_std_err,
            dependence: SegmentDependence::Independent,
            pattern: None,
            one_year_pattern: OneYearPattern::Method,
            ..Default::default()
        }
    }

    /// The pseudo triangle and factors of simulation `i` of RAA, and the
    /// stream positioned after them.
    fn pseudo(seed: u64, i: u64) -> (Vec<f64>, Vec<f64>, StreamRng) {
        let segment = raa().segment("values").unwrap();
        let (fit, pool) = prepare(&segment, &segment.ages, Tail::default()).unwrap();
        let sim = Simulation {
            averages: &[],
            segment: &segment,
            latest: &fit.chain_ladder.latest_position,
            fitted: &fit.fitted,
            pool: &pool,
            scale: fit.scale,
            process: ProcessDistribution::None,
            tail: None,
            blend: None,
            kept: None,
        };
        let mut rng = StreamRng::new(seed, i);
        let (pseudo, factors) = sim.resample(&mut rng, None).unwrap();
        (pseudo, factors, rng)
    }

    #[test]
    fn no_tail_draws_as_before() {
        // A constant 1 at the oldest age is no tail whatever its decay:
        // the same draws and provenance as the default.
        let plain = boot(ProcessDistribution::Gamma, 300);
        let one = OdpBootstrap {
            tail: Tail::Constant(TailConstant {
                factor: 1.0,
                decay: 0.75,
                attachment_age: None,
            }),
            tail_std_err: Some(0.01),
            ..tailed(Tail::default(), None, ProcessDistribution::Gamma)
        };
        let one = OdpBootstrap {
            n_sims: 300,
            seed: 7,
            ..one
        }
        .fit(&raa(), "values")
        .unwrap();
        assert_eq!(plain.reserves.draw_matrix(), one.reserves.draw_matrix());
        assert_eq!(plain.reserves.provenance(), one.reserves.provenance());
    }

    #[test]
    fn constant_tail_is_one_more_increment() {
        // Parameter error alone: every simulation's reserve of the oldest
        // origin is its pseudo latest value times the tail less 1, and with
        // a standard error the factor is the lognormal's draw after the
        // pseudo triangle, on the same stream.
        let nd = 10;
        for std_err in [None, Some(0.02)] {
            let fit = tailed(1.05.into(), std_err, ProcessDistribution::None)
                .fit(&raa(), "values")
                .unwrap();
            assert!((fit.chain_ladder.tail.factor - 1.05).abs() < 1e-12);
            let lognormal = Lognormal::from_mean_cv(
                fit.chain_ladder.tail.factor,
                0.02 / fit.chain_ladder.tail.factor,
            )
            .unwrap();
            for i in [0, 1, 777] {
                let (pseudo, factors, mut rng) = pseudo(11, i);
                let factor = match std_err {
                    None => fit.chain_ladder.tail.factor,
                    Some(_) => lognormal.sample_one(&mut rng),
                };
                let cum = pseudo[9];
                let want = 0.0 + (cum * factor - cum);
                assert_eq!(
                    fit.reserves.row(i as usize).unwrap()[0],
                    want,
                    "{std_err:?} {i}"
                );
                // The next origin develops on its pseudo factor, then the tail.
                let (c1, c2) = (pseudo[nd + 8], pseudo[nd + 8] * factors[8]);
                let want = 0.0 + (c2 - c1) + (c2 * factor - c2);
                assert_eq!(fit.reserves.row(i as usize).unwrap()[1], want);
            }
        }
    }

    #[test]
    fn constant_tail_attached_early_moves_with_the_pseudo_factors() {
        // RAA with a constant 1.05 attached at 84 months: the pseudo factors
        // before the attachment are kept, and each of the tail's factors
        // within the triangle moves by its pseudo factor's deviation from
        // the estimate, so those ages keep their parameter error, which
        // Mack charges on them (decision 9). The factor to ultimate is the
        // tail's.
        let tail = Tail::Constant(TailConstant {
            factor: 1.05,
            attachment_age: Some(84),
            ..Default::default()
        });
        let cl = crate::ChainLadder {
            tail,
            ..Default::default()
        }
        .fit(&raa(), "values")
        .unwrap();
        assert_eq!(cl.tail.attachment, 6);
        let draw = TailDraw::new(tail, &cl, None).unwrap().unwrap();
        let estimated = &cl.development.ldf;
        let mut rng = StreamRng::new(1, 0);
        // At the estimates the selected factors are the chain ladder's.
        let (ldf, factor) = draw.draw(estimated, &mut rng).unwrap();
        assert_eq!(ldf, cl.ldf());
        assert_eq!(factor, cl.tail.factor);
        let pseudo: Vec<f64> = estimated
            .iter()
            .enumerate()
            .map(|(k, f)| f + 0.001 * (k as f64 - 4.0))
            .collect();
        let (ldf, factor) = draw.draw(&pseudo, &mut rng).unwrap();
        assert_eq!(ldf[..6], pseudo[..6]);
        for k in 6..9 {
            assert_eq!(ldf[k], cl.ldf()[k] + (pseudo[k] - estimated[k]), "{k}");
        }
        assert_eq!(factor, cl.tail.factor);
    }

    #[test]
    fn estimated_tail_is_refitted_on_the_pseudo_factors() {
        let fit = tailed(Tail::LogLinear, None, ProcessDistribution::None)
            .fit(&raa(), "values")
            .unwrap();
        let dev = &fit.chain_ladder.development;
        let mut factors_seen = Vec::new();
        for i in [0, 5, 1999] {
            let (pseudo, factors, _) = pseudo(11, i);
            let refit = Tail::LogLinear
                .fit(&DevelopmentFit {
                    ldf: factors.clone(),
                    ..dev.clone()
                })
                .unwrap()
                .factor;
            let cum = pseudo[9];
            assert_eq!(
                fit.reserves.row(i as usize).unwrap()[0],
                0.0 + (cum * refit - cum)
            );
            factors_seen.push(refit);
        }
        // The tail moves with the pseudo factors: its parameter error.
        assert!(factors_seen.windows(2).all(|w| w[0] != w[1]));
    }

    #[test]
    fn tail_process_error_has_the_odp_variance() {
        // The oldest origin's reserve is the Gamma of mean P (T - 1) and
        // variance phi |mean|, P its pseudo latest value: the sum of its
        // fitted increments m plus a resampled residual times sqrt(|m|).
        // So its variance is (T - 1)^2 v sum|m| + phi (T - 1) E[P], with v
        // the pool's variance and E[P] = latest + mean(pool) sum(sqrt|m|).
        let n_sims = 20_000;
        let t = 1.05;
        let fit = OdpBootstrap {
            n_sims,
            ..tailed(t.into(), None, ProcessDistribution::Gamma)
        }
        .fit(&raa(), "values")
        .unwrap();
        let pool: Vec<f64> = fit
            .residuals
            .iter()
            .copied()
            .filter(|r| !r.is_nan())
            .collect();
        let n = pool.len() as f64;
        let mean = pool.iter().sum::<f64>() / n;
        let v = pool.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / n;
        let m = &fit.fitted[..10];
        let (abs, root): (f64, f64) = m
            .iter()
            .fold((0.0, 0.0), |(a, r), x| (a + x.abs(), r + x.abs().sqrt()));
        let p = fit.chain_ladder.latest[0] + mean * root;
        let want = ((t - 1.0).powi(2) * v * abs + fit.scale * (t - 1.0) * p).sqrt();
        let x: Vec<f64> = fit
            .reserves
            .draw_matrix()
            .chunks(10)
            .map(|r| r[0])
            .collect();
        let mu = x.iter().sum::<f64>() / n_sims as f64;
        let m2 = x.iter().map(|y| (y - mu).powi(2)).sum::<f64>() / n_sims as f64;
        let m4 = x.iter().map(|y| (y - mu).powi(4)).sum::<f64>() / n_sims as f64;
        let sd = m2.sqrt();
        let error = sd * ((m4 / (m2 * m2) - 1.0) / (4.0 * n_sims as f64)).sqrt();
        assert!(
            (sd - want).abs() < 5.0 * error,
            "{sd} vs {want} (SE {error})"
        );
        assert!((mu - p * (t - 1.0)).abs() < 5.0 * sd / (n_sims as f64).sqrt());
    }

    fn excluding(n_periods: Option<usize>, drop_high: usize, drop_low: usize) -> OdpBootstrap {
        OdpBootstrap {
            n_sims: 300,
            seed: 7,
            n_periods,
            drop_high,
            drop_low,
            ..Default::default()
        }
    }

    #[test]
    fn exclusions_that_remove_nothing_draw_as_before() {
        // A window past the diagonals and drops of 0 keep every link ratio:
        // the same draws seed for seed.
        let plain = boot(ProcessDistribution::Gamma, 300);
        for (n, h, l) in [(Some(10), 0, 0), (Some(1_000), 0, 0), (None, 0, 0)] {
            let fit = excluding(n, h, l).fit(&raa(), "values").unwrap();
            assert_eq!(plain.reserves.draw_matrix(), fit.reserves.draw_matrix());
            assert!(
                plain
                    .residuals
                    .iter()
                    .zip(&fit.residuals)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
            assert_eq!(plain.scale, fit.scale);
        }
        // Provenance names a setting only when it is set.
        let text = |b: &OdpBootstrap| {
            format!(
                "{:?}",
                b.fit(&raa(), "values").unwrap().reserves.provenance()
            )
        };
        let default = text(&excluding(None, 0, 0));
        assert!(!default.contains("n_periods") && !default.contains("drop_"));
        assert!(text(&excluding(Some(3), 0, 0)).contains("n_periods"));
        let dropped = text(&excluding(None, 1, 0));
        assert!(dropped.contains("drop_high") && !dropped.contains("drop_low"));
        assert!(text(&excluding(None, 0, 2)).contains("drop_low"));
    }

    #[test]
    fn residuals_follow_the_kept_link_ratios() {
        // The cell after a link ratio has a residual when the link ratio is
        // kept; the first age's cells always have one; the pool is those.
        let segment = raa().segment("values").unwrap();
        let (no, nd) = (10, 10);
        for (n, h, l) in [(Some(3), 0, 0), (None, 1, 1), (Some(3), 1, 1)] {
            let b = excluding(n, h, l);
            let fit = b.fit(&raa(), "values").unwrap();
            let kept = b.exclusions().kept(&segment).unwrap();
            assert!(kept.iter().any(|&k| !k), "{n:?} {h} {l} drops nothing");
            for o in 0..no {
                for d in 0..nd {
                    let r = fit.residuals[o * nd + d];
                    let expect = d + o < nd && (d == 0 || kept[o * (nd - 1) + d - 1]);
                    assert_eq!(!r.is_nan(), expect, "{n:?} {h} {l} cell ({o}, {d})");
                }
            }
            let n_kept = kept.iter().filter(|&&k| k).count();
            assert_eq!(
                fit.residuals.iter().filter(|r| !r.is_nan()).count(),
                no + n_kept
            );
            // The fitted values reproduce each origin's latest value and
            // develop by the factors under the exclusions, the chain
            // ladder's under the same settings.
            let ldf = ChainLadder {
                development: Development {
                    n_periods: n,
                    drop_high: h,
                    drop_low: l,
                    ..Default::default()
                },
                ..Default::default()
            }
            .fit(&raa(), "values")
            .unwrap()
            .development
            .ldf;
            assert_eq!(fit.chain_ladder.development.ldf, ldf);
            for o in 0..no - 1 {
                let row = &fit.fitted[o * nd..o * nd + nd - o];
                let latest: f64 = row.iter().sum();
                assert!((latest - fit.chain_ladder.latest[o]).abs() < 1e-6);
                let before: f64 = row[..row.len() - 1].iter().sum();
                assert!((latest / before - ldf[nd - o - 2]).abs() < 1e-9);
            }
            // phi: the kept squares over (N - p), with every observed cell.
            let adjust = (55.0_f64 / (55.0 - 19.0)).sqrt();
            let ss: f64 = fit
                .residuals
                .iter()
                .filter(|r| !r.is_nan())
                .map(|r| (r / adjust).powi(2))
                .sum();
            assert!((fit.scale - ss / 36.0).abs() < 1e-9 * fit.scale);
        }
    }

    #[test]
    fn pseudo_factors_average_the_kept_links_only() {
        let segment = raa().segment("values").unwrap();
        let exclusions = Exclusions {
            n_periods: Some(3),
            drop_high: 1,
            drop_low: 0,
            exclude: Vec::new(),
        };
        let (fit, pool) =
            prepare_selected(&segment, &segment.ages, Tail::default(), None, &exclusions).unwrap();
        let kept = exclusions.kept(&segment).unwrap();
        let sim = Simulation {
            averages: &[],
            segment: &segment,
            latest: &fit.chain_ladder.latest_position,
            fitted: &fit.fitted,
            pool: &pool,
            scale: fit.scale,
            process: ProcessDistribution::None,
            tail: None,
            blend: None,
            kept: Some(&kept),
        };
        let (pseudo, factors) = sim.resample(&mut StreamRng::new(5, 3), None).unwrap();
        let nd = 10;
        for k in 0..nd - 1 {
            let (mut num, mut den) = (0.0, 0.0);
            for o in 0..nd - 1 - k {
                if kept[o * (nd - 1) + k] {
                    num += pseudo[o * nd + k + 1];
                    den += pseudo[o * nd + k];
                }
            }
            assert_eq!(factors[k], num / den, "age {k}");
        }
        // The same stream without the mask averages every link.
        let every = Simulation { kept: None, ..sim };
        let (same, all) = every.resample(&mut StreamRng::new(5, 3), None).unwrap();
        assert_eq!(same, pseudo);
        assert_ne!(all, factors);
    }

    #[test]
    fn exclusion_settings_are_checked() {
        let zero = excluding(Some(0), 0, 0).fit(&raa(), "values");
        assert!(
            matches!(zero, Err(Error::InvalidSetting { .. })),
            "{zero:?}"
        );
        // The one-year view takes the method's exclusions, or the same ones.
        let one_year = excluding(Some(3), 0, 0).one_year(
            &raa(),
            "values",
            &crate::OneYearMethod::ChainLadder(ChainLadder::default()),
        );
        assert!(matches!(one_year, Err(Error::ExclusionsMismatch { .. })));
    }

    #[test]
    fn tail_settings_are_checked() {
        let raa = raa();
        let bad =
            |tail, std_err| tailed(tail, std_err, ProcessDistribution::Gamma).fit(&raa, "values");
        assert!(matches!(
            bad(Tail::LogLinear, Some(0.01)),
            Err(Error::Tail(_))
        ));
        assert!(matches!(bad(1.05.into(), Some(-0.01)), Err(Error::Tail(_))));
        assert!(matches!(
            bad(1.05.into(), Some(f64::NAN)),
            Err(Error::Tail(_))
        ));
        // The one-year view takes its tail from the method.
        let one_year = tailed(1.05.into(), None, ProcessDistribution::Gamma).one_year(
            &raa,
            "values",
            &crate::OneYearMethod::ChainLadder(ChainLadder::default()),
        );
        assert_eq!(
            one_year.unwrap_err(),
            crate::one_year_bootstrap::TAIL_MISMATCH
        );
    }
}

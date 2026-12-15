//! The one-year view by re-reserving on the ODP bootstrap ("actuary in the
//! box": Ohlsson and Lauzeningks 2009; England, Verrall and Wüthrich 2019),
//! for any method, weighting or tail (`docs/design/reserving-v02.md`,
//! decision 8).
//!
//! Merz and Wüthrich's claims development result
//! ([`MackFit::claims_development_result`](crate::MackFit::claims_development_result))
//! is exact only for volume-weighted factors without a tail. Here each
//! simulation, on its own random stream:
//!
//! 1. resamples the adjusted residuals into a pseudo triangle and
//!    re-estimates the volume-weighted factors `f*`, as the
//!    [`OdpBootstrap`] does (parameter error), once for the whole year;
//! 2. simulates every cell of every origin in the coming year (below), in
//!    development order from the origin's latest cell, as the
//!    [`OdpBootstrap`] projects (England 2002): the increment into age
//!    `j + 1` has mean `C*_j (f*_j - 1)`, with `C*_j` the origin's pseudo
//!    latest value carried forward on the pseudo factors
//!    (`C*_j+1 = C*_j f*_j`), and its own process error with the
//!    bootstrap's scale. The pseudo latest value carries the estimation
//!    error of the origin's level. An origin already at the last age gets
//!    no new cell;
//! 3. adds the increments to the origin's observed latest value, appends
//!    the cells of the coming year to the observed triangle and refits the
//!    method on it (an exposure column keeps each origin's latest value,
//!    and Cape Cod trends to the valuation twelve months later);
//! 4. records the claims development result `CDR = U0 - U1`, the opening
//!    ultimate less the re-estimated one. It equals the opening reserve less
//!    the year's simulated payment and the closing reserve, so a negative
//!    CDR is an adverse development.
//!
//! The coming year is the twelve months after the segment's valuation `V`,
//! the valuation month of its latest cell (the triangle's valuation unless
//! the segment stops earlier): a cell is in it when its valuation month `v`
//! has `V < v <= V + 12 months`. With an annual development grain that is
//! one cell per origin, the next diagonal; with a quarterly grain four,
//! fewer for an origin that reaches the last age within the year. An
//! origin whose latest cell lags `V` develops from that cell: the cells
//! between it and the coming year are drawn as steps on the way but stay
//! unobserved, and only the year's cells are appended.
//!
//! An origin whose remaining cells all fall in the coming year therefore
//! has a one-year view that is its whole run-off, distributed as its
//! lifetime [`OdpBootstrap`] reserve.
//!
//! [`MackBootstrap::one_year`](crate::MackBootstrap::one_year) replaces
//! steps 1 and 2 with Mack's model (England, Verrall and Wüthrich 2019,
//! Appendix 1; see [`crate::mack_bootstrap`]) and keeps steps 3 and 4, so
//! the two process models can be compared on the same re-reserving: with
//! the volume-weighted chain ladder and no tail, Mack's reproduces Merz and
//! Wüthrich's standard error.
//!
//! A new origin period written in the coming year is not simulated, as in
//! Merz–Wüthrich.
//!
//! The link ratio exclusions (`n_periods`, `drop_high` and `drop_low`,
//! decision 14) follow the method: a bootstrap that sets none simulates the
//! year with the re-reserving method's, and one that sets its own must set
//! the method's ([`Error::ExclusionsMismatch`]). The simulation keeps the
//! link ratios that the observed triangle keeps, as the lifetime views do;
//! the re-reserving fits the method again on the triangle with the coming
//! diagonal. Under the exclusions the mean of the claims development result
//! is therefore not zero, because the refit is not the opening fit on one
//! more cell: with `n_periods` the window moves by one diagonal, so a known
//! link ratio leaves the average (an age's factor is revised, to first
//! order, by `C_old (f - F_old) / S'`, with `C_old` and `F_old` the leaving
//! cell and its link ratio and `S'` the closing volume), and with the drops
//! the ranking is redone with the new link ratio, which moves the mean by
//! an amount with no closed form. Both are what next year's actuary does,
//! so they are reported, not removed. The geometric average is rejected:
//! neither bootstrap has a variance for it.
//!
//! Without a tail of its own ([`OdpBootstrap::tail`]), the bootstrap stops
//! at the last age, and the development beyond it moves only through the
//! refitted method's tail. With one (decision 11), the bootstrap's tail is
//! one more development step, valued one development period after the
//! last age: in the coming year when that valuation is at most twelve
//! months after `V`, so for an annual grain the origins already at the last
//! age, and for a quarterly one those that reach it within nine months too.
//! Each simulation draws the tail after the pseudo factors, as the lifetime
//! view does (an estimated tail refitted on them, a constant one fixed or
//! drawn from its lognormal, an early attachment moving its factors within
//! the triangle by the pseudo factors' deviations), and the year's cells
//! are drawn with the selected factors. After every origin's cells, each
//! origin whose tail step falls in the year takes it, in origin order, with
//! the process error of the bootstrap's other steps; it is then closed: its
//! closing ultimate is that simulated ultimate, not the refitted method's,
//! and its CDR the opening ultimate less it. So an origin whose remaining
//! development, tail included, falls in the coming year still has its
//! lifetime run-off as its one-year view. An origin that stays open keeps
//! the method's own tail at the end of the year (a constant one fixed, an
//! estimated one refitted on the closing triangle). The bootstrap's tail
//! must be the method's: a mismatch is an error. The step is the whole
//! tail: a curve or a decayed constant, whose selected factors spread it
//! over later periods, is taken as their product in that one step, so the
//! one-year standard deviation of an origin that takes it is its lifetime
//! tail risk, an upper bound on its one-year risk.

mod multi_year;
pub use multi_year::MultiYearFit;

use prospicio_core::RunObserver;
use std::sync::Mutex;

use prospicio_core::{Lag, Month, Period, StreamRng};
use prospicio_prob::{InputHasher, KeyValue, PredictiveDistribution, Provenance};

use crate::bootstrap::{
    OdpBootstrap, OdpBootstrapSegment, ProcessDistribution, Simulation, TailDraw, component_sums,
    hash_segment, origin_keys, pick_segment, pool_at, prepare_with_estimators, push_moments,
    segment_sums,
};
use crate::chain_ladder::{ChainLadder, ChainLadderFit};
use crate::dependence::{Resample, SegmentDependence, Shared, SharedPool, synchronize};
use crate::error::{Error, Result};
use crate::expected_loss::{Benktander, BornhuetterFerguson, CapeCod, ExpectedLoss};
use crate::pattern::{Blend, SelectedPattern};
use crate::segments::{FitTable, ReserveFit, SegmentFits, fit_each, fit_each_with_exposure};
use crate::tail::Tail;
use crate::triangle::{Segment, Triangle};

/// The reserving method the one-year bootstrap refits at the end of the
/// year. The expected-loss methods name their exposure column.
///
/// ```
/// use prospicio_reserving::{BornhuetterFerguson, ChainLadder, OneYearMethod};
///
/// let cl = OneYearMethod::ChainLadder(ChainLadder::default());
/// assert_eq!(cl.exposure(), None);
/// let bf = OneYearMethod::BornhuetterFerguson(
///     BornhuetterFerguson { apriori: 0.7.into(), ..Default::default() },
///     "premium".into(),
/// );
/// assert_eq!(bf.exposure(), Some("premium"));
/// ```
#[derive(Debug, Clone, PartialEq)]
pub enum OneYearMethod {
    /// The chain ladder, with any development estimator and tail.
    ChainLadder(ChainLadder),
    /// The expected loss ratio method and its exposure column.
    ExpectedLoss(ExpectedLoss, String),
    /// Bornhuetter–Ferguson and its exposure column.
    BornhuetterFerguson(BornhuetterFerguson, String),
    /// Benktander and its exposure column.
    Benktander(Benktander, String),
    /// Cape Cod and its exposure column.
    CapeCod(CapeCod, String),
}

impl OneYearMethod {
    /// The exposure column, for the expected-loss methods.
    pub fn exposure(&self) -> Option<&str> {
        match self {
            Self::ChainLadder(_) => None,
            Self::ExpectedLoss(_, e)
            | Self::BornhuetterFerguson(_, e)
            | Self::Benktander(_, e)
            | Self::CapeCod(_, e) => Some(e),
        }
    }

    /// The tail of the method's chain ladder.
    ///
    /// ```
    /// use prospicio_reserving::{ChainLadder, OneYearMethod, Tail};
    ///
    /// let cl = OneYearMethod::ChainLadder(ChainLadder { tail: Tail::LogLinear, ..Default::default() });
    /// assert_eq!(cl.tail(), Tail::LogLinear);
    /// ```
    pub fn tail(&self) -> Tail {
        match self {
            Self::ChainLadder(cl) => cl.tail,
            Self::ExpectedLoss(m, _) => m.chain_ladder.tail,
            Self::BornhuetterFerguson(m, _) => m.chain_ladder.tail,
            Self::Benktander(m, _) => m.chain_ladder.tail,
            Self::CapeCod(m, _) => m.chain_ladder.tail,
        }
    }

    /// The selected pattern of the method's chain ladder, if any.
    ///
    /// ```
    /// use prospicio_reserving::{ChainLadder, OneYearMethod};
    ///
    /// assert_eq!(OneYearMethod::ChainLadder(ChainLadder::default()).pattern(), None);
    /// ```
    pub fn pattern(&self) -> Option<&SelectedPattern> {
        self.chain_ladder().development.pattern.as_ref()
    }

    /// The method with its apriori keyed against the triangle's `origins`
    /// (see [`Apriori`](crate::Apriori)), once before the simulations.
    pub(crate) fn keyed(&self, origins: &[Period]) -> Result<Self> {
        Ok(match self {
            Self::ExpectedLoss(m, e) => Self::ExpectedLoss(
                ExpectedLoss {
                    apriori: m.apriori.keyed(origins)?,
                    ..m.clone()
                },
                e.clone(),
            ),
            Self::BornhuetterFerguson(m, e) => Self::BornhuetterFerguson(
                BornhuetterFerguson {
                    apriori: m.apriori.keyed(origins)?,
                    ..m.clone()
                },
                e.clone(),
            ),
            Self::Benktander(m, e) => Self::Benktander(m.on_origins(origins)?, e.clone()),
            Self::ChainLadder(_) | Self::CapeCod(..) => self.clone(),
        })
    }

    /// The method's chain ladder.
    pub(crate) fn chain_ladder(&self) -> &ChainLadder {
        match self {
            Self::ChainLadder(cl) => cl,
            Self::ExpectedLoss(m, _) => &m.chain_ladder,
            Self::BornhuetterFerguson(m, _) => &m.chain_ladder,
            Self::Benktander(m, _) => &m.chain_ladder,
            Self::CapeCod(m, _) => &m.chain_ladder,
        }
    }

    /// The method's ultimate per origin of `segment`, with `exposure` the
    /// exposure column's segment at the same index position (required by
    /// the expected-loss methods) and Cape Cod's trend to `valuation`.
    fn ultimate(
        &self,
        segment: &Segment,
        exposure: Option<&Segment>,
        valuation: Month,
        by_age: &[(crate::Lag, crate::AgeEstimator)],
    ) -> Result<Vec<f64>> {
        let exposure = || exposure.expect("an exposure method gets its exposure segment");
        Ok(match self {
            Self::ChainLadder(cl) => {
                cl.fit_segment_by_age(segment, &segment.ages, by_age)?
                    .ultimate
            }
            Self::ExpectedLoss(m, c) => {
                m.as_benktander()
                    .fit_segment_by_age(segment, exposure(), c, by_age)?
                    .ultimate
            }
            Self::BornhuetterFerguson(m, c) => {
                m.as_benktander()
                    .fit_segment_by_age(segment, exposure(), c, by_age)?
                    .ultimate
            }
            Self::Benktander(m, c) => {
                m.fit_segment_by_age(segment, exposure(), c, by_age)?
                    .ultimate
            }
            Self::CapeCod(m, c) => {
                m.fit_segment_by_age(segment, exposure(), c, valuation, by_age)?
                    .expected_loss
                    .ultimate
            }
        })
    }
}

/// The one-year bootstrap of a single-segment triangle.
///
/// ```
/// use prospicio_reserving::{
///     ChainLadder, DevelopmentColumn, Grain, Long, Month, OdpBootstrap, OneYearMethod, Triangle,
/// };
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
/// let boot = OdpBootstrap { n_sims: 2_000, seed: 42, ..Default::default() };
/// let fit = boot.one_year(&tri, "paid", &OneYearMethod::ChainLadder(ChainLadder::default()))?;
/// assert_eq!(fit.cdr.dims(), ["origin"]);
/// // 2020 is fully developed: no new cell, no change.
/// assert_eq!(fit.opening_reserve[0], 0.0);
/// assert!(fit.cdr.draw_matrix().chunks(4).all(|row| row[0] == 0.0));
/// // The one-year view is narrower than the lifetime view.
/// let lifetime = boot.fit(&tri, "paid")?.reserves.std_dev();
/// assert!(fit.cdr.std_dev() < lifetime);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// `B` is what the bootstrap estimated before simulating: the ODP's
/// [`OdpBootstrapSegment`] by default, Mack's
/// [`MackBootstrapSegment`](crate::MackBootstrapSegment) from
/// [`MackBootstrap::one_year`](crate::MackBootstrap::one_year).
#[derive(Debug, Clone)]
pub struct OneYearFit<B = OdpBootstrapSegment> {
    /// The bootstrap model fitted to the observed triangle: for the ODP its
    /// volume-weighted chain ladder, fitted values, residuals and scale.
    pub bootstrap: B,
    /// The method's ultimate per origin on the observed triangle.
    pub opening_ultimate: Vec<f64>,
    /// The opening ultimate less the latest value, per origin.
    pub opening_reserve: Vec<f64>,
    /// Joint distribution of the claims development result by origin:
    /// dimension `origin`, one component per origin period.
    pub cdr: PredictiveDistribution,
}

/// What the one-year bootstrap estimates in one segment before simulating:
/// the fields of [`OneYearFit`] but the claims development result.
///
/// ```
/// use prospicio_reserving::{ChainLadder, OdpBootstrap, OneYearMethod};
/// # use prospicio_reserving::{DevelopmentColumn, Grain, Long, Month, Triangle};
/// # let origin = [2020, 2020, 2020, 2021, 2021, 2022].map(Month::january);
/// # let tri = Triangle::from_long(&Long {
/// #     keys: &[("lob", &["Auto"; 6])],
/// #     origin: &origin,
/// #     development: DevelopmentColumn::Age(&[12, 24, 36, 12, 24, 12]),
/// #     values: &[("paid", &[100.0, 150.0, 165.0, 110.0, 170.0, 120.0])],
/// #     origin_grain: Grain::Year,
/// #     development_grain: Grain::Year,
/// #     cumulative: true,
/// # })?;
/// let method = OneYearMethod::ChainLadder(ChainLadder::default());
/// let fits = OdpBootstrap { n_sims: 100, ..Default::default() }
///     .one_year_segments(&tri, "paid", &method)?;
/// let auto = &fits.segments.fits[0];
/// assert_eq!(auto.opening_ultimate, auto.bootstrap.chain_ladder.ultimate);
/// # Ok::<(), prospicio_reserving::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct OneYearSegment<B = OdpBootstrapSegment> {
    /// The segment's bootstrap model: for the ODP its volume-weighted chain
    /// ladder, fitted values, residuals and scale.
    pub bootstrap: B,
    /// The method's ultimate per origin on the observed triangle.
    pub opening_ultimate: Vec<f64>,
    /// The opening ultimate less the latest value, per origin.
    pub opening_reserve: Vec<f64>,
}

/// The long tables of the bootstrap model's chain ladder, with the
/// method's opening ultimate and the model's own segment totals (the
/// ODP's `scale`).
impl<B: ReserveFit> ReserveFit for OneYearSegment<B> {
    fn chain_ladder(&self) -> &ChainLadderFit {
        self.bootstrap.chain_ladder()
    }

    fn ultimate(&self) -> &[f64] {
        &self.opening_ultimate
    }

    fn total_columns(&self) -> Vec<(&'static str, f64)> {
        self.bootstrap.total_columns()
    }
}

/// The one-year bootstrap of every segment of a triangle column.
///
/// Each segment is bootstrapped with its own residuals and scale,
/// independently of the others unless the bootstrap's `dependence` says
/// otherwise; simulation `i` uses stream `i` for every segment in turn, as
/// in [`OdpBootstrapFits`](crate::OdpBootstrapFits), and with
/// [`RankCorrelation`](crate::SegmentDependence::RankCorrelation) the
/// paired simulations are then put in a random order.
///
/// ```
/// use prospicio_reserving::{
///     BornhuetterFerguson, DevelopmentColumn, Grain, Long, Month, OdpBootstrap, OneYearMethod,
///     Triangle,
/// };
///
/// let origin = [2020, 2020, 2020, 2021, 2021, 2022].map(Month::january);
/// let ages = [12, 24, 36, 12, 24, 12];
/// let paid = [100.0, 150.0, 165.0, 110.0, 170.0, 120.0];
/// let premium = [200.0, 200.0, 200.0, 220.0, 220.0, 240.0];
/// let tri = Triangle::from_long(&Long {
///     keys: &[("lob", &[["Auto"; 6], ["Home"; 6]].concat())],
///     origin: &[origin, origin].concat(),
///     development: DevelopmentColumn::Age(&[ages, ages].concat()),
///     values: &[
///         ("paid", &[paid, paid.map(|v| v * 2.0)].concat()),
///         ("premium", &[premium, premium.map(|v| v * 2.0)].concat()),
///     ],
///     origin_grain: Grain::Year,
///     development_grain: Grain::Year,
///     cumulative: true,
/// })?;
/// let bf = BornhuetterFerguson { apriori: 0.8.into(), ..Default::default() };
/// let method = OneYearMethod::BornhuetterFerguson(bf, "premium".into());
/// let fits = OdpBootstrap { n_sims: 500, seed: 3, ..Default::default() }
///     .one_year_segments(&tri, "paid", &method)?;
/// assert_eq!(fits.cdr.dims(), ["lob", "origin"]);
/// assert_eq!(fits.cdr.n_components(), 6);
/// let totals = fits.totals();
/// assert_eq!(totals.column("cdr_std_dev").unwrap().len(), 2);
/// let home = fits.segment(&[("lob", "Home")])?;
/// assert_eq!(home.cdr.n_components(), 3);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone)]
pub struct OneYearFits<B = OdpBootstrapSegment> {
    /// Each segment's bootstrap and opening ultimate.
    pub segments: SegmentFits<OneYearSegment<B>>,
    /// Joint distribution of the claims development result by segment and
    /// origin: the key names and `origin` are its dimensions, and its
    /// components run over the origins of each segment in turn, like the
    /// rows of [`to_long`](Self::to_long).
    pub cdr: PredictiveDistribution,
}

impl<B: ReserveFit + Clone> OneYearFits<B> {
    /// One row per segment × origin: the `latest` value, the method's
    /// `opening_ultimate` and `opening_reserve`, and the `cdr_mean` and
    /// `cdr_std_dev` of the simulated claims development result.
    pub fn to_long(&self) -> FitTable {
        let mut table = opening_names(self.segments.to_long());
        push_moments(&mut table, "cdr_", &component_sums(&self.cdr));
        table
    }

    /// One row per segment: the totals of `to_long`'s columns, the ODP
    /// bootstrap's `scale` (none for Mack's), and the `cdr_mean` and
    /// `cdr_std_dev` of the segment's total claims development result.
    pub fn totals(&self) -> FitTable {
        let mut table = opening_names(self.segments.totals());
        let totals = segment_sums(&self.segments, &self.cdr);
        push_moments(&mut table, "cdr_", &totals);
        table
    }

    /// The one segment chosen as in [`SegmentFits::position`], with its
    /// part of the joint claims development result (same dimensions).
    pub fn segment(&self, keys: &[(&str, &str)]) -> Result<Self> {
        let (segments, cdr) = pick_segment(&self.segments, &self.cdr, keys)?;
        Ok(Self { segments, cdr })
    }
}

/// Renames a table's `ultimate`, `reserve` and `ulr` to
/// `opening_ultimate`, `opening_reserve` and `opening_ulr`.
pub(crate) fn opening_names(mut table: FitTable) -> FitTable {
    for (name, _) in &mut table.values {
        if name == "ultimate" || name == "reserve" || name == "ulr" {
            *name = format!("opening_{name}");
        }
    }
    table
}

/// The cells one origin develops through in the coming year: from its
/// latest observed position `latest`, positions `latest + 1` to `last` are
/// drawn in turn, and those from `first` on, whose valuation falls in the
/// year, are appended to the triangle (`latest <= last`, `latest < first`;
/// none when `first > last`). With `tail`, the origin then takes the
/// bootstrap's tail step from the last age to ultimate and is closed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct YearCells {
    pub(crate) origin: usize,
    pub(crate) latest: usize,
    pub(crate) first: usize,
    pub(crate) last: usize,
    pub(crate) tail: bool,
}

impl YearCells {
    /// The cells of every origin of `segment`, whose latest positions are
    /// `latest`, in the twelve months after the segment's valuation;
    /// `valuation` gives a cell's valuation month. With `tail` (the
    /// bootstrap has one), the tail step is valued one development period
    /// (the last two ages' difference) after the last age, and an origin
    /// that reaches the last age by the end of the year takes it when that
    /// valuation is in the year or before (decision 11). An origin with
    /// nothing in the year has no entry.
    pub(crate) fn of(
        segment: &Segment,
        latest: &[usize],
        valuation: impl Fn(usize, usize) -> Month,
        tail: bool,
    ) -> Vec<Self> {
        let opening = latest
            .iter()
            .enumerate()
            .map(|(o, &d)| valuation(o, d))
            .max()
            .expect("a segment has an origin");
        Self::after(segment, latest, valuation, tail, opening)
    }

    fn after(
        segment: &Segment,
        latest: &[usize],
        valuation: impl Fn(usize, usize) -> Month,
        tail: bool,
        opening: Month,
    ) -> Vec<Self> {
        let closing = opening.add_months(12);
        let nd = segment.n_dev;
        // One development period past the last age; none with a single age.
        let step =
            (tail && nd >= 2).then(|| i64::from(segment.ages[nd - 1] - segment.ages[nd - 2]));
        latest
            .iter()
            .enumerate()
            .filter_map(|(origin, &d)| {
                let last = (d + 1..nd)
                    .take_while(|&e| valuation(origin, e) <= closing)
                    .last()
                    .unwrap_or(d);
                let first = (d + 1..=last).find(|&e| valuation(origin, e) > opening);
                let tail = last + 1 == nd
                    && step.is_some_and(|s| valuation(origin, last).add_months(s) <= closing);
                let first = match (first, tail) {
                    (Some(first), _) => first,
                    (None, true) => nd,
                    (None, false) => return None,
                };
                Some(Self {
                    origin,
                    latest: d,
                    first,
                    last,
                    tail,
                })
            })
            .collect()
    }
}

/// One simulation's coming year of a segment: the cells to append to it, as
/// `(origin, position, cumulative value)`, each origin's in development
/// order, and the origins closed by the tail step with their simulated
/// ultimates.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct NextCells {
    pub(crate) cells: Vec<(usize, usize, f64)>,
    pub(crate) closed: Vec<(usize, f64)>,
}

/// A bootstrap model that simulates a segment's coming year: what it
/// estimated on the observed triangle (`self`) and what each simulation
/// resamples ([`Draw`](Self::Draw)).
pub(crate) trait NextYear: ReserveFit + Resample + Clone + Send + Sync {
    /// What each simulation draws from beyond the fit: the residuals to
    /// resample and the process error.
    type Draw: SharedPool + Send + Sync;

    /// The cells of `year` to append to `segment` and the origins its tail
    /// step closes. `picks` are the positions of a synchronized bootstrap's
    /// residuals, `None` to draw them from `rng`. Fails when the
    /// bootstrap's tail cannot be refitted on the pseudo factors.
    fn year_cells(
        &self,
        draw: &Self::Draw,
        segment: &Segment,
        year: &[YearCells],
        picks: Option<&[usize]>,
        rng: &mut StreamRng,
    ) -> Result<NextCells> {
        let mut path = self.draw_path(draw, segment, &[year], picks, rng)?;
        Ok(path.pop().expect("one year requested"))
    }

    /// Draw the parameters only once. Process draws follow calendar years
    /// in order, so a longer horizon preserves every shorter prefix.
    fn draw_path(
        &self,
        draw: &Self::Draw,
        segment: &Segment,
        years: &[&[YearCells]],
        picks: Option<&[usize]>,
        rng: &mut StreamRng,
    ) -> Result<Vec<NextCells>>;
}

/// What the ODP bootstrap resamples in each simulation.
pub(crate) struct OdpDraw {
    pool: Vec<f64>,
    /// Effective average at each link, including the age overrides.
    averages: Vec<crate::Average>,
    process: ProcessDistribution,
    /// The bootstrap's tail; `None` without one.
    tail: Option<TailDraw>,
    /// The bootstrap's selected pattern; `None` without one.
    blend: Option<Blend>,
    /// Links kept by the opening window, drops and named exclusions at
    /// each age. `None` keeps every observed link.
    kept: Option<Vec<bool>>,
}

impl SharedPool for OdpDraw {
    fn share(&mut self, residuals: &[f64], positions: &[usize]) {
        self.pool = pool_at(residuals, positions);
    }
}

impl NextYear for OdpBootstrapSegment {
    type Draw = OdpDraw;

    /// The observed latest value plus the increments projected from the
    /// pseudo latest value with the resampled factors (selected by the tail,
    /// with one), each with its own process error; then, for each origin
    /// whose tail step is in the year, one more increment with mean the
    /// pseudo value at the last age times the tail factor less 1, as the
    /// lifetime view draws it.
    fn draw_path(
        &self,
        draw: &OdpDraw,
        segment: &Segment,
        years: &[&[YearCells]],
        picks: Option<&[usize]>,
        rng: &mut StreamRng,
    ) -> Result<Vec<NextCells>> {
        let cl = &self.chain_ladder;
        let nd = segment.n_dev;
        let sim = Simulation {
            averages: &draw.averages,
            segment,
            latest: &cl.latest_position,
            fitted: &self.fitted,
            pool: &draw.pool,
            scale: self.scale,
            process: draw.process,
            tail: None,
            blend: None,
            kept: draw.kept.as_deref(),
        };
        let (pseudo, factors) = sim.resample(rng, picks)?;
        let factors = match &draw.blend {
            Some(blend) => blend.apply(&factors),
            None => factors,
        };
        let (factors, tail) = match &draw.tail {
            None => (factors, None),
            Some(tail) => {
                let (selected, factor) = tail.draw(&factors, rng)?;
                (selected, Some(factor))
            }
        };
        // Every origin's cells, then the tail steps in origin order: without
        // a tail the draws are as they were before tails.
        let mut values = cl.latest.clone();
        let mut expected_values: Vec<_> = cl
            .latest_position
            .iter()
            .enumerate()
            .map(|(o, &d)| pseudo[o * nd + d])
            .collect();
        let mut path = Vec::with_capacity(years.len());
        for &year in years {
            let mut next = NextCells::default();
            let mut at_last_age = Vec::new();
            for y in year {
                let o = y.origin;
                let (mut expected, mut value) = (expected_values[o], values[o]);
                for (d, &f) in factors.iter().enumerate().take(y.last).skip(y.latest) {
                    value += sim.with_process(expected * (f - 1.0), rng)?;
                    expected *= f;
                    if d + 1 >= y.first {
                        next.cells.push((o, d + 1, value));
                    }
                }
                values[o] = value;
                expected_values[o] = expected;
                if y.tail {
                    at_last_age.push((o, expected, value));
                }
            }
            if let Some(factor) = tail {
                for (o, expected, value) in at_last_age {
                    let ultimate = expected * factor;
                    next.closed
                        .push((o, value + sim.with_process(ultimate - expected, rng)?));
                }
            }
            path.push(next);
        }
        Ok(path)
    }
}

/// Whether a bootstrap with `own` pattern and `tail` reads `taken`, the
/// pattern it simulates the one-year view of `method` with, without its
/// level: when it takes the method's pattern, has no tail of its own, and
/// the method has one. The method rescales the pattern's level to its
/// tail, and the bootstrap reads the pattern the same way: it implies no
/// tail (decision 12).
pub(crate) fn inherits_level_free(
    own: Option<&SelectedPattern>,
    taken: &Option<SelectedPattern>,
    tail: Tail,
    method: &OneYearMethod,
) -> bool {
    own.is_none() && taken.is_some() && tail.is_none() && !method.tail().is_none()
}

/// Whether two tails develop past the oldest age the same way: equal, or
/// both a plain constant factor (at the oldest age, as a number converts
/// to) equal to rounding, as a cumulative pattern's implied tail and the
/// same factor given as a tail are.
fn same_tail(a: Tail, b: Tail) -> bool {
    match (a, b) {
        (Tail::Constant(x), Tail::Constant(y))
            if a == Tail::from(x.factor) && b == Tail::from(y.factor) =>
        {
            (x.factor - y.factor).abs() <= 1e-12 * x.factor.abs().max(y.factor.abs())
        }
        _ => a == b,
    }
}

/// One segment, prepared: its bootstrap and opening ultimate, what each
/// simulation draws from, its cells and exposure, and the cells of its
/// coming year.
struct Prepared<B: NextYear> {
    fit: OneYearSegment<B>,
    draw: B::Draw,
    segment: Segment,
    exposure: Option<Segment>,
    year: Vec<YearCells>,
    tailed: bool,
    by_age: Vec<(Lag, crate::AgeEstimator)>,
}

impl<B: NextYear> Prepared<B> {
    /// Fit the bootstrap to the segment and check that its selected
    /// pattern and tail are compatible with the booking method.
    fn new(
        triangle: &Triangle,
        segment: &Segment,
        exposure: Option<&Segment>,
        method: &OneYearMethod,
        opening: Month,
        sims: &Sims<'_>,
        model: &impl Fn(&Segment) -> Result<(B, B::Draw)>,
    ) -> Result<Self> {
        let (bootstrap, draw) = model(segment)?;
        same_pattern(sims.pattern.as_ref(), method, &segment.ages)?;
        let tail = sims.tail;
        if !sims.by_age.is_empty() {
            method.chain_ladder().development.regression_averages(
                segment,
                sims.by_age,
                "the one-year bootstrap",
            )?;
        }
        // The tail the bootstrap develops past the oldest age with: its
        // own, or with none the constant one its pattern implies. The
        // method must use the same tail, its own or the one its pattern
        // implies, so both are compared as they are used (decisions 11 and
        // 12).
        let in_use = bootstrap.chain_ladder().tail_in_use(tail);
        let tailed = !in_use.is_none();
        if tailed && !same_tail(in_use, method.chain_ladder().tail_in_use(&segment.ages)?) {
            return Err(if tail.is_none() {
                IMPLIED_TAIL_MISMATCH
            } else {
                TAIL_MISMATCH
            });
        }
        let tail = tailed;
        let year = YearCells::of(
            segment,
            &bootstrap.chain_ladder().latest_position,
            |o, d| triangle.valuation_of(o + segment.origin_offset, d + segment.dev_offset),
            tail,
        );
        let opening_ultimate = method.ultimate(segment, exposure, opening, sims.by_age)?;
        let opening_reserve = opening_ultimate
            .iter()
            .zip(&bootstrap.chain_ladder().latest)
            .map(|(u, l)| u - l)
            .collect();
        Ok(Self {
            fit: OneYearSegment {
                bootstrap,
                opening_ultimate,
                opening_reserve,
            },
            draw,
            segment: segment.clone(),
            exposure: exposure.cloned(),
            year,
            tailed,
            by_age: sims.by_age.to_vec(),
        })
    }

    fn hash(&self, hasher: &mut InputHasher) {
        let cl = self.fit.bootstrap.chain_ladder();
        hash_segment(hasher, &self.segment, cl, &self.segment.ages);
        if let Some(exposure) = &self.exposure {
            for o in 0..exposure.n_origins {
                if let Ok((d, v)) = exposure.latest(o) {
                    hasher.i64(d as i64);
                    hasher.f64s(&[v]);
                }
            }
        }
    }
}

/// Re-reserving one segment, once per simulation.
struct Run<'a, B: NextYear> {
    prepared: &'a Prepared<B>,
    method: &'a OneYearMethod,
    /// The valuation a year after the triangle's.
    closing: Month,
    /// The segment's label, to name it in an error; `None` without keys.
    label: Option<String>,
}

impl<B: NextYear> Run<'_, B> {
    fn n_origins(&self) -> usize {
        self.prepared.segment.n_origins
    }

    /// One simulation: fills `cdr` with each origin's claims development
    /// result; `picks` as in [`NextYear::year_cells`].
    fn run(&self, rng: &mut StreamRng, cdr: &mut [f64], picks: Option<&[usize]>) -> Result<()> {
        let p = self.prepared;
        let next = p
            .fit
            .bootstrap
            .year_cells(&p.draw, &p.segment, &p.year, picks, rng)?;
        self.rereserve(&next, cdr)
    }

    /// Appends `next`'s cells to the observed triangle, refits the method
    /// on it, closes the origins `next` closes at their simulated ultimates
    /// and fills `cdr` with each origin's opening less closing ultimate.
    fn rereserve(&self, next: &NextCells, cdr: &mut [f64]) -> Result<()> {
        let p = self.prepared;
        let closing = p.segment.with_values(next.cells.iter().copied());
        let mut ultimate =
            self.method
                .ultimate(&closing, p.exposure.as_ref(), self.closing, &p.by_age)?;
        for &(o, u) in &next.closed {
            ultimate[o] = u;
        }
        for ((x, u0), u1) in cdr.iter_mut().zip(&p.fit.opening_ultimate).zip(&ultimate) {
            *x = u0 - u1;
            if !x.is_finite() {
                return Err(Error::Bootstrap("re-reserving gave a non-finite ultimate"));
            }
        }
        Ok(())
    }
}

/// The failures of re-reserving: how many, and the one whose message sorts
/// first, so the error reported does not depend on the threads.
#[derive(Default)]
pub(crate) struct Failures {
    pub(crate) count: usize,
    pub(crate) first: Option<(String, Error)>,
}

impl Failures {
    pub(crate) fn record(&mut self, error: Error) {
        self.count += 1;
        let message = error.to_string();
        if self.first.as_ref().is_none_or(|(m, _)| message < *m) {
            self.first = Some((message, error));
        }
    }
}

/// A bootstrap with a pattern other than the re-reserving method's.
pub(crate) const PATTERN_MISMATCH: Error = Error::NotSupported {
    setting: "a bootstrap pattern other than the re-reserving method's",
    method: ONE_YEAR_BOOTSTRAP,
    reason: "the bootstrap's pattern must be the re-reserving method's pattern, the same \
             selected factors and weights",
};

/// The method the one-year bootstrap's [`Error::NotSupported`] names.
pub(crate) const ONE_YEAR_BOOTSTRAP: &str = "the one-year view of a bootstrap";

/// A bootstrap with a tail other than the re-reserving method's.
pub(crate) const TAIL_MISMATCH: Error = Error::NotSupported {
    setting: "a bootstrap tail other than the re-reserving method's",
    method: ONE_YEAR_BOOTSTRAP,
    reason: "the bootstrap's tail must be the re-reserving method's tail",
};

/// A bootstrap whose pattern implies a tail other than the method's.
pub(crate) const IMPLIED_TAIL_MISMATCH: Error = Error::NotSupported {
    setting: "a bootstrap pattern whose implied tail is not the re-reserving method's",
    method: ONE_YEAR_BOOTSTRAP,
    reason: "the tail the bootstrap's pattern implies must be the re-reserving method's tail",
};

/// A bootstrap with a pattern of its own asked to simulate from the
/// estimated factors.
pub(crate) const OWN_PATTERN_ESTIMATED: Error = Error::NotSupported {
    setting: "a bootstrap pattern of its own with OneYearPattern::Estimated",
    method: ONE_YEAR_BOOTSTRAP,
    reason: "a bootstrap with a pattern of its own cannot simulate from the estimated \
             factors: give it no pattern, or OneYearPattern::Method",
};

/// A method pattern past the oldest age and no tail on the bootstrap.
pub(crate) const PATTERN_PAST_OLDEST: Error = Error::NotSupported {
    setting: "a method pattern past the oldest age with no tail on the bootstrap",
    method: ONE_YEAR_BOOTSTRAP,
    reason: "a pattern that runs past the oldest age carries the re-reserving method's tail \
             into it: give the bootstrap the method's tail",
};

/// A method pattern that is only its level, with a tail of the method's own.
pub(crate) const TAIL_ONLY_PATTERN: Error = Error::NotSupported {
    setting: "a method pattern that is only its level with a tail of the method's own",
    method: ONE_YEAR_BOOTSTRAP,
    reason: "the re-reserving method's pattern is only its level, its tail, and the method \
             has a tail of its own: give the method no tail, or two or more ages",
};

/// The bootstrap's pattern, if any, is the method's on the segment's
/// `ages`: the same selected factors and weights, whatever the order, kind
/// or form of weight they were given in
/// ([`SelectedPattern::same_selection`]).
fn same_pattern(
    bootstrap: Option<&SelectedPattern>,
    method: &OneYearMethod,
    ages: &[Lag],
) -> Result<()> {
    match (bootstrap, method.pattern()) {
        (None, _) => Ok(()),
        (Some(b), Some(m)) if b.same_selection(m, ages)? => Ok(()),
        _ => Err(PATTERN_MISMATCH),
    }
}

/// Simulation settings shared by the one-year and multi-year views.
#[derive(Debug, Clone)]
pub(crate) struct Sims<'a> {
    pub(crate) by_age: &'a [(Lag, crate::AgeEstimator)],
    pub(crate) bootstrap_average: crate::Average,
    pub(crate) n_sims: usize,
    pub(crate) seed: u64,
    /// The bootstrap's own tail, which must then be the method's
    /// (decision 11).
    pub(crate) tail: Tail,
    /// The bootstrap's selected pattern, which must then be the method's
    /// (decision 12).
    pub(crate) pattern: Option<SelectedPattern>,
}

impl Sims<'_> {
    // Exclusions are shared, but the method and the simulation can have
    // different baseline averages. Only omit a setting redundant for both.
    fn record(&self, method: &OneYearMethod, record: Provenance) -> Provenance {
        let booking = crate::AgeEstimator::of(&method.chain_ladder().development);
        crate::development::record_estimators(
            record,
            self.by_age,
            (booking.average == self.bootstrap_average).then_some(booking),
        )
    }

    /// Whether the bootstrap has a tail of its own.
    fn tailed(&self) -> bool {
        !self.tail.is_none()
    }

    /// The settings are usable with `method`: a bootstrap with a tail
    /// models the true development past the last age, the method's tail is
    /// the actuary's estimate of it, and the two must agree, or the closed
    /// origins' mean CDR would move for a reason the user did not choose.
    ///
    /// The same holds for a selected pattern: the bootstrap's says how the
    /// coming year develops, and a method that re-reserves with another
    /// would move the CDR's mean for a reason the user did not choose. Here
    /// only a method without any pattern is rejected; whether the two
    /// patterns select the same factors and weights is checked per segment,
    /// on its ages ([`same_pattern`]). A method with a pattern and a
    /// bootstrap without one is allowed.
    fn check(&self, method: &OneYearMethod) -> Result<()> {
        let development = &method.chain_ladder().development;
        if self.by_age.is_empty() {
            development.reject_geometric("the one-year bootstrap")?;
        }
        if self.n_sims == 0 {
            return Err(Error::Bootstrap("n_sims must be positive"));
        }
        // A method without a tail of its own may use the one its pattern
        // implies, which is compared per segment, on its ages
        // ([`Prepared::new`]).
        if self.tailed() && method.tail() != self.tail && !method.tail().is_none() {
            return Err(TAIL_MISMATCH);
        }
        if self.pattern.is_some() && method.pattern().is_none() {
            return Err(PATTERN_MISMATCH);
        }
        Ok(())
    }

    fn prepare_single<B: NextYear>(
        &self,
        triangle: &Triangle,
        column: &str,
        method: &OneYearMethod,
        model: impl Fn(&Segment) -> Result<(B, B::Draw)>,
    ) -> Result<(Prepared<B>, OneYearMethod, Month, InputHasher)> {
        self.check(method)?;
        let method = method.keyed(&triangle.origins())?;
        let (opening, closing) = valuations(triangle)?;
        let segment = triangle.segment(column)?;
        let exposure = method.exposure().map(|e| triangle.segment(e)).transpose()?;
        let prepared = Prepared::new(
            triangle,
            &segment,
            exposure.as_ref(),
            &method,
            opening,
            self,
            &model,
        )?;

        let mut hasher = InputHasher::new();
        hasher.str(column);
        prepared.hash(&mut hasher);
        Ok((prepared, method, closing, hasher))
    }

    /// The one-year view of `column` of a single-segment triangle, the
    /// bootstrap model fitted by `model`; `provenance` names it, given the
    /// hash of the inputs.
    pub(crate) fn one_year<B: NextYear>(
        &self,
        triangle: &Triangle,
        column: &str,
        method: &OneYearMethod,
        model: impl Fn(&Segment) -> Result<(B, B::Draw)>,
        observer: Option<&dyn RunObserver>,
        provenance: impl FnOnce(InputHasher) -> Provenance,
    ) -> Result<OneYearFit<B>> {
        let (prepared, method, closing, hasher) =
            self.prepare_single(triangle, column, method, model)?;
        let method = &method;
        let segment = &prepared.segment;
        let run = Run {
            prepared: &prepared,
            method,
            closing,
            label: None,
        };
        let cdr = self.simulate_cdr(
            vec!["origin".into()],
            segment.origins.iter().map(|&p| vec![p.into()]).collect(),
            &[run],
            None,
            observer,
            self.record(method, provenance(hasher)),
        )?;
        let OneYearSegment {
            bootstrap,
            opening_ultimate,
            opening_reserve,
        } = prepared.fit;
        Ok(OneYearFit {
            bootstrap,
            opening_ultimate,
            opening_reserve,
            cdr,
        })
    }

    /// The one-year view of `column` in every segment of a triangle, each
    /// with its own bootstrap model fitted by `model`, into one joint
    /// distribution, the segments depending on each other as `dependence`
    /// says; `provenance` names it, given the hash of the inputs.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn one_year_segments<B: NextYear>(
        &self,
        triangle: &Triangle,
        column: &str,
        method: &OneYearMethod,
        dependence: &SegmentDependence,
        model: impl Fn(&Segment) -> Result<(B, B::Draw)>,
        observer: Option<&dyn RunObserver>,
        provenance: impl FnOnce(InputHasher) -> Provenance,
    ) -> Result<OneYearFits<B>> {
        self.check(method)?;
        let method = &method.keyed(&triangle.origins())?;
        let (opening, closing) = valuations(triangle)?;
        let mut prepared = match method.exposure() {
            None => fit_each(triangle, column, |s| {
                Prepared::new(triangle, s, None, method, opening, self, &model)
            })?,
            Some(exposure) => fit_each_with_exposure(triangle, column, exposure, |s, e| {
                Prepared::new(triangle, s, Some(e), method, opening, self, &model)
            })?,
        };
        let shared = match dependence {
            SegmentDependence::Synchronized => {
                let (shared, positions) =
                    synchronize(prepared.fits.iter().map(|p| (&p.segment, &p.fit.bootstrap)))?;
                for p in &mut prepared.fits {
                    p.draw.share(p.fit.bootstrap.residuals(), &positions);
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
        let mut components: Vec<Vec<KeyValue>> = Vec::new();
        let mut runs = Vec::with_capacity(prepared.len());
        for (label, p) in prepared.iter() {
            hasher.str(&label.to_string());
            p.hash(&mut hasher);
            components.extend(origin_keys(label, &p.segment.origins));
            runs.push(Run {
                prepared: p,
                method,
                closing,
                label: keyed.then(|| label.to_string()),
            });
        }
        let cdr = self.simulate_cdr(
            dims,
            components,
            &runs,
            shared,
            observer,
            self.record(method, provenance(hasher))
                .param("segments", prepared.len())
                .param("dependence", format!("{dependence:?}")),
        )?;
        let segments = prepared.map(|p| p.fit.clone());
        let cdr = dependence.reorder(cdr, &segments, self.seed)?;
        Ok(OneYearFits { segments, cdr })
    }

    /// Simulates the claims development result of every segment in `runs`,
    /// in turn, into one joint distribution; `shared` draws a synchronized
    /// bootstrap's positions once per simulation for every segment. A
    /// failed simulation is reported after all have run, with the number
    /// that failed.
    fn simulate_cdr<B: NextYear>(
        &self,
        dims: Vec<String>,
        components: Vec<Vec<KeyValue>>,
        runs: &[Run<'_, B>],
        shared: Option<Shared>,
        observer: Option<&dyn RunObserver>,
        provenance: Provenance,
    ) -> Result<PredictiveDistribution> {
        let failures = Mutex::new(Failures::default());
        let cdr = PredictiveDistribution::simulate_observed(
            true,
            dims,
            components,
            self.n_sims,
            self.seed,
            provenance,
            observer,
            |rng, row| {
                let picks = shared.map(|s| s.picks(rng));
                let mut start = 0;
                for run in runs {
                    let end = start + run.n_origins();
                    if let Err(e) = run.run(rng, &mut row[start..end], picks.as_deref()) {
                        // Keep the draws finite; the failure is reported.
                        row.fill(0.0);
                        let e = match &run.label {
                            Some(label) => Error::InSegment {
                                label: label.clone(),
                                source: Box::new(e),
                            },
                            None => e,
                        };
                        failures
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner())
                            .record(e);
                        return;
                    }
                    start = end;
                }
            },
        )?;
        let failures = failures
            .into_inner()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        match failures.first {
            Some((_, source)) => Err(Error::OneYear {
                failed: failures.count,
                n_sims: self.n_sims,
                source: Box::new(source),
            }),
            None => Ok(cdr),
        }
    }
}

impl OdpBootstrap {
    /// The one-year view of `column` of a single-segment cumulative
    /// triangle: the claims development result of `method` over the twelve
    /// months after the valuation, at any development grain, by
    /// re-reserving on the ODP bootstrap; see the [module
    /// documentation](crate::one_year_bootstrap). Every origin must be
    /// observed from the first age to its latest (it may stop short of the
    /// latest diagonal), and an expected-loss method's exposure column must
    /// have a positive value for every origin. With a
    /// [`tail`](Self::tail), or with none and a pattern of its own that
    /// implies one, the method's tail must be the same (its own, or the one
    /// its pattern implies), or the call returns [`Error::NotSupported`]; a
    /// pattern taken from the method is read as the method reads it
    /// ([`OneYearPattern::Method`](crate::OneYearPattern::Method)). A
    /// simulation whose pseudo factors
    /// the tail cannot be refitted on fails like a failed refit, counted in
    /// [`Error::OneYear`].
    pub fn one_year(
        &self,
        triangle: &Triangle,
        column: &str,
        method: &OneYearMethod,
    ) -> Result<OneYearFit> {
        self.one_year_observed(triangle, column, method, None)
    }

    /// [`Self::one_year`] with progress in blocks of up to 256 simulations.
    pub fn one_year_observed(
        &self,
        triangle: &Triangle,
        column: &str,
        method: &OneYearMethod,
        observer: Option<&dyn RunObserver>,
    ) -> Result<OneYearFit> {
        self.one_year_by_age_observed(triangle, column, method, &[], observer)
    }

    /// The one-year view with the same age overrides on the
    /// bootstrap, opening estimate and every subsequent refit. Unlisted
    /// ages retain each model's own settings.
    pub fn one_year_by_age(
        &self,
        triangle: &Triangle,
        column: &str,
        method: &OneYearMethod,
        by_age: &[(crate::Lag, crate::AgeEstimator)],
    ) -> Result<OneYearFit> {
        self.one_year_by_age_observed(triangle, column, method, by_age, None)
    }

    /// [`Self::one_year_by_age`] with progress reporting and cancellation.
    pub fn one_year_by_age_observed(
        &self,
        triangle: &Triangle,
        column: &str,
        method: &OneYearMethod,
        by_age: &[(crate::Lag, crate::AgeEstimator)],
        observer: Option<&dyn RunObserver>,
    ) -> Result<OneYearFit> {
        let (boot, level_free) = self.for_method(method)?;
        boot.sims(by_age).one_year(
            triangle,
            column,
            method,
            |s| boot.one_year_model(s, level_free, by_age),
            observer,
            |hasher| boot.one_year_provenance(column, method, hasher),
        )
    }

    /// Simulate the annual and cumulative claims development result by
    /// origin for `years` successive twelve-month periods. The first year
    /// exactly reproduces [`Self::one_year`] for the same inputs. See
    /// [`crate::MultiYearFit`] for the sign, alignment and exposure rules.
    pub fn multi_year(
        &self,
        triangle: &Triangle,
        column: &str,
        method: &OneYearMethod,
        years: usize,
    ) -> Result<crate::MultiYearFit> {
        self.multi_year_observed(triangle, column, method, years, None)
    }

    /// As [`Self::multi_year`], with progress and cancellation between
    /// blocks of 256 complete simulation paths.
    pub fn multi_year_observed(
        &self,
        triangle: &Triangle,
        column: &str,
        method: &OneYearMethod,
        years: usize,
        observer: Option<&dyn RunObserver>,
    ) -> Result<crate::MultiYearFit> {
        self.multi_year_by_age_observed(triangle, column, method, years, &[], observer)
    }

    /// The annual and cumulative views with the same age overrides on the
    /// bootstrap, opening estimate and every subsequent refit. Unlisted
    /// ages retain each model's own settings.
    pub fn multi_year_by_age(
        &self,
        triangle: &Triangle,
        column: &str,
        method: &OneYearMethod,
        years: usize,
        by_age: &[(crate::Lag, crate::AgeEstimator)],
    ) -> Result<crate::MultiYearFit> {
        self.multi_year_by_age_observed(triangle, column, method, years, by_age, None)
    }

    /// [`Self::multi_year_by_age`] with progress reporting and cancellation.
    pub fn multi_year_by_age_observed(
        &self,
        triangle: &Triangle,
        column: &str,
        method: &OneYearMethod,
        years: usize,
        by_age: &[(crate::Lag, crate::AgeEstimator)],
        observer: Option<&dyn RunObserver>,
    ) -> Result<crate::MultiYearFit> {
        let (boot, level_free) = self.for_method(method)?;
        boot.sims(by_age).multi_year(
            triangle,
            column,
            method,
            years,
            observer,
            |s| boot.one_year_model(s, level_free, by_age),
            |hasher| boot.one_year_provenance(column, method, hasher),
        )
    }

    /// The one-year view of `column` in every segment of a cumulative
    /// triangle, each bootstrapped with its own residuals and scale and
    /// refitted with its own exposure, into one joint distribution of the
    /// claims development result, the segments depending on each other as
    /// [`dependence`](Self::dependence) says; see [`OneYearFits`]. A failure
    /// names its segment.
    pub fn one_year_segments(
        &self,
        triangle: &Triangle,
        column: &str,
        method: &OneYearMethod,
    ) -> Result<OneYearFits> {
        self.one_year_segments_observed(triangle, column, method, None)
    }

    /// [`Self::one_year_segments`] with progress in blocks of up to 256 simulations.
    pub fn one_year_segments_observed(
        &self,
        triangle: &Triangle,
        column: &str,
        method: &OneYearMethod,
        observer: Option<&dyn RunObserver>,
    ) -> Result<OneYearFits> {
        self.one_year_segments_by_age_observed(triangle, column, method, &[], observer)
    }

    /// The one-year view of every segment with the same age overrides on the
    /// bootstrap, opening estimate and every subsequent refit. Unlisted
    /// ages retain each model's own settings.
    pub fn one_year_segments_by_age(
        &self,
        triangle: &Triangle,
        column: &str,
        method: &OneYearMethod,
        by_age: &[(crate::Lag, crate::AgeEstimator)],
    ) -> Result<OneYearFits> {
        self.one_year_segments_by_age_observed(triangle, column, method, by_age, None)
    }

    /// [`Self::one_year_segments_by_age`] with progress reporting and cancellation.
    pub fn one_year_segments_by_age_observed(
        &self,
        triangle: &Triangle,
        column: &str,
        method: &OneYearMethod,
        by_age: &[(crate::Lag, crate::AgeEstimator)],
        observer: Option<&dyn RunObserver>,
    ) -> Result<OneYearFits> {
        let (boot, level_free) = self.for_method(method)?;
        boot.sims(by_age).one_year_segments(
            triangle,
            column,
            method,
            &boot.dependence,
            |s| boot.one_year_model(s, level_free, by_age),
            observer,
            |hasher| boot.one_year_provenance(column, method, hasher),
        )
    }

    /// The bootstrap with the pattern it simulates the one-year view of
    /// `method` with ([`one_year_pattern`](Self::one_year_pattern)), and
    /// whether it reads that pattern without its level
    /// ([`inherits_level_free`]).
    fn for_method(&self, method: &OneYearMethod) -> Result<(Self, bool)> {
        // The year's simulation takes the method's exclusions unless the
        // bootstrap sets them, and then they must be the method's.
        let exclusions = self
            .exclusions()
            .for_method(&method.chain_ladder().development)?;
        let pattern = self
            .one_year_pattern
            .resolve(self.pattern.as_ref(), method.pattern())?;
        let level_free = inherits_level_free(self.pattern.as_ref(), &pattern, self.tail, method);
        Ok((
            Self {
                pattern,
                n_periods: exclusions.n_periods,
                drop_high: exclusions.drop_high,
                drop_low: exclusions.drop_low,
                exclude: exclusions.exclude,
                ..self.clone()
            },
            level_free,
        ))
    }

    /// [`Self::model_by_age`], with the pattern read without its level
    /// when `level_free`.
    fn one_year_model(
        &self,
        segment: &Segment,
        level_free: bool,
        by_age: &[(crate::Lag, crate::AgeEstimator)],
    ) -> Result<(OdpBootstrapSegment, OdpDraw)> {
        match (&self.pattern, level_free) {
            (Some(p), true) => Self {
                pattern: Some(p.without_level(&segment.ages)?),
                ..self.clone()
            }
            .model_by_age(segment, by_age),
            _ => self.model_by_age(segment, by_age),
        }
    }

    fn sims<'a>(&self, by_age: &'a [(crate::Lag, crate::AgeEstimator)]) -> Sims<'a> {
        Sims {
            by_age,
            bootstrap_average: crate::Average::Volume,
            n_sims: self.n_sims,
            seed: self.seed,
            tail: self.tail,
            pattern: self.pattern.clone(),
        }
    }

    #[cfg(test)]
    fn model(&self, segment: &Segment) -> Result<(OdpBootstrapSegment, OdpDraw)> {
        self.model_by_age(segment, &[])
    }

    /// The bootstrap of one segment with its tail and pattern, the
    /// residuals it resamples, the tail each simulation draws and the
    /// pattern it blends with.
    fn model_by_age(
        &self,
        segment: &Segment,
        by_age: &[(Lag, crate::AgeEstimator)],
    ) -> Result<(OdpBootstrapSegment, OdpDraw)> {
        let exclusions = self.exclusions();
        let development = exclusions.development(None);
        let averages = development.regression_averages(segment, by_age, "the ODP bootstrap")?;
        let (fit, pool) = prepare_with_estimators(
            segment,
            &segment.ages,
            self.tail,
            exclusions.development(self.pattern.as_ref()),
            by_age,
        )?;
        let default = crate::AgeEstimator::of(&development);
        let kept = if by_age.iter().any(|(_, e)| *e != default) {
            Some(development.kept_mask_by_age(segment, by_age)?)
        } else if exclusions.is_none() {
            None
        } else {
            Some(exclusions.kept(segment)?)
        };
        let tail = self.tail_draw(&fit.chain_ladder)?;
        let blend = Blend::of(&fit.chain_ladder.development);
        Ok((
            fit,
            OdpDraw {
                pool,
                averages,
                process: self.process,
                tail,
                blend,
                kept,
            },
        ))
    }

    fn one_year_provenance(
        &self,
        column: &str,
        method: &OneYearMethod,
        hasher: InputHasher,
    ) -> Provenance {
        let provenance = Provenance::new("odp_bootstrap_one_year")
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
        self.with_pattern(provenance)
            .param("column", column)
            .param("method", format!("{method:?}"))
            .version("prospicio-reserving", env!("CARGO_PKG_VERSION"))
            .input_hash(hasher.finish())
    }
}

/// The triangle's valuation and the one twelve months later, which the
/// refit at the end of the year trends to.
fn valuations(triangle: &Triangle) -> Result<(Month, Month)> {
    let opening = triangle.valuation();
    Ok((opening, opening.add_months(12)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::development::{Average, Development};
    use crate::triangle::tests::{RAA, genins, raa};
    use crate::triangle::{DevelopmentColumn, Long};
    use crate::{Grain, ProcessDistribution};
    use prospicio_prob::Distribution;

    /// A cumulative annual triangle from rows of `paid` values and one
    /// `premium` per origin, repeated at every observed age. Origins start in
    /// `first_year`.
    fn with_premium(first_year: i32, rows: &[&[f64]], premium: &[f64]) -> Triangle {
        let (mut origin, mut ages, mut paid, mut prem) = (vec![], vec![], vec![], vec![]);
        for (k, row) in rows.iter().enumerate() {
            for (d, &v) in row.iter().enumerate() {
                origin.push(Month::january(first_year + k as i32));
                ages.push(12 * (d as u32 + 1));
                paid.push(v);
                prem.push(premium[k]);
            }
        }
        Triangle::from_long(&Long {
            keys: &[],
            origin: &origin,
            development: DevelopmentColumn::Age(&ages),
            values: &[("paid", &paid), ("premium", &prem)],
            origin_grain: Grain::Year,
            development_grain: Grain::Year,
            cumulative: true,
        })
        .unwrap()
    }

    /// Four origins exactly on the pattern 1 : 2 : 3 : 3.75 (factors 2, 1.5
    /// and 1.25), every value exact in binary.
    fn exact() -> Triangle {
        with_premium(
            2020,
            &[
                &[4.0, 8.0, 12.0, 15.0],
                &[8.0, 16.0, 24.0],
                &[12.0, 24.0],
                &[16.0],
            ],
            &[20.0, 40.0, 50.0, 80.0],
        )
    }

    /// RAA with a premium of 20,000 per origin.
    fn raa_premium() -> Triangle {
        with_premium(1981, &RAA, &[20_000.0; 10])
    }

    fn boot(n_sims: usize, seed: u64) -> OdpBootstrap {
        OdpBootstrap {
            n_sims,
            seed,
            process: ProcessDistribution::Gamma,
            ..Default::default()
        }
    }

    fn chain_ladder() -> OneYearMethod {
        OneYearMethod::ChainLadder(ChainLadder::default())
    }

    /// Column `j` of a distribution's draws.
    fn column(cdr: &PredictiveDistribution, j: usize) -> Vec<f64> {
        let n = cdr.n_components();
        cdr.draw_matrix().chunks(n).map(|row| row[j]).collect()
    }

    #[test]
    fn exact_pattern_has_zero_scale_and_cdr() {
        let tailed = OneYearMethod::ChainLadder(ChainLadder {
            tail: 1.1.into(),
            ..Default::default()
        });
        for method in [chain_ladder(), tailed] {
            let fit = boot(200, 1).one_year(&exact(), "paid", &method).unwrap();
            assert_eq!(fit.bootstrap.scale, 0.0);
            assert!(
                fit.cdr.draw_matrix().iter().all(|&x| x == 0.0),
                "{method:?}"
            );
        }
    }

    #[test]
    fn exact_pattern_bornhuetter_ferguson_moves_by_hand() {
        // With no noise the next diagonal is `latest * f`, so the closing
        // BF ultimate is `latest * f + (1 - f / cdf) * a * E`, and
        // CDR = (f - 1) * (a * E / cdf - latest), the same in every
        // simulation. 2021 is at 36 months: f = 1.25, cdf = 1.25.
        let bf = BornhuetterFerguson {
            apriori: 0.5.into(),
            ..Default::default()
        };
        let method = OneYearMethod::BornhuetterFerguson(bf.clone(), "premium".into());
        let fit = boot(50, 2).one_year(&exact(), "paid", &method).unwrap();
        let (latest, cdf, f) = (
            [15.0, 24.0, 24.0, 16.0],
            [1.0, 1.25, 1.875, 3.75],
            [1.0, 1.25, 1.5, 2.0],
        );
        let exposure = [20.0, 40.0, 50.0, 80.0];
        for o in 0..4 {
            let want = (f[o] - 1.0) * (0.5 * exposure[o] / cdf[o] - latest[o]);
            for x in column(&fit.cdr, o) {
                assert!((x - want).abs() < 1e-9, "origin {o}: {x} vs {want}");
            }
        }
        let opening = bf.fit(&exact(), "paid", "premium").unwrap();
        assert_eq!(fit.opening_ultimate, opening.ultimate);
        assert_eq!(fit.opening_reserve, opening.reserves());
    }

    #[test]
    fn reproducible_by_seed_and_thread_count() {
        let tri = raa();
        let a = boot(300, 7)
            .one_year(&tri, "values", &chain_ladder())
            .unwrap();
        let b = boot(300, 7)
            .one_year(&tri, "values", &chain_ladder())
            .unwrap();
        assert_eq!(a.cdr.draw_matrix(), b.cdr.draw_matrix());
        let c = boot(300, 8)
            .one_year(&tri, "values", &chain_ladder())
            .unwrap();
        assert_ne!(a.cdr.draw_matrix(), c.cdr.draw_matrix());
        let one_thread = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| boot(300, 7).one_year(&tri, "values", &chain_ladder()))
            .unwrap();
        assert_eq!(a.cdr.draw_matrix(), one_thread.cdr.draw_matrix());
        assert_eq!(a.cdr.provenance().model, "odp_bootstrap_one_year");
    }

    #[test]
    fn chain_ladder_cdr_mean_is_near_zero() {
        // The CDR is centred on zero up to the bootstrap's factor bias (on
        // RAA about -8% of a standard deviation with 20,000 simulations).
        let fit = boot(4_000, 11)
            .one_year(&raa(), "values", &chain_ladder())
            .unwrap();
        let (mean, sd) = (fit.cdr.mean(), fit.cdr.std_dev());
        assert!(mean.abs() < 0.15 * sd, "mean {mean}, sd {sd}");
        let total_reserve: f64 = fit.opening_reserve.iter().sum();
        assert!((total_reserve - 52_135.228).abs() < 0.01);
    }

    #[test]
    fn an_origin_at_the_last_age_gets_no_new_cell() {
        // 1981 is at the last age: it gets no new cell, so with no tail or
        // a constant one its ultimate, and the CDR, do not move. 1982 gets
        // its last cell and does move.
        let constant_tail = OneYearMethod::ChainLadder(ChainLadder {
            tail: 1.05.into(),
            ..Default::default()
        });
        let bf = OneYearMethod::BornhuetterFerguson(
            BornhuetterFerguson {
                apriori: 0.8.into(),
                ..Default::default()
            },
            "premium".into(),
        );
        for method in [chain_ladder(), constant_tail, bf] {
            let fit = boot(200, 3)
                .one_year(&raa_premium(), "paid", &method)
                .unwrap();
            assert!(column(&fit.cdr, 0).iter().all(|&x| x == 0.0), "{method:?}");
            assert!(column(&fit.cdr, 1).iter().any(|&x| x != 0.0), "{method:?}");
        }
    }

    #[test]
    fn expected_loss_methods_open_on_their_own_ultimate() {
        let tri = raa_premium();
        let el = ExpectedLoss {
            apriori: 0.8.into(),
            ..Default::default()
        };
        let fit = boot(100, 4)
            .one_year(
                &tri,
                "paid",
                &OneYearMethod::ExpectedLoss(el, "premium".into()),
            )
            .unwrap();
        // The expected loss ratio ultimate ignores the losses: no CDR.
        assert_eq!(fit.opening_ultimate, vec![16_000.0; 10]);
        assert!(fit.cdr.draw_matrix().iter().all(|&x| x == 0.0));

        let bk = Benktander {
            apriori: 0.8.into(),
            n_iters: 2,
            ..Default::default()
        };
        let fit = boot(100, 4)
            .one_year(
                &tri,
                "paid",
                &OneYearMethod::Benktander(bk.clone(), "premium".into()),
            )
            .unwrap();
        assert_eq!(
            fit.opening_ultimate,
            bk.fit(&tri, "paid", "premium").unwrap().ultimate
        );
        assert!(fit.cdr.std_dev() > 0.0);

        let cc = CapeCod {
            trend: 0.03,
            decay: 0.8,
            ..Default::default()
        };
        let fit = boot(100, 4)
            .one_year(
                &tri,
                "paid",
                &OneYearMethod::CapeCod(cc.clone(), "premium".into()),
            )
            .unwrap();
        assert_eq!(
            fit.opening_ultimate,
            cc.fit(&tri, "paid", "premium")
                .unwrap()
                .expected_loss
                .ultimate
        );
        assert!(fit.cdr.std_dev() > 0.0);
    }

    #[test]
    fn errors() {
        let bf = |column: &str| {
            OneYearMethod::BornhuetterFerguson(BornhuetterFerguson::default(), column.into())
        };
        let b = boot(10, 0);
        assert_eq!(
            b.one_year(&raa(), "values", &bf("premium")).unwrap_err(),
            Error::UnknownColumn("premium".into())
        );
        // 1990 has no premium.
        let mut premium = [20_000.0; 10];
        premium[9] = f64::NAN;
        let tri = with_premium(1981, &RAA, &premium);
        assert_eq!(
            b.one_year(&tri, "paid", &bf("premium")).unwrap_err(),
            Error::InvalidExposure {
                column: "premium".into(),
                origin: "1990".into()
            }
        );
        let none = boot(0, 0);
        assert_eq!(
            none.one_year(&raa(), "values", &chain_ladder())
                .unwrap_err(),
            Error::Bootstrap("n_sims must be positive")
        );
        assert!(matches!(
            none.one_year_segments(&raa(), "values", &chain_ladder()),
            Err(Error::Bootstrap(_))
        ));
    }

    #[test]
    fn a_failed_refit_is_counted_and_reported() {
        // The newest origin is at zero, so its next cell is zero too, and a
        // simple average gives that link an infinite weight in every
        // simulation's refit (but not in the opening fit, where the origin
        // has no link).
        let tri = with_premium(2020, &[&[4.0, 8.0, 12.0], &[8.0, 15.0], &[0.0]], &[1.0; 3]);
        let simple = OneYearMethod::ChainLadder(ChainLadder {
            development: Development {
                average: Average::Simple,
                ..Default::default()
            },
            ..Default::default()
        });
        let err = boot(20, 0).one_year(&tri, "paid", &simple).unwrap_err();
        assert_eq!(
            err,
            Error::OneYear {
                failed: 20,
                n_sims: 20,
                source: Box::new(Error::Factor {
                    age: 0,
                    reason: "a zero value gets an infinite weight"
                }),
            }
        );
        assert_eq!(
            err.to_string(),
            "one-year bootstrap: re-reserving failed in 20 of 20 simulations, for example: \
             factor from development index 0: a zero value gets an infinite weight"
        );
    }

    /// The cells of the coming year of `column`'s only segment, `tail` as
    /// in `YearCells::of`.
    fn year_cells_of(tri: &Triangle, column: &str, tail: bool) -> Vec<YearCells> {
        let segment = tri.segment(column).unwrap();
        let latest: Vec<usize> = (0..segment.n_origins)
            .map(|o| segment.latest(o).unwrap().0)
            .collect();
        YearCells::of(
            &segment,
            &latest,
            |o, d| tri.valuation_of(o + segment.origin_offset, d + segment.dev_offset),
            tail,
        )
    }

    /// The cells of the coming year of `column`'s only segment, as
    /// `(origin, latest, first, last)` positions, without a tail.
    fn year_of(tri: &Triangle, column: &str) -> Vec<(usize, usize, usize, usize)> {
        year_cells_of(tri, column, false)
            .iter()
            .map(|y| {
                assert!(!y.tail);
                (y.origin, y.latest, y.first, y.last)
            })
            .collect()
    }

    /// Annual origins from `first_year` with cumulative `rows` at annual
    /// ages, split into a quarterly development grain: each year's
    /// increment in four equal quarters, so the value at 12 k months is
    /// unchanged. `premium` per origin as in `with_premium`.
    fn quarterly(first_year: i32, rows: &[&[f64]], premium: &[f64]) -> Triangle {
        let (mut origin, mut ages, mut paid, mut prem) = (vec![], vec![], vec![], vec![]);
        for (k, row) in rows.iter().enumerate() {
            let mut previous = 0.0;
            for (d, &v) in row.iter().enumerate() {
                for q in 1..=4 {
                    origin.push(Month::january(first_year + k as i32));
                    ages.push(12 * d as u32 + 3 * q);
                    paid.push(previous + (v - previous) * f64::from(q) / 4.0);
                    prem.push(premium[k]);
                }
                previous = v;
            }
        }
        Triangle::from_long(&Long {
            keys: &[],
            origin: &origin,
            development: DevelopmentColumn::Age(&ages),
            values: &[("paid", &paid), ("premium", &prem)],
            origin_grain: Grain::Year,
            development_grain: Grain::Quarter,
            cumulative: true,
        })
        .unwrap()
    }

    /// `exact()` with 2021 stopping at 24 months, a year short of the
    /// latest diagonal (December 2023).
    fn lagging() -> Triangle {
        with_premium(
            2020,
            &[
                &[4.0, 8.0, 12.0, 15.0],
                &[8.0, 16.0],
                &[12.0, 24.0],
                &[16.0],
            ],
            &[20.0, 40.0, 50.0, 80.0],
        )
    }

    #[test]
    fn the_coming_year_is_the_cells_valued_in_the_next_twelve_months() {
        // Annual: the next diagonal, one cell per origin short of the last
        // age.
        let annual: Vec<_> = (1..10).map(|o| (o, 9 - o, 10 - o, 10 - o)).collect();
        assert_eq!(year_of(&raa(), "values"), annual);

        // Quarterly development of annual origins: four cells, from the
        // quarter after the latest to the one twelve months on (ages are
        // positions times 3 months, plus 3).
        let split = quarterly(
            2020,
            &[
                &[4.0, 8.0, 12.0, 15.0],
                &[8.0, 16.0, 24.0],
                &[12.0, 24.0],
                &[16.0],
            ],
            &[1.0; 4],
        );
        assert_eq!(
            year_of(&split, "paid"),
            [(1, 11, 12, 15), (2, 7, 8, 11), (3, 3, 4, 7)]
        );

        // Quarterly origins: fewer cells for those that reach the last age
        // (12 months) within the year. Valuation December 2022.
        let origin: Vec<Month> = [1, 1, 1, 1, 4, 4, 4, 7, 7, 10]
            .iter()
            .map(|&m| Month::new(2022, m).unwrap())
            .collect();
        let by_quarter = Triangle::from_long(&Long {
            keys: &[],
            origin: &origin,
            development: DevelopmentColumn::Age(&[3, 6, 9, 12, 3, 6, 9, 3, 6, 3]),
            values: &[("paid", &[1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 1.0, 2.0, 1.0])],
            origin_grain: Grain::Quarter,
            development_grain: Grain::Quarter,
            cumulative: true,
        })
        .unwrap();
        assert_eq!(
            year_of(&by_quarter, "paid"),
            [(1, 2, 3, 3), (2, 1, 2, 3), (3, 0, 1, 3)]
        );

        // A lagging origin develops from its own latest cell: 2021, at 24
        // months (December 2022), steps through 36 (December 2023, the
        // valuation) to 48, the only cell in the coming year.
        assert_eq!(
            year_of(&lagging(), "paid"),
            [(1, 1, 3, 3), (2, 1, 2, 2), (3, 0, 1, 1)]
        );
        // Quarterly, 2021 stopping a quarter short (33 months, September
        // 2023): 36 is a step, 39 to 48 are the year's four cells.
        let short = quarterly(
            2020,
            &[
                &[4.0, 8.0, 12.0, 15.0],
                &[8.0, 16.0, 24.0],
                &[12.0, 24.0],
                &[16.0],
            ],
            &[1.0; 4],
        );
        let segment = short.segment("paid").unwrap();
        let cells: Vec<(usize, usize, f64)> = (0..segment.n_origins)
            .flat_map(|o| (0..segment.n_dev).map(move |d| (o, d)))
            .filter(|&(o, d)| o != 1 || d < 11)
            .filter_map(|(o, d)| Some((o, d, segment.get(o, d)?)))
            .collect();
        let origin: Vec<Month> = cells
            .iter()
            .map(|&(o, _, _)| Month::january(2020 + o as i32))
            .collect();
        let ages: Vec<u32> = cells.iter().map(|&(_, d, _)| 3 * d as u32 + 3).collect();
        let values: Vec<f64> = cells.iter().map(|c| c.2).collect();
        let short = Triangle::from_long(&Long {
            keys: &[],
            origin: &origin,
            development: DevelopmentColumn::Age(&ages),
            values: &[("paid", &values)],
            origin_grain: Grain::Year,
            development_grain: Grain::Quarter,
            cumulative: true,
        })
        .unwrap();
        assert_eq!(
            year_of(&short, "paid"),
            [(1, 10, 12, 15), (2, 7, 8, 11), (3, 3, 4, 7)]
        );
    }

    #[test]
    fn a_lagging_origin_moves_by_hand() {
        // On the exact pattern the year's cells are `latest` times the
        // factors, so as in `exact_pattern_bornhuetter_ferguson_moves_by_hand`
        // CDR = (F - 1) * (a * E / cdf - latest), with F now the growth over
        // the year: for 2021, lagging at 24 months, its two factors to 48
        // (F = cdf = 1.875), not the one to 36 alone.
        let bf = BornhuetterFerguson {
            apriori: 0.5.into(),
            ..Default::default()
        };
        let method = OneYearMethod::BornhuetterFerguson(bf, "premium".into());
        let fit = boot(50, 2).one_year(&lagging(), "paid", &method).unwrap();
        assert_eq!(fit.bootstrap.scale, 0.0);
        let (latest, cdf, growth) = (
            [15.0, 16.0, 24.0, 16.0],
            [1.0, 1.875, 1.875, 3.75],
            [1.0, 1.875, 1.5, 2.0],
        );
        let exposure = [20.0, 40.0, 50.0, 80.0];
        for o in 0..4 {
            let want = (growth[o] - 1.0) * (0.5 * exposure[o] / cdf[o] - latest[o]);
            for x in column(&fit.cdr, o) {
                assert!((x - want).abs() < 1e-9, "origin {o}: {x} vs {want}");
            }
        }
        // 2021's CDR is -14 + 20 * (1 - 1 / 1.875).
        assert!((column(&fit.cdr, 1)[0] + 14.0 - 20.0 * (1.0 - 1.0 / 1.875)).abs() < 1e-9);

        // On RAA, 1985 cut back a year to 60 months reveals two years of
        // development in the coming one: a wider CDR than on the full
        // triangle, for both process models (measured 1.98 times for the
        // ODP, 1.38 for Mack's, at these seeds).
        let cut: Vec<&[f64]> = RAA
            .iter()
            .enumerate()
            .map(|(k, row)| if k == 4 { &row[..5] } else { *row })
            .collect();
        let cut = with_premium(1981, &cut, &[1.0; 10]);
        let full = raa_premium();
        let sd = |tri: &Triangle, mack: bool| {
            let cdr = if mack {
                crate::MackBootstrap {
                    n_sims: 2_000,
                    seed: 4,
                    ..Default::default()
                }
                .one_year(tri, "paid", &chain_ladder())
                .unwrap()
                .cdr
            } else {
                boot(2_000, 4)
                    .one_year(tri, "paid", &chain_ladder())
                    .unwrap()
                    .cdr
            };
            let x = column(&cdr, 4);
            let m = x.iter().sum::<f64>() / x.len() as f64;
            (x.iter().map(|v| (v - m).powi(2)).sum::<f64>() / x.len() as f64).sqrt()
        };
        for mack in [false, true] {
            let (lag, on) = (sd(&cut, mack), sd(&full, mack));
            assert!(
                lag > 1.2 * on,
                "mack {mack}: lagging {lag}, on the diagonal {on}"
            );
        }
    }

    #[test]
    fn a_lagging_origin_appends_only_the_year() {
        // RAA with 1985 cut back to 60 months (December 1989, a year short
        // of the valuation): its step to 72 months, valued December 1990,
        // is drawn but not appended, so its only cell is 84 months
        // (position 6). Every other origin appends its next diagonal cell.
        let cut: Vec<&[f64]> = RAA
            .iter()
            .enumerate()
            .map(|(k, row)| if k == 4 { &row[..5] } else { *row })
            .collect();
        let tri = with_premium(1981, &cut, &[1.0; 10]);
        let segment = tri.segment("paid").unwrap();
        let year = year_cells_of(&tri, "paid", false);
        let want: Vec<(usize, usize)> = (1..10)
            .map(|o| (o, if o == 4 { 6 } else { 10 - o }))
            .collect();
        let positions = |cells: Vec<(usize, usize, f64)>| -> Vec<(usize, usize)> {
            cells.iter().map(|&(o, d, _)| (o, d)).collect()
        };
        let (odp, draw) = boot(1, 0).model(&segment).unwrap();
        let mut rng = StreamRng::new(0, 0);
        let cells = odp.year_cells(&draw, &segment, &year, None, &mut rng);
        assert_eq!(positions(cells.unwrap().cells), want, "ODP");
        let (mack, draw) = crate::MackBootstrap::default().model(&segment).unwrap();
        let cells = mack.year_cells(&draw, &segment, &year, None, &mut rng);
        assert_eq!(positions(cells.unwrap().cells), want, "Mack");
    }

    #[test]
    fn quarterly_exact_pattern_has_zero_cdr() {
        // `exact()` split into quarters is still exactly on a pattern (every
        // origin a multiple of the first), so four quarterly cells a year
        // move nothing.
        let split = quarterly(
            2020,
            &[
                &[4.0, 8.0, 12.0, 15.0],
                &[8.0, 16.0, 24.0],
                &[12.0, 24.0],
                &[16.0],
            ],
            &[20.0, 40.0, 50.0, 80.0],
        );
        let tailed = OneYearMethod::ChainLadder(ChainLadder {
            tail: 1.1.into(),
            ..Default::default()
        });
        for method in [chain_ladder(), tailed] {
            let fit = boot(200, 1).one_year(&split, "paid", &method).unwrap();
            assert_eq!(fit.bootstrap.scale, 0.0);
            assert!(
                fit.cdr.draw_matrix().iter().all(|&x| x == 0.0),
                "{method:?}"
            );
            // The opening reserve is the annual triangle's: the quarterly
            // volume-weighted factors of a year telescope to the annual one.
            let annual = boot(1, 1).one_year(&exact(), "paid", &method).unwrap();
            for (q, a) in fit.opening_reserve.iter().zip(&annual.opening_reserve) {
                assert!((q - a).abs() < 1e-9, "{q} vs {a}");
            }
        }
    }

    #[test]
    fn quarterly_mack_gamma_survives_a_draw_near_zero() {
        // RAA split into quarters chains four Gamma draws a year, each from
        // the one before. With seed 3 one of them comes out near 1e-200, and
        // the next draw's shape `m^2 / variance` underflowed to zero and
        // panicked (3 of seeds 0-9 did, the annual RAA none).
        let split = quarterly(1981, &RAA, &[1.0; 10]);
        for process in [crate::MackProcess::Gamma, crate::MackProcess::Lognormal] {
            let fit = crate::MackBootstrap {
                n_sims: 2_000,
                seed: 3,
                process,
                ..Default::default()
            }
            .one_year(&split, "paid", &chain_ladder())
            .unwrap();
            assert!(fit.cdr.draw_matrix().iter().all(|x| x.is_finite()));
        }
    }

    #[test]
    fn zero_sigma_links_give_mack_no_residuals() {
        // A split's first-year quarterly link ratios are 2, 3/2 and 4/3 for
        // every origin, so those three sigmas are zero and their residuals
        // 0 / 0. Left out, the pool keeps the annual one's mean square of 1
        // (each volume-weighted factor's squared residuals sum to its
        // number of link ratios); as zeros it was 0.854 (176 of 206).
        let split = quarterly(1981, &RAA, &[1.0; 10]);
        let fit = crate::MackBootstrap {
            n_sims: 1,
            ..Default::default()
        }
        .one_year(&split, "paid", &chain_ladder())
        .unwrap();
        let sigma = &fit.bootstrap.mack.chain_ladder.development.sigma;
        assert!(sigma[..3].iter().all(|&s| s == 0.0), "{sigma:?}");
        assert!(sigma[3..].iter().all(|&s| s > 0.0), "{sigma:?}");
        let nd = 40;
        let r = &fit.bootstrap.residuals;
        assert!((0..10).all(|o| (0..3).all(|k| r[o * nd + k].is_nan())));
        let pool: Vec<f64> = r.iter().copied().filter(|x| !x.is_nan()).collect();
        assert_eq!(pool.len(), 176);
        let mean_square = pool.iter().map(|x| x * x).sum::<f64>() / pool.len() as f64;
        assert!((mean_square - 1.0).abs() < 1e-12, "{mean_square}");
    }

    #[test]
    fn quarterly_exact_pattern_has_zero_mack_cdr() {
        // Mack's model on an exact pattern has every sigma zero, so no
        // parameter or process error, at either grain. (A fifth origin
        // gives the last factor two link ratios: a lone one's sigma cannot
        // be interpolated from sigmas that are all zero.)
        let rows: [&[f64]; 5] = [
            &[4.0, 8.0, 12.0, 15.0],
            &[8.0, 16.0, 24.0, 30.0],
            &[12.0, 24.0, 36.0],
            &[16.0, 32.0],
            &[20.0],
        ];
        let split = quarterly(2019, &rows, &[1.0; 5]);
        let annual = with_premium(2019, &rows, &[1.0; 5]);
        for tri in [annual, split] {
            let fit = crate::MackBootstrap {
                n_sims: 50,
                ..Default::default()
            }
            .one_year(&tri, "paid", &chain_ladder())
            .unwrap();
            let sigma = &fit.bootstrap.mack.chain_ladder.development.sigma;
            assert!(sigma.iter().all(|&s| s == 0.0), "{sigma:?}");
            assert!(fit.cdr.draw_matrix().iter().all(|&x| x == 0.0));
        }
    }

    #[test]
    fn segments_may_end_on_different_diagonals() {
        // Home's latest diagonal is a year before Auto's, and each
        // simulates the twelve months after its own.
        let origin = [
            2020, 2020, 2020, 2021, 2021, 2022, 2019, 2019, 2019, 2020, 2020, 2021,
        ]
        .map(Month::january);
        let ages = [12, 24, 36, 12, 24, 12];
        let paid = [100.0, 150.0, 165.0, 110.0, 170.0, 120.0];
        let staggered = Triangle::from_long(&Long {
            keys: &[("lob", &[["Auto"; 6], ["Home"; 6]].concat())],
            origin: &origin,
            development: DevelopmentColumn::Age(&[ages, ages].concat()),
            values: &[("paid", &[paid, paid].concat())],
            origin_grain: Grain::Year,
            development_grain: Grain::Year,
            cumulative: true,
        })
        .unwrap();
        let fits = boot(10, 0)
            .one_year_segments(&staggered, "paid", &chain_ladder())
            .unwrap();
        assert_eq!(fits.cdr.n_components(), 6);
    }

    #[test]
    fn one_cell_left_is_the_lifetime_run_off() {
        // 1982 has one cell left: its one-year CDR is the opening reserve
        // less that cell's increment, which is drawn as the lifetime
        // bootstrap draws 1982's reserve. The standard deviations agree
        // within Monte Carlo error (sd * sqrt((kurtosis - 1) / (4 n))).
        let n = 20_000;
        let one = boot(n, 21)
            .one_year(&raa(), "values", &chain_ladder())
            .unwrap();
        let lifetime = boot(n, 22).fit(&raa(), "values").unwrap();
        let sd = |x: &[f64]| {
            let m = x.iter().sum::<f64>() / x.len() as f64;
            (x.iter().map(|v| (v - m).powi(2)).sum::<f64>() / x.len() as f64).sqrt()
        };
        let (a, b) = (sd(&column(&one.cdr, 1)), sd(&column(&lifetime.reserves, 1)));
        // Five standard errors of each, with a kurtosis of about 4.
        let tol = 5.0 * (a + b) * (3.0 / (4.0 * n as f64)).sqrt();
        assert!((a - b).abs() < tol, "one-year {a}, lifetime {b}");
    }

    /// England, Verrall and Wüthrich (2019), Appendix 1, steps 6 and 7(a) to
    /// (d): Mack's model bootstrapped from the scaled bias-adjusted residuals
    /// of the link ratios, with a Gamma next cumulative value of mean
    /// `f* C` and variance `sigma^2 C` from the observed latest `C`, fed
    /// through the same re-reserving as the ODP bootstrap. Their Section 4
    /// shows that this reproduces Merz–Wüthrich's one-year standard error
    /// on Taylor–Ashe (GenIns), which `MackFit::claims_development_result`
    /// equals R ChainLadder's `CDR(1)S.E.` for
    /// (`validation/tests/reserving_cdr.rs`). So this checks the
    /// re-reserving, independently of the ODP's process model, within five
    /// Monte Carlo standard errors. (On RAA the first pseudo factor's
    /// standard deviation is a third of the factor, so a Gamma mean can be
    /// negative.)
    #[test]
    fn mack_bootstrap_rereserving_reproduces_merz_wuthrich() {
        let tri = genins();
        let mack = crate::Mack::default().fit(&tri, "values").unwrap();
        let mw = mack.claims_development_result().unwrap();
        let (f, sigma) = (
            &mack.chain_ladder.development.ldf,
            &mack.chain_ladder.development.sigma,
        );

        let segment = tri.segment("values").unwrap();
        let (no, nd) = (segment.n_origins, segment.n_dev);
        let method = chain_ladder();
        let (opening, closing) = valuations(&tri).unwrap();
        let odp = boot(1, 0);
        let prepared = Prepared::new(
            &tri,
            &segment,
            None,
            &method,
            opening,
            &odp.sims(&[]),
            &|s| odp.model(s),
        )
        .unwrap();
        let run = Run {
            prepared: &prepared,
            method: &method,
            closing,
            label: None,
        };

        // The link pairs (C_k, C_k+1) behind each factor, and the scaled
        // bias-adjusted residuals sqrt(n / (n - 1)) sqrt(C) (F - f) / sigma
        // of the factors estimated from two or more.
        let pairs: Vec<Vec<f64>> = (0..nd - 1)
            .map(|k| {
                (0..no)
                    .filter_map(|o| segment.get(o, k + 1).and(segment.get(o, k)))
                    .collect()
            })
            .collect();
        let mut pool = Vec::new();
        for k in 0..nd - 1 {
            let n = pairs[k].len() as f64;
            if n < 2.0 {
                continue;
            }
            for o in (0..no).filter(|&o| segment.get(o, k + 1).is_some()) {
                let (c, c1) = (segment.get(o, k).unwrap(), segment.get(o, k + 1).unwrap());
                pool.push((n / (n - 1.0)).sqrt() * c.sqrt() * (c1 / c - f[k]) / sigma[k]);
            }
        }
        let cl = &prepared.fit.bootstrap.chain_ladder;

        let n_sims = 20_000;
        let draws = PredictiveDistribution::simulate(
            vec!["origin".into()],
            segment.origins.iter().map(|&p| vec![p.into()]).collect(),
            n_sims,
            31,
            Provenance::new("mack_bootstrap_one_year"),
            |rng, row| {
                // Pseudo-ratios f + r sigma / sqrt(C) and their volume-weighted
                // averages.
                let factors: Vec<f64> = (0..nd - 1)
                    .map(|k| {
                        let (num, den) = pairs[k].iter().fold((0.0, 0.0), |(num, den), &c| {
                            let r = pool[((rng.next_open01() * pool.len() as f64) as usize)
                                .min(pool.len() - 1)];
                            (num + c * (f[k] + r * sigma[k] / c.sqrt()), den + c)
                        });
                        num / den
                    })
                    .collect();
                let next = cl
                    .latest_position
                    .iter()
                    .zip(&cl.latest)
                    .enumerate()
                    .filter(|&(_, (&d, _))| d + 1 < nd)
                    .map(|(o, (&d, &c))| {
                        let (mean, variance) = (factors[d] * c, sigma[d].powi(2) * c);
                        let gamma =
                            prospicio_prob::Gamma::new(mean * mean / variance, variance / mean)
                                .unwrap();
                        (o, d + 1, gamma.sample_one(rng))
                    })
                    .collect();
                let next = NextCells {
                    cells: next,
                    closed: vec![],
                };
                run.rereserve(&next, row).unwrap();
            },
        )
        .unwrap();

        let sd_and_error = |x: &[f64]| {
            let n = x.len() as f64;
            let m = x.iter().sum::<f64>() / n;
            let m2 = x.iter().map(|v| (v - m).powi(2)).sum::<f64>() / n;
            let m4 = x.iter().map(|v| (v - m).powi(4)).sum::<f64>() / n;
            let sd = m2.sqrt();
            (sd, sd * ((m4 / (m2 * m2) - 1.0) / (4.0 * n)).sqrt())
        };
        let mut checks: Vec<(String, Vec<f64>, f64)> = (1..no)
            .map(|o| {
                (
                    segment.origins[o].to_string(),
                    column(&draws, o),
                    mw.one_year_standard_error[o],
                )
            })
            .collect();
        let total = draws
            .draw_matrix()
            .chunks(no)
            .map(|r| r.iter().sum())
            .collect();
        checks.push(("total".into(), total, mw.total_one_year_standard_error));
        for (origin, x, want) in checks {
            let (sd, error) = sd_and_error(&x);
            assert!(
                (sd - want).abs() < 5.0 * error,
                "{origin}: {sd} against Merz-Wuthrich {want} (5 SE {})",
                5.0 * error
            );
        }

        // `MackBootstrap` with uncentred residuals (EVW's Appendix 1 as
        // written) is this harness: the same draws, bit for bit. Simulation
        // `i` uses stream `i`, so its first few hundred are the harness's
        // first few hundred. The default centres the pool, so it draws
        // other pseudo factors from the same random numbers.
        let few = 300;
        let built = |centre_residuals| {
            crate::MackBootstrap {
                n_sims: few,
                seed: 31,
                centre_residuals,
                ..Default::default()
            }
            .one_year(&tri, "values", &method)
            .unwrap()
        };
        let uncentred = built(false);
        assert_eq!(
            uncentred.cdr.draw_matrix(),
            &draws.draw_matrix()[..few * no]
        );
        assert_eq!(uncentred.cdr.provenance().model, "mack_bootstrap_one_year");
        assert_ne!(
            built(true).cdr.draw_matrix(),
            &draws.draw_matrix()[..few * no]
        );
    }

    #[test]
    fn segments_share_one_joint_distribution() {
        let origin = [2020, 2020, 2020, 2021, 2021, 2022].map(Month::january);
        let ages = [12, 24, 36, 12, 24, 12];
        let paid = [100.0, 150.0, 165.0, 110.0, 170.0, 120.0];
        let tri = Triangle::from_long(&Long {
            keys: &[("lob", &[["Auto"; 6], ["Home"; 6]].concat())],
            origin: &[origin, origin].concat(),
            development: DevelopmentColumn::Age(&[ages, ages].concat()),
            values: &[("paid", &[paid, paid.map(|v| v * 3.0)].concat())],
            origin_grain: Grain::Year,
            development_grain: Grain::Year,
            cumulative: true,
        })
        .unwrap();
        let fits = boot(400, 5)
            .one_year_segments(&tri, "paid", &chain_ladder())
            .unwrap();
        assert_eq!(fits.cdr.dims(), ["lob", "origin"]);
        assert_eq!(fits.cdr.n_components(), 6);
        let long = fits.to_long();
        let names: Vec<&str> = long.values.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(
            names,
            [
                "latest",
                "opening_ultimate",
                "opening_reserve",
                "cdr_mean",
                "cdr_std_dev"
            ]
        );
        assert_eq!(long.column("opening_reserve").unwrap()[0], 0.0);
        assert_eq!(long.column("cdr_std_dev").unwrap()[0], 0.0);
        let totals = fits.totals();
        assert_eq!(totals.column("scale").unwrap().len(), 2);
        // Home is Auto scaled by 3: its scale is three times Auto's.
        let scale = totals.column("scale").unwrap();
        assert!((scale[1] / scale[0] - 3.0).abs() < 1e-9);
        let home = fits.segment(&[("lob", "Home")]).unwrap();
        assert_eq!(home.cdr.n_components(), 3);
        assert_eq!(home.cdr.dims(), ["lob", "origin"]);
        assert_eq!(
            home.totals().column("cdr_std_dev").unwrap()[0],
            totals.column("cdr_std_dev").unwrap()[1]
        );
    }

    /// The chain ladder with this tail, as a one-year method.
    fn with_tail(tail: Tail) -> OneYearMethod {
        OneYearMethod::ChainLadder(ChainLadder {
            tail,
            ..Default::default()
        })
    }

    /// The ODP bootstrap with this tail.
    fn tailed(n_sims: usize, seed: u64, process: ProcessDistribution, tail: Tail) -> OdpBootstrap {
        OdpBootstrap {
            tail,
            process,
            ..boot(n_sims, seed)
        }
    }

    #[test]
    fn the_tail_step_is_one_period_past_the_last_age() {
        // Annual: only the origin already at the last age takes the tail
        // step (valued twelve months on), with no cell of its own.
        let year = year_cells_of(&raa(), "values", true);
        assert_eq!(
            (year[0].origin, year[0].latest, year[0].first, year[0].last),
            (0, 9, 10, 9)
        );
        assert!(year[0].tail);
        assert!(year[1..].iter().all(|y| !y.tail));
        assert_eq!(
            year[1..]
                .iter()
                .map(|y| (y.origin, y.latest, y.first, y.last))
                .collect::<Vec<_>>(),
            year_of(&raa(), "values")
        );

        // Quarterly development of annual origins: the oldest origin's step
        // is a quarter after its last age; the next one reaches the last
        // age only at the end of the year, so its step falls after it.
        let split = quarterly(
            2020,
            &[
                &[4.0, 8.0, 12.0, 15.0],
                &[8.0, 16.0, 24.0],
                &[12.0, 24.0],
                &[16.0],
            ],
            &[1.0; 4],
        );
        let year: Vec<_> = year_cells_of(&split, "paid", true)
            .iter()
            .map(|y| (y.origin, y.latest, y.first, y.last, y.tail))
            .collect();
        assert_eq!(
            year,
            [
                (0, 15, 16, 15, true),
                (1, 11, 12, 15, false),
                (2, 7, 8, 11, false),
                (3, 3, 4, 7, false)
            ]
        );

        // Quarterly origins (valuation December 2022, last age 12 months):
        // every origin reaches the last age within nine months, so each
        // takes the tail step, a quarter later, in the year.
        let by_quarter = by_quarter();
        let year: Vec<_> = year_cells_of(&by_quarter, "paid", true)
            .iter()
            .map(|y| (y.origin, y.latest, y.first, y.last, y.tail))
            .collect();
        assert_eq!(
            year,
            [
                (0, 3, 4, 3, true),
                (1, 2, 3, 3, true),
                (2, 1, 2, 3, true),
                (3, 0, 1, 3, true)
            ]
        );
    }

    /// Quarterly origins of 2022 on an exact pattern (1 : 2 : 3 : 4),
    /// valued December 2022.
    fn by_quarter() -> Triangle {
        let origin: Vec<Month> = [1, 1, 1, 1, 4, 4, 4, 7, 7, 10]
            .iter()
            .map(|&m| Month::new(2022, m).unwrap())
            .collect();
        Triangle::from_long(&Long {
            keys: &[],
            origin: &origin,
            development: DevelopmentColumn::Age(&[3, 6, 9, 12, 3, 6, 9, 3, 6, 3]),
            values: &[("paid", &[1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 1.0, 2.0, 1.0])],
            origin_grain: Grain::Quarter,
            development_grain: Grain::Quarter,
            cumulative: true,
        })
        .unwrap()
    }

    #[test]
    fn exact_pattern_with_a_bootstrap_tail_has_zero_cdr() {
        // With no noise every closed origin's simulated ultimate is its
        // opening one, tail included, and the open ones refit to it.
        for (tri, column) in [(exact(), "paid"), (by_quarter(), "paid")] {
            let fit = tailed(50, 1, ProcessDistribution::Gamma, 1.1.into())
                .one_year(&tri, column, &with_tail(1.1.into()))
                .unwrap();
            assert_eq!(fit.bootstrap.scale, 0.0);
            let scale = fit.opening_ultimate.iter().fold(0.0f64, |m, &u| m.max(u));
            assert!(
                fit.cdr
                    .draw_matrix()
                    .iter()
                    .all(|x| x.abs() < 1e-12 * scale),
                "{:?}",
                &fit.cdr.draw_matrix()[..4]
            );
        }
    }

    #[test]
    fn constant_tail_scales_the_open_origins() {
        // A fixed constant tail draws nothing before the cells, which come
        // before every tail step, so the open origins' cells are those
        // without a tail and their CDR the tail times its value without.
        let plain = boot(300, 6)
            .one_year(&raa(), "values", &chain_ladder())
            .unwrap();
        let fit = tailed(300, 6, ProcessDistribution::Gamma, 1.05.into())
            .one_year(&raa(), "values", &with_tail(1.05.into()))
            .unwrap();
        for j in 1..10 {
            let scale = fit.opening_ultimate[j];
            for (a, b) in column(&fit.cdr, j).iter().zip(column(&plain.cdr, j)) {
                assert!((a - 1.05 * b).abs() < 1e-9 * scale, "{j}: {a} vs {b}");
            }
        }
        assert!(column(&fit.cdr, 0).iter().any(|&x| x != 0.0));
        assert!(format!("{:?}", fit.cdr.provenance()).contains("tail_std_err"));
        assert!(!format!("{:?}", plain.cdr.provenance()).contains("tail_std_err"));
    }

    #[test]
    fn the_oldest_origin_takes_the_tail_increment() {
        // Parameter error alone: simulation i's oldest origin closes at its
        // observed value plus its pseudo value at the last age times the
        // tail less 1, the lifetime view's tail increment, with the pseudo
        // triangle drawn from stream i. A tail standard error draws the
        // factor from the lognormal right after the pseudo triangle.
        let segment = raa().segment("values").unwrap();
        for std_err in [None, Some(0.02)] {
            let b = OdpBootstrap {
                tail_std_err: std_err,
                ..tailed(50, 3, ProcessDistribution::None, 1.05.into())
            };
            let fit = b
                .one_year(&raa(), "values", &with_tail(1.05.into()))
                .unwrap();
            let (model, draw) = b.model(&segment).unwrap();
            let sim = Simulation {
                averages: &[],
                segment: &segment,
                latest: &model.chain_ladder.latest_position,
                fitted: &model.fitted,
                pool: &draw.pool,
                scale: model.scale,
                process: ProcessDistribution::None,
                tail: None,
                blend: None,
                kept: None,
            };
            let f = model.chain_ladder.tail.factor;
            let lognormal = prospicio_prob::Lognormal::from_mean_cv(f, 0.02 / f).unwrap();
            let c = model.chain_ladder.latest[0];
            for i in [0, 7, 49] {
                let mut rng = StreamRng::new(3, i);
                let (pseudo, _) = sim.resample(&mut rng, None).unwrap();
                let factor = match std_err {
                    None => f,
                    Some(_) => lognormal.sample_one(&mut rng),
                };
                let p = pseudo[9];
                let want = fit.opening_ultimate[0] - (c + (p * factor - p));
                assert_eq!(fit.cdr.row(i as usize).unwrap()[0], want, "{std_err:?} {i}");
            }
        }
    }

    #[test]
    fn the_oldest_origin_one_year_view_is_its_lifetime_view() {
        // Its remaining development, the tail step, falls in the year: the
        // standard deviations of its one-year CDR and lifetime reserve agree
        // within five Monte Carlo standard errors of the two runs.
        let n = 10_000;
        let sd_and_error = |x: &[f64]| {
            let n = x.len() as f64;
            let m = x.iter().sum::<f64>() / n;
            let m2 = x.iter().map(|v| (v - m).powi(2)).sum::<f64>() / n;
            let m4 = x.iter().map(|v| (v - m).powi(4)).sum::<f64>() / n;
            (
                m2.sqrt(),
                m2.sqrt() * ((m4 / (m2 * m2) - 1.0) / (4.0 * n)).sqrt(),
            )
        };
        let tail = Tail::from(1.05);
        let b = OdpBootstrap {
            tail_std_err: Some(0.01),
            ..tailed(n, 31, ProcessDistribution::Gamma, tail)
        };
        let one = b.one_year(&raa(), "values", &with_tail(tail)).unwrap();
        let lifetime = OdpBootstrap { seed: 32, ..b }
            .fit(&raa(), "values")
            .unwrap();
        let (a, ea) = sd_and_error(&column(&one.cdr, 0));
        let (l, el) = sd_and_error(&column(&lifetime.reserves, 0));
        assert!(
            (a - l).abs() < 5.0 * (ea * ea + el * el).sqrt(),
            "one-year {a}, lifetime {l}"
        );
    }

    #[test]
    fn an_estimated_tail_is_refitted_in_the_year() {
        // The log-linear tail refitted on the pseudo factors moves the
        // oldest origin; a lagging or quarterly triangle runs too.
        let fit = tailed(200, 4, ProcessDistribution::Gamma, Tail::LogLinear)
            .one_year(&raa(), "values", &with_tail(Tail::LogLinear))
            .unwrap();
        assert!(column(&fit.cdr, 0).iter().any(|&x| x != 0.0));
        assert!(fit.cdr.draw_matrix().iter().all(|x| x.is_finite()));
        let split = quarterly(1981, &RAA, &[1.0; 10]);
        let fit = tailed(50, 4, ProcessDistribution::Gamma, 1.05.into())
            .one_year(&split, "paid", &with_tail(1.05.into()))
            .unwrap();
        assert!(column(&fit.cdr, 0).iter().any(|&x| x != 0.0));
    }

    /// The chain ladder with these link ratio exclusions, as a one-year
    /// method.
    fn excluding(n_periods: Option<usize>, drop_high: usize, drop_low: usize) -> OneYearMethod {
        OneYearMethod::ChainLadder(ChainLadder {
            development: Development {
                n_periods,
                drop_high,
                drop_low,
                ..Default::default()
            },
            ..Default::default()
        })
    }

    /// The ODP bootstrap with these exclusions of its own.
    fn odp_excluding(
        n_sims: usize,
        seed: u64,
        n_periods: Option<usize>,
        drop_high: usize,
        drop_low: usize,
    ) -> OdpBootstrap {
        OdpBootstrap {
            n_periods,
            drop_high,
            drop_low,
            ..boot(n_sims, seed)
        }
    }

    /// Mean and standard deviation of `x` and the standard error of each,
    /// the deviation's from the sample kurtosis.
    fn moments(x: &[f64]) -> (f64, f64, f64, f64) {
        let n = x.len() as f64;
        let m = x.iter().sum::<f64>() / n;
        let m2 = x.iter().map(|v| (v - m).powi(2)).sum::<f64>() / n;
        let m4 = x.iter().map(|v| (v - m).powi(4)).sum::<f64>() / n;
        let sd = m2.sqrt();
        (
            m,
            sd,
            sd / n.sqrt(),
            sd * ((m4 / (m2 * m2) - 1.0) / (4.0 * n)).sqrt(),
        )
    }

    fn bits(x: &[f64]) -> Vec<u64> {
        x.iter().map(|v| v.to_bits()).collect()
    }

    /// RAA in two segments, the second twice the first.
    fn raa_segments() -> Triangle {
        let (mut origin, mut ages, mut paid, mut lob) = (vec![], vec![], vec![], vec![]);
        for (name, scale) in [("Auto", 1.0), ("Home", 2.0)] {
            for (k, row) in RAA.iter().enumerate() {
                for (d, &v) in row.iter().enumerate() {
                    origin.push(Month::january(1981 + k as i32));
                    ages.push(12 * (d as u32 + 1));
                    paid.push(v * scale);
                    lob.push(name);
                }
            }
        }
        Triangle::from_long(&Long {
            keys: &[("lob", &lob)],
            origin: &origin,
            development: DevelopmentColumn::Age(&ages),
            values: &[("paid", &paid)],
            origin_grain: Grain::Year,
            development_grain: Grain::Year,
            cumulative: true,
        })
        .unwrap()
    }

    #[test]
    fn exclusions_that_drop_nothing_leave_the_one_year_draws_alone() {
        // RAA has ten diagonals, so a window of fifty keeps every link ratio
        // in the opening fit and in the closing one, and so do drops of
        // nothing: the same draws, bit for bit, whether the bootstrap sets
        // the exclusions or takes the method's.
        let by_default = boot(300, 41)
            .one_year(&raa(), "values", &chain_ladder())
            .unwrap();
        let want = bits(by_default.cdr.draw_matrix());
        for (n, h, l) in [(Some(50), 0, 0), (None, 0, 0)] {
            let method = excluding(n, h, l);
            for own in [boot(300, 41), odp_excluding(300, 41, n, h, l)] {
                let fit = own.one_year(&raa(), "values", &method).unwrap();
                assert_eq!(bits(fit.cdr.draw_matrix()), want, "{n:?} {own:?}");
                assert_eq!(fit.opening_ultimate, by_default.opening_ultimate);
            }
        }
        // With segments too.
        let tri = raa_segments();
        let by_default = boot(200, 42)
            .one_year_segments(&tri, "paid", &chain_ladder())
            .unwrap();
        let fit = odp_excluding(200, 42, Some(50), 0, 0)
            .one_year_segments(&tri, "paid", &excluding(Some(50), 0, 0))
            .unwrap();
        assert_eq!(
            bits(fit.cdr.draw_matrix()),
            bits(by_default.cdr.draw_matrix())
        );
    }

    #[test]
    fn the_one_year_view_inherits_the_methods_exclusions() {
        // A bootstrap that sets none simulates, and re-reserves, with the
        // method's; setting the method's gives the same draws; and the
        // exclusions change the draws.
        let method = excluding(Some(3), 1, 0);
        let inherited = boot(300, 43).one_year(&raa(), "values", &method).unwrap();
        let own = odp_excluding(300, 43, Some(3), 1, 0)
            .one_year(&raa(), "values", &method)
            .unwrap();
        assert_eq!(
            bits(inherited.cdr.draw_matrix()),
            bits(own.cdr.draw_matrix())
        );
        let plain = boot(300, 43)
            .one_year(&raa(), "values", &chain_ladder())
            .unwrap();
        assert_ne!(
            bits(inherited.cdr.draw_matrix()),
            bits(plain.cdr.draw_matrix())
        );
        // The fit it simulates from is the exclusions' (the provenance
        // says so, and the scale is the one the lifetime view has).
        let lifetime = odp_excluding(10, 43, Some(3), 1, 0)
            .fit(&raa(), "values")
            .unwrap();
        assert_eq!(inherited.bootstrap.scale, lifetime.scale);
        let text = format!("{:?}", inherited.cdr.provenance());
        assert!(text.contains("n_periods") && text.contains("drop_high"));
    }

    #[test]
    fn one_cell_left_is_the_lifetime_run_off_under_the_exclusions() {
        // 1982's last link rests on 1981's alone, kept by every setting, so
        // its one-year CDR is the opening reserve less its one last
        // increment, drawn as the lifetime bootstrap draws 1982's reserve:
        // the standard deviations agree within Monte Carlo error.
        let n = 20_000;
        for (p, h, l) in [(Some(3), 0, 0), (None, 1, 1), (Some(5), 1, 0)] {
            let b = odp_excluding(n, 51, p, h, l);
            let one = b.one_year(&raa(), "values", &excluding(p, h, l)).unwrap();
            let lifetime = OdpBootstrap { seed: 52, ..b }
                .fit(&raa(), "values")
                .unwrap();
            let (_, a, _, ea) = moments(&column(&one.cdr, 1));
            let (_, c, _, ec) = moments(&column(&lifetime.reserves, 1));
            let tol = 5.0 * (ea * ea + ec * ec).sqrt();
            assert!(
                (a - c).abs() < tol,
                "{p:?} {h} {l}: one-year {a}, lifetime {c}, 5 SE {tol}"
            );
        }
    }

    #[test]
    #[ignore = "platform-specific pins (Windows x86_64); a local refactor guard, run with --ignored"]
    fn the_drops_are_pinned_by_seed() {
        // Regression: the claims development result of RAA under the chain
        // ladder with each age's highest and lowest link ratio dropped,
        // the ranking redone on the closing triangle.
        let method = excluding(None, 1, 1);
        let fit = boot(500, 61).one_year(&raa(), "values", &method).unwrap();
        let totals: Vec<f64> = fit
            .cdr
            .draw_matrix()
            .chunks(10)
            .map(|row| row.iter().sum())
            .collect();
        let (mean, sd, ..) = moments(&totals);
        for (got, want) in [(mean, 630.612251), (sd, 12683.828275)] {
            assert!(
                (got / want - 1.0).abs() < 1e-6,
                "mean {mean} and sd {sd} of the total, pinned at 630.612251 and 12683.828275"
            );
        }
    }

    #[test]
    fn exclusion_errors_in_the_one_year_view() {
        // The bootstrap's own exclusions must be the method's.
        for (own, method) in [
            (odp_excluding(10, 1, Some(3), 0, 0), chain_ladder()),
            (
                odp_excluding(10, 1, Some(3), 0, 0),
                excluding(Some(4), 0, 0),
            ),
            (odp_excluding(10, 1, None, 1, 0), excluding(None, 0, 1)),
            (odp_excluding(10, 1, None, 0, 1), excluding(Some(3), 0, 1)),
        ] {
            let err = own.one_year(&raa(), "values", &method).unwrap_err();
            assert!(matches!(err, Error::ExclusionsMismatch { .. }), "{err:?}");
            assert!(
                matches!(
                    own.one_year_segments(&raa_segments(), "paid", &method),
                    Err(Error::ExclusionsMismatch { .. })
                ),
                "{own:?}"
            );
        }
        let err = odp_excluding(10, 1, Some(3), 0, 0)
            .one_year(&raa(), "values", &excluding(Some(4), 1, 0))
            .unwrap_err();
        assert_eq!(
            err.to_string(),
            "bootstrap: the bootstrap's exclusions (n_periods = Some(3), drop_high = 0, \
             drop_low = 0) must be the re-reserving method's (n_periods = Some(4), \
             drop_high = 1, drop_low = 0), or none"
        );
        // The geometric average is rejected, whatever the bootstrap sets.
        for (own, n_periods) in [
            (boot(10, 1), None),
            (odp_excluding(10, 1, Some(3), 0, 0), Some(3)),
        ] {
            let geometric = OneYearMethod::ChainLadder(ChainLadder {
                development: Development {
                    average: Average::Geometric,
                    n_periods,
                    ..Default::default()
                },
                ..Default::default()
            });
            assert!(matches!(
                own.one_year(&raa(), "values", &geometric),
                Err(Error::NotSupported { .. })
            ));
        }
        // A window of nothing is an error, from the method or the bootstrap.
        for own in [boot(10, 1), odp_excluding(10, 1, Some(0), 0, 0)] {
            let err = own
                .one_year(&raa(), "values", &excluding(Some(0), 0, 0))
                .unwrap_err();
            assert!(matches!(err, Error::InvalidSetting { .. }), "{err:?}");
        }
        assert!(matches!(
            odp_excluding(10, 1, Some(0), 0, 0).fit(&raa(), "values"),
            Err(Error::InvalidSetting { .. })
        ));
    }

    #[test]
    fn an_apriori_by_origin_moves_each_origin_by_its_own() {
        // As `exact_pattern_bornhuetter_ferguson_moves_by_hand`, with each
        // origin's own loss ratio: CDR = (f - 1) * (a[o] * E / cdf - latest).
        let a = [0.4, 0.5, 0.6, 0.7];
        let origins = exact().origins();
        let keyed = crate::Apriori::by_origin(origins.iter().copied().zip(a));
        let bf = BornhuetterFerguson {
            apriori: crate::Apriori::InOrder(a.to_vec()),
            ..Default::default()
        };
        let method = OneYearMethod::BornhuetterFerguson(bf.clone(), "premium".into());
        let fit = boot(50, 2).one_year(&exact(), "paid", &method).unwrap();
        let (latest, cdf, f) = (
            [15.0, 24.0, 24.0, 16.0],
            [1.0, 1.25, 1.875, 3.75],
            [1.0, 1.25, 1.5, 2.0],
        );
        let exposure = [20.0, 40.0, 50.0, 80.0];
        for o in 0..4 {
            let want = (f[o] - 1.0) * (a[o] * exposure[o] / cdf[o] - latest[o]);
            for x in column(&fit.cdr, o) {
                assert!((x - want).abs() < 1e-9, "origin {o}: {x} vs {want}");
            }
        }
        let opening = bf.fit(&exact(), "paid", "premium").unwrap();
        assert_eq!(fit.opening_ultimate, opening.ultimate);
        // Keyed by origin, the same view to the bit.
        let by_origin = OneYearMethod::BornhuetterFerguson(
            BornhuetterFerguson {
                apriori: keyed,
                ..Default::default()
            },
            "premium".into(),
        );
        let same = boot(50, 2).one_year(&exact(), "paid", &by_origin).unwrap();
        assert_eq!(same.cdr.draw_matrix(), fit.cdr.draw_matrix());
        // A mismatch is an error before any simulation.
        let short = OneYearMethod::Benktander(
            crate::Benktander {
                apriori: crate::Apriori::InOrder(a[..3].to_vec()),
                ..Default::default()
            },
            "premium".into(),
        );
        assert!(matches!(
            boot(50, 2).one_year(&exact(), "paid", &short),
            Err(Error::Apriori(_))
        ));
    }
}

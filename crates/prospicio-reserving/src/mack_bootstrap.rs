//! Mack's model bootstrapped, after England, Verrall and Wüthrich (2019),
//! Appendix 1, for the lifetime view ([`MackBootstrap::fit`]) and the
//! simulated one-year view ([`MackBootstrap::one_year`];
//! `docs/design/reserving-v02.md`, decision 8).
//!
//! Mack's model has `E[C_k+1 | C_k] = f_k C_k` and
//! `Var[C_k+1 | C_k] = sigma_k^2 C_k^(2 - alpha)`, `alpha` the development
//! estimator's (1 for volume weighting). Each simulation, on its own random
//! stream:
//!
//! 1. resamples the scaled bias-adjusted residuals of the link ratios
//!    `F = C_k+1 / C_k`,
//!    `r = sqrt(n_k / (n_k - 1)) C_k^(alpha / 2) (F - f_k) / sigma_k` with
//!    `n_k` the link ratios behind `f_k`, pooled over every factor with two
//!    or more, into a pseudo link ratio
//!    `F* = f_k + r* sigma_k / C_k^(alpha / 2)` for every kept link,
//!    and re-estimates each factor as their weighted average
//!    `f*_k = sum(C_k^alpha F*) / sum(C_k^alpha)` (parameter error);
//! 2. draws every cumulative value of the coming year in development order
//!    (the cells of [`crate::one_year_bootstrap`]), each from the one
//!    before it `C`, the observed latest value for the first, with mean
//!    `f*_k C` and variance `sigma_k^2 |C|^(2 - alpha)` ([`MackProcess`]),
//!    and the same pseudo factors all year. Mack's model is conditional on
//!    the latest diagonal, so unlike the ODP it projects from the observed
//!    value, not a pseudo one, and is Markov: a later cell of the year
//!    develops from the drawn value of the cell before.
//!
//! The re-reserving that follows is the ODP's
//! ([`crate::one_year_bootstrap`]). The lifetime view draws instead every
//! future cell to the last age the same way, each from the one before with
//! one set of pseudo factors (EVW's steps 7(d) and (e)), and records each
//! origin's last value less its latest; an origin at the last age has no
//! reserve. Its standard deviation is Mack's analytic standard error to
//! first order, with the parameter error scaled by the variance of the
//! resampled residuals (`validation/tests/reserving_mack_bootstrap.rs`).
//! Under [`Development::n_periods`], [`drop_high`](Development::drop_high)
//! and [`drop_low`](Development::drop_low) (decision 14) the link ratios
//! the observed fit leaves out are left out here too: they have no
//! residual (and are not counted in `n_k`), and they enter neither sum of
//! the pseudo factor. The drops stay where the observed triangle puts
//! them, so the bootstrap describes the model [`Mack`] computes with 0/1
//! weights, and its standard deviation is Mack's under the same settings.
//! The geometric average has no variance and is an error.
//! The sigmas are the observed triangle's,
//! those behind a single link ratio interpolated as [`Mack`] does. A link
//! from a zero value has no variance in Mack's model: it keeps its observed
//! later value and gives no residual. Nor does a factor whose sigma is zero
//! (its link ratios all equal): its residuals would be `0 / 0`, and zeros
//! in their place would shrink the pool's variance and every factor's
//! parameter error, so it gives none and its pseudo factor is its factor.
//!
//! The residuals of each factor have a zero `C_k^(alpha / 2)`-weighted
//! sum, not a zero mean, so the pool's mean `m` is not zero (RAA 0.14,
//! GenIns 0.01, ABC -0.06) and `E[f*_k] = f_k + m sigma_k
//! sum(C_k^(alpha / 2)) / sum(C_k^alpha)` if they are resampled as they
//! are: the pseudo factors are biased, and so are the CDR, whose
//! expectation under Mack's model is zero, and the lifetime view's mean
//! reserve, compounded over each origin's remaining factors (in total about
//! +17% of the chain ladder's on RAA, +0.7% on GenIns, -0.8% on ABC), and
//! the bias widens the one-year view's standard deviation too (up to +1.3%
//! on RAA against Merz and Wüthrich). So by default
//! [`MackBootstrap::centre_residuals`] subtracts `m` from the pool first,
//! and then the pseudo factors are unbiased, the mean reserve is the chain
//! ladder's and the mean CDR zero. EVW's Table 4 expected reserves on
//! Taylor–Ashe agree with the centred bootstrap, not the uncentred one.
//! Turning it off resamples the residuals uncentred, as EVW's Appendix 1 is
//! written.
//!
//! With a [`Tail`] ([`MackBootstrap::tail`]) the lifetime view develops
//! past the oldest age (decision 9): Mack's tail is one more step, from the
//! oldest age to ultimate, with mean the tail factor times the value at the
//! oldest age and variance `tail_sigma^2 |C|^(2 - alpha)`, Mack's (1999)
//! process error of the tail. Its factor has parameter error too: an
//! estimated tail is refitted on each simulation's pseudo factors, and a
//! constant one is drawn from the lognormal with the factor as mean and
//! Mack's standard error of the tail (given or extrapolated) as standard
//! deviation. A constant tail attached before the oldest age replaces the
//! factors from its attachment on, which Mack still charges the estimated
//! factors' standard errors, so each of them moves by its pseudo factor's
//! deviation from the estimate. With a constant tail the simulated standard
//! deviation then approximates Mack's with the tail as it does without one,
//! and the mean (centred residuals) the chain ladder's; an estimated tail
//! has the refit's parameter error and mean instead, not Mack's
//! extrapolated `tail.se`.
//!
//! The one-year view with a tail (decision 11) draws the tail the same way
//! after the pseudo factors and gives the tail step a calendar time, one
//! development period after the oldest age: an origin whose step falls in
//! the coming year (an annual origin already at the oldest age) takes it
//! from its value at the oldest age, observed or drawn, and is closed at
//! that simulated ultimate. With a constant tail attached at the oldest
//! age, the other origins' CDR is the factor times its value without one in
//! distribution (simulation by simulation only when the factor is fixed,
//! `tail_std_err` 0), and the oldest origin's variance Mack's for it,
//! `C^2 se^2 + tail_sigma^2 C`
//! (`validation/tests/reserving_one_year_tail.rs`). A curve or decayed
//! constant tail is still one step to ultimate, its factors' product
//! (decision 11).

use prospicio_core::RunObserver;
use prospicio_core::StreamRng;
use prospicio_math::special::norm_quantile;
use prospicio_prob::{
    ComponentKey, Distribution, Gamma, InputHasher, Lognormal, PredictiveDistribution, Provenance,
};

use crate::bootstrap::{
    Exclusions, TailDraw, component_sums, hash_segment, in_segment, normalised, origin_keys,
    pick_segment, pool_at, push_moments, segment_sums, simulate_lifetime,
};
use crate::bootstrap_cells::{CellLayout, cells_provenance, segment_cells, segment_part};
use crate::chain_ladder::ChainLadderFit;
use crate::completed::{CellSummary, DEFAULT_LEVELS, check_levels};
use crate::dependence::{Resample, SegmentDependence, SharedPool, synchronize};
use crate::development::{Development, DevelopmentFit};
use crate::error::{Error, Result};
use crate::mack::{Mack, MackFit};
use crate::one_year_bootstrap::{
    NextCells, NextYear, OneYearFit, OneYearFits, OneYearMethod, Sims, YearCells,
    inherits_level_free,
};
use crate::pattern::{Blend, OneYearPattern};
use crate::pattern_draws::{
    DevelopmentPatterns, PatternLayout, origin_grain, pattern_ages, write_shares,
};
use crate::segments::{FitTable, ReserveFit, SegmentFits, fit_each};
use crate::tail::Tail;
use crate::triangle::{Label, Segment, Triangle};

/// Process error on the next cumulative value of Mack's bootstrap, with
/// mean `f*_k C` and variance `sigma_k^2 |C|^(2 - alpha)`.
///
/// England, Verrall and Wüthrich (2019), Appendix 1, step 7(d), draw it
/// either from a parametric distribution, Gamma or lognormal so that the
/// cumulative value stays positive, or by resampling the residuals again.
/// Mack's model itself is distribution-free, so the normal is offered as
/// well. `Gamma`, `Lognormal` and `Normal` have exactly that mean and
/// variance and differ only in shape. `Residuals` has the resampled pool's
/// moments instead: mean `f*_k C + m sd` and variance `(1 - m^2) sd^2`,
/// `sd` the standard deviation above and `m` the pool's mean (its mean
/// square is 1): with [`MackBootstrap::centre_residuals`], the default,
/// its mean is `f*_k C`, and with uncentred residuals it adds a bias of its
/// own.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MackProcess {
    /// Gamma with that mean and variance (EVW's parametric example). A
    /// negative mean (a pseudo factor below zero) gets the Gamma of its
    /// absolute value, negated, as the ODP's process does.
    #[default]
    Gamma,
    /// Lognormal with that mean and variance, negated for a negative mean
    /// as `Gamma` is.
    Lognormal,
    /// The mean plus a resampled residual times the standard deviation,
    /// EVW's non-parametric choice; it carries the pool's mean and variance
    /// (see above).
    Residuals,
    /// Normal with that mean and variance; it can go below zero.
    Normal,
    /// No process error: the mean, i.e. parameter error only.
    None,
}

impl MackProcess {
    /// Every name the Python, R and Excel front ends accept, with its
    /// variant, the canonical name of each first (#990). A front end
    /// normalizes its own input (R's `match.arg` abbreviations, Excel's
    /// blank cell, trimming and case) before it looks the name up here.
    pub const NAMES: &'static [(&'static str, Self)] = &[
        ("gamma", Self::Gamma),
        ("lognormal", Self::Lognormal),
        ("residuals", Self::Residuals),
        ("normal", Self::Normal),
        ("none", Self::None),
    ];

    /// The process named `name` ([`NAMES`](Self::NAMES)), or `None`.
    ///
    /// ```
    /// use prospicio_reserving::MackProcess;
    ///
    /// assert_eq!(MackProcess::from_name("lognormal"), Some(MackProcess::Lognormal));
    /// assert_eq!(MackProcess::from_name("poisson"), None);
    /// ```
    pub fn from_name(name: &str) -> Option<Self> {
        Self::NAMES
            .iter()
            .find(|(n, _)| *n == name)
            .map(|&(_, p)| p)
    }

    /// The canonical name: `"gamma"`, `"lognormal"`, `"residuals"`,
    /// `"normal"` or `"none"`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Gamma => "gamma",
            Self::Lognormal => "lognormal",
            Self::Residuals => "residuals",
            Self::Normal => "normal",
            Self::None => "none",
        }
    }

    /// A draw with the given mean and variance; `pool` holds the residuals
    /// to resample.
    pub(crate) fn draw(self, mean: f64, variance: f64, pool: &[f64], rng: &mut StreamRng) -> f64 {
        if variance == 0.0 {
            return mean;
        }
        match self {
            Self::None => mean,
            Self::Normal => mean + variance.sqrt() * norm_quantile(rng.next_open01()),
            Self::Residuals => mean + variance.sqrt() * resample(pool, rng),
            Self::Gamma | Self::Lognormal if mean == 0.0 => mean,
            Self::Gamma => {
                let m = mean.abs();
                // `m * m` underflows for a value near zero, which a later
                // cell of the year can be drawn from: see `vanishing`.
                match Gamma::new(m * m / variance, variance / m) {
                    Ok(gamma) => mean.signum() * gamma.sample_one(rng),
                    Err(_) => vanishing(mean, variance),
                }
            }
            Self::Lognormal => {
                let m = mean.abs();
                match Lognormal::from_mean_cv(m, variance.sqrt() / m) {
                    Ok(lognormal) => mean.signum() * lognormal.sample_one(rng),
                    Err(_) => vanishing(mean, variance),
                }
            }
        }
    }
}

/// The draw of a Gamma or lognormal whose parameters are out of floating
/// point range. With a finite mean and variance that happens only when the
/// mean is negligible next to the standard deviation (a cumulative value
/// drawn near zero, from which the next is drawn): the shape goes to zero,
/// or the coefficient of variation to infinity, and the distribution's
/// mass to zero, which is the draw. Anything else is NaN, so that the
/// simulation fails and is counted.
fn vanishing(mean: f64, variance: f64) -> f64 {
    if mean.is_finite() && variance.is_finite() {
        0.0
    } else {
        f64::NAN
    }
}

/// Mack's model bootstrapped, for the lifetime view ([`fit`](Self::fit),
/// [`fit_segments`](Self::fit_segments)) and the one-year view
/// ([`one_year`](Self::one_year), [`one_year_segments`](Self::one_year_segments));
/// see the [module documentation](crate::mack_bootstrap).
///
/// Next to [`OdpBootstrap`](crate::OdpBootstrap), whose process is the
/// over-dispersed Poisson's (variance `phi` times the mean increment), this
/// is Mack's (variance `sigma_k^2` times the cumulative value). With the
/// volume-weighted chain ladder and no tail, the standard deviation of its
/// one-year view reproduces Merz and Wüthrich's
/// ([`MackFit::claims_development_result`](crate::MackFit::claims_development_result))
/// within the Monte Carlo error of 20,000 simulations, and any other
/// method, weighting or tail is re-reserved as the ODP's is. Its mean CDR
/// is Merz and Wüthrich's zero within Monte Carlo error, and its lifetime
/// view's mean reserve the chain ladder's, because the residuals are
/// centred by default ([`centre_residuals`](Self::centre_residuals)).
///
/// Uncentred, as EVW's Appendix 1 is written, the pool's mean biases the
/// pseudo factors: the mean CDR is about -0.21 (RAA), -0.04 (GenIns) and
/// +0.18 (ABC) times its standard deviation, which shifts every quantile;
/// the lifetime mean reserve is about 17% above the chain ladder's on RAA;
/// and more simulations resolve the bias in the standard deviation too:
/// RAA's youngest origin and total come out 1.2% and 1.3% above Merz and
/// Wüthrich (its first pseudo factor is 14% high), against 0.0% centred
/// (`knowledge/findings/one-year-bootstrap-vs-merz-wuthrich.md`).
///
/// ```
/// use prospicio_reserving::{
///     ChainLadder, DevelopmentColumn, Grain, Long, MackBootstrap, Month, OneYearMethod, Triangle,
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
/// let boot = MackBootstrap { n_sims: 2_000, seed: 42, ..Default::default() };
/// let fit = boot.one_year(&tri, "paid", &OneYearMethod::ChainLadder(ChainLadder::default()))?;
/// assert_eq!(fit.cdr.dims(), ["origin"]);
/// // 2020 is fully developed: no new cell, no change.
/// assert!(fit.cdr.draw_matrix().chunks(4).all(|row| row[0] == 0.0));
/// // The one-year view is narrower than Mack's lifetime view.
/// assert!(fit.cdr.std_dev() < fit.bootstrap.mack.total_standard_error);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct MackBootstrap {
    /// Number of simulations.
    pub n_sims: usize,
    /// Seed of the simulation streams; simulation `i` uses stream `i`.
    pub seed: u64,
    /// Process error on the next cumulative values.
    pub process: MackProcess,
    /// Mack's factors (their `alpha`) and how unestimable sigmas are filled
    /// in. The link ratios its `n_periods` and drops leave out have no
    /// residual and take no part in the pseudo factors, the drops fixed on
    /// the observed triangle (decision 14). The one-year view takes the
    /// re-reserving method's when this sets none, and must set the method's
    /// when it sets its own. With a selected pattern ([`Development::pattern`]) the residuals
    /// and sigmas stay the triangle's estimate's, and each simulation uses
    /// `w s + (1 - w) f*` for its pseudo factors `f*`: a fully selected
    /// factor is the same in every simulation, so the pattern lowers the
    /// simulated uncertainty, and a wrong benchmark is not reflected in it.
    /// Each origin is projected from its observed latest value, so with
    /// every factor selected no parameter error is left, only the process
    /// error (unlike [`OdpBootstrap::pattern`](crate::OdpBootstrap::pattern),
    /// whose pseudo latest values keep the origins' level error). With no
    /// [`tail`](Self::tail), a cumulative pattern to the oldest age implies
    /// a constant tail ([`ChainLadderFit::pattern_tail`]), the same in
    /// every simulation unless [`tail_std_err`](Self::tail_std_err) is
    /// given, its step to ultimate with Mack's process error and the
    /// extrapolated tail sigma. Without a pattern, the one-year view takes
    /// the method's ([`one_year_pattern`](Self::one_year_pattern)); with
    /// one, the method's must select the same factors (decision 12).
    pub development: Development,
    /// Subtract the pool's mean from the residuals before resampling them,
    /// for the pseudo factors and the `Residuals` process, so that the
    /// pseudo factors are unbiased, the CDR's mean is about zero and the
    /// lifetime mean reserve the chain ladder's. On by default; `false`
    /// resamples them uncentred, as England, Verrall and Wüthrich's
    /// Appendix 1 is written. See the [module
    /// documentation](crate::mack_bootstrap).
    pub centre_residuals: bool,
    /// Development past the oldest age in the lifetime view
    /// ([`fit`](Self::fit), [`fit_segments`](Self::fit_segments)), as
    /// [`Mack::tail`]; the default is none, the reserves running to the
    /// oldest age. The step to ultimate has Mack's process error with the
    /// tail's sigma; an estimated tail ([`Tail::Curve`], [`Tail::Bondy`],
    /// [`Tail::LogLinear`]) is refitted on each simulation's pseudo factors,
    /// which gives its parameter error, and a constant one is drawn from
    /// the lognormal with Mack's tail standard error. The one-year view
    /// ([`one_year`](Self::one_year)) values the step one development
    /// period after the oldest age and takes it in the coming year for the
    /// origins whose tail falls in it, closing them (decision 11); its
    /// method's tail must then be this one.
    pub tail: Tail,
    /// The tail's sigma, R's `tail.sigma`, for the process error of the
    /// step to ultimate; `None` extrapolates it as [`Mack`] does. Unused
    /// when the tail factor is 1.
    pub tail_sigma: Option<f64>,
    /// The constant tail factor's standard error, R's `tail.se`; `None`
    /// extrapolates it as [`Mack`] does. Unused when the tail factor is 1,
    /// and an error with an estimated tail, whose refit gives its parameter
    /// error.
    pub tail_std_err: Option<f64>,
    /// How the segments of [`fit_segments`](Self::fit_segments) and
    /// [`one_year_segments`](Self::one_year_segments) depend on each other;
    /// independent by default. Synchronized, every segment resamples the
    /// link-ratio residuals of the same origins and factors.
    pub dependence: SegmentDependence,
    /// In the one-year view ([`one_year`](Self::one_year)), with no pattern
    /// in [`development`](Self::development), whether each simulation
    /// blends its pseudo factors with the re-reserving method's pattern
    /// (the default) or simulates from the triangle's own estimated
    /// factors.
    pub one_year_pattern: OneYearPattern,
    /// The percentile levels at which the lifetime fits summarise each
    /// projected cell's simulated cumulative value, dropping the draws
    /// unless the fit keeps its cells, as
    /// [`OdpBootstrap::cell_levels`](crate::OdpBootstrap::cell_levels);
    /// 5%, 50% and 95% by default, none when empty.
    pub cell_levels: Vec<f64>,
}

impl Default for MackBootstrap {
    fn default() -> Self {
        Self {
            n_sims: 10_000,
            seed: 0,
            process: MackProcess::Gamma,
            development: Development::default(),
            centre_residuals: true,
            tail: Tail::default(),
            tail_sigma: None,
            tail_std_err: None,
            dependence: SegmentDependence::Independent,
            one_year_pattern: OneYearPattern::Method,
            cell_levels: DEFAULT_LEVELS.to_vec(),
        }
    }
}

/// What Mack's bootstrap estimates in one segment before simulating.
#[derive(Debug, Clone, PartialEq)]
pub struct MackBootstrapSegment {
    /// Mack's model on the observed triangle, with the bootstrap's tail:
    /// the factors and sigmas the simulation uses, and its lifetime
    /// standard errors.
    pub mack: MackFit,
    /// The scaled bias-adjusted residuals of the link ratios, row-major
    /// over origin × development: element `(o, k)` is the link from age `k`
    /// to `k + 1`. NaN where there is no link, the link ratio is left out
    /// by [`Development::n_periods`] or the drops, its earlier value is
    /// zero, or its factor rests on a single kept link ratio or has a zero
    /// sigma.
    /// Never centred, whatever
    /// [`MackBootstrap::centre_residuals`] says.
    pub residuals: Vec<f64>,
}

impl ReserveFit for MackBootstrapSegment {
    fn chain_ladder(&self) -> &ChainLadderFit {
        &self.mack.chain_ladder
    }
}

impl Resample for MackBootstrapSegment {
    fn residuals(&self) -> &[f64] {
        &self.residuals
    }

    /// Every observed link ratio, factor by factor and, within a factor,
    /// by origin: each may draw a residual.
    fn draw_positions(&self) -> Vec<usize> {
        let latest = &self.mack.chain_ladder.latest_position;
        let nd = self.residuals.len() / latest.len();
        (0..nd.saturating_sub(1))
            .flat_map(|k| {
                latest
                    .iter()
                    .enumerate()
                    .filter(move |&(_, &last)| last > k)
                    .map(move |(o, _)| o * nd + k)
            })
            .collect()
    }
}

/// A fitted bootstrap of Mack's model, the lifetime view
/// ([`MackBootstrap::fit`]): the model on the observed triangle and the
/// joint distribution of the simulated reserves.
#[derive(Debug, Clone)]
pub struct MackBootstrapFit {
    /// Mack's model on the observed triangle, with the bootstrap's tail:
    /// the factors and sigmas the simulation uses, and the analytic
    /// standard errors the simulated reserves' standard deviations
    /// approximate (with an estimated tail, up to the refit's own parameter
    /// error; see the [module documentation](crate::mack_bootstrap)).
    pub mack: MackFit,
    /// The scaled bias-adjusted residuals of the link ratios, as
    /// [`MackBootstrapSegment`]'s `residuals`.
    pub residuals: Vec<f64>,
    /// Joint distribution of the reserve (each origin's last simulated
    /// cumulative value, at ultimate with a tail, less its latest observed
    /// value) by origin: dimension `origin`, one component per origin
    /// period.
    pub reserves: PredictiveDistribution,
    /// The development pattern each simulation drew (its pseudo factors
    /// and tail factor), row `i` simulation `i` of `reserves`
    /// (`reserving-v02.md` decision 28).
    pub patterns: DevelopmentPatterns,
    /// Each simulation's future incremental cells, row `i` simulation `i`
    /// of `reserves`: each simulated cumulative value less the one before
    /// it, from the observed latest value, and with a tail the ultimate
    /// less the value at the oldest age, one development period past it,
    /// kept even when it is 0. Only [`MackBootstrap::fit_with_cells`] sets
    /// them, [`MackBootstrap::fit`] leaves `None`. Dimensions `origin` and
    /// `development` (the age in months), one component per origin and
    /// age after its latest. Each origin's cells sum to its reserve to
    /// round-off (`reserving-inflation.md`, decisions A to I).
    pub cells: Option<PredictiveDistribution>,
    /// Each projected cell's simulated cumulative value summarised at
    /// [`MackBootstrap::cell_levels`], which
    /// [`completed`](Self::completed) reads; `None` when those were empty.
    pub cell_summary: Option<CellSummary>,
}

/// A bootstrap of Mack's model, the lifetime view, in every segment of a
/// triangle column ([`MackBootstrap::fit_segments`]).
///
/// Each segment is bootstrapped with its own Mack model and residuals,
/// independently of the others unless [`MackBootstrap::dependence`] says
/// otherwise. Simulation `i` uses stream `i` for every segment, in index
/// order, and rank correlation reorders the rows, as in
/// [`OdpBootstrapFits`](crate::OdpBootstrapFits).
///
/// ```
/// use prospicio_reserving::{DevelopmentColumn, Grain, Long, MackBootstrap, Month, Triangle};
/// use prospicio_prob::Distribution;
///
/// let origin = [2019, 2019, 2019, 2019, 2020, 2020, 2020, 2021, 2021, 2022].map(Month::january);
/// let ages = [12, 24, 36, 48, 12, 24, 36, 12, 24, 12];
/// let paid = [100.0, 150.0, 165.0, 170.0, 110.0, 170.0, 180.0, 120.0, 175.0, 130.0];
/// let tri = Triangle::from_long(&Long {
///     keys: &[("lob", &[["Auto"; 10], ["Home"; 10]].concat())],
///     origin: &[origin, origin].concat(),
///     development: DevelopmentColumn::Age(&[ages, ages].concat()),
///     values: &[("paid", &[paid, paid.map(|v| v * 2.0)].concat())],
///     origin_grain: Grain::Year,
///     development_grain: Grain::Year,
///     cumulative: true,
/// })?;
/// let boot = MackBootstrap { n_sims: 1_000, seed: 1, ..Default::default() }
///     .fit_segments(&tri, "paid")?;
/// assert_eq!(boot.reserves.dims(), ["lob", "origin"]);
/// assert_eq!(boot.reserves.n_components(), 8);
/// let by_lob = boot.reserves.aggregate(&["lob"])?;
/// assert_eq!(by_lob.n_components(), 2);
/// assert_eq!(boot.totals().column("std_dev").unwrap().len(), 2);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone)]
pub struct MackBootstrapFits {
    /// Each segment's Mack model and residuals.
    pub segments: SegmentFits<MackBootstrapSegment>,
    /// Joint distribution of the reserve by segment and origin: the key
    /// names and `origin` are its dimensions, and its components run over
    /// the origins of each segment in turn, like the rows of
    /// [`to_long`](Self::to_long).
    pub reserves: PredictiveDistribution,
    /// Each segment's development pattern in every simulation, moving with
    /// the segment's reserves (`reserving-v02.md` decision 28).
    pub patterns: DevelopmentPatterns,
    /// Each simulation's future incremental cells, moving with the
    /// segment's reserves; only [`MackBootstrap::fit_segments_with_cells`]
    /// sets them, [`MackBootstrap::fit_segments`] leaves `None`. Dimensions
    /// the key names, `origin` and `development` (the age in months), its
    /// components running over each segment's cells in turn, as
    /// [`MackBootstrapFit::cells`].
    pub cells: Option<PredictiveDistribution>,
    /// Each segment's projected cells summarised at
    /// [`MackBootstrap::cell_levels`], in the order of
    /// [`segments`](Self::segments), which [`completed`](Self::completed)
    /// reads; `None` when those were empty.
    pub cell_summaries: Option<Vec<CellSummary>>,
}

impl MackBootstrapFits {
    /// One row per segment × origin: the chain ladder's `latest`,
    /// `ultimate` and `reserve` (Mack's averaging), and the `mean` and
    /// `std_dev` of the bootstrapped reserve.
    pub fn to_long(&self) -> FitTable {
        let mut table = self.segments.to_long();
        push_moments(&mut table, "", &component_sums(&self.reserves));
        table
    }

    /// One row per segment: the chain ladder's totals and the `mean` and
    /// `std_dev` of the segment's bootstrapped total reserve.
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
    /// part of the joint reserves (same dimensions). Its cells are the
    /// segment's part of [`cells`](Self::cells). They are `None` when the
    /// fit kept no cells, and also when it kept them but the segment has
    /// none (fully developed, with no tail); tell the two apart by
    /// `self.cells`.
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

/// What Mack's bootstrap resamples in each simulation.
pub(crate) struct MackDraw {
    alpha: Vec<f64>,
    /// Per factor, the `(C_k, C_k+1, kept)` of every origin observed at both
    /// ages, `kept` as [`Development::kept_mask`] says.
    links: Vec<Vec<(f64, f64, bool)>>,
    pool: Vec<f64>,
    process: MackProcess,
    /// The bootstrap's tail and its sigma; `None` without one.
    tail: Option<(TailDraw, f64)>,
    /// Whether the pool is centred.
    centre: bool,
    /// The selected pattern the pseudo factors are blended with; `None`
    /// without one.
    blend: Option<Blend>,
}

impl SharedPool for MackDraw {
    fn share(&mut self, residuals: &[f64], positions: &[usize]) {
        self.pool = centred(pool_at(residuals, positions), self.centre);
    }
}

/// `pool` less its mean when `centre` (and not empty).
fn centred(mut pool: Vec<f64>, centre: bool) -> Vec<f64> {
    if centre && !pool.is_empty() {
        let m = pool.iter().sum::<f64>() / pool.len() as f64;
        pool.iter_mut().for_each(|r| *r -= m);
    }
    pool
}

/// One simulation's tail factor to ultimate and the tail's sigma.
type TailStep = (f64, f64);

/// A residual drawn from `pool` with replacement.
fn resample(pool: &[f64], rng: &mut StreamRng) -> f64 {
    pool[((rng.next_open01() * pool.len() as f64) as usize).min(pool.len() - 1)]
}

/// `x^e`, exactly for the exponents the three averages give.
fn power(x: f64, e: f64) -> f64 {
    if e == 0.0 {
        1.0
    } else if e == 0.5 {
        x.sqrt()
    } else if e == 1.0 {
        x
    } else {
        x.powf(e)
    }
}

impl MackDraw {
    /// The pseudo factors of one simulation (its parameter error): a
    /// resampled residual for every kept link, turned into a pseudo link
    /// ratio, and their weighted averages with the observed weights. An
    /// excluded link draws nothing and enters neither sum, but still counts
    /// as a link: the residual of the `l`-th observed link (factor by
    /// factor) is drawn from `rng`, or, synchronized, is `pool[picks[l]]`.
    fn factors(
        &self,
        dev: &DevelopmentFit,
        rng: &mut StreamRng,
        picks: Option<&[usize]>,
    ) -> Vec<f64> {
        let (f, sigma) = (&dev.ldf, &dev.sigma);
        let mut factors = Vec::with_capacity(self.links.len());
        let mut link = 0;
        for (k, pairs) in self.links.iter().enumerate() {
            let alpha = self.alpha[k];
            let (mut num, mut den) = (0.0, 0.0);
            for &(c, c1, kept) in pairs {
                link += 1;
                if !kept {
                    continue;
                }
                if c == 0.0 {
                    num += power(c, alpha - 1.0) * c1;
                    continue;
                }
                let r = if sigma[k] == 0.0 {
                    0.0
                } else if let Some(picks) = picks {
                    self.pool[picks[link - 1]]
                } else {
                    resample(&self.pool, rng)
                };
                num += power(c, alpha - 1.0) * (c * (f[k] + r * sigma[k] / power(c, alpha / 2.0)));
                den += power(c, alpha);
            }
            factors.push(if den == 0.0 { f[k] } else { num / den });
        }
        factors
    }

    /// The next cumulative value from `c` across factor `d`, with mean
    /// `f*_d c` and variance `sigma_d^2 |c|^(2 - alpha)`.
    fn next(
        &self,
        dev: &DevelopmentFit,
        factors: &[f64],
        d: usize,
        c: f64,
        rng: &mut StreamRng,
    ) -> f64 {
        let variance = dev.sigma[d].powi(2) * power(c.abs(), 2.0 - self.alpha[d]);
        self.process.draw(factors[d] * c, variance, &self.pool, rng)
    }

    /// The pseudo factors of one simulation, as [`factors`](Self::factors),
    /// selected by the tail with one, and the tail factor and sigma drawn
    /// after them; fails when the tail cannot be refitted on them.
    fn factors_and_tail(
        &self,
        dev: &DevelopmentFit,
        rng: &mut StreamRng,
        picks: Option<&[usize]>,
    ) -> Result<(Vec<f64>, Option<TailStep>)> {
        let factors = self.factors(dev, rng, picks);
        let factors = match &self.blend {
            Some(blend) => blend.apply(&factors),
            None => factors,
        };
        Ok(match &self.tail {
            None => (factors, None),
            Some((tail, sigma)) => {
                let (selected, factor) = tail.draw(&factors, rng)?;
                (selected, Some((factor, *sigma)))
            }
        })
    }

    /// The ultimate from the value `c` at the oldest age: Mack's tail step,
    /// with mean `factor c` and variance `sigma^2 |c|^(2 - alpha)`.
    fn tail_step(
        &self,
        dev: &DevelopmentFit,
        (factor, sigma): TailStep,
        c: f64,
        rng: &mut StreamRng,
    ) -> f64 {
        let variance = sigma.powi(2)
            * power(
                c.abs(),
                2.0 - self.alpha.last().copied().unwrap_or(dev.alpha),
            );
        self.process.draw(factor * c, variance, &self.pool, rng)
    }
}

impl NextYear for MackBootstrapSegment {
    type Draw = MackDraw;

    /// Each cell from the one before, drawn or observed, with the same
    /// pseudo factors all year (selected by the tail, with one); then, for
    /// each origin whose tail step is in the year, Mack's step to ultimate
    /// from its value at the last age, as the lifetime view takes it.
    fn draw_path(
        &self,
        draw: &MackDraw,
        _segment: &Segment,
        years: &[&[YearCells]],
        picks: Option<&[usize]>,
        rng: &mut StreamRng,
    ) -> Result<Vec<NextCells>> {
        let cl = &self.mack.chain_ladder;
        let dev = &cl.development;
        let (factors, tail) = draw.factors_and_tail(dev, rng, picks)?;

        // Every origin's cells, then the tail steps in origin order: without
        // a tail the draws are as they were before tails.
        let mut values = cl.latest.clone();
        let mut path = Vec::with_capacity(years.len());
        for &year in years {
            let mut next = NextCells::default();
            let mut at_last_age = Vec::new();
            for y in year {
                let mut c = values[y.origin];
                for d in y.latest..y.last {
                    c = draw.next(dev, &factors, d, c, rng);
                    if d + 1 >= y.first {
                        next.cells.push((y.origin, d + 1, c));
                    }
                }
                values[y.origin] = c;
                if y.tail {
                    at_last_age.push((y.origin, c));
                }
            }
            if let Some(tail) = tail {
                for (o, c) in at_last_age {
                    next.closed.push((o, draw.tail_step(dev, tail, c, rng)));
                }
            }
            path.push(next);
        }
        Ok(path)
    }
}

impl MackBootstrapSegment {
    /// One simulation of the run-off: fills `reserves` with each origin's
    /// last cumulative value, drawn cell by cell from its observed latest
    /// value to the last age with one set of pseudo factors, less that
    /// latest value (EVW's Appendix 1, steps 7(a) to (g)); `picks` as in
    /// [`MackDraw::factors`]. With a tail, the selected pseudo factors and
    /// the tail factor are drawn after the pseudo factors, and each origin
    /// takes one more step, to ultimate, with the tail's sigma; it fails
    /// when the tail cannot be refitted on the pseudo factors. A
    /// synchronized bootstrap shares only the residuals' positions: the
    /// tail is refitted on this segment's pseudo factors, and a constant
    /// tail's lognormal draw is this segment's own. `shares` takes the
    /// simulation's development pattern from its pseudo factors and tail
    /// factor (`reserving-v02.md` decision 28), which draws no random
    /// number. `cells`, when given, takes each simulated cumulative value
    /// less the one before it, origin by origin, ages increasing, the tail
    /// step last (`bootstrap_cells::segment_cells`); the reserves are what
    /// they are without it.
    fn run_off(
        &self,
        draw: &MackDraw,
        rng: &mut StreamRng,
        reserves: &mut [f64],
        shares: &mut [f64],
        mut cells: Option<&mut [f64]>,
        picks: Option<&[usize]>,
    ) -> Result<()> {
        let cl = &self.mack.chain_ladder;
        let dev = &cl.development;
        let (factors, tail) = draw.factors_and_tail(dev, rng, picks)?;
        write_shares(&factors, tail.map(|(factor, _)| factor), shares);
        let mut at = 0;
        let mut keep = |previous: f64, next: f64| {
            if let Some(cells) = cells.as_deref_mut() {
                cells[at] = next - previous;
            }
            at += 1;
        };
        for (o, reserve) in reserves.iter_mut().enumerate() {
            let latest = cl.latest[o];
            let mut c = latest;
            for d in cl.latest_position[o]..factors.len() {
                let previous = c;
                c = draw.next(dev, &factors, d, c, rng);
                keep(previous, c);
            }
            if let Some(tail) = tail {
                let previous = c;
                c = draw.tail_step(dev, tail, c, rng);
                keep(previous, c);
            }
            *reserve = c - latest;
        }
        debug_assert!(cells.is_none_or(|c| c.len() == at));
        Ok(())
    }
}

impl MackBootstrap {
    /// The lifetime view of `column` of a single-segment cumulative
    /// triangle: each origin's reserve, simulated to the last age with
    /// Mack's parameter and process error (EVW's Appendix 1, steps 7(a) to
    /// (g)); see the [module documentation](crate::mack_bootstrap). Every
    /// origin must be observed from the first age to its latest, with no
    /// negative value, and Mack's model must fit ([`Mack::fit`]), with the
    /// [`tail`](Self::tail). A simulation whose pseudo factors the tail
    /// cannot be refitted on fails, and the call returns
    /// [`Error::TailRefit`] with the number that failed.
    ///
    /// ```
    /// use prospicio_reserving::{DevelopmentColumn, Grain, Long, MackBootstrap, Month, Triangle};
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
    /// let boot = MackBootstrap { n_sims: 2_000, seed: 42, ..Default::default() };
    /// let fit = boot.fit(&tri, "paid")?;
    /// assert_eq!(fit.reserves.dims(), ["origin"]);
    /// // 2020 is fully developed: no reserve.
    /// assert!(fit.reserves.draw_matrix().chunks(4).all(|row| row[0] == 0.0));
    /// // With the residuals centred (the default), the mean is the chain
    /// // ladder's reserve within Monte Carlo error, and the standard
    /// // deviation approximates Mack's.
    /// let cl = fit.mack.chain_ladder.total_reserve();
    /// assert!((fit.reserves.mean() / cl - 1.0).abs() < 0.05);
    /// assert!((fit.reserves.std_dev() / fit.mack.total_standard_error - 1.0).abs() < 0.2);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn fit(&self, triangle: &Triangle, column: &str) -> Result<MackBootstrapFit> {
        self.fit_observed(triangle, column, false, None)
    }

    /// [`fit`](Self::fit), keeping each simulation's future incremental
    /// cells in [`MackBootstrapFit::cells`]: each simulated cumulative
    /// value less the one before it, so that
    /// [`Indexation::reinflate_draws`](crate::Indexation::reinflate_draws)
    /// reads payments. Keeping them draws no other random number: the
    /// reserves, the patterns and the reserves' provenance are
    /// [`fit`](Self::fit)'s, bit for bit; the cells' provenance is the
    /// reserves' with `cells = incremental`. The result holds `n_sims` times
    /// the number of cells; while the fit runs they are held up to three
    /// times over (in each simulation's row, copied out, then rebuilt as
    /// the distribution). Fails with [`Error::Bootstrap`] when
    /// there is no future cell (a fully developed triangle with no tail).
    pub fn fit_with_cells(&self, triangle: &Triangle, column: &str) -> Result<MackBootstrapFit> {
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
    ) -> Result<MackBootstrapFit> {
        self.fit_by_age_observed(triangle, column, &[], with_cells, observer)
    }

    /// Lifetime bootstrap with age-specific link estimators in both
    /// the observed triangle and each resample. Keys are starting ages
    /// in months. Unlisted ages use the ordinary settings.
    pub fn fit_by_age(
        &self,
        triangle: &Triangle,
        column: &str,
        by_age: &[(crate::Lag, crate::AgeEstimator)],
    ) -> Result<MackBootstrapFit> {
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
    ) -> Result<MackBootstrapFit> {
        self.check()?;
        check_levels(&self.cell_levels)?;
        let summarise = !self.cell_levels.is_empty();
        let segment = triangle.segment(column)?;
        let (fit, draw) = self.model_by_age(&segment, by_age)?;
        let mut hasher = InputHasher::new();
        hasher.str(column);
        hash_segment(&mut hasher, &segment, &fit.mack.chain_ladder, &segment.ages);
        let layout = PatternLayout::new(
            segment.n_origins,
            vec![(
                Label::default(),
                origin_grain(&segment.origins),
                pattern_ages(&segment.ages, draw.tail.is_some()),
            )],
        );
        let mut components: Vec<ComponentKey> =
            segment.origins.iter().map(|&p| vec![p.into()]).collect();
        components.extend(layout.keys(1));
        let future = segment_cells(
            &segment.origins,
            &fit.mack.chain_ladder.latest_position,
            &segment.ages,
            draw.tail.is_some(),
        );
        // A summary needs the draws while the fit runs.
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
                self.lifetime_provenance(column, hasher),
                by_age,
                crate::AgeEstimator::of(&self.development),
            ),
            observer,
            |rng, row| {
                let (reserves, rest) = row.split_at_mut(offset);
                let (shares, values) = rest.split_at_mut(width);
                fit.run_off(
                    &draw,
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
                        .summaries(&wide, |_| &fit.mack.chain_ladder, &self.cell_levels)?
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
        let MackBootstrapSegment { mack, residuals } = fit;
        Ok(MackBootstrapFit {
            mack,
            residuals,
            reserves,
            patterns,
            cells,
            cell_summary,
        })
    }

    /// The lifetime view of `column` in every segment of a cumulative
    /// triangle, each with its own Mack model and residuals, into one joint
    /// distribution of the reserves, the segments depending on each other
    /// as [`dependence`](Self::dependence) says; see
    /// [`MackBootstrapFits`]. A failure names its segment.
    pub fn fit_segments(&self, triangle: &Triangle, column: &str) -> Result<MackBootstrapFits> {
        self.fit_segments_observed(triangle, column, false, None)
    }

    /// [`fit_segments`](Self::fit_segments), keeping each simulation's
    /// future incremental cells in [`MackBootstrapFits::cells`], as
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
    ) -> Result<MackBootstrapFits> {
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
    ) -> Result<MackBootstrapFits> {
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
    ) -> Result<MackBootstrapFits> {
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
    ) -> Result<MackBootstrapFits> {
        self.check()?;
        check_levels(&self.cell_levels)?;
        let summarise = !self.cell_levels.is_empty();
        let mut prepared = fit_each(triangle, column, |s| {
            let (fit, draw) = self.model_by_age(s, by_age)?;
            Ok((fit, draw, s.clone()))
        })?;
        let shared = match self.dependence {
            SegmentDependence::Synchronized => {
                let (shared, positions) =
                    synchronize(prepared.fits.iter().map(|(fit, _, s)| (s, fit)))?;
                for (fit, draw, _) in &mut prepared.fits {
                    draw.share(&fit.residuals, &positions);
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
        let mut runs = Vec::with_capacity(prepared.len());
        let mut layouts = Vec::with_capacity(prepared.len());
        let mut cell_segments = Vec::with_capacity(prepared.len());
        for (label, (fit, draw, segment)) in prepared.iter() {
            hasher.str(&label.to_string());
            hash_segment(&mut hasher, segment, &fit.mack.chain_ladder, &segment.ages);
            components.extend(origin_keys(label, &segment.origins));
            layouts.push((
                label.clone(),
                origin_grain(&segment.origins),
                pattern_ages(&segment.ages, draw.tail.is_some()),
            ));
            cell_segments.push((
                label.clone(),
                segment_cells(
                    &segment.origins,
                    &fit.mack.chain_ladder.latest_position,
                    &segment.ages,
                    draw.tail.is_some(),
                ),
            ));
            runs.push((fit, draw, segment, keyed.then(|| label.to_string())));
        }
        let layout = PatternLayout::new(components.len(), layouts);
        let n_reserves = components.len();
        components.extend(layout.keys(dims.len()));
        let n_before_cells = components.len();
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
                self.lifetime_provenance(column, hasher),
                by_age,
                crate::AgeEstimator::of(&self.development),
            )
            .param("segments", prepared.len())
            .param("dependence", format!("{:?}", self.dependence)),
            observer,
            |rng, row| {
                let picks = shared.map(|s| s.picks(rng));
                let (reserves, rest) = row.split_at_mut(n_reserves);
                let (shares, values) = rest.split_at_mut(n_before_cells - n_reserves);
                let mut start = 0;
                for (s, (fit, draw, segment, label)) in runs.iter().enumerate() {
                    let end = start + segment.n_origins;
                    let at = layout.offset(s) - n_reserves;
                    let segment_values = cells.as_ref().map(|c| {
                        let at = c.offset(s);
                        &mut values[at..at + c.width(s)]
                    });
                    fit.run_off(
                        draw,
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
                    |s| &prepared.fits[s].0.mack.chain_ladder,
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
        let segments = prepared.map(|(fit, _, _)| fit.clone());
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
        Ok(MackBootstrapFits {
            segments,
            reserves,
            patterns,
            cells,
            cell_summaries,
        })
    }

    fn check(&self) -> Result<()> {
        if self.n_sims == 0 {
            return Err(Error::Bootstrap("n_sims must be positive"));
        }
        Ok(())
    }

    /// The development settings as the provenance records them, with
    /// `exclude` sorted and without repeats as the ODP bootstrap records
    /// it, so that the same exclusions in another order give the same
    /// record (they give the same draws).
    fn development_provenance(&self) -> String {
        let development = Development {
            exclude: normalised(&self.development.exclude),
            ..self.development.clone()
        };
        format!("{development:?}")
    }

    fn lifetime_provenance(&self, column: &str, hasher: InputHasher) -> Provenance {
        self.with_tail(
            Provenance::new("mack_bootstrap")
                .param("n_sims", self.n_sims)
                .param("process", format!("{:?}", self.process))
                .param("development", self.development_provenance())
                .param("centre_residuals", self.centre_residuals),
        )
        .param("column", column)
        .version("prospicio-reserving", env!("CARGO_PKG_VERSION"))
        .input_hash(hasher.finish())
    }

    /// The one-year view of `column` of a single-segment cumulative
    /// triangle: the claims development result of `method` over the twelve
    /// months after the valuation, at any development grain, by
    /// re-reserving on Mack's bootstrap; see the [module
    /// documentation](crate::mack_bootstrap). Every origin must be observed
    /// from the first age to its latest (it may stop short of the latest
    /// diagonal), with no negative value, and Mack's model must fit
    /// ([`Mack::fit`]). Without a [`tail`](Self::tail), development past
    /// the oldest age moves only through the refitted method's tail; with
    /// one (or the one a pattern of its own implies), it must be the tail
    /// the method uses, its own or the one its pattern implies (or the call
    /// returns [`Error::NotSupported`]), and the origins whose tail step falls in the
    /// coming year take it and are closed (see
    /// [`crate::one_year_bootstrap`]). A simulation whose pseudo factors
    /// the tail cannot be refitted on is counted in [`Error::OneYear`].
    pub fn one_year(
        &self,
        triangle: &Triangle,
        column: &str,
        method: &OneYearMethod,
    ) -> Result<OneYearFit<MackBootstrapSegment>> {
        self.one_year_observed(triangle, column, method, None)
    }

    /// [`Self::one_year`] with progress in blocks of up to 256 simulations.
    pub fn one_year_observed(
        &self,
        triangle: &Triangle,
        column: &str,
        method: &OneYearMethod,
        observer: Option<&dyn RunObserver>,
    ) -> Result<OneYearFit<MackBootstrapSegment>> {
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
    ) -> Result<OneYearFit<MackBootstrapSegment>> {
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
    ) -> Result<OneYearFit<MackBootstrapSegment>> {
        let (boot, level_free) = self.for_method(method)?;
        boot.sims(by_age).one_year(
            triangle,
            column,
            method,
            |s| boot.one_year_model(s, level_free, by_age),
            observer,
            |hasher| boot.provenance(column, method, hasher),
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
            |hasher| boot.provenance(column, method, hasher),
        )
    }

    /// The one-year view of `column` in every segment of a cumulative
    /// triangle, each with its own Mack model and residuals, into one joint
    /// distribution of the claims development result, the segments
    /// depending on each other as [`dependence`](Self::dependence) says, as
    /// [`OdpBootstrap::one_year_segments`](crate::OdpBootstrap::one_year_segments).
    pub fn one_year_segments(
        &self,
        triangle: &Triangle,
        column: &str,
        method: &OneYearMethod,
    ) -> Result<OneYearFits<MackBootstrapSegment>> {
        self.one_year_segments_observed(triangle, column, method, None)
    }

    /// [`Self::one_year_segments`] with progress in blocks of up to 256 simulations.
    pub fn one_year_segments_observed(
        &self,
        triangle: &Triangle,
        column: &str,
        method: &OneYearMethod,
        observer: Option<&dyn RunObserver>,
    ) -> Result<OneYearFits<MackBootstrapSegment>> {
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
    ) -> Result<OneYearFits<MackBootstrapSegment>> {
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
    ) -> Result<OneYearFits<MackBootstrapSegment>> {
        let (boot, level_free) = self.for_method(method)?;
        boot.sims(by_age).one_year_segments(
            triangle,
            column,
            method,
            &boot.dependence,
            |s| boot.one_year_model(s, level_free, by_age),
            observer,
            |hasher| boot.provenance(column, method, hasher),
        )
    }

    /// The bootstrap with the pattern it simulates the one-year view of
    /// `method` with ([`one_year_pattern`](Self::one_year_pattern)), and
    /// whether it reads that pattern without its level
    /// ([`inherits_level_free`]).
    fn for_method(&self, method: &OneYearMethod) -> Result<(Self, bool)> {
        // The year's simulation takes the method's exclusions unless the
        // bootstrap sets them, and then they must be the method's.
        let exclusions =
            Exclusions::of(&self.development).for_method(&method.chain_ladder().development)?;
        let mut boot = self.clone();
        exclusions.apply(&mut boot.development);
        boot.development.pattern = self
            .one_year_pattern
            .resolve(self.development.pattern.as_ref(), method.pattern())?;
        let level_free = inherits_level_free(
            self.development.pattern.as_ref(),
            &boot.development.pattern,
            self.tail,
            method,
        );
        Ok((boot, level_free))
    }

    /// [`Self::model_by_age`], with the pattern read without its level
    /// when `level_free`.
    fn one_year_model(
        &self,
        segment: &Segment,
        level_free: bool,
        by_age: &[(crate::Lag, crate::AgeEstimator)],
    ) -> Result<(MackBootstrapSegment, MackDraw)> {
        match (&self.development.pattern, level_free) {
            (Some(p), true) => {
                let mut boot = self.clone();
                boot.development.pattern = Some(p.without_level(&segment.ages)?);
                boot.model_by_age(segment, by_age)
            }
            _ => self.model_by_age(segment, by_age),
        }
    }

    fn sims<'a>(&self, by_age: &'a [(crate::Lag, crate::AgeEstimator)]) -> Sims<'a> {
        Sims {
            by_age,
            bootstrap_average: self.development.average,
            n_sims: self.n_sims,
            seed: self.seed,
            tail: self.tail,
            pattern: self.development.pattern.clone(),
        }
    }

    #[cfg(test)]
    pub(crate) fn model(&self, segment: &Segment) -> Result<(MackBootstrapSegment, MackDraw)> {
        self.model_by_age(segment, &[])
    }

    /// Mack's model of one segment with the bootstrap's tail, its residuals
    /// and links, and the tail each simulation draws.
    fn model_by_age(
        &self,
        segment: &Segment,
        by_age: &[(crate::Lag, crate::AgeEstimator)],
    ) -> Result<(MackBootstrapSegment, MackDraw)> {
        if by_age.is_empty() {
            self.development.reject_geometric("Mack's bootstrap")?;
        }
        if segment.is_latest_diagonal_only() {
            return Err(Error::LatestDiagonalOnly {
                method: "Mack's bootstrap",
            });
        }
        for o in 0..segment.n_origins {
            let (last, _) = segment.latest(o)?;
            for d in 0..=last {
                match segment.get(o, d) {
                    None => {
                        return Err(Error::Bootstrap(
                            "every origin must be observed from the first age to its latest",
                        ));
                    }
                    Some(v) if v < 0.0 => {
                        return Err(Error::Bootstrap(
                            "Mack's bootstrap needs non-negative cumulative values",
                        ));
                    }
                    Some(_) => {}
                }
            }
        }
        let mack = Mack {
            development: self.development.clone(),
            tail: self.tail,
            tail_sigma: self.tail_sigma,
            tail_std_err: self.tail_std_err,
        }
        .fit_segment_by_age(segment, &segment.ages, by_age)?;
        let cl = &mack.chain_ladder;
        if cl.development.has_missing_factor() {
            return Err(Error::NotSupported {
                setting: "an age whose own factor could not be estimated (a fully selected sparse age)",
                method: "Mack's bootstrap",
                reason: "the bootstrap resamples the residuals of every age's own link ratios",
            });
        }
        // A constant tail's factor is drawn with Mack's standard error; an
        // estimated tail's is refitted, and a given standard error is an
        // error.
        let std_err = match self.tail {
            Tail::Constant(_) => Some(cl.tail.std_err),
            _ => self.tail_std_err,
        };
        let tail = TailDraw::new(self.tail, cl, std_err)?.map(|t| (t, cl.tail.sigma));

        let (no, nd) = (segment.n_origins, segment.n_dev);
        let dev = &cl.development;
        let (f, sigma) = (&dev.ldf, &dev.sigma);
        let mut residuals = vec![f64::NAN; no * nd];
        let mut pool = Vec::new();
        let mut links = Vec::with_capacity(nd - 1);
        let kept = self.development.kept_mask_by_age(segment, by_age)?;
        let alphas = mack.alpha_by_age();
        for k in 0..nd - 1 {
            let alpha = alphas[k];
            let pairs: Vec<(usize, f64, f64, bool)> = (0..no)
                .filter_map(|o| {
                    Some((
                        o,
                        segment.get(o, k)?,
                        segment.get(o, k + 1)?,
                        kept[o * (nd - 1) + k],
                    ))
                })
                .collect();
            let informative = pairs.iter().filter(|p| p.3 && p.1 != 0.0).count();
            if informative > 1 && sigma[k] != 0.0 {
                let n = informative as f64;
                for &(o, c, c1, _) in pairs.iter().filter(|p| p.3 && p.1 != 0.0) {
                    let r =
                        (n / (n - 1.0)).sqrt() * power(c, alpha / 2.0) * (c1 / c - f[k]) / sigma[k];
                    residuals[o * nd + k] = r;
                    pool.push(r);
                }
            }
            links.push(pairs.iter().map(|&(_, c, c1, k)| (c, c1, k)).collect());
        }
        // With every sigma zero nothing is resampled: no parameter or
        // process error.
        if pool.is_empty() && sigma.iter().any(|&s| s != 0.0) {
            return Err(Error::Bootstrap("no residuals to resample"));
        }
        let blend = Blend::of(&cl.development);
        Ok((
            MackBootstrapSegment { mack, residuals },
            MackDraw {
                alpha: alphas,
                links,
                pool: centred(pool, self.centre_residuals),
                process: self.process,
                tail,
                centre: self.centre_residuals,
                blend,
            },
        ))
    }

    fn provenance(&self, column: &str, method: &OneYearMethod, hasher: InputHasher) -> Provenance {
        self.with_tail(
            Provenance::new("mack_bootstrap_one_year")
                .param("n_sims", self.n_sims)
                .param("process", format!("{:?}", self.process))
                .param("development", self.development_provenance())
                .param("centre_residuals", self.centre_residuals),
        )
        .param("column", column)
        .param("method", format!("{method:?}"))
        .version("prospicio-reserving", env!("CARGO_PKG_VERSION"))
        .input_hash(hasher.finish())
    }

    /// `provenance` with the tail's settings when there is a tail or a
    /// pattern, which may imply one (its sigma and standard error then
    /// change the draws); without either, as it was before tails.
    fn with_tail(&self, provenance: Provenance) -> Provenance {
        if self.tail.is_none() && self.development.pattern.is_none() {
            provenance
        } else {
            provenance
                .param("tail", format!("{:?}", self.tail))
                .param("tail_sigma", format!("{:?}", self.tail_sigma))
                .param("tail_std_err", format!("{:?}", self.tail_std_err))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chain_ladder::ChainLadder;
    use crate::development::Average;
    use crate::expected_loss::BornhuetterFerguson;
    use crate::tail::Tail;
    use crate::triangle::tests::{GENINS, RAA, annual, genins, raa};
    use crate::triangle::{DevelopmentColumn, Long};
    use crate::{Grain, Month, OdpBootstrap};
    use prospicio_prob::PredictiveDistribution;

    #[test]
    fn mack_bootstrap_cells_are_increments_that_sum_to_the_reserves() {
        for tail in [Tail::default(), Tail::LogLinear] {
            let boot = MackBootstrap {
                n_sims: 200,
                seed: 5,
                tail,
                ..Default::default()
            };
            let fit = boot.fit_with_cells(&raa(), "values").unwrap();
            let plain = boot.fit(&raa(), "values").unwrap();
            assert!(plain.cells.is_none());
            assert_eq!(fit.reserves.draw_matrix(), plain.reserves.draw_matrix());
            assert_eq!(fit.patterns, plain.patterns);
            assert_eq!(fit.reserves.provenance(), plain.reserves.provenance());
            let cells = fit.cells.unwrap();
            let with_tail = !tail.is_none();
            let per = |o: usize| o + usize::from(with_tail);
            assert_eq!(cells.n_components(), (0..10).map(per).sum::<usize>());
            assert!(
                cells
                    .provenance()
                    .parameters
                    .iter()
                    .any(|(k, v)| k == "cells" && v == "incremental")
            );
            let n = cells.n_components();
            for (row, reserves) in cells.draw_matrix().chunks_exact(n).zip(
                fit.reserves
                    .draw_matrix()
                    .chunks_exact(fit.reserves.n_components()),
            ) {
                let mut at = 0;
                for (o, &reserve) in reserves.iter().enumerate() {
                    let sum: f64 = row[at..at + per(o)].iter().sum();
                    assert!((sum - reserve).abs() <= 1e-9 * reserve.abs().max(1.0));
                    at += per(o);
                }
            }
        }
    }

    /// The default bootstrap (centred residuals) with these settings.
    fn boot(n_sims: usize, seed: u64, process: MackProcess) -> MackBootstrap {
        MackBootstrap {
            n_sims,
            seed,
            process,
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

    /// Standard deviation of `x` and its Monte Carlo standard error,
    /// `sd * sqrt((kurtosis - 1) / (4 n))`.
    fn sd_and_error(x: &[f64]) -> (f64, f64) {
        let n = x.len() as f64;
        let m = x.iter().sum::<f64>() / n;
        let m2 = x.iter().map(|v| (v - m).powi(2)).sum::<f64>() / n;
        let m4 = x.iter().map(|v| (v - m).powi(4)).sum::<f64>() / n;
        (
            m2.sqrt(),
            m2.sqrt() * ((m4 / (m2 * m2) - 1.0) / (4.0 * n)).sqrt(),
        )
    }

    fn average(average: Average) -> Development {
        Development {
            average,
            ..Default::default()
        }
    }

    /// RAA as `paid`, with a `premium` of 20,000 per origin.
    fn raa_premium() -> Triangle {
        let (mut origin, mut ages, mut paid) = (vec![], vec![], vec![]);
        for (k, row) in RAA.iter().enumerate() {
            for (d, &v) in row.iter().enumerate() {
                origin.push(Month::january(1981 + k as i32));
                ages.push(12 * (d as u32 + 1));
                paid.push(v);
            }
        }
        Triangle::from_long(&Long {
            keys: &[],
            origin: &origin,
            development: DevelopmentColumn::Age(&ages),
            values: &[("paid", &paid), ("premium", &[20_000.0; 55])],
            origin_grain: Grain::Year,
            development_grain: Grain::Year,
            cumulative: true,
        })
        .unwrap()
    }

    #[test]
    fn residuals_are_standardized_per_factor() {
        // sigma_k^2 = sum(C^alpha (F - f)^2) / (n_k - 1), so the
        // n_k / (n_k - 1) adjustment makes each factor's squared residuals
        // sum to n_k, for every weighting. The last factor rests on one link
        // ratio: none.
        for avg in [Average::Volume, Average::Simple, Average::Regression] {
            let b = MackBootstrap {
                development: average(avg),
                ..boot(10, 0, MackProcess::Gamma)
            };
            let fit = b.one_year(&raa(), "values", &chain_ladder()).unwrap();
            let r = &fit.bootstrap.residuals;
            assert_eq!(
                fit.bootstrap.mack.chain_ladder.development.alpha,
                avg.alpha().unwrap()
            );
            for k in 0..9 {
                let links: Vec<f64> = (0..9 - k).map(|o| r[o * 10 + k]).collect();
                if k == 8 {
                    assert!(links.iter().all(|x| x.is_nan()), "{avg:?}");
                    continue;
                }
                let n = links.len() as f64;
                let ss: f64 = links.iter().map(|x| x * x).sum();
                assert!((ss - n).abs() < 1e-9, "{avg:?} factor {k}: {ss} vs {n}");
            }
            // No link from an origin's latest value.
            assert!((0..10).all(|o| r[o * 10 + 9 - o].is_nan()));
        }
    }

    #[test]
    fn one_cell_left_follows_mack_for_every_weighting() {
        // RAA 1982 has one cell left, from the last factor, which rests on
        // 1981's link alone: f* = f + r sigma / C81^(alpha / 2). So its CDR,
        // U0 - C*, has variance sigma^2 (C82^2 v / C81^alpha + C82^(2 - alpha))
        // with v the variance of the resampled residuals: Mack's own
        // parameter and process variance for 1982 when v = 1.
        let n_sims = 5_000;
        for avg in [Average::Volume, Average::Simple, Average::Regression] {
            let alpha = avg.alpha().unwrap();
            let fit = MackBootstrap {
                development: average(avg),
                ..boot(n_sims, 5, MackProcess::Gamma)
            }
            .one_year(&raa(), "values", &chain_ladder())
            .unwrap();
            let pool: Vec<f64> = fit
                .bootstrap
                .residuals
                .iter()
                .copied()
                .filter(|r| !r.is_nan())
                .collect();
            let m = pool.iter().sum::<f64>() / pool.len() as f64;
            let v = pool.iter().map(|r| (r - m).powi(2)).sum::<f64>() / pool.len() as f64;
            let sigma = fit.bootstrap.mack.chain_ladder.development.sigma[8];
            let (c81, c82) = (RAA[0][8], RAA[1][8]);
            let want =
                (sigma.powi(2) * (c82 * c82 * v / c81.powf(alpha) + c82.powf(2.0 - alpha))).sqrt();
            let (sd, error) = sd_and_error(&column(&fit.cdr, 1));
            assert!(
                (sd - want).abs() < 5.0 * error,
                "{avg:?}: {sd} vs {want} (5 SE {})",
                5.0 * error
            );
            // And so Mack's analytic standard error, up to v.
            let mack = Mack {
                development: average(avg),
                ..Default::default()
            }
            .fit(&raa(), "values")
            .unwrap();
            assert!((v - 1.0).abs() < 0.05, "{avg:?}: v = {v}");
            assert!(
                (want / mack.standard_error[1] - 1.0).abs() < 0.05,
                "{avg:?}: {want} vs Mack {}",
                mack.standard_error[1]
            );
        }
    }

    #[test]
    fn centred_residuals_remove_the_mean_bias() {
        // RAA's pool of residuals has mean m = 0.14 (its mean square is 1),
        // so EVW's uncentred resampling biases every pseudo factor upwards
        // and the total CDR's mean is about -0.2 of its standard deviation,
        // far beyond the mean's Monte Carlo standard error sd / sqrt(n).
        // Centred, the Gamma's and the residuals process's means are both
        // within that error of Merz and Wuthrich's zero.
        let n_sims = 4_000;
        let mean_and_error = |centre_residuals, process| {
            let fit = MackBootstrap {
                centre_residuals,
                ..boot(n_sims, 11, process)
            }
            .one_year(&raa(), "values", &chain_ladder())
            .unwrap();
            let pool: Vec<f64> = fit
                .bootstrap
                .residuals
                .iter()
                .copied()
                .filter(|r| !r.is_nan())
                .collect();
            let n = pool.len() as f64;
            let m = pool.iter().sum::<f64>() / n;
            assert!((m - 0.14).abs() < 0.005, "pool mean {m}");
            assert!((pool.iter().map(|r| r * r).sum::<f64>() / n - 1.0).abs() < 1e-9);
            let totals: Vec<f64> = fit
                .cdr
                .draw_matrix()
                .chunks(10)
                .map(|r| r.iter().sum())
                .collect();
            let (sd, _) = sd_and_error(&totals);
            let mean = totals.iter().sum::<f64>() / n_sims as f64;
            (mean, sd / (n_sims as f64).sqrt())
        };
        let (mean, error) = mean_and_error(false, MackProcess::Gamma);
        assert!(mean < -8.0 * error, "uncentred: {mean} ({error})");
        for process in [MackProcess::Gamma, MackProcess::Residuals] {
            let (mean, error) = mean_and_error(true, process);
            assert!(
                mean.abs() < 4.0 * error,
                "{process:?} centred: {mean} ({error})"
            );
        }
    }

    #[test]
    fn every_process_has_mack_variance() {
        // The process shapes differ, not their variance: on GenIns every
        // one gives Merz-Wuthrich's total within Monte Carlo error, and
        // parameter error alone is narrower.
        let mw = Mack::default()
            .fit(&genins(), "values")
            .unwrap()
            .claims_development_result()
            .unwrap()
            .total_one_year_standard_error;
        let total = |process| {
            let fit = boot(5_000, 9, process)
                .one_year(&genins(), "values", &chain_ladder())
                .unwrap();
            let totals: Vec<f64> = fit
                .cdr
                .draw_matrix()
                .chunks(10)
                .map(|r| r.iter().sum())
                .collect();
            sd_and_error(&totals)
        };
        for process in [
            MackProcess::Gamma,
            MackProcess::Lognormal,
            MackProcess::Residuals,
            MackProcess::Normal,
        ] {
            let (sd, error) = total(process);
            assert!((sd - mw).abs() < 5.0 * error, "{process:?}: {sd} vs {mw}");
        }
        assert!(total(MackProcess::None).0 < 0.8 * mw);
    }

    #[test]
    fn positive_processes_stay_positive() {
        // RAA's 1990 starts at 2,063 with sigma_0 = 167: its next value is
        // often negative under the normal. Under the Gamma or lognormal it
        // is negative only when its mean is, a pseudo first factor below
        // zero (its standard deviation is a third of the factor). Each
        // simulation resamples its pseudo factors on its own stream before
        // any process draw, so the two share them however many uniforms a
        // process draw takes (the lognormal one, the Gamma at least two):
        // where the lognormal goes negative, so does the Gamma's mean, and
        // the Gamma of its absolute value is negated: the value is negative
        // there too. Its shape is below 1 there, so the draw is often tiny
        // and can round to zero when the test rebuilds the closing value as
        // `u0 - cdr` (as all 3 do at this seed), but it need not be. The
        // closing ultimate is that value times the refitted factors to
        // ultimate, all positive, so it has the value's sign.
        // Centred (the default), the pseudo factors lose RAA's upward bias
        // and a few more go below zero (3 at this seed, none uncentred).
        let closing = |process| {
            let fit = boot(2_000, 3, process)
                .one_year(&raa(), "values", &chain_ladder())
                .unwrap();
            let u0 = fit.opening_ultimate[9];
            column(&fit.cdr, 9)
                .iter()
                .map(|x| u0 - x)
                .collect::<Vec<f64>>()
        };
        let negative = |x: &[f64]| (0..x.len()).filter(|&i| x[i] < 0.0).collect::<Vec<_>>();
        let (gamma, lognormal) = (closing(MackProcess::Gamma), closing(MackProcess::Lognormal));
        let below = negative(&lognormal);
        assert_eq!(below.len(), 3);
        // The signs agree: non-positive exactly where the lognormal is
        // negative, non-negative everywhere else.
        for (i, (&g, &l)) in gamma.iter().zip(&lognormal).enumerate() {
            assert!(if l < 0.0 { g <= 0.0 } else { g >= 0.0 }, "{i}: {g} vs {l}");
        }
        assert!(negative(&closing(MackProcess::Normal)).len() > 10 * below.len());
    }

    #[test]
    fn reproducible_by_seed_and_thread_count() {
        let run = |seed| {
            boot(300, seed, MackProcess::Gamma)
                .one_year(&raa(), "values", &chain_ladder())
                .unwrap()
        };
        let a = run(7);
        assert_eq!(a.cdr.draw_matrix(), run(7).cdr.draw_matrix());
        assert_ne!(a.cdr.draw_matrix(), run(8).cdr.draw_matrix());
        let one_thread = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| run(7));
        assert_eq!(a.cdr.draw_matrix(), one_thread.cdr.draw_matrix());
        assert_eq!(a.cdr.provenance().model, "mack_bootstrap_one_year");
        // The ODP on the same seed opens on the same ultimate but draws
        // differently.
        let odp = OdpBootstrap {
            n_sims: 300,
            seed: 7,
            ..Default::default()
        }
        .one_year(&raa(), "values", &chain_ladder())
        .unwrap();
        assert_ne!(a.cdr.draw_matrix(), odp.cdr.draw_matrix());
        assert_eq!(a.opening_ultimate, odp.opening_ultimate);
    }

    #[test]
    fn every_method_rereserves() {
        // The oldest origin gets no new cell: with no tail it does not
        // move; a log-linear tail refitted on the new factors moves it.
        let tri = raa_premium();
        let b = boot(300, 2, MackProcess::Gamma);
        let plain = b.one_year(&tri, "paid", &chain_ladder()).unwrap();
        assert!(column(&plain.cdr, 0).iter().all(|&x| x == 0.0));
        let tailed = OneYearMethod::ChainLadder(ChainLadder {
            tail: Tail::LogLinear,
            ..Default::default()
        });
        let fit = b.one_year(&tri, "paid", &tailed).unwrap();
        assert!(column(&fit.cdr, 0).iter().any(|&x| x != 0.0));
        let bf = BornhuetterFerguson {
            apriori: 0.8.into(),
            ..Default::default()
        };
        let method = OneYearMethod::BornhuetterFerguson(bf.clone(), "premium".into());
        let fit = b.one_year(&tri, "paid", &method).unwrap();
        assert_eq!(
            fit.opening_ultimate,
            bf.fit(&tri, "paid", "premium").unwrap().ultimate
        );
        assert!(column(&fit.cdr, 9).iter().any(|&x| x != 0.0));
    }

    #[test]
    fn segments_share_one_joint_distribution() {
        let origin =
            [2019, 2019, 2019, 2019, 2020, 2020, 2020, 2021, 2021, 2022].map(Month::january);
        let ages = [12, 24, 36, 48, 12, 24, 36, 12, 24, 12];
        let paid = [
            100.0, 150.0, 165.0, 170.0, 110.0, 170.0, 180.0, 120.0, 175.0, 130.0,
        ];
        let tri = Triangle::from_long(&Long {
            keys: &[("lob", &[["Auto"; 10], ["Home"; 10]].concat())],
            origin: &[origin, origin].concat(),
            development: DevelopmentColumn::Age(&[ages, ages].concat()),
            values: &[("paid", &[paid, paid.map(|v| v * 3.0)].concat())],
            origin_grain: Grain::Year,
            development_grain: Grain::Year,
            cumulative: true,
        })
        .unwrap();
        let fits = boot(400, 5, MackProcess::Gamma)
            .one_year_segments(&tri, "paid", &chain_ladder())
            .unwrap();
        assert_eq!(fits.cdr.dims(), ["lob", "origin"]);
        assert_eq!(fits.cdr.n_components(), 8);
        // Mack's bootstrap has no scale column.
        let totals = fits.totals();
        let names: Vec<&str> = totals.values.iter().map(|(n, _)| n.as_str()).collect();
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
        let home = fits.segment(&[("lob", "Home")]).unwrap();
        assert_eq!(home.cdr.n_components(), 4);
        assert_eq!(home.cdr.dims(), ["lob", "origin"]);
    }

    #[test]
    fn exact_pattern_runs_off_without_variance() {
        // On an exact pattern every sigma is zero: no parameter or process
        // error, so every simulation's reserve is the chain ladder's. (A
        // fifth origin gives the last factor two link ratios: a lone one's
        // sigma cannot be interpolated from sigmas that are all zero.)
        let tri = annual(
            2019,
            &[
                &[4.0, 8.0, 12.0, 15.0],
                &[8.0, 16.0, 24.0, 30.0],
                &[12.0, 24.0, 36.0],
                &[16.0, 32.0],
                &[20.0],
            ],
        );
        for process in [MackProcess::Gamma, MackProcess::Residuals] {
            let fit = boot(50, 3, process).fit(&tri, "values").unwrap();
            let cl = &fit.mack.chain_ladder;
            assert!(cl.development.sigma.iter().all(|&s| s == 0.0));
            let want: Vec<f64> = cl
                .ultimate
                .iter()
                .zip(&cl.latest)
                .map(|(u, l)| u - l)
                .collect();
            assert_eq!(want, [0.0, 0.0, 9.0, 28.0, 55.0]);
            assert!(fit.reserves.draw_matrix().chunks(5).all(|row| row == want));
        }
    }

    #[test]
    fn one_cell_left_draws_as_the_one_year_view() {
        // RAA 1982 has one cell left, and the oldest origin none, so 1982's
        // cell is the first process draw after the pseudo factors in both
        // views, from the same stream: its lifetime reserve plus its
        // one-year CDR is its opening reserve in every simulation.
        let b = boot(500, 13, MackProcess::Gamma);
        let lifetime = b.fit(&raa(), "values").unwrap();
        let one_year = b.one_year(&raa(), "values", &chain_ladder()).unwrap();
        let opening = one_year.opening_reserve[1];
        let reserve = column(&lifetime.reserves, 1);
        let cdr = column(&one_year.cdr, 1);
        assert!(reserve.iter().any(|&r| r != reserve[0]));
        for (r, c) in reserve.iter().zip(&cdr) {
            assert!(
                (r + c - opening).abs() < 1e-9 * opening,
                "{r} + {c} vs {opening}"
            );
        }
        // The fully developed origin has no reserve.
        assert!(column(&lifetime.reserves, 0).iter().all(|&r| r == 0.0));
    }

    #[test]
    fn lifetime_mean_is_the_chain_ladder_only_when_centred() {
        // RAA's pool has mean 0.14, which biases every pseudo factor
        // upwards, and compounded over an origin's remaining factors the
        // mean total reserve far above the chain ladder's (about 17%: 1.154
        // to 1.180 times it over seeds 1 to 20 at 4,000 simulations, or 17.8
        // to 20.3 Monte Carlo standard errors, so the bound of 12 does not
        // hang on the seed). Centred, the pseudo factors are unbiased and independent
        // of each other and of the cell they multiply, so the mean reserve
        // is the chain ladder's: within four Monte Carlo standard errors.
        let n_sims = 4_000;
        let z = |centre_residuals| {
            let fit = MackBootstrap {
                centre_residuals,
                ..boot(n_sims, 17, MackProcess::Gamma)
            }
            .fit(&raa(), "values")
            .unwrap();
            let cl = fit.mack.chain_ladder.total_reserve();
            let totals: Vec<f64> = fit
                .reserves
                .draw_matrix()
                .chunks(10)
                .map(|r| r.iter().sum())
                .collect();
            let (sd, _) = sd_and_error(&totals);
            let mean = totals.iter().sum::<f64>() / n_sims as f64;
            (mean - cl) / (sd / (n_sims as f64).sqrt())
        };
        let uncentred = z(false);
        assert!(uncentred > 12.0, "uncentred: {uncentred}");
        let centred = z(true);
        assert!(centred.abs() < 4.0, "centred: {centred}");
    }

    #[test]
    fn lifetime_process_error_widens_and_is_wider_than_one_year() {
        // On GenIns Mack's parameter error is 0.64 of the total standard
        // error and Merz and Wuthrich's one-year view 0.73.
        let tri = genins();
        let total_sd = |process| {
            let fit = boot(2_000, 4, process).fit(&tri, "values").unwrap();
            fit.reserves.std_dev()
        };
        let full = total_sd(MackProcess::Gamma);
        assert!(total_sd(MackProcess::None) < 0.8 * full);
        let one_year = boot(2_000, 4, MackProcess::Gamma)
            .one_year(&tri, "values", &chain_ladder())
            .unwrap();
        assert!(one_year.cdr.std_dev() < 0.85 * full);
    }

    #[test]
    fn lifetime_reproducible_by_seed_and_thread_count() {
        let run = |seed| {
            boot(300, seed, MackProcess::Gamma)
                .fit(&raa(), "values")
                .unwrap()
        };
        let a = run(7);
        assert_eq!(a.reserves.draw_matrix(), run(7).reserves.draw_matrix());
        assert_ne!(a.reserves.draw_matrix(), run(8).reserves.draw_matrix());
        let one_thread = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| run(7));
        assert_eq!(a.reserves.draw_matrix(), one_thread.reserves.draw_matrix());
        assert_eq!(a.reserves.provenance().model, "mack_bootstrap");
        assert_eq!(a.reserves.dims(), ["origin"]);
        // A single segment through `fit_segments` draws the same values.
        let fits = boot(300, 7, MackProcess::Gamma)
            .fit_segments(&raa(), "values")
            .unwrap();
        assert_eq!(a.reserves.draw_matrix(), fits.reserves.draw_matrix());
        let bits = |r: &[f64]| r.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&a.residuals), bits(&fits.segments.fits[0].residuals));
    }

    #[test]
    fn lifetime_segments_share_one_joint_distribution() {
        let origin =
            [2019, 2019, 2019, 2019, 2020, 2020, 2020, 2021, 2021, 2022].map(Month::january);
        let ages = [12, 24, 36, 48, 12, 24, 36, 12, 24, 12];
        let paid = [
            100.0, 150.0, 165.0, 170.0, 110.0, 170.0, 180.0, 120.0, 175.0, 130.0,
        ];
        let tri = Triangle::from_long(&Long {
            keys: &[("lob", &[["Auto"; 10], ["Home"; 10]].concat())],
            origin: &[origin, origin].concat(),
            development: DevelopmentColumn::Age(&[ages, ages].concat()),
            values: &[("paid", &[paid, paid.map(|v| v * 3.0)].concat())],
            origin_grain: Grain::Year,
            development_grain: Grain::Year,
            cumulative: true,
        })
        .unwrap();
        let fits = boot(400, 5, MackProcess::Gamma)
            .fit_segments(&tri, "paid")
            .unwrap();
        assert_eq!(fits.reserves.dims(), ["lob", "origin"]);
        assert_eq!(fits.reserves.n_components(), 8);
        let long = fits.to_long();
        assert_eq!(long.n_rows(), 8);
        let names: Vec<&str> = long.values.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(names, ["latest", "ultimate", "reserve", "mean", "std_dev"]);
        let totals = fits.totals();
        assert_eq!(totals.column("std_dev").unwrap().len(), 2);
        let home = fits.segment(&[("lob", "Home")]).unwrap();
        assert_eq!(home.reserves.n_components(), 4);
        assert_eq!(home.reserves.dims(), ["lob", "origin"]);
        let home_draws = column(&fits.reserves, 7);
        assert_eq!(column(&home.reserves, 3), home_draws);
        assert!(fits.segment(&[("lob", "Boat")]).is_err());
    }

    #[test]
    fn lifetime_errors() {
        let negative = annual(
            2020,
            &[
                &[4.0, 8.0, 12.0, 15.0],
                &[-8.0, 16.0, 24.0],
                &[12.0, 25.0],
                &[16.0],
            ],
        );
        let b = boot(10, 0, MackProcess::Gamma);
        assert_eq!(
            b.fit(&negative, "values").unwrap_err(),
            Error::Bootstrap("Mack's bootstrap needs non-negative cumulative values")
        );
        assert_eq!(
            boot(0, 0, MackProcess::Gamma)
                .fit_segments(&raa(), "values")
                .unwrap_err(),
            Error::Bootstrap("n_sims must be positive")
        );
    }

    #[test]
    fn errors() {
        let b = boot(10, 0, MackProcess::Gamma);
        let negative = annual(
            2020,
            &[
                &[4.0, 8.0, 12.0, 15.0],
                &[-8.0, 16.0, 24.0],
                &[12.0, 25.0],
                &[16.0],
            ],
        );
        assert_eq!(
            b.one_year(&negative, "values", &chain_ladder())
                .unwrap_err(),
            Error::Bootstrap("Mack's bootstrap needs non-negative cumulative values")
        );
        // 2021 has no value at 24 months.
        let origin = [2020, 2020, 2020, 2020, 2021, 2021, 2022, 2022, 2023].map(Month::january);
        let holes = Triangle::from_long(&Long {
            keys: &[],
            origin: &origin,
            development: DevelopmentColumn::Age(&[12, 24, 36, 48, 12, 36, 12, 24, 12]),
            values: &[(
                "values",
                &[4.0, 8.0, 12.0, 15.0, 7.0, 25.0, 12.0, 25.0, 16.0],
            )],
            origin_grain: Grain::Year,
            development_grain: Grain::Year,
            cumulative: true,
        })
        .unwrap();
        assert_eq!(
            b.one_year(&holes, "values", &chain_ladder()).unwrap_err(),
            Error::Bootstrap("every origin must be observed from the first age to its latest")
        );
        let tiny = annual(2020, &[&[1.0, 2.0], &[1.0]]);
        assert!(matches!(
            b.one_year(&tiny, "values", &chain_ladder()),
            Err(Error::TooFewAges { .. })
        ));
        assert_eq!(
            boot(0, 0, MackProcess::Gamma)
                .one_year(&raa(), "values", &chain_ladder())
                .unwrap_err(),
            Error::Bootstrap("n_sims must be positive")
        );
    }

    /// The lifetime view of RAA with this tail.
    fn tailed(n_sims: usize, process: MackProcess, tail: Tail) -> MackBootstrap {
        MackBootstrap {
            tail,
            ..boot(n_sims, 21, process)
        }
    }

    #[test]
    fn no_tail_draws_as_before() {
        // A constant 1 at the oldest age is no tail whatever its decay or
        // the given sigma and standard error (unused, as in Mack): the
        // same draws and provenance as the default.
        let plain = boot(300, 7, MackProcess::Gamma)
            .fit(&raa(), "values")
            .unwrap();
        let one = MackBootstrap {
            tail: Tail::Constant(crate::TailConstant {
                factor: 1.0,
                decay: 0.75,
                attachment_age: None,
            }),
            tail_sigma: Some(3.0),
            tail_std_err: Some(0.1),
            ..boot(300, 7, MackProcess::Gamma)
        }
        .fit(&raa(), "values")
        .unwrap();
        assert_eq!(plain.reserves.draw_matrix(), one.reserves.draw_matrix());
        assert_eq!(plain.reserves.provenance(), one.reserves.provenance());
        assert_eq!(plain.mack, one.mack);
    }

    #[test]
    fn oldest_origin_takes_mack_tail_step() {
        // RAA 1981 is at the last age, so its reserve is the tail step
        // alone: the observed latest value C times a factor drawn from the
        // lognormal with mean 1.05 and standard deviation 0.003, plus the
        // process error of variance 1.5^2 C. Its variance is
        // C^2 0.003^2 + 1.5^2 C exactly, Mack's (R's MackChainLadder(tail =
        // 1.05, tail.se = 0.003, tail.sigma = 1.5) for the oldest origin),
        // and its mean 0.05 C.
        let n_sims = 20_000;
        let fit = MackBootstrap {
            tail_sigma: Some(1.5),
            tail_std_err: Some(0.003),
            ..tailed(n_sims, MackProcess::Gamma, 1.05.into())
        }
        .fit(&raa(), "values")
        .unwrap();
        let c = RAA[0][9];
        assert_eq!(fit.mack.chain_ladder.latest[0], c);
        let want = (c * c * 0.003f64.powi(2) + 1.5f64.powi(2) * c).sqrt();
        assert!((fit.mack.standard_error[0] - want).abs() < 1e-9 * want);
        let x = column(&fit.reserves, 0);
        let (sd, error) = sd_and_error(&x);
        assert!((sd - want).abs() < 5.0 * error, "{sd} vs {want} ({error})");
        let mean = x.iter().sum::<f64>() / n_sims as f64;
        let mean_error = sd / (n_sims as f64).sqrt();
        assert!((mean - 0.05 * c).abs() < 5.0 * mean_error, "{mean}");
        // Every origin carries the tail.
        let plain = boot(n_sims, 21, MackProcess::Gamma)
            .fit(&raa(), "values")
            .unwrap();
        for j in 1..10 {
            let (tailed_sd, _) = sd_and_error(&column(&fit.reserves, j));
            let (plain_sd, _) = sd_and_error(&column(&plain.reserves, j));
            assert!(tailed_sd > plain_sd, "{j}: {tailed_sd} vs {plain_sd}");
        }
    }

    #[test]
    fn estimated_tail_is_refitted_on_the_pseudo_factors() {
        // Parameter error alone: simulation i's oldest origin's reserve is
        // C (T* - 1), T* the log-linear tail refitted on simulation i's
        // pseudo factors, drawn from stream i as the bootstrap draws them.
        let b = tailed(500, MackProcess::None, Tail::LogLinear);
        let fit = b.fit(&raa(), "values").unwrap();
        let segment = raa().segment("values").unwrap();
        let (model, draw) = b.model(&segment).unwrap();
        let dev = &model.mack.chain_ladder.development;
        let c = model.mack.chain_ladder.latest[0];
        let mut tails = Vec::new();
        for i in [0, 3, 499] {
            let mut rng = StreamRng::new(21, i);
            let factors = draw.factors(dev, &mut rng, None);
            let refit = Tail::LogLinear
                .fit(&crate::DevelopmentFit {
                    ldf: factors,
                    ..dev.clone()
                })
                .unwrap()
                .factor;
            assert_eq!(fit.reserves.row(i as usize).unwrap()[0], refit * c - c);
            tails.push(refit);
        }
        assert!(tails.windows(2).all(|w| w[0] != w[1]));
        // A constant tail without process error is the lognormal's draw
        // after the pseudo factors.
        let b = tailed(50, MackProcess::None, 1.05.into());
        let fit = b.fit(&raa(), "values").unwrap();
        let se = fit.mack.chain_ladder.tail.std_err;
        assert!(se > 0.0);
        let lognormal = Lognormal::from_mean_cv(1.05, se / 1.05).unwrap();
        let (_, draw) = b.model(&segment).unwrap();
        let mut rng = StreamRng::new(21, 4);
        draw.factors(dev, &mut rng, None);
        let factor = lognormal.sample_one(&mut rng);
        let got = fit.reserves.row(4).unwrap()[0];
        assert!(
            (got - (factor * c - c)).abs() < 1e-9 * c,
            "{got} vs {}",
            factor * c - c
        );
    }

    #[test]
    fn a_failed_tail_refit_is_counted_and_reported() {
        // The last two factors are barely above 1, so a curve fitted to
        // them alone fails whenever a pseudo factor dips below 1.00001.
        let tri = annual(
            2018,
            &[
                &[100.0, 200.0, 250.0, 260.0, 260.5, 260.6],
                &[110.0, 215.0, 270.0, 282.0, 282.0],
                &[120.0, 240.0, 300.0, 312.0],
                &[100.0, 205.0, 255.0],
                &[105.0, 210.0],
                &[100.0],
            ],
        );
        let curve = Tail::Curve(crate::TailCurve {
            fit_period: (Some(48), None),
            ..Default::default()
        });
        assert!(
            Mack {
                tail: curve,
                ..Default::default()
            }
            .fit(&tri, "values")
            .is_ok()
        );
        let err = MackBootstrap {
            tail: curve,
            ..boot(200, 1, MackProcess::Gamma)
        }
        .fit(&tri, "values")
        .unwrap_err();
        match err {
            Error::TailRefit {
                failed,
                n_sims,
                source,
            } => {
                assert!(failed > 0 && failed < n_sims, "{failed} of {n_sims}");
                assert!(matches!(*source, Error::Tail(_)), "{source}");
            }
            e => panic!("{e}"),
        }
        let odp = OdpBootstrap {
            n_sims: 200,
            tail: curve,
            ..Default::default()
        }
        .fit(&tri, "values");
        assert!(matches!(odp, Err(Error::TailRefit { .. })), "{odp:?}");
    }

    /// Annual cumulative values from 2018 whose late factors are well above
    /// 1.
    const STEADY: [&[f64]; 6] = [
        &[100.0, 200.0, 250.0, 300.0, 345.0, 380.0],
        &[110.0, 215.0, 270.0, 322.0, 372.0],
        &[120.0, 240.0, 300.0, 358.0],
        &[100.0, 205.0, 255.0],
        &[105.0, 210.0],
        &[100.0],
    ];

    /// Annual cumulative values from 2018 whose last two factors are barely
    /// above 1 (the triangle of `a_failed_tail_refit_is_counted_and_reported`).
    const FLAT: [&[f64]; 6] = [
        &[100.0, 200.0, 250.0, 260.0, 260.5, 260.6],
        &[110.0, 215.0, 270.0, 282.0, 282.0],
        &[120.0, 240.0, 300.0, 312.0],
        &[100.0, 205.0, 255.0],
        &[105.0, 210.0],
        &[100.0],
    ];

    /// [`STEADY`] and [`FLAT`] as the segments `Steady` and `Flat` of `lob`.
    fn steady_and_flat() -> Triangle {
        let (mut lob, mut origin, mut ages, mut paid) = (vec![], vec![], vec![], vec![]);
        for (name, rows) in [("Steady", STEADY), ("Flat", FLAT)] {
            for (k, row) in rows.iter().enumerate() {
                for (d, &v) in row.iter().enumerate() {
                    lob.push(name);
                    origin.push(Month::january(2018 + k as i32));
                    ages.push(12 * (d as u32 + 1));
                    paid.push(v);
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
    fn segments_each_take_the_tail() {
        // A fixed constant tail (no standard error) and no process error:
        // each segment's oldest origin, at the last age, has the reserve
        // C (1.05 - 1) in every simulation of Mack's bootstrap, C its own
        // latest value. The ODP's oldest origin develops on its pseudo
        // latest value, so its mean is near 0.05 C; without a tail it is 0.
        let tri = steady_and_flat();
        let latest = [("Steady", 380.0), ("Flat", 260.6)];
        let fits = MackBootstrap {
            tail: 1.05.into(),
            tail_std_err: Some(0.0),
            ..boot(500, 3, MackProcess::None)
        }
        .fit_segments(&tri, "paid")
        .unwrap();
        assert_eq!(fits.reserves.n_components(), 12);
        for (s, c) in latest {
            let fit = fits.segment(&[("lob", s)]).unwrap();
            let tail = &fit.segments.iter().next().unwrap().1.mack.chain_ladder.tail;
            assert!((tail.factor - 1.05).abs() < 1e-12, "{s}");
            let want = c * tail.factor - c;
            assert!(column(&fit.reserves, 0).iter().all(|&r| r == want), "{s}");
        }
        for tail in [Tail::default(), 1.05.into()] {
            let fits = OdpBootstrap {
                n_sims: 2_000,
                process: crate::ProcessDistribution::None,
                tail,
                ..Default::default()
            }
            .fit_segments(&tri, "paid")
            .unwrap();
            for (s, c) in latest {
                let x = column(&fits.segment(&[("lob", s)]).unwrap().reserves, 0);
                let mean = x.iter().sum::<f64>() / x.len() as f64;
                if tail.is_none() {
                    assert_eq!(mean, 0.0);
                } else {
                    assert!((mean / (0.05 * c) - 1.0).abs() < 0.1, "{s}: {mean}");
                }
            }
        }
    }

    #[test]
    fn a_failed_refit_names_its_segment() {
        // The curve fitted from 48 months refits on every simulation of the
        // steady segment and fails on some of the flat one's: the error
        // counts them and names the segment, under both models.
        let tri = steady_and_flat();
        let curve = Tail::Curve(crate::TailCurve {
            fit_period: (Some(48), None),
            ..Default::default()
        });
        let steady = annual(2018, &STEADY);
        assert!(
            MackBootstrap {
                tail: curve,
                ..boot(200, 1, MackProcess::Gamma)
            }
            .fit(&steady, "values")
            .is_ok()
        );
        assert!(
            OdpBootstrap {
                n_sims: 200,
                tail: curve,
                ..Default::default()
            }
            .fit(&steady, "values")
            .is_ok()
        );
        let mack = MackBootstrap {
            tail: curve,
            ..boot(200, 1, MackProcess::Gamma)
        }
        .fit_segments(&tri, "paid");
        let odp = OdpBootstrap {
            n_sims: 200,
            tail: curve,
            ..Default::default()
        }
        .fit_segments(&tri, "paid");
        for result in [mack.map(|_| ()), odp.map(|_| ())] {
            match result {
                Err(Error::TailRefit {
                    failed,
                    n_sims,
                    source,
                }) => {
                    assert!(failed > 0 && failed < n_sims, "{failed} of {n_sims}");
                    match *source {
                        Error::InSegment { label, source } => {
                            assert!(label.contains("Flat"), "{label}");
                            assert!(matches!(*source, Error::Tail(_)), "{source}");
                        }
                        e => panic!("{e}"),
                    }
                }
                r => panic!("{r:?}"),
            }
        }
    }

    #[test]
    fn tail_settings_are_checked() {
        // An estimated tail gets its parameter error from the refit, so a
        // standard error is an error.
        let b = MackBootstrap {
            tail_std_err: Some(0.01),
            ..tailed(10, MackProcess::Gamma, Tail::LogLinear)
        };
        assert!(matches!(b.fit(&raa(), "values"), Err(Error::Tail(_))));
        let b = tailed(10, MackProcess::Gamma, 1.05.into());
        let bad = MackBootstrap {
            tail_sigma: Some(-1.0),
            ..b.clone()
        };
        assert!(matches!(bad.fit(&raa(), "values"), Err(Error::Tail(_))));
        // The provenance records the tail.
        let fit = b.fit(&raa(), "values").unwrap();
        assert!(format!("{:?}", fit.reserves.provenance()).contains("tail_sigma"));

        // The one-year view's method must have the bootstrap's tail
        // (decision 11), attachment and all; without a bootstrap tail any
        // method tail is allowed.
        let mismatch = crate::one_year_bootstrap::TAIL_MISMATCH;
        let early = Tail::Constant(crate::TailConstant {
            factor: 1.05,
            attachment_age: Some(84),
            ..Default::default()
        });
        for (boot_tail, method_tail) in [
            (Tail::from(1.05), Tail::default()),
            (Tail::LogLinear, 1.05.into()),
            (1.05.into(), early),
        ] {
            let b = tailed(10, MackProcess::Gamma, boot_tail);
            let method = with_tail(method_tail);
            assert_eq!(b.one_year(&raa(), "values", &method).unwrap_err(), mismatch);
            assert_eq!(
                b.one_year_segments(&raa(), "values", &method).unwrap_err(),
                mismatch
            );
        }
        for tail in [Tail::from(1.05), Tail::LogLinear, early] {
            let fit = tailed(10, MackProcess::Gamma, tail)
                .one_year(&raa(), "values", &with_tail(tail))
                .unwrap();
            assert!(format!("{:?}", fit.cdr.provenance()).contains("tail_sigma"));
        }
        let plain = boot(10, 0, MackProcess::Gamma)
            .one_year(&raa(), "values", &with_tail(1.05.into()))
            .unwrap();
        assert!(!format!("{:?}", plain.cdr.provenance()).contains("tail_sigma"));
    }

    /// The chain ladder with this tail, as a one-year method.
    fn with_tail(tail: Tail) -> OneYearMethod {
        OneYearMethod::ChainLadder(ChainLadder {
            tail,
            ..Default::default()
        })
    }

    #[test]
    fn one_year_constant_tail_scales_the_open_origins() {
        // A fixed constant tail (no standard error) draws nothing before the
        // cells, which are drawn before any tail step: every origin but the
        // oldest has the same cells as without a tail, and its opening and
        // closing ultimates are both the tail times the untailed ones, so
        // its CDR is too, simulation by simulation.
        let plain = boot(400, 9, MackProcess::Gamma)
            .one_year(&raa(), "values", &chain_ladder())
            .unwrap();
        let fit = MackBootstrap {
            tail: 1.05.into(),
            tail_std_err: Some(0.0),
            ..boot(400, 9, MackProcess::Gamma)
        }
        .one_year(&raa(), "values", &with_tail(1.05.into()))
        .unwrap();
        for j in 1..10 {
            let scale = fit.opening_ultimate[j];
            assert!((scale / plain.opening_ultimate[j] - 1.05).abs() < 1e-12);
            for (a, b) in column(&fit.cdr, j).iter().zip(column(&plain.cdr, j)) {
                assert!((a - 1.05 * b).abs() < 1e-9 * scale, "{j}: {a} vs {b}");
            }
        }
        // The oldest origin now moves: its tail step falls in the year.
        assert!(column(&plain.cdr, 0).iter().all(|&x| x == 0.0));
        assert!(column(&fit.cdr, 0).iter().any(|&x| x != 0.0));
    }

    #[test]
    fn one_year_oldest_origin_takes_mack_tail_step() {
        // RAA 1981 is at the last age, so its tail step, valued twelve
        // months on, is in the coming year and closes it: its CDR is
        // U0 - C*, C* drawn from C times the lognormal factor (mean 1.05,
        // standard deviation 0.003) with process variance 1.5^2 C. Its
        // variance is C^2 0.003^2 + 1.5^2 C, Mack's for the oldest origin,
        // and its mean zero, within five Monte Carlo standard errors; its
        // one-year view is its lifetime one.
        let n_sims = 20_000;
        let b = MackBootstrap {
            tail_sigma: Some(1.5),
            tail_std_err: Some(0.003),
            ..tailed(n_sims, MackProcess::Gamma, 1.05.into())
        };
        let fit = b
            .one_year(&raa(), "values", &with_tail(1.05.into()))
            .unwrap();
        let c = RAA[0][9];
        let want = (c * c * 0.003f64.powi(2) + 1.5f64.powi(2) * c).sqrt();
        assert!((fit.bootstrap.mack.standard_error[0] - want).abs() < 1e-9 * want);
        let x = column(&fit.cdr, 0);
        let (sd, error) = sd_and_error(&x);
        assert!((sd - want).abs() < 5.0 * error, "{sd} vs {want} ({error})");
        let mean = x.iter().sum::<f64>() / n_sims as f64;
        assert!(mean.abs() < 5.0 * sd / (n_sims as f64).sqrt(), "{mean}");
        let lifetime = MackBootstrap { seed: 22, ..b }
            .fit(&raa(), "values")
            .unwrap();
        let (life, life_error) = sd_and_error(&column(&lifetime.reserves, 0));
        assert!(
            (sd - life).abs() < 5.0 * (error * error + life_error * life_error).sqrt(),
            "one-year {sd} vs lifetime {life}"
        );
    }

    #[test]
    fn one_year_failed_tail_refit_is_counted_and_reported() {
        // The curve fitted from 48 months fails on some simulations' pseudo
        // factors of the flat triangle (as in the lifetime view): the
        // one-year view counts them, and in segments names the segment.
        let curve = Tail::Curve(crate::TailCurve {
            fit_period: (Some(48), None),
            ..Default::default()
        });
        let b = MackBootstrap {
            tail: curve,
            ..boot(200, 1, MackProcess::Gamma)
        };
        let method = with_tail(curve);
        assert!(
            b.one_year(&annual(2018, &STEADY), "values", &method)
                .is_ok()
        );
        match b.one_year(&annual(2018, &FLAT), "values", &method) {
            Err(Error::OneYear {
                failed,
                n_sims,
                source,
            }) => {
                assert!(failed > 0 && failed < n_sims, "{failed} of {n_sims}");
                assert!(matches!(*source, Error::Tail(_)), "{source}");
            }
            r => panic!("{r:?}"),
        }
        let odp = OdpBootstrap {
            n_sims: 200,
            tail: curve,
            ..Default::default()
        };
        for result in [
            b.one_year_segments(&steady_and_flat(), "paid", &method)
                .map(|_| ()),
            odp.one_year_segments(&steady_and_flat(), "paid", &method)
                .map(|_| ()),
        ] {
            match result {
                Err(Error::OneYear { source, .. }) => match *source {
                    Error::InSegment { label, source } => {
                        assert!(label.contains("Flat"), "{label}");
                        assert!(matches!(*source, Error::Tail(_)), "{source}");
                    }
                    e => panic!("{e}"),
                },
                r => panic!("{r:?}"),
            }
        }
    }

    fn bits(x: &[f64]) -> Vec<u64> {
        x.iter().map(|v| v.to_bits()).collect()
    }

    fn excluding(n_periods: Option<usize>, drop_high: usize, drop_low: usize) -> MackBootstrap {
        MackBootstrap {
            development: Development {
                n_periods,
                drop_high,
                drop_low,
                ..Default::default()
            },
            ..boot(300, 11, MackProcess::Gamma)
        }
    }

    #[test]
    fn exclusions_that_drop_nothing_leave_the_draws_alone() {
        // RAA has ten diagonals, so a window of ten or more keeps every link
        // ratio, and so do drops of nothing: same residuals, same draws.
        let base = boot(300, 11, MackProcess::Gamma)
            .fit(&raa(), "values")
            .unwrap();
        for b in [
            excluding(Some(10), 0, 0),
            excluding(Some(50), 0, 0),
            excluding(None, 0, 0),
        ] {
            let fit = b.fit(&raa(), "values").unwrap();
            assert_eq!(bits(&fit.residuals), bits(&base.residuals));
            assert_eq!(
                bits(fit.reserves.draw_matrix()),
                bits(base.reserves.draw_matrix())
            );
        }
    }

    #[test]
    fn residuals_exist_exactly_for_the_kept_links() {
        let segment = raa().segment("values").unwrap();
        for (n_periods, high, low) in [
            (Some(5), 0, 0),
            (Some(3), 0, 0),
            (None, 1, 1),
            (Some(6), 1, 0),
        ] {
            let b = excluding(n_periods, high, low);
            let mask = b.development.kept_mask(&segment).unwrap();
            let (model, draw) = b.model(&segment).unwrap();
            let dev = &model.mack.chain_ladder.development;
            let (no, nd) = (segment.n_origins, segment.n_dev);
            let mut pool = 0;
            for k in 0..nd - 1 {
                let kept = (0..no).filter(|&o| mask[o * (nd - 1) + k]).count();
                // The mask and the fit agree on what is kept.
                assert_eq!(kept, dev.n_links[k], "{n_periods:?} {high} {low}, age {k}");
                let has = kept > 1;
                pool += if has { kept } else { 0 };
                for o in 0..no {
                    let r = model.residuals[o * nd + k];
                    assert_eq!(
                        r.is_finite(),
                        has && mask[o * (nd - 1) + k],
                        "{n_periods:?} {high} {low}, origin {o} age {k}"
                    );
                }
            }
            assert_eq!(draw.pool.len(), pool);
            assert!(pool < 45, "every link is still kept");
        }
    }

    #[test]
    fn excluded_links_do_not_move_the_draw_positions_or_the_pseudo_factors() {
        // Every observed link keeps its position in the synchronized
        // stream, excluded or not.
        let segment = raa().segment("values").unwrap();
        let all = boot(10, 1, MackProcess::Gamma).model(&segment).unwrap().0;
        let some = excluding(Some(3), 0, 0).model(&segment).unwrap().0;
        assert_eq!(all.draw_positions(), some.draw_positions());
    }

    #[test]
    fn the_provenance_does_not_depend_on_the_order_of_the_exclusions() {
        let named = |exclude: Vec<crate::LinkExclusion>| MackBootstrap {
            development: Development {
                exclude,
                ..Default::default()
            },
            ..boot(10, 1, MackProcess::Gamma)
        };
        let a = crate::LinkExclusion::Origin(Month::january(1983));
        let b = crate::LinkExclusion::Link {
            origin: Month::january(1982),
            age: 12,
        };
        let one = named(vec![a, b]).fit(&raa(), "values").unwrap();
        let other = named(vec![b, a, b]).fit(&raa(), "values").unwrap();
        assert_eq!(one.reserves.provenance(), other.reserves.provenance());
        assert_eq!(
            bits(one.reserves.draw_matrix()),
            bits(other.reserves.draw_matrix())
        );
    }

    #[test]
    fn exclusions_error_cases() {
        assert!(excluding(Some(0), 0, 0).fit(&raa(), "values").is_err());
        let geometric = MackBootstrap {
            development: Development {
                average: Average::Geometric,
                n_periods: Some(3),
                ..Default::default()
            },
            ..boot(10, 1, MackProcess::Gamma)
        };
        assert!(matches!(
            geometric.fit(&raa(), "values"),
            Err(Error::NotSupported { .. })
        ));
    }

    /// The chain ladder with these link ratio exclusions, as a one-year
    /// method.
    fn method_excluding(
        n_periods: Option<usize>,
        drop_high: usize,
        drop_low: usize,
    ) -> OneYearMethod {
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
        let by_default = boot(300, 41, MackProcess::Gamma)
            .one_year(&raa(), "values", &chain_ladder())
            .unwrap();
        let want = bits(by_default.cdr.draw_matrix());
        for (n, h, l) in [(Some(50), 0, 0), (None, 0, 0)] {
            let method = method_excluding(n, h, l);
            let own = MackBootstrap {
                seed: 41,
                ..excluding(n, h, l)
            };
            for b in [boot(300, 41, MackProcess::Gamma), own] {
                let fit = b.one_year(&raa(), "values", &method).unwrap();
                assert_eq!(bits(fit.cdr.draw_matrix()), want, "{n:?}");
                assert_eq!(fit.opening_ultimate, by_default.opening_ultimate);
            }
        }
        // With segments too.
        let tri = raa_segments();
        let by_default = boot(200, 42, MackProcess::Gamma)
            .one_year_segments(&tri, "paid", &chain_ladder())
            .unwrap();
        let fit = MackBootstrap {
            seed: 42,
            n_sims: 200,
            ..excluding(Some(50), 0, 0)
        }
        .one_year_segments(&tri, "paid", &method_excluding(Some(50), 0, 0))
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
        let method = method_excluding(Some(3), 1, 0);
        let inherited = boot(300, 43, MackProcess::Gamma)
            .one_year(&raa(), "values", &method)
            .unwrap();
        let own = MackBootstrap {
            seed: 43,
            ..excluding(Some(3), 1, 0)
        }
        .one_year(&raa(), "values", &method)
        .unwrap();
        assert_eq!(
            bits(inherited.cdr.draw_matrix()),
            bits(own.cdr.draw_matrix())
        );
        let plain = boot(300, 43, MackProcess::Gamma)
            .one_year(&raa(), "values", &chain_ladder())
            .unwrap();
        assert_ne!(
            bits(inherited.cdr.draw_matrix()),
            bits(plain.cdr.draw_matrix())
        );
    }

    #[test]
    fn one_cell_left_draws_as_the_one_year_view_under_the_exclusions() {
        // 1982's last link rests on 1981's alone, kept by every setting, so
        // its lifetime reserve plus its one-year CDR is its opening reserve
        // in every simulation, as without exclusions.
        for (p, h, l) in [(Some(3), 0, 0), (None, 1, 1), (Some(5), 1, 0)] {
            let b = MackBootstrap {
                seed: 13,
                n_sims: 500,
                ..excluding(p, h, l)
            };
            let lifetime = b.fit(&raa(), "values").unwrap();
            let one_year = b
                .one_year(&raa(), "values", &method_excluding(p, h, l))
                .unwrap();
            let opening = one_year.opening_reserve[1];
            let reserve = column(&lifetime.reserves, 1);
            let cdr = column(&one_year.cdr, 1);
            assert!(reserve.iter().any(|&r| r != reserve[0]));
            for (r, c) in reserve.iter().zip(&cdr) {
                assert!(
                    (r + c - opening).abs() < 1e-9 * opening,
                    "{p:?} {h} {l}: {r} + {c} vs {opening}"
                );
            }
        }
    }

    /// The mean claims development result of each origin of a complete
    /// annual `triangle` under the volume-weighted chain ladder with
    /// `n_periods` set to `n`, to first order in the revision of the
    /// factors (`docs/design/reserving-v02.md`, decision 14, item 7).
    ///
    /// The year adds a diagonal, so at age `k` the link ratio that ends on
    /// the oldest diagonal of the window leaves the average and the one of
    /// the origin now at age `k` enters. With `S` the opening volume, `S'`
    /// the closing one, `C_old` and `F_old` the leaving cell and link ratio
    /// and `E[F_new] = f` the entering link ratio, the closing factor is
    /// `(S f - C_old F_old + C_new F_new) / S'`, whose mean is
    /// `f + C_old (f - F_old) / S'`. An origin at age `a` has the mean
    /// ultimate `C f_a prod (f_k + revision_k)` over the ages after `a`,
    /// against the opening `C prod f_k`.
    fn window_revision(triangle: &[&[f64]], n: usize) -> Vec<f64> {
        let nd = triangle.len();
        let last = nd - 1;
        let c = |i: usize, k: usize| triangle[i][k];
        // The link from age k of origin i ends on diagonal i + k + 1, kept
        // when it is among the latest n.
        let kept = |i: usize, k: usize| i + k + 1 + n > last;
        let mut f = vec![1.0; last];
        let mut revision = vec![0.0; last];
        for k in 0..last {
            let origins: Vec<usize> = (0..last - k).filter(|&i| kept(i, k)).collect();
            let volume: f64 = origins.iter().map(|&i| c(i, k)).sum();
            f[k] = origins.iter().map(|&i| c(i, k + 1)).sum::<f64>() / volume;
            // The link that leaves ends on the diagonal `last - n + 1`.
            if let Some(old) = (last + 1)
                .checked_sub(n + k + 1)
                .filter(|&i| i < last - k && kept(i, k))
            {
                let closing = volume - c(old, k) + c(last - k, k);
                revision[k] = c(old, k) * (f[k] - c(old, k + 1) / c(old, k)) / closing;
            }
        }
        (0..nd)
            .map(|o| {
                let age = last - o;
                if age == last {
                    return 0.0;
                }
                let opening: f64 = f[age..].iter().product();
                let closing: f64 =
                    f[age] * (age + 1..last).map(|k| f[k] + revision[k]).product::<f64>();
                c(o, age) * (opening - closing)
            })
            .collect()
    }

    #[test]
    fn the_window_moves_the_mean_of_the_claims_development_result() {
        // Under n_periods the re-reserving drops the oldest link ratio of
        // each age from its average, so the CDR's mean is not zero. It is
        // the first-order revision, up to its second-order terms: on RAA
        // with n_periods = 3 and a million simulations the largest
        // departure from it is 0.9% of an origin's mean (1,087 simulated,
        // 1,077 predicted, 5 standard errors of 5 for 1986), so the check
        // allows 2% of the prediction on top of 4 standard errors. The
        // centred Mack bootstrap has no mean bias of its own; the ODP's
        // uncentred pool does, which moves its means well away from this.
        let n = 20_000;
        for (name, tri, rows, n_periods) in
            [("RAA", raa(), &RAA, 3), ("GenIns", genins(), &GENINS, 5)]
        {
            let fit = boot(n, 1, MackProcess::Gamma)
                .one_year(&tri, "values", &method_excluding(Some(n_periods), 0, 0))
                .unwrap();
            let want = window_revision(rows, n_periods);
            let mut moved = 0;
            for (o, w) in want.iter().enumerate() {
                let x = column(&fit.cdr, o);
                let mean = x.iter().sum::<f64>() / n as f64;
                let se = sd_and_error(&x).0 / (n as f64).sqrt();
                eprintln!("{name} {o}: want {w:.1} got {mean:.1} se {se:.1}");
                assert!(
                    (mean - w).abs() <= 4.0 * se + 0.02 * w.abs(),
                    "{name} origin {o}: mean {mean}, first order {w}, standard error {se}"
                );
                moved += usize::from(w.abs() > 8.0 * se);
            }
            // The check can tell: the window moves some origins' means by
            // many standard errors.
            assert!(moved >= 2, "{name}: {moved} origins move");
        }
    }

    #[test]
    #[ignore = "platform-specific pins (Windows x86_64); a local refactor guard, run with --ignored"]
    fn the_drops_are_pinned_by_seed() {
        // Regression: the claims development result of RAA under the chain
        // ladder with each age's highest and lowest link ratio dropped, the
        // ranking redone on the closing triangle.
        let fit = boot(500, 61, MackProcess::Gamma)
            .one_year(&raa(), "values", &method_excluding(None, 1, 1))
            .unwrap();
        let totals: Vec<f64> = fit
            .cdr
            .draw_matrix()
            .chunks(10)
            .map(|row| row.iter().sum())
            .collect();
        let (mean, sd) = (totals.iter().sum::<f64>() / 500.0, sd_and_error(&totals).0);
        for (got, want) in [(mean, -866.912641), (sd, 16762.313333)] {
            assert!(
                (got / want - 1.0).abs() < 1e-6,
                "mean {mean} and sd {sd} of the total, pinned at -866.912641 and 16762.313333"
            );
        }
    }

    #[test]
    fn exclusion_errors_in_the_one_year_view() {
        // The bootstrap's own exclusions must be the method's.
        for (own, method) in [
            (excluding(Some(3), 0, 0), chain_ladder()),
            (excluding(Some(3), 0, 0), method_excluding(Some(4), 0, 0)),
            (excluding(None, 1, 0), method_excluding(None, 0, 1)),
            (excluding(None, 0, 1), method_excluding(Some(3), 0, 1)),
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
        let err = excluding(None, 1, 0)
            .one_year(&raa(), "values", &method_excluding(Some(4), 0, 1))
            .unwrap_err();
        assert_eq!(
            err.to_string(),
            "bootstrap: the bootstrap's exclusions (n_periods = None, drop_high = 1, \
             drop_low = 0) must be the re-reserving method's (n_periods = Some(4), \
             drop_high = 0, drop_low = 1), or none"
        );
        // The geometric average is rejected, in the method or the bootstrap.
        let geometric = |n_periods| Development {
            average: Average::Geometric,
            n_periods,
            ..Default::default()
        };
        let method = |n_periods| {
            OneYearMethod::ChainLadder(ChainLadder {
                development: geometric(n_periods),
                ..Default::default()
            })
        };
        let own = MackBootstrap {
            development: geometric(Some(3)),
            ..boot(10, 1, MackProcess::Gamma)
        };
        for (b, m) in [
            (boot(10, 1, MackProcess::Gamma), method(None)),
            (excluding(Some(3), 0, 0), method(Some(3))),
            (own.clone(), method(Some(3))),
            (own, chain_ladder()),
        ] {
            let err = b.one_year(&raa(), "values", &m).unwrap_err();
            assert!(
                matches!(
                    err,
                    Error::NotSupported { .. } | Error::ExclusionsMismatch { .. }
                ),
                "{err:?}"
            );
        }
        // A window of nothing is an error, from the method or the bootstrap.
        for own in [boot(10, 1, MackProcess::Gamma), excluding(Some(0), 0, 0)] {
            let err = own
                .one_year(&raa(), "values", &method_excluding(Some(0), 0, 0))
                .unwrap_err();
            assert!(matches!(err, Error::InvalidSetting { .. }), "{err:?}");
        }
    }
}

//! Experience panel, held-out scoring, account-level bootstrap intervals and
//! historical signal diagnostics for logistic credibility with temporal decay
//! (Morris, 2026, *Logistic Credibility with Temporal Decay: Extending
//! Bühlmann–Straub for Commercial Lines*, arXiv:2606.08692).
//!
//! This module provides the data and evaluation foundation shared by the
//! maximum-likelihood / MAP fits (#1234), count and Tweedie extensions (#1235)
//! and Bayesian NUTS fits (#1236):
//!
//! - [`ExperiencePanel`] constructs time-aligned lookback lags (`t - k` for
//!   `k = 1..=max_lags`) from a long account-period table, keeping ratio,
//!   loss-amount and claim-count inputs distinct, distinguishing missing
//!   periods from explicit zero-loss years, retaining one-lag observations and
//!   zero-exposure rows, fitting feature standardisations and exposure-band
//!   breaks on explicit training rows only, and storing [`PanelStandardization`]
//!   so new accounts and future periods can be scored without leakage.
//! - [`weighted_mse`] computes exposure-weighted MSE on either the ratio scale
//!   or the log-ratio scale (`MseScale::Ratio` / `MseScale::Log`).
//! - [`calibration_slope`] computes the exposure-weighted OLS regression of
//!   actual on predicted ratios overall and by band.
//! - [`score_predictions`] evaluates held-out predictions on `wMSE`,
//!   `log-wMSE`, tie-grouped normalised Gini (matching
//!   [`prospicio_models::metrics::normalized_gini`] directly on rates and
//!   exposures without loss/rate round-trip distortion), calibration slope and
//!   optional relative `wMSE` change against a comparator, overall and by band,
//!   with seeded account-level pairs bootstrap percentile intervals.
//! - [`LogisticCredibility`] fits the joint gamma model (complement, `Z` and
//!   decayed experience; #1234) by maximum likelihood or MAP, with
//!   account-clustered sandwich standard errors, likelihood-ratio tests and
//!   per-row components; [`LogisticCredibilityFit::predict`] scores new rows.
//! - [`signal_check`] runs the pre-modelling diagnostic of Morris (2026,
//!   Section 3.2): exposure-weighted OLS slope and `R²` of next-period ratio
//!   on the flat (`λ = 1`) exposure-weighted past average, overall and by
//!   exposure band.

use std::collections::{BTreeMap, HashMap};

use prospicio_core::{Error, Result, StreamRng};

mod fit;

pub use fit::{
    BandCoverage, Blend, Complement, CredibilityComponents, CredibilityFeature, Dispersion,
    FeatureDesign, FitStart, LikelihoodFamily, LikelihoodRatioTest, LogisticCredibility,
    LogisticCredibilityBounds, LogisticCredibilityFit, LogisticCredibilityPosterior,
    LogisticCredibilityPriors, NormalPrior, PredictiveCoverage, PredictiveIntervals,
    ProfileInterval,
};

/// Semantic kind of the observed response values passed to [`ExperiencePanel`].
///
/// Ratio, loss-amount and claim-count inputs are kept separate so downstream
/// likelihoods know whether the panel holds continuous loss ratios, continuous
/// loss amounts or discrete claim counts `(claims, exposure)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExperienceInput {
    /// Observed loss ratio `r_it = loss / exposure` (non-negative finite).
    /// Total loss is `r_it * E_it`.
    Ratio,
    /// Observed loss amount `C_it` (non-negative finite). The implied ratio is
    /// `C_it / E_it` where `E_it > 0`; a zero-exposure row must have `C_it = 0`.
    Amount,
    /// Observed claim count `N_it` (non-negative whole number). The implied
    /// rate is `N_it / E_it` where `E_it > 0`, and raw counts are retained for
    /// Poisson and negative-binomial likelihoods. A zero-exposure row must have
    /// `N_it = 0`.
    Count,
}

impl ExperienceInput {
    /// Canonical string names used by the bindings.
    pub const NAMES: &[(&str, Self)] = &[
        ("ratio", Self::Ratio),
        ("amount", Self::Amount),
        ("count", Self::Count),
    ];

    /// Canonical lowercase name of this input kind.
    pub fn name(self) -> &'static str {
        match self {
            Self::Ratio => "ratio",
            Self::Amount => "amount",
            Self::Count => "count",
        }
    }
}

/// Scale on which [`weighted_mse`] measures squared prediction error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MseScale {
    /// Exposure-weighted MSE on the loss-ratio / rate scale:
    /// `Σ E_i (pred_i - actual_i)² / Σ E_i`.
    Ratio,
    /// Exposure-weighted MSE on the log ratio / log rate scale:
    /// `Σ E_i (ln(pred_i) - ln(actual_i))² / Σ E_i`.
    Log,
}

impl MseScale {
    /// Canonical string names used by the bindings.
    pub const NAMES: &[(&str, Self)] = &[("ratio", Self::Ratio), ("log", Self::Log)];

    /// Canonical lowercase name of this scale.
    pub fn name(self) -> &'static str {
        match self {
            Self::Ratio => "ratio",
            Self::Log => "log",
        }
    }
}

/// Mode for optional calendar-period portfolio-mean normalisation of loss ratios.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CalendarNormalization {
    /// No calendar-period normalisation (`μ_t = 1` for every period).
    #[default]
    None,
    /// Leak-free training-only calendar normalisation.
    ///
    /// Fitted period means `μ_t` are computed strictly from training rows
    /// (`is_train[i] && exposure[i] > 0`), stored in
    /// [`PanelStandardization::period_means`], and reused by default when
    /// scoring rows in known periods. Non-training or future periods are never
    /// estimated implicitly from their own outcomes: callers must supply
    /// explicit `period_means` (for example forecast or rate-index normalisers)
    /// or construction fails.
    TrainingOnly,
    /// Explicit retrospective paper convention (Morris 2026, Section 3.1,
    /// "Option B"): computes each period's `μ_t` from all positive-exposure
    /// rows of that period in [`ExperiencePanel::new`] (including pre-training
    /// lookback and held-out benchmark periods). When scoring new rows via
    /// [`ExperiencePanel::from_standardization`], stored means are still reused
    /// for known periods and unseen/future periods still require explicit
    /// `period_means` without using new outcomes.
    Retrospective,
}

impl CalendarNormalization {
    /// Canonical string names used by the bindings.
    pub const NAMES: &[(&str, Self)] = &[
        ("none", Self::None),
        ("training_only", Self::TrainingOnly),
        ("retrospective", Self::Retrospective),
    ];

    /// Canonical lowercase name of this mode.
    pub fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::TrainingOnly => "training_only",
            Self::Retrospective => "retrospective",
        }
    }

    /// Whether calendar-period normalisation is enabled.
    pub fn is_enabled(self) -> bool {
        !matches!(self, Self::None)
    }
}

/// Training-set location and sample standard deviation (`ddof = 1`) for one
/// panel feature.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FeatureScale {
    /// Arithmetic mean over qualifying training rows (`NaN` if none).
    pub mean: f64,
    /// Sample standard deviation (`ddof = 1`, matching R `sd()` and NumPy
    /// `std(ddof=1)`) over qualifying training rows (`NaN` if fewer than 2;
    /// exact `0.0` when all qualifying values are identical).
    pub sd: f64,
}

impl FeatureScale {
    /// Standardises `value` as `(value - mean) / sd`, returning `NaN` when
    /// `value` is not finite or `sd` is not strictly positive.
    pub fn standardize(&self, value: f64) -> f64 {
        if value.is_finite() && self.mean.is_finite() && self.sd.is_finite() && self.sd > 0.0 {
            (value - self.mean) / self.sd
        } else {
            f64::NAN
        }
    }
}

/// Training-only standardisation constants, exposure-band boundaries,
/// per-account training mean exposures and fitted calendar-period means stored
/// on an [`ExperiencePanel`].
///
/// Storing these separately allows a fitted model to transform held-out rows
/// and unseen accounts on the exact training scale without data leakage.
#[derive(Debug, Clone, PartialEq)]
pub struct PanelStandardization {
    /// `ln(E_it)` over training rows with `E_it > 0`.
    pub log_exposure: FeatureScale,
    /// `ln(Ẽ_it)` over training rows with positive lookback exposure `Ẽ_it > 0`.
    pub log_lookback_exposure: FeatureScale,
    /// Number of positive-exposure lags in `1..=max_lags` (`W_i`) over training rows.
    pub lag_count: FeatureScale,
    /// Total count of prior positive-exposure observations of the account
    /// before `period` (`n_years_hist`) over training rows.
    pub prior_periods: FeatureScale,
    /// Rolling sample CV of raw lag ratios over training rows with finite CV.
    pub cv: FeatureScale,
    /// `period as f64` over training rows.
    pub period: FeatureScale,
    /// Mean exposure `mean(E_it)` over all training rows, used for mean-1
    /// exposure case weights `E_it / mean(E)`.
    pub exposure_mean: f64,
    /// `ln(mean_train_exposure_i)` across unique training accounts with
    /// positive mean training exposure.
    pub log_account_mean_exposure: FeatureScale,
    /// Quantile boundaries (`n_bands - 1` breaks, Type 7 linear interpolation,
    /// matching R `quantile()` and NumPy `np.quantile()`) on unique training
    /// accounts' mean training exposures.
    pub exposure_band_breaks: Vec<f64>,
    /// Ordered exposure-band labels (`["Small", "Mid", "Large"]` for 3 bands;
    /// `["Band 1", ..., "Band k"]` otherwise).
    pub exposure_band_names: Vec<String>,
    /// Mean training exposure per account seen in training rows. When scoring
    /// new rows for an account not present in this map, [`ExperiencePanel`]
    /// falls back to the as-of mean of that account's positive exposures with
    /// `period <= t` (so earlier periods are invariant to future rows).
    pub account_mean_exposures: BTreeMap<String, f64>,
    /// Fitted calendar-period normalisers `μ_t` (empty when
    /// [`CalendarNormalization::None`]). Reused by default for known periods
    /// when scoring new rows via [`ExperiencePanel::from_standardization`].
    pub period_means: BTreeMap<i64, f64>,
}

impl PanelStandardization {
    /// Band index (`0..exposure_band_names.len()`) for an account mean exposure
    /// using right-closed intervals `(-∞, b_0], (b_0, b_1], ..., (b_{k-2}, ∞)`.
    /// Returns `None` when `account_mean_exposure` is not finite or `<= 0`.
    pub fn exposure_band_index(&self, account_mean_exposure: f64) -> Option<usize> {
        if !account_mean_exposure.is_finite() || account_mean_exposure <= 0.0 {
            return None;
        }
        if self.exposure_band_names.is_empty() {
            return None;
        }
        for (i, &brk) in self.exposure_band_breaks.iter().enumerate() {
            if account_mean_exposure <= brk {
                return Some(i);
            }
        }
        Some(self.exposure_band_names.len() - 1)
    }

    /// Band label for an account mean exposure, or `None` when undefined.
    pub fn exposure_band_name(&self, account_mean_exposure: f64) -> Option<&str> {
        self.exposure_band_index(account_mean_exposure)
            .map(|i| self.exposure_band_names[i].as_str())
    }
}

/// Options controlling [`ExperiencePanel`] construction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExperiencePanelOptions {
    /// Maximum lookback lag `W` in integer period steps (default `7`, as in
    /// Morris 2026).
    pub max_lags: usize,
    /// Calendar-period portfolio-mean normalisation mode (default
    /// [`CalendarNormalization::None`]). Use
    /// [`CalendarNormalization::TrainingOnly`] for leak-free normalisation on
    /// training rows, or [`CalendarNormalization::Retrospective`] explicitly to
    /// reproduce Morris (2026, Section 3.1, "Option B") retrospective
    /// benchmarks.
    pub calendar_normalization: CalendarNormalization,
    /// Number of equal-count account-size exposure bands computed from unique
    /// training accounts' mean training exposures (default `3`, terciles
    /// `Small` / `Mid` / `Large`).
    pub exposure_bands: usize,
}

impl Default for ExperiencePanelOptions {
    fn default() -> Self {
        Self {
            max_lags: 7,
            calendar_normalization: CalendarNormalization::None,
            exposure_bands: 3,
        }
    }
}

impl ExperiencePanelOptions {
    /// Default options: `max_lags = 7`,
    /// `calendar_normalization = CalendarNormalization::None`,
    /// `exposure_bands = 3`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the lookback window `W` (must be at least 1).
    pub fn max_lags(mut self, max_lags: usize) -> Self {
        self.max_lags = max_lags;
        self
    }

    /// Set the calendar-period portfolio-mean normalisation mode.
    pub fn calendar_normalization(mut self, mode: CalendarNormalization) -> Self {
        self.calendar_normalization = mode;
        self
    }

    /// Set the number of account exposure bands (default `3`).
    pub fn exposure_bands(mut self, bands: usize) -> Self {
        self.exposure_bands = bands;
        self
    }
}

/// An account-period experience panel with time-aligned lags, training-only
/// standardisation constants and exposure-band assignments.
#[derive(Debug, Clone, PartialEq)]
pub struct ExperiencePanel {
    input: ExperienceInput,
    options: ExperiencePanelOptions,
    accounts: Vec<String>,
    periods: Vec<i64>,
    exposure: Vec<f64>,
    raw_values: Vec<f64>,
    raw_losses: Vec<f64>,
    raw_ratios: Vec<f64>,
    response: Vec<f64>,
    is_train: Vec<bool>,
    period_means: BTreeMap<i64, f64>,
    row_period_means: Vec<f64>,
    // Flat row-major lag matrices of shape `n_rows x max_lags`.
    lag_present: Vec<bool>,
    lag_exposures: Vec<f64>,
    lag_losses: Vec<f64>,
    lag_ratios: Vec<f64>,
    lag_responses: Vec<f64>,
    // Per-row lookback and standardised features.
    lookback_exposure: Vec<f64>,
    lag_count: Vec<usize>,
    prior_periods: Vec<usize>,
    past_average: Vec<f64>,
    past_raw_average: Vec<f64>,
    cv: Vec<f64>,
    exposure_weight: Vec<f64>,
    log_exposure_std: Vec<f64>,
    log_lookback_exposure_std: Vec<f64>,
    lag_count_std: Vec<f64>,
    prior_periods_std: Vec<f64>,
    cv_std: Vec<f64>,
    period_std: Vec<f64>,
    account_mean_exposure: Vec<f64>,
    log_account_mean_exposure_std: Vec<f64>,
    exposure_band_indices: Vec<Option<usize>>,
    exposure_band_labels: Vec<String>,
    standardization: PanelStandardization,
}

impl ExperiencePanel {
    /// Builds an [`ExperiencePanel`] from a long table of `(account, period,
    /// exposure, values)` with explicit `is_train` markers.
    ///
    /// - Input rows are retained in their original order (no rows are silently
    ///   dropped: accounts with zero or one lag, explicit zero-loss years and
    ///   zero-exposure rows all remain aligned with the caller's table).
    /// - Lags are strictly time-aligned: for row `(account, t)`, lag `k`
    ///   (`k = 1..=max_lags`) looks up `(account, t - k)`. Absent periods have
    ///   `lag_present = false` and `lag_exposure = 0.0`, while an observed
    ///   zero-loss year (`loss == 0`, `exposure > 0`) has `lag_present = true`,
    ///   `lag_exposure > 0` and `lag_ratio = 0.0`.
    /// - Standardisation constants, account mean exposures, exposure-band breaks
    ///   and (under [`CalendarNormalization::TrainingOnly`]) fitted period means
    ///   are computed on rows where `is_train[i]` is `true` only.
    /// - **Training mask vs historical observations**: `is_train` names which
    ///   rows enter training standardisation and fitting statistics, whereas
    ///   time-aligned lags `t - k` (`k >= 1`) read all earlier observations of
    ///   the same account present in the table. In chronological splits (such as
    ///   Morris 2026 Commercial Auto, where accident years 1998–2000 have
    ///   `is_train = false` as pre-training lookback history, 2001–2005 have
    ///   `is_train = true`, and 2006–2007 have `is_train = false` as held-out
    ///   future years) and account-level splits, this is strictly leak-free. For
    ///   a nonchronological within-account holdout (for example holding out
    ///   `(A, 2001)` while training on `(A, 2002)`), omit concealed earlier
    ///   outcomes from the training panel and score them via
    ///   [`ExperiencePanel::from_standardization`] if they must not populate
    ///   later training lags.
    /// - Under [`CalendarNormalization::TrainingOnly`], period means `μ_t` are
    ///   fitted strictly from training rows (`is_train[i] && exposure[i] > 0`)
    ///   and stored in [`PanelStandardization::period_means`]. Supply explicit
    ///   normalisers via [`ExperiencePanel::new_with_period_means`] to cover
    ///   non-training periods or override zero/unusable observed period means,
    ///   or opt into [`CalendarNormalization::Retrospective`] explicitly for
    ///   retrospective benchmarks.
    pub fn new(
        accounts: &[String],
        periods: &[i64],
        exposure: &[f64],
        values: &[f64],
        input: ExperienceInput,
        is_train: &[bool],
        options: ExperiencePanelOptions,
    ) -> Result<Self> {
        Self::new_with_period_means(
            accounts, periods, exposure, values, input, is_train, options, None,
        )
    }

    /// Builds an [`ExperiencePanel`] as [`ExperiencePanel::new`], with optional
    /// caller-supplied `period_means` when calendar normalisation is active.
    ///
    /// Any entry in `period_means` must be finite and strictly positive and
    /// overrides or extends the fitted period means (for example, supplying
    /// historical rate-index normalisers for pre-training lookback periods or
    /// forecast normalisers for future periods under
    /// [`CalendarNormalization::TrainingOnly`]). Ignored when
    /// `options.calendar_normalization` is [`CalendarNormalization::None`].
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_period_means(
        accounts: &[String],
        periods: &[i64],
        exposure: &[f64],
        values: &[f64],
        input: ExperienceInput,
        is_train: &[bool],
        options: ExperiencePanelOptions,
        explicit_period_means: Option<&BTreeMap<i64, f64>>,
    ) -> Result<Self> {
        validate_options(options)?;
        let n = accounts.len();
        validate_table_inputs(accounts, periods, exposure, values, input)?;
        same_length(n, is_train.len(), "is_train")?;
        let has_positive_train = is_train.iter().zip(exposure).any(|(&tr, &e)| tr && e > 0.0);
        if !has_positive_train {
            return Err(Error::Data(
                "ExperiencePanel needs at least one training row with positive exposure".into(),
            ));
        }

        let (raw_losses, raw_ratios) = derive_losses_and_ratios(exposure, values, input);
        let period_means = resolve_period_means(
            periods,
            exposure,
            &raw_losses,
            is_train,
            options.calendar_normalization,
            explicit_period_means,
        )?;
        let (row_period_means, response) = apply_period_means(
            periods,
            &raw_ratios,
            &period_means,
            options.calendar_normalization,
        )?;

        let lags = build_lags(
            accounts,
            periods,
            exposure,
            &raw_losses,
            &raw_ratios,
            &response,
            options.max_lags,
        );

        let standardization = compute_standardization(
            accounts,
            periods,
            exposure,
            is_train,
            &lags,
            options.exposure_bands,
            period_means.clone(),
        )?;

        Ok(assemble_panel(
            input,
            options,
            accounts.to_vec(),
            periods.to_vec(),
            exposure.to_vec(),
            values.to_vec(),
            raw_losses,
            raw_ratios,
            response,
            is_train.to_vec(),
            period_means,
            row_period_means,
            lags,
            standardization,
        ))
    }

    /// Builds a panel for new observations (including unseen accounts) using
    /// previously fitted [`PanelStandardization`] constants.
    ///
    /// Every row in the returned panel has `is_train == false`. Time-aligned
    /// lags `t - k` are recomputed solely from the caller-supplied rows (any
    /// prior training or historical observations needed as lags must be
    /// included by the caller). Including an earlier known observation makes it
    /// available as a lag; omitting a withheld observation leaves that calendar
    /// lag missing (`lag_present = false`, `lag_exposure = 0`) without shifting
    /// older lags.
    ///
    /// Accounts seen during training reuse their stored training mean exposure
    /// (and hence their training exposure band and
    /// `log_account_mean_exposure_std`). An account not present in
    /// `standardization.account_mean_exposures` uses the as-of mean of its
    /// positive exposures with `period <= t` in the supplied table, so earlier
    /// rows are invariant to appending future periods or reordering rows.
    ///
    /// When `options.calendar_normalization` is enabled
    /// ([`CalendarNormalization::TrainingOnly`] or
    /// [`CalendarNormalization::Retrospective`]):
    /// - Fitted period means in `standardization.period_means` are reused by
    ///   default for all known periods (never re-estimated from the new rows'
    ///   outcomes).
    /// - Any caller-supplied `period_means` entries extend (for unseen/future
    ///   periods) or override the stored map.
    /// - Scoring a period absent from both `standardization.period_means` and
    ///   `period_means` fails with an error rather than implicitly using the
    ///   new rows' outcomes.
    #[allow(clippy::too_many_arguments)]
    pub fn from_standardization(
        accounts: &[String],
        periods: &[i64],
        exposure: &[f64],
        values: &[f64],
        input: ExperienceInput,
        options: ExperiencePanelOptions,
        standardization: PanelStandardization,
        period_means: Option<&BTreeMap<i64, f64>>,
    ) -> Result<Self> {
        validate_options(options)?;
        validate_table_inputs(accounts, periods, exposure, values, input)?;
        if !(standardization.exposure_mean.is_finite() && standardization.exposure_mean > 0.0) {
            return Err(Error::InvalidParameter {
                name: "exposure_mean",
                value: standardization.exposure_mean,
                reason: "must be finite and positive",
            });
        }

        let (raw_losses, raw_ratios) = derive_losses_and_ratios(exposure, values, input);
        let period_means_map = if options.calendar_normalization.is_enabled() {
            let mut map = BTreeMap::new();
            overlay_period_means(&mut map, Some(&standardization.period_means))?;
            overlay_period_means(&mut map, period_means)?;
            map
        } else {
            BTreeMap::new()
        };
        let (row_period_means, response) = apply_period_means(
            periods,
            &raw_ratios,
            &period_means_map,
            options.calendar_normalization,
        )?;

        let lags = build_lags(
            accounts,
            periods,
            exposure,
            &raw_losses,
            &raw_ratios,
            &response,
            options.max_lags,
        );

        let n = accounts.len();
        Ok(assemble_panel(
            input,
            options,
            accounts.to_vec(),
            periods.to_vec(),
            exposure.to_vec(),
            values.to_vec(),
            raw_losses,
            raw_ratios,
            response,
            vec![false; n],
            period_means_map,
            row_period_means,
            lags,
            standardization,
        ))
    }

    /// Number of rows in the panel.
    pub fn n_rows(&self) -> usize {
        self.accounts.len()
    }

    /// Lookback window `W`.
    pub fn max_lags(&self) -> usize {
        self.options.max_lags
    }

    /// Input semantic kind (`Ratio`, `Amount` or `Count`).
    pub fn input(&self) -> ExperienceInput {
        self.input
    }

    /// Panel options.
    pub fn options(&self) -> ExperiencePanelOptions {
        self.options
    }

    /// Calendar-period portfolio-mean normalisation mode.
    pub fn calendar_normalization(&self) -> CalendarNormalization {
        self.options.calendar_normalization
    }

    /// Account identifiers, one per row.
    pub fn accounts(&self) -> &[String] {
        &self.accounts
    }

    /// Integer periods, one per row.
    pub fn periods(&self) -> &[i64] {
        &self.periods
    }

    /// Exposure `E_it`, one per row.
    pub fn exposure(&self) -> &[f64] {
        &self.exposure
    }

    /// Training-row mask supplied at construction.
    pub fn is_train(&self) -> &[bool] {
        &self.is_train
    }

    /// Original input values as passed in (ratios, loss amounts or claim counts).
    pub fn raw_values(&self) -> &[f64] {
        &self.raw_values
    }

    /// Raw loss amounts or claim totals `C_it` (`r_it * E_it` for ratio inputs;
    /// `0.0` where `E_it == 0`).
    pub fn raw_losses(&self) -> &[f64] {
        &self.raw_losses
    }

    /// Unnormalised loss ratios or claim rates `r_it` (`NaN` for zero-exposure
    /// amount/count rows).
    pub fn raw_ratios(&self) -> &[f64] {
        &self.raw_ratios
    }

    /// Raw claim counts when constructed with [`ExperienceInput::Count`], or
    /// `None` for ratio and amount panels.
    pub fn counts(&self) -> Option<&[f64]> {
        matches!(self.input, ExperienceInput::Count).then_some(self.raw_values.as_slice())
    }

    /// Target ratio on the modelling scale: `r_it / μ_t` when
    /// `calendar_normalization` is `true`, otherwise `r_it`.
    pub fn response(&self) -> &[f64] {
        &self.response
    }

    /// Exposure-weighted portfolio mean `μ_t` by period (empty when
    /// `calendar_normalization` is `false`).
    pub fn period_means(&self) -> &BTreeMap<i64, f64> {
        &self.period_means
    }

    /// Per-row period normaliser `μ_t` (all `1.0` when
    /// `calendar_normalization` is `false`).
    pub fn row_period_means(&self) -> &[f64] {
        &self.row_period_means
    }

    /// Whether `(account, period - k)` was present in the panel for row `row`,
    /// indexed by `k - 1` in `0..max_lags`.
    pub fn lag_present(&self, row: usize) -> &[bool] {
        let w = self.options.max_lags;
        &self.lag_present[row * w..(row + 1) * w]
    }

    /// Time-aligned lag exposures `E_{i, t-k}` for row `row` (`0.0` for missing
    /// periods), indexed by `k - 1`.
    pub fn lag_exposures(&self, row: usize) -> &[f64] {
        let w = self.options.max_lags;
        &self.lag_exposures[row * w..(row + 1) * w]
    }

    /// Time-aligned lag losses/counts `C_{i, t-k}` for row `row` (`0.0` for
    /// missing periods or zero-loss years), indexed by `k - 1`.
    pub fn lag_losses(&self, row: usize) -> &[f64] {
        let w = self.options.max_lags;
        &self.lag_losses[row * w..(row + 1) * w]
    }

    /// Time-aligned unnormalised lag ratios `r_{i, t-k}` for row `row` (`NaN`
    /// for missing periods or zero-exposure amount/count lags; `0.0` for
    /// explicit zero-loss years), indexed by `k - 1`.
    pub fn lag_ratios(&self, row: usize) -> &[f64] {
        let w = self.options.max_lags;
        &self.lag_ratios[row * w..(row + 1) * w]
    }

    /// Time-aligned lag ratios on the modelling scale (`r_{i, t-k} / μ_{t-k}`
    /// when normalised, else `r_{i, t-k}`) for row `row`, indexed by `k - 1`.
    pub fn lag_responses(&self, row: usize) -> &[f64] {
        let w = self.options.max_lags;
        &self.lag_responses[row * w..(row + 1) * w]
    }

    /// Flat row-major `n_rows x max_lags` lag presence slice.
    pub fn lag_present_matrix(&self) -> &[bool] {
        &self.lag_present
    }

    /// Flat row-major `n_rows x max_lags` lag exposure slice.
    pub fn lag_exposures_matrix(&self) -> &[f64] {
        &self.lag_exposures
    }

    /// Flat row-major `n_rows x max_lags` lag loss slice.
    pub fn lag_losses_matrix(&self) -> &[f64] {
        &self.lag_losses
    }

    /// Flat row-major `n_rows x max_lags` raw lag ratio slice.
    pub fn lag_ratios_matrix(&self) -> &[f64] {
        &self.lag_ratios
    }

    /// Flat row-major `n_rows x max_lags` modelling-scale lag ratio slice.
    pub fn lag_responses_matrix(&self) -> &[f64] {
        &self.lag_responses
    }

    /// Total lookback exposure `Ẽ_it = Σ_{k=1..W} E_{i, t-k}` (`0.0` when no
    /// positive-exposure lags exist).
    pub fn lookback_exposure(&self) -> &[f64] {
        &self.lookback_exposure
    }

    /// Effective lookback history count `W_i`: number of lags in `1..=max_lags`
    /// with strictly positive exposure.
    pub fn lag_count(&self) -> &[usize] {
        &self.lag_count
    }

    /// Total number of prior positive-exposure periods of the account before
    /// `period` (`n_years_hist`).
    pub fn prior_periods(&self) -> &[usize] {
        &self.prior_periods
    }

    /// Flat (`λ = 1`) exposure-weighted average of lag responses over
    /// `1..=max_lags` (`NaN` when `lookback_exposure == 0`).
    pub fn past_average(&self) -> &[f64] {
        &self.past_average
    }

    /// Flat (`λ = 1`) exposure-weighted average of raw unnormalised lag ratios
    /// over `1..=max_lags` (`NaN` when `lookback_exposure == 0`).
    pub fn past_raw_average(&self) -> &[f64] {
        &self.past_raw_average
    }

    /// Rolling sample coefficient of variation (`sd / mean`, `ddof = 1`) of raw
    /// lag ratios across positive-exposure lags in `1..=max_lags` (`NaN` when
    /// fewer than 2 such lags exist or their mean is not positive).
    pub fn cv(&self) -> &[f64] {
        &self.cv
    }

    /// Mean-1 exposure case weights `E_it / mean_train(E)` (Morris 2026,
    /// Section 2.1, at `ω = 1`).
    pub fn exposure_weight(&self) -> &[f64] {
        &self.exposure_weight
    }

    /// Training-standardised `ln(E_it)` (`NaN` where `E_it == 0`).
    pub fn log_exposure_std(&self) -> &[f64] {
        &self.log_exposure_std
    }

    /// Training-standardised `ln(Ẽ_it)` (`NaN` where `Ẽ_it == 0`, branched
    /// explicitly without taking `ln(0)`).
    pub fn log_lookback_exposure_std(&self) -> &[f64] {
        &self.log_lookback_exposure_std
    }

    /// Training-standardised `lag_count` (`W_i`).
    pub fn lag_count_std(&self) -> &[f64] {
        &self.lag_count_std
    }

    /// Training-standardised `prior_periods` (`n_years_hist`).
    pub fn prior_periods_std(&self) -> &[f64] {
        &self.prior_periods_std
    }

    /// Training-standardised `cv` (`NaN` where `cv` is `NaN`).
    pub fn cv_std(&self) -> &[f64] {
        &self.cv_std
    }

    /// Training-standardised `period`.
    pub fn period_std(&self) -> &[f64] {
        &self.period_std
    }

    /// Account-level mean training exposure (or as-of mean positive exposure
    /// over `period <= t` for accounts unseen during training; `NaN` if none).
    pub fn account_mean_exposure(&self) -> &[f64] {
        &self.account_mean_exposure
    }

    /// Training-standardised `ln(account_mean_exposure)`.
    pub fn log_account_mean_exposure_std(&self) -> &[f64] {
        &self.log_account_mean_exposure_std
    }

    /// Exposure band index (`0..exposure_bands`) per row (`None` if account
    /// mean exposure is undefined).
    pub fn exposure_band_indices(&self) -> &[Option<usize>] {
        &self.exposure_band_indices
    }

    /// Exposure band label per row (`""` when band is `None`).
    pub fn exposure_band_labels(&self) -> &[String] {
        &self.exposure_band_labels
    }

    /// Stored training-only standardisation constants.
    pub fn standardization(&self) -> &PanelStandardization {
        &self.standardization
    }

    /// Computes the arithmetic exposure-weighted EWMA experience
    /// `f̂_i(λ) = Σ_{k=1..W} λ^(k-1) E_{i,t-k} r^*_{i,t-k} / Σ_{k=1..W} λ^(k-1) E_{i,t-k}`
    /// on the modelling scale for a scalar decay `lambda` in `[0, 1]`.
    ///
    /// Missing periods contribute `0` to both numerator and denominator while
    /// preserving the true lag exponent `k - 1`; explicit zero-loss years
    /// contribute `0` to the numerator and `λ^(k-1) E_{i,t-k}` to the
    /// denominator. Rows with zero effective denominator return `NaN`.
    pub fn ewma_experience(&self, lambda: f64) -> Result<Vec<f64>> {
        if !lambda.is_finite() || !(0.0..=1.0).contains(&lambda) {
            return Err(Error::InvalidParameter {
                name: "lambda",
                value: lambda,
                reason: "must be finite and in [0, 1]",
            });
        }
        let n = self.n_rows();
        let w = self.options.max_lags;
        let mut decay_factors: Vec<Option<(f64, i64)>> = Vec::with_capacity(w);
        if lambda == 0.0 {
            decay_factors.push(Some((1.0, 0)));
            decay_factors.resize(w, None);
        } else {
            let (lam_m, lam_e) = frexp_pos(lambda);
            let mut cur_m = 1.0_f64;
            let mut cur_e = 0_i64;
            for _ in 0..w {
                decay_factors.push(Some((cur_m, cur_e)));
                let (nm, extra) = frexp_pos(cur_m * lam_m);
                cur_m = nm;
                cur_e = cur_e.saturating_add(lam_e).saturating_add(extra);
            }
        }
        let mut out = Vec::with_capacity(n);
        let mut terms = Vec::with_capacity(w);
        for row in 0..n {
            let ex = self.lag_exposures(row);
            let lr = self.lag_responses(row);
            terms.clear();
            for k in 0..w {
                if ex[k] > 0.0
                    && let Some((dm, de)) = decay_factors[k]
                {
                    let (em, ee) = frexp_pos(ex[k]);
                    let (wm, extra) = frexp_pos(dm * em);
                    terms.push((wm, de.saturating_add(ee).saturating_add(extra), lr[k]));
                }
            }
            out.push(weighted_average_scaled(&terms));
        }
        Ok(out)
    }
}

/// Exposure-weighted MSE on the ratio (`MseScale::Ratio`) or log-ratio
/// (`MseScale::Log`) scale:
///
/// - `MseScale::Ratio`: `Σ E_i (pred_i - actual_i)² / Σ E_i`
/// - `MseScale::Log`: `Σ E_i (ln(pred_i) - ln(actual_i))² / Σ E_i`
///
/// Fails when slices differ in length or are empty, any exposure is negative
/// or non-finite, total exposure is not positive, any value is non-finite, or
/// (on `MseScale::Log`) any `actual` or `predicted` value is not strictly
/// positive.
pub fn weighted_mse(
    actual: &[f64],
    predicted: &[f64],
    exposure: &[f64],
    scale: MseScale,
) -> Result<f64> {
    validate_scoring_inputs(actual, predicted, exposure)?;
    if matches!(scale, MseScale::Log) {
        if let Some(&bad) = actual.iter().find(|&&v| v <= 0.0) {
            return Err(Error::InvalidParameter {
                name: "actual",
                value: bad,
                reason: "must be strictly positive for log-scale weighted MSE",
            });
        }
        if let Some(&bad) = predicted.iter().find(|&&v| v <= 0.0) {
            return Err(Error::InvalidParameter {
                name: "predicted",
                value: bad,
                reason: "must be strictly positive for log-scale weighted MSE",
            });
        }
    }
    let mut num = 0.0;
    let mut den = 0.0;
    for i in 0..actual.len() {
        let w = exposure[i];
        if w > 0.0 {
            let diff = match scale {
                MseScale::Ratio => predicted[i] - actual[i],
                MseScale::Log => predicted[i].ln() - actual[i].ln(),
            };
            num += w * diff * diff;
            den += w;
        }
    }
    Ok(num / den)
}

/// Exposure-weighted linear regression summary for one band (or overall).
#[derive(Debug, Clone, PartialEq)]
pub struct BandCalibrationSlope {
    /// Band name (`"overall"` for the pooled regression).
    pub band: String,
    /// WLS slope of `actual` on `predicted` (ideal `1.0`; `< 1` indicates
    /// over-crediting, `> 1` indicates under-crediting; `NaN` if predictor
    /// variance is zero).
    pub slope: f64,
    /// WLS intercept (`NaN` if predictor variance is zero).
    pub intercept: f64,
    /// Exposure-weighted `R²` (`NaN` if predictor or response variance is zero).
    pub r_squared: f64,
    /// Number of observations in the band.
    pub n_obs: usize,
    /// Total exposure in the band.
    pub total_exposure: f64,
}

/// Overall and per-band calibration slopes from [`calibration_slope`].
#[derive(Debug, Clone, PartialEq)]
pub struct CalibrationReport {
    /// Overall exposure-weighted calibration regression.
    pub overall: BandCalibrationSlope,
    /// Per-band exposure-weighted calibration regressions, in order of first
    /// appearance of non-empty band labels.
    pub by_band: Vec<BandCalibrationSlope>,
}

/// Exposure-weighted calibration slope (WLS regression of `actual` on
/// `predicted` with weights `exposure`), overall and optionally by band.
///
/// Fails on length mismatch, empty inputs, non-finite values, negative
/// exposures or non-positive total exposure. When a band (or the full sample)
/// has zero weighted variance in `predicted`, `slope`, `intercept` and
/// `r_squared` are returned as `NaN` rather than failing.
pub fn calibration_slope(
    actual: &[f64],
    predicted: &[f64],
    exposure: &[f64],
    bands: Option<&[&str]>,
) -> Result<CalibrationReport> {
    validate_scoring_inputs(actual, predicted, exposure)?;
    let n = actual.len();
    if let Some(b) = bands {
        same_length(n, b.len(), "bands")?;
    }
    let all_idx: Vec<usize> = (0..n).collect();
    let overall = weighted_ols_band("overall", &all_idx, predicted, actual, exposure);
    let by_band = match bands {
        None => Vec::new(),
        Some(b) => {
            let groups = group_band_indices(b);
            groups
                .into_iter()
                .map(|(name, idx)| weighted_ols_band(&name, &idx, predicted, actual, exposure))
                .collect()
        }
    };
    Ok(CalibrationReport { overall, by_band })
}

/// Point estimate and percentile bootstrap confidence interval for one metric.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BootstrapInterval {
    /// Point estimate on the observed sample.
    pub estimate: f64,
    /// Lower percentile endpoint (`NaN` when `valid_draws == 0`).
    pub lower: f64,
    /// Upper percentile endpoint (`NaN` when `valid_draws == 0`).
    pub upper: f64,
    /// Number of finite bootstrap draws contributing to `[lower, upper]`.
    pub valid_draws: usize,
}

/// Held-out scoring metrics and account-level bootstrap intervals for one band
/// (or overall).
#[derive(Debug, Clone, PartialEq)]
pub struct BandScore {
    /// Band name (`"overall"` for the pooled score).
    pub band: String,
    /// Exposure-weighted MSE on the ratio scale.
    pub wmse: BootstrapInterval,
    /// Exposure-weighted MSE on the log-ratio scale (`NaN` if any positive-
    /// exposure row has non-positive `actual` or `predicted`).
    pub log_wmse: BootstrapInterval,
    /// Tie-grouped normalised Gini (fraction in `[-1, 1]`, matching
    /// [`prospicio_models::metrics::normalized_gini`] directly on rates and
    /// exposures without loss/rate round-trip distortion; `NaN` when positive-
    /// weight actual rates are constant or total loss is zero).
    pub normalized_gini: BootstrapInterval,
    /// Exposure-weighted calibration slope (WLS regression of `actual` on
    /// `predicted`).
    pub calibration_slope: BootstrapInterval,
    /// Relative `wMSE` change `(wmse - ref_wmse) / ref_wmse` when a comparator
    /// `reference` prediction vector is supplied (negative means improvement).
    pub wmse_change_vs_reference: Option<BootstrapInterval>,
    /// Number of observations in the band.
    pub n_obs: usize,
    /// Total exposure in the band.
    pub total_exposure: f64,
}

/// Full held-out scoring report from [`score_predictions`].
#[derive(Debug, Clone, PartialEq)]
pub struct HeldOutScore {
    /// Overall scores and bootstrap intervals.
    pub overall: BandScore,
    /// Per-band scores and bootstrap intervals, in order of first appearance
    /// of non-empty band labels.
    pub by_band: Vec<BandScore>,
    /// Nominal bootstrap confidence level (e.g. `0.90` for a 90% interval).
    pub level: f64,
    /// Number of account-level bootstrap draws requested.
    pub n_draws: usize,
    /// Number of unique accounts resampled in each draw.
    pub n_accounts: usize,
    /// Seed passed to [`StreamRng`].
    pub seed: u64,
}

/// Scores held-out predictions on `wMSE`, `log-wMSE`, normalised Gini,
/// calibration slope and optional relative `wMSE` change against `reference`,
/// overall and by band, with seeded account-level pairs bootstrap percentile
/// intervals.
///
/// Resampling draws `n_accounts` unique accounts with replacement on each
/// replication (using [`StreamRng::new(seed, 0)`] over sorted unique account
/// labels so results are invariant to input row ordering) and keeps all rows
/// belonging to each sampled account, preserving multi-period dependence within
/// accounts (Morris 2026, Section 3.3). Passing `n_draws = 0` computes point
/// estimates only (`lower = NaN`, `upper = NaN`, `valid_draws = 0`).
#[allow(clippy::too_many_arguments)]
pub fn score_predictions(
    accounts: &[&str],
    actual: &[f64],
    predicted: &[f64],
    exposure: &[f64],
    bands: Option<&[&str]>,
    reference: Option<&[f64]>,
    n_draws: usize,
    level: f64,
    seed: u64,
) -> Result<HeldOutScore> {
    validate_scoring_inputs(actual, predicted, exposure)?;
    let n = actual.len();
    same_length(n, accounts.len(), "accounts")?;
    if let Some(b) = bands {
        same_length(n, b.len(), "bands")?;
    }
    if let Some(r) = reference {
        same_length(n, r.len(), "reference")?;
        if let Some(&bad) = r.iter().find(|&&v| !v.is_finite()) {
            return Err(Error::InvalidParameter {
                name: "reference",
                value: bad,
                reason: "must be finite",
            });
        }
    }
    if !level.is_finite() || !(level > 0.0 && level < 1.0) {
        return Err(Error::InvalidParameter {
            name: "level",
            value: level,
            reason: "must be in (0, 1)",
        });
    }

    // Group row indices by unique account (sorted for order invariance).
    let mut acct_map: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (i, &acct) in accounts.iter().enumerate() {
        acct_map.entry(acct).or_default().push(i);
    }
    let account_rows: Vec<Vec<usize>> = acct_map.into_values().collect();
    let n_accounts = account_rows.len();

    // Map each row to an optional band index `0..n_bands`.
    let (band_names, row_band_idx): (Vec<String>, Vec<Option<usize>>) = match bands {
        None => (Vec::new(), vec![None; n]),
        Some(b) => {
            let mut names = Vec::new();
            let mut lookup: HashMap<&str, usize> = HashMap::new();
            let mut idx_per_row = Vec::with_capacity(n);
            for &lbl in b {
                if lbl.is_empty() {
                    idx_per_row.push(None);
                } else {
                    let id = match lookup.get(lbl) {
                        Some(&id) => id,
                        None => {
                            let id = names.len();
                            names.push(lbl.to_string());
                            lookup.insert(lbl, id);
                            id
                        }
                    };
                    idx_per_row.push(Some(id));
                }
            }
            (names, idx_per_row)
        }
    };
    let n_bands = band_names.len();

    // Point estimates.
    let all_idx: Vec<usize> = (0..n).collect();
    let overall_pt = score_subset(&all_idx, actual, predicted, exposure, reference);
    let mut band_pts = Vec::with_capacity(n_bands);
    let mut band_counts = vec![0usize; n_bands];
    let mut band_expos = vec![0.0f64; n_bands];
    for b in 0..n_bands {
        let idx: Vec<usize> = (0..n).filter(|&i| row_band_idx[i] == Some(b)).collect();
        band_counts[b] = idx.len();
        band_expos[b] = idx.iter().map(|&i| exposure[i]).sum();
        band_pts.push(score_subset(&idx, actual, predicted, exposure, reference));
    }

    // Bootstrap storage: overall + per-band.
    let mut overall_boot = BootDraws::with_capacity(n_draws, reference.is_some());
    let mut band_boots: Vec<BootDraws> = (0..n_bands)
        .map(|_| BootDraws::with_capacity(n_draws, reference.is_some()))
        .collect();

    if n_draws > 0 {
        let mut rng = StreamRng::new(seed, 0);
        let mut draw_idx = Vec::with_capacity(n);
        let mut band_draw_idx: Vec<Vec<usize>> = (0..n_bands).map(|_| Vec::new()).collect();
        for _ in 0..n_draws {
            draw_idx.clear();
            for v in &mut band_draw_idx {
                v.clear();
            }
            for _ in 0..n_accounts {
                let a = ((rng.next_open01() * n_accounts as f64) as usize).min(n_accounts - 1);
                for &r in &account_rows[a] {
                    draw_idx.push(r);
                    if let Some(b) = row_band_idx[r] {
                        band_draw_idx[b].push(r);
                    }
                }
            }
            overall_boot.push(score_subset(
                &draw_idx, actual, predicted, exposure, reference,
            ));
            for b in 0..n_bands {
                band_boots[b].push(score_subset(
                    &band_draw_idx[b],
                    actual,
                    predicted,
                    exposure,
                    reference,
                ));
            }
        }
    }

    let alpha = 1.0 - level;
    let p_lo = alpha * 0.5;
    let p_hi = 1.0 - p_lo;

    let overall_expo: f64 = exposure.iter().sum();
    let overall = overall_boot.finish("overall", overall_pt, n, overall_expo, p_lo, p_hi);
    let by_band = band_names
        .into_iter()
        .enumerate()
        .map(|(b, name)| {
            band_boots[b].finish(
                &name,
                band_pts[b],
                band_counts[b],
                band_expos[b],
                p_lo,
                p_hi,
            )
        })
        .collect();

    Ok(HeldOutScore {
        overall,
        by_band,
        level,
        n_draws,
        n_accounts,
        seed,
    })
}

/// Historical signal check summary for one exposure band (or overall), from
/// [`signal_check`].
#[derive(Debug, Clone, PartialEq)]
pub struct SignalBand {
    /// Band name (`"overall"` for the pooled regression).
    pub band: String,
    /// Exposure-weighted OLS slope of next-period ratio on flat (`λ = 1`)
    /// exposure-weighted past average (`NaN` if predictor variance is zero).
    pub slope: f64,
    /// Exposure-weighted OLS intercept (`NaN` if predictor variance is zero).
    pub intercept: f64,
    /// Exposure-weighted `R²` (`NaN` if predictor or response variance is zero).
    pub r_squared: f64,
    /// Number of qualifying rows in the band.
    pub n_obs: usize,
    /// Total exposure of qualifying rows in the band.
    pub total_exposure: f64,
}

/// Result of the pre-modelling historical signal check (Morris 2026, Section
/// 3.2), returned by [`signal_check`].
#[derive(Debug, Clone, PartialEq)]
pub struct SignalCheck {
    /// Overall exposure-weighted regression of next-period ratio on flat past
    /// average.
    pub overall: SignalBand,
    /// Per-exposure-band regressions in the panel's exposure-band order.
    pub by_band: Vec<SignalBand>,
}

/// Pre-modelling historical signal check (Morris 2026, Section 3.2):
/// exposure-weighted OLS slope and `R²` of next-period ratio (`panel.response()`)
/// on the flat (`λ = 1`) exposure-weighted past average (`panel.past_average()`),
/// weighted by current-period exposure, overall and by exposure band.
///
/// When `training_only` is `true`, only training rows (`panel.is_train()`) are
/// used. Rows with zero current exposure, zero lookback exposure, or non-finite
/// response / past average are excluded. Fails when no qualifying rows remain.
pub fn signal_check(panel: &ExperiencePanel, training_only: bool) -> Result<SignalCheck> {
    let n = panel.n_rows();
    let is_train = panel.is_train();
    let exposure = panel.exposure();
    let lookback = panel.lookback_exposure();
    let response = panel.response();
    let past = panel.past_average();
    let band_indices = panel.exposure_band_indices();

    let qualifying: Vec<usize> = (0..n)
        .filter(|&i| {
            (!training_only || is_train[i])
                && exposure[i] > 0.0
                && lookback[i] > 0.0
                && response[i].is_finite()
                && past[i].is_finite()
        })
        .collect();

    if qualifying.is_empty() {
        return Err(Error::Data(
            "signal_check needs at least one qualifying row with positive exposure and lookback history"
                .into(),
        ));
    }

    let overall_cal = weighted_ols_band("overall", &qualifying, past, response, exposure);
    let overall = SignalBand {
        band: overall_cal.band,
        slope: overall_cal.slope,
        intercept: overall_cal.intercept,
        r_squared: overall_cal.r_squared,
        n_obs: overall_cal.n_obs,
        total_exposure: overall_cal.total_exposure,
    };

    let by_band = panel
        .standardization()
        .exposure_band_names
        .iter()
        .enumerate()
        .map(|(b, name)| {
            let idx: Vec<usize> = qualifying
                .iter()
                .copied()
                .filter(|&i| band_indices[i] == Some(b))
                .collect();
            let c = weighted_ols_band(name, &idx, past, response, exposure);
            SignalBand {
                band: c.band,
                slope: c.slope,
                intercept: c.intercept,
                r_squared: c.r_squared,
                n_obs: c.n_obs,
                total_exposure: c.total_exposure,
            }
        })
        .collect();

    Ok(SignalCheck { overall, by_band })
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

struct LagArrays {
    lag_present: Vec<bool>,
    lag_exposures: Vec<f64>,
    lag_losses: Vec<f64>,
    lag_ratios: Vec<f64>,
    lag_responses: Vec<f64>,
    lookback_exposure: Vec<f64>,
    lag_count: Vec<usize>,
    prior_periods: Vec<usize>,
    past_average: Vec<f64>,
    past_raw_average: Vec<f64>,
    cv: Vec<f64>,
}

fn validate_options(options: ExperiencePanelOptions) -> Result<()> {
    if options.max_lags == 0 {
        return Err(Error::InvalidParameter {
            name: "max_lags",
            value: 0.0,
            reason: "must be at least 1",
        });
    }
    if options.exposure_bands == 0 {
        return Err(Error::InvalidParameter {
            name: "exposure_bands",
            value: 0.0,
            reason: "must be at least 1",
        });
    }
    Ok(())
}

fn same_length(expected: usize, actual: usize, name: &str) -> Result<()> {
    if actual != expected {
        return Err(Error::Data(format!(
            "{name} has length {actual}, expected {expected}"
        )));
    }
    Ok(())
}

fn validate_table_inputs(
    accounts: &[String],
    periods: &[i64],
    exposure: &[f64],
    values: &[f64],
    input: ExperienceInput,
) -> Result<()> {
    let n = accounts.len();
    if n == 0 {
        return Err(Error::Data("ExperiencePanel needs at least one row".into()));
    }
    same_length(n, periods.len(), "periods")?;
    same_length(n, exposure.len(), "exposure")?;
    same_length(n, values.len(), "values")?;
    let mut seen: HashMap<(&str, i64), usize> = HashMap::with_capacity(n);
    for i in 0..n {
        if !exposure[i].is_finite() || exposure[i] < 0.0 {
            return Err(Error::InvalidParameter {
                name: "exposure",
                value: exposure[i],
                reason: "must be finite and non-negative",
            });
        }
        if !values[i].is_finite() || values[i] < 0.0 {
            return Err(Error::InvalidParameter {
                name: "values",
                value: values[i],
                reason: "must be finite and non-negative",
            });
        }
        if matches!(input, ExperienceInput::Count) && values[i].fract() != 0.0 {
            return Err(Error::InvalidParameter {
                name: "values",
                value: values[i],
                reason: "claim counts must be non-negative whole numbers",
            });
        }
        if matches!(input, ExperienceInput::Amount | ExperienceInput::Count)
            && exposure[i] == 0.0
            && values[i] > 0.0
        {
            return Err(Error::Data(format!(
                "row {i} (account {:?}, period {}) has positive {} ({}) with zero exposure",
                accounts[i],
                periods[i],
                input.name(),
                values[i]
            )));
        }
        if let Some(prev) = seen.insert((accounts[i].as_str(), periods[i]), i) {
            return Err(Error::Data(format!(
                "duplicate (account, period) pair ({:?}, {}) at rows {prev} and {i}",
                accounts[i], periods[i]
            )));
        }
    }
    Ok(())
}

fn derive_losses_and_ratios(
    exposure: &[f64],
    values: &[f64],
    input: ExperienceInput,
) -> (Vec<f64>, Vec<f64>) {
    let n = exposure.len();
    let mut losses = Vec::with_capacity(n);
    let mut ratios = Vec::with_capacity(n);
    for i in 0..n {
        let e = exposure[i];
        let v = values[i];
        match input {
            ExperienceInput::Ratio => {
                losses.push(if e > 0.0 { v * e } else { 0.0 });
                ratios.push(v);
            }
            ExperienceInput::Amount | ExperienceInput::Count => {
                losses.push(v);
                ratios.push(if e > 0.0 { v / e } else { f64::NAN });
            }
        }
    }
    (losses, ratios)
}

fn resolve_period_means(
    periods: &[i64],
    exposure: &[f64],
    raw_losses: &[f64],
    is_train: &[bool],
    mode: CalendarNormalization,
    explicit_period_means: Option<&BTreeMap<i64, f64>>,
) -> Result<BTreeMap<i64, f64>> {
    // Validate any caller-supplied period means strictly first.
    let mut explicit = BTreeMap::new();
    overlay_period_means(&mut explicit, explicit_period_means)?;

    if !mode.is_enabled() {
        return Ok(BTreeMap::new());
    }

    let training_only = matches!(mode, CalendarNormalization::TrainingOnly);
    let mut sums: BTreeMap<i64, (f64, f64)> = BTreeMap::new();
    for i in 0..periods.len() {
        let p = periods[i];
        if training_only {
            if is_train[i] && exposure[i] > 0.0 {
                let entry = sums.entry(p).or_insert((0.0, 0.0));
                entry.0 += raw_losses[i];
                entry.1 += exposure[i];
            }
        } else {
            let entry = sums.entry(p).or_insert((0.0, 0.0));
            if exposure[i] > 0.0 {
                entry.0 += raw_losses[i];
                entry.1 += exposure[i];
            }
        }
    }

    // Honor validated explicit overrides before checking whether an observed
    // period has a usable positive fitted mean.
    let mut means = explicit;
    for (p, (loss_sum, expo_sum)) in sums {
        if means.contains_key(&p) {
            continue;
        }
        if expo_sum <= 0.0 {
            return Err(Error::Data(format!(
                "calendar normalization requires positive total exposure in period {p} (or an explicit period_means override)"
            )));
        }
        let mu = loss_sum / expo_sum;
        if !mu.is_finite() || mu <= 0.0 {
            let scope = if training_only {
                "training-only calendar normalization requires a positive training portfolio mean"
            } else {
                "calendar normalization requires a positive portfolio mean"
            };
            return Err(Error::Data(format!(
                "{scope} in period {p}, got {mu} (or supply an explicit period_means override)"
            )));
        }
        means.insert(p, mu);
    }
    Ok(means)
}

fn overlay_period_means(
    dst: &mut BTreeMap<i64, f64>,
    src: Option<&BTreeMap<i64, f64>>,
) -> Result<()> {
    if let Some(map) = src {
        for (&p, &m) in map {
            if !m.is_finite() || m <= 0.0 {
                return Err(Error::Data(format!(
                    "period mean for period {p} must be finite and positive, got {m}"
                )));
            }
            dst.insert(p, m);
        }
    }
    Ok(())
}

fn apply_period_means(
    periods: &[i64],
    raw_ratios: &[f64],
    period_means: &BTreeMap<i64, f64>,
    mode: CalendarNormalization,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let n = periods.len();
    let mut row_means = Vec::with_capacity(n);
    let mut response = Vec::with_capacity(n);
    for i in 0..n {
        let mu = if mode.is_enabled() {
            *period_means.get(&periods[i]).ok_or_else(|| {
                Error::Data(format!(
                    "missing period mean for period {} under {} calendar normalization; supply explicit period_means for unseen or non-training periods",
                    periods[i],
                    mode.name()
                ))
            })?
        } else {
            1.0
        };
        row_means.push(mu);
        response.push(if raw_ratios[i].is_finite() {
            raw_ratios[i] / mu
        } else {
            f64::NAN
        });
    }
    Ok((row_means, response))
}

fn build_lags(
    accounts: &[String],
    periods: &[i64],
    exposure: &[f64],
    raw_losses: &[f64],
    raw_ratios: &[f64],
    response: &[f64],
    max_lags: usize,
) -> LagArrays {
    let n = accounts.len();
    let mut index: HashMap<(&str, i64), usize> = HashMap::with_capacity(n);
    let mut by_account: HashMap<&str, Vec<i64>> = HashMap::new();
    for i in 0..n {
        index.insert((accounts[i].as_str(), periods[i]), i);
        if exposure[i] > 0.0 {
            by_account
                .entry(accounts[i].as_str())
                .or_default()
                .push(periods[i]);
        }
    }
    for ps in by_account.values_mut() {
        ps.sort_unstable();
    }

    let total_cells = n * max_lags;
    let mut lag_present = vec![false; total_cells];
    let mut lag_exposures = vec![0.0; total_cells];
    let mut lag_losses = vec![0.0; total_cells];
    let mut lag_ratios = vec![f64::NAN; total_cells];
    let mut lag_responses = vec![f64::NAN; total_cells];

    let mut lookback_exposure = Vec::with_capacity(n);
    let mut lag_count = Vec::with_capacity(n);
    let mut prior_periods = Vec::with_capacity(n);
    let mut past_average = Vec::with_capacity(n);
    let mut past_raw_average = Vec::with_capacity(n);
    let mut cv = Vec::with_capacity(n);

    let mut hist_ratios = Vec::with_capacity(max_lags);
    let mut resp_pairs = Vec::with_capacity(max_lags);
    let mut raw_pairs = Vec::with_capacity(max_lags);
    for i in 0..n {
        let acct = accounts[i].as_str();
        let t = periods[i];
        let base = i * max_lags;

        let mut expo_sum = 0.0;
        let mut pos_lags = 0usize;
        hist_ratios.clear();
        resp_pairs.clear();
        raw_pairs.clear();

        for k in 1..=max_lags {
            if let Some(prev_t) = t.checked_sub(k as i64)
                && let Some(&j) = index.get(&(acct, prev_t))
            {
                let slot = base + (k - 1);
                lag_present[slot] = true;
                lag_exposures[slot] = exposure[j];
                lag_losses[slot] = raw_losses[j];
                lag_ratios[slot] = raw_ratios[j];
                lag_responses[slot] = response[j];
                if exposure[j] > 0.0 {
                    expo_sum += exposure[j];
                    resp_pairs.push((exposure[j], response[j]));
                    raw_pairs.push((exposure[j], raw_ratios[j]));
                    pos_lags += 1;
                    if raw_ratios[j].is_finite() {
                        hist_ratios.push(raw_ratios[j]);
                    }
                }
            }
        }

        let prior = by_account
            .get(acct)
            .map_or(0, |ps| ps.partition_point(|&p| p < t));

        lookback_exposure.push(expo_sum);
        lag_count.push(pos_lags);
        prior_periods.push(prior);
        past_average.push(weighted_average_exact(&resp_pairs));
        past_raw_average.push(weighted_average_exact(&raw_pairs));
        cv.push(sample_cv(&hist_ratios));
    }

    LagArrays {
        lag_present,
        lag_exposures,
        lag_losses,
        lag_ratios,
        lag_responses,
        lookback_exposure,
        lag_count,
        prior_periods,
        past_average,
        past_raw_average,
        cv,
    }
}

/// Exact IEEE-754 decomposition of a positive finite `f64` into `(m, e)` with
/// `1.0 <= m < 2.0` and `x == m * 2^e`, handling subnormals without precision loss.
fn frexp_pos(x: f64) -> (f64, i64) {
    debug_assert!(x.is_finite() && x > 0.0);
    let bits = x.to_bits();
    let raw_exp = ((bits >> 52) & 0x7ff) as i64;
    if raw_exp == 0 {
        let norm = (x * f64::from_bits((1023u64 + 54) << 52)).to_bits();
        let norm_exp = ((norm >> 52) & 0x7ff) as i64 - 1023 - 54;
        let m = f64::from_bits((norm & 0x000f_ffff_ffff_ffff) | (1023u64 << 52));
        (m, norm_exp)
    } else {
        let e = raw_exp - 1023;
        let m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | (1023u64 << 52));
        (m, e)
    }
}

/// Computes `x * 2^exp` for a non-negative finite `x` with single rounding,
/// handling normal and subnormal outputs without intermediate over/underflow.
fn ldexp_nonneg(x: f64, exp: i64) -> f64 {
    if x == 0.0 || !x.is_finite() {
        return x;
    }
    let (m, me) = frexp_pos(x);
    let total_e = me.saturating_add(exp);
    if total_e > 1023 {
        return f64::INFINITY;
    }
    if total_e >= -1022 {
        let biased = (total_e + 1023) as u64;
        return f64::from_bits((m.to_bits() & 0x000f_ffff_ffff_ffff) | (biased << 52));
    }
    if total_e >= -1075 {
        let min_norm = f64::from_bits((m.to_bits() & 0x000f_ffff_ffff_ffff) | (1u64 << 52));
        let shift = total_e + 1022; // in -53..=-1
        let factor = f64::from_bits(((1023 + shift) as u64) << 52);
        return min_norm * factor;
    }
    0.0
}

/// Exposure-weighted average `Σ w_k v_k / Σ w_k` over strictly positive weights
/// represented as `(w_mantissa, w_exp, value)` where `w_k = w_mantissa * 2^w_exp`.
///
/// - Preserves `min_v` bit-for-bit whenever all positive-weight observations
///   share the same value (including single-lag observations).
/// - Scales numerator products `w_k * (v_k - min_v)` by their actual combined
///   exponents and scales `Σ w_k` separately, restoring the exponent difference
///   only at the final quotient so neither intermediate overflow nor
///   intermediate underflow can erase a representable result.
fn weighted_average_scaled(terms: &[(f64, i64, f64)]) -> f64 {
    if terms.is_empty() {
        return f64::NAN;
    }
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for &(_, _, v) in terms {
        if !v.is_finite() {
            return f64::NAN;
        }
        if v < min_v {
            min_v = v;
        }
        if v > max_v {
            max_v = v;
        }
    }
    if min_v == max_v {
        return min_v;
    }

    // Denominator `Σ w_k` scaled to its maximum exponent `max_we`.
    let max_we = terms.iter().map(|&(_, we, _)| we).max().unwrap();
    let mut w_scaled: Vec<(i64, f64)> = terms
        .iter()
        .map(|&(wm, we, _)| (we.saturating_sub(max_we), wm))
        .collect();
    w_scaled.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    let sw: f64 = w_scaled
        .iter()
        .map(|&(rel_e, wm)| ldexp_nonneg(wm, rel_e))
        .sum();
    if !sw.is_finite() || sw <= 0.0 {
        return f64::NAN;
    }
    let (den_m, den_de) = frexp_pos(sw);
    let den_e = max_we.saturating_add(den_de);

    // Numerator `Σ w_k * (v_k - min_v)` scaled by actual product exponents `we_k + de_k`.
    let mut prods: Vec<(i64, f64)> = Vec::with_capacity(terms.len());
    for &(wm, we, v) in terms {
        if v > min_v {
            let diff = v - min_v;
            let (dm, de) = if diff.is_finite() {
                frexp_pos(diff)
            } else {
                let half_diff = v * 0.5 - min_v * 0.5;
                let (hm, he) = frexp_pos(half_diff);
                (hm, he + 1)
            };
            let (pm, p_extra) = frexp_pos(wm * dm);
            prods.push((we.saturating_add(de).saturating_add(p_extra), pm));
        }
    }
    if prods.is_empty() {
        return min_v;
    }
    let max_pe = prods.iter().map(|&(pe, _)| pe).max().unwrap();
    prods.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    let sn: f64 = prods
        .iter()
        .map(|&(pe, pm)| ldexp_nonneg(pm, pe.saturating_sub(max_pe)))
        .sum();
    if !sn.is_finite() || sn <= 0.0 {
        return min_v;
    }
    let (num_m, num_de) = frexp_pos(sn);
    let num_e = max_pe.saturating_add(num_de);

    // Restore exponent difference only when forming the final quotient.
    let delta = ldexp_nonneg(num_m / den_m, num_e.saturating_sub(den_e));
    (min_v + delta).clamp(min_v, max_v)
}

fn weighted_average_exact(pairs: &[(f64, f64)]) -> f64 {
    let mut terms = Vec::with_capacity(pairs.len());
    for &(w, v) in pairs {
        if w > 0.0 {
            if !v.is_finite() {
                return f64::NAN;
            }
            let (wm, we) = frexp_pos(w);
            terms.push((wm, we, v));
        }
    }
    weighted_average_scaled(&terms)
}

fn sample_cv(values: &[f64]) -> f64 {
    if values.len() < 2 {
        return f64::NAN;
    }
    let scale = sample_mean_sd(values.iter().copied());
    if scale.mean > 0.0 && scale.sd.is_finite() {
        scale.sd / scale.mean
    } else {
        f64::NAN
    }
}

fn sample_mean_sd(iter: impl Iterator<Item = f64>) -> FeatureScale {
    let vals: Vec<f64> = iter.filter(|v| v.is_finite()).collect();
    let m = vals.len();
    if m == 0 {
        return FeatureScale {
            mean: f64::NAN,
            sd: f64::NAN,
        };
    }
    let mut min_v = vals[0];
    let mut max_v = vals[0];
    for &x in &vals[1..] {
        if x < min_v {
            min_v = x;
        }
        if x > max_v {
            max_v = x;
        }
    }
    if min_v == max_v {
        return FeatureScale {
            mean: min_v,
            sd: if m < 2 { f64::NAN } else { 0.0 },
        };
    }
    let span = max_v - min_v;
    let (shift, scale) = if span.is_finite() && span > 0.0 {
        (min_v, span)
    } else {
        (0.0, max_v.abs().max(min_v.abs()))
    };
    let u_mean: f64 = vals.iter().map(|&x| (x - shift) / scale).sum::<f64>() / m as f64;
    let mean = shift + u_mean * scale;
    let ss_u: f64 = vals
        .iter()
        .map(|&x| {
            let d = (x - shift) / scale - u_mean;
            d * d
        })
        .sum();
    let sd = (ss_u / (m - 1) as f64).sqrt() * scale;
    FeatureScale { mean, sd }
}

fn quantile_type7(sorted: &[f64], p: f64) -> f64 {
    debug_assert!(!sorted.is_empty());
    let m = sorted.len();
    if m == 1 {
        return sorted[0];
    }
    let h = p.clamp(0.0, 1.0) * (m - 1) as f64;
    let lo = (h.floor() as usize).min(m - 1);
    let hi = (h.ceil() as usize).min(m - 1);
    let frac = h - lo as f64;
    sorted[lo] + frac * (sorted[hi] - sorted[lo])
}

fn band_names_for(n_bands: usize) -> Vec<String> {
    if n_bands == 3 {
        vec!["Small".into(), "Mid".into(), "Large".into()]
    } else {
        (1..=n_bands).map(|k| format!("Band {k}")).collect()
    }
}

fn compute_standardization(
    accounts: &[String],
    periods: &[i64],
    exposure: &[f64],
    is_train: &[bool],
    lags: &LagArrays,
    exposure_bands: usize,
    period_means: BTreeMap<i64, f64>,
) -> Result<PanelStandardization> {
    let n = accounts.len();
    let log_exposure = sample_mean_sd(
        (0..n)
            .filter(|&i| is_train[i] && exposure[i] > 0.0)
            .map(|i| exposure[i].ln()),
    );
    let log_lookback_exposure = sample_mean_sd(
        (0..n)
            .filter(|&i| is_train[i] && lags.lookback_exposure[i] > 0.0)
            .map(|i| lags.lookback_exposure[i].ln()),
    );
    let lag_count = sample_mean_sd(
        (0..n)
            .filter(|&i| is_train[i])
            .map(|i| lags.lag_count[i] as f64),
    );
    let prior_periods = sample_mean_sd(
        (0..n)
            .filter(|&i| is_train[i])
            .map(|i| lags.prior_periods[i] as f64),
    );
    let cv = sample_mean_sd(
        (0..n)
            .filter(|&i| is_train[i] && lags.cv[i].is_finite())
            .map(|i| lags.cv[i]),
    );
    let period = sample_mean_sd((0..n).filter(|&i| is_train[i]).map(|i| periods[i] as f64));

    let train_count = is_train.iter().filter(|&&t| t).count();
    let exposure_sum: f64 = (0..n).filter(|&i| is_train[i]).map(|i| exposure[i]).sum();
    let exposure_mean = exposure_sum / train_count as f64;

    // Mean training exposure per unique training account.
    let mut acct_totals: BTreeMap<String, (f64, usize)> = BTreeMap::new();
    for i in 0..n {
        if is_train[i] {
            let entry = acct_totals.entry(accounts[i].clone()).or_insert((0.0, 0));
            entry.0 += exposure[i];
            entry.1 += 1;
        }
    }
    let mut account_mean_exposures = BTreeMap::new();
    let mut positive_means = Vec::new();
    for (acct, (sum, cnt)) in acct_totals {
        let m = sum / cnt as f64;
        account_mean_exposures.insert(acct, m);
        if m > 0.0 {
            positive_means.push(m);
        }
    }
    positive_means.sort_by(f64::total_cmp);

    let log_account_mean_exposure = sample_mean_sd(positive_means.iter().map(|&m| m.ln()));

    let exposure_band_names = band_names_for(exposure_bands);
    let mut exposure_band_breaks = Vec::with_capacity(exposure_bands.saturating_sub(1));
    if !positive_means.is_empty() && exposure_bands > 1 {
        for k in 1..exposure_bands {
            let p = k as f64 / exposure_bands as f64;
            exposure_band_breaks.push(quantile_type7(&positive_means, p));
        }
    }

    Ok(PanelStandardization {
        log_exposure,
        log_lookback_exposure,
        lag_count,
        prior_periods,
        cv,
        period,
        exposure_mean,
        log_account_mean_exposure,
        exposure_band_breaks,
        exposure_band_names,
        account_mean_exposures,
        period_means,
    })
}

#[allow(clippy::too_many_arguments)]
fn assemble_panel(
    input: ExperienceInput,
    options: ExperiencePanelOptions,
    accounts: Vec<String>,
    periods: Vec<i64>,
    exposure: Vec<f64>,
    raw_values: Vec<f64>,
    raw_losses: Vec<f64>,
    raw_ratios: Vec<f64>,
    response: Vec<f64>,
    is_train: Vec<bool>,
    period_means: BTreeMap<i64, f64>,
    row_period_means: Vec<f64>,
    lags: LagArrays,
    standardization: PanelStandardization,
) -> ExperiencePanel {
    let n = accounts.len();

    // As-of fallback mean positive exposure per account for accounts not
    // present in training: sort each unseen account's positive-exposure rows by
    // ascending period and take prefix averages so row `(account, t)` uses only
    // periods `<= t` (no future-exposure leakage; invariant to appending future
    // rows or reordering the table).
    let mut unseen_history: HashMap<&str, Vec<(i64, f64)>> = HashMap::new();
    for i in 0..n {
        if !standardization
            .account_mean_exposures
            .contains_key(&accounts[i])
            && exposure[i] > 0.0
        {
            unseen_history
                .entry(accounts[i].as_str())
                .or_default()
                .push((periods[i], exposure[i]));
        }
    }
    let mut unseen_prefix: HashMap<&str, Vec<(i64, f64)>> =
        HashMap::with_capacity(unseen_history.len());
    for (acct, mut rows) in unseen_history {
        rows.sort_unstable_by_key(|&(p, _)| p);
        let mut cum = 0.0;
        for (_, val) in &mut rows {
            cum += *val;
            *val = cum;
        }
        unseen_prefix.insert(acct, rows);
    }

    let mut exposure_weight = Vec::with_capacity(n);
    let mut log_exposure_std = Vec::with_capacity(n);
    let mut log_lookback_exposure_std = Vec::with_capacity(n);
    let mut lag_count_std = Vec::with_capacity(n);
    let mut prior_periods_std = Vec::with_capacity(n);
    let mut cv_std = Vec::with_capacity(n);
    let mut period_std = Vec::with_capacity(n);
    let mut account_mean_exposure = Vec::with_capacity(n);
    let mut log_account_mean_exposure_std = Vec::with_capacity(n);
    let mut exposure_band_indices = Vec::with_capacity(n);
    let mut exposure_band_labels = Vec::with_capacity(n);

    for i in 0..n {
        exposure_weight.push(exposure[i] / standardization.exposure_mean);
        log_exposure_std.push(if exposure[i] > 0.0 {
            standardization.log_exposure.standardize(exposure[i].ln())
        } else {
            f64::NAN
        });
        // Explicit branch on lookback_exposure > 0: never take ln(0).
        log_lookback_exposure_std.push(if lags.lookback_exposure[i] > 0.0 {
            standardization
                .log_lookback_exposure
                .standardize(lags.lookback_exposure[i].ln())
        } else {
            f64::NAN
        });
        lag_count_std.push(
            standardization
                .lag_count
                .standardize(lags.lag_count[i] as f64),
        );
        prior_periods_std.push(
            standardization
                .prior_periods
                .standardize(lags.prior_periods[i] as f64),
        );
        cv_std.push(standardization.cv.standardize(lags.cv[i]));
        period_std.push(standardization.period.standardize(periods[i] as f64));

        let ame = match standardization.account_mean_exposures.get(&accounts[i]) {
            Some(&m) if m > 0.0 => m,
            Some(_) => f64::NAN,
            None => unseen_prefix
                .get(accounts[i].as_str())
                .map_or(f64::NAN, |hist| {
                    let k = hist.partition_point(|&(p, _)| p <= periods[i]);
                    if k > 0 {
                        hist[k - 1].1 / k as f64
                    } else {
                        f64::NAN
                    }
                }),
        };
        account_mean_exposure.push(ame);
        log_account_mean_exposure_std.push(if ame.is_finite() && ame > 0.0 {
            standardization
                .log_account_mean_exposure
                .standardize(ame.ln())
        } else {
            f64::NAN
        });
        let b_idx = standardization.exposure_band_index(ame);
        exposure_band_indices.push(b_idx);
        exposure_band_labels.push(match b_idx {
            Some(idx) => standardization.exposure_band_names[idx].clone(),
            None => String::new(),
        });
    }

    ExperiencePanel {
        input,
        options,
        accounts,
        periods,
        exposure,
        raw_values,
        raw_losses,
        raw_ratios,
        response,
        is_train,
        period_means,
        row_period_means,
        lag_present: lags.lag_present,
        lag_exposures: lags.lag_exposures,
        lag_losses: lags.lag_losses,
        lag_ratios: lags.lag_ratios,
        lag_responses: lags.lag_responses,
        lookback_exposure: lags.lookback_exposure,
        lag_count: lags.lag_count,
        prior_periods: lags.prior_periods,
        past_average: lags.past_average,
        past_raw_average: lags.past_raw_average,
        cv: lags.cv,
        exposure_weight,
        log_exposure_std,
        log_lookback_exposure_std,
        lag_count_std,
        prior_periods_std,
        cv_std,
        period_std,
        account_mean_exposure,
        log_account_mean_exposure_std,
        exposure_band_indices,
        exposure_band_labels,
        standardization,
    }
}

fn validate_scoring_inputs(actual: &[f64], predicted: &[f64], exposure: &[f64]) -> Result<()> {
    let n = actual.len();
    if n == 0 {
        return Err(Error::Data("scoring requires at least one row".into()));
    }
    same_length(n, predicted.len(), "predicted")?;
    same_length(n, exposure.len(), "exposure")?;
    let mut total_w = 0.0;
    for i in 0..n {
        if !actual[i].is_finite() {
            return Err(Error::InvalidParameter {
                name: "actual",
                value: actual[i],
                reason: "must be finite",
            });
        }
        if !predicted[i].is_finite() {
            return Err(Error::InvalidParameter {
                name: "predicted",
                value: predicted[i],
                reason: "must be finite",
            });
        }
        if !exposure[i].is_finite() || exposure[i] < 0.0 {
            return Err(Error::InvalidParameter {
                name: "exposure",
                value: exposure[i],
                reason: "must be finite and non-negative",
            });
        }
        total_w += exposure[i];
    }
    if total_w <= 0.0 {
        return Err(Error::InvalidParameter {
            name: "exposure",
            value: total_w,
            reason: "total exposure must be positive",
        });
    }
    Ok(())
}

fn group_band_indices(bands: &[&str]) -> Vec<(String, Vec<usize>)> {
    let mut groups: Vec<(String, Vec<usize>)> = Vec::new();
    let mut lookup: HashMap<&str, usize> = HashMap::new();
    for (i, &lbl) in bands.iter().enumerate() {
        if lbl.is_empty() {
            continue;
        }
        match lookup.get(lbl) {
            Some(&pos) => groups[pos].1.push(i),
            None => {
                let pos = groups.len();
                lookup.insert(lbl, pos);
                groups.push((lbl.to_string(), vec![i]));
            }
        }
    }
    groups
}

fn weighted_ols_band(
    band: &str,
    indices: &[usize],
    x: &[f64],
    y: &[f64],
    w: &[f64],
) -> BandCalibrationSlope {
    let n_obs = indices.len();
    let mut sw = 0.0;
    let mut max_w = 0.0f64;
    let mut pos_count = 0usize;
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;

    for &i in indices {
        let wi = w[i];
        if wi > 0.0 {
            sw += wi;
            if wi > max_w {
                max_w = wi;
            }
            let xi = x[i];
            let yi = y[i];
            if xi < min_x {
                min_x = xi;
            }
            if xi > max_x {
                max_x = xi;
            }
            if yi < min_y {
                min_y = yi;
            }
            if yi > max_y {
                max_y = yi;
            }
            pos_count += 1;
        }
    }

    if pos_count == 0 || sw <= 0.0 || min_x == max_x {
        return BandCalibrationSlope {
            band: band.to_string(),
            slope: f64::NAN,
            intercept: f64::NAN,
            r_squared: f64::NAN,
            n_obs,
            total_exposure: sw,
        };
    }

    if min_y == max_y {
        return BandCalibrationSlope {
            band: band.to_string(),
            slope: 0.0,
            intercept: min_y,
            r_squared: f64::NAN,
            n_obs,
            total_exposure: sw,
        };
    }

    let x_span = max_x - min_x;
    let (x0, scale_x) = if x_span.is_finite() && x_span > 0.0 {
        (min_x, x_span)
    } else {
        (0.0, max_x.abs().max(min_x.abs()))
    };
    let y_span = max_y - min_y;
    let (y0, scale_y) = if y_span.is_finite() && y_span > 0.0 {
        (min_y, y_span)
    } else {
        (0.0, max_y.abs().max(min_y.abs()))
    };

    let mut sw_norm = 0.0;
    let mut su = 0.0;
    let mut sv = 0.0;
    for &i in indices {
        let wi = w[i];
        if wi > 0.0 {
            let wn = wi / max_w;
            sw_norm += wn;
            su += wn * ((x[i] - x0) / scale_x);
            sv += wn * ((y[i] - y0) / scale_y);
        }
    }
    let mu_u = su / sw_norm;
    let mu_v = sv / sw_norm;

    let mut sxx_u = 0.0;
    let mut syy_v = 0.0;
    let mut sxy_uv = 0.0;
    for &i in indices {
        let wi = w[i];
        if wi > 0.0 {
            let wn = wi / max_w;
            let du = (x[i] - x0) / scale_x - mu_u;
            let dv = (y[i] - y0) / scale_y - mu_v;
            sxx_u += wn * du * du;
            syy_v += wn * dv * dv;
            sxy_uv += wn * du * dv;
        }
    }

    if !sxx_u.is_finite() || sxx_u <= 0.0 {
        return BandCalibrationSlope {
            band: band.to_string(),
            slope: f64::NAN,
            intercept: f64::NAN,
            r_squared: f64::NAN,
            n_obs,
            total_exposure: sw,
        };
    }

    let slope_uv = sxy_uv / sxx_u;
    let scale_ratio = scale_y / scale_x;
    let slope = if scale_ratio.is_finite() {
        slope_uv * scale_ratio
    } else {
        (slope_uv * scale_y) / scale_x
    };
    if !slope.is_finite() {
        return BandCalibrationSlope {
            band: band.to_string(),
            slope: f64::NAN,
            intercept: f64::NAN,
            r_squared: f64::NAN,
            n_obs,
            total_exposure: sw,
        };
    }
    let mx = x0 + mu_u * scale_x;
    let my = y0 + mu_v * scale_y;
    let intercept = my - slope * mx;
    let r_squared = if syy_v.is_finite() && syy_v > 0.0 {
        let sse_v: f64 = indices
            .iter()
            .filter(|&&i| w[i] > 0.0)
            .map(|&i| {
                let wn = w[i] / max_w;
                let du = (x[i] - x0) / scale_x - mu_u;
                let dv = (y[i] - y0) / scale_y - mu_v;
                let err = dv - slope_uv * du;
                wn * err * err
            })
            .sum();
        (1.0 - sse_v / syy_v).clamp(0.0, 1.0)
    } else {
        f64::NAN
    };
    BandCalibrationSlope {
        band: band.to_string(),
        slope,
        intercept,
        r_squared,
        n_obs,
        total_exposure: sw,
    }
}

fn rate_normalized_gini(actual: &[f64], predicted: &[f64], exposure: &[f64]) -> f64 {
    let m = actual.len();
    if m < 2 {
        return f64::NAN;
    }
    let mut min_a = actual[0];
    let mut max_a = actual[0];
    let mut min_p = predicted[0];
    let mut max_p = predicted[0];
    let mut max_w = exposure[0];
    let mut total_loss = 0.0;
    for i in 0..m {
        let a = actual[i];
        let p = predicted[i];
        let w = exposure[i];
        if a < min_a {
            min_a = a;
        }
        if a > max_a {
            max_a = a;
        }
        if p < min_p {
            min_p = p;
        }
        if p > max_p {
            max_p = p;
        }
        if w > max_w {
            max_w = w;
        }
        total_loss += a * w;
    }
    if min_a == max_a || !total_loss.is_finite() || total_loss == 0.0 || max_w <= 0.0 {
        return f64::NAN;
    }
    if min_p == max_p {
        return 0.0;
    }

    // Normalise positive weights onto (0, 1] to avoid overflow in pairwise
    // products `w_i * w_j`.
    let wn: Vec<f64> = exposure.iter().map(|&w| w / max_w).collect();

    // Sort and group unique actual rates so both the weighted median `a_med`
    // and the positive-term denominator are invariant to input row order.
    let mut order_a: Vec<usize> = (0..m).collect();
    order_a.sort_by(|&i, &j| actual[i].total_cmp(&actual[j]));
    let mut uniq_a: Vec<f64> = Vec::new();
    let mut group_w: Vec<f64> = Vec::new();
    for grp in order_a.chunk_by(|&i, &j| actual[i] == actual[j]) {
        let w_sum: f64 = grp.iter().map(|&i| wn[i]).sum();
        uniq_a.push(actual[grp[0]]);
        group_w.push(w_sum);
    }
    let r = uniq_a.len();
    if r < 2 {
        return f64::NAN;
    }

    // Weighted median of `actual`. Shifting `actual` by `a_med` guarantees that
    // every partial product in the O(m log m) tie-grouped concordance sweep is
    // bounded by `<= 8 * denom`, preventing cancellation under extreme exposure
    // ratios such as `[1, 1, 1e16]`.
    let total_w: f64 = group_w.iter().sum();
    let half_w = 0.5 * total_w;
    let mut pref = 0.0;
    let mut a_med = uniq_a[r - 1];
    for g in 0..r {
        pref += group_w[g];
        if pref >= half_w {
            a_med = uniq_a[g];
            break;
        }
    }

    let max_dev = (max_a - a_med).abs().max((min_a - a_med).abs());
    let (shift, scale_a) = if max_dev.is_finite() && max_dev > 0.0 {
        (a_med, max_dev)
    } else {
        (0.0, max_a.abs().max(min_a.abs()))
    };
    let u_uniq: Vec<f64> = uniq_a.iter().map(|&a| (a - shift) / scale_a).collect();
    let u: Vec<f64> = actual.iter().map(|&a| (a - shift) / scale_a).collect();

    // Exact denominator via positive adjacent increments:
    //   `Σ_{a_i < a_j} wn_i wn_j (u_j - u_i)
    //    = Σ_{t=1}^{r-1} W_left(t) * W_right(t) * (u_uniq[t] - u_uniq[t-1])`
    // Every factor is strictly positive (zero subtraction cancellation).
    let mut suffix_w = vec![0.0; r];
    let mut acc_s = 0.0;
    for g in (0..r).rev() {
        acc_s += group_w[g];
        suffix_w[g] = acc_s;
    }
    let mut denom = 0.0;
    let mut left_w = 0.0;
    for t in 1..r {
        left_w += group_w[t - 1];
        let right_w = suffix_w[t];
        let delta = u_uniq[t] - u_uniq[t - 1];
        denom += left_w * right_w * delta;
    }
    if !denom.is_finite() || denom <= 0.0 {
        return f64::NAN;
    }

    // Exact tie-grouped weighted concordance numerator:
    //   `Σ_{p_i < p_j} wn_i wn_j (u_j - u_i) = Σ_h (W_{<h} U_h - U_{<h} W_h)`.
    // Tied predictions (`p_i == p_j`) lie in the same group `h` and contribute 0.
    let mut order_p: Vec<usize> = (0..m).collect();
    order_p.sort_by(|&i, &j| predicted[i].total_cmp(&predicted[j]));
    let mut num = 0.0;
    let mut w_prev = 0.0;
    let mut u_prev = 0.0;
    for grp in order_p.chunk_by(|&i, &j| predicted[i] == predicted[j]) {
        let mut wg = 0.0;
        let mut ug = 0.0;
        for &row in grp {
            wg += wn[row];
            ug += wn[row] * u[row];
        }
        num += w_prev * ug - u_prev * wg;
        w_prev += wg;
        u_prev += ug;
    }

    let out = num / denom;
    if out.is_finite() { out } else { f64::NAN }
}

#[derive(Clone, Copy)]
struct SubsetScores {
    wmse: f64,
    log_wmse: f64,
    gini: f64,
    slope: f64,
    rel_change: Option<f64>,
}

fn score_subset(
    indices: &[usize],
    actual: &[f64],
    predicted: &[f64],
    exposure: &[f64],
    reference: Option<&[f64]>,
) -> SubsetScores {
    let mut sw = 0.0;
    let mut se = 0.0;
    let mut log_se = 0.0;
    let mut log_ok = true;
    let mut ref_se = 0.0;

    let mut pos_actual = Vec::with_capacity(indices.len());
    let mut pos_preds = Vec::with_capacity(indices.len());
    let mut pos_expos = Vec::with_capacity(indices.len());

    for &i in indices {
        let w = exposure[i];
        if w > 0.0 {
            let a = actual[i];
            let p = predicted[i];
            let d = p - a;
            sw += w;
            se += w * d * d;
            if log_ok && a > 0.0 && p > 0.0 {
                let ld = p.ln() - a.ln();
                log_se += w * ld * ld;
            } else {
                log_ok = false;
            }
            if let Some(r) = reference {
                let dr = r[i] - a;
                ref_se += w * dr * dr;
            }
            pos_actual.push(a);
            pos_preds.push(p);
            pos_expos.push(w);
        }
    }

    if sw <= 0.0 {
        return SubsetScores {
            wmse: f64::NAN,
            log_wmse: f64::NAN,
            gini: f64::NAN,
            slope: f64::NAN,
            rel_change: reference.map(|_| f64::NAN),
        };
    }

    let wmse = se / sw;
    let log_wmse = if log_ok { log_se / sw } else { f64::NAN };
    let gini = rate_normalized_gini(&pos_actual, &pos_preds, &pos_expos);
    let slope = weighted_ols_band("", indices, predicted, actual, exposure).slope;
    let rel_change = reference.map(|_| {
        let ref_wmse = ref_se / sw;
        if ref_wmse > 0.0 {
            (wmse - ref_wmse) / ref_wmse
        } else {
            f64::NAN
        }
    });

    SubsetScores {
        wmse,
        log_wmse,
        gini,
        slope,
        rel_change,
    }
}

struct BootDraws {
    wmse: Vec<f64>,
    log_wmse: Vec<f64>,
    gini: Vec<f64>,
    slope: Vec<f64>,
    rel_change: Option<Vec<f64>>,
}

impl BootDraws {
    fn with_capacity(n: usize, has_ref: bool) -> Self {
        Self {
            wmse: Vec::with_capacity(n),
            log_wmse: Vec::with_capacity(n),
            gini: Vec::with_capacity(n),
            slope: Vec::with_capacity(n),
            rel_change: has_ref.then(|| Vec::with_capacity(n)),
        }
    }

    fn push(&mut self, s: SubsetScores) {
        if s.wmse.is_finite() {
            self.wmse.push(s.wmse);
        }
        if s.log_wmse.is_finite() {
            self.log_wmse.push(s.log_wmse);
        }
        if s.gini.is_finite() {
            self.gini.push(s.gini);
        }
        if s.slope.is_finite() {
            self.slope.push(s.slope);
        }
        if let (Some(dst), Some(v)) = (&mut self.rel_change, s.rel_change)
            && v.is_finite()
        {
            dst.push(v);
        }
    }

    fn interval(estimate: f64, draws: &mut [f64], p_lo: f64, p_hi: f64) -> BootstrapInterval {
        if draws.is_empty() {
            return BootstrapInterval {
                estimate,
                lower: f64::NAN,
                upper: f64::NAN,
                valid_draws: 0,
            };
        }
        draws.sort_by(f64::total_cmp);
        BootstrapInterval {
            estimate,
            lower: quantile_type7(draws, p_lo),
            upper: quantile_type7(draws, p_hi),
            valid_draws: draws.len(),
        }
    }

    fn finish(
        &mut self,
        band: &str,
        pt: SubsetScores,
        n_obs: usize,
        total_exposure: f64,
        p_lo: f64,
        p_hi: f64,
    ) -> BandScore {
        let wmse_change_vs_reference = match (&mut self.rel_change, pt.rel_change) {
            (Some(draws), Some(est)) => Some(Self::interval(est, draws, p_lo, p_hi)),
            _ => None,
        };
        BandScore {
            band: band.to_string(),
            wmse: Self::interval(pt.wmse, &mut self.wmse, p_lo, p_hi),
            log_wmse: Self::interval(pt.log_wmse, &mut self.log_wmse, p_lo, p_hi),
            normalized_gini: Self::interval(pt.gini, &mut self.gini, p_lo, p_hi),
            calibration_slope: Self::interval(pt.slope, &mut self.slope, p_lo, p_hi),
            wmse_change_vs_reference,
            n_obs,
            total_exposure,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(v: &[&str]) -> Vec<String> {
        v.iter().map(|x| (*x).to_string()).collect()
    }

    #[test]
    fn time_aligned_lags_distinguish_missing_periods_from_explicit_zeros() {
        // Account A has periods 2000 (loss 100, E=100 -> r=1.0),
        // 2001 (explicit zero loss: loss 0, E=100 -> r=0.0),
        // 2002 is MISSING,
        // 2003 (loss 50, E=100 -> r=0.5).
        let accounts = s(&["A", "A", "A", "B", "B"]);
        let periods = [2000, 2001, 2003, 2001, 2002];
        let exposure = [100.0, 100.0, 100.0, 200.0, 200.0];
        let amounts = [100.0, 0.0, 50.0, 120.0, 140.0];
        let is_train = [false, true, true, false, true];

        let panel = ExperiencePanel::new(
            &accounts,
            &periods,
            &exposure,
            &amounts,
            ExperienceInput::Amount,
            &is_train,
            ExperiencePanelOptions::new().max_lags(4),
        )
        .unwrap();

        // Row 2 is (A, 2003):
        // lag 1 (2002) is MISSING -> present=false, expo=0, ratio=NaN
        // lag 2 (2001) is EXPLICIT ZERO -> present=true, expo=100, loss=0, ratio=0.0
        // lag 3 (2000) is PRESENT -> present=true, expo=100, loss=100, ratio=1.0
        // lag 4 (1999) is MISSING
        assert_eq!(panel.lag_present(2), &[false, true, true, false]);
        assert_eq!(panel.lag_exposures(2), &[0.0, 100.0, 100.0, 0.0]);
        assert_eq!(panel.lag_losses(2), &[0.0, 0.0, 100.0, 0.0]);
        assert!(panel.lag_ratios(2)[0].is_nan());
        assert_eq!(panel.lag_ratios(2)[1], 0.0);
        assert_eq!(panel.lag_ratios(2)[2], 1.0);
        assert!(panel.lag_ratios(2)[3].is_nan());

        // Lookback exposure includes explicit zero year (100 + 100 = 200).
        assert_eq!(panel.lookback_exposure()[2], 200.0);
        assert_eq!(panel.lag_count()[2], 2);
        // Flat past average: (0*100 + 1*100) / (100 + 100) = 0.5 (zero year NOT dropped!).
        assert!((panel.past_average()[2] - 0.5).abs() < 1e-15);

        // With decay lambda = 0.5:
        // lag 2 gets weight 0.5^1 * 100 = 50 (ratio 0.0)
        // lag 3 gets weight 0.5^2 * 100 = 25 (ratio 1.0)
        // EWMA = (0 + 25) / (50 + 25) = 1/3.
        let ewma = panel.ewma_experience(0.5).unwrap();
        assert!((ewma[2] - 1.0 / 3.0).abs() < 1e-15);

        // One-lag observation: Row 1 is (A, 2001) with only lag 1 (2000), KEPT!
        assert_eq!(panel.lag_count()[1], 1);
        assert_eq!(panel.lookback_exposure()[1], 100.0);
        assert!((panel.past_average()[1] - 1.0).abs() < 1e-15);
        assert!(panel.cv()[1].is_nan()); // < 2 lags

        // Row 4 is (B, 2002) with only lag 1 (2001), KEPT!
        assert_eq!(panel.lag_count()[4], 1);
        assert_eq!(panel.lookback_exposure()[4], 200.0);
        assert!((panel.past_average()[4] - 0.6).abs() < 1e-15);
    }

    #[test]
    fn ratio_amount_and_count_inputs_keep_distinct_semantics() {
        let accounts = s(&["A", "A", "B", "B"]);
        let periods = [2020, 2021, 2020, 2021];
        let exposure = [10.0, 20.0, 5.0, 10.0];
        let counts = [2.0, 6.0, 0.0, 3.0];
        let ratios = [0.2, 0.3, 0.0, 0.3];
        let is_train = [false, true, false, true];

        let p_count = ExperiencePanel::new(
            &accounts,
            &periods,
            &exposure,
            &counts,
            ExperienceInput::Count,
            &is_train,
            ExperiencePanelOptions::new().max_lags(3),
        )
        .unwrap();
        assert_eq!(p_count.input(), ExperienceInput::Count);
        assert_eq!(p_count.counts(), Some(counts.as_slice()));
        assert_eq!(p_count.raw_losses(), counts.as_slice());
        assert!((p_count.raw_ratios()[0] - 0.2).abs() < 1e-15);
        assert_eq!(p_count.raw_ratios()[2], 0.0);

        let p_amount = ExperiencePanel::new(
            &accounts,
            &periods,
            &exposure,
            &counts,
            ExperienceInput::Amount,
            &is_train,
            ExperiencePanelOptions::new().max_lags(3),
        )
        .unwrap();
        assert_eq!(p_amount.input(), ExperienceInput::Amount);
        assert_eq!(p_amount.counts(), None);

        let p_ratio = ExperiencePanel::new(
            &accounts,
            &periods,
            &exposure,
            &ratios,
            ExperienceInput::Ratio,
            &is_train,
            ExperiencePanelOptions::new().max_lags(3),
        )
        .unwrap();
        assert_eq!(p_ratio.input(), ExperienceInput::Ratio);
        assert_eq!(p_ratio.counts(), None);
        assert!((p_ratio.raw_losses()[1] - 6.0).abs() < 1e-15);

        // Fractional count is rejected for Count input.
        let err = ExperiencePanel::new(
            &accounts,
            &periods,
            &exposure,
            &[1.5, 2.0, 0.0, 1.0],
            ExperienceInput::Count,
            &is_train,
            ExperiencePanelOptions::new(),
        );
        assert!(err.is_err());
    }

    #[test]
    fn zero_exposure_and_zero_lookback_branch_without_log_zero() {
        // Account A has period 2000 with exposure=0, loss=0, and period 2001 with exposure=50, loss=25.
        // Account B has periods 2000 (E=100, loss=60) and 2001 (E=100, loss=70).
        let accounts = s(&["A", "A", "B", "B"]);
        let periods = [2000, 2001, 2000, 2001];
        let exposure = [0.0, 50.0, 100.0, 100.0];
        let amounts = [0.0, 25.0, 60.0, 70.0];
        let is_train = [false, true, false, true];

        let panel = ExperiencePanel::new(
            &accounts,
            &periods,
            &exposure,
            &amounts,
            ExperienceInput::Amount,
            &is_train,
            ExperiencePanelOptions::new().max_lags(3),
        )
        .unwrap();

        // Row 0 (A, 2000): exposure = 0 -> ratio NaN, log_exposure_std NaN, lookback = 0 -> log_lookback_exposure_std NaN.
        assert!(panel.raw_ratios()[0].is_nan());
        assert!(panel.log_exposure_std()[0].is_nan());
        assert_eq!(panel.lookback_exposure()[0], 0.0);
        assert!(panel.log_lookback_exposure_std()[0].is_nan());

        // Row 1 (A, 2001): lag 1 (2000) was present with exposure = 0 -> lookback_exposure = 0, lag_count = 0, past_average = NaN.
        assert!(panel.lag_present(1)[0]);
        assert_eq!(panel.lag_exposures(1)[0], 0.0);
        assert_eq!(panel.lookback_exposure()[1], 0.0);
        assert_eq!(panel.lag_count()[1], 0);
        assert!(panel.past_average()[1].is_nan());
        assert!(panel.log_lookback_exposure_std()[1].is_nan());

        // Positive loss with zero exposure must fail for Amount and Count.
        assert!(
            ExperiencePanel::new(
                &accounts,
                &periods,
                &exposure,
                &[1.0, 25.0, 60.0, 70.0],
                ExperienceInput::Amount,
                &is_train,
                ExperiencePanelOptions::new(),
            )
            .is_err()
        );
    }

    #[test]
    fn standardization_is_training_only_and_scores_unseen_accounts() {
        let accounts = s(&["A", "A", "A", "B", "B", "B"]);
        let periods = [2000, 2001, 2002, 2000, 2001, 2002];
        let exposure = [100.0, 100.0, 10_000.0, 400.0, 400.0, 50_000.0];
        let ratios = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0];
        let is_train = [false, true, false, false, true, false];

        let panel = ExperiencePanel::new(
            &accounts,
            &periods,
            &exposure,
            &ratios,
            ExperienceInput::Ratio,
            &is_train,
            ExperiencePanelOptions::new().max_lags(2),
        )
        .unwrap();

        // Only rows 1 (E=100) and 4 (E=400) are training rows!
        let std = panel.standardization();
        let expected_mean = (100f64.ln() + 400f64.ln()) / 2.0;
        let expected_sd = ((100f64.ln() - expected_mean).powi(2) * 2.0).sqrt();
        assert!((std.log_exposure.mean - expected_mean).abs() < 1e-12);
        assert!((std.log_exposure.sd - expected_sd).abs() < 1e-12);
        assert!((std.exposure_mean - 250.0).abs() < 1e-12);
        // Huge 2002 test exposures did NOT leak into training stats.
        assert_eq!(std.account_mean_exposures["A"], 100.0);
        assert_eq!(std.account_mean_exposures["B"], 400.0);

        // Score an unseen account C using the frozen training standardization.
        let new_panel = ExperiencePanel::from_standardization(
            &s(&["C", "C"]),
            &[2001, 2002],
            &[200.0, 200.0],
            &[0.55, 0.65],
            ExperienceInput::Ratio,
            ExperiencePanelOptions::new().max_lags(2),
            std.clone(),
            None,
        )
        .unwrap();
        assert_eq!(new_panel.is_train(), &[false, false]);
        assert!((new_panel.account_mean_exposure()[1] - 200.0).abs() < 1e-12);
        assert!(
            (new_panel.log_exposure_std()[1] - std.log_exposure.standardize(200f64.ln())).abs()
                < 1e-12
        );
        assert_eq!(new_panel.lag_count()[1], 1);
    }

    #[test]
    fn calendar_normalization_training_only_and_retrospective_modes() {
        let accounts = s(&["A", "A", "B", "B"]);
        let periods = [2000, 2001, 2000, 2001];
        let exposure = [100.0, 100.0, 300.0, 300.0];
        // Period 2000: losses 50 + 300 = 350, expo = 400 -> mu_2000 = 0.875.
        // Period 2001: losses 100 + 150 = 250, expo = 400 -> mu_2001 = 0.625.
        let ratios = [0.5, 1.0, 1.0, 0.5];
        let is_train = [false, true, false, true];

        // Retrospective mode reproduces Morris (2026) Option B across all periods.
        let retro = ExperiencePanel::new(
            &accounts,
            &periods,
            &exposure,
            &ratios,
            ExperienceInput::Ratio,
            &is_train,
            ExperiencePanelOptions::new()
                .max_lags(2)
                .calendar_normalization(CalendarNormalization::Retrospective),
        )
        .unwrap();

        assert_eq!(
            retro.calendar_normalization(),
            CalendarNormalization::Retrospective
        );
        assert!((retro.period_means()[&2000] - 0.875).abs() < 1e-15);
        assert!((retro.period_means()[&2001] - 0.625).abs() < 1e-15);
        assert!((retro.response()[1] - 1.0 / 0.625).abs() < 1e-15);
        assert!((retro.lag_responses(1)[0] - 0.5 / 0.875).abs() < 1e-15);
        assert!((retro.past_average()[1] - 0.5 / 0.875).abs() < 1e-15);
        assert!((retro.past_raw_average()[1] - 0.5).abs() < 1e-15);

        // TrainingOnly refuses non-training periods without explicit period_means.
        assert!(
            ExperiencePanel::new(
                &accounts,
                &periods,
                &exposure,
                &ratios,
                ExperienceInput::Ratio,
                &is_train,
                ExperiencePanelOptions::new()
                    .max_lags(2)
                    .calendar_normalization(CalendarNormalization::TrainingOnly),
            )
            .is_err()
        );

        // Mixed-mask year: 0.2 training, 0.8 held-out -> fitted mu = 0.2 (training only!).
        // Changing held-out 0.8 to 8.0 leaves training mean and training response invariant.
        let mix_accts = s(&["T1", "H1"]);
        let mix_periods = [2020, 2020];
        let mix_expo = [100.0, 100.0];
        let mix_train = [true, false];
        let p_a = ExperiencePanel::new(
            &mix_accts,
            &mix_periods,
            &mix_expo,
            &[0.2, 0.8],
            ExperienceInput::Ratio,
            &mix_train,
            ExperiencePanelOptions::new()
                .max_lags(2)
                .calendar_normalization(CalendarNormalization::TrainingOnly),
        )
        .unwrap();
        let p_b = ExperiencePanel::new(
            &mix_accts,
            &mix_periods,
            &mix_expo,
            &[0.2, 8.0],
            ExperienceInput::Ratio,
            &mix_train,
            ExperiencePanelOptions::new()
                .max_lags(2)
                .calendar_normalization(CalendarNormalization::TrainingOnly),
        )
        .unwrap();
        assert!((p_a.period_means()[&2020] - 0.2).abs() < 1e-15);
        assert!((p_b.period_means()[&2020] - 0.2).abs() < 1e-15);
        assert!((p_a.response()[0] - 1.0).abs() < 1e-15);
        assert!((p_b.response()[0] - 1.0).abs() < 1e-15);
        assert!((p_a.response()[1] - 4.0).abs() < 1e-15);
        assert!((p_b.response()[1] - 40.0).abs() < 1e-15);

        // Known year with fitted mean 0.5: single vs batched scoring reuse 0.5 by default.
        let known = ExperiencePanel::new(
            &s(&["T1", "T2"]),
            &[2020, 2020],
            &[100.0, 100.0],
            &[0.4, 0.6],
            ExperienceInput::Ratio,
            &[true, true],
            ExperiencePanelOptions::new()
                .max_lags(2)
                .calendar_normalization(CalendarNormalization::TrainingOnly),
        )
        .unwrap();
        assert!((known.standardization().period_means[&2020] - 0.5).abs() < 1e-15);

        let s1 = ExperiencePanel::from_standardization(
            &s(&["Z1"]),
            &[2020],
            &[50.0],
            &[0.2],
            ExperienceInput::Ratio,
            known.options(),
            known.standardization().clone(),
            None,
        )
        .unwrap();
        let s2 = ExperiencePanel::from_standardization(
            &s(&["Z2"]),
            &[2020],
            &[50.0],
            &[0.8],
            ExperienceInput::Ratio,
            known.options(),
            known.standardization().clone(),
            None,
        )
        .unwrap();
        let batch = ExperiencePanel::from_standardization(
            &s(&["Z1", "Z2"]),
            &[2020, 2020],
            &[50.0, 50.0],
            &[0.2, 0.8],
            ExperienceInput::Ratio,
            known.options(),
            known.standardization().clone(),
            None,
        )
        .unwrap();
        assert!((s1.response()[0] - 0.4).abs() < 1e-15);
        assert!((s2.response()[0] - 1.6).abs() < 1e-15);
        assert!((batch.response()[0] - 0.4).abs() < 1e-15);
        assert!((batch.response()[1] - 1.6).abs() < 1e-15);

        // Future period without explicit period_means must fail (never uses new outcomes).
        assert!(
            ExperiencePanel::from_standardization(
                &s(&["Z1"]),
                &[2021],
                &[50.0],
                &[0.6],
                ExperienceInput::Ratio,
                known.options(),
                known.standardization().clone(),
                None,
            )
            .is_err()
        );
        // Supplying explicit period_means for 2021 reuses stored 2020 and applies explicit 2021.
        let mut explicit = BTreeMap::new();
        explicit.insert(2021, 0.75);
        let fut = ExperiencePanel::from_standardization(
            &s(&["Z1", "Z1"]),
            &[2020, 2021],
            &[50.0, 50.0],
            &[0.2, 0.6],
            ExperienceInput::Ratio,
            known.options(),
            known.standardization().clone(),
            Some(&explicit),
        )
        .unwrap();
        assert!((fut.response()[0] - 0.4).abs() < 1e-15);
        assert!((fut.response()[1] - 0.8).abs() < 1e-15);
        assert!((fut.lag_responses(1)[0] - 0.4).abs() < 1e-15);

        // Explicit period_means override covers a zero observed training mean (periods [1,2], rates [0,1]).
        let mut ov = BTreeMap::new();
        ov.insert(1, 0.5);
        let zero_train = ExperiencePanel::new_with_period_means(
            &s(&["A", "A"]),
            &[1, 2],
            &[10.0, 10.0],
            &[0.0, 1.0],
            ExperienceInput::Ratio,
            &[true, true],
            ExperiencePanelOptions::new()
                .max_lags(2)
                .calendar_normalization(CalendarNormalization::TrainingOnly),
            Some(&ov),
        )
        .unwrap();
        assert!((zero_train.period_means()[&1] - 0.5).abs() < 1e-15);
        assert!((zero_train.period_means()[&2] - 1.0).abs() < 1e-15);
        assert_eq!(zero_train.response()[0], 0.0);
        assert!((zero_train.response()[1] - 1.0).abs() < 1e-15);
        assert_eq!(zero_train.lag_responses(1)[0], 0.0);

        // Scoring new rows against that panel reuses {1: 0.5, 2: 1.0} for responses and lag history.
        let scored_ov = ExperiencePanel::from_standardization(
            &s(&["Z", "Z"]),
            &[1, 2],
            &[10.0, 10.0],
            &[0.25, 0.5],
            ExperienceInput::Ratio,
            zero_train.options(),
            zero_train.standardization().clone(),
            None,
        )
        .unwrap();
        assert!((scored_ov.response()[0] - 0.5).abs() < 1e-15);
        assert!((scored_ov.response()[1] - 0.5).abs() < 1e-15);
        assert!((scored_ov.lag_responses(1)[0] - 0.5).abs() < 1e-15);
        assert!((scored_ov.past_average()[1] - 0.5).abs() < 1e-15);

        // Without the override, the zero observed training mean fails clearly.
        assert!(
            ExperiencePanel::new(
                &s(&["A", "A"]),
                &[1, 2],
                &[10.0, 10.0],
                &[0.0, 1.0],
                ExperienceInput::Ratio,
                &[true, true],
                ExperiencePanelOptions::new()
                    .max_lags(2)
                    .calendar_normalization(CalendarNormalization::TrainingOnly),
            )
            .is_err()
        );

        // Invalid explicit overrides (0, negative, NaN) are strictly rejected.
        for bad in [0.0, -0.5, f64::NAN, f64::INFINITY] {
            let mut bad_map = BTreeMap::new();
            bad_map.insert(1, bad);
            assert!(
                ExperiencePanel::new_with_period_means(
                    &s(&["A", "A"]),
                    &[1, 2],
                    &[10.0, 10.0],
                    &[0.0, 1.0],
                    ExperienceInput::Ratio,
                    &[true, true],
                    ExperiencePanelOptions::new()
                        .max_lags(2)
                        .calendar_normalization(CalendarNormalization::TrainingOnly),
                    Some(&bad_map),
                )
                .is_err()
            );
        }
    }

    #[test]
    fn unseen_account_fallback_is_as_of_each_period_without_future_leakage() {
        let train = ExperiencePanel::new(
            &s(&["A", "B", "C"]),
            &[1, 1, 1],
            &[1.0, 10.0, 100.0],
            &[0.5, 0.6, 0.7],
            ExperienceInput::Ratio,
            &[true, true, true],
            ExperiencePanelOptions::new().max_lags(2),
        )
        .unwrap();
        let std = train.standardization().clone();

        // Single period 1 row for unseen Z (exposure 2 -> Small, mean 2).
        let z1 = ExperiencePanel::from_standardization(
            &s(&["Z"]),
            &[1],
            &[2.0],
            &[0.5],
            ExperienceInput::Ratio,
            train.options(),
            std.clone(),
            None,
        )
        .unwrap();
        assert_eq!(z1.account_mean_exposure()[0], 2.0);
        assert_eq!(z1.exposure_band_labels()[0], "Small");

        // Append period 2 with exposure 200: period 1 MUST stay Small (mean 2), period 2 is Large (mean 101).
        let z12 = ExperiencePanel::from_standardization(
            &s(&["Z", "Z"]),
            &[1, 2],
            &[2.0, 200.0],
            &[0.5, 0.6],
            ExperienceInput::Ratio,
            train.options(),
            std.clone(),
            None,
        )
        .unwrap();
        assert_eq!(z12.account_mean_exposure()[0], 2.0);
        assert_eq!(z12.exposure_band_labels()[0], "Small");
        assert!((z12.account_mean_exposure()[1] - 101.0).abs() < 1e-15);
        assert_eq!(z12.exposure_band_labels()[1], "Large");
        assert_eq!(
            z12.log_account_mean_exposure_std()[0],
            z1.log_account_mean_exposure_std()[0]
        );

        // Reordered rows produce identical per-period values.
        let z21 = ExperiencePanel::from_standardization(
            &s(&["Z", "Z"]),
            &[2, 1],
            &[200.0, 2.0],
            &[0.6, 0.5],
            ExperienceInput::Ratio,
            train.options(),
            std,
            None,
        )
        .unwrap();
        assert_eq!(z21.account_mean_exposure()[1], 2.0);
        assert_eq!(z21.exposure_band_labels()[1], "Small");
        assert!((z21.account_mean_exposure()[0] - 101.0).abs() < 1e-15);
        assert_eq!(z21.exposure_band_labels()[0], "Large");
    }

    #[test]
    fn constant_training_features_have_zero_sd_and_nan_standardization() {
        // Three training accounts all with exposure 6 -> ln(6) is constant -> sd == 0.0, z == NaN.
        let panel = ExperiencePanel::new(
            &s(&["A", "B", "C"]),
            &[2020, 2020, 2020],
            &[6.0, 6.0, 6.0],
            &[0.5, 0.6, 0.7],
            ExperienceInput::Ratio,
            &[true, true, true],
            ExperiencePanelOptions::new().max_lags(2),
        )
        .unwrap();

        let std = panel.standardization();
        assert_eq!(std.log_exposure.sd, 0.0);
        assert_eq!(std.log_exposure.mean, 6.0_f64.ln());
        assert_eq!(std.log_account_mean_exposure.sd, 0.0);
        assert_eq!(std.period.sd, 0.0);
        assert!(panel.log_exposure_std().iter().all(|v| v.is_nan()));
        assert!(
            panel
                .log_account_mean_exposure_std()
                .iter()
                .all(|v| v.is_nan())
        );
        assert!(panel.period_std().iter().all(|v| v.is_nan()));

        // Scoring exposure 12 against constant training feature must also yield NaN (not ~2.5e15).
        let scored = ExperiencePanel::from_standardization(
            &s(&["Z"]),
            &[2021],
            &[12.0],
            &[0.5],
            ExperienceInput::Ratio,
            panel.options(),
            std.clone(),
            None,
        )
        .unwrap();
        assert!(scored.log_exposure_std()[0].is_nan());
        assert!(scored.log_account_mean_exposure_std()[0].is_nan());
        assert!(scored.period_std()[0].is_nan());

        // Meaningful small differences are retained accurately.
        let eps = 1e-8;
        let varying = ExperiencePanel::new(
            &s(&["A", "B", "C"]),
            &[2020, 2020, 2020],
            &[6.0, 6.0 + eps, 6.0 + 2.0 * eps],
            &[0.5, 0.6, 0.7],
            ExperienceInput::Ratio,
            &[true, true, true],
            ExperiencePanelOptions::new().max_lags(2),
        )
        .unwrap();
        assert!(varying.standardization().log_exposure.sd > 0.0);
        assert!((varying.log_exposure_std()[0] + 1.0).abs() < 1e-6);
        assert!(varying.log_exposure_std()[1].abs() < 1e-6);
        assert!((varying.log_exposure_std()[2] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn constant_predictor_and_constant_actual_degeneracy_in_calibration_and_gini() {
        // Constant predictor 0.1 (where 0.1+0.1+0.1 != 0.3 in binary float) -> NaN slope/intercept/R^2.
        let cal =
            calibration_slope(&[1.0, 2.0, 4.0], &[0.1, 0.1, 0.1], &[1.0, 1.0, 1.0], None).unwrap();
        assert!(cal.overall.slope.is_nan());
        assert!(cal.overall.intercept.is_nan());
        assert!(cal.overall.r_squared.is_nan());

        // Zero-weight row with a different predictor must not fabricate variance.
        let cal_zw = calibration_slope(
            &[1.0, 2.0, 4.0, 9.0],
            &[0.1, 0.1, 0.1, 9.0],
            &[1.0, 1.0, 1.0, 0.0],
            None,
        )
        .unwrap();
        assert!(cal_zw.overall.slope.is_nan());
        assert!(cal_zw.overall.intercept.is_nan());
        assert!(cal_zw.overall.r_squared.is_nan());

        // Genuinely varying nearby predictions retain exact slope and R^2.
        let h = 2.0_f64.powi(-30);
        let cal_near_exact = calibration_slope(
            &[2.0, 2.0 + 3.0 * h, 2.0 + 6.0 * h],
            &[0.125, 0.125 + h, 0.125 + 2.0 * h],
            &[1.0, 2.0, 3.0],
            None,
        )
        .unwrap();
        assert!((cal_near_exact.overall.slope - 3.0).abs() < 1e-14);
        assert!((cal_near_exact.overall.r_squared - 1.0).abs() < 1e-14);

        let cal_near_dec = calibration_slope(
            &[2.0, 2.0 + 3e-9, 2.0 + 6e-9],
            &[0.1, 0.1 + 1e-9, 0.1 + 2e-9],
            &[1.0, 2.0, 3.0],
            None,
        )
        .unwrap();
        assert!((cal_near_dec.overall.slope - 3.0).abs() < 1e-6);
        assert!((cal_near_dec.overall.r_squared - 1.0).abs() < 1e-12);

        // Constant actual [0.1]*3 with varying predictor -> slope 0.0, intercept 0.1, R^2 NaN.
        let cal_const_y =
            calibration_slope(&[0.1, 0.1, 0.1], &[1.0, 2.0, 4.0], &[1.0, 1.0, 1.0], None).unwrap();
        assert_eq!(cal_const_y.overall.slope, 0.0);
        assert_eq!(cal_const_y.overall.intercept, 0.1);
        assert!(cal_const_y.overall.r_squared.is_nan());

        // Bootstrap with constant predictor -> 0 valid slope draws, NaN interval; wMSE valid.
        let sc_const_p = score_predictions(
            &["A", "B", "C"],
            &[1.0, 2.0, 4.0],
            &[0.1, 0.1, 0.1],
            &[1.0, 1.0, 1.0],
            None,
            None,
            100,
            0.90,
            42,
        )
        .unwrap();
        assert!(sc_const_p.overall.calibration_slope.estimate.is_nan());
        assert_eq!(sc_const_p.overall.calibration_slope.valid_draws, 0);
        assert!(sc_const_p.overall.calibration_slope.lower.is_nan());
        assert!(sc_const_p.overall.calibration_slope.upper.is_nan());
        assert_eq!(sc_const_p.overall.wmse.valid_draws, 100);
        assert_eq!(sc_const_p.overall.normalized_gini.estimate, 0.0);

        // Constant actual [0.7]*3 with weights [10,3,20] and predictions [1,2,3]:
        // normalized Gini MUST be NaN with 0 valid bootstrap draws regardless of row order!
        let sc_g1 = score_predictions(
            &["A", "A", "B"],
            &[0.7, 0.7, 0.7],
            &[1.0, 2.0, 3.0],
            &[10.0, 3.0, 20.0],
            None,
            None,
            200,
            0.90,
            48,
        )
        .unwrap();
        let sc_g2 = score_predictions(
            &["A", "A", "B"],
            &[0.7, 0.7, 0.7],
            &[2.0, 1.0, 3.0],
            &[3.0, 10.0, 20.0],
            None,
            None,
            200,
            0.90,
            48,
        )
        .unwrap();
        for sc in [&sc_g1, &sc_g2] {
            assert!(sc.overall.normalized_gini.estimate.is_nan());
            assert_eq!(sc.overall.normalized_gini.valid_draws, 0);
            assert!(sc.overall.normalized_gini.lower.is_nan());
            assert!(sc.overall.normalized_gini.upper.is_nan());
            assert_eq!(sc.overall.wmse.valid_draws, 200);
            assert_eq!(sc.overall.log_wmse.valid_draws, 200);
            assert_eq!(sc.overall.calibration_slope.estimate, 0.0);
        }

        // Genuine small variation in actual rates preserves normalized Gini = 1.0 accurately.
        let sc_tiny = score_predictions(
            &["A", "B", "C"],
            &[0.7, 0.7 + 1e-12, 0.7 + 2e-12],
            &[1.0, 2.0, 3.0],
            &[10.0, 3.0, 20.0],
            None,
            None,
            0,
            0.90,
            0,
        )
        .unwrap();
        assert!((sc_tiny.overall.normalized_gini.estimate - 1.0).abs() < 1e-12);
    }

    #[test]
    fn normalized_gini_matches_exact_weighted_pairwise_oracle_under_extreme_weights() {
        // Independent O(m^2) exact weighted concordance oracle (ties contribute 0):
        //   sum_{i < j} w_i w_j sign(p_j - p_i) (a_j - a_i) / sum_{i < j} w_i w_j |a_j - a_i|
        fn pairwise_oracle(actual: &[f64], pred: &[f64], w: &[f64]) -> f64 {
            let max_w = w.iter().copied().fold(0.0_f64, f64::max);
            let mut num = 0.0;
            let mut den = 0.0;
            for i in 0..actual.len() {
                for j in (i + 1)..actual.len() {
                    let wij = (w[i] / max_w) * (w[j] / max_w);
                    let da = actual[j] - actual[i];
                    den += wij * da.abs();
                    let s = if pred[j] > pred[i] {
                        1.0
                    } else if pred[j] < pred[i] {
                        -1.0
                    } else {
                        0.0
                    };
                    num += wij * s * da;
                }
            }
            num / den
        }

        type GiniCase = (&'static str, &'static [f64], &'static [f64], &'static [f64]);
        // Exact reproducer: reversed ordering under 1e16 weight ratio must be -1.0.
        let cases: &[GiniCase] = &[
            (
                "reversed_1e16",
                &[1.0, 2.0, 3.0],
                &[3.0, 2.0, 1.0],
                &[1.0, 1.0, 1e16],
            ),
            (
                "perfect_1e16",
                &[1.0, 2.0, 3.0],
                &[1.0, 2.0, 3.0],
                &[1.0, 1.0, 1e16],
            ),
            (
                "reversed_mid_huge",
                &[1.0, 2.0, 3.0, 4.0],
                &[4.0, 3.0, 2.0, 1.0],
                &[1.0, 1e16, 1.0, 1.0],
            ),
            (
                "two_huge_close_rates",
                &[1.0, 2.0, 2.0 + 1e-12],
                &[3.0, 2.0, 1.0],
                &[1.0, 1e16, 1e16],
            ),
            (
                "tied_predictions",
                &[0.2, 0.5, 0.9, 1.4, 2.0],
                &[1.0, 1.0, 2.0, 2.0, 3.0],
                &[10.0, 1e8, 3.0, 50.0, 1e8],
            ),
            (
                "tied_actuals_partial",
                &[0.4, 0.4, 0.8, 1.2, 0.8, 1.5],
                &[0.5, 0.9, 0.7, 1.1, 1.1, 0.3],
                &[1e-3, 10.0, 1e5, 2.5, 40.0, 1e5],
            ),
        ];

        for &(name, act, pred, expo) in cases {
            let expected = pairwise_oracle(act, pred, expo);
            let accts: Vec<&str> = (0..act.len()).map(|_| "A").collect();
            let got = score_predictions(&accts, act, pred, expo, None, None, 0, 0.90, 0)
                .unwrap()
                .overall
                .normalized_gini
                .estimate;
            assert!(
                (got - expected).abs() < 1e-12,
                "case {name}: got {got}, expected {expected}"
            );
            // Reversing input row order must give the exact same value.
            let act_rev: Vec<f64> = act.iter().rev().copied().collect();
            let pred_rev: Vec<f64> = pred.iter().rev().copied().collect();
            let expo_rev: Vec<f64> = expo.iter().rev().copied().collect();
            let got_rev = score_predictions(
                &accts, &act_rev, &pred_rev, &expo_rev, None, None, 0, 0.90, 0,
            )
            .unwrap()
            .overall
            .normalized_gini
            .estimate;
            assert!(
                (got_rev - expected).abs() < 1e-12,
                "case {name} reversed: got {got_rev}, expected {expected}"
            );
        }

        // Large-sample O(m log m) check (m = 4,000, unequal weights).
        let m = 4_000usize;
        let act_big: Vec<f64> = (0..m).map(|i| 0.1 + 0.001 * i as f64).collect();
        let pred_rev: Vec<f64> = (0..m).map(|i| (m - i) as f64).collect();
        let expo_big: Vec<f64> = (0..m)
            .map(|i| {
                if i == m - 1 {
                    1e12
                } else {
                    1.0 + (i % 7) as f64
                }
            })
            .collect();
        let accts_big: Vec<&str> = (0..m).map(|_| "A").collect();
        let g_big = score_predictions(
            &accts_big, &act_big, &pred_rev, &expo_big, None, None, 0, 0.90, 0,
        )
        .unwrap()
        .overall
        .normalized_gini
        .estimate;
        assert!((g_big + 1.0).abs() < 1e-12, "large reversed got {g_big}");
    }

    #[test]
    fn scoring_metrics_and_bootstrap_are_exact_and_reproducible() {
        let accounts = ["A", "A", "B", "B", "C", "C"];
        let actual = [0.4, 0.5, 0.8, 0.9, 1.2, 1.4];
        let predicted = [0.45, 0.55, 0.75, 0.85, 1.15, 1.35];
        let reference = [0.85; 6];
        let exposure = [10.0, 10.0, 20.0, 20.0, 30.0, 30.0];
        let bands = ["Small", "Small", "Mid", "Mid", "Large", "Large"];

        // Constant error of ±0.05 -> wMSE = 0.0025 exactly.
        let m = weighted_mse(&actual, &predicted, &exposure, MseScale::Ratio).unwrap();
        assert!((m - 0.0025).abs() < 1e-15);

        let lm = weighted_mse(&actual, &predicted, &exposure, MseScale::Log).unwrap();
        let expected_lm: f64 = actual
            .iter()
            .zip(&predicted)
            .zip(&exposure)
            .map(|((&a, &p), &w)| w * (p.ln() - a.ln()).powi(2))
            .sum::<f64>()
            / exposure.iter().sum::<f64>();
        assert!((lm - expected_lm).abs() < 1e-15);

        // Log-scale rejects non-positive ratios.
        assert!(weighted_mse(&[0.0, 0.5], &[0.5, 0.5], &[1.0, 1.0], MseScale::Log).is_err());

        let cal = calibration_slope(&actual, &predicted, &exposure, Some(&bands)).unwrap();
        assert_eq!(cal.by_band.len(), 3);
        assert!((cal.by_band[0].slope - 1.0).abs() < 1e-12);

        let s1 = score_predictions(
            &accounts,
            &actual,
            &predicted,
            &exposure,
            Some(&bands),
            Some(&reference),
            200,
            0.90,
            42,
        )
        .unwrap();
        let s2 = score_predictions(
            &accounts,
            &actual,
            &predicted,
            &exposure,
            Some(&bands),
            Some(&reference),
            200,
            0.90,
            42,
        )
        .unwrap();
        assert_eq!(s1, s2);
        assert_eq!(s1.n_accounts, 3);
        assert!((s1.overall.wmse.estimate - 0.0025).abs() < 1e-15);
        assert!(s1.overall.wmse.lower <= s1.overall.wmse.upper);
        assert!(s1.overall.wmse_change_vs_reference.unwrap().estimate < 0.0);
    }

    #[test]
    fn signal_check_recovers_exact_linear_relationship() {
        // y_t = 0.2 + 0.8 * past_avg for every account/period.
        let accounts = s(&["A", "A", "B", "B", "C", "C"]);
        let periods = [2000, 2001, 2000, 2001, 2000, 2001];
        let exposure = [100.0, 100.0, 500.0, 500.0, 2000.0, 2000.0];
        let ratios = [
            0.5,
            0.2 + 0.8 * 0.5,
            1.0,
            0.2 + 0.8 * 1.0,
            1.5,
            0.2 + 0.8 * 1.5,
        ];
        let is_train = [false, true, false, true, false, true];

        let panel = ExperiencePanel::new(
            &accounts,
            &periods,
            &exposure,
            &ratios,
            ExperienceInput::Ratio,
            &is_train,
            ExperiencePanelOptions::new().max_lags(3).exposure_bands(1),
        )
        .unwrap();

        let sig = signal_check(&panel, true).unwrap();
        assert!((sig.overall.slope - 0.8).abs() < 1e-12);
        assert!((sig.overall.intercept - 0.2).abs() < 1e-12);
        assert!((sig.overall.r_squared - 1.0).abs() < 1e-12);
        assert_eq!(sig.overall.n_obs, 3);
    }

    #[test]
    fn identical_lag_rates_preserve_exact_past_average_and_nan_signal_check() {
        // Reproducer: 3 accounts with a single lag rate 0.1, lag exposures [1, 3, 1],
        // current exposures [1, 1, 1], outcomes [1, 2, 4].
        // Previously `(3 * 0.1) / 3 = 0.10000000000000002`, yielding fake slope -3.6e16.
        let accounts = s(&["A", "A", "B", "B", "C", "C"]);
        let periods = [1, 2, 1, 2, 1, 2];
        let exposure = [1.0, 1.0, 3.0, 1.0, 1.0, 1.0];
        let ratios = [0.1, 1.0, 0.1, 2.0, 0.1, 4.0];
        let is_train = [false, true, false, true, false, true];

        let panel = ExperiencePanel::new(
            &accounts,
            &periods,
            &exposure,
            &ratios,
            ExperienceInput::Ratio,
            &is_train,
            ExperiencePanelOptions::new().max_lags(3).exposure_bands(1),
        )
        .unwrap();

        // Single positive-weight lag preserves 0.1 bit-for-bit across all 3 accounts.
        assert_eq!(panel.past_average()[1], 0.1);
        assert_eq!(panel.past_average()[3], 0.1);
        assert_eq!(panel.past_average()[5], 0.1);
        assert_eq!(panel.past_raw_average()[3], 0.1);
        let ewma = panel.ewma_experience(0.7).unwrap();
        assert_eq!(ewma[1], 0.1);
        assert_eq!(ewma[3], 0.1);
        assert_eq!(ewma[5], 0.1);

        let sig = signal_check(&panel, true).unwrap();
        assert!(sig.overall.slope.is_nan());
        assert!(sig.overall.intercept.is_nan());
        assert!(sig.overall.r_squared.is_nan());

        // Multiple identical lags + zero-weight lag + absent history: still exact 0.1 / NaN.
        let m_accts = s(&["A", "A", "A", "A", "B", "B", "B", "B", "C"]);
        let m_periods = [1, 2, 3, 4, 1, 2, 3, 4, 4];
        let m_expo = [1.0, 3.0, 0.0, 1.0, 2.0, 5.0, 7.0, 1.0, 1.0];
        let m_ratios = [0.1, 0.1, 9.0, 1.0, 0.1, 0.1, 0.1, 3.0, 2.0];
        let m_train = [false, false, false, true, false, false, false, true, true];
        let m_panel = ExperiencePanel::new(
            &m_accts,
            &m_periods,
            &m_expo,
            &m_ratios,
            ExperienceInput::Ratio,
            &m_train,
            ExperiencePanelOptions::new().max_lags(4).exposure_bands(1),
        )
        .unwrap();
        assert_eq!(m_panel.past_average()[3], 0.1);
        assert_eq!(m_panel.past_average()[7], 0.1);
        assert!(m_panel.past_average()[8].is_nan()); // absent history
        assert_eq!(m_panel.ewma_experience(0.5).unwrap()[3], 0.1);
        assert_eq!(m_panel.ewma_experience(0.5).unwrap()[7], 0.1);
        let m_sig = signal_check(&m_panel, true).unwrap();
        assert!(m_sig.overall.slope.is_nan());
        assert!(m_sig.overall.r_squared.is_nan());

        // Genuinely varying nearby lag rates still produce exact signal_check slope & R^2.
        let h = 2.0_f64.powi(-28);
        let v_panel = ExperiencePanel::new(
            &accounts,
            &periods,
            &exposure,
            &[
                0.125,
                1.0,
                0.125 + h,
                1.0 + 2.0 * h,
                0.125 + 2.0 * h,
                1.0 + 4.0 * h,
            ],
            ExperienceInput::Ratio,
            &is_train,
            ExperiencePanelOptions::new().max_lags(3).exposure_bands(1),
        )
        .unwrap();
        let v_sig = signal_check(&v_panel, true).unwrap();
        assert!((v_sig.overall.slope - 2.0).abs() < 1e-12);
        assert!((v_sig.overall.r_squared - 1.0).abs() < 1e-12);
    }

    #[test]
    fn available_history_contract_for_training_and_score_new() {
        // 1. Including an earlier known non-training observation (period 2000, is_train = false)
        // makes it available as lag 1 for training period 2001 (and lag 2 for 2002).
        let train = ExperiencePanel::new(
            &s(&["A", "A", "A"]),
            &[2000, 2001, 2002],
            &[100.0, 100.0, 100.0],
            &[0.4, 0.6, 0.8],
            ExperienceInput::Ratio,
            &[false, true, true],
            ExperiencePanelOptions::new().max_lags(3),
        )
        .unwrap();
        assert_eq!(train.lag_present(1), &[true, false, false]);
        assert!((train.lag_ratios(1)[0] - 0.4).abs() < 1e-15);
        assert_eq!(train.lag_present(2), &[true, true, false]);
        assert!((train.lag_ratios(2)[0] - 0.6).abs() < 1e-15);
        assert!((train.lag_ratios(2)[1] - 0.4).abs() < 1e-15);

        // 2. In from_standardization, lags are recomputed solely from caller-supplied rows
        // (including any prior training history supplied by the caller). Omitting withheld
        // period 2002 leaves lag 1 missing for 2003 without shifting older lag 2 (2001).
        let scored = ExperiencePanel::from_standardization(
            &s(&["A", "A"]),
            &[2001, 2003],
            &[100.0, 100.0],
            &[0.6, 0.9],
            ExperienceInput::Ratio,
            train.options(),
            train.standardization().clone(),
            None,
        )
        .unwrap();
        assert_eq!(scored.lag_present(1), &[false, true, false]);
        assert!(scored.lag_ratios(1)[0].is_nan());
        assert!((scored.lag_ratios(1)[1] - 0.6).abs() < 1e-15);
        assert!((scored.past_average()[1] - 0.6).abs() < 1e-15);
    }

    #[test]
    fn large_finite_lag_rates_do_not_overflow_weighted_averages() {
        // Reproducer: three historical ratios [0, 1e308, 1e308] with exposures [0.25, 0.25, 0.25].
        let accounts = s(&["A", "A", "A", "A"]);
        let periods = [1, 2, 3, 4];
        let exposure = [0.25, 0.25, 0.25, 0.25];
        let ratios = [0.0, 1e308, 1e308, 1.0];
        let is_train = [false, false, false, true];

        let panel = ExperiencePanel::new(
            &accounts,
            &periods,
            &exposure,
            &ratios,
            ExperienceInput::Ratio,
            &is_train,
            ExperiencePanelOptions::new().max_lags(3).exposure_bands(1),
        )
        .unwrap();

        let expected = 1e308_f64 * (2.0 / 3.0);
        let ewma1 = panel.ewma_experience(1.0).unwrap();
        for got in [
            panel.past_average()[3],
            panel.past_raw_average()[3],
            ewma1[3],
        ] {
            assert!(got.is_finite() && (0.0..=1e308).contains(&got), "got {got}");
            assert!(
                (got - expected).abs() / expected < 1e-15,
                "got {got}, expected {expected}"
            );
        }

        // Mixed/permuted unequal-weight control: [1e308, 0.0, 5e307] with exposures [0.3, 0.1, 0.6]
        // -> (0.3 * 1.0 + 0.6 * 0.5) / 1.0 * 1e308 = 0.6 * 1e308.
        let panel_u = ExperiencePanel::new(
            &s(&["A", "A", "A", "A"]),
            &[3, 1, 2, 4],
            &[0.6, 0.3, 0.1, 0.25],
            &[5e307, 1e308, 0.0, 1.0],
            ExperienceInput::Ratio,
            &[false, false, false, true],
            ExperiencePanelOptions::new().max_lags(3).exposure_bands(1),
        )
        .unwrap();
        let expected_u = 1e308_f64 * 0.6;
        let ewma1_u = panel_u.ewma_experience(1.0).unwrap();
        for got in [
            panel_u.past_average()[3],
            panel_u.past_raw_average()[3],
            ewma1_u[3],
        ] {
            assert!(got.is_finite() && (0.0..=1e308).contains(&got), "got {got}");
            assert!(
                (got - expected_u).abs() / expected_u < 1e-15,
                "got {got}, expected {expected_u}"
            );
        }

        // Underflow counterexample: ratios [2^-150, 2^-150, 2^1000] with exposures [2^500, 2^500, 2^-574].
        // Exact rational mean is (2^350 + 2^350 + 2^426) / (2^500 + 2^500 + 2^-574) -> 2^-75.
        let r_lo = 2.0_f64.powi(-150);
        let r_hi = 2.0_f64.powi(1000);
        let w_hi = 2.0_f64.powi(500);
        let w_lo = 2.0_f64.powi(-574);
        let expected_uf = 2.0_f64.powi(-75);
        for (p_ord, e_ord, r_ord) in [
            (
                [1, 2, 3, 4],
                [w_hi, w_hi, w_lo, 1.0],
                [r_lo, r_lo, r_hi, 1.0],
            ),
            (
                [3, 1, 2, 4],
                [w_lo, w_hi, w_hi, 1.0],
                [r_hi, r_lo, r_lo, 1.0],
            ),
        ] {
            let p_uf = ExperiencePanel::new(
                &s(&["A", "A", "A", "A"]),
                &p_ord,
                &e_ord,
                &r_ord,
                ExperienceInput::Ratio,
                &[false, false, false, true],
                ExperiencePanelOptions::new().max_lags(3).exposure_bands(1),
            )
            .unwrap();
            let ewma1_uf = p_uf.ewma_experience(1.0).unwrap();
            for got in [
                p_uf.past_average()[3],
                p_uf.past_raw_average()[3],
                ewma1_uf[3],
            ] {
                assert!(got.is_finite() && (r_lo..=r_hi).contains(&got), "got {got}");
                assert!(
                    (got - expected_uf).abs() / expected_uf < 1e-15,
                    "got {got}, expected {expected_uf}"
                );
            }
        }

        // Subnormal individual weight/rate contributions with representable final average:
        // ratios [0, 2^1000], exposures [2^500, 2^-1074] -> exact 2^-574.
        let p_sub = ExperiencePanel::new(
            &s(&["A", "A", "A"]),
            &[1, 2, 3],
            &[2.0_f64.powi(500), f64::from_bits(1), 1.0],
            &[0.0, 2.0_f64.powi(1000), 1.0],
            ExperienceInput::Ratio,
            &[false, false, true],
            ExperiencePanelOptions::new().max_lags(3).exposure_bands(1),
        )
        .unwrap();
        let expected_sub = 2.0_f64.powi(-574);
        assert!((p_sub.past_average()[2] - expected_sub).abs() / expected_sub < 1e-15);
        assert!(
            (p_sub.ewma_experience(1.0).unwrap()[2] - expected_sub).abs() / expected_sub < 1e-15
        );
    }
}

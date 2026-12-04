//! Models lane: logistic credibility experience panel, held-out scoring,
//! account-level bootstrap intervals and pre-modelling signal diagnostics
//! (`prospicio_glm::logistic_credibility`, issue #1233), exported under
//! `prospicio.credibility`.

use std::collections::{BTreeMap, HashMap};

use numpy::PyArray2;
use prospicio_glm::logistic_credibility::{
    BandCalibrationSlope, BandCoverage, BandScore, Blend, BootstrapInterval, CalendarNormalization,
    CalibrationReport, Complement, CredibilityComponents, CredibilityFeature, Dispersion,
    ExperienceInput, ExperiencePanel, ExperiencePanelOptions, FeatureDesign, FeatureScale,
    FitStart, HeldOutScore, LikelihoodFamily, LikelihoodRatioTest, LogisticCredibility,
    LogisticCredibilityBounds, LogisticCredibilityFit, LogisticCredibilityPriors, MseScale,
    NormalPrior, PanelStandardization, PredictiveCoverage, PredictiveIntervals, ProfileInterval,
    SignalBand, SignalCheck, calibration_slope as core_calibration_slope,
    score_predictions as core_score_predictions, signal_check as core_signal_check,
    weighted_mse as core_weighted_mse,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyString};

use crate::arrays::{Vector, view};
use crate::{to_py, unknown_name};

fn parse_input(name: &str) -> PyResult<ExperienceInput> {
    ExperienceInput::NAMES
        .iter()
        .find_map(|&(k, v)| (k == name).then_some(v))
        .ok_or_else(|| unknown_name("input", name, ExperienceInput::NAMES))
}

fn parse_calendar_normalization(obj: Option<&Bound<'_, PyAny>>) -> PyResult<CalendarNormalization> {
    let Some(val) = obj else {
        return Ok(CalendarNormalization::None);
    };
    if val.is_instance_of::<PyBool>() {
        return Ok(if val.extract::<bool>()? {
            CalendarNormalization::TrainingOnly
        } else {
            CalendarNormalization::None
        });
    }
    if val.is_instance_of::<PyString>() {
        let s: String = val.extract()?;
        return CalendarNormalization::NAMES
            .iter()
            .find_map(|&(k, v)| (k == s.as_str()).then_some(v))
            .ok_or_else(|| {
                unknown_name("calendar_normalization", &s, CalendarNormalization::NAMES)
            });
    }
    Err(PyValueError::new_err(
        "calendar_normalization must be a bool or one of \"none\", \"training_only\", \"retrospective\"",
    ))
}

fn parse_scale(name: &str) -> PyResult<MseScale> {
    MseScale::NAMES
        .iter()
        .find_map(|&(k, v)| (k == name).then_some(v))
        .ok_or_else(|| unknown_name("scale", name, MseScale::NAMES))
}

fn feature_scale_dict<'py>(py: Python<'py>, s: FeatureScale) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("mean", s.mean)?;
    d.set_item("sd", s.sd)?;
    Ok(d)
}

fn band_slope_dict<'py>(py: Python<'py>, b: &BandCalibrationSlope) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("band", &b.band)?;
    d.set_item("slope", b.slope)?;
    d.set_item("intercept", b.intercept)?;
    d.set_item("r_squared", b.r_squared)?;
    d.set_item("n_obs", b.n_obs)?;
    d.set_item("total_exposure", b.total_exposure)?;
    Ok(d)
}

fn calibration_report_dict<'py>(
    py: Python<'py>,
    r: CalibrationReport,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("overall", band_slope_dict(py, &r.overall)?)?;
    let bands: Vec<Bound<'py, PyDict>> = r
        .by_band
        .iter()
        .map(|b| band_slope_dict(py, b))
        .collect::<PyResult<_>>()?;
    d.set_item("by_band", bands)?;
    Ok(d)
}

fn bootstrap_interval_dict<'py>(
    py: Python<'py>,
    iv: BootstrapInterval,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("estimate", iv.estimate)?;
    d.set_item("lower", iv.lower)?;
    d.set_item("upper", iv.upper)?;
    d.set_item("valid_draws", iv.valid_draws)?;
    Ok(d)
}

fn band_score_dict<'py>(py: Python<'py>, b: &BandScore) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("band", &b.band)?;
    d.set_item("wmse", bootstrap_interval_dict(py, b.wmse)?)?;
    d.set_item("log_wmse", bootstrap_interval_dict(py, b.log_wmse)?)?;
    d.set_item(
        "normalized_gini",
        bootstrap_interval_dict(py, b.normalized_gini)?,
    )?;
    d.set_item(
        "calibration_slope",
        bootstrap_interval_dict(py, b.calibration_slope)?,
    )?;
    match b.wmse_change_vs_reference {
        Some(iv) => d.set_item("wmse_change_vs_reference", bootstrap_interval_dict(py, iv)?)?,
        None => d.set_item("wmse_change_vs_reference", py.None())?,
    }
    d.set_item("n_obs", b.n_obs)?;
    d.set_item("total_exposure", b.total_exposure)?;
    Ok(d)
}

fn held_out_score_dict<'py>(py: Python<'py>, s: HeldOutScore) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("overall", band_score_dict(py, &s.overall)?)?;
    let bands: Vec<Bound<'py, PyDict>> = s
        .by_band
        .iter()
        .map(|b| band_score_dict(py, b))
        .collect::<PyResult<_>>()?;
    d.set_item("by_band", bands)?;
    d.set_item("level", s.level)?;
    d.set_item("n_draws", s.n_draws)?;
    d.set_item("n_accounts", s.n_accounts)?;
    d.set_item("seed", s.seed)?;
    Ok(d)
}

fn signal_band_dict<'py>(py: Python<'py>, b: &SignalBand) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("band", &b.band)?;
    d.set_item("slope", b.slope)?;
    d.set_item("intercept", b.intercept)?;
    d.set_item("r_squared", b.r_squared)?;
    d.set_item("n_obs", b.n_obs)?;
    d.set_item("total_exposure", b.total_exposure)?;
    Ok(d)
}

fn signal_check_dict<'py>(py: Python<'py>, s: SignalCheck) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("overall", signal_band_dict(py, &s.overall)?)?;
    let bands: Vec<Bound<'py, PyDict>> = s
        .by_band
        .iter()
        .map(|b| signal_band_dict(py, b))
        .collect::<PyResult<_>>()?;
    d.set_item("by_band", bands)?;
    Ok(d)
}

/// Training-only standardisation constants, exposure-band boundaries and
/// per-account training mean exposures stored by :class:`ExperiencePanel`.
#[pyclass(
    name = "PanelStandardization",
    module = "prospicio.credibility",
    frozen
)]
pub(crate) struct PyPanelStandardization {
    pub(crate) inner: PanelStandardization,
}

#[pymethods]
impl PyPanelStandardization {
    /// ``{"mean": ..., "sd": ...}`` of ``log(exposure)`` on training rows.
    #[getter]
    fn log_exposure<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        feature_scale_dict(py, self.inner.log_exposure)
    }

    /// ``{"mean": ..., "sd": ...}`` of ``log(lookback_exposure)`` on training rows.
    #[getter]
    fn log_lookback_exposure<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        feature_scale_dict(py, self.inner.log_lookback_exposure)
    }

    /// ``{"mean": ..., "sd": ...}`` of effective lag count ``W_i`` on training rows.
    #[getter]
    fn lag_count<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        feature_scale_dict(py, self.inner.lag_count)
    }

    /// ``{"mean": ..., "sd": ...}`` of prior positive-exposure periods on training rows.
    #[getter]
    fn prior_periods<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        feature_scale_dict(py, self.inner.prior_periods)
    }

    /// ``{"mean": ..., "sd": ...}`` of rolling lag-ratio CV on training rows.
    #[getter]
    fn cv<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        feature_scale_dict(py, self.inner.cv)
    }

    /// ``{"mean": ..., "sd": ...}`` of period index on training rows.
    #[getter]
    fn period<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        feature_scale_dict(py, self.inner.period)
    }

    /// Mean exposure on training rows (for mean-1 case weights).
    #[getter]
    fn exposure_mean(&self) -> f64 {
        self.inner.exposure_mean
    }

    /// ``{"mean": ..., "sd": ...}`` of ``log(mean_train_exposure)`` across training accounts.
    #[getter]
    fn log_account_mean_exposure<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        feature_scale_dict(py, self.inner.log_account_mean_exposure)
    }

    /// Exposure-band quantile boundaries on unique training accounts' mean exposures.
    #[getter]
    fn exposure_band_breaks(&self) -> Vec<f64> {
        self.inner.exposure_band_breaks.clone()
    }

    /// Ordered exposure-band labels (e.g. ``["Small", "Mid", "Large"]``).
    #[getter]
    fn exposure_band_names(&self) -> Vec<String> {
        self.inner.exposure_band_names.clone()
    }

    /// Mapping of training account identifier to mean training exposure.
    #[getter]
    fn account_mean_exposures(&self) -> BTreeMap<String, f64> {
        self.inner.account_mean_exposures.clone()
    }

    /// Fitted calendar-period normalisers (empty when ``calendar_normalization`` is ``"none"``).
    #[getter]
    fn period_means(&self) -> BTreeMap<i64, f64> {
        self.inner.period_means.clone()
    }

    /// Exposure band label for an account mean exposure, or ``None``.
    fn exposure_band_name(&self, account_mean_exposure: f64) -> Option<String> {
        self.inner
            .exposure_band_name(account_mean_exposure)
            .map(str::to_string)
    }

    fn __repr__(&self) -> String {
        format!(
            "PanelStandardization(accounts={}, bands={:?}, exposure_mean={:.4})",
            self.inner.account_mean_exposures.len(),
            self.inner.exposure_band_names,
            self.inner.exposure_mean,
        )
    }
}

/// Account-period experience panel for logistic credibility with temporal decay
/// (Morris 2026).
///
/// Builds strictly time-aligned lookback lags ``t - 1 .. t - max_lags``, keeps
/// ratio, loss-amount and claim-count inputs distinct, distinguishes missing
/// periods from explicit zero-loss years, retains one-lag observations and
/// zero-exposure rows, and fits all standardisation constants and exposure-band
/// breaks on explicit training rows only.
///
/// Parameters
/// ----------
/// accounts : list of str
///     Account identifier per row.
/// periods : list of int
///     Integer period (e.g. accident year) per row.
/// exposure : array-like of float
///     Non-negative exposure per row.
/// values : array-like of float
///     Observed loss ratio, loss amount or claim count per row, interpreted
///     according to ``input``.
/// is_train : list of bool
///     Explicit training-row indicator controlling which rows enter training
///     standardisation, exposure bands and training-only period means. Lags
///     ``t - k`` read all earlier observations of the same account present in
///     the table (e.g. pre-training warmup years with ``is_train=False``); omit
///     concealed earlier outcomes from the training table if running a
///     nonchronological within-account holdout.
/// input : {"ratio", "amount", "count"}, default "ratio"
///     Semantic kind of ``values``.
/// max_lags : int, default 7
///     Maximum lookback lag ``W``.
/// calendar_normalization : bool or {"none", "training_only", "retrospective"}, default False
///     Calendar-period normalisation mode. ``False`` / ``"none"`` disables
///     normalisation; ``True`` / ``"training_only"`` fits period means strictly
///     from training rows and reuses them for known periods (requiring explicit
///     ``period_means`` for non-training or future periods); ``"retrospective"``
///     explicitly enables Morris (2026, Section 3.1) Option B across all rows
///     in the panel.
/// exposure_bands : int, default 3
///     Number of account-size exposure bands (default 3 = terciles).
/// period_means : dict of int to float, optional
///     Optional explicit period normalisers extending or overriding fitted
///     means when ``calendar_normalization`` is active.
///
/// Examples
/// --------
/// >>> from prospicio.credibility import ExperiencePanel
/// >>> panel = ExperiencePanel(
/// ...     ["A", "A", "B", "B"],
/// ...     [2020, 2021, 2020, 2021],
/// ...     [100.0, 120.0, 300.0, 320.0],
/// ...     [60.0, 72.0, 240.0, 256.0],
/// ...     [False, True, False, True],
/// ...     input="amount",
/// ...     max_lags=3,
/// ... )
/// >>> panel.n_rows
/// 4
#[pyclass(name = "ExperiencePanel", module = "prospicio.credibility", frozen)]
pub(crate) struct PyExperiencePanel {
    pub(crate) inner: ExperiencePanel,
}

#[pymethods]
impl PyExperiencePanel {
    #[new]
    #[pyo3(signature = (
        accounts,
        periods,
        exposure,
        values,
        is_train,
        input = "ratio",
        max_lags = 7,
        calendar_normalization = None,
        exposure_bands = 3,
        period_means = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        accounts: Vec<String>,
        periods: Vec<i64>,
        exposure: Vector<'_>,
        values: Vector<'_>,
        is_train: Vec<bool>,
        input: &str,
        max_lags: usize,
        calendar_normalization: Option<&Bound<'_, PyAny>>,
        exposure_bands: usize,
        period_means: Option<HashMap<i64, f64>>,
    ) -> PyResult<Self> {
        let kind = parse_input(input)?;
        let cal_mode = parse_calendar_normalization(calendar_normalization)?;
        let opts = ExperiencePanelOptions::new()
            .max_lags(max_lags)
            .calendar_normalization(cal_mode)
            .exposure_bands(exposure_bands);
        let pm: Option<BTreeMap<i64, f64>> = period_means.map(|m| m.into_iter().collect());
        let exposure = exposure.into_vec();
        let values = values.into_vec();
        let inner = ExperiencePanel::new_with_period_means(
            &accounts,
            &periods,
            &exposure,
            &values,
            kind,
            &is_train,
            opts,
            pm.as_ref(),
        )
        .map_err(to_py)?;
        Ok(Self { inner })
    }

    /// Number of rows in the panel.
    #[getter]
    fn n_rows(&self) -> usize {
        self.inner.n_rows()
    }

    /// Maximum lookback lag ``W``.
    #[getter]
    fn max_lags(&self) -> usize {
        self.inner.max_lags()
    }

    /// Input semantic kind (``"ratio"``, ``"amount"`` or ``"count"``).
    #[getter]
    fn input(&self) -> &'static str {
        self.inner.input().name()
    }

    /// Calendar-period normalisation mode (``"none"``, ``"training_only"`` or ``"retrospective"``).
    #[getter]
    fn calendar_normalization(&self) -> &'static str {
        self.inner.calendar_normalization().name()
    }

    /// Account identifiers, one per row.
    #[getter]
    fn accounts(&self) -> Vec<String> {
        self.inner.accounts().to_vec()
    }

    /// Integer periods, one per row.
    #[getter]
    fn periods(&self) -> Vec<i64> {
        self.inner.periods().to_vec()
    }

    /// Exposure per row.
    #[getter]
    fn exposure(&self) -> Vec<f64> {
        self.inner.exposure().to_vec()
    }

    /// Training-row indicator per row.
    #[getter]
    fn is_train(&self) -> Vec<bool> {
        self.inner.is_train().to_vec()
    }

    /// Original input values as supplied.
    #[getter]
    fn raw_values(&self) -> Vec<f64> {
        self.inner.raw_values().to_vec()
    }

    /// Derived loss or claim totals per row.
    #[getter]
    fn raw_losses(&self) -> Vec<f64> {
        self.inner.raw_losses().to_vec()
    }

    /// Unnormalised loss ratios or claim rates per row.
    #[getter]
    fn raw_ratios(&self) -> Vec<f64> {
        self.inner.raw_ratios().to_vec()
    }

    /// Raw claim counts when ``input == "count"``, else ``None``.
    #[getter]
    fn counts(&self) -> Option<Vec<f64>> {
        self.inner.counts().map(<[f64]>::to_vec)
    }

    /// Modelling-scale response per row (``raw_ratio / period_mean`` when
    /// calendar-normalised, else ``raw_ratio``).
    #[getter]
    fn response(&self) -> Vec<f64> {
        self.inner.response().to_vec()
    }

    /// Exposure-weighted portfolio mean per period (empty when unnormalised).
    #[getter]
    fn period_means(&self) -> BTreeMap<i64, f64> {
        self.inner.period_means().clone()
    }

    /// Per-row period normaliser (all ``1.0`` when unnormalised).
    #[getter]
    fn row_period_means(&self) -> Vec<f64> {
        self.inner.row_period_means().to_vec()
    }

    /// ``(n_rows, max_lags)`` boolean matrix of lag presence.
    #[getter]
    fn lag_present(&self) -> Vec<Vec<bool>> {
        (0..self.inner.n_rows())
            .map(|r| self.inner.lag_present(r).to_vec())
            .collect()
    }

    /// Read-only ``(n_rows, max_lags)`` NumPy array of time-aligned lag exposures.
    #[getter]
    fn lag_exposures<'py>(slf: Bound<'py, Self>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let borrow = slf.borrow();
        let (rows, cols) = (borrow.inner.n_rows(), borrow.inner.max_lags());
        let ptr = borrow.inner.lag_exposures_matrix() as *const [f64];
        drop(borrow);
        // SAFETY: `slf` is frozen and owns the immutable slice.
        unsafe { view(slf.into_any(), &*ptr, rows, cols) }
    }

    /// Read-only ``(n_rows, max_lags)`` NumPy array of time-aligned lag losses.
    #[getter]
    fn lag_losses<'py>(slf: Bound<'py, Self>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let borrow = slf.borrow();
        let (rows, cols) = (borrow.inner.n_rows(), borrow.inner.max_lags());
        let ptr = borrow.inner.lag_losses_matrix() as *const [f64];
        drop(borrow);
        // SAFETY: `slf` is frozen and owns the immutable slice.
        unsafe { view(slf.into_any(), &*ptr, rows, cols) }
    }

    /// Read-only ``(n_rows, max_lags)`` NumPy array of unnormalised lag ratios.
    #[getter]
    fn lag_ratios<'py>(slf: Bound<'py, Self>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let borrow = slf.borrow();
        let (rows, cols) = (borrow.inner.n_rows(), borrow.inner.max_lags());
        let ptr = borrow.inner.lag_ratios_matrix() as *const [f64];
        drop(borrow);
        // SAFETY: `slf` is frozen and owns the immutable slice.
        unsafe { view(slf.into_any(), &*ptr, rows, cols) }
    }

    /// Read-only ``(n_rows, max_lags)`` NumPy array of modelling-scale lag ratios.
    #[getter]
    fn lag_responses<'py>(slf: Bound<'py, Self>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let borrow = slf.borrow();
        let (rows, cols) = (borrow.inner.n_rows(), borrow.inner.max_lags());
        let ptr = borrow.inner.lag_responses_matrix() as *const [f64];
        drop(borrow);
        // SAFETY: `slf` is frozen and owns the immutable slice.
        unsafe { view(slf.into_any(), &*ptr, rows, cols) }
    }

    /// Lookback exposure ``E_tilde_it`` per row.
    #[getter]
    fn lookback_exposure(&self) -> Vec<f64> {
        self.inner.lookback_exposure().to_vec()
    }

    /// Positive-exposure lag count ``W_i`` in ``1..=max_lags`` per row.
    #[getter]
    fn lag_count(&self) -> Vec<usize> {
        self.inner.lag_count().to_vec()
    }

    /// Total prior positive-exposure periods before ``period`` per row.
    #[getter]
    fn prior_periods(&self) -> Vec<usize> {
        self.inner.prior_periods().to_vec()
    }

    /// Flat (``decay = 1``) exposure-weighted past average on the modelling scale.
    #[getter]
    fn past_average(&self) -> Vec<f64> {
        self.inner.past_average().to_vec()
    }

    /// Flat exposure-weighted past average on the raw unnormalised scale.
    #[getter]
    fn past_raw_average(&self) -> Vec<f64> {
        self.inner.past_raw_average().to_vec()
    }

    /// Rolling sample CV of raw lag ratios per row (``NaN`` when fewer than 2
    /// positive-exposure lags exist or their mean is not positive).
    #[getter]
    fn cv(&self) -> Vec<f64> {
        self.inner.cv().to_vec()
    }

    /// Mean-1 exposure case weight ``exposure / mean_train(exposure)`` per row.
    #[getter]
    fn exposure_weight(&self) -> Vec<f64> {
        self.inner.exposure_weight().to_vec()
    }

    /// Training-standardised ``log(exposure)`` per row.
    #[getter]
    fn log_exposure_std(&self) -> Vec<f64> {
        self.inner.log_exposure_std().to_vec()
    }

    /// Training-standardised ``log(lookback_exposure)`` per row (``NaN`` at zero lookback).
    #[getter]
    fn log_lookback_exposure_std(&self) -> Vec<f64> {
        self.inner.log_lookback_exposure_std().to_vec()
    }

    /// Training-standardised ``lag_count`` per row.
    #[getter]
    fn lag_count_std(&self) -> Vec<f64> {
        self.inner.lag_count_std().to_vec()
    }

    /// Training-standardised ``prior_periods`` per row.
    #[getter]
    fn prior_periods_std(&self) -> Vec<f64> {
        self.inner.prior_periods_std().to_vec()
    }

    /// Training-standardised ``cv`` per row.
    #[getter]
    fn cv_std(&self) -> Vec<f64> {
        self.inner.cv_std().to_vec()
    }

    /// Training-standardised ``period`` per row.
    #[getter]
    fn period_std(&self) -> Vec<f64> {
        self.inner.period_std().to_vec()
    }

    /// Account-level mean exposure (training mean, or as-of mean over
    /// ``period <= t`` for unseen accounts).
    #[getter]
    fn account_mean_exposure(&self) -> Vec<f64> {
        self.inner.account_mean_exposure().to_vec()
    }

    /// Training-standardised ``log(account_mean_exposure)`` per row.
    #[getter]
    fn log_account_mean_exposure_std(&self) -> Vec<f64> {
        self.inner.log_account_mean_exposure_std().to_vec()
    }

    /// Exposure band label per row (``""`` if undefined).
    #[getter]
    fn exposure_band_labels(&self) -> Vec<String> {
        self.inner.exposure_band_labels().to_vec()
    }

    /// Stored training-only standardisation constants.
    #[getter]
    fn standardization(&self) -> PyPanelStandardization {
        PyPanelStandardization {
            inner: self.inner.standardization().clone(),
        }
    }

    /// Arithmetic exposure-weighted EWMA experience for scalar decay ``decay``
    /// in ``[0, 1]``.
    fn ewma_experience(&self, decay: f64) -> PyResult<Vec<f64>> {
        self.inner.ewma_experience(decay).map_err(to_py)
    }

    /// Build a panel for new observations (including unseen accounts) using
    /// this panel's frozen training standardisation constants.
    ///
    /// Time-aligned lags ``t - k`` are recomputed strictly from the caller-
    /// supplied rows (any prior training or historical observations needed as
    /// lags must be supplied by the caller). Including an earlier known
    /// observation makes it available as a lag; omitting a withheld observation
    /// leaves that calendar lag missing (``lag_present = False``,
    /// ``lag_ratio = NaN``) without shifting older lags.
    ///
    /// Parameters
    /// ----------
    /// accounts : list of str
    /// periods : list of int
    /// exposure : array-like of float
    /// values : array-like of float
    /// input : {"ratio", "amount", "count"}, optional
    ///     Defaults to this panel's input kind.
    /// period_means : dict of int to float, optional
    ///     Optional explicit period normalisers extending or overriding the
    ///     stored training period means when ``calendar_normalization`` is
    ///     enabled (required for unseen/future periods).
    ///
    /// Returns
    /// -------
    /// ExperiencePanel
    #[pyo3(signature = (accounts, periods, exposure, values, input = None, period_means = None))]
    fn score_new(
        &self,
        accounts: Vec<String>,
        periods: Vec<i64>,
        exposure: Vector<'_>,
        values: Vector<'_>,
        input: Option<&str>,
        period_means: Option<HashMap<i64, f64>>,
    ) -> PyResult<Self> {
        let kind = match input {
            Some(name) => parse_input(name)?,
            None => self.inner.input(),
        };
        let pm: Option<BTreeMap<i64, f64>> = period_means.map(|m| m.into_iter().collect());
        let exposure = exposure.into_vec();
        let values = values.into_vec();
        let inner = ExperiencePanel::from_standardization(
            &accounts,
            &periods,
            &exposure,
            &values,
            kind,
            self.inner.options(),
            self.inner.standardization().clone(),
            pm.as_ref(),
        )
        .map_err(to_py)?;
        Ok(Self { inner })
    }

    fn __repr__(&self) -> String {
        format!(
            "ExperiencePanel(n_rows={}, input={:?}, max_lags={}, calendar_normalization={:?})",
            self.inner.n_rows(),
            self.inner.input().name(),
            self.inner.max_lags(),
            self.inner.calendar_normalization().name(),
        )
    }
}

/// Exposure-weighted MSE on the ratio (``"ratio"``) or log-ratio (``"log"``)
/// scale.
///
/// Parameters
/// ----------
/// actual : array-like of float
///     Observed loss ratios or rates.
/// predicted : array-like of float
///     Predicted loss ratios or rates.
/// exposure : array-like of float
///     Non-negative exposure weights.
/// scale : {"ratio", "log"}, default "ratio"
///     ``"ratio"`` for ``sum(w * (pred - actual)**2) / sum(w)``; ``"log"`` for
///     ``sum(w * (log(pred) - log(actual))**2) / sum(w)``.
///
/// Returns
/// -------
/// float
#[pyfunction]
#[pyo3(signature = (actual, predicted, exposure, scale = "ratio"))]
pub(crate) fn weighted_mse(
    actual: Vector<'_>,
    predicted: Vector<'_>,
    exposure: Vector<'_>,
    scale: &str,
) -> PyResult<f64> {
    let sc = parse_scale(scale)?;
    core_weighted_mse(
        &actual.into_vec(),
        &predicted.into_vec(),
        &exposure.into_vec(),
        sc,
    )
    .map_err(to_py)
}

/// Exposure-weighted calibration slope (WLS regression of ``actual`` on
/// ``predicted`` with weights ``exposure``), overall and optionally by band.
///
/// Parameters
/// ----------
/// actual : array-like of float
/// predicted : array-like of float
/// exposure : array-like of float
/// bands : list of str, optional
///     Band label per row.
///
/// Returns
/// -------
/// dict
///     ``{"overall": {...}, "by_band": [{...}, ...]}``.
#[pyfunction]
#[pyo3(signature = (actual, predicted, exposure, bands = None))]
pub(crate) fn calibration_slope<'py>(
    py: Python<'py>,
    actual: Vector<'_>,
    predicted: Vector<'_>,
    exposure: Vector<'_>,
    bands: Option<Vec<String>>,
) -> PyResult<Bound<'py, PyDict>> {
    let actual = actual.into_vec();
    let predicted = predicted.into_vec();
    let exposure = exposure.into_vec();
    let band_refs: Option<Vec<&str>> = bands
        .as_ref()
        .map(|v| v.iter().map(String::as_str).collect());
    let report = core_calibration_slope(&actual, &predicted, &exposure, band_refs.as_deref())
        .map_err(to_py)?;
    calibration_report_dict(py, report)
}

/// Held-out scoring on ``wMSE``, ``log-wMSE``, normalised Gini, calibration
/// slope and optional relative ``wMSE`` change versus ``reference``, overall
/// and by band, with seeded account-level pairs bootstrap percentile intervals.
///
/// Parameters
/// ----------
/// accounts : list of str
///     Account identifier per row (resampling unit).
/// actual : array-like of float
/// predicted : array-like of float
/// exposure : array-like of float
/// bands : list of str, optional
///     Optional exposure-band label per row.
/// reference : array-like of float, optional
///     Optional comparator predictions for paired relative ``wMSE`` change.
/// n_draws : int, default 2000
///     Number of account-level bootstrap replications (0 for point estimates only).
/// level : float, default 0.90
///     Nominal percentile interval level in ``(0, 1)``.
/// seed : int, default 0
///     Reproducible RNG seed.
///
/// Returns
/// -------
/// dict
///     ``{"overall": ..., "by_band": [...], "level": ..., "n_draws": ..., "n_accounts": ..., "seed": ...}``.
#[pyfunction]
#[pyo3(signature = (
    accounts,
    actual,
    predicted,
    exposure,
    bands = None,
    reference = None,
    n_draws = 2000,
    level = 0.90,
    seed = 0,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn score_predictions<'py>(
    py: Python<'py>,
    accounts: Vec<String>,
    actual: Vector<'_>,
    predicted: Vector<'_>,
    exposure: Vector<'_>,
    bands: Option<Vec<String>>,
    reference: Option<Vector<'_>>,
    n_draws: usize,
    level: f64,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let actual = actual.into_vec();
    let predicted = predicted.into_vec();
    let exposure = exposure.into_vec();
    let reference = reference.map(Vector::into_vec);
    let score = py
        .detach(|| {
            let acct_refs: Vec<&str> = accounts.iter().map(String::as_str).collect();
            let band_refs: Option<Vec<&str>> = bands
                .as_ref()
                .map(|v| v.iter().map(String::as_str).collect());
            core_score_predictions(
                &acct_refs,
                &actual,
                &predicted,
                &exposure,
                band_refs.as_deref(),
                reference.as_deref(),
                n_draws,
                level,
                seed,
            )
        })
        .map_err(to_py)?;
    held_out_score_dict(py, score)
}

/// Pre-modelling historical signal check (Morris 2026, Section 3.2):
/// exposure-weighted OLS slope and ``R^2`` of next-period ratio on the flat
/// exposure-weighted past average, overall and by exposure band.
///
/// Parameters
/// ----------
/// panel : ExperiencePanel
/// training_only : bool, default True
///     If ``True``, restrict to rows where ``panel.is_train`` is ``True``.
///
/// Returns
/// -------
/// dict
///     ``{"overall": {...}, "by_band": [{...}, ...]}``.
#[pyfunction]
#[pyo3(signature = (panel, training_only = true))]
pub(crate) fn signal_check<'py>(
    py: Python<'py>,
    panel: &PyExperiencePanel,
    training_only: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let report = core_signal_check(&panel.inner, training_only).map_err(to_py)?;
    signal_check_dict(py, report)
}

// ---------------------------------------------------------------------------
// The joint gamma fit (#1234)
// ---------------------------------------------------------------------------

fn parse_blend(name: &str) -> PyResult<Blend> {
    Blend::NAMES
        .iter()
        .find_map(|&(k, v)| (k == name).then_some(v))
        .ok_or_else(|| unknown_name("blend", name, Blend::NAMES))
}

/// A design from a list of names (``"intercept"`` and feature names).
fn parse_design(names: &[String], band_names: &[String]) -> PyResult<FeatureDesign> {
    let features = names
        .iter()
        .filter(|n| n.as_str() != "intercept")
        .map(|n| CredibilityFeature::parse(n, band_names))
        .collect::<prospicio_core::Result<Vec<_>>>()
        .map_err(to_py)?;
    Ok(FeatureDesign::new(
        names.iter().any(|n| n == "intercept"),
        features,
    ))
}

/// The decay design: ``None`` for ``λ = 1``, a preset name, or a list of names.
#[derive(Clone)]
enum DecaySpec {
    Preset(String),
    Names(Vec<String>),
}

/// The ``decay_features`` argument: a preset or feature name, or a list.
#[derive(FromPyObject)]
pub(crate) enum DecayArg {
    Name(String),
    Names(Vec<String>),
}

fn parse_decay(arg: Option<DecayArg>) -> DecaySpec {
    match arg {
        None => DecaySpec::Preset("none".into()),
        Some(DecayArg::Name(s)) if FeatureDesign::DECAY_PRESETS.contains(&s.as_str()) => {
            DecaySpec::Preset(s)
        }
        Some(DecayArg::Name(s)) => DecaySpec::Names(vec![s]),
        Some(DecayArg::Names(v)) => DecaySpec::Names(v),
    }
}

fn normal_prior(obj: &Bound<'_, PyAny>, key: &str) -> PyResult<Option<NormalPrior>> {
    if obj.is_none() {
        return Ok(None);
    }
    let (mean, sd): (f64, f64) = obj.extract().map_err(|_| {
        PyValueError::new_err(format!(
            "the prior for {key:?} must be None or a (mean, sd) pair"
        ))
    })?;
    Ok(Some(NormalPrior::new(mean, sd)))
}

fn parse_priors(obj: Option<&Bound<'_, PyAny>>) -> PyResult<LogisticCredibilityPriors> {
    let Some(obj) = obj else {
        return Ok(LogisticCredibilityPriors::none());
    };
    if obj.is_none() {
        return Ok(LogisticCredibilityPriors::none());
    }
    if let Ok(name) = obj.extract::<String>() {
        return LogisticCredibilityPriors::preset(&name).map_err(to_py);
    }
    let dict = obj.cast::<PyDict>().map_err(|_| {
        PyValueError::new_err(
            "priors must be None, a preset name or a dict of (mean, sd) pairs by class or parameter name",
        )
    })?;
    let mut priors = match dict.get_item("preset")? {
        Some(p) => LogisticCredibilityPriors::preset(&p.extract::<String>()?).map_err(to_py)?,
        None => LogisticCredibilityPriors::none(),
    };
    let mut shape = None;
    let mut shape_gamma = None;
    for (k, v) in dict.iter() {
        let key: String = k.extract()?;
        if key == "preset" {
            continue;
        }
        if key == "log_shape_gamma" {
            let gamma = if v.is_none() {
                None
            } else {
                Some(v.extract::<(f64, f64)>().map_err(|_| {
                    PyValueError::new_err(
                        "the prior for \"log_shape_gamma\" must be None or a (shape, rate) pair",
                    )
                })?)
            };
            shape_gamma = Some(gamma);
            continue;
        }
        let prior = normal_prior(&v, &key)?;
        if key == "log_shape" {
            shape = Some(prior);
        } else {
            priors.set(&key, prior);
        }
    }
    priors
        .set_named_shape_priors(shape, shape_gamma)
        .map_err(to_py)?;
    Ok(priors)
}

fn parse_bounds(
    bounds: Option<HashMap<String, (f64, f64)>>,
) -> PyResult<LogisticCredibilityBounds> {
    let mut out = LogisticCredibilityBounds::default();
    for (class, b) in bounds.unwrap_or_default() {
        out.set(&class, b).map_err(to_py)?;
    }
    Ok(out)
}

pub(crate) fn components_dict<'py>(
    py: Python<'py>,
    c: &CredibilityComponents,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("z", &c.z)?;
    d.set_item("complement", &c.complement)?;
    d.set_item("experience", &c.experience)?;
    d.set_item("decay", &c.decay)?;
    d.set_item("rate", &c.rate)?;
    d.set_item("absolute_rate", &c.absolute_rate)?;
    d.set_item("implied_k", &c.implied_k)?;
    d.set_item("effective_lookback", &c.effective_lookback)?;
    d.set_item("mean_memory", &c.mean_memory)?;
    Ok(d)
}

fn start_dict<'py>(py: Python<'py>, s: &FitStart) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("kind", &s.kind)?;
    d.set_item("start", &s.start)?;
    d.set_item("estimate", &s.estimate)?;
    d.set_item("objective", s.objective)?;
    d.set_item("converged", s.converged)?;
    d.set_item("iterations", s.iterations)?;
    Ok(d)
}

fn parse_family(family: &str, power: Option<f64>) -> PyResult<LikelihoodFamily> {
    LikelihoodFamily::parse(family, power).map_err(to_py)
}

fn parse_dispersion(dispersion: &str) -> PyResult<Dispersion> {
    Dispersion::parse(dispersion).map_err(to_py)
}

pub(crate) fn predictive_dict<'py>(
    py: Python<'py>,
    p: &PredictiveIntervals,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("level", p.level)?;
    d.set_item("target", p.target)?;
    d.set_item("mean", &p.mean)?;
    d.set_item("shape", &p.shape)?;
    d.set_item("lower", &p.lower)?;
    d.set_item("upper", &p.upper)?;
    d.set_item("observed", &p.observed)?;
    Ok(d)
}

fn band_coverage_dict<'py>(py: Python<'py>, b: &BandCoverage) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("band", &b.band)?;
    d.set_item("n", b.n)?;
    d.set_item("covered", b.covered)?;
    d.set_item("rate", b.rate)?;
    Ok(d)
}

pub(crate) fn coverage_dict<'py>(
    py: Python<'py>,
    c: &PredictiveCoverage,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("level", c.level)?;
    d.set_item("n", c.n)?;
    d.set_item("covered", c.covered)?;
    d.set_item("rate", c.rate)?;
    let bands = c
        .bands
        .iter()
        .map(|b| band_coverage_dict(py, b))
        .collect::<PyResult<Vec<_>>>()?;
    d.set_item("bands", bands)?;
    Ok(d)
}

fn profile_dict<'py>(py: Python<'py>, p: &ProfileInterval) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("name", &p.name)?;
    d.set_item("estimate", p.estimate)?;
    d.set_item("level", p.level)?;
    d.set_item("lower", p.lower)?;
    d.set_item("upper", p.upper)?;
    d.set_item("lower_open", p.lower_open)?;
    d.set_item("upper_open", p.upper_open)?;
    d.set_item("weighted", p.weighted)?;
    d.set_item("evaluations", p.evaluations)?;
    Ok(d)
}

fn lr_dict<'py>(py: Python<'py>, t: LikelihoodRatioTest) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("statistic", t.statistic)?;
    d.set_item("df", t.df)?;
    d.set_item("p_value", t.p_value)?;
    d.set_item("weighted", t.weighted)?;
    d.set_item("boundary", t.boundary)?;
    Ok(d)
}

/// Logistic credibility with temporal decay (Morris 2026): the joint gamma fit
/// of the credibility weight ``Z = logistic(z · x)``, the decayed experience
/// with ``logit(λ) = d · x`` and a fixed or log-linear complement, blended
/// arithmetically ``(1 - Z) μ + Z f`` or geometrically ``μ**(1 - Z) f**Z``
/// (the same decayed rate ``f``, floored at ``1e-8`` before its logarithm),
/// as the mean of a likelihood: by default an exposure-weighted gamma with
/// one ``log_shape``, otherwise a Tweedie of given power, a Poisson or a
/// negative binomial (``family``), with constant dispersion or
/// ``log_shape = φ0 + φ1 ln E`` (``dispersion``). Case weights of the gamma
/// and Tweedie are ``E**weight_exponent`` normalised to mean 1 on the
/// training rows; count rows have weight 1. Without
/// priors the fit is maximum likelihood; with priors it is the posterior mode
/// (MAP). Rolling Bühlmann-Straub is nested (``decay_features=None``, a flat
/// complement and the B-S slope), so restricted fits give likelihood-ratio
/// tests. The method and formulas are documented in the `Rust reference
/// <https://docs.rs/prospicio-glm/latest/prospicio_glm/logistic_credibility/struct.LogisticCredibility.html>`_.
///
/// Parameters
/// ----------
/// family : {"gamma", "tweedie", "poisson", "negative_binomial"}, default "gamma"
///     Likelihood of the response. The gamma and Tweedie model the panel's
///     response (a loss ratio or rate) with mean ``rate``; the Poisson and
///     negative binomial model the claim counts of a panel built with
///     ``input="count"``, with mean ``E * rate``.
/// power : float, optional
///     The Tweedie's variance power, ``1 < p < 2``; required for
///     ``family="tweedie"`` and refused otherwise. Its ``log_shape`` is
///     ``-ln φ``, the gamma's log shape at ``p = 2``.
/// dispersion : {"constant", "by_exposure"}, default "constant"
///     ``"by_exposure"`` adds ``log_shape.log_exposure``, the slope ``φ1`` of
///     the log shape on the raw ``ln E`` (``log_shape`` is then the log shape
///     at the training mean of ``ln E``); ``φ1 = 1`` is the Bühlmann-Straub
///     variance ``Var ∝ 1 / E``. Not for the Poisson.
/// blend : {"arithmetic", "geometric"}, default "arithmetic"
/// complement : {"loglinear", "fixed"}, default "loglinear"
///     ``"fixed"`` takes the complement per row from ``fixed_complement`` in
///     :meth:`fit` (on the panel's modelling scale).
/// complement_features : list of str, default ["intercept", "log_exposure"]
///     Design of the log-linear complement's ``log μ``.
/// z_features : list of str, default ["intercept", "log_lookback_exposure"]
///     Design of ``logit(Z)``.
/// decay_features : str, list of str or None, default "scalar"
///     ``"scalar"``, ``"continuous"`` (intercept and
///     ``log_account_mean_exposure``), ``"bands"`` (one level per exposure
///     band), ``"none"`` or ``None`` (``λ = 1``), or a list of names.
///     Feature names: ``log_lookback_exposure``, ``log_exposure``,
///     ``lag_count``, ``prior_periods``, ``cv``, ``period``,
///     ``log_account_mean_exposure``, ``band:<label>``; ``"intercept"`` adds
///     the intercept.
/// weight_exponent : float, default 1.0
///     ``ω`` in the case weights ``E**ω / mean(E**ω)`` of the gamma and
///     Tweedie (ignored by the count families, whose rows have weight 1).
/// priors : str, dict or None, default None
///     None (maximum likelihood), a preset (``"listing_2"``, ``"listing_4"``,
///     ``"companion_map"``) or a dict of ``(mean, sd)`` pairs keyed by class
///     (``complement_intercept``, ``complement_slope``, ``z_intercept``,
///     ``z_slope``, ``log_shape``, ``log_shape_slope``, ``decay_level``,
///     ``decay_slope``) or
///     parameter name, with an optional ``"preset"`` key to start from, and
///     ``"log_shape_gamma"``: a ``(shape, rate)`` pair for a gamma prior on
///     the natural shape ``exp(log_shape)``, applied on ``log_shape`` with
///     its Jacobian, in place of a normal prior there. ``"listing_2"`` puts
///     brms's default ``Gamma(0.01, 0.01)`` there; a normal prior given for
///     ``log_shape`` replaces it.
/// bounds : dict, optional
///     ``(lower, upper)`` by class, replacing the companion code's defaults.
/// fixed : dict, optional
///     Parameters held at values, by name (see :meth:`parameter_names`).
/// n_starts : int, default 5
/// seed : int, default 48
/// tolerance : float, default 1e-8
/// max_iterations : int, default 200
///
/// Examples
/// --------
/// >>> from prospicio.credibility import ExperiencePanel, LogisticCredibility
/// >>> accounts = [a for a in "ABCDEF" for _ in range(4)]
/// >>> periods = [2000, 2001, 2002, 2003] * 6
/// >>> exposure = [100, 110, 120, 130, 300, 310, 320, 330, 900, 950, 1000, 1050,
/// ...             150, 160, 170, 180, 600, 620, 640, 660, 2000, 2100, 2200, 2300]
/// >>> ratios = [0.9, 0.8, 1.0, 0.95, 0.6, 0.7, 0.65, 0.7, 0.75, 0.72, 0.78, 0.74,
/// ...           1.1, 1.2, 1.0, 1.15, 0.5, 0.55, 0.6, 0.52, 0.7, 0.71, 0.69, 0.7]
/// >>> panel = ExperiencePanel(accounts, periods, exposure, ratios,
/// ...                         [p > 2000 for p in periods], max_lags=3)
/// >>> fit = LogisticCredibility(n_starts=2).fit(panel)
/// >>> fit.names[:3]
/// ['complement.intercept', 'complement.log_exposure', 'z.intercept']
#[pyclass(
    name = "LogisticCredibility",
    module = "prospicio.credibility",
    frozen,
    skip_from_py_object
)]
#[derive(Clone)]
pub(crate) struct PyLogisticCredibility {
    family: LikelihoodFamily,
    dispersion: Dispersion,
    blend: Blend,
    fixed_complement: bool,
    complement_features: Vec<String>,
    z_features: Vec<String>,
    decay: DecaySpec,
    weight_exponent: f64,
    priors: LogisticCredibilityPriors,
    bounds: LogisticCredibilityBounds,
    fixed: BTreeMap<String, f64>,
    n_starts: usize,
    seed: u64,
    tolerance: f64,
    max_iterations: usize,
}

impl PyLogisticCredibility {
    /// The model of :meth:`BayesLogisticCredibility.paper`: tercile decay,
    /// ``weight_exponent=1`` and the given priors, the rest at the defaults.
    pub(crate) fn paper_model(priors: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::new(
            "gamma",
            None,
            "constant",
            "arithmetic",
            "loglinear",
            None,
            None,
            Some(DecayArg::Name(String::from("bands"))),
            1.0,
            Some(priors),
            None,
            None,
            5,
            48,
            1e-8,
            200,
        )
    }

    pub(crate) fn build(
        &self,
        panel: &ExperiencePanel,
        fixed_complement: Option<Vec<f64>>,
    ) -> PyResult<LogisticCredibility> {
        let bands = &panel.standardization().exposure_band_names;
        let complement = if self.fixed_complement {
            let values = fixed_complement.ok_or_else(|| {
                PyValueError::new_err(
                    "complement=\"fixed\" needs fixed_complement, one value per panel row",
                )
            })?;
            Complement::Fixed(values)
        } else {
            Complement::LogLinear(parse_design(&self.complement_features, bands)?)
        };
        let decay = match &self.decay {
            DecaySpec::Preset(name) => {
                FeatureDesign::decay_preset(name, bands.len()).map_err(to_py)?
            }
            DecaySpec::Names(names) => Some(parse_design(names, bands)?),
        };
        let mut model = LogisticCredibility::new()
            .family(self.family)
            .dispersion(self.dispersion)
            .blend(self.blend)
            .complement(complement)
            .z_features(parse_design(&self.z_features, bands)?)
            .decay_features(decay)
            .weight_exponent(self.weight_exponent)
            .priors(self.priors.clone())
            .bounds(self.bounds)
            .starts(self.n_starts, self.seed);
        model.fixed = self.fixed.clone();
        model.tolerance = self.tolerance;
        model.max_iterations = self.max_iterations;
        Ok(model)
    }
}

#[pymethods]
impl PyLogisticCredibility {
    #[new]
    #[pyo3(signature = (
        family = "gamma",
        power = None,
        dispersion = "constant",
        blend = "arithmetic",
        complement = "loglinear",
        complement_features = None,
        z_features = None,
        decay_features = Some(DecayArg::Name(String::from("scalar"))),
        weight_exponent = 1.0,
        priors = None,
        bounds = None,
        fixed = None,
        n_starts = 5,
        seed = 48,
        tolerance = 1e-8,
        max_iterations = 200,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        family: &str,
        power: Option<f64>,
        dispersion: &str,
        blend: &str,
        complement: &str,
        complement_features: Option<Vec<String>>,
        z_features: Option<Vec<String>>,
        decay_features: Option<DecayArg>,
        weight_exponent: f64,
        priors: Option<&Bound<'_, PyAny>>,
        bounds: Option<HashMap<String, (f64, f64)>>,
        fixed: Option<HashMap<String, f64>>,
        n_starts: usize,
        seed: u64,
        tolerance: f64,
        max_iterations: usize,
    ) -> PyResult<Self> {
        let fixed_complement = match complement {
            "loglinear" => false,
            "fixed" => true,
            other => {
                return Err(PyValueError::new_err(format!(
                    "complement must be \"loglinear\" or \"fixed\", got {other:?}"
                )));
            }
        };
        Ok(Self {
            family: parse_family(family, power)?,
            dispersion: parse_dispersion(dispersion)?,
            blend: parse_blend(blend)?,
            fixed_complement,
            complement_features: complement_features
                .unwrap_or_else(|| vec!["intercept".into(), "log_exposure".into()]),
            z_features: z_features
                .unwrap_or_else(|| vec!["intercept".into(), "log_lookback_exposure".into()]),
            decay: parse_decay(decay_features),
            weight_exponent,
            priors: parse_priors(priors)?,
            bounds: parse_bounds(bounds)?,
            fixed: fixed.unwrap_or_default().into_iter().collect(),
            n_starts,
            seed,
            tolerance,
            max_iterations,
        })
    }

    /// Parameter names, in order, for this model on ``panel``.
    fn parameter_names(&self, panel: &PyExperiencePanel) -> PyResult<Vec<String>> {
        let model = self.build(&panel.inner, Some(vec![1.0; panel.inner.n_rows()]))?;
        Ok(model.parameter_names(&panel.inner))
    }

    /// Fit on the panel's training rows (``is_train`` and positive exposure)
    /// by bounded projected Newton on analytic gradients from several starts.
    ///
    /// Parameters
    /// ----------
    /// panel : ExperiencePanel
    /// fixed_complement : array-like of float, optional
    ///     Complement per panel row, required for ``complement="fixed"``.
    ///
    /// Returns
    /// -------
    /// LogisticCredibilityFit
    #[pyo3(signature = (panel, fixed_complement = None))]
    fn fit(
        &self,
        panel: &PyExperiencePanel,
        fixed_complement: Option<Vector<'_>>,
    ) -> PyResult<PyLogisticCredibilityFit> {
        let model = self.build(&panel.inner, fixed_complement.map(Vector::into_vec))?;
        let inner = model.fit(&panel.inner).map_err(to_py)?;
        Ok(PyLogisticCredibilityFit { inner })
    }

    /// Weighted log-likelihood of the model's family on the panel's training
    /// rows at ``params`` (in the order of :meth:`parameter_names`).
    #[pyo3(signature = (panel, params, fixed_complement = None))]
    fn log_likelihood(
        &self,
        panel: &PyExperiencePanel,
        params: Vec<f64>,
        fixed_complement: Option<Vector<'_>>,
    ) -> PyResult<f64> {
        let model = self.build(&panel.inner, fixed_complement.map(Vector::into_vec))?;
        model.log_likelihood(&panel.inner, &params).map_err(to_py)
    }

    /// Per-row components at ``params`` on every panel row: a dict of lists
    /// ``z``, ``complement``, ``experience``, ``decay``, ``rate``,
    /// ``absolute_rate``, ``implied_k``, ``effective_lookback`` and
    /// ``mean_memory``.
    #[pyo3(signature = (panel, params, fixed_complement = None))]
    fn components<'py>(
        &self,
        py: Python<'py>,
        panel: &PyExperiencePanel,
        params: Vec<f64>,
        fixed_complement: Option<Vector<'_>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let model = self.build(&panel.inner, fixed_complement.map(Vector::into_vec))?;
        let c = model
            .components(&panel.inner, &params, None)
            .map_err(to_py)?;
        components_dict(py, &c)
    }

    fn __repr__(&self) -> String {
        self.repr()
    }
}

impl PyLogisticCredibility {
    pub(crate) fn repr(&self) -> String {
        let family = match self.family.power() {
            Some(p) => format!("family=\"tweedie\", power={p}"),
            None => format!("family={:?}", self.family.name()),
        };
        format!(
            "LogisticCredibility({family}, dispersion={:?}, blend={:?}, weight_exponent={})",
            self.dispersion.name(),
            self.blend.name(),
            self.weight_exponent
        )
    }
}

/// A fitted :class:`LogisticCredibility` model: estimates, account-clustered
/// sandwich standard errors (``NaN`` for fixed parameters and parameters at a
/// bound), the weighted log-likelihood, per-row components, prediction for new
/// rows and likelihood-ratio tests against restricted fits.
#[pyclass(
    name = "LogisticCredibilityFit",
    module = "prospicio.credibility",
    frozen
)]
pub(crate) struct PyLogisticCredibilityFit {
    pub(crate) inner: LogisticCredibilityFit,
}

#[pymethods]
impl PyLogisticCredibilityFit {
    /// Parameter names, in order.
    #[getter]
    fn names(&self) -> Vec<String> {
        self.inner.names().to_vec()
    }

    /// Parameter estimates (fixed parameters at their values).
    #[getter]
    fn params(&self) -> Vec<f64> {
        self.inner.params().to_vec()
    }

    /// Estimates as a dict by name.
    #[getter]
    fn coefficients(&self) -> BTreeMap<String, f64> {
        self.inner
            .names()
            .iter()
            .cloned()
            .zip(self.inner.params().iter().copied())
            .collect()
    }

    /// Account-clustered sandwich standard errors.
    #[getter]
    fn standard_errors(&self) -> Vec<f64> {
        self.inner.standard_errors()
    }

    /// Model-based standard errors (inverse Hessian; ignore the clustering
    /// and the pseudo-likelihood of the case weights).
    #[getter]
    fn model_standard_errors(&self) -> Vec<f64> {
        self.inner.model_standard_errors()
    }

    /// Sandwich covariance as a list of rows.
    #[getter]
    fn covariance(&self) -> Vec<Vec<f64>> {
        let p = self.inner.params().len();
        self.inner
            .covariance()
            .chunks(p.max(1))
            .map(<[f64]>::to_vec)
            .collect()
    }

    /// Whether each parameter was held fixed.
    #[getter]
    fn fixed(&self) -> Vec<bool> {
        self.inner.fixed().to_vec()
    }

    /// Whether each estimated parameter ended at a bound.
    #[getter]
    fn at_bound(&self) -> Vec<bool> {
        self.inner.at_bound().to_vec()
    }

    /// Weighted log-likelihood at the estimate.
    #[getter]
    fn log_likelihood(&self) -> f64 {
        self.inner.log_likelihood()
    }

    /// Log prior at the estimate (0 without priors).
    #[getter]
    fn log_prior(&self) -> f64 {
        self.inner.log_prior()
    }

    /// Log posterior, the maximised objective.
    #[getter]
    fn log_posterior(&self) -> f64 {
        self.inner.log_posterior()
    }

    /// Number of estimation rows.
    #[getter]
    fn n_obs(&self) -> usize {
        self.inner.n_obs()
    }

    /// Number of accounts among the estimation rows.
    #[getter]
    fn n_accounts(&self) -> usize {
        self.inner.n_accounts()
    }

    /// Number of estimated parameters.
    #[getter]
    fn n_estimated(&self) -> usize {
        self.inner.n_estimated()
    }

    /// Whether the best start converged.
    #[getter]
    fn converged(&self) -> bool {
        self.inner.converged()
    }

    /// Newton iterations of the best start.
    #[getter]
    fn iterations(&self) -> usize {
        self.inner.iterations()
    }

    /// Largest projected-gradient component at the estimate.
    #[getter]
    fn gradient_norm(&self) -> f64 {
        self.inner.gradient_norm()
    }

    /// Every start: a list of dicts with ``kind``, ``start``, ``estimate``,
    /// ``objective``, ``converged`` and ``iterations``.
    #[getter]
    fn starts<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.inner
            .starts()
            .iter()
            .map(|s| start_dict(py, s))
            .collect()
    }

    /// ``(a, b)`` with ``Z = logistic(a + b ln Ẽ)`` on the raw scale, when
    /// ``Z``'s design is an intercept and ``log_lookback_exposure``; else None.
    #[getter]
    fn raw_z_coefficients(&self) -> Option<(f64, f64)> {
        self.inner.raw_z_coefficients()
    }

    /// Per-row components on the fitted panel (see
    /// :meth:`LogisticCredibility.components`).
    #[getter]
    fn components<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        components_dict(py, self.inner.components())
    }

    /// Components for the rows of a panel built with the training
    /// standardisation (``train_panel.score_new(...)``) or the training panel.
    /// A row without history takes ``Z = 0`` and the complement.
    #[pyo3(signature = (panel, fixed_complement = None))]
    fn predict<'py>(
        &self,
        py: Python<'py>,
        panel: &PyExperiencePanel,
        fixed_complement: Option<Vector<'_>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let fc = fixed_complement.map(Vector::into_vec);
        let c = self
            .inner
            .predict(&panel.inner, fc.as_deref())
            .map_err(to_py)?;
        components_dict(py, &c)
    }

    /// Likelihood-ratio test against a restricted fit of a nested model on
    /// the same estimation rows: a dict with ``statistic``, ``df``,
    /// ``p_value``, ``weighted`` and ``boundary`` (the p-value is approximate
    /// when either flag is set).
    ///
    /// Raises ``ValueError`` unless both fits converged without priors, use
    /// the same rows (in any order), responses, case weights, histories and
    /// values of the features and bands either model reads (a column fixed
    /// at 0 is not read), neither design is aliased or unidentified on the
    /// rows each part acts on (a repeated column, a free coefficient that
    /// moves no row's mean anywhere in the family, such as ``Z`` on rows
    /// without history or where the complement and the historical rate are
    /// one constant on the row, the complement fixed or its free columns all
    /// 0 there (such as another band's indicator), or a decay with one
    /// usable lag, or a free column whose design entry is exactly 0 on every
    /// row its part acts on, such as ``z.period`` when ``Z`` acts only on
    /// rows at the training mean period, or a free intercept
    /// with every band free; a fixed part that moves no row is ignored), and the whole restricted family
    /// lies in the full one, judged on what the likelihood reads: the levels
    /// ``intercept + band`` of each band in the rows (and the intercept for
    /// rows without a band), and their differences, must stay within what
    /// the full model's bounds and fixed values allow (fixed values as
    /// points, free ones over their bounds, infinite ones included); other
    /// coefficients map by name. An absent column takes zero. A fixed continuous
    /// offset also takes zero when its design entry is exactly zero on every row
    /// where the component acts in either fit. No decay (``λ = 1``) against a decay
    /// bounded above, as under the default bounds, is refused. ``weighted``
    /// is set when the case weights differ by more than a relative ``1e-12``.
    /// ``(φ0, φ1)`` of ``log_shape = φ0 + φ1 ln E`` on the raw exposure
    /// (``φ1 = 0`` under constant dispersion); None for the Poisson.
    #[getter]
    fn dispersion_coefficients(&self) -> Option<(f64, f64)> {
        self.inner.dispersion_coefficients()
    }

    /// The predictive distribution of every row of ``panel`` at the fitted
    /// parameters (the parameters taken as known) and its equal-tailed
    /// interval of nominal coverage ``level``: a dict with ``level``,
    /// ``target`` (``"response"`` or ``"count"``) and lists ``mean``,
    /// ``shape``, ``lower``, ``upper`` and ``observed`` (NaN where a row has
    /// no positive exposure or rate). A gamma interval never covers a zero
    /// response; a count interval's ends are counts.
    #[pyo3(signature = (panel, level = 0.95, fixed_complement = None))]
    fn predictive<'py>(
        &self,
        py: Python<'py>,
        panel: &PyExperiencePanel,
        level: f64,
        fixed_complement: Option<Vector<'_>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let fc = fixed_complement.map(Vector::into_vec);
        let p = self
            .inner
            .predictive(&panel.inner, level, fc.as_deref())
            .map_err(to_py)?;
        predictive_dict(py, &p)
    }

    /// Quantiles of each row's predictive distribution at ``probs``: an
    /// array of shape ``(n_rows, len(probs))``.
    #[pyo3(signature = (panel, probs, fixed_complement = None))]
    fn predictive_quantiles<'py>(
        &self,
        py: Python<'py>,
        panel: &PyExperiencePanel,
        probs: Vec<f64>,
        fixed_complement: Option<Vector<'_>>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let fc = fixed_complement.map(Vector::into_vec);
        let q = self
            .inner
            .predictive_quantiles(&panel.inner, &probs, fc.as_deref())
            .map_err(to_py)?;
        let rows: Vec<Vec<f64>> = q.chunks(probs.len().max(1)).map(<[f64]>::to_vec).collect();
        PyArray2::from_vec2(py, &rows).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Empirical coverage of the predictive intervals on the rows of
    /// ``panel`` where ``rows`` is true (the held-out rows): a dict with
    /// ``level``, ``n``, ``covered``, ``rate`` and ``bands`` (a list of
    /// dicts with ``band``, ``n``, ``covered`` and ``rate`` by exposure
    /// band). A row is covered when ``lower <= observed <= upper``.
    #[pyo3(signature = (panel, rows, level = 0.95, fixed_complement = None))]
    fn coverage<'py>(
        &self,
        py: Python<'py>,
        panel: &PyExperiencePanel,
        rows: Vec<bool>,
        level: f64,
        fixed_complement: Option<Vector<'_>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let fc = fixed_complement.map(Vector::into_vec);
        let c = self
            .inner
            .coverage(&panel.inner, &rows, level, fc.as_deref())
            .map_err(to_py)?;
        coverage_dict(py, &c)
    }

    /// Profile-likelihood interval of the parameter ``name`` (typically a
    /// decay parameter, whose Hessian interval fails near its bounds): the
    /// values where twice the drop in the log-likelihood, maximised over the
    /// other parameters, reaches the chi-square(1) quantile at ``level``. A
    /// dict with ``name``, ``estimate``, ``level``, ``lower``, ``upper``,
    /// ``lower_open`` and ``upper_open`` (an end at the parameter's bound,
    /// not crossed), ``weighted`` (unequal case weights: approximate) and
    /// ``evaluations``. ``panel`` is the training panel; refused for fits
    /// with priors.
    #[pyo3(signature = (panel, name, level = 0.95))]
    fn profile_interval<'py>(
        &self,
        py: Python<'py>,
        panel: &PyExperiencePanel,
        name: &str,
        level: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let p = self
            .inner
            .profile_interval(&panel.inner, name, level)
            .map_err(to_py)?;
        profile_dict(py, &p)
    }

    fn likelihood_ratio_test<'py>(
        &self,
        py: Python<'py>,
        restricted: &PyLogisticCredibilityFit,
    ) -> PyResult<Bound<'py, PyDict>> {
        let t = self
            .inner
            .likelihood_ratio_test(&restricted.inner)
            .map_err(to_py)?;
        lr_dict(py, t)
    }

    fn __repr__(&self) -> String {
        format!(
            "LogisticCredibilityFit(n_obs={}, log_likelihood={:.6}, converged={})",
            self.inner.n_obs(),
            self.inner.log_likelihood(),
            self.inner.converged()
        )
    }
}

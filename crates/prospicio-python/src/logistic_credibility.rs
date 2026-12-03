//! Models lane: logistic credibility experience panel, held-out scoring,
//! account-level bootstrap intervals and pre-modelling signal diagnostics
//! (`prospicio_glm::logistic_credibility`, issue #1233), exported under
//! `prospicio.credibility`.

use std::collections::{BTreeMap, HashMap};

use numpy::PyArray2;
use prospicio_glm::logistic_credibility::{
    BandCalibrationSlope, BandScore, BootstrapInterval, CalendarNormalization, CalibrationReport,
    ExperienceInput, ExperiencePanel, ExperiencePanelOptions, FeatureScale, HeldOutScore, MseScale,
    PanelStandardization, SignalBand, SignalCheck, calibration_slope as core_calibration_slope,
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

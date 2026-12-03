//! Models lane: logistic credibility experience panel, held-out scoring,
//! account-level bootstrap intervals and pre-modelling signal diagnostics
//! (`prospicio_glm::logistic_credibility`, issue #1233), for the R
//! `logistic_credibility.R` API.

use std::collections::BTreeMap;

use extendr_api::prelude::*;
use extendr_api::{Error, Result};
use prospicio_glm::logistic_credibility::{
    BandCalibrationSlope, BandScore, BootstrapInterval, CalendarNormalization, CalibrationReport,
    ExperienceInput, ExperiencePanel, ExperiencePanelOptions, FeatureScale, HeldOutScore, MseScale,
    PanelStandardization, SignalBand, SignalCheck, calibration_slope as core_calibration_slope,
    score_predictions as core_score_predictions, signal_check as core_signal_check,
    weighted_mse as core_weighted_mse,
};

use crate::{row_major, to_r, unknown_name, whole};

fn parse_input(name: &str) -> Result<ExperienceInput> {
    ExperienceInput::NAMES
        .iter()
        .find_map(|&(k, v)| (k == name).then_some(v))
        .ok_or_else(|| unknown_name("input", name, ExperienceInput::NAMES))
}

fn parse_calendar_normalization(name: &str) -> Result<CalendarNormalization> {
    CalendarNormalization::NAMES
        .iter()
        .find_map(|&(k, v)| (k == name).then_some(v))
        .ok_or_else(|| unknown_name("calendar_normalization", name, CalendarNormalization::NAMES))
}

fn parse_scale(name: &str) -> Result<MseScale> {
    MseScale::NAMES
        .iter()
        .find_map(|&(k, v)| (k == name).then_some(v))
        .ok_or_else(|| unknown_name("scale", name, MseScale::NAMES))
}

fn periods_from(values: &[f64]) -> Result<Vec<i64>> {
    values
        .iter()
        .map(|&x| {
            if x.is_finite() && x.fract() == 0.0 && x.abs() < 9_007_199_254_740_992.0 {
                Ok(x as i64)
            } else {
                Err(Error::Other(format!(
                    "periods must contain finite whole numbers, got {x}"
                )))
            }
        })
        .collect()
}

fn scale_list(s: FeatureScale) -> List {
    list!(mean = s.mean, sd = s.sd)
}

fn standardization_list(s: &PanelStandardization) -> List {
    let acct_names: Vec<String> = s.account_mean_exposures.keys().cloned().collect();
    let acct_vals: Vec<f64> = s.account_mean_exposures.values().copied().collect();
    let pm_keys: Vec<f64> = s.period_means.keys().map(|&k| k as f64).collect();
    let pm_vals: Vec<f64> = s.period_means.values().copied().collect();
    list!(
        log_exposure = scale_list(s.log_exposure),
        log_lookback_exposure = scale_list(s.log_lookback_exposure),
        lag_count = scale_list(s.lag_count),
        prior_periods = scale_list(s.prior_periods),
        cv = scale_list(s.cv),
        period = scale_list(s.period),
        exposure_mean = s.exposure_mean,
        log_account_mean_exposure = scale_list(s.log_account_mean_exposure),
        exposure_band_breaks = s.exposure_band_breaks.clone(),
        exposure_band_names = s.exposure_band_names.clone(),
        account_names = acct_names,
        account_mean_exposures = acct_vals,
        period_mean_periods = pm_keys,
        period_mean_values = pm_vals
    )
}

fn band_slope_list(b: &BandCalibrationSlope) -> List {
    list!(
        band = b.band.clone(),
        slope = b.slope,
        intercept = b.intercept,
        r_squared = b.r_squared,
        n_obs = b.n_obs as f64,
        total_exposure = b.total_exposure
    )
}

fn calibration_report_list(r: CalibrationReport) -> List {
    let by_band: Vec<Robj> = r
        .by_band
        .iter()
        .map(|b| band_slope_list(b).into())
        .collect();
    list!(
        overall = band_slope_list(&r.overall),
        by_band = List::from_values(by_band)
    )
}

fn interval_list(iv: BootstrapInterval) -> List {
    list!(
        estimate = iv.estimate,
        lower = iv.lower,
        upper = iv.upper,
        valid_draws = iv.valid_draws as f64
    )
}

fn band_score_list(b: &BandScore) -> List {
    let rel: Robj = match b.wmse_change_vs_reference {
        Some(iv) => interval_list(iv).into(),
        None => ().into(),
    };
    list!(
        band = b.band.clone(),
        wmse = interval_list(b.wmse),
        log_wmse = interval_list(b.log_wmse),
        normalized_gini = interval_list(b.normalized_gini),
        calibration_slope = interval_list(b.calibration_slope),
        wmse_change_vs_reference = rel,
        n_obs = b.n_obs as f64,
        total_exposure = b.total_exposure
    )
}

fn held_out_score_list(s: HeldOutScore) -> List {
    let by_band: Vec<Robj> = s
        .by_band
        .iter()
        .map(|b| band_score_list(b).into())
        .collect();
    list!(
        overall = band_score_list(&s.overall),
        by_band = List::from_values(by_band),
        level = s.level,
        n_draws = s.n_draws as f64,
        n_accounts = s.n_accounts as f64,
        seed = s.seed as f64
    )
}

fn signal_band_list(b: &SignalBand) -> List {
    list!(
        band = b.band.clone(),
        slope = b.slope,
        intercept = b.intercept,
        r_squared = b.r_squared,
        n_obs = b.n_obs as f64,
        total_exposure = b.total_exposure
    )
}

fn signal_check_list(s: SignalCheck) -> List {
    let by_band: Vec<Robj> = s
        .by_band
        .iter()
        .map(|b| signal_band_list(b).into())
        .collect();
    list!(
        overall = signal_band_list(&s.overall),
        by_band = List::from_values(by_band)
    )
}

fn panel_values_list(p: &ExperiencePanel) -> List {
    let w = p.max_lags();
    let n = p.n_rows();
    let lag_present = RMatrix::new_matrix(n, w, |r, c| Rbool::from(p.lag_present(r)[c]));
    let pm_keys: Vec<f64> = p.period_means().keys().map(|&k| k as f64).collect();
    let pm_vals: Vec<f64> = p.period_means().values().copied().collect();
    let counts_obj: Robj = match p.counts() {
        Some(c) => c.to_vec().into(),
        None => ().into(),
    };
    list!(
        n_rows = n as f64,
        max_lags = w as f64,
        input = p.input().name().to_string(),
        calendar_normalization = p.calendar_normalization().name().to_string(),
        accounts = p.accounts().to_vec(),
        periods = p.periods().iter().map(|&v| v as f64).collect::<Vec<f64>>(),
        exposure = p.exposure().to_vec(),
        is_train = p.is_train().to_vec(),
        raw_values = p.raw_values().to_vec(),
        raw_losses = p.raw_losses().to_vec(),
        raw_ratios = p.raw_ratios().to_vec(),
        counts = counts_obj,
        response = p.response().to_vec(),
        period_mean_periods = pm_keys,
        period_mean_values = pm_vals,
        row_period_means = p.row_period_means().to_vec(),
        lag_present = lag_present,
        lag_exposures = row_major(p.lag_exposures_matrix(), w),
        lag_losses = row_major(p.lag_losses_matrix(), w),
        lag_ratios = row_major(p.lag_ratios_matrix(), w),
        lag_responses = row_major(p.lag_responses_matrix(), w),
        lookback_exposure = p.lookback_exposure().to_vec(),
        lag_count = p
            .lag_count()
            .iter()
            .map(|&v| v as f64)
            .collect::<Vec<f64>>(),
        prior_periods = p
            .prior_periods()
            .iter()
            .map(|&v| v as f64)
            .collect::<Vec<f64>>(),
        past_average = p.past_average().to_vec(),
        past_raw_average = p.past_raw_average().to_vec(),
        cv = p.cv().to_vec(),
        exposure_weight = p.exposure_weight().to_vec(),
        log_exposure_std = p.log_exposure_std().to_vec(),
        log_lookback_exposure_std = p.log_lookback_exposure_std().to_vec(),
        lag_count_std = p.lag_count_std().to_vec(),
        prior_periods_std = p.prior_periods_std().to_vec(),
        cv_std = p.cv_std().to_vec(),
        period_std = p.period_std().to_vec(),
        account_mean_exposure = p.account_mean_exposure().to_vec(),
        log_account_mean_exposure_std = p.log_account_mean_exposure_std().to_vec(),
        exposure_band_labels = p.exposure_band_labels().to_vec(),
        standardization = standardization_list(p.standardization())
    )
}

/// Handle to an [`ExperiencePanel`] kept on the R side so downstream functions
/// (`signal_check()`, `experience_panel_new()`, and future model fits) reuse
/// the exact Rust panel and its stored training standardisation.
#[extendr]
pub(crate) struct ExperiencePanelPtr {
    inner: ExperiencePanel,
}

#[extendr]
impl ExperiencePanelPtr {
    fn values(&self) -> List {
        panel_values_list(&self.inner)
    }

    fn ewma_experience(&self, decay: f64) -> Result<Vec<f64>> {
        self.inner.ewma_experience(decay).map_err(to_r)
    }

    fn signal_check(&self, training_only: bool) -> Result<List> {
        let rep = core_signal_check(&self.inner, training_only).map_err(to_r)?;
        Ok(signal_check_list(rep))
    }

    #[allow(clippy::too_many_arguments)]
    fn score_new(
        &self,
        accounts: Vec<String>,
        periods: &[f64],
        exposure: &[f64],
        values: &[f64],
        input: &str,
        period_mean_periods: &[f64],
        period_mean_values: &[f64],
    ) -> Result<Self> {
        let periods = periods_from(periods)?;
        let kind = if input.is_empty() {
            self.inner.input()
        } else {
            parse_input(input)?
        };
        let pm = if period_mean_periods.is_empty() && period_mean_values.is_empty() {
            None
        } else {
            if period_mean_periods.len() != period_mean_values.len() {
                return Err(Error::Other(
                    "period_means periods and values must have the same length".into(),
                ));
            }
            let keys = periods_from(period_mean_periods)?;
            let mut map = BTreeMap::new();
            for (k, &v) in keys.into_iter().zip(period_mean_values) {
                map.insert(k, v);
            }
            Some(map)
        };
        let inner = ExperiencePanel::from_standardization(
            &accounts,
            &periods,
            exposure,
            values,
            kind,
            self.inner.options(),
            self.inner.standardization().clone(),
            pm.as_ref(),
        )
        .map_err(to_r)?;
        Ok(Self { inner })
    }
}

#[extendr]
#[allow(clippy::too_many_arguments)]
fn experience_panel_rust(
    accounts: Vec<String>,
    periods: &[f64],
    exposure: &[f64],
    values: &[f64],
    is_train: Logicals,
    input: &str,
    max_lags: f64,
    calendar_normalization: &str,
    exposure_bands: f64,
    period_mean_periods: &[f64],
    period_mean_values: &[f64],
) -> Result<ExperiencePanelPtr> {
    let periods = periods_from(periods)?;
    let train_vec: Vec<bool> = is_train
        .iter()
        .map(|b| {
            if b.is_na() {
                Err(Error::Other("is_train must not contain NA".into()))
            } else {
                Ok(b.is_true())
            }
        })
        .collect::<Result<_>>()?;
    let kind = parse_input(input)?;
    let cal_mode = parse_calendar_normalization(calendar_normalization)?;
    let pm = if period_mean_periods.is_empty() && period_mean_values.is_empty() {
        None
    } else {
        if period_mean_periods.len() != period_mean_values.len() {
            return Err(Error::Other(
                "period_means periods and values must have the same length".into(),
            ));
        }
        let keys = periods_from(period_mean_periods)?;
        let mut map = BTreeMap::new();
        for (k, &v) in keys.into_iter().zip(period_mean_values) {
            map.insert(k, v);
        }
        Some(map)
    };
    let opts = ExperiencePanelOptions::new()
        .max_lags(whole(max_lags, "max_lags")? as usize)
        .calendar_normalization(cal_mode)
        .exposure_bands(whole(exposure_bands, "exposure_bands")? as usize);
    let inner = ExperiencePanel::new_with_period_means(
        &accounts,
        &periods,
        exposure,
        values,
        kind,
        &train_vec,
        opts,
        pm.as_ref(),
    )
    .map_err(to_r)?;
    Ok(ExperiencePanelPtr { inner })
}

#[extendr]
fn weighted_mse_rust(
    actual: &[f64],
    predicted: &[f64],
    exposure: &[f64],
    scale: &str,
) -> Result<f64> {
    let sc = parse_scale(scale)?;
    core_weighted_mse(actual, predicted, exposure, sc).map_err(to_r)
}

#[extendr]
fn calibration_slope_rust(
    actual: &[f64],
    predicted: &[f64],
    exposure: &[f64],
    bands: Vec<String>,
) -> Result<List> {
    let band_refs: Option<Vec<&str>> = if bands.is_empty() {
        None
    } else {
        Some(bands.iter().map(String::as_str).collect())
    };
    let rep =
        core_calibration_slope(actual, predicted, exposure, band_refs.as_deref()).map_err(to_r)?;
    Ok(calibration_report_list(rep))
}

#[extendr]
#[allow(clippy::too_many_arguments)]
fn score_predictions_rust(
    accounts: Vec<String>,
    actual: &[f64],
    predicted: &[f64],
    exposure: &[f64],
    bands: Vec<String>,
    reference: &[f64],
    n_draws: f64,
    level: f64,
    seed: f64,
) -> Result<List> {
    let acct_refs: Vec<&str> = accounts.iter().map(String::as_str).collect();
    let band_refs: Option<Vec<&str>> = if bands.is_empty() {
        None
    } else {
        Some(bands.iter().map(String::as_str).collect())
    };
    let ref_slice = if reference.is_empty() {
        None
    } else {
        Some(reference)
    };
    let n_draws = whole(n_draws, "n_draws")? as usize;
    let seed = whole(seed, "seed")?;
    let score = core_score_predictions(
        &acct_refs,
        actual,
        predicted,
        exposure,
        band_refs.as_deref(),
        ref_slice,
        n_draws,
        level,
        seed,
    )
    .map_err(to_r)?;
    Ok(held_out_score_list(score))
}

extendr_module! {
    mod logistic_credibility;
    impl ExperiencePanelPtr;
    fn experience_panel_rust;
    fn weighted_mse_rust;
    fn calibration_slope_rust;
    fn score_predictions_rust;
}

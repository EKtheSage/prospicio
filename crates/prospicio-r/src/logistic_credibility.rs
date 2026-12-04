//! Models lane: logistic credibility experience panel, held-out scoring,
//! account-level bootstrap intervals and pre-modelling signal diagnostics
//! (`prospicio_glm::logistic_credibility`, issue #1233), for the R
//! `logistic_credibility.R` API.

use std::collections::BTreeMap;

use extendr_api::prelude::*;
use extendr_api::{Error, Result};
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
    pub(crate) inner: ExperiencePanel,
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

// ---------------------------------------------------------------------------
// The joint gamma fit (#1234)
// ---------------------------------------------------------------------------

fn parse_design(names: &[String], band_names: &[String]) -> Result<FeatureDesign> {
    let features = names
        .iter()
        .filter(|n| n.as_str() != "intercept")
        .map(|n| CredibilityFeature::parse(n, band_names))
        .collect::<prospicio_core::Result<Vec<_>>>()
        .map_err(to_r)?;
    Ok(FeatureDesign::new(
        names.iter().any(|n| n == "intercept"),
        features,
    ))
}

/// The model specification as the R wrapper passes it: flat vectors, with
/// an empty `decay` for `λ = 1` and an empty `fixed_complement` for a
/// log-linear complement.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_model(
    panel: &ExperiencePanel,
    family: &str,
    power: f64,
    dispersion: &str,
    blend: &str,
    complement: &str,
    complement_features: &[String],
    z_features: &[String],
    decay: &[String],
    weight_exponent: f64,
    prior_preset: &str,
    prior_keys: &[String],
    prior_means: &[f64],
    prior_sds: &[f64],
    bound_classes: &[String],
    bound_lower: &[f64],
    bound_upper: &[f64],
    fixed_names: &[String],
    fixed_values: &[f64],
    fixed_complement: &[f64],
    n_starts: f64,
    seed: f64,
    tolerance: f64,
    max_iterations: f64,
) -> Result<LogisticCredibility> {
    let bands = &panel.standardization().exposure_band_names;
    let blend = Blend::NAMES
        .iter()
        .find_map(|&(k, v)| (k == blend).then_some(v))
        .ok_or_else(|| unknown_name("blend", blend, Blend::NAMES))?;
    let complement = match complement {
        "loglinear" => Complement::LogLinear(parse_design(complement_features, bands)?),
        "fixed" => {
            if fixed_complement.is_empty() {
                return Err(Error::Other(
                    "complement = \"fixed\" needs fixed_complement, one value per panel row".into(),
                ));
            }
            Complement::Fixed(fixed_complement.to_vec())
        }
        other => {
            return Err(Error::Other(format!(
                "complement must be \"loglinear\" or \"fixed\", got {other:?}"
            )));
        }
    };
    let decay = match decay {
        [] => None,
        [one] if FeatureDesign::DECAY_PRESETS.contains(&one.as_str()) => {
            FeatureDesign::decay_preset(one, bands.len()).map_err(to_r)?
        }
        names => Some(parse_design(names, bands)?),
    };
    let mut priors = if prior_preset.is_empty() {
        LogisticCredibilityPriors::none()
    } else {
        LogisticCredibilityPriors::preset(prior_preset).map_err(to_r)?
    };
    if prior_keys.len() != prior_means.len() || prior_keys.len() != prior_sds.len() {
        return Err(Error::Other(
            "prior keys, means and sds must have the same length".into(),
        ));
    }
    let mut shape = None;
    let mut shape_gamma = None;
    for ((key, &mean), &sd) in prior_keys.iter().zip(prior_means).zip(prior_sds) {
        let unset = mean.is_nan() && sd.is_nan();
        if key == "log_shape_gamma" {
            // c(shape, rate) of a gamma prior on exp(log_shape).
            shape_gamma = Some((!unset).then_some((mean, sd)));
            continue;
        }
        let prior = if unset {
            None
        } else {
            Some(NormalPrior::new(mean, sd))
        };
        if key == "log_shape" {
            shape = Some(prior);
        } else {
            priors.set(key, prior);
        }
    }
    priors
        .set_named_shape_priors(shape, shape_gamma)
        .map_err(to_r)?;
    let mut bounds = LogisticCredibilityBounds::default();
    if bound_classes.len() != bound_lower.len() || bound_classes.len() != bound_upper.len() {
        return Err(Error::Other(
            "bounds must give a lower and an upper value per class".into(),
        ));
    }
    for ((class, &lo), &hi) in bound_classes.iter().zip(bound_lower).zip(bound_upper) {
        bounds.set(class, (lo, hi)).map_err(to_r)?;
    }
    if fixed_names.len() != fixed_values.len() {
        return Err(Error::Other("fixed must be a named numeric vector".into()));
    }
    let family =
        LikelihoodFamily::parse(family, (!power.is_nan()).then_some(power)).map_err(to_r)?;
    let dispersion = Dispersion::parse(dispersion).map_err(to_r)?;
    let mut model = LogisticCredibility::new()
        .family(family)
        .dispersion(dispersion)
        .blend(blend)
        .complement(complement)
        .z_features(parse_design(z_features, bands)?)
        .decay_features(decay)
        .weight_exponent(weight_exponent)
        .priors(priors)
        .bounds(bounds)
        .starts(whole(n_starts, "n_starts")? as usize, whole(seed, "seed")?);
    model.fixed = fixed_names
        .iter()
        .cloned()
        .zip(fixed_values.iter().copied())
        .collect();
    model.tolerance = tolerance;
    model.max_iterations = whole(max_iterations, "max_iterations")? as usize;
    Ok(model)
}

pub(crate) fn components_list(c: &CredibilityComponents) -> List {
    list!(
        z = c.z.clone(),
        complement = c.complement.clone(),
        experience = c.experience.clone(),
        decay = c.decay.clone(),
        rate = c.rate.clone(),
        absolute_rate = c.absolute_rate.clone(),
        implied_k = c.implied_k.clone(),
        effective_lookback = c.effective_lookback.clone(),
        mean_memory = c.mean_memory.clone()
    )
}

fn starts_list(starts: &[FitStart]) -> List {
    list!(
        kind = starts.iter().map(|s| s.kind.clone()).collect::<Vec<_>>(),
        objective = starts.iter().map(|s| s.objective).collect::<Vec<_>>(),
        converged = starts.iter().map(|s| s.converged).collect::<Vec<_>>(),
        iterations = starts
            .iter()
            .map(|s| s.iterations as f64)
            .collect::<Vec<_>>()
    )
}

pub(crate) fn predictive_list(p: &PredictiveIntervals) -> List {
    list!(
        level = p.level,
        target = p.target,
        mean = p.mean.clone(),
        shape = p.shape.clone(),
        lower = p.lower.clone(),
        upper = p.upper.clone(),
        observed = p.observed.clone()
    )
}

fn band_coverage_list(bands: &[BandCoverage]) -> List {
    list!(
        band = bands.iter().map(|b| b.band.clone()).collect::<Vec<_>>(),
        n = bands.iter().map(|b| b.n as f64).collect::<Vec<_>>(),
        covered = bands.iter().map(|b| b.covered as f64).collect::<Vec<_>>(),
        rate = bands.iter().map(|b| b.rate).collect::<Vec<_>>()
    )
}

pub(crate) fn coverage_list(c: &PredictiveCoverage) -> List {
    list!(
        level = c.level,
        n = c.n as f64,
        covered = c.covered as f64,
        rate = c.rate,
        bands = band_coverage_list(&c.bands)
    )
}

fn profile_list(p: &ProfileInterval) -> List {
    list!(
        name = p.name.clone(),
        estimate = p.estimate,
        level = p.level,
        lower = p.lower,
        upper = p.upper,
        lower_open = p.lower_open,
        upper_open = p.upper_open,
        weighted = p.weighted,
        evaluations = p.evaluations as f64
    )
}

fn lr_list(t: LikelihoodRatioTest) -> List {
    list!(
        statistic = t.statistic,
        df = t.df as f64,
        p_value = t.p_value,
        weighted = t.weighted,
        boundary = t.boundary
    )
}

/// Handle to a [`LogisticCredibilityFit`] kept on the R side for
/// `logistic_credibility_predict()` and `logistic_credibility_lrt()`.
#[extendr]
pub(crate) struct LogisticCredibilityFitPtr {
    pub(crate) inner: LogisticCredibilityFit,
}

#[extendr]
impl LogisticCredibilityFitPtr {
    fn values(&self) -> List {
        let f = &self.inner;
        let p = f.params().len();
        let (a, b) = f.raw_z_coefficients().unwrap_or((f64::NAN, f64::NAN));
        let (phi0, phi1) = f.dispersion_coefficients().unwrap_or((f64::NAN, f64::NAN));
        let family = f.model().family;
        list!(
            family = family.name(),
            power = family.power().unwrap_or(f64::NAN),
            dispersion = f.model().dispersion.name(),
            dispersion_coefficients = vec![phi0, phi1],
            names = f.names().to_vec(),
            params = f.params().to_vec(),
            standard_errors = f.standard_errors(),
            model_standard_errors = f.model_standard_errors(),
            covariance = row_major(f.covariance(), p),
            fixed = f.fixed().to_vec(),
            at_bound = f.at_bound().to_vec(),
            log_likelihood = f.log_likelihood(),
            log_prior = f.log_prior(),
            log_posterior = f.log_posterior(),
            n_obs = f.n_obs() as f64,
            n_accounts = f.n_accounts() as f64,
            n_estimated = f.n_estimated() as f64,
            converged = f.converged(),
            iterations = f.iterations() as f64,
            gradient_norm = f.gradient_norm(),
            raw_z_coefficients = vec![a, b],
            starts = starts_list(f.starts()),
            components = components_list(f.components())
        )
    }

    fn predict(&self, panel: &ExperiencePanelPtr, fixed_complement: &[f64]) -> Result<List> {
        let fc = (!fixed_complement.is_empty()).then_some(fixed_complement);
        let c = self.inner.predict(&panel.inner, fc).map_err(to_r)?;
        Ok(components_list(&c))
    }

    fn predictive(
        &self,
        panel: &ExperiencePanelPtr,
        level: f64,
        fixed_complement: &[f64],
    ) -> Result<List> {
        let fc = (!fixed_complement.is_empty()).then_some(fixed_complement);
        let p = self
            .inner
            .predictive(&panel.inner, level, fc)
            .map_err(to_r)?;
        Ok(predictive_list(&p))
    }

    fn predictive_quantiles(
        &self,
        panel: &ExperiencePanelPtr,
        probs: &[f64],
        fixed_complement: &[f64],
    ) -> Result<Vec<f64>> {
        let fc = (!fixed_complement.is_empty()).then_some(fixed_complement);
        self.inner
            .predictive_quantiles(&panel.inner, probs, fc)
            .map_err(to_r)
    }

    fn coverage(
        &self,
        panel: &ExperiencePanelPtr,
        rows: Logicals,
        level: f64,
        fixed_complement: &[f64],
    ) -> Result<List> {
        let rows: Vec<bool> = rows
            .iter()
            .map(|b| {
                if b.is_na() {
                    Err(Error::Other("rows must not contain NA".into()))
                } else {
                    Ok(b.is_true())
                }
            })
            .collect::<Result<_>>()?;
        let fc = (!fixed_complement.is_empty()).then_some(fixed_complement);
        let c = self
            .inner
            .coverage(&panel.inner, &rows, level, fc)
            .map_err(to_r)?;
        Ok(coverage_list(&c))
    }

    fn profile(&self, panel: &ExperiencePanelPtr, name: &str, level: f64) -> Result<List> {
        let p = self
            .inner
            .profile_interval(&panel.inner, name, level)
            .map_err(to_r)?;
        Ok(profile_list(&p))
    }

    fn lrt(&self, restricted: &LogisticCredibilityFitPtr) -> Result<List> {
        let t = self
            .inner
            .likelihood_ratio_test(&restricted.inner)
            .map_err(to_r)?;
        Ok(lr_list(t))
    }
}

#[extendr]
#[allow(clippy::too_many_arguments)]
fn logistic_credibility_rust(
    panel: &ExperiencePanelPtr,
    family: &str,
    power: f64,
    dispersion: &str,
    blend: &str,
    complement: &str,
    complement_features: Vec<String>,
    z_features: Vec<String>,
    decay: Vec<String>,
    weight_exponent: f64,
    prior_preset: &str,
    prior_keys: Vec<String>,
    prior_means: &[f64],
    prior_sds: &[f64],
    bound_classes: Vec<String>,
    bound_lower: &[f64],
    bound_upper: &[f64],
    fixed_names: Vec<String>,
    fixed_values: &[f64],
    fixed_complement: &[f64],
    n_starts: f64,
    seed: f64,
    tolerance: f64,
    max_iterations: f64,
) -> Result<LogisticCredibilityFitPtr> {
    let model = build_model(
        &panel.inner,
        family,
        power,
        dispersion,
        blend,
        complement,
        &complement_features,
        &z_features,
        &decay,
        weight_exponent,
        prior_preset,
        &prior_keys,
        prior_means,
        prior_sds,
        &bound_classes,
        bound_lower,
        bound_upper,
        &fixed_names,
        fixed_values,
        fixed_complement,
        n_starts,
        seed,
        tolerance,
        max_iterations,
    )?;
    let inner = model.fit(&panel.inner).map_err(to_r)?;
    Ok(LogisticCredibilityFitPtr { inner })
}

#[extendr]
#[allow(clippy::too_many_arguments)]
fn logistic_credibility_evaluate_rust(
    panel: &ExperiencePanelPtr,
    params: &[f64],
    family: &str,
    power: f64,
    dispersion: &str,
    blend: &str,
    complement: &str,
    complement_features: Vec<String>,
    z_features: Vec<String>,
    decay: Vec<String>,
    weight_exponent: f64,
    fixed_complement: &[f64],
) -> Result<List> {
    let model = build_model(
        &panel.inner,
        family,
        power,
        dispersion,
        blend,
        complement,
        &complement_features,
        &z_features,
        &decay,
        weight_exponent,
        "",
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        fixed_complement,
        1.0,
        0.0,
        1e-8,
        1.0,
    )?;
    let names = model.parameter_names(&panel.inner);
    let ll = model.log_likelihood(&panel.inner, params).map_err(to_r)?;
    let c = model.components(&panel.inner, params, None).map_err(to_r)?;
    Ok(list!(
        names = names,
        log_likelihood = ll,
        components = components_list(&c)
    ))
}

extendr_module! {
    mod logistic_credibility;
    impl ExperiencePanelPtr;
    impl LogisticCredibilityFitPtr;
    fn experience_panel_rust;
    fn weighted_mse_rust;
    fn calibration_slope_rust;
    fn score_predictions_rust;
    fn logistic_credibility_rust;
    fn logistic_credibility_evaluate_rust;
}

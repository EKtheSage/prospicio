//! The joint gamma fit of logistic credibility with temporal decay (Morris
//! 2026, Sections 2 and 2.1; issue #1234).
//!
//! For each estimation row `(i, t)` of an [`ExperiencePanel`] the model
//! predicts the next-period response from three per-account numbers:
//!
//! - the credibility weight `Z_it = Λ(z · x^Z_it)` (`Z = 0` by a branch when
//!   the lookback exposure `Ẽ_it` is zero, never through `ln 0`);
//! - the complement `μ_it`, either supplied per row ([`Complement::Fixed`]) or
//!   estimated as `exp(c · x^μ_it)` ([`Complement::LogLinear`]);
//! - the exponentially decayed experience
//!   `f_it = Σ_k λ_it^(k-1) E_{i,t-k} y_{i,t-k} / Σ_k λ_it^(k-1) E_{i,t-k}`
//!   with `logit(λ_it) = d · x^λ_it` (or `λ = 1` without a decay design).
//!
//! The rate is the arithmetic blend `(1 - Z) μ + Z f` or the geometric blend
//! `μ^(1 - Z) f^Z` of the same decayed rate `f` (floored at `1e-8` before its
//! logarithm), and is
//! the mean of the likelihood (#1234's gamma by default). The default
//! objective is `Σ w_it ln Gamma(y_it; shape, shape / rate_it) + ln p(θ)`
//! with one common `log_shape` and case weights
//! `w_it = E_it^ω / mean_train(E^ω)`, normalised to mean 1 on the training
//! rows (not `Family`'s precision weights). Without priors the fit is maximum
//! likelihood; with [`LogisticCredibilityPriors`] it is the posterior mode
//! (MAP).
//!
//! #1235 adds the other likelihoods of Morris (2026), Section 2.5
//! ([`LikelihoodFamily`]): the Tweedie of a given power `1 < p < 2` for loss
//! ratios with zero years, and the Poisson and negative binomial for claim
//! counts, whose mean is `E_it · rate_it` (times the period mean when the
//! panel is calendar-normalised) and whose rows have unit weight; the
//! dispersion sub-model `log_shape_it = φ0 + φ1 ln E_it` ([`Dispersion`]);
//! the predictive distribution of a row at the fitted parameters with its
//! held-out coverage; and profile-likelihood intervals.

use std::collections::{BTreeMap, BTreeSet};

use prospicio_core::{Error, Result, StreamRng};
use prospicio_math::linalg::{cholesky, cholesky_inverse, cholesky_solve};
use prospicio_math::special::{digamma, gamma_inc, ln_gamma, norm_quantile};
use prospicio_prob::{Counting, Distribution, Gamma, NegativeBinomial, Poisson, Tweedie};

use super::{CalendarNormalization, ExperiencePanel, PanelStandardization};

/// Floor on the mean inside the gamma likelihood and its gradient only, as in
/// the companion code (`1e-8`); the reported rates and components are never
/// floored.
const MEAN_FLOOR: f64 = 1e-8;
/// Floor on the decayed historical rate `R` before its logarithm in the
/// geometric blend (`1e-8`, the companion code's floor): an account whose
/// lookback years all have zero losses has `R = 0` and would otherwise give
/// `ln 0` (Morris 2026, Section 2.1: the geometric form fails when every
/// lookback year has zero losses, and the experience must be floored).
const LOG_FLOOR: f64 = 1e-8;
/// Share of the decay weight that [`CredibilityComponents::effective_lookback`]
/// covers (Morris 2026, Section 2.3: `τ = 0.90`).
const LOOKBACK_COVERAGE: f64 = 0.9;

/// How the complement and the decayed experience are blended into the rate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Blend {
    /// `rate = (1 - Z) μ + Z f`, with `f` the decayed exposure-weighted mean
    /// of the lag responses (Morris 2026, equation 1).
    #[default]
    Arithmetic,
    /// `rate = exp((1 - Z) ln μ + Z ln R) = μ^(1 - Z) R^Z`, with `R` the same
    /// decayed exposure-weighted arithmetic rate as the arithmetic blend's
    /// (Morris 2026, Sections 2.1 and 2.4, equation 7), the logarithm taken
    /// after averaging, and `R` floored at `1e-8` before it. The pinned
    /// companion code instead averages the logarithms of the floored lag rates
    /// (a geometric mean of the lags), which is not the paper's definition.
    Geometric,
}

impl Blend {
    /// Canonical names used by the bindings.
    pub const NAMES: &[(&str, Self)] = &[
        ("arithmetic", Self::Arithmetic),
        ("geometric", Self::Geometric),
    ];

    /// Canonical name.
    pub fn name(self) -> &'static str {
        match self {
            Self::Arithmetic => "arithmetic",
            Self::Geometric => "geometric",
        }
    }

    /// Parses a canonical name.
    pub fn parse(name: &str) -> Result<Self> {
        Self::NAMES
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, b)| *b)
            .ok_or_else(|| {
                Error::Data(format!(
                    "unknown blend {name:?}; use \"arithmetic\" or \"geometric\""
                ))
            })
    }
}

/// The likelihood of the response given the rate (Morris 2026, Section 2.5;
/// #1235). The gamma and Tweedie model the panel's response (a loss ratio or
/// rate on the modelling scale) with mean `rate`; the Poisson and negative
/// binomial model the claim count `N` of an [`ExperienceInput::Count`]
/// panel with mean `E · rate` (times the period mean of a calendar-normalised
/// panel).
///
/// [`ExperienceInput::Count`]: super::ExperienceInput::Count
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum LikelihoodFamily {
    /// Gamma with shape `exp(log_shape)` and mean `rate` (#1234; positive
    /// responses only).
    #[default]
    Gamma,
    /// Tweedie (compound Poisson-gamma) with mean `rate`, the given power
    /// `1 < p < 2` and dispersion `φ = exp(-log_shape)`, so that the variance
    /// is `φ rate^p` and at `p = 2` the parameter is the gamma's `log_shape`.
    /// It allows zero responses (Dunn and Smyth's series density).
    Tweedie {
        /// The variance power, `1 < p < 2`, given and not estimated.
        power: f64,
    },
    /// Poisson counts with mean `E · rate`; no dispersion parameter.
    Poisson,
    /// Negative binomial counts with mean `m = E · rate` and size
    /// `k = exp(log_shape)`, so `Var N = m + m² / k`.
    NegativeBinomial,
}

impl LikelihoodFamily {
    /// Canonical names used by the bindings (the Tweedie also needs a power).
    pub const NAMES: &[&str] = &["gamma", "tweedie", "poisson", "negative_binomial"];

    /// Canonical name.
    pub fn name(self) -> &'static str {
        match self {
            Self::Gamma => "gamma",
            Self::Tweedie { .. } => "tweedie",
            Self::Poisson => "poisson",
            Self::NegativeBinomial => "negative_binomial",
        }
    }

    /// Parses a canonical name; `power` is required for `"tweedie"` and
    /// refused otherwise.
    pub fn parse(name: &str, power: Option<f64>) -> Result<Self> {
        let family = match (name, power) {
            ("gamma", None) => Self::Gamma,
            ("tweedie", Some(power)) => Self::Tweedie { power },
            ("tweedie", None) => {
                return Err(Error::Data(
                    "the Tweedie family needs its power, 1 < p < 2".into(),
                ));
            }
            ("poisson", None) => Self::Poisson,
            ("negative_binomial", None) => Self::NegativeBinomial,
            (n, Some(_)) if Self::NAMES.contains(&n) => {
                return Err(Error::Data(format!(
                    "a power applies only to the Tweedie family, not {n:?}"
                )));
            }
            (other, _) => {
                return Err(Error::Data(format!(
                    "unknown family {other:?}; use one of {:?}",
                    Self::NAMES
                )));
            }
        };
        Ok(family)
    }

    /// The Tweedie power (`None` for the other families).
    pub fn power(self) -> Option<f64> {
        match self {
            Self::Tweedie { power } => Some(power),
            _ => None,
        }
    }

    /// Whether the family models claim counts (Poisson, negative binomial).
    pub fn is_count(self) -> bool {
        matches!(self, Self::Poisson | Self::NegativeBinomial)
    }

    /// Whether the family has a dispersion (`log_shape`) parameter.
    pub fn has_dispersion(self) -> bool {
        !matches!(self, Self::Poisson)
    }
}

/// The dispersion sub-model (Morris 2026, Section 2.5.2; #1235).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Dispersion {
    /// One `log_shape` for every row (#1234).
    #[default]
    Constant,
    /// `log_shape_it = φ0 + φ1 ln E_it` on the raw (unstandardised)
    /// exposure. The parameters are `log_shape`, the log shape at the
    /// training mean `m` of `ln E` (so the default `log_shape` box suits it),
    /// and `log_shape.log_exposure`, the raw slope `φ1`; the paper's
    /// intercept is `φ0 = log_shape - φ1 m`
    /// ([`LogisticCredibilityFit::dispersion_coefficients`]). For the gamma
    /// the shape is the
    /// inverse squared coefficient of variation, so `φ1 = 1` is the
    /// Bühlmann-Straub variance assumption `Var ∝ 1 / E` and `φ1 = 0` a
    /// constant coefficient of variation; for the Tweedie `φ = exp(-log_shape)`
    /// and for the negative binomial the size `k = exp(log_shape)`. Not
    /// available for the Poisson, which has no dispersion.
    ByExposure,
}

impl Dispersion {
    /// Canonical names used by the bindings.
    pub const NAMES: &[(&str, Self)] = &[
        ("constant", Self::Constant),
        ("by_exposure", Self::ByExposure),
    ];

    /// Canonical name.
    pub fn name(self) -> &'static str {
        match self {
            Self::Constant => "constant",
            Self::ByExposure => "by_exposure",
        }
    }

    /// Parses a canonical name.
    pub fn parse(name: &str) -> Result<Self> {
        Self::NAMES
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, d)| *d)
            .ok_or_else(|| {
                Error::Data(format!(
                    "unknown dispersion {name:?}; use \"constant\" or \"by_exposure\""
                ))
            })
    }
}

/// A row feature of an [`ExperiencePanel`] used in a [`FeatureDesign`]. All
/// continuous features are on the panel's training-standardised scale, so a
/// fitted model scores new rows with the training constants.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CredibilityFeature {
    /// Standardised `ln Ẽ_it` (lookback exposure), the paper's `x_i` for `Z`.
    LogLookbackExposure,
    /// Standardised `ln E_it` (current exposure), the complement's size term.
    LogExposure,
    /// Standardised number of positive-exposure lags `W_it`.
    LagCount,
    /// Standardised number of prior periods of the account.
    PriorPeriods,
    /// Standardised rolling coefficient of variation of the lag ratios
    /// (undefined with fewer than two lags).
    Cv,
    /// Standardised period.
    Period,
    /// Standardised `ln` of the account's mean training exposure (the as-of
    /// mean of its exposures for an account unseen in training), the
    /// continuous-`λ` feature.
    LogAccountMeanExposure,
    /// Indicator of exposure band `k` (`0`-based; terciles `Small`, `Mid`,
    /// `Large`), undefined where the panel assigns no band.
    ExposureBand(usize),
}

impl CredibilityFeature {
    /// Canonical names of the continuous features (bands are `band:<k>` or
    /// `band:<label>`).
    pub const NAMES: &[(&str, Self)] = &[
        ("log_lookback_exposure", Self::LogLookbackExposure),
        ("log_exposure", Self::LogExposure),
        ("lag_count", Self::LagCount),
        ("prior_periods", Self::PriorPeriods),
        ("cv", Self::Cv),
        ("period", Self::Period),
        ("log_account_mean_exposure", Self::LogAccountMeanExposure),
    ];

    /// Parses a feature name: one of [`CredibilityFeature::NAMES`], or
    /// `band:<k>` / `band:<label>` with a `0`-based band index or one of
    /// `band_names` (such as `band:Small`).
    pub fn parse(name: &str, band_names: &[String]) -> Result<Self> {
        if let Some(rest) = name.strip_prefix("band:") {
            if let Some(k) = band_names.iter().position(|b| b == rest) {
                return Ok(Self::ExposureBand(k));
            }
            if let Ok(k) = rest.parse::<usize>() {
                return Ok(Self::ExposureBand(k));
            }
            return Err(Error::Data(format!(
                "unknown exposure band {rest:?} in feature {name:?}; the panel's bands are {band_names:?}"
            )));
        }
        Self::NAMES
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, f)| *f)
            .ok_or_else(|| {
                let known: Vec<&str> = Self::NAMES.iter().map(|(n, _)| *n).collect();
                Error::Data(format!(
                    "unknown credibility feature {name:?}; use one of {known:?} or band:<k>"
                ))
            })
    }

    /// The feature's name, with the band label from `band_names` when known.
    pub fn name(&self, band_names: &[String]) -> String {
        match self {
            Self::ExposureBand(k) => match band_names.get(*k) {
                Some(label) => format!("band:{label}"),
                None => format!("band:{k}"),
            },
            other => Self::NAMES
                .iter()
                .find(|(_, f)| f == other)
                .map(|(n, _)| (*n).to_string())
                .unwrap_or_default(),
        }
    }

    fn values(&self, panel: &ExperiencePanel) -> Vec<f64> {
        match self {
            Self::LogLookbackExposure => panel.log_lookback_exposure_std().to_vec(),
            Self::LogExposure => panel.log_exposure_std().to_vec(),
            Self::LagCount => panel.lag_count_std().to_vec(),
            Self::PriorPeriods => panel.prior_periods_std().to_vec(),
            Self::Cv => panel.cv_std().to_vec(),
            Self::Period => panel.period_std().to_vec(),
            Self::LogAccountMeanExposure => panel.log_account_mean_exposure_std().to_vec(),
            Self::ExposureBand(k) => panel
                .exposure_band_indices()
                .iter()
                .map(|b| match b {
                    Some(b) if b == k => 1.0,
                    Some(_) => 0.0,
                    None => f64::NAN,
                })
                .collect(),
        }
    }
}

/// A linear predictor's design: an optional intercept and a list of panel
/// features, each with one coefficient.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FeatureDesign {
    /// Whether the design has an intercept column.
    pub intercept: bool,
    /// The feature columns, in coefficient order after the intercept.
    pub features: Vec<CredibilityFeature>,
}

impl FeatureDesign {
    /// A design from an intercept flag and features.
    pub fn new(intercept: bool, features: Vec<CredibilityFeature>) -> Self {
        Self {
            intercept,
            features,
        }
    }

    /// The intercept alone: a scalar `λ`, a flat complement or a constant `Z`.
    pub fn intercept_only() -> Self {
        Self::new(true, Vec::new())
    }

    /// One free level per exposure band and no intercept: the paper's
    /// tercile `λ` with `bands = 3`.
    pub fn exposure_bands(bands: usize) -> Self {
        Self::new(
            false,
            (0..bands).map(CredibilityFeature::ExposureBand).collect(),
        )
    }

    /// Parses names: `"intercept"` adds the intercept, any other name is a
    /// [`CredibilityFeature`] (see [`CredibilityFeature::parse`]).
    pub fn parse<S: AsRef<str>>(names: &[S], band_names: &[String]) -> Result<Self> {
        let mut design = Self::new(false, Vec::new());
        for name in names {
            let name = name.as_ref();
            if name == "intercept" {
                design.intercept = true;
            } else {
                design
                    .features
                    .push(CredibilityFeature::parse(name, band_names)?);
            }
        }
        Ok(design)
    }

    /// Names of the decay presets accepted by [`FeatureDesign::decay_preset`].
    pub const DECAY_PRESETS: &[&str] = &["none", "scalar", "continuous", "bands"];

    /// A decay design by name: `"none"` (`λ = 1`, so `None`), `"scalar"` (an
    /// intercept), `"continuous"` (an intercept and
    /// `log_account_mean_exposure`, the paper's continuous `λ`) or `"bands"`
    /// (one level per exposure band, the paper's tercile `λ` with `bands = 3`).
    pub fn decay_preset(name: &str, bands: usize) -> Result<Option<Self>> {
        match name {
            "none" => Ok(None),
            "scalar" => Ok(Some(Self::intercept_only())),
            "continuous" => Ok(Some(Self::new(
                true,
                vec![CredibilityFeature::LogAccountMeanExposure],
            ))),
            "bands" => Ok(Some(Self::exposure_bands(bands))),
            other => Err(Error::Data(format!(
                "unknown decay design {other:?}; use one of {:?} or a list of feature names",
                Self::DECAY_PRESETS
            ))),
        }
    }

    /// Number of coefficients.
    pub fn len(&self) -> usize {
        usize::from(self.intercept) + self.features.len()
    }

    /// Whether the design has no coefficient.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Names in coefficient order: `"intercept"`, then each feature's name.
    pub fn names(&self, band_names: &[String]) -> Vec<String> {
        let mut out = Vec::with_capacity(self.len());
        if self.intercept {
            out.push("intercept".to_string());
        }
        out.extend(self.features.iter().map(|f| f.name(band_names)));
        out
    }

    /// Whether each coefficient is a level (the intercept, or a band
    /// indicator in a design without an intercept) rather than a slope.
    fn levels(&self) -> Vec<bool> {
        let mut out = Vec::with_capacity(self.len());
        if self.intercept {
            out.push(true);
        }
        out.extend(
            self.features
                .iter()
                .map(|f| !self.intercept && matches!(f, CredibilityFeature::ExposureBand(_))),
        );
        out
    }

    /// Row-major `n × len` design matrix.
    fn matrix(&self, panel: &ExperiencePanel) -> Vec<f64> {
        let n = panel.n_rows();
        let p = self.len();
        let mut out = vec![0.0; n * p];
        let mut col = 0;
        if self.intercept {
            for i in 0..n {
                out[i * p] = 1.0;
            }
            col = 1;
        }
        for f in &self.features {
            for (i, v) in f.values(panel).into_iter().enumerate() {
                out[i * p + col] = v;
            }
            col += 1;
        }
        out
    }
}

/// The complement `μ_it` that the credibility weight shrinks toward.
#[derive(Debug, Clone, PartialEq)]
pub enum Complement {
    /// Supplied per row of the fitted panel on the panel's modelling scale
    /// (for example an existing GLM rate divided by the period mean). Each
    /// estimation row needs a finite positive value; [`LogisticCredibilityFit::predict`]
    /// takes the scoring panel's values.
    Fixed(Vec<f64>),
    /// Estimated as `exp(c · x)` on a feature design. The paper's complement
    /// is `exp(α + β · log_exposure)`; [`FeatureDesign::intercept_only`] gives
    /// a flat (market-mean) complement.
    LogLinear(FeatureDesign),
}

impl Default for Complement {
    fn default() -> Self {
        Self::LogLinear(FeatureDesign::new(
            true,
            vec![CredibilityFeature::LogExposure],
        ))
    }
}

/// A normal prior `N(mean, sd)` on one parameter.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NormalPrior {
    /// Prior mean.
    pub mean: f64,
    /// Prior standard deviation (finite, positive).
    pub sd: f64,
}

impl NormalPrior {
    /// `N(mean, sd)`.
    pub fn new(mean: f64, sd: f64) -> Self {
        Self { mean, sd }
    }

    fn log_density(&self, x: f64) -> (f64, f64) {
        let z = (x - self.mean) / self.sd;
        (
            -0.5 * z * z - self.sd.ln() - 0.5 * (2.0 * std::f64::consts::PI).ln(),
            -z / self.sd,
        )
    }
}

/// Normal priors on the parameters, by parameter class, with optional
/// overrides by parameter name. `None` everywhere is maximum likelihood.
///
/// The classes follow the companion code: the complement's intercept (`α`)
/// and slopes (`β`), `Z`'s intercept (`a_Z`) and slopes (`b_Z`), `log_shape`,
/// and the decay design's levels (an intercept, or each band's logit in a
/// band design without intercept) and slopes.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct LogisticCredibilityPriors {
    /// Prior on the complement intercept `α`.
    pub complement_intercept: Option<NormalPrior>,
    /// Prior on each complement slope (`β`).
    pub complement_slope: Option<NormalPrior>,
    /// Prior on `Z`'s intercept `a_Z`.
    pub z_intercept: Option<NormalPrior>,
    /// Prior on each of `Z`'s slopes (`b_Z`).
    pub z_slope: Option<NormalPrior>,
    /// Prior on `log_shape` (`φ0` under [`Dispersion::ByExposure`]).
    pub log_shape: Option<NormalPrior>,
    /// A gamma prior `Gamma(a, rate b)` on the natural shape `exp(log_shape)`
    /// (the gamma shape, the negative binomial's size, or `1/φ` for the
    /// Tweedie), applied on the `log_shape` coordinate with its Jacobian:
    /// `ln p(s) = a s - b e^s + a ln b - ln Γ(a)`. It is brms's default prior
    /// on a gamma's shape, `Gamma(0.01, 0.01)`, which
    /// [`LogisticCredibilityPriors::listing_2`] sets. It acts on the
    /// parameter named `log_shape` only, and excludes a normal prior there
    /// (class `log_shape` or an override named `log_shape`).
    pub log_shape_gamma: Option<(f64, f64)>,
    /// Prior on the dispersion slope `log_shape.log_exposure` (`φ1`, under
    /// [`Dispersion::ByExposure`]).
    pub log_shape_slope: Option<NormalPrior>,
    /// Prior on each decay level (logit of `λ`).
    pub decay_level: Option<NormalPrior>,
    /// Prior on each decay slope.
    pub decay_slope: Option<NormalPrior>,
    /// Priors by parameter name (as [`LogisticCredibility::parameter_names`]
    /// gives them), taking precedence over the classes.
    pub overrides: BTreeMap<String, NormalPrior>,
}

impl LogisticCredibilityPriors {
    /// Names of the presets accepted by [`LogisticCredibilityPriors::preset`].
    pub const PRESETS: &[&str] = &["none", "listing_2", "listing_4", "companion_map"];

    /// No priors: maximum likelihood.
    pub fn none() -> Self {
        Self::default()
    }

    /// Morris (2026) Appendix G, Listing 2 (the brms fit): `α, β ~ N(0, 0.3)`,
    /// `a_Z ~ N(-0.5, 1)`, `b_Z ~ N(0.5, 0.5)`, each decay logit `N(0, 1.5)`.
    /// The listing leaves the gamma shape at brms's default prior,
    /// `Gamma(0.01, 0.01)` on the shape itself, so this preset puts that
    /// prior on `exp(log_shape)` ([`LogisticCredibilityPriors::log_shape_gamma`],
    /// with its Jacobian on `log_shape`) and no normal prior on `log_shape`;
    /// the dispersion slope `log_shape.log_exposure`, which the listing does
    /// not have, gets none. Decay slopes, which the listing does not have
    /// either, get `N(0, 1.5)`.
    pub fn listing_2() -> Self {
        Self {
            complement_intercept: Some(NormalPrior::new(0.0, 0.3)),
            complement_slope: Some(NormalPrior::new(0.0, 0.3)),
            z_intercept: Some(NormalPrior::new(-0.5, 1.0)),
            z_slope: Some(NormalPrior::new(0.5, 0.5)),
            log_shape: None,
            log_shape_gamma: Some((0.01, 0.01)),
            log_shape_slope: None,
            decay_level: Some(NormalPrior::new(0.0, 1.5)),
            decay_slope: Some(NormalPrior::new(0.0, 1.5)),
            overrides: BTreeMap::new(),
        }
    }

    /// Morris (2026) Appendix G, Listing 4 (MAP): `N(0, 1)` on every
    /// parameter except `log_shape ~ N(2, 1)`.
    pub fn listing_4() -> Self {
        let unit = Some(NormalPrior::new(0.0, 1.0));
        Self {
            complement_intercept: unit,
            complement_slope: unit,
            z_intercept: unit,
            z_slope: unit,
            log_shape: Some(NormalPrior::new(2.0, 1.0)),
            log_shape_gamma: None,
            log_shape_slope: None,
            decay_level: unit,
            decay_slope: unit,
            overrides: BTreeMap::new(),
        }
    }

    /// The companion code's Python MAP fits (`credibility.py`,
    /// `_log_prior_scalar`): Listing 4 with `N(0, 1.5)` on the decay logits.
    pub fn companion_map() -> Self {
        Self {
            decay_level: Some(NormalPrior::new(0.0, 1.5)),
            decay_slope: Some(NormalPrior::new(0.0, 1.5)),
            ..Self::listing_4()
        }
    }

    /// A preset by name (one of [`LogisticCredibilityPriors::PRESETS`]).
    pub fn preset(name: &str) -> Result<Self> {
        match name {
            "none" => Ok(Self::none()),
            "listing_2" => Ok(Self::listing_2()),
            "listing_4" => Ok(Self::listing_4()),
            "companion_map" => Ok(Self::companion_map()),
            other => Err(Error::Data(format!(
                "unknown prior preset {other:?}; use one of {:?}",
                Self::PRESETS
            ))),
        }
    }

    /// Names of the parameter classes accepted by [`LogisticCredibilityPriors::set`]
    /// and [`LogisticCredibilityBounds::set`].
    pub const CLASSES: &[&str] = &[
        "complement_intercept",
        "complement_slope",
        "z_intercept",
        "z_slope",
        "log_shape",
        "log_shape_slope",
        "decay_level",
        "decay_slope",
    ];

    /// Sets (or with `None` removes) the prior of a class (one of
    /// [`LogisticCredibilityPriors::CLASSES`]) or, for any other key, of the
    /// parameter with that name.
    /// Setting `log_shape` (the class or the parameter name) replaces any
    /// [`LogisticCredibilityPriors::log_shape_gamma`] prior.
    pub fn set(&mut self, key: &str, prior: Option<NormalPrior>) {
        if key == "log_shape" {
            self.log_shape_gamma = None;
        }
        let slot = match key {
            "complement_intercept" => &mut self.complement_intercept,
            "complement_slope" => &mut self.complement_slope,
            "z_intercept" => &mut self.z_intercept,
            "z_slope" => &mut self.z_slope,
            "log_shape" => &mut self.log_shape,
            "log_shape_slope" => &mut self.log_shape_slope,
            "decay_level" => &mut self.decay_level,
            "decay_slope" => &mut self.decay_slope,
            name => {
                match prior {
                    Some(p) => self.overrides.insert(name.to_string(), p),
                    None => self.overrides.remove(name),
                };
                return;
            }
        };
        *slot = prior;
    }

    /// Adds or replaces the prior on one parameter by name (on `log_shape`,
    /// replacing any [`LogisticCredibilityPriors::log_shape_gamma`] prior).
    pub fn with_prior(mut self, name: &str, prior: NormalPrior) -> Self {
        if name == "log_shape" {
            self.log_shape_gamma = None;
        }
        self.overrides.insert(name.to_string(), prior);
        self
    }

    /// Sets (or with `None` removes) the `Gamma(a, rate b)` prior on the
    /// natural shape ([`LogisticCredibilityPriors::log_shape_gamma`]),
    /// replacing any normal prior on `log_shape`, by class or by name.
    pub fn set_log_shape_gamma(&mut self, prior: Option<(f64, f64)>) {
        if prior.is_some() {
            self.log_shape = None;
            self.overrides.remove("log_shape");
        }
        self.log_shape_gamma = prior;
    }

    /// Applies the explicitly named shape priors to a preset. Each outer
    /// option records whether the key was supplied, including an explicit null.
    /// Supplying both a normal and a gamma prior is an error in any order.
    pub fn set_named_shape_priors(
        &mut self,
        normal: Option<Option<NormalPrior>>,
        gamma: Option<Option<(f64, f64)>>,
    ) -> Result<()> {
        if matches!(normal, Some(Some(_))) && matches!(gamma, Some(Some(_))) {
            return Err(Error::Data(
                "log_shape and log_shape_gamma specify competing priors on the shape; supply one"
                    .into(),
            ));
        }
        if let Some(prior) = normal {
            self.set("log_shape", prior);
        }
        if let Some(prior) = gamma {
            self.set_log_shape_gamma(prior);
        }
        Ok(())
    }

    /// Whether any prior is set.
    pub fn is_empty(&self) -> bool {
        self.complement_intercept.is_none()
            && self.complement_slope.is_none()
            && self.z_intercept.is_none()
            && self.z_slope.is_none()
            && self.log_shape.is_none()
            && self.log_shape_gamma.is_none()
            && self.log_shape_slope.is_none()
            && self.decay_level.is_none()
            && self.decay_slope.is_none()
            && self.overrides.is_empty()
    }

    fn for_class(&self, class: ParamClass) -> Option<NormalPrior> {
        match class {
            ParamClass::ComplementLevel => self.complement_intercept,
            ParamClass::ComplementSlope => self.complement_slope,
            ParamClass::ZLevel => self.z_intercept,
            ParamClass::ZSlope => self.z_slope,
            ParamClass::LogShape => self.log_shape,
            ParamClass::LogShapeSlope => self.log_shape_slope,
            ParamClass::DecayLevel => self.decay_level,
            ParamClass::DecaySlope => self.decay_slope,
        }
    }
}

/// Box bounds on the parameters by class, `(lower, upper)`. The defaults are
/// the companion code's L-BFGS-B boxes; infinite bounds leave a class free.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogisticCredibilityBounds {
    /// Complement intercept `α` (default `[-2, 2]`).
    pub complement_intercept: (f64, f64),
    /// Complement slopes (default `[-1, 1]`).
    pub complement_slope: (f64, f64),
    /// `Z` intercept `a_Z` (default `[-6, 3]`).
    pub z_intercept: (f64, f64),
    /// `Z` slopes (default `[-3, 5]`).
    pub z_slope: (f64, f64),
    /// `log_shape` (default `[-2, 5]`; `φ0` under [`Dispersion::ByExposure`]).
    pub log_shape: (f64, f64),
    /// The dispersion slope `log_shape.log_exposure` (`φ1`, default
    /// `[-3, 3]`).
    pub log_shape_slope: (f64, f64),
    /// Decay levels, the logits of `λ` (default `[-6, 6]`, so
    /// `0.0025 <= λ <= 0.9975`).
    pub decay_level: (f64, f64),
    /// Decay slopes (default `[-5, 5]`).
    pub decay_slope: (f64, f64),
}

impl Default for LogisticCredibilityBounds {
    fn default() -> Self {
        Self {
            complement_intercept: (-2.0, 2.0),
            complement_slope: (-1.0, 1.0),
            z_intercept: (-6.0, 3.0),
            z_slope: (-3.0, 5.0),
            log_shape: (-2.0, 5.0),
            log_shape_slope: (-3.0, 3.0),
            decay_level: (-6.0, 6.0),
            decay_slope: (-5.0, 5.0),
        }
    }
}

impl LogisticCredibilityBounds {
    /// Sets the bounds of a class (one of [`LogisticCredibilityPriors::CLASSES`]).
    pub fn set(&mut self, class: &str, bounds: (f64, f64)) -> Result<()> {
        let slot = match class {
            "complement_intercept" => &mut self.complement_intercept,
            "complement_slope" => &mut self.complement_slope,
            "z_intercept" => &mut self.z_intercept,
            "z_slope" => &mut self.z_slope,
            "log_shape" => &mut self.log_shape,
            "log_shape_slope" => &mut self.log_shape_slope,
            "decay_level" => &mut self.decay_level,
            "decay_slope" => &mut self.decay_slope,
            other => {
                return Err(Error::Data(format!(
                    "unknown parameter class {other:?}; use one of {:?}",
                    LogisticCredibilityPriors::CLASSES
                )));
            }
        };
        *slot = bounds;
        Ok(())
    }

    /// No bounds on any class.
    pub fn unbounded() -> Self {
        let free = (f64::NEG_INFINITY, f64::INFINITY);
        Self {
            complement_intercept: free,
            complement_slope: free,
            z_intercept: free,
            z_slope: free,
            log_shape: free,
            log_shape_slope: free,
            decay_level: free,
            decay_slope: free,
        }
    }

    fn for_class(&self, class: ParamClass) -> (f64, f64) {
        match class {
            ParamClass::ComplementLevel => self.complement_intercept,
            ParamClass::ComplementSlope => self.complement_slope,
            ParamClass::ZLevel => self.z_intercept,
            ParamClass::ZSlope => self.z_slope,
            ParamClass::LogShape => self.log_shape,
            ParamClass::LogShapeSlope => self.log_shape_slope,
            ParamClass::DecayLevel => self.decay_level,
            ParamClass::DecaySlope => self.decay_slope,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParamClass {
    ComplementLevel,
    ComplementSlope,
    ZLevel,
    ZSlope,
    LogShape,
    LogShapeSlope,
    DecayLevel,
    DecaySlope,
}

/// The logistic credibility model of Morris (2026): a specification to fit
/// on an [`ExperiencePanel`].
///
/// The parameter vector is, in order: the complement's coefficients (none for
/// [`Complement::Fixed`]), `Z`'s coefficients, the dispersion (`log_shape`,
/// then `log_shape.log_exposure` under [`Dispersion::ByExposure`]; none for
/// the Poisson), and the decay design's coefficients (none when
/// `decay_features` is `None`, which fixes `λ = 1`).
/// [`LogisticCredibility::parameter_names`] lists them.
///
/// Defaults: the gamma likelihood with constant dispersion, arithmetic blend,
/// complement `exp(α + β · log_exposure)`, `Z` on an intercept and
/// `log_lookback_exposure`, a scalar `λ`, `ω = 1`, no priors, the companion
/// code's bounds, five starts with seed 48.
#[derive(Debug, Clone, PartialEq)]
pub struct LogisticCredibility {
    /// Likelihood of the response (default gamma).
    pub family: LikelihoodFamily,
    /// Dispersion sub-model (default constant).
    pub dispersion: Dispersion,
    /// Arithmetic or geometric blend.
    pub blend: Blend,
    /// Fixed or log-linear complement.
    pub complement: Complement,
    /// Design of `logit(Z)`.
    pub z_features: FeatureDesign,
    /// Design of `logit(λ)`; `None` fixes `λ = 1` (rolling Bühlmann-Straub's
    /// equal weights).
    pub decay_features: Option<FeatureDesign>,
    /// Exponent `ω` of the case weights `E^ω / mean_train(E^ω)` (`1` in the
    /// paper's primary fit, `0` for equal weights) of the gamma and Tweedie
    /// likelihoods. The count likelihoods give every row unit weight, since
    /// the exposure enters their mean (Morris 2026, Section 2.5), and ignore
    /// it.
    pub weight_exponent: f64,
    /// Priors (none: maximum likelihood).
    pub priors: LogisticCredibilityPriors,
    /// Box bounds.
    pub bounds: LogisticCredibilityBounds,
    /// Parameters held at given values, by name (for restricted fits such as
    /// the B-S slope `z.log_lookback_exposure = sd(ln Ẽ)`).
    pub fixed: BTreeMap<String, f64>,
    /// Number of starts (at least 1): the nested Bühlmann-Straub values, the
    /// companion code's starting values, then seeded uniform draws within the
    /// bounds.
    pub n_starts: usize,
    /// Seed of the uniform starts.
    pub seed: u64,
    /// Convergence tolerance on the projected gradient, relative to
    /// `1 + |objective|`.
    pub tolerance: f64,
    /// Newton iterations per start.
    pub max_iterations: usize,
}

impl Default for LogisticCredibility {
    fn default() -> Self {
        Self {
            family: LikelihoodFamily::Gamma,
            dispersion: Dispersion::Constant,
            blend: Blend::Arithmetic,
            complement: Complement::default(),

            z_features: FeatureDesign::new(true, vec![CredibilityFeature::LogLookbackExposure]),
            decay_features: Some(FeatureDesign::intercept_only()),
            weight_exponent: 1.0,
            priors: LogisticCredibilityPriors::none(),
            bounds: LogisticCredibilityBounds::default(),
            fixed: BTreeMap::new(),
            n_starts: 5,
            seed: 48,
            tolerance: 1e-8,
            max_iterations: 200,
        }
    }
}

/// Per-row components of a logistic credibility model on a panel: the three
/// numbers an underwriter sees (`Z`, complement, experience), the decay rate
/// and the rate they produce, with memory measures. All on the panel's
/// modelling scale except `absolute_rate`.
#[derive(Debug, Clone, PartialEq)]
pub struct CredibilityComponents {
    /// Credibility weight `Z` (`0` where the lookback exposure is zero).
    pub z: Vec<f64>,
    /// Complement `μ`.
    pub complement: Vec<f64>,
    /// Decayed experience `f`, the exposure- and decay-weighted arithmetic
    /// rate of the lags, for either blend (unfloored; `NaN` without history).
    pub experience: Vec<f64>,
    /// Decay rate `λ` (`1` without a decay design).
    pub decay: Vec<f64>,
    /// Predicted rate on the modelling scale.
    pub rate: Vec<f64>,
    /// Predicted rate times the row's period mean (`rate` when the panel is
    /// not calendar-normalised).
    pub absolute_rate: Vec<f64>,
    /// Implied Bühlmann-Straub constant `K = Ẽ (1 - Z) / Z` (`NaN` without
    /// history).
    pub implied_k: Vec<f64>,
    /// Effective lookback `ceil(ln 0.1 / ln λ)`, the number of lags carrying
    /// 90% of the decay weight on an unbounded history (at least 1, infinite
    /// at `λ = 1`).
    pub effective_lookback: Vec<f64>,
    /// Mean memory `1 / (1 - λ)` (infinite at `λ = 1`).
    pub mean_memory: Vec<f64>,
}

/// One start of the multi-start search.
#[derive(Debug, Clone, PartialEq)]
pub struct FitStart {
    /// `"nested_bs"`, `"companion"` or `"uniform"`.
    pub kind: String,
    /// Starting parameter vector (all parameters, fixed ones included).
    pub start: Vec<f64>,
    /// Final parameter vector.
    pub estimate: Vec<f64>,
    /// Final objective (log posterior; log-likelihood without priors).
    pub objective: f64,
    /// Whether the projected gradient met the tolerance.
    pub converged: bool,
    /// Newton iterations taken.
    pub iterations: usize,
}

/// A likelihood-ratio comparison of two nested maximum-likelihood fits on the
/// same estimation rows ([`LogisticCredibilityFit::likelihood_ratio_test`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LikelihoodRatioTest {
    /// `2 (ℓ_full - ℓ_restricted)` on the weighted log-likelihoods (a
    /// negative value within the numerical tolerance is reported as 0).
    pub statistic: f64,
    /// Difference in the number of estimated parameters.
    pub df: usize,
    /// Upper tail of `χ²(df)` at the statistic. Approximate when `weighted`
    /// (the weighted objective is a pseudo-likelihood) or `boundary` (the
    /// `χ²` limit does not hold on a boundary; the test is then conservative
    /// for a restriction on the boundary).
    pub p_value: f64,
    /// Whether the case weights differ from 1 (`ω ≠ 0`).
    pub weighted: bool,
    /// Whether an estimated parameter of either fit is at a bound, the
    /// restricted model lies on the full model's bounds, or the restriction
    /// is a limit of the full model (`λ = 1` against a decay unbounded above).
    pub boundary: bool,
}

/// A fitted [`LogisticCredibility`] model.
#[derive(Debug, Clone, PartialEq)]
pub struct LogisticCredibilityFit {
    model: LogisticCredibility,
    names: Vec<String>,
    params: Vec<f64>,
    fixed_mask: Vec<bool>,
    at_bound: Vec<bool>,
    covariance: Vec<f64>,
    model_covariance: Vec<f64>,
    log_likelihood: f64,
    log_prior: f64,
    n_obs: usize,
    n_accounts: usize,
    weight_total: f64,
    converged: bool,
    iterations: usize,
    gradient_norm: f64,
    starts: Vec<FitStart>,
    components: CredibilityComponents,
    standardization: PanelStandardization,
    max_lags: usize,
    calendar_normalization: CalendarNormalization,
    lower: Vec<f64>,
    upper: Vec<f64>,
    estimation: Vec<EstimationRow>,
}

/// What a likelihood-ratio test compares of one estimation row: its identity,
/// response, case weight, history and the panel features the designs read.
#[derive(Debug, Clone, PartialEq)]
struct EstimationRow {
    account: String,
    period: i64,
    /// The observed claim count for count families, or the panel response for rate families.
    response: f64,
    /// Exposure times the calendar normalizer used in the count likelihood.
    count_offset: Option<f64>,
    weight: f64,
    exposure: f64,
    complement: f64,
    lag_exposures: Vec<f64>,
    lag_responses: Vec<f64>,
    features: [f64; 7],
    band: Option<usize>,
    /// The complement and the decayed historical rate at the fit (the rate
    /// `NaN` without history).
    fitted_complement: f64,
    fitted_experience: f64,
    /// The row's design entries of the complement, `Z` and the decay, in
    /// coefficient order, as the fit evaluates them (empty for a fixed
    /// complement or no decay).
    design: [Vec<f64>; 3],
}

/// Whether a linear predictor can take more than one value on a row within
/// a fit's family: whether a free coefficient has a design entry other than
/// exactly 0 there (an undefined entry counts as one). `x` is the row's
/// design entries as the fit evaluates them, in coefficient order, and
/// `free` whether each of the same coefficients is estimated. Fixed
/// coefficients are offsets, so with every free entry 0 the predictor is
/// one constant whatever the free coefficients are.
fn predictor_varies(x: &[f64], free: &[bool]) -> bool {
    x.iter().zip(free).any(|(v, f)| *f && moves(*v))
}

/// Whether a design entry moves its linear predictor with its coefficient:
/// any entry but exactly 0 (an undefined one included). A small nonzero
/// entry still moves it; only an exact 0 is a null direction.
fn moves(entry: f64) -> bool {
    entry != 0.0 || entry.is_nan()
}

/// The index of a part in [`EstimationRow::design`].
fn part_index(part: &str) -> usize {
    match part {
        "complement" => 0,
        "z" => 1,
        _ => 2,
    }
}

/// Relative tolerance of the likelihood-ratio test's row comparison: the same
/// data in another row order differs only by the rounding of sums.
const ROW_TOLERANCE: f64 = 1e-9;

/// Iterations of a profile refit retried after stopping at the model's
/// iteration limit (at least ten times that limit).
const PROFILE_RETRY_ITERATIONS: usize = 2000;

/// The name of the dispersion slope on centred `ln E`.
const SHAPE_SLOPE: &str = "log_shape.log_exposure";

fn close(x: f64, y: f64) -> bool {
    x == y || (x.is_nan() && y.is_nan()) || (x - y).abs() <= ROW_TOLERANCE * x.abs().max(y.abs())
}

fn estimation_rows(
    panel: &ExperiencePanel,
    obj: &Objective<'_>,
    components: &CredibilityComponents,
) -> Vec<EstimationRow> {
    let layout = &obj.layout;
    let counts = obj
        .prep
        .counts
        .as_deref()
        .filter(|_| obj.model.family.is_count());
    let mut rows: Vec<EstimationRow> = obj
        .rows
        .iter()
        .zip(&obj.weights)
        .map(|(&i, &weight)| EstimationRow {
            account: panel.accounts()[i].clone(),
            period: panel.periods()[i],
            response: counts.map_or(obj.prep.response[i], |counts| counts[i]),
            count_offset: counts.map(|_| obj.prep.exposure[i] * obj.prep.period_mean[i]),
            weight,
            exposure: panel.exposure()[i],
            complement: obj
                .prep
                .fixed_complement
                .as_ref()
                .map_or(f64::NAN, |v| v[i]),
            lag_exposures: panel.lag_exposures(i).to_vec(),
            lag_responses: panel.lag_responses(i).to_vec(),
            features: [
                panel.log_exposure_std()[i],
                panel.log_lookback_exposure_std()[i],
                panel.lag_count_std()[i],
                panel.prior_periods_std()[i],
                panel.cv_std()[i],
                panel.period_std()[i],
                panel.log_account_mean_exposure_std()[i],
            ],
            band: panel.exposure_band_indices()[i],
            fitted_complement: components.complement[i],
            fitted_experience: components.experience[i],
            design: [
                obj.prep.xc[i * layout.n_c..(i + 1) * layout.n_c].to_vec(),
                obj.prep.xz[i * layout.n_z..(i + 1) * layout.n_z].to_vec(),
                obj.prep.xd[i * layout.n_d..(i + 1) * layout.n_d].to_vec(),
            ],
        })
        .collect();
    rows.sort_by(|a, b| (&a.account, a.period).cmp(&(&b.account, b.period)));
    rows
}

/// A fit's designs with their parameter-name prefixes.
fn designs(model: &LogisticCredibility) -> [(&'static str, Option<&FeatureDesign>); 3] {
    [
        (
            "complement",
            match &model.complement {
                Complement::LogLinear(d) => Some(d),
                Complement::Fixed(_) => None,
            },
        ),
        ("z", Some(&model.z_features)),
        ("decay", model.decay_features.as_ref()),
    ]
}

impl LogisticCredibilityFit {
    /// Whether the coefficient `name` is fixed (not estimated), and at what.
    fn fixed_at(&self, name: &str) -> Option<f64> {
        self.names
            .iter()
            .position(|n| n == name)
            .filter(|&j| self.fixed_mask[j])
            .map(|j| self.params[j])
    }

    /// Inputs this fit reads and its continuous offsets that contribute zero
    /// on every row where the component acts in either likelihood.
    fn used_inputs(&self, other: &Self) -> ([bool; 7], bool, BTreeSet<String>) {
        let band_names = &self.standardization.exposure_band_names;
        let mut used = [false; 7];
        let mut bands = false;
        let mut zero_offsets = BTreeSet::new();
        for (prefix, design) in designs(&self.model) {
            let Some(design) = design else { continue };
            for (i, feature) in design.features.iter().enumerate() {
                let name = format!("{prefix}.{}", feature.name(band_names));
                if let Some(value) = self.fixed_at(&name) {
                    if value == 0.0 {
                        continue;
                    }
                    if !matches!(feature, CredibilityFeature::ExposureBand(_)) {
                        let col = i + usize::from(design.intercept);
                        let part = part_index(prefix);
                        // Both fits sort estimation rows by account and period.
                        // row_mismatch checks that their keys are identical.
                        let contributes =
                            self.estimation.iter().zip(&other.estimation).any(|(a, b)| {
                                moves(a.design[part][col])
                                    && (self.acts(prefix, a) || other.acts(prefix, b))
                            });
                        if !contributes {
                            zero_offsets.insert(name);
                            continue;
                        }
                    }
                }
                let slot = match feature {
                    CredibilityFeature::LogExposure => 0,
                    CredibilityFeature::LogLookbackExposure => 1,
                    CredibilityFeature::LagCount => 2,
                    CredibilityFeature::PriorPeriods => 3,
                    CredibilityFeature::Cv => 4,
                    CredibilityFeature::Period => 5,
                    CredibilityFeature::LogAccountMeanExposure => 6,
                    CredibilityFeature::ExposureBand(_) => {
                        bands = true;
                        continue;
                    }
                };
                used[slot] = true;
            }
        }
        if let Some(value) = self.fixed_at(SHAPE_SLOPE)
            && value != 0.0
            && !self.shape_slope_moves()
        {
            zero_offsets.insert(SHAPE_SLOPE.to_string());
        }
        (used, bands, zero_offsets)
    }

    /// Whether the dispersion slope's design entry `ln E - m` (with `m` the
    /// training mean of `ln E`, the centre of the dispersion predictor) is
    /// other than exactly 0 on some estimation row: whether the slope can
    /// change any row's shape. With every estimation row at the same
    /// exposure the entry is 0 throughout and the slope is no direction of
    /// the likelihood.
    fn shape_slope_moves(&self) -> bool {
        let centre = self.standardization.log_exposure.mean;
        self.estimation
            .iter()
            .any(|r| moves(r.exposure.ln() - centre))
    }

    /// Whether a part's coefficients can move the mean of an estimation row
    /// somewhere in the fit's family. The complement moves every row
    /// (`Z < 1`). `Z` moves a row with a usable lag (positive exposure and a
    /// finite value), unless the complement and the historical rate are the
    /// same constant on that row throughout the family: then every `Z` gives
    /// that mean (`(1 - Z) μ + Z R` or `μ^(1 - Z) R^Z`, with `R` floored at
    /// `1e-8` in the geometric blend). The complement is constant on the row
    /// when it is fixed or every free coefficient's design entry there is 0
    /// ([`predictor_varies`], on the design as the fit evaluates it, so a
    /// free band column of another band or a free continuous feature at 0
    /// cannot move it); the rate is constant when the usable lags take one
    /// value (in the geometric blend, or all at or below the floor), or the
    /// decay's predictor is constant on the row in the same sense, or there
    /// is no decay. The decay moves a row whose usable lags take two or more
    /// values (in the geometric blend, one of them above the floor), since
    /// otherwise the decayed rate is the same whatever `λ`; a decay level
    /// fixed on such a row still counts, so that the levels of two fits are
    /// compared there. Equality at the fit is used only where both sides are
    /// constants of the family on the row, so it holds throughout it.
    fn acts(&self, part: &str, r: &EstimationRow) -> bool {
        let values: Vec<f64> = r
            .lag_exposures
            .iter()
            .zip(&r.lag_responses)
            .filter(|(e, v)| **e > 0.0 && v.is_finite())
            .map(|(_, v)| *v)
            .collect();
        let geometric = self.model.blend == Blend::Geometric;
        let rate_varies = values.iter().any(|v| *v != values[0])
            && !(geometric && values.iter().all(|v| *v <= LOG_FLOOR));
        match part {
            "complement" => true,
            "z" => {
                if values.is_empty() {
                    return false;
                }
                let complement_constant =
                    !predictor_varies(&r.design[0], &self.free_columns("complement"));
                let rate_constant =
                    !rate_varies || !predictor_varies(&r.design[2], &self.free_columns("decay"));
                if !(complement_constant && rate_constant) {
                    return true;
                }
                let f = r.fitted_experience;
                let rate = if geometric && (f.is_nan() || f <= LOG_FLOOR) {
                    LOG_FLOOR
                } else {
                    f
                };
                let mu = r.fitted_complement;
                // NaN on either side counts as acting.
                let same = (mu - rate).abs() <= 1e-12 * mu.abs().max(rate.abs());
                !same
            }
            _ => rate_varies,
        }
    }

    /// Whether each coefficient of a part is estimated, in its design's
    /// column order (the order of [`EstimationRow::design`]).
    fn free_columns(&self, part: &str) -> Vec<bool> {
        let prefix = format!("{part}.");
        self.names
            .iter()
            .zip(&self.fixed_mask)
            .filter(|(n, _)| n.starts_with(&prefix))
            .map(|(_, fixed)| !*fixed)
            .collect()
    }

    /// The exposure bands (`None` for a row without a band) of the
    /// estimation rows a part acts on ([`Self::acts`]): the groups whose
    /// levels of that part the likelihood reads.
    fn level_groups(&self, part: &str) -> BTreeSet<Option<usize>> {
        self.estimation
            .iter()
            .filter(|r| self.acts(part, r))
            .map(|r| r.band)
            .collect()
    }

    /// The part (`complement`, `z` or `decay`) and band (`None` for the
    /// intercept) of the level coefficient `name`, if it is one.
    fn level_of(&self, name: &str) -> Option<(&'static str, Option<usize>)> {
        for part in ["complement", "z", "decay"] {
            let Some(rest) = name.strip_prefix(part).and_then(|r| r.strip_prefix('.')) else {
                continue;
            };
            if rest == "intercept" {
                return Some((part, None));
            }
            let label = rest.strip_prefix("band:")?;
            let k = self
                .standardization
                .exposure_band_names
                .iter()
                .position(|l| l == label)
                .or_else(|| label.parse().ok())?;
            return Some((part, Some(k)));
        }
        None
    }

    /// A part's level coefficients, the intercept at 0 and band `k` at
    /// `k + 1` (of `n_bands`): their ranges (a fixed value as a point, a free
    /// one over its bounds, an absent one as 0) and values at the fit.
    fn level_box(&self, part: &str, n_bands: usize) -> (Vec<(f64, f64)>, Vec<f64>) {
        let mut range = vec![(0.0, 0.0); n_bands + 1];
        let mut value = vec![0.0; n_bands + 1];
        for (j, name) in self.names.iter().enumerate() {
            let Some((p, band)) = self.level_of(name) else {
                continue;
            };
            let i = band.map_or(0, |k| k + 1);
            if p != part || i > n_bands {
                continue;
            }
            range[i] = if self.fixed_mask[j] {
                (self.params[j], self.params[j])
            } else {
                (self.lower[j], self.upper[j])
            };
            value[i] = self.params[j];
        }
        (range, value)
    }

    /// Why a design of this fit is aliased or not identified, if it is, on
    /// the estimation rows each part acts on ([`Self::acts`]): a repeated
    /// column; a free coefficient of a part that acts on no row; a free band
    /// column of a band none of those rows has; a free column whose design
    /// entry, as the fit evaluates it, is exactly 0 on every one of those
    /// rows (an intercept, a band or a continuous feature alike: an exact
    /// null direction of the likelihood); or a free intercept with a free
    /// column for every band of those rows, when each of them has a band. A
    /// column fixed at any value is an offset, not a direction of the fit,
    /// so it does not alias. A small nonzero entry is a direction, and
    /// collinearity between distinct columns is not detected.
    fn aliased(&self) -> Option<String> {
        let band_names = &self.standardization.exposure_band_names;
        for (prefix, design) in designs(&self.model) {
            let Some(design) = design else { continue };
            let acting: Vec<&EstimationRow> = self
                .estimation
                .iter()
                .filter(|r| self.acts(prefix, r))
                .collect();
            let groups: BTreeSet<Option<usize>> = acting.iter().map(|r| r.band).collect();
            let distinct: BTreeSet<String> =
                design.features.iter().map(|f| f.name(band_names)).collect();
            if distinct.len() != design.features.len() {
                return Some(format!("the {prefix} design repeats a column"));
            }
            let free = |column: &str| self.fixed_at(&format!("{prefix}.{column}")).is_none();
            if groups.is_empty() {
                if let Some(column) = design.names(band_names).into_iter().find(|c| free(c)) {
                    return Some(format!(
                        "{prefix}.{column} is free but no estimation row has a history that the {prefix} part acts on"
                    ));
                }
                continue;
            }
            let mut free_bands = BTreeSet::new();
            for feature in &design.features {
                if let CredibilityFeature::ExposureBand(k) = feature {
                    let name = feature.name(band_names);
                    if free(&name) {
                        if !groups.contains(&Some(*k)) {
                            return Some(format!(
                                "{prefix}.{name} is free but no estimation row that the {prefix} part acts on has that band"
                            ));
                        }
                        free_bands.insert(*k);
                    }
                }
            }
            let index = part_index(prefix);
            let free_columns = self.free_columns(prefix);
            for (c, column) in design.names(band_names).iter().enumerate() {
                if free_columns[c] && !acting.iter().any(|r| moves(r.design[index][c])) {
                    return Some(format!(
                        "{prefix}.{column} is free but its design entry is 0 on every estimation row that the {prefix} part acts on, so it moves no mean"
                    ));
                }
            }
            if design.intercept
                && free("intercept")
                && groups
                    .iter()
                    .all(|g| g.is_some_and(|k| free_bands.contains(&k)))
            {
                return Some(format!(
                    "the {prefix} design has a free intercept and a free column for every exposure band"
                ));
            }
        }
        if self.model.dispersion == Dispersion::ByExposure
            && self.names.iter().any(|n| n == SHAPE_SLOPE)
            && self.fixed_at(SHAPE_SLOPE).is_none()
            && !self.shape_slope_moves()
        {
            return Some(format!(
                "{SHAPE_SLOPE} is free but every estimation row has the same exposure, so its centred design                  entry ln E - m is 0 on every row and it moves no shape"
            ));
        }
        None
    }
}

/// Why two fits' estimation rows differ in what defines their likelihoods
/// (responses, case weights, fixed complements, histories, and the
/// standardised features and bands that either model reads), if they do.
fn row_mismatch(
    a: &[EstimationRow],
    b: &[EstimationRow],
    used: [bool; 7],
    bands: bool,
    reads_exposure: bool,
) -> Option<String> {
    if a.len() != b.len() {
        return Some(format!(
            "the fits have {} and {} estimation rows",
            a.len(),
            b.len()
        ));
    }
    for (x, y) in a.iter().zip(b) {
        let at = format!("row ({}, {})", x.account, x.period);
        if x.account != y.account || x.period != y.period {
            return Some(format!(
                "{at} of one fit is ({}, {}) in the other: the estimation rows differ",
                y.account, y.period
            ));
        }
        let what = if x.count_offset.is_some() && x.response != y.response {
            Some("claim counts")
        } else if !close(x.response, y.response) {
            Some("responses")
        } else if x
            .count_offset
            .zip(y.count_offset)
            .is_some_and(|(a, b)| !close(a, b))
        {
            Some("count offsets")
        } else if !close(x.weight, y.weight) {
            Some("case weights")
        } else if reads_exposure && !close(x.exposure, y.exposure) {
            Some("exposures")
        } else if !close(x.complement, y.complement) {
            Some("fixed complements")
        } else if x.lag_exposures.len() != y.lag_exposures.len()
            || !x
                .lag_exposures
                .iter()
                .zip(&y.lag_exposures)
                .all(|(p, q)| close(*p, *q))
            || !x
                .lag_responses
                .iter()
                .zip(&y.lag_responses)
                .all(|(p, q)| close(*p, *q))
        {
            Some("histories")
        } else if !x
            .features
            .iter()
            .zip(&y.features)
            .zip(used)
            .all(|((p, q), u)| !u || close(*p, *q))
            || (bands && x.band != y.band)
        {
            Some("standardised features")
        } else {
            None
        };
        if let Some(what) = what {
            return Some(format!("{at}: the fits use different {what}"));
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Preparation of a panel for one model
// ---------------------------------------------------------------------------

struct Layout {
    n_c: usize,
    n_z: usize,
    /// Dispersion coefficients: 0 (Poisson), 1 (constant) or 2 (by exposure).
    n_s: usize,
    n_d: usize,
    classes: Vec<ParamClass>,
    names: Vec<String>,
}

impl Layout {
    fn p(&self) -> usize {
        self.n_c + self.n_z + self.n_s + self.n_d
    }
    /// Index of `log_shape` (meaningful only when `n_s > 0`).
    fn shape_index(&self) -> usize {
        self.n_c + self.n_z
    }
    fn z_offset(&self) -> usize {
        self.n_c
    }
    fn d_offset(&self) -> usize {
        self.n_c + self.n_z + self.n_s
    }
}

/// Per-row data of a panel prepared for one model.
struct Prepared {
    n: usize,
    w_lags: usize,
    xc: Vec<f64>,
    xz: Vec<f64>,
    xd: Vec<f64>,
    fixed_complement: Option<Vec<f64>>,
    has_history: Vec<bool>,
    lag_exposure: Vec<f64>,
    lag_value: Vec<f64>,
    lookback: Vec<f64>,
    response: Vec<f64>,
    period_mean: Vec<f64>,
    exposure: Vec<f64>,
    /// Claim counts of a count panel (`None` otherwise).
    counts: Option<Vec<f64>>,
    /// Training mean of `ln E`, the centre of the dispersion predictor.
    log_exposure_centre: f64,
}

struct RowEval {
    z: f64,
    c: f64,
    f: f64,
    lambda: f64,
    mu: f64,
    floored: bool,
    // Derivatives of the mean with respect to the three linear predictors.
    dmu_dc: f64,
    dmu_dz: f64,
    dmu_dd: f64,
}

fn logistic(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// `ln Λ(x)` without overflow.
fn ln_logistic(x: f64) -> f64 {
    if x >= 0.0 {
        -(-x).exp().ln_1p()
    } else {
        x - x.exp().ln_1p()
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `ln P(N = n)` for `N ~ Poisson(m)` in Loader's (2000) saddle-point form
/// `-½ ln(2π n) - stirlerr(n) - bd0(n, m)` (R's `dpois`): with counts and
/// means in the thousands `n ln m - m - ln n!` sums terms of about `1e5` to
/// a few units and loses about `1e-11` to rounding, which stalled
/// constrained refits short of their optimum; here the parameter-dependent
/// part `bd0` is small near the fit and keeps its relative precision.
/// `-m` at `n = 0`.
fn ln_poisson_count(n: f64, m: f64) -> f64 {
    if n == 0.0 {
        return -m;
    }
    -0.5 * (2.0 * std::f64::consts::PI * n).ln() - stirlerr(n) - bd0(n, m)
}

/// `ln n! - [(n + ½) ln n - n + ½ ln 2π]`: the asymptotic series above 15
/// (its error below `1e-16` there), the direct difference below.
fn stirlerr(n: f64) -> f64 {
    if n > 15.0 {
        let n2 = 1.0 / (n * n);
        (1.0 / 12.0 - n2 * (1.0 / 360.0 - n2 * (1.0 / 1260.0 - n2 * (1.0 / 1680.0 - n2 / 1188.0))))
            / n
    } else {
        ln_gamma(n + 1.0) - (n + 0.5) * n.ln() + n - 0.5 * (2.0 * std::f64::consts::PI).ln()
    }
}

/// The deviance term `n ln(n / m) + m - n`, as `m Σ_{k≥2} (-1)^k d^k /
/// (k (k - 1))` with `d = n / m - 1` when `|d| < 0.1`, so that it keeps its
/// relative precision near `n = m`.
fn bd0(n: f64, m: f64) -> f64 {
    let d = (n - m) / m;
    if d.abs() < 0.1 {
        let (mut sum, mut power, mut k) = (0.0, d * d, 2.0);
        loop {
            let term = power / (k * (k - 1.0));
            sum += term;
            if term.abs() <= 1e-17 * sum.abs() {
                break;
            }
            power *= -d;
            k += 1.0;
        }
        m * sum
    } else {
        n * (n / m).ln() + m - n
    }
}

/// The Tweedie log-density `ln f(y; μ, φ, p)` for `1 < p < 2` and its
/// derivative in `ln φ` at fixed `μ`, from
/// [`prospicio_prob::Tweedie::ln_pdf_with_dispersion_score`] (Dunn and
/// Smyth's series over the number of claims `n` of the compound
/// Poisson-gamma, with Poisson mean `λ = μ^(2-p) / (φ (2-p))`, gamma shape
/// `α = (2-p) / (p-1)` and scale `θ = φ (p-1) μ^(p-1)`). Term `n`'s
/// derivative in `ln φ` is `(λ - n) + (y / θ - nα)`, and the score is its
/// mean under the claim count given `y`, formed about the series' central
/// count so that nothing of size `α` (up to `4.5e15` near power 1) or `λ`
/// (near `1e17` near power 2) cancels; it is the derivative of the density
/// as computed from the distribution's rounded parameters. (The derivative
/// in `μ` is `(y - μ) / (φ μ^p)` exactly, and the caller uses it.) At
/// `y = 0` the density is `exp(-λ)`. Where the distribution cannot resolve
/// the density (NaN), the value and score are NaN, which the optimiser
/// treats as an infeasible point and the log-likelihood reports.
fn tweedie_ln_density(y: f64, mu: f64, phi: f64, p: f64) -> (f64, f64) {
    let Ok(tweedie) = Tweedie::new(mu, phi, p) else {
        return (f64::NAN, f64::NAN);
    };
    tweedie.ln_pdf_with_dispersion_score(y)
}

impl LogisticCredibility {
    /// The default model (see [`LogisticCredibility`]).
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the blend.
    pub fn blend(mut self, blend: Blend) -> Self {
        self.blend = blend;
        self
    }

    /// Sets the complement.
    pub fn complement(mut self, complement: Complement) -> Self {
        self.complement = complement;
        self
    }

    /// Sets the design of `logit(Z)`.
    pub fn z_features(mut self, design: FeatureDesign) -> Self {
        self.z_features = design;
        self
    }

    /// Sets the design of `logit(λ)`; `None` fixes `λ = 1`.
    pub fn decay_features(mut self, design: Option<FeatureDesign>) -> Self {
        self.decay_features = design;
        self
    }

    /// Sets the case-weight exponent `ω`.
    pub fn weight_exponent(mut self, omega: f64) -> Self {
        self.weight_exponent = omega;
        self
    }

    /// Sets the priors.
    pub fn priors(mut self, priors: LogisticCredibilityPriors) -> Self {
        self.priors = priors;
        self
    }

    /// Sets the bounds.
    pub fn bounds(mut self, bounds: LogisticCredibilityBounds) -> Self {
        self.bounds = bounds;
        self
    }

    /// Holds one parameter, by name, at a value.
    pub fn fix(mut self, name: &str, value: f64) -> Self {
        self.fixed.insert(name.to_string(), value);
        self
    }

    /// Sets the likelihood family.
    pub fn family(mut self, family: LikelihoodFamily) -> Self {
        self.family = family;
        self
    }

    /// Sets the dispersion sub-model.
    pub fn dispersion(mut self, dispersion: Dispersion) -> Self {
        self.dispersion = dispersion;
        self
    }

    /// Sets the number of starts and their seed.
    pub fn starts(mut self, n_starts: usize, seed: u64) -> Self {
        self.n_starts = n_starts;
        self.seed = seed;
        self
    }

    fn layout(&self, band_names: &[String]) -> Layout {
        let mut classes = Vec::new();
        let mut names = Vec::new();
        let mut push =
            |prefix: &str, design: &FeatureDesign, level: ParamClass, slope: ParamClass| {
                for (name, is_level) in design.names(band_names).into_iter().zip(design.levels()) {
                    names.push(format!("{prefix}.{name}"));
                    classes.push(if is_level { level } else { slope });
                }
            };
        let n_c = match &self.complement {
            Complement::Fixed(_) => 0,
            Complement::LogLinear(d) => {
                push(
                    "complement",
                    d,
                    ParamClass::ComplementLevel,
                    ParamClass::ComplementSlope,
                );
                d.len()
            }
        };
        push(
            "z",
            &self.z_features,
            ParamClass::ZLevel,
            ParamClass::ZSlope,
        );
        let n_s = match (self.family.has_dispersion(), self.dispersion) {
            (false, _) => 0,
            (true, Dispersion::Constant) => 1,
            (true, Dispersion::ByExposure) => 2,
        };
        if n_s >= 1 {
            names.push("log_shape".to_string());
            classes.push(ParamClass::LogShape);
        }
        if n_s == 2 {
            names.push("log_shape.log_exposure".to_string());
            classes.push(ParamClass::LogShapeSlope);
        }
        let n_d = match &self.decay_features {
            None => 0,
            Some(d) => {
                let mut push = |prefix: &str, design: &FeatureDesign| {
                    for (name, is_level) in
                        design.names(band_names).into_iter().zip(design.levels())
                    {
                        names.push(format!("{prefix}.{name}"));
                        classes.push(if is_level {
                            ParamClass::DecayLevel
                        } else {
                            ParamClass::DecaySlope
                        });
                    }
                };
                push("decay", d);
                d.len()
            }
        };
        Layout {
            n_c,
            n_z: self.z_features.len(),
            n_s,
            n_d,
            classes,
            names,
        }
    }

    /// Names of the parameters, in order, for this model on `panel` (band
    /// features take the panel's band labels).
    pub fn parameter_names(&self, panel: &ExperiencePanel) -> Vec<String> {
        self.layout(&panel.standardization().exposure_band_names)
            .names
    }

    fn validate(&self, panel: &ExperiencePanel) -> Result<()> {
        if !self.weight_exponent.is_finite() {
            return Err(Error::InvalidParameter {
                name: "weight_exponent",
                value: self.weight_exponent,
                reason: "must be finite",
            });
        }
        if self.n_starts == 0 {
            return Err(Error::Data("n_starts must be at least 1".into()));
        }
        if !(self.tolerance.is_finite() && self.tolerance > 0.0) {
            return Err(Error::InvalidParameter {
                name: "tolerance",
                value: self.tolerance,
                reason: "must be finite and positive",
            });
        }
        if let LikelihoodFamily::Tweedie { power } = self.family
            && !(power > 1.0 && power < 2.0)
        {
            return Err(Error::InvalidParameter {
                name: "power",
                value: power,
                reason: "the Tweedie power must satisfy 1 < p < 2 (the gamma is p = 2)",
            });
        }
        if self.family == LikelihoodFamily::Poisson && self.dispersion == Dispersion::ByExposure {
            return Err(Error::Data(
                "the Poisson has no dispersion to model; use Dispersion::Constant or the negative binomial".into(),
            ));
        }
        if self.family.is_count() && panel.counts().is_none() {
            return Err(Error::Data(format!(
                "the {} likelihood models claim counts and needs a panel built from ExperienceInput::Count, not {:?}",
                self.family.name(),
                panel.input().name()
            )));
        }
        if self.z_features.is_empty() {
            return Err(Error::Data(
                "z_features needs at least one coefficient".into(),
            ));
        }
        let bands = panel.standardization().exposure_band_names.len();
        let designs = [
            Some(&self.z_features),
            self.decay_features.as_ref(),
            match &self.complement {
                Complement::LogLinear(d) => Some(d),
                Complement::Fixed(_) => None,
            },
        ];
        for d in designs.into_iter().flatten() {
            for f in &d.features {
                if let CredibilityFeature::ExposureBand(k) = f
                    && *k >= bands
                {
                    return Err(Error::Data(format!(
                        "exposure band {k} is out of range: the panel has {bands} bands"
                    )));
                }
            }
        }
        if let Some(d) = &self.decay_features
            && d.is_empty()
        {
            return Err(Error::Data(
                "decay_features has no coefficient; use None for λ = 1".into(),
            ));
        }
        if let Complement::LogLinear(d) = &self.complement
            && d.is_empty()
        {
            return Err(Error::Data(
                "the log-linear complement needs a coefficient".into(),
            ));
        }
        let layout = self.layout(&panel.standardization().exposure_band_names);
        for (name, value) in &self.fixed {
            if !layout.names.contains(name) {
                return Err(Error::Data(format!(
                    "fixed parameter {name:?} is not a parameter of this model; its parameters are {:?}",
                    layout.names
                )));
            }
            if !value.is_finite() {
                return Err(Error::Data(format!(
                    "fixed parameter {name:?} must be finite"
                )));
            }
        }
        for name in self.priors.overrides.keys() {
            if !layout.names.contains(name) {
                return Err(Error::Data(format!(
                    "prior on {name:?}, which is not a parameter of this model; its parameters are {:?}",
                    layout.names
                )));
            }
        }
        for (class, bound) in [
            ("complement_intercept", self.bounds.complement_intercept),
            ("complement_slope", self.bounds.complement_slope),
            ("z_intercept", self.bounds.z_intercept),
            ("z_slope", self.bounds.z_slope),
            ("log_shape", self.bounds.log_shape),
            ("log_shape_slope", self.bounds.log_shape_slope),
            ("decay_level", self.bounds.decay_level),
            ("decay_slope", self.bounds.decay_slope),
        ] {
            if bound.0.is_nan() || bound.1.is_nan() || bound.0 >= bound.1 {
                return Err(Error::Data(format!(
                    "bounds for {class} must satisfy lower < upper, got {bound:?}"
                )));
            }
        }
        let priors = [
            self.priors.complement_intercept,
            self.priors.complement_slope,
            self.priors.z_intercept,
            self.priors.z_slope,
            self.priors.log_shape,
            self.priors.log_shape_slope,
            self.priors.decay_level,
            self.priors.decay_slope,
        ];
        for p in priors
            .iter()
            .flatten()
            .chain(self.priors.overrides.values())
        {
            if !(p.mean.is_finite() && p.sd.is_finite() && p.sd > 0.0) {
                return Err(Error::Data(format!(
                    "a normal prior needs a finite mean and a finite positive sd, got N({}, {})",
                    p.mean, p.sd
                )));
            }
        }
        if let Some((a, b)) = self.priors.log_shape_gamma {
            if !(a.is_finite() && a > 0.0 && b.is_finite() && b > 0.0) {
                return Err(Error::Data(format!(
                    "a gamma prior on the shape needs a finite positive shape and rate, got \
                     Gamma({a}, {b})"
                )));
            }
            if self.priors.log_shape.is_some() || self.priors.overrides.contains_key("log_shape") {
                return Err(Error::Data(
                    "log_shape has both a normal prior and a gamma prior on the shape; set one"
                        .into(),
                ));
            }
        }
        Ok(())
    }

    fn prepare(
        &self,
        panel: &ExperiencePanel,
        fixed_complement: Option<&[f64]>,
    ) -> Result<Prepared> {
        let n = panel.n_rows();
        let w = panel.max_lags();
        let fixed_complement = match (&self.complement, fixed_complement) {
            (Complement::Fixed(_), Some(values)) | (Complement::LogLinear(_), Some(values)) => {
                if values.len() != n {
                    return Err(Error::Data(format!(
                        "fixed complement has {} values for {n} panel rows",
                        values.len()
                    )));
                }
                Some(values.to_vec())
            }
            (Complement::Fixed(values), None) => {
                if values.len() != n {
                    return Err(Error::Data(format!(
                        "fixed complement has {} values for {n} panel rows",
                        values.len()
                    )));
                }
                Some(values.clone())
            }
            (Complement::LogLinear(_), None) => None,
        };
        let fixed_complement = match &self.complement {
            Complement::Fixed(_) => fixed_complement,
            Complement::LogLinear(_) => None,
        };
        let xc = match &self.complement {
            Complement::LogLinear(d) => d.matrix(panel),
            Complement::Fixed(_) => Vec::new(),
        };
        let xz = self.z_features.matrix(panel);
        let xd = self
            .decay_features
            .as_ref()
            .map(|d| d.matrix(panel))
            .unwrap_or_default();
        let mut lag_exposure = vec![0.0; n * w];
        let mut lag_value = vec![0.0; n * w];
        let mut has_history = vec![false; n];
        for i in 0..n {
            let lags = panel.lag_exposures(i).iter().zip(panel.lag_responses(i));
            for (k, (&e, &r)) in lags.enumerate() {
                if e > 0.0 && r.is_finite() {
                    lag_exposure[i * w + k] = e;
                    lag_value[i * w + k] = r;
                    has_history[i] = true;
                }
            }
        }
        Ok(Prepared {
            n,
            w_lags: w,
            xc,
            xz,
            xd,
            fixed_complement,
            has_history,
            lag_exposure,
            lag_value,
            lookback: panel.lookback_exposure().to_vec(),
            response: panel.response().to_vec(),
            period_mean: panel.row_period_means().to_vec(),
            exposure: panel.exposure().to_vec(),
            counts: panel.counts().map(<[f64]>::to_vec),
            log_exposure_centre: panel.standardization().log_exposure.mean,
        })
    }

    fn eval_row(&self, prep: &Prepared, layout: &Layout, theta: &[f64], i: usize) -> RowEval {
        // Complement.
        let (c, ln_c) = match &prep.fixed_complement {
            Some(v) => (v[i], v[i].ln()),
            None => {
                let eta = dot(
                    &prep.xc[i * layout.n_c..(i + 1) * layout.n_c],
                    &theta[..layout.n_c],
                );
                (eta.exp(), eta)
            }
        };
        // Decay rate and decayed experience.
        let (lambda, ln_lambda) = if layout.n_d == 0 {
            (1.0, 0.0)
        } else {
            let eta = dot(
                &prep.xd[i * layout.n_d..(i + 1) * layout.n_d],
                &theta[layout.d_offset()..layout.d_offset() + layout.n_d],
            );
            (logistic(eta), ln_logistic(eta))
        };
        let mut f = f64::NAN;
        let mut df_deta = 0.0;
        if prep.has_history[i] {
            let w = prep.w_lags;
            let ex = &prep.lag_exposure[i * w..(i + 1) * w];
            let val = &prep.lag_value[i * w..(i + 1) * w];
            // Log weights `(k - 1) ln λ + ln E`, scaled by their maximum so a
            // small `λ` or a large exposure never underflows the denominator.
            // (A lag whose exponent is 0 keeps weight `E` even when `ln λ` is
            // `-inf`.)
            let log_weight = |k: usize, e: f64| {
                if k == 0 {
                    e.ln()
                } else {
                    k as f64 * ln_lambda + e.ln()
                }
            };
            let lw_max = ex
                .iter()
                .enumerate()
                .filter(|(_, e)| **e > 0.0)
                .map(|(k, e)| log_weight(k, *e))
                .fold(f64::NEG_INFINITY, f64::max);
            let (mut num, mut den) = (0.0, 0.0);
            for (k, (&e, &v)) in ex.iter().zip(val).enumerate() {
                if e > 0.0 {
                    let a = (log_weight(k, e) - lw_max).exp();
                    num += a * v;
                    den += a;
                }
            }
            f = num / den;
            if layout.n_d > 0 {
                // `df / dη = (1 - λ) Σ (k - 1) a_k (v_k - f) / Σ a_k`.
                let s: f64 = ex
                    .iter()
                    .zip(val)
                    .enumerate()
                    .filter(|(_, (e, _))| **e > 0.0)
                    .map(|(k, (e, v))| k as f64 * (log_weight(k, *e) - lw_max).exp() * (v - f))
                    .sum();
                df_deta = (1.0 - lambda) * s / den;
            }
        }
        let z = if prep.has_history[i] {
            let eta = dot(
                &prep.xz[i * layout.n_z..(i + 1) * layout.n_z],
                &theta[layout.z_offset()..layout.z_offset() + layout.n_z],
            );
            logistic(eta)
        } else {
            0.0
        };
        let dz = z * (1.0 - z);
        // Derivatives of the rate with respect to the complement's, `Z`'s and
        // the decay's linear predictors.
        let (mu, dmu_dc, dmu_dz, dmu_dd) = if !prep.has_history[i] {
            // `Z = 0`: the rate is the complement exactly (by a branch, not
            // `ln 0`), whatever the blend.
            (c, c, 0.0, 0.0)
        } else {
            match self.blend {
                Blend::Arithmetic => {
                    let mu = (1.0 - z) * c + z * f;
                    (mu, (1.0 - z) * c, (f - c) * dz, z * df_deta)
                }
                Blend::Geometric => {
                    // `ln rate = (1 - Z) ln μ + Z ln R`, `R` floored before its
                    // logarithm; at the floor `R` no longer moves with `λ`.
                    let (ln_f, dlnf_deta) = if f > LOG_FLOOR {
                        (f.ln(), df_deta / f)
                    } else {
                        (LOG_FLOOR.ln(), 0.0)
                    };
                    let mu = ((1.0 - z) * ln_c + z * ln_f).exp();
                    (
                        mu,
                        mu * (1.0 - z),
                        mu * (ln_f - ln_c) * dz,
                        mu * z * dlnf_deta,
                    )
                }
            }
        };
        // The likelihood floors the mean; the row's rate stays as computed.
        let floored = mu.is_nan() || mu < MEAN_FLOOR;
        RowEval {
            z,
            c,
            f,
            lambda,
            mu,
            floored,
            dmu_dc,
            dmu_dz,
            dmu_dd,
        }
    }
}

// ---------------------------------------------------------------------------
// The objective on the estimation rows
// ---------------------------------------------------------------------------

struct Objective<'a> {
    model: &'a LogisticCredibility,
    prep: Prepared,
    layout: Layout,
    rows: Vec<usize>,
    weights: Vec<f64>,
    clusters: Vec<usize>,
    n_clusters: usize,
    priors: Vec<Option<NormalPrior>>,
    /// `log_shape`'s index and its `Gamma(a, rate b)` prior on the shape.
    shape_gamma: Option<(usize, (f64, f64))>,
    free: Vec<usize>,
    fixed_values: Vec<Option<f64>>,
    lo: Vec<f64>,
    hi: Vec<f64>,
}

impl Objective<'_> {
    /// Weighted log-likelihood, and (when `grad` is given) its gradient
    /// accumulated into `grad`; per-row scores go to `rows_out` when given
    /// (row-major `rows × p`).
    fn log_likelihood(
        &self,
        theta: &[f64],
        grad: Option<&mut [f64]>,
        row_scores: Option<&mut Vec<f64>>,
    ) -> f64 {
        self.log_likelihood_rows(theta, grad, row_scores, None)
    }

    /// [`Objective::log_likelihood`], also writing each estimation row's
    /// weighted log density `w ln f(y)` to `pointwise` when given.
    fn log_likelihood_rows(
        &self,
        theta: &[f64],
        mut grad: Option<&mut [f64]>,
        mut row_scores: Option<&mut Vec<f64>>,
        mut pointwise: Option<&mut Vec<f64>>,
    ) -> f64 {
        let layout = &self.layout;
        let p = layout.p();
        let family = self.model.family;
        let by_exposure = layout.n_s == 2;
        let want = grad.is_some() || row_scores.is_some();
        // The constant dispersion's shape, its log-gamma and digamma are
        // computed once (#1234's gamma path, unchanged).
        let (shape, ln_shape, slope) = if layout.n_s > 0 {
            let s = layout.shape_index();
            (
                theta[s].exp(),
                theta[s],
                if by_exposure { theta[s + 1] } else { 0.0 },
            )
        } else {
            (1.0, 0.0, 0.0)
        };
        let gamma_constant = family == LikelihoodFamily::Gamma && !by_exposure;
        let lg = if gamma_constant { ln_gamma(shape) } else { 0.0 };
        let psi = if gamma_constant && want {
            digamma(shape)
        } else {
            0.0
        };
        let mut total = 0.0;
        let mut score = vec![0.0; p];
        for (r, &i) in self.rows.iter().enumerate() {
            let w = self.weights[r];
            let e = self.model.eval_row(&self.prep, layout, theta, i);
            // The floor is local to the likelihood and its gradient.
            let mu = if e.floored { MEAN_FLOOR } else { e.mu };
            let ln_e = if by_exposure {
                self.prep.exposure[i].ln() - self.prep.log_exposure_centre
            } else {
                0.0
            };
            // Weighted log-density, its derivative in the rate and in the
            // row's log-shape predictor.
            let (ll, dl_dmu, dl_dls) = match family {
                LikelihoodFamily::Gamma if !by_exposure => {
                    let y = self.prep.response[i];
                    let ln_y = y.ln();
                    let ll = shape * ln_shape - shape * mu.ln() + (shape - 1.0) * ln_y
                        - shape * y / mu
                        - lg;
                    if !want {
                        (ll, 0.0, 0.0)
                    } else {
                        (
                            ll,
                            w * shape * (y - mu) / (mu * mu),
                            w * shape * (ln_shape + 1.0 - mu.ln() + ln_y - y / mu - psi),
                        )
                    }
                }
                LikelihoodFamily::Gamma => {
                    let y = self.prep.response[i];
                    let ln_y = y.ln();
                    let ls = ln_shape + slope * ln_e;
                    let a = ls.exp();
                    let ll = a * ls - a * mu.ln() + (a - 1.0) * ln_y - a * y / mu - ln_gamma(a);
                    if !want {
                        (ll, 0.0, 0.0)
                    } else {
                        (
                            ll,
                            w * a * (y - mu) / (mu * mu),
                            w * a * (ls + 1.0 - mu.ln() + ln_y - y / mu - digamma(a)),
                        )
                    }
                }
                LikelihoodFamily::Tweedie { power } => {
                    let y = self.prep.response[i];
                    let ls = ln_shape + slope * ln_e;
                    let phi = (-ls).exp();
                    let (ll, d_ln_phi) = tweedie_ln_density(y, mu, phi, power);
                    (ll, w * (y - mu) / (phi * mu.powf(power)), -w * d_ln_phi)
                }
                LikelihoodFamily::Poisson => {
                    let n = self.prep.counts.as_ref().expect("a count panel")[i];
                    let scale = self.prep.exposure[i] * self.prep.period_mean[i];
                    let m = scale * mu;
                    (ln_poisson_count(n, m), w * (n / m - 1.0) * scale, 0.0)
                }
                LikelihoodFamily::NegativeBinomial => {
                    let n = self.prep.counts.as_ref().expect("a count panel")[i];
                    let scale = self.prep.exposure[i] * self.prep.period_mean[i];
                    let m = scale * mu;
                    let ls = ln_shape + slope * ln_e;
                    let k = ls.exp();
                    let ln_km = (k + m).ln();
                    let ll = ln_gamma(n + k) - ln_gamma(k) - ln_gamma(n + 1.0)
                        + k * (ls - ln_km)
                        + if n == 0.0 { 0.0 } else { n * (m.ln() - ln_km) };
                    if !want {
                        (ll, 0.0, 0.0)
                    } else {
                        (
                            ll,
                            w * (n / m - (n + k) / (k + m)) * scale,
                            w * k * (digamma(n + k) - digamma(k) + ls - ln_km + (m - n) / (k + m)),
                        )
                    }
                }
            };
            total += w * ll;
            if let Some(out) = pointwise.as_deref_mut() {
                out.push(w * ll);
            }
            if !want {
                continue;
            }
            score.iter_mut().for_each(|s| *s = 0.0);
            let dl_dmu = if e.floored { 0.0 } else { dl_dmu };
            if layout.n_c > 0 {
                let x = &self.prep.xc[i * layout.n_c..(i + 1) * layout.n_c];
                for j in 0..layout.n_c {
                    score[j] = dl_dmu * e.dmu_dc * x[j];
                }
            }
            if e.dmu_dz != 0.0 {
                let x = &self.prep.xz[i * layout.n_z..(i + 1) * layout.n_z];
                for j in 0..layout.n_z {
                    score[layout.z_offset() + j] = dl_dmu * e.dmu_dz * x[j];
                }
            }
            if layout.n_s > 0 {
                score[layout.shape_index()] = dl_dls;
                if by_exposure {
                    score[layout.shape_index() + 1] = dl_dls * ln_e;
                }
            }
            if layout.n_d > 0 && e.dmu_dd != 0.0 {
                let x = &self.prep.xd[i * layout.n_d..(i + 1) * layout.n_d];
                for j in 0..layout.n_d {
                    score[layout.d_offset() + j] = dl_dmu * e.dmu_dd * x[j];
                }
            }
            if let Some(g) = grad.as_deref_mut() {
                for j in 0..p {
                    g[j] += score[j];
                }
            }
            if let Some(rs) = row_scores.as_deref_mut() {
                rs.extend_from_slice(&score);
            }
        }
        total
    }

    fn log_prior(&self, theta: &[f64], grad: Option<&mut [f64]>) -> f64 {
        let mut total = 0.0;
        let mut grad = grad;
        for (j, prior) in self.priors.iter().enumerate() {
            if self.fixed_values[j].is_some() {
                continue;
            }
            if let Some(prior) = prior {
                let (lp, dlp) = prior.log_density(theta[j]);
                total += lp;
                if let Some(g) = grad.as_deref_mut() {
                    g[j] += dlp;
                }
            }
        }
        if let Some((j, (a, b))) = self.shape_gamma
            && self.fixed_values[j].is_none()
        {
            // Gamma(a, rate b) on k = e^s, on the s scale with its Jacobian
            // e^s: a s - b e^s + a ln b - ln Γ(a).
            let k = theta[j].exp();
            total += a * theta[j] - b * k + a * b.ln() - ln_gamma(a);
            if let Some(g) = grad {
                g[j] += a - b * k;
            }
        }
        total
    }

    /// Negative log posterior and its gradient on the free parameters.
    fn negative(&self, free_theta: &[f64], grad: Option<&mut [f64]>) -> f64 {
        let theta = self.expand(free_theta);
        let p = self.layout.p();
        match grad {
            Some(g) => {
                let mut full = vec![0.0; p];
                let v = self.log_likelihood(&theta, Some(&mut full), None)
                    + self.log_prior(&theta, Some(&mut full));
                for (k, &j) in self.free.iter().enumerate() {
                    g[k] = -full[j];
                }
                -v
            }
            None => -(self.log_likelihood(&theta, None, None) + self.log_prior(&theta, None)),
        }
    }

    fn expand(&self, free_theta: &[f64]) -> Vec<f64> {
        let mut theta: Vec<f64> = self.fixed_values.iter().map(|v| v.unwrap_or(0.0)).collect();
        for (k, &j) in self.free.iter().enumerate() {
            theta[j] = free_theta[k];
        }
        theta
    }

    fn free_bounds(&self) -> (Vec<f64>, Vec<f64>) {
        (
            self.free.iter().map(|&j| self.lo[j]).collect(),
            self.free.iter().map(|&j| self.hi[j]).collect(),
        )
    }

    /// Hessian of the negative log posterior on the free parameters by
    /// central differences of the analytic gradient (symmetrised).
    fn hessian(&self, x: &[f64]) -> Vec<f64> {
        let k = x.len();
        let mut h = vec![0.0; k * k];
        let mut gp = vec![0.0; k];
        let mut gm = vec![0.0; k];
        for j in 0..k {
            let step = 1e-5 * x[j].abs().max(1.0);
            let mut xp = x.to_vec();
            let mut xm = x.to_vec();
            xp[j] += step;
            xm[j] -= step;
            self.negative(&xp, Some(&mut gp));
            self.negative(&xm, Some(&mut gm));
            for i in 0..k {
                h[i * k + j] = (gp[i] - gm[i]) / (2.0 * step);
            }
        }
        for i in 0..k {
            for j in 0..i {
                let v = 0.5 * (h[i * k + j] + h[j * k + i]);
                h[i * k + j] = v;
                h[j * k + i] = v;
            }
        }
        h
    }
}

struct Minimum {
    x: Vec<f64>,
    value: f64,
    converged: bool,
    iterations: usize,
    gradient_norm: f64,
}

/// Among numerically tied starts, prefer a solution that met the gradient test.
/// Anchor the tie window to the global best so selection is independent of order.
fn best_minimum(minima: &[Minimum]) -> Option<&Minimum> {
    let by_value = |a: &&Minimum, b: &&Minimum| a.value.total_cmp(&b.value);
    let best = minima
        .iter()
        .filter(|m| m.value.is_finite())
        .min_by(by_value)?;
    if best.converged {
        return Some(best);
    }
    let roundoff = 1e-12 * best.value.abs().max(1.0);
    let converged = minima
        .iter()
        .filter(|m| m.converged && (m.value - best.value).abs() <= roundoff)
        .min_by(by_value);
    Some(converged.unwrap_or(best))
}

fn project(x: &mut [f64], lo: &[f64], hi: &[f64]) {
    for j in 0..x.len() {
        x[j] = x[j].clamp(lo[j], hi[j]);
    }
}

/// Projected-gradient norm: the gradient's components that point into the
/// box (a component at a bound pushing outward is zero).
fn projected_gradient(x: &[f64], g: &[f64], lo: &[f64], hi: &[f64]) -> Vec<f64> {
    (0..x.len())
        .map(|j| {
            if (x[j] <= lo[j] && g[j] > 0.0) || (x[j] >= hi[j] && g[j] < 0.0) {
                0.0
            } else {
                g[j]
            }
        })
        .collect()
}

/// Bound-constrained projected Newton: Newton steps on the free variables
/// (those not held at a bound by the gradient) with a finite-difference
/// Hessian of the analytic gradient, Levenberg damping until the step is a
/// descent direction, and a projected Armijo backtracking search; a projected
/// gradient step when Newton fails.
fn minimize_box(obj: &Objective<'_>, x0: &[f64], tolerance: f64, max_iterations: usize) -> Minimum {
    let (lo, hi) = obj.free_bounds();
    let k = x0.len();
    let mut x = x0.to_vec();
    project(&mut x, &lo, &hi);
    let mut g = vec![0.0; k];
    let mut f = obj.negative(&x, Some(&mut g));
    if !f.is_finite() {
        return Minimum {
            x,
            value: f,
            converged: false,
            iterations: 0,
            gradient_norm: f64::NAN,
        };
    }
    let mut iterations = 0;
    let mut converged = false;
    let mut pg_norm = f64::INFINITY;
    if k == 0 {
        return Minimum {
            x,
            value: f,
            converged: true,
            iterations: 0,
            gradient_norm: 0.0,
        };
    }
    while iterations < max_iterations {
        let pg = projected_gradient(&x, &g, &lo, &hi);
        pg_norm = pg.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let gtol = tolerance * (1.0 + f.abs());
        if pg_norm <= gtol {
            converged = true;
            break;
        }
        iterations += 1;
        // Variables held at a bound: at the bound with the gradient pushing out.
        let free: Vec<usize> = (0..k)
            .filter(|&j| {
                let at_lo = x[j] <= lo[j] + 1e-12 * (1.0 + lo[j].abs()) && g[j] > 0.0;
                let at_hi = x[j] >= hi[j] - 1e-12 * (1.0 + hi[j].abs()) && g[j] < 0.0;
                !(at_lo || at_hi)
            })
            .collect();
        let m = free.len();
        let h = obj.hessian(&x);
        let mut hf = vec![0.0; m * m];
        let mut gf = vec![0.0; m];
        for (a, &i) in free.iter().enumerate() {
            gf[a] = g[i];
            for (b, &j) in free.iter().enumerate() {
                hf[a * m + b] = h[i * k + j];
            }
        }
        let scale = (0..m)
            .fold(0.0_f64, |s, a| s.max(hf[a * m + a].abs()))
            .max(1e-8);
        let mut damping = 0.0;
        let mut direction: Option<Vec<f64>> = None;
        for _ in 0..30 {
            let mut hd = hf.clone();
            for a in 0..m {
                hd[a * m + a] += damping;
            }
            if let Some(l) = cholesky(&hd, m) {
                let neg: Vec<f64> = gf.iter().map(|v| -v).collect();
                let d = cholesky_solve(&l, &neg);
                if d.iter().all(|v| v.is_finite()) && dot(&d, &gf) < 0.0 {
                    let mut full = vec![0.0; k];
                    for (a, &i) in free.iter().enumerate() {
                        full[i] = d[a];
                    }
                    direction = Some(full);
                    break;
                }
            }
            damping = if damping == 0.0 {
                1e-6 * scale
            } else {
                damping * 10.0
            };
        }
        let mut accepted = false;
        let candidates: Vec<Vec<f64>> = match direction {
            Some(d) => vec![d, pg.iter().map(|v| -v).collect()],
            None => vec![pg.iter().map(|v| -v).collect()],
        };
        for d in candidates {
            let mut t = 1.0;
            for _ in 0..60 {
                let mut xn: Vec<f64> = x.iter().zip(&d).map(|(a, b)| a + t * b).collect();
                project(&mut xn, &lo, &hi);
                let step: Vec<f64> = xn.iter().zip(&x).map(|(a, b)| a - b).collect();
                let decrease = dot(&g, &step);
                if step.iter().all(|v| *v == 0.0) {
                    break;
                }
                let mut gn = vec![0.0; k];
                let fnew = obj.negative(&xn, Some(&mut gn));
                if fnew.is_finite() && fnew <= f + 1e-4 * decrease.min(0.0) && fnew <= f {
                    accepted = true;
                    x = xn;
                    f = fnew;
                    g = gn;
                    break;
                }
                t *= 0.5;
            }
            if accepted {
                break;
            }
        }
        if !accepted {
            // No decrease along either direction: at a minimum to machine
            // precision when the projected gradient is small.
            converged = pg_norm <= 1e3 * gtol;
            break;
        }
    }
    if !converged && iterations >= max_iterations {
        let pg = projected_gradient(&x, &g, &lo, &hi);
        pg_norm = pg.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        converged = pg_norm <= tolerance * (1.0 + f.abs());
    }
    Minimum {
        x,
        value: f,
        converged,
        iterations,
        gradient_norm: pg_norm,
    }
}

impl LogisticCredibility {
    fn objective<'a>(&'a self, panel: &ExperiencePanel) -> Result<Objective<'a>> {
        self.validate(panel)?;
        let prep = self.prepare(panel, None)?;
        let layout = self.layout(&panel.standardization().exposure_band_names);
        let p = layout.p();
        let exposure = panel.exposure();
        let is_train = panel.is_train();
        let rows: Vec<usize> = (0..prep.n)
            .filter(|&i| is_train[i] && exposure[i] > 0.0)
            .collect();
        if rows.is_empty() {
            return Err(Error::Data(
                "no training rows with positive exposure".into(),
            ));
        }
        let accounts = panel.accounts();
        let periods = panel.periods();
        let describe =
            |i: usize| format!("row {i} (account {:?}, period {})", accounts[i], periods[i]);
        for &i in &rows {
            let y = prep.response[i];
            match self.family {
                LikelihoodFamily::Gamma => {
                    if !(y.is_finite() && y > 0.0) {
                        return Err(Error::Data(format!(
                            "{}: the gamma likelihood needs a finite positive response, got {y}; \
                             drop the row from training or use the Tweedie or a count likelihood",
                            describe(i)
                        )));
                    }
                }
                LikelihoodFamily::Tweedie { .. } => {
                    if !(y.is_finite() && y >= 0.0) {
                        return Err(Error::Data(format!(
                            "{}: the Tweedie likelihood needs a finite non-negative response, got {y}",
                            describe(i)
                        )));
                    }
                }
                LikelihoodFamily::Poisson | LikelihoodFamily::NegativeBinomial => {
                    let n = prep.counts.as_ref().map_or(f64::NAN, |c| c[i]);
                    let m = prep.period_mean[i];
                    if !(n.is_finite() && n >= 0.0 && m.is_finite() && m > 0.0) {
                        return Err(Error::Data(format!(
                            "{}: the count likelihood needs a finite non-negative count and a positive period mean, \
                             got count {n} and period mean {m}",
                            describe(i)
                        )));
                    }
                }
            }
            let check = |x: &[f64], len: usize, what: &str| -> Result<()> {
                if x[i * len..(i + 1) * len].iter().any(|v| !v.is_finite()) {
                    return Err(Error::Data(format!(
                        "{}: a {what} feature is undefined (NaN) on an estimation row",
                        describe(i)
                    )));
                }
                Ok(())
            };
            check(&prep.xc, layout.n_c, "complement")?;
            if prep.has_history[i] {
                check(&prep.xz, layout.n_z, "Z")?;
                check(&prep.xd, layout.n_d, "decay")?;
            }
            if let Some(v) = &prep.fixed_complement
                && !(v[i].is_finite() && v[i] > 0.0)
            {
                return Err(Error::Data(format!(
                    "{}: the fixed complement must be finite and positive, got {}",
                    describe(i),
                    v[i]
                )));
            }
        }
        // Count likelihoods: unit row weights (the exposure is in the mean).
        let omega = if self.family.is_count() {
            0.0
        } else {
            self.weight_exponent
        };
        let raw: Vec<f64> = rows.iter().map(|&i| exposure[i].powf(omega)).collect();
        let mean = raw.iter().sum::<f64>() / raw.len() as f64;
        if !(mean.is_finite() && mean > 0.0) {
            return Err(Error::Data(
                "case weights E^ω have no finite positive mean".into(),
            ));
        }
        let weights: Vec<f64> = raw.iter().map(|v| v / mean).collect();
        let mut ids = BTreeMap::new();
        let clusters: Vec<usize> = rows
            .iter()
            .map(|&i| {
                let next = ids.len();
                *ids.entry(accounts[i].clone()).or_insert(next)
            })
            .collect();
        let n_clusters = ids.len();
        let priors: Vec<Option<NormalPrior>> = (0..p)
            .map(|j| {
                self.priors
                    .overrides
                    .get(&layout.names[j])
                    .copied()
                    .or_else(|| self.priors.for_class(layout.classes[j]))
            })
            .collect();
        let shape_gamma = self.priors.log_shape_gamma.and_then(|g| {
            layout
                .names
                .iter()
                .position(|n| n == "log_shape")
                .map(|j| (j, g))
        });
        let fixed_values: Vec<Option<f64>> = layout
            .names
            .iter()
            .map(|n| self.fixed.get(n).copied())
            .collect();
        let free: Vec<usize> = (0..p).filter(|&j| fixed_values[j].is_none()).collect();
        let lo: Vec<f64> = layout
            .classes
            .iter()
            .map(|c| self.bounds.for_class(*c).0)
            .collect();
        let hi: Vec<f64> = layout
            .classes
            .iter()
            .map(|c| self.bounds.for_class(*c).1)
            .collect();
        Ok(Objective {
            model: self,
            prep,
            layout,
            rows,
            weights,
            clusters,
            n_clusters,
            priors,
            shape_gamma,
            free,
            fixed_values,
            lo,
            hi,
        })
    }

    /// The starting points: nested Bühlmann-Straub values, the companion
    /// code's values, then seeded uniform draws within the bounds.
    fn start_points(
        &self,
        obj: &Objective<'_>,
        panel: &ExperiencePanel,
    ) -> Vec<(String, Vec<f64>)> {
        let layout = &obj.layout;
        let p = layout.p();
        let clip = |j: usize, v: f64| v.clamp(obj.lo[j], obj.hi[j]);
        let mut out = Vec::new();

        // Moment estimates on the estimation rows.
        let (mut sw, mut swy) = (0.0, 0.0);
        for (r, &i) in obj.rows.iter().enumerate() {
            sw += obj.weights[r];
            swy += obj.weights[r] * obj.prep.response[i];
        }
        let y_bar = swy / sw;
        let mut sv = 0.0;
        for (r, &i) in obj.rows.iter().enumerate() {
            let d = obj.prep.response[i] / y_bar - 1.0;
            sv += obj.weights[r] * d * d;
        }
        let cv2 = (sv / sw).max(1e-6);
        // Moment start of `log_shape`: `-ln cv²` for the gamma (#1234), the
        // Pearson `-ln φ` for the Tweedie (the same at p = 2), and the size
        // `k` of the negative binomial from the counts' excess variance.
        let log_shape0 = match self.family {
            LikelihoodFamily::Gamma | LikelihoodFamily::Poisson => -cv2.ln(),
            LikelihoodFamily::Tweedie { power } => {
                let phi = (cv2 * y_bar * y_bar / y_bar.powf(power)).max(1e-6);
                -phi.ln()
            }
            LikelihoodFamily::NegativeBinomial => {
                let counts = obj.prep.counts.as_ref().expect("a count panel");
                let (mut m2, mut excess) = (0.0, 0.0);
                for &i in &obj.rows {
                    let m = obj.prep.exposure[i] * obj.prep.period_mean[i] * y_bar;
                    m2 += m * m;
                    excess += (counts[i] - m).powi(2) - m;
                }
                if excess > 0.0 {
                    (m2 / excess).ln()
                } else {
                    5.0
                }
            }
        };
        let k_bs = bs_constant(obj, panel);

        // 1. Nested Bühlmann-Straub: flat complement at the mean, `Z` on
        // `ln Ẽ` with the raw slope 1 and intercept `-ln K`, `λ` as near 1 as
        // the bounds allow.
        let mut c_first = true;
        let scale = panel.standardization().log_lookback_exposure;
        let mut nested: Vec<f64> = (0..p)
            .map(|j| match layout.classes[j] {
                ParamClass::ComplementLevel => {
                    if c_first {
                        c_first = false;
                        clip(j, y_bar.ln())
                    } else {
                        0.0
                    }
                }
                ParamClass::ComplementSlope => 0.0,
                ParamClass::ZLevel => 0.0,
                ParamClass::ZSlope => 0.0,
                ParamClass::LogShape => clip(j, log_shape0),
                ParamClass::LogShapeSlope => clip(j, 0.0),
                ParamClass::DecayLevel => {
                    if obj.hi[j].is_finite() {
                        obj.hi[j]
                    } else {
                        6.0
                    }
                }
                ParamClass::DecaySlope => 0.0,
            })
            .collect();
        let z0 = layout.z_offset();
        let ln_k = k_bs.ln();
        let lookback_pos = self
            .z_features
            .features
            .iter()
            .position(|f| *f == CredibilityFeature::LogLookbackExposure);
        match (self.z_features.intercept, lookback_pos) {
            (true, Some(pos)) if scale.sd > 0.0 && scale.sd.is_finite() => {
                nested[z0] = scale.mean - ln_k;
                nested[z0 + 1 + pos] = scale.sd;
            }
            (true, _) => {
                // `Z = Ẽ / (Ẽ + K)` at the median lookback exposure.
                let mut lb: Vec<f64> = obj
                    .rows
                    .iter()
                    .map(|&i| obj.prep.lookback[i])
                    .filter(|v| *v > 0.0)
                    .collect();
                lb.sort_by(f64::total_cmp);
                let med = lb.get(lb.len() / 2).copied().unwrap_or(1.0);
                nested[z0] = med.ln() - ln_k;
            }
            _ => {}
        }
        for (j, v) in nested.iter_mut().enumerate() {
            if !matches!(layout.classes[j], ParamClass::DecayLevel) {
                *v = clip(j, *v);
            }
        }
        out.push(("nested_bs".to_string(), nested));

        // 2. The companion code's starting values.
        if self.n_starts > 1 {
            let mut z_slope_seen = false;
            let companion: Vec<f64> = (0..p)
                .map(|j| {
                    let v = match layout.classes[j] {
                        ParamClass::ZLevel => -1.0,
                        ParamClass::ZSlope if !z_slope_seen => {
                            z_slope_seen = true;
                            0.5
                        }
                        ParamClass::LogShape => {
                            if obj.priors[j].is_some() {
                                2.0
                            } else {
                                1.0
                            }
                        }
                        _ => 0.0,
                    };
                    clip(j, v)
                })
                .collect();
            out.push(("companion".to_string(), companion));
        }

        // 3. Seeded uniform draws within the bounds (a width of 4 around the
        // companion value for an infinite bound).
        for s in out.len()..self.n_starts {
            let mut rng = StreamRng::new(self.seed, s as u64);
            let x: Vec<f64> = (0..p)
                .map(|j| {
                    let (lo, hi) = (obj.lo[j], obj.hi[j]);
                    let (a, b) = match (lo.is_finite(), hi.is_finite()) {
                        (true, true) => (lo, hi),
                        (true, false) => (lo, lo + 4.0),
                        (false, true) => (hi - 4.0, hi),
                        (false, false) => (-2.0, 2.0),
                    };
                    a + rng.next_open01() * (b - a)
                })
                .collect();
            out.push(("uniform".to_string(), x));
        }
        // Fixed parameters take their values in every start.
        for (_, x) in out.iter_mut() {
            for (xj, fixed) in x.iter_mut().zip(&obj.fixed_values) {
                if let Some(v) = fixed {
                    *xj = *v;
                }
            }
        }
        out
    }

    /// Fits the model on the panel's estimation rows (`is_train` and positive
    /// exposure) by bounded projected Newton from several starts, keeping the
    /// best objective. Within a relative tolerance of 1e-12 (absolute below
    /// unit magnitude), a start that met the convergence test takes precedence.
    ///
    /// Fails when an estimation row has a response the family cannot take (a
    /// non-positive one for the gamma, a negative one for the Tweedie, a
    /// negative count for the count families), an undefined feature in a
    /// design it uses, or a non-positive fixed complement, and on an invalid
    /// specification (see [`LikelihoodFamily`] and [`Dispersion`]).
    pub fn fit(&self, panel: &ExperiencePanel) -> Result<LogisticCredibilityFit> {
        let obj = self.objective(panel)?;
        let layout = &obj.layout;
        let p = layout.p();
        let starts = self.start_points(&obj, panel);
        let mut summaries = Vec::with_capacity(starts.len());
        let mut minima = Vec::with_capacity(starts.len());
        for (kind, x) in starts {
            let free_x: Vec<f64> = obj.free.iter().map(|&j| x[j]).collect();
            let m = minimize_box(&obj, &free_x, self.tolerance, self.max_iterations);
            summaries.push(FitStart {
                kind,
                start: x,
                estimate: obj.expand(&m.x),
                objective: -m.value,
                converged: m.converged,
                iterations: m.iterations,
            });
            minima.push(m);
        }
        let Some(best) = best_minimum(&minima) else {
            return Err(Error::Data(
                "logistic credibility: no start reached a finite objective".into(),
            ));
        };
        let theta = obj.expand(&best.x);
        let fixed_mask: Vec<bool> = obj.fixed_values.iter().map(Option::is_some).collect();
        let at_bound: Vec<bool> = (0..p)
            .map(|j| {
                !fixed_mask[j]
                    && (theta[j] <= obj.lo[j] + 1e-9 * (1.0 + obj.lo[j].abs())
                        || theta[j] >= obj.hi[j] - 1e-9 * (1.0 + obj.hi[j].abs()))
            })
            .collect();
        let log_likelihood = obj.log_likelihood(&theta, None, None);
        let log_prior = obj.log_prior(&theta, None);
        let (covariance, model_covariance) = sandwich(&obj, &theta, &at_bound);
        let n_obs = obj.rows.len();
        let components = self.components_with(panel, &theta, None)?;
        let estimation = estimation_rows(panel, &obj, &components);
        Ok(LogisticCredibilityFit {
            model: self.clone(),
            names: layout.names.clone(),
            params: theta,
            fixed_mask,
            at_bound,
            covariance,
            model_covariance,
            log_likelihood,
            log_prior,
            n_obs,
            n_accounts: obj.n_clusters,
            weight_total: obj.weights.iter().sum(),
            converged: best.converged,
            iterations: best.iterations,
            gradient_norm: best.gradient_norm,
            starts: summaries,
            components,
            standardization: panel.standardization().clone(),
            max_lags: panel.max_lags(),
            calendar_normalization: panel.calendar_normalization(),
            lower: obj.lo.clone(),
            upper: obj.hi.clone(),
            estimation,
        })
    }

    /// The weighted log-likelihood `Σ w ln f(y_i)` of the model's family (the
    /// gamma `Gamma(y; shape, shape / rate)` by default, the Tweedie, or the
    /// count families with unit weights) on the panel's estimation rows at the parameters `params` (in the order of
    /// [`LogisticCredibility::parameter_names`]; `fixed` is ignored).
    pub fn log_likelihood(&self, panel: &ExperiencePanel, params: &[f64]) -> Result<f64> {
        let obj = self.objective(panel)?;
        check_len(params, obj.layout.p())?;
        Ok(obj.log_likelihood(params, None, None))
    }

    /// The gradient of [`LogisticCredibility::log_likelihood`] (analytic).
    pub fn log_likelihood_gradient(
        &self,
        panel: &ExperiencePanel,
        params: &[f64],
    ) -> Result<Vec<f64>> {
        let obj = self.objective(panel)?;
        check_len(params, obj.layout.p())?;
        let mut g = vec![0.0; params.len()];
        obj.log_likelihood(params, Some(&mut g), None);
        Ok(g)
    }

    /// The per-row components at the parameters `params` on every row of
    /// `panel` (for example the paper's printed parameters, or an exact
    /// nesting check). `fixed_complement` gives the complement per row of
    /// `panel` for a [`Complement::Fixed`] model (default: the model's own
    /// values).
    pub fn components(
        &self,
        panel: &ExperiencePanel,
        params: &[f64],
        fixed_complement: Option<&[f64]>,
    ) -> Result<CredibilityComponents> {
        self.validate(panel)?;
        check_len(
            params,
            self.layout(&panel.standardization().exposure_band_names)
                .p(),
        )?;
        self.components_with(panel, params, fixed_complement)
    }

    fn components_with(
        &self,
        panel: &ExperiencePanel,
        params: &[f64],
        fixed_complement: Option<&[f64]>,
    ) -> Result<CredibilityComponents> {
        let prep = self.prepare(panel, fixed_complement)?;
        let layout = self.layout(&panel.standardization().exposure_band_names);
        let n = prep.n;
        let mut out = CredibilityComponents {
            z: Vec::with_capacity(n),
            complement: Vec::with_capacity(n),
            experience: Vec::with_capacity(n),
            decay: Vec::with_capacity(n),
            rate: Vec::with_capacity(n),
            absolute_rate: Vec::with_capacity(n),
            implied_k: Vec::with_capacity(n),
            effective_lookback: Vec::with_capacity(n),
            mean_memory: Vec::with_capacity(n),
        };
        for i in 0..n {
            let e = self.eval_row(&prep, &layout, params, i);
            // The rate without the likelihood's floor, so an undefined input
            // gives NaN rather than the floor.
            let rate = if e.mu.is_nan()
                || e.c.is_nan()
                || (prep.has_history[i] && (e.z.is_nan() || e.f.is_nan()))
            {
                f64::NAN
            } else {
                e.mu
            };
            let lambda = e.lambda;
            out.z.push(e.z);
            out.complement.push(e.c);
            out.experience
                .push(if prep.has_history[i] { e.f } else { f64::NAN });
            out.decay.push(lambda);
            out.rate.push(rate);
            out.absolute_rate.push(rate * prep.period_mean[i]);
            out.implied_k.push(if prep.has_history[i] && e.z > 0.0 {
                prep.lookback[i] * (1.0 - e.z) / e.z
            } else {
                f64::NAN
            });
            out.effective_lookback.push(effective_lookback(lambda));
            out.mean_memory.push(if lambda.is_nan() {
                f64::NAN
            } else {
                1.0 / (1.0 - lambda)
            });
        }
        Ok(out)
    }
}

/// The log posterior of a [`LogisticCredibility`] model on one panel's
/// estimation rows, prepared once so it can be evaluated many times (by a
/// sampler, for instance): the objective that [`LogisticCredibility::fit`]
/// maximises, without its box bounds.
///
/// Positions are the free parameters (those not held by
/// [`LogisticCredibility::fix`]), in the order of
/// [`LogisticCredibilityPosterior::free_names`];
/// [`LogisticCredibilityPosterior::expand`] puts the fixed values back. The
/// log posterior is the weighted log-likelihood of
/// [`LogisticCredibility::log_likelihood`] plus the normal log priors of the
/// free parameters (a parameter without a prior adds nothing: a flat prior on
/// its scale), so with priors its maximum is the MAP fit of an unbounded
/// model.
#[derive(Debug)]
pub struct LogisticCredibilityPosterior<'a> {
    obj: Objective<'a>,
}

impl std::fmt::Debug for Objective<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Objective")
            .field("names", &self.layout.names)
            .field("rows", &self.rows.len())
            .finish()
    }
}

impl LogisticCredibility {
    /// The model's log posterior on `panel`'s estimation rows (training rows
    /// with positive exposure), prepared for repeated evaluation. Fails as
    /// [`LogisticCredibility::fit`] does on rows the family cannot take or an
    /// invalid specification.
    pub fn posterior(&self, panel: &ExperiencePanel) -> Result<LogisticCredibilityPosterior<'_>> {
        Ok(LogisticCredibilityPosterior {
            obj: self.objective(panel)?,
        })
    }
}

impl LogisticCredibilityPosterior<'_> {
    /// Every parameter's name, fixed ones included, in model order.
    pub fn names(&self) -> &[String] {
        &self.obj.layout.names
    }

    /// Indices (into [`LogisticCredibilityPosterior::names`]) of the free
    /// parameters, the coordinates of a position.
    pub fn free(&self) -> &[usize] {
        &self.obj.free
    }

    /// Names of the free parameters, in position order.
    pub fn free_names(&self) -> Vec<String> {
        self.obj
            .free
            .iter()
            .map(|&j| self.obj.layout.names[j].clone())
            .collect()
    }

    /// The normal prior of parameter `j` (model order), `None` for none
    /// (a flat prior, or the gamma prior of
    /// [`LogisticCredibilityPosterior::shape_gamma`]).
    pub fn prior(&self, j: usize) -> Option<NormalPrior> {
        self.obj.priors.get(j).copied().flatten()
    }

    /// The `Gamma(a, rate b)` prior on the shape `exp(log_shape)`, when the
    /// model has a `log_shape` and the priors set one, with `log_shape`'s
    /// index (model order).
    pub fn shape_gamma(&self) -> Option<(usize, (f64, f64))> {
        self.obj.shape_gamma
    }

    /// Whether parameter `j` (model order) has a proper prior: a normal one
    /// or the gamma prior on the shape.
    pub fn has_prior(&self, j: usize) -> bool {
        self.prior(j).is_some() || self.obj.shape_gamma.is_some_and(|(k, _)| k == j)
    }

    /// The outcome each estimation row's likelihood scores, in the order of
    /// [`LogisticCredibilityPosterior::rows`]: the observed count for the
    /// count families, otherwise the response on the modelling scale (the
    /// ratio, divided by its calendar period's mean when the panel
    /// normalises).
    pub fn scored_outcomes(&self) -> Vec<f64> {
        let o = &self.obj;
        match (o.model.family.is_count(), o.prep.counts.as_ref()) {
            (true, Some(counts)) => o.rows.iter().map(|&i| counts[i]).collect(),
            _ => o.rows.iter().map(|&i| o.prep.response[i]).collect(),
        }
    }

    /// The full parameter vector (model order) of a position.
    pub fn expand(&self, position: &[f64]) -> Vec<f64> {
        self.obj.expand(position)
    }

    /// The log posterior at a position (free parameters), up to the priors'
    /// normalising constants (included) and none other, with its gradient
    /// written to `gradient` when given (length `free().len()`).
    pub fn log_density(&self, position: &[f64], gradient: Option<&mut [f64]>) -> f64 {
        match gradient {
            Some(g) => {
                let v = -self.obj.negative(position, Some(&mut *g));
                for gk in g.iter_mut() {
                    *gk = -*gk;
                }
                v
            }
            None => -self.obj.negative(position, None),
        }
    }

    /// The weighted log-likelihood at a full parameter vector (model order).
    pub fn log_likelihood(&self, params: &[f64]) -> Result<f64> {
        check_len(params, self.obj.layout.p())?;
        Ok(self.obj.log_likelihood(params, None, None))
    }

    /// The log prior (the normal priors of the free parameters) at a full
    /// parameter vector.
    pub fn log_prior(&self, params: &[f64]) -> Result<f64> {
        check_len(params, self.obj.layout.p())?;
        Ok(self.obj.log_prior(params, None))
    }

    /// Each estimation row's weighted log density `w ln f(y)` at a full
    /// parameter vector, in the order of
    /// [`LogisticCredibilityPosterior::rows`]; they sum to
    /// [`LogisticCredibilityPosterior::log_likelihood`].
    pub fn pointwise_log_likelihood(&self, params: &[f64]) -> Result<Vec<f64>> {
        check_len(params, self.obj.layout.p())?;
        let mut out = Vec::with_capacity(self.obj.rows.len());
        self.obj
            .log_likelihood_rows(params, None, None, Some(&mut out));
        Ok(out)
    }

    /// The panel rows that are estimation rows, in likelihood order.
    pub fn rows(&self) -> &[usize] {
        &self.obj.rows
    }

    /// The case weights of the estimation rows (mean 1; 1 for the count
    /// families).
    pub fn weights(&self) -> &[f64] {
        &self.obj.weights
    }
}

fn effective_lookback(lambda: f64) -> f64 {
    if lambda.is_nan() {
        f64::NAN
    } else if lambda >= 1.0 {
        f64::INFINITY
    } else if lambda <= 0.0 {
        1.0
    } else {
        ((1.0 - LOOKBACK_COVERAGE).ln() / lambda.ln())
            .ceil()
            .max(1.0)
    }
}

fn check_len(params: &[f64], p: usize) -> Result<()> {
    if params.len() != p {
        return Err(Error::Data(format!(
            "expected {p} parameters, got {}",
            params.len()
        )));
    }
    Ok(())
}

/// Bühlmann-Straub `K` by the method of moments on the estimation rows, by
/// account (Morris's standard comparator); the median lookback exposure when
/// the between-account variance is not positive.
fn bs_constant(obj: &Objective<'_>, panel: &ExperiencePanel) -> f64 {
    let exposure = panel.exposure();
    let mut by: BTreeMap<usize, Vec<(f64, f64)>> = BTreeMap::new();
    for (r, &i) in obj.rows.iter().enumerate() {
        by.entry(obj.clusters[r])
            .or_default()
            .push((exposure[i], obj.prep.response[i]));
    }
    let mut w_tot = 0.0;
    let mut stats = Vec::new();
    let (mut s2_num, mut s2_den) = (0.0, 0.0);
    for rows in by.values() {
        let w: f64 = rows.iter().map(|r| r.0).sum();
        let f = rows.iter().map(|r| r.0 * r.1).sum::<f64>() / w;
        if rows.len() >= 2 {
            let s2 =
                rows.iter().map(|r| r.0 * (r.1 - f).powi(2)).sum::<f64>() / (rows.len() - 1) as f64;
            s2_num += (rows.len() - 1) as f64 * s2;
            s2_den += (rows.len() - 1) as f64;
        }
        w_tot += w;
        stats.push((w, f));
    }
    let fallback = || {
        let mut lb: Vec<f64> = obj
            .rows
            .iter()
            .map(|&i| obj.prep.lookback[i])
            .filter(|v| *v > 0.0)
            .collect();
        lb.sort_by(f64::total_cmp);
        lb.get(lb.len() / 2).copied().unwrap_or(1.0)
    };
    if s2_den == 0.0 || stats.len() < 2 {
        return fallback();
    }
    let sigma2 = s2_num / s2_den;
    let f_bar = stats.iter().map(|(w, f)| w * f).sum::<f64>() / w_tot;
    let ss_b: f64 = stats.iter().map(|(w, f)| w * (f - f_bar).powi(2)).sum();
    let c_w = w_tot - stats.iter().map(|(w, _)| w * w).sum::<f64>() / w_tot;
    let var_b = (ss_b - (stats.len() - 1) as f64 * sigma2) / c_w;
    let k = sigma2 / var_b;
    if var_b > 0.0 && k.is_finite() && k > 0.0 {
        k
    } else {
        fallback()
    }
}

/// Account-clustered sandwich covariance `c · A⁻¹ B A⁻¹` and the model-based
/// `A⁻¹` on the estimated parameters that are not at a bound, with `A` the
/// negative Hessian of the log posterior (prior curvature included) and `B`
/// the outer product of the per-account likelihood score sums; `c = G / (G -
/// 1) · (n - 1) / (n - p)` as in [`crate::Robust::Cluster`]. Fixed parameters
/// and parameters at a bound get `NaN`.
fn sandwich(obj: &Objective<'_>, theta: &[f64], at_bound: &[bool]) -> (Vec<f64>, Vec<f64>) {
    let p = obj.layout.p();
    let mut cov = vec![f64::NAN; p * p];
    let mut model = vec![f64::NAN; p * p];
    let interior: Vec<usize> = obj.free.iter().copied().filter(|&j| !at_bound[j]).collect();
    let m = interior.len();
    if m == 0 {
        return (cov, model);
    }
    let free_theta: Vec<f64> = obj.free.iter().map(|&j| theta[j]).collect();
    let h_free = obj.hessian(&free_theta);
    let k = obj.free.len();
    let pos: Vec<usize> = interior
        .iter()
        .map(|j| obj.free.iter().position(|f| f == j).unwrap())
        .collect();
    let mut a = vec![0.0; m * m];
    for (x, &px) in pos.iter().enumerate() {
        for (y, &py) in pos.iter().enumerate() {
            a[x * m + y] = h_free[px * k + py];
        }
    }
    let Some(l) = cholesky(&a, m) else {
        return (cov, model);
    };
    let a_inv = cholesky_inverse(&l, m);
    let mut row_scores = Vec::with_capacity(obj.rows.len() * p);
    obj.log_likelihood(theta, None, Some(&mut row_scores));
    let g = obj.n_clusters;
    let mut sums = vec![0.0; g * m];
    for (r, &c) in obj.clusters.iter().enumerate() {
        for (x, &j) in interior.iter().enumerate() {
            sums[c * m + x] += row_scores[r * p + j];
        }
    }
    let mut b = vec![0.0; m * m];
    for c in 0..g {
        let s = &sums[c * m..(c + 1) * m];
        for x in 0..m {
            for y in 0..m {
                b[x * m + y] += s[x] * s[y];
            }
        }
    }
    let n = obj.rows.len() as f64;
    let n_par = obj.free.len() as f64;
    let factor = if g > 1 && n > n_par {
        g as f64 / (g as f64 - 1.0) * (n - 1.0) / (n - n_par)
    } else {
        f64::NAN
    };
    // A⁻¹ B A⁻¹.
    let mut tmp = vec![0.0; m * m];
    for x in 0..m {
        for y in 0..m {
            tmp[x * m + y] = (0..m).map(|z| a_inv[x * m + z] * b[z * m + y]).sum();
        }
    }
    for (x, &jx) in interior.iter().enumerate() {
        for (y, &jy) in interior.iter().enumerate() {
            let v: f64 = (0..m).map(|z| tmp[x * m + z] * a_inv[z * m + y]).sum();
            cov[jx * p + jy] = factor * v;
            model[jx * p + jy] = a_inv[x * m + y];
        }
    }
    (cov, model)
}

impl LogisticCredibilityFit {
    /// The model that was fitted.
    pub fn model(&self) -> &LogisticCredibility {
        &self.model
    }

    /// Parameter names, in order.
    pub fn names(&self) -> &[String] {
        &self.names
    }

    /// Parameter estimates (fixed parameters at their values).
    pub fn params(&self) -> &[f64] {
        &self.params
    }

    /// A parameter by name.
    pub fn param(&self, name: &str) -> Option<f64> {
        self.names
            .iter()
            .position(|n| n == name)
            .map(|j| self.params[j])
    }

    /// Whether each parameter was held fixed.
    pub fn fixed(&self) -> &[bool] {
        &self.fixed_mask
    }

    /// Whether each estimated parameter ended at a bound (its standard error
    /// is `NaN`; use a profile likelihood instead).
    pub fn at_bound(&self) -> &[bool] {
        &self.at_bound
    }

    /// Account-clustered sandwich covariance, row-major `p × p` (`NaN` rows
    /// and columns for fixed parameters and parameters at a bound).
    pub fn covariance(&self) -> &[f64] {
        &self.covariance
    }

    /// Account-clustered sandwich standard errors (`NaN` for fixed parameters
    /// and parameters at a bound).
    pub fn standard_errors(&self) -> Vec<f64> {
        let p = self.params.len();
        (0..p).map(|j| self.covariance[j * p + j].sqrt()).collect()
    }

    /// Model-based standard errors from the inverse negative Hessian of the
    /// log posterior, which ignore the case weights' pseudo-likelihood and the
    /// clustering by account (reported for comparison only).
    pub fn model_standard_errors(&self) -> Vec<f64> {
        let p = self.params.len();
        (0..p)
            .map(|j| self.model_covariance[j * p + j].sqrt())
            .collect()
    }

    /// Weighted log-likelihood at the estimate.
    pub fn log_likelihood(&self) -> f64 {
        self.log_likelihood
    }

    /// Log prior density at the estimate (`0` without priors).
    pub fn log_prior(&self) -> f64 {
        self.log_prior
    }

    /// Log posterior (the maximised objective): `log_likelihood + log_prior`.
    pub fn log_posterior(&self) -> f64 {
        self.log_likelihood + self.log_prior
    }

    /// Number of estimation rows.
    pub fn n_obs(&self) -> usize {
        self.n_obs
    }

    /// Number of accounts (clusters) among the estimation rows.
    pub fn n_accounts(&self) -> usize {
        self.n_accounts
    }

    /// Number of estimated (not fixed) parameters.
    pub fn n_estimated(&self) -> usize {
        self.fixed_mask.iter().filter(|f| !**f).count()
    }

    /// Whether the best start met the convergence tolerance.
    pub fn converged(&self) -> bool {
        self.converged
    }

    /// Newton iterations of the best start.
    pub fn iterations(&self) -> usize {
        self.iterations
    }

    /// Largest projected-gradient component of the negative log posterior at
    /// the estimate.
    pub fn gradient_norm(&self) -> f64 {
        self.gradient_norm
    }

    /// Every start of the search, in order.
    pub fn starts(&self) -> &[FitStart] {
        &self.starts
    }

    /// Per-row components on the fitted panel (every row, estimation or not).
    pub fn components(&self) -> &CredibilityComponents {
        &self.components
    }

    /// `Z`'s intercept and slope on the raw `ln Ẽ` scale, `(a, b)` with
    /// `Z = Λ(a + b ln Ẽ)`, when `Z`'s design is an intercept and
    /// `log_lookback_exposure` alone; `K_i = e^(-a) Ẽ_i^(1 - b)`, and rolling
    /// Bühlmann-Straub is `b = 1`, `a = -ln K`.
    pub fn raw_z_coefficients(&self) -> Option<(f64, f64)> {
        let d = &self.model.z_features;
        if !(d.intercept && d.features == [CredibilityFeature::LogLookbackExposure]) {
            return None;
        }
        let scale = self.standardization.log_lookback_exposure;
        let j = self.names.iter().position(|n| n == "z.intercept")?;
        let (a, b) = (self.params[j], self.params[j + 1]);
        Some((a - b * scale.mean / scale.sd, b / scale.sd))
    }

    /// Components for the rows of another panel (held-out periods, renewals,
    /// new accounts), built with this fit's training standardisation
    /// ([`ExperiencePanel::from_standardization`] with the training panel's
    /// [`ExperiencePanel::standardization`]) or the training panel itself.
    ///
    /// A row without lookback exposure gets `Z = 0` and the complement. An
    /// unseen account's size features use the panel's as-of rule (the mean of
    /// its positive exposures up to the row's period). A row whose design
    /// uses an undefined feature (such as `cv` with one lag, or an exposure
    /// band for an account without positive exposure) gets `NaN` components.
    /// `fixed_complement` gives the complement per row of `panel` for a
    /// [`Complement::Fixed`] model and is required for one.
    pub fn predict(
        &self,
        panel: &ExperiencePanel,
        fixed_complement: Option<&[f64]>,
    ) -> Result<CredibilityComponents> {
        if panel.max_lags() != self.max_lags {
            return Err(Error::Data(format!(
                "the panel has max_lags {} but the fit used {}",
                panel.max_lags(),
                self.max_lags
            )));
        }
        if panel.calendar_normalization() != self.calendar_normalization {
            return Err(Error::Data(
                "the panel's calendar normalisation differs from the fit's".into(),
            ));
        }
        if !same_standardization(panel.standardization(), &self.standardization) {
            return Err(Error::Data(
                "the panel's standardisation differs from the fit's training standardisation; \
                 build it with ExperiencePanel::from_standardization"
                    .into(),
            ));
        }
        if matches!(self.model.complement, Complement::Fixed(_)) && fixed_complement.is_none() {
            return Err(Error::Data(
                "a fixed-complement fit needs the complement for the scoring panel's rows".into(),
            ));
        }
        self.model
            .components_with(panel, &self.params, fixed_complement)
    }

    /// Likelihood-ratio test of this fit against a `restricted` fit of a
    /// nested model: `2 (ℓ - ℓ_restricted)` on the weighted log-likelihoods,
    /// with `df` the difference in estimated parameters and the `χ²(df)`
    /// upper tail as the p-value.
    ///
    /// It returns inference only for what it can establish, and fails
    /// otherwise:
    ///
    /// - both fits converged and are maximum-likelihood fits (no priors: a
    ///   difference of posterior modes is not a likelihood ratio);
    /// - the same estimation rows, matched by account and period in any
    ///   order, with the same responses, case weights (so the same `ω`),
    ///   fixed complements and histories, and the same values of the
    ///   standardised features and exposure bands that either model reads,
    ///   to a relative `1e-9` (a feature or band partition that neither model
    ///   reads may differ; a column whose coefficient is fixed at 0 is not
    ///   read, one fixed elsewhere is an offset and is);
    /// - the same blend and complement kind, and no aliased or unidentified
    ///   design, judged on the rows each part can move somewhere in the fit's
    ///   family (the complement every row; `Z` a row with a usable lag,
    ///   unless the complement and the historical rate are the same constant
    ///   on that row throughout the family, judged from the row's design
    ///   entries and the fixed coefficients, so a free column whose entry is
    ///   0 there cannot move it; the decay a row whose usable lags take two
    ///   or more values): a repeated column, a free coefficient of
    ///   a part that acts on no row, a free band column of a band none of
    ///   those rows has, a free column (intercept, band or continuous
    ///   feature) whose design entry as the fit evaluates it is exactly 0
    ///   on every one of those rows, an exact null direction, or a free
    ///   intercept with a free column for every band of those rows. A column
    ///   fixed at any value is an offset and does not alias; a small nonzero
    ///   entry is a direction, and collinearity between distinct columns is
    ///   not detected;
    /// - the whole restricted family lies in the full family, judged on
    ///   what the likelihood reads rather than on one parametrisation. In
    ///   each part (complement, `Z`, decay) the intercept `I` and band
    ///   coefficients `B_g` enter only as the levels `η_g = I + B_g` of the
    ///   groups of the estimation rows the part acts on (each band present,
    ///   and rows without a band, where `B = 0`); an absent coefficient is 0, a fixed one a
    ///   point and a free one its bounds, infinite ones included. A level
    ///   vector has a representation in the full model's box exactly when
    ///   every `η_g` lies in `[L_I + L_g, U_I + U_g]` and every `η_g - η_h`
    ///   is at most `U_g - L_h`, so the restricted family nests when the
    ///   ranges of its `η_g` (sums of ranges) and of its `η_g - η_h` (the
    ///   intercept cancels) meet these bounds. Every other coefficient maps
    ///   to the full coefficient of the same column. A fixed continuous offset
    ///   is equivalent to zero if its design entry is zero on every row where
    ///   either family's part acts. An absent column takes zero. The restricted
    ///   range must lie inside the full bounds or equal the full fixed value.
    ///   This is containment of the families, not a check at the fitted
    ///   point;
    /// - a part that acts on no row in either family (all its coefficients
    ///   fixed) enters neither likelihood, so its design and values need not
    ///   correspond: a fixed decay with one usable lag per row is the model
    ///   without one;
    /// - `λ = 1` (no decay) against a decay design is a limit, accepted only
    ///   when every group's decay level can grow without bound at once (the
    ///   intercept unbounded above, or every group's band when every row has
    ///   one), and flagged `boundary`; under finite bounds such as the
    ///   default `logit λ ≤ 6` it is refused;
    /// - fewer estimated parameters in the restricted fit, and a restricted
    ///   log-likelihood not above the full one beyond `1e-6 (1 + |ℓ|)`.
    ///
    /// The caller remains responsible for the restriction being the
    /// hypothesis of interest. `boundary` is set when either fit has a
    /// parameter at a bound, the restricted fit lies on a real edge of the
    /// full family (a constraint that every member of the full family meets
    /// with equality, such as equal band levels where no column reads the
    /// bands, is not an edge), or for the `λ = 1` limit. The p-value is
    /// approximate with unequal case weights (`weighted`, case weights
    /// spread by more than a relative
    /// `1e-12`) and on a boundary (`boundary`).
    pub fn likelihood_ratio_test(
        &self,
        restricted: &LogisticCredibilityFit,
    ) -> Result<LikelihoodRatioTest> {
        let refuse = |why: String| -> Result<LikelihoodRatioTest> {
            Err(Error::Data(format!("likelihood-ratio test: {why}")))
        };
        for (fit, label) in [(self, "full"), (restricted, "restricted")] {
            if !fit.converged {
                return refuse(format!(
                    "the {label} fit did not converge (gradient norm {:.3e}); its log-likelihood is not a maximum",
                    fit.gradient_norm
                ));
            }
            if !fit.model.priors.is_empty() {
                return refuse(format!(
                    "the {label} fit has priors; the test compares maximum-likelihood fits, not posterior modes"
                ));
            }
        }
        let (full_model, sub_model) = (&self.model, &restricted.model);
        let (mut used, mut bands, full_zero_offsets) = self.used_inputs(restricted);
        let (sub_used, sub_bands, sub_zero_offsets) = restricted.used_inputs(self);
        for (u, v) in used.iter_mut().zip(sub_used) {
            *u |= v;
        }
        bands |= sub_bands;
        if full_model.family != sub_model.family {
            return refuse(format!(
                "the fits use different likelihoods ({} and {}), so their log-likelihoods are not comparable",
                describe_family(full_model.family),
                describe_family(sub_model.family)
            ));
        }
        let reads_exposure = full_model.family.is_count()
            || full_model.dispersion == Dispersion::ByExposure
            || sub_model.dispersion == Dispersion::ByExposure;
        if let Some(why) = row_mismatch(
            &self.estimation,
            &restricted.estimation,
            used,
            bands,
            reads_exposure,
        ) {
            return refuse(why);
        }
        if (full_model.dispersion == Dispersion::ByExposure
            || sub_model.dispersion == Dispersion::ByExposure)
            && !close(
                self.standardization.log_exposure.mean,
                restricted.standardization.log_exposure.mean,
            )
        {
            return refuse(
                "the fits centre the dispersion predictor at different means of ln E".into(),
            );
        }
        if full_model.blend != sub_model.blend {
            return refuse("the fits blend differently, so the models are not nested".into());
        }
        let (full_fixed_complement, sub_fixed_complement) = (
            matches!(full_model.complement, Complement::Fixed(_)),
            matches!(sub_model.complement, Complement::Fixed(_)),
        );
        if full_fixed_complement != sub_fixed_complement {
            return refuse(
                "one complement is fixed and the other estimated, so the models are not nested"
                    .into(),
            );
        }
        for (fit, label) in [(self, "full"), (restricted, "restricted")] {
            if let Some(why) = fit.aliased() {
                return refuse(format!(
                    "the {label} fit is aliased ({why}), so its parameters and degrees of freedom are not identified"
                ));
            }
        }
        // Levels: a part's intercept `I` and band coefficients `B_b` enter
        // the likelihood only as `η_g = I + B_g` for each group `g` of the
        // estimation rows (a band, or rows without one, where `B = 0`).
        // The groups a part acts on in either family.
        let groups_of = |part: &str| -> Vec<Option<usize>> {
            let mut g = self.level_groups(part);
            g.extend(restricted.level_groups(part));
            g.into_iter().collect()
        };
        // A part that acts on no row in either family (its coefficients all
        // fixed, since a free one was refused above) does not enter either
        // likelihood: its design and values need not correspond.
        let inert = |part: &str| part != "complement" && groups_of(part).is_empty();
        let n_bands = self
            .standardization
            .exposure_band_names
            .len()
            .max(restricted.standardization.exposure_band_names.len());
        let band_names = &self.standardization.exposure_band_names;
        let label = |g: Option<usize>| match g {
            None => "rows without a band".to_string(),
            Some(k) => format!(
                "band {}",
                band_names.get(k).cloned().unwrap_or(k.to_string())
            ),
        };
        let pick = |b: &[(f64, f64)], g: Option<usize>| g.map_or((0.0, 0.0), |k| b[k + 1]);
        let at = |v: &[f64], g: Option<usize>| g.map_or(0.0, |k| v[k + 1]);
        let tol = |v: f64| 1e-9 * (1.0 + v.abs());
        let le = |x: f64, y: f64| x <= y || (y.is_finite() && x <= y + tol(y));
        // No decay against a decay design: `λ = 1` only as `logit λ → +∞` on
        // every group at once, so the intercept unbounded above, or every
        // group's band (and no row without one).
        let limit = match (&full_model.decay_features, &sub_model.decay_features) {
            _ if inert("decay") => false,
            (None, Some(_)) => {
                return refuse(
                    "the restricted model estimates a decay that the full model fixes at λ = 1"
                        .into(),
                );
            }
            (Some(_), None) => {
                let (full_levels, _) = self.level_box("decay", n_bands);
                let groups = groups_of("decay");
                let reaches = full_levels[0].1 == f64::INFINITY
                    || groups
                        .iter()
                        .all(|g| g.is_some_and(|k| full_levels[k + 1].1 == f64::INFINITY));
                if !reaches {
                    let hi = groups
                        .iter()
                        .map(|&g| full_levels[0].1 + pick(&full_levels, g).1)
                        .fold(f64::INFINITY, f64::min);
                    return refuse(format!(
                        "the restricted model has no decay (λ = 1), which the full model's decay design cannot reach: \
                         its decay level is bounded above by {hi} (λ ≤ {:.6}) or fixed; set an infinite upper bound on \
                         decay_level to test λ = 1 as a boundary limit",
                        logistic(hi)
                    ));
                }
                true
            }
            _ => false,
        };
        let mut on_bound = limit;
        // The level vector of every member of the restricted family has a
        // representation in the full family's box exactly when each `η_g`
        // lies in `[L_I + L_g, U_I + U_g]` and each difference `η_g - η_h`
        // is at most `U_g - L_h` (the intervals `[η_g - U_g, η_g - L_g]`
        // and the intercept's then meet pairwise, so all meet). Over the
        // restricted family `η_g` ranges over the sum of its intercept's and
        // band's ranges, and `η_g - η_h` over the difference of the bands'
        // ranges, the common intercept cancelling.
        for (part, design) in designs(full_model) {
            if design.is_none() || (limit && part == "decay") || inert(part) {
                continue;
            }
            let (full_levels, _) = self.level_box(part, n_bands);
            let (sub_levels, sub_values) = restricted.level_box(part, n_bands);
            // A constraint that every member of the full family meets with
            // equality (fixed or absent coefficients) is a structural
            // equality of the family, not a boundary of it.
            let point = |r: (f64, f64)| r.0 == r.1;
            let groups = groups_of(part);
            for &g in &groups {
                let (fg, sg) = (pick(&full_levels, g), pick(&sub_levels, g));
                let (a, b) = (sub_levels[0].0 + sg.0, sub_levels[0].1 + sg.1);
                let (l, u) = (full_levels[0].0 + fg.0, full_levels[0].1 + fg.1);
                if !(le(l, a) && le(b, u)) {
                    return refuse(format!(
                        "the restricted family's {part} level for {} ranges over [{a}, {b}], outside the full \
                         model's [{l}, {u}]; the families are not nested",
                        label(g)
                    ));
                }
                let v = sub_values[0] + at(&sub_values, g);
                if !(point(full_levels[0]) && point(fg))
                    && ((l.is_finite() && v <= l + tol(l)) || (u.is_finite() && v >= u - tol(u)))
                {
                    on_bound = true;
                }
                for &h in &groups {
                    if h == g {
                        continue;
                    }
                    let spread = sg.1 - pick(&sub_levels, h).0;
                    let allowed = fg.1 - pick(&full_levels, h).0;
                    if !le(spread, allowed) {
                        return refuse(format!(
                            "the restricted family's {part} levels for {} and {} differ by up to {spread}, more than \
                             the full model's {allowed}; the families are not nested",
                            label(g),
                            label(h)
                        ));
                    }
                    let d = at(&sub_values, g) - at(&sub_values, h);
                    if !(point(fg) && point(pick(&full_levels, h)))
                        && allowed.is_finite()
                        && d >= allowed - tol(allowed)
                    {
                        on_bound = true;
                    }
                }
            }
        }
        // Other coefficients map by name: the range of each over the
        // restricted family, and its value at the restricted fit.
        let p_full = self.names.len();
        let mut lo = vec![0.0; p_full];
        let mut hi = vec![0.0; p_full];
        let mut at_fit = vec![0.0; p_full];
        let inert_name = |name: &str| {
            ["z", "decay"]
                .iter()
                .any(|part| name.starts_with(&format!("{part}.")) && inert(part))
        };
        for (j, name) in restricted.names.iter().enumerate() {
            if restricted.level_of(name).is_some()
                || inert_name(name)
                || sub_zero_offsets.contains(name)
            {
                continue;
            }
            let (a, b) = if restricted.fixed_mask[j] {
                (restricted.params[j], restricted.params[j])
            } else {
                (restricted.lower[j], restricted.upper[j])
            };
            let Some(k) = self.names.iter().position(|n| n == name) else {
                if restricted.fixed_mask[j] && restricted.params[j] == 0.0 {
                    continue; // a column fixed at 0 contributes nothing
                }
                return refuse(format!(
                    "the restricted parameter {name:?} ({}) has no counterpart in the full model",
                    if restricted.fixed_mask[j] {
                        format!("fixed at {}", restricted.params[j])
                    } else {
                        "free".to_string()
                    }
                ));
            };
            lo[k] += a;
            hi[k] += b;
            at_fit[k] += restricted.params[j];
        }
        for (k, name) in self.names.iter().enumerate() {
            if (limit && name.starts_with("decay."))
                || self.level_of(name).is_some()
                || inert_name(name)
            {
                continue;
            }
            let (a, b) = (lo[k], hi[k]);
            if self.fixed_mask[k] {
                let c = if full_zero_offsets.contains(name) {
                    0.0
                } else {
                    self.params[k]
                };
                if (a - c).abs() > tol(c) || (b - c).abs() > tol(c) {
                    return refuse(format!(
                        "the full model fixes {name:?} at {c}, where the restricted family ranges over [{a}, {b}]; \
                         the families are not nested"
                    ));
                }
            } else {
                let (l, u) = (self.lower[k], self.upper[k]);
                if !(le(l, a) && le(b, u)) {
                    return refuse(format!(
                        "the restricted family ranges over [{a}, {b}] for {name:?}, outside the full model's \
                         bounds [{l}, {u}]; the families are not nested"
                    ));
                }
                let v = at_fit[k];
                if (l.is_finite() && v <= l + tol(l)) || (u.is_finite() && v >= u - tol(u)) {
                    on_bound = true;
                }
            }
        }
        let (n_full, n_sub) = (self.n_estimated(), restricted.n_estimated());
        if n_full <= n_sub {
            return refuse(format!(
                "the restricted fit estimates {n_sub} parameters, not fewer than the full fit's {n_full}"
            ));
        }
        let df = n_full - n_sub;
        let mut statistic = 2.0 * (self.log_likelihood - restricted.log_likelihood);
        let tol = 1e-6 * (1.0 + self.log_likelihood.abs());
        if statistic < -2.0 * tol {
            return refuse(format!(
                "the restricted fit's log-likelihood {} exceeds the full fit's {}; the full fit is not at its maximum",
                restricted.log_likelihood, self.log_likelihood
            ));
        }
        statistic = statistic.max(0.0);
        let p_value = if statistic == 0.0 {
            1.0
        } else {
            gamma_inc(df as f64 / 2.0, statistic / 2.0).1
        };
        let boundary =
            on_bound || self.at_bound.iter().any(|b| *b) || restricted.at_bound.iter().any(|b| *b);
        // Case weights are normalised to mean 1, so equal exposures give
        // weights within a few ulps of 1: unequal means a relative spread
        // above `1e-12`, which a genuinely small weight still shows.
        let (w_min, w_max) = self
            .estimation
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), r| {
                (a.min(r.weight), b.max(r.weight))
            });
        let weighted = w_max - w_min > 1e-12 * w_max;
        Ok(LikelihoodRatioTest {
            statistic,
            df,
            p_value,
            weighted,
            boundary,
        })
    }
}

/// The predictive distribution of each row of a panel at the fitted
/// parameters (process variation only: the parameters are taken as known),
/// with an equal-tailed interval ([`LogisticCredibilityFit::predictive`]).
///
/// The target is the panel's response (the loss ratio or rate on the
/// modelling scale) for the gamma and Tweedie, and the claim count for the
/// Poisson and negative binomial. Rows without positive exposure or without a
/// positive finite rate have `NaN` throughout.
#[derive(Debug, Clone, PartialEq)]
pub struct PredictiveIntervals {
    /// Nominal coverage of the interval, in `(0, 1)`.
    pub level: f64,
    /// `"response"` (gamma, Tweedie) or `"count"` (Poisson, negative
    /// binomial).
    pub target: &'static str,
    /// Predictive mean: the rate, or `E · rate` (times the period mean of a
    /// calendar-normalised panel) for counts.
    pub mean: Vec<f64>,
    /// The row's shape `exp(log_shape_it)` (the gamma shape, the Tweedie's
    /// `1 / φ`, the negative binomial's size; `NaN` for the Poisson).
    pub shape: Vec<f64>,
    /// Lower end, the `(1 - level) / 2` quantile.
    pub lower: Vec<f64>,
    /// Upper end, the `(1 + level) / 2` quantile.
    pub upper: Vec<f64>,
    /// The observed response or count of the row.
    pub observed: Vec<f64>,
}

/// Empirical coverage of the predictive intervals on chosen rows, overall
/// and by exposure band ([`LogisticCredibilityFit::coverage`]).
#[derive(Debug, Clone, PartialEq)]
pub struct PredictiveCoverage {
    /// Nominal coverage.
    pub level: f64,
    /// Rows scored (chosen, with a defined interval and observation).
    pub n: usize,
    /// Rows whose observation lies in its interval, ends included.
    pub covered: usize,
    /// `covered / n` (`NaN` when `n = 0`).
    pub rate: f64,
    /// The same by exposure band, in the panel's band order (rows without a
    /// band are left out of the bands but counted overall).
    pub bands: Vec<BandCoverage>,
}

/// Coverage within one exposure band.
#[derive(Debug, Clone, PartialEq)]
pub struct BandCoverage {
    /// Band label.
    pub band: String,
    /// Rows scored in the band.
    pub n: usize,
    /// Rows covered.
    pub covered: usize,
    /// `covered / n` (`NaN` when `n = 0`).
    pub rate: f64,
}

/// A profile-likelihood interval for one parameter
/// ([`LogisticCredibilityFit::profile_interval`]).
#[derive(Debug, Clone, PartialEq)]
pub struct ProfileInterval {
    /// The parameter.
    pub name: String,
    /// Its maximum-likelihood estimate.
    pub estimate: f64,
    /// Nominal coverage.
    pub level: f64,
    /// Lower end: where the profile log-likelihood falls `χ²₁(level) / 2`
    /// below the maximum, or the parameter's lower bound.
    pub lower: f64,
    /// Upper end, likewise.
    pub upper: f64,
    /// Whether the lower end is the bound rather than a crossing (the
    /// interval is open there: the data do not exclude the bound).
    pub lower_open: bool,
    /// Whether the upper end is the bound.
    pub upper_open: bool,
    /// Whether the case weights differ from 1, so the weighted
    /// log-likelihood is a quasi-likelihood and the interval approximate.
    pub weighted: bool,
    /// Refits taken.
    pub evaluations: usize,
}

/// A row's predictive distribution.
enum RowDistribution {
    Gamma(Gamma),
    Tweedie(Tweedie),
    Poisson(Poisson),
    NegativeBinomial(NegativeBinomial),
}

impl RowDistribution {
    fn quantile(&self, q: f64) -> f64 {
        let value = match self {
            Self::Gamma(d) => d.quantile(q),
            Self::Tweedie(d) => d.quantile(q),
            Self::Poisson(d) => d.quantile(q).map(|k| k as f64),
            Self::NegativeBinomial(d) => d.quantile(q).map(|k| k as f64),
        };
        value.unwrap_or(f64::NAN)
    }
}

impl LogisticCredibilityFit {
    /// The dispersion coefficients `(φ0, φ1)` of
    /// `log_shape_it = φ0 + φ1 ln E_it` on the raw exposure (Morris 2026,
    /// Section 2.5.2): `φ1` is the parameter `log_shape.log_exposure` and
    /// `φ0 = log_shape - φ1 m`, with `m` the training mean of `ln E` at which
    /// `log_shape` is centred. `φ1 = 0` and `φ0 = log_shape` under
    /// [`Dispersion::Constant`]; `None` for the Poisson, which has none.
    pub fn dispersion_coefficients(&self) -> Option<(f64, f64)> {
        let s = self.names.iter().position(|n| n == "log_shape")?;
        let slope = self
            .names
            .iter()
            .position(|n| n == "log_shape.log_exposure")
            .map_or(0.0, |j| self.params[j]);
        let centre = if slope == 0.0 {
            0.0
        } else {
            self.standardization.log_exposure.mean
        };
        Some((self.params[s] - slope * centre, slope))
    }

    /// Each row's predictive distribution at the fitted parameters, as
    /// [`RowDistribution`]s, with the mean, shape and observation.
    #[allow(clippy::type_complexity)]
    fn row_distributions(
        &self,
        panel: &ExperiencePanel,
        fixed_complement: Option<&[f64]>,
    ) -> Result<(Vec<Option<RowDistribution>>, Vec<f64>, Vec<f64>, Vec<f64>)> {
        let components = self.predict(panel, fixed_complement)?;
        let family = self.model.family;
        let (phi0, phi1) = self.dispersion_coefficients().unwrap_or((0.0, 0.0));
        let counts = panel.counts();
        let n = panel.n_rows();
        let (mut dists, mut means, mut shapes, mut observed) = (
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
        );
        for i in 0..n {
            let e = panel.exposure()[i];
            let rate = components.rate[i];
            let ls = phi0 + phi1 * e.ln();
            let shape = if family.has_dispersion() {
                ls.exp()
            } else {
                f64::NAN
            };
            let (obs, mean) = if family.is_count() {
                let c = counts.map_or(f64::NAN, |c| c[i]);
                (c, e * panel.row_period_means()[i] * rate)
            } else {
                (panel.response()[i], rate)
            };
            let usable = e > 0.0 && rate.is_finite() && rate > 0.0 && mean > 0.0;
            let dist = if !usable {
                None
            } else {
                match family {
                    LikelihoodFamily::Gamma => Gamma::new(shape, mean / shape)
                        .ok()
                        .map(RowDistribution::Gamma),
                    LikelihoodFamily::Tweedie { power } => Tweedie::new(mean, (-ls).exp(), power)
                        .ok()
                        .map(RowDistribution::Tweedie),
                    LikelihoodFamily::Poisson => {
                        Poisson::new(mean).ok().map(RowDistribution::Poisson)
                    }
                    LikelihoodFamily::NegativeBinomial => {
                        NegativeBinomial::new(shape, mean / shape)
                            .ok()
                            .map(RowDistribution::NegativeBinomial)
                    }
                }
            };
            let defined = dist.is_some();
            dists.push(dist);
            means.push(if defined { mean } else { f64::NAN });
            shapes.push(if defined { shape } else { f64::NAN });
            observed.push(obs);
        }
        Ok((dists, means, shapes, observed))
    }

    /// The predictive distribution of every row of `panel` at the fitted
    /// parameters and its equal-tailed interval of nominal coverage `level`
    /// (Morris 2026, Section 2.5.2). The rows' rates are
    /// [`LogisticCredibilityFit::predict`]'s, so `panel` is the training
    /// panel or one built with the fit's standardisation; `fixed_complement`
    /// as there.
    ///
    /// The interval takes the parameters as known (the paper's Tier 3
    /// intervals add their posterior uncertainty, #1236), so it is narrower
    /// than a Bayesian one. A count interval's ends are the smallest counts
    /// whose distribution function reaches each tail probability. The gamma
    /// has no mass at 0, so a zero response falls outside every gamma
    /// interval.
    pub fn predictive(
        &self,
        panel: &ExperiencePanel,
        level: f64,
        fixed_complement: Option<&[f64]>,
    ) -> Result<PredictiveIntervals> {
        check_level(level)?;
        let (dists, mean, shape, observed) = self.row_distributions(panel, fixed_complement)?;
        let (lo_q, hi_q) = ((1.0 - level) / 2.0, (1.0 + level) / 2.0);
        let (lower, upper) = dists
            .iter()
            .map(|d| {
                d.as_ref().map_or((f64::NAN, f64::NAN), |d| {
                    (d.quantile(lo_q), d.quantile(hi_q))
                })
            })
            .unzip();
        Ok(PredictiveIntervals {
            level,
            target: if self.model.family.is_count() {
                "count"
            } else {
                "response"
            },
            mean,
            shape,
            lower,
            upper,
            observed,
        })
    }

    /// Quantiles of each row's predictive distribution at the fitted
    /// parameters: row-major, `panel.n_rows() × probs.len()` (`NaN` for a
    /// row without a distribution; see [`LogisticCredibilityFit::predictive`]).
    pub fn predictive_quantiles(
        &self,
        panel: &ExperiencePanel,
        probs: &[f64],
        fixed_complement: Option<&[f64]>,
    ) -> Result<Vec<f64>> {
        for &q in probs {
            if !(q > 0.0 && q < 1.0) {
                return Err(Error::InvalidParameter {
                    name: "probs",
                    value: q,
                    reason: "each probability must lie in (0, 1)",
                });
            }
        }
        let (dists, ..) = self.row_distributions(panel, fixed_complement)?;
        let mut out = Vec::with_capacity(dists.len() * probs.len());
        for d in &dists {
            for &q in probs {
                out.push(d.as_ref().map_or(f64::NAN, |d| d.quantile(q)));
            }
        }
        Ok(out)
    }

    /// Empirical coverage of the predictive intervals of nominal `level` on
    /// the rows of `panel` where `rows` is true (typically the held-out
    /// rows), overall and by the panel's exposure bands. A row counts when
    /// its interval and observation are defined; it is covered when
    /// `lower ≤ observed ≤ upper`.
    pub fn coverage(
        &self,
        panel: &ExperiencePanel,
        rows: &[bool],
        level: f64,
        fixed_complement: Option<&[f64]>,
    ) -> Result<PredictiveCoverage> {
        if rows.len() != panel.n_rows() {
            return Err(Error::Data(format!(
                "rows has {} entries for {} panel rows",
                rows.len(),
                panel.n_rows()
            )));
        }
        let p = self.predictive(panel, level, fixed_complement)?;
        let names = &panel.standardization().exposure_band_names;
        let mut by_band = vec![(0usize, 0usize); names.len()];
        let (mut n, mut covered) = (0, 0);
        for (i, &chosen) in rows.iter().enumerate() {
            let (lo, hi, y) = (p.lower[i], p.upper[i], p.observed[i]);
            if !chosen || lo.is_nan() || hi.is_nan() || !y.is_finite() {
                continue;
            }
            let hit = lo <= y && y <= hi;
            n += 1;
            covered += usize::from(hit);
            if let Some(k) = panel.exposure_band_indices()[i]
                && k < by_band.len()
            {
                by_band[k].0 += 1;
                by_band[k].1 += usize::from(hit);
            }
        }
        let rate = |c: usize, n: usize| {
            if n == 0 {
                f64::NAN
            } else {
                c as f64 / n as f64
            }
        };
        Ok(PredictiveCoverage {
            level,
            n,
            covered,
            rate: rate(covered, n),
            bands: names
                .iter()
                .zip(&by_band)
                .map(|(name, &(n, c))| BandCoverage {
                    band: name.clone(),
                    n,
                    covered: c,
                    rate: rate(c, n),
                })
                .collect(),
        })
    }

    /// The profile-likelihood interval of the parameter `name` at nominal
    /// coverage `level`: the values where `2 (ℓ̂ - ℓ_p) = χ²₁(level)`, with
    /// `ℓ_p` the log-likelihood maximised over the other parameters (Morris
    /// 2026, Section 2.3: Hessian intervals fail near the bounds of `λ`).
    /// Each point is a refit with `name` fixed, warm-started from the
    /// neighbouring point and from the fit, so it can be slow.
    ///
    /// The search steps out from the estimate on each side (from the model
    /// standard error, else 0.25, doubling) until the profile falls below
    /// the threshold, then bisects; the end is the first crossing outwards,
    /// so a profile that crosses more than once is reported at its inner
    /// crossing. An end is open when the profile does not cross: on a
    /// finite bound, however far, the search runs to the bound and the end
    /// is the bound; on an unbounded side the search stops at
    /// `|v - estimate| = 1e6 (1 + |estimate|)` and the end is `±∞` (the
    /// data do not bound the parameter within that range). A refit stopped
    /// early only bounds the profile from below: one at or above the
    /// threshold shows its point inside; one below it is continued from
    /// where it stopped with at least 2,000 iterations (ten times the
    /// model's limit), and only a converged refit below the threshold puts
    /// its point outside. If the continued refit has still not converged,
    /// the interval is refused, since nothing then bounds how far the
    /// profile could still rise there.
    ///
    /// `panel` must be the fit's training panel: the same lags, calendar
    /// normalisation and standardisation (training means, bands and period
    /// means), and the same estimation rows with the same responses (so,
    /// with the exposures, the same claim counts of a count panel),
    /// exposures, case weights, fixed complements, histories, standardised
    /// features and bands, and the same log-likelihood at the fitted
    /// parameters.
    ///
    /// Refused for a fit with priors (a profile posterior is not a
    /// likelihood interval), a fit that did not converge, and a fixed or
    /// unknown parameter. With unequal case weights (`weighted`) the
    /// weighted log-likelihood is a quasi-likelihood and the interval is
    /// approximate.
    pub fn profile_interval(
        &self,
        panel: &ExperiencePanel,
        name: &str,
        level: f64,
    ) -> Result<ProfileInterval> {
        check_level(level)?;
        let refuse = |why: String| -> Result<ProfileInterval> {
            Err(Error::Data(format!("profile interval: {why}")))
        };
        if !self.model.priors.is_empty() {
            return refuse(
                "the fit has priors; profile the likelihood of a maximum-likelihood fit".into(),
            );
        }
        if !self.converged {
            return refuse(format!(
                "the fit did not converge (gradient norm {:.3e})",
                self.gradient_norm
            ));
        }
        let Some(j) = self.names.iter().position(|n| n == name) else {
            return refuse(format!(
                "{name:?} is not a parameter of this model; its parameters are {:?}",
                self.names
            ));
        };
        if self.fixed_mask[j] {
            return refuse(format!("{name:?} is fixed, not estimated"));
        }
        let not_training = |why: &str| -> Result<ProfileInterval> {
            refuse(format!("the panel is not the fit's training panel: {why}"))
        };
        if panel.max_lags() != self.max_lags {
            return not_training("its max_lags differs");
        }
        if panel.calendar_normalization() != self.calendar_normalization {
            return not_training("its calendar normalisation differs");
        }
        if !same_standardization(panel.standardization(), &self.standardization) {
            return not_training(
                "its standardisation (training means, bands and period means) differs",
            );
        }
        let base = self.model.objective(panel)?;
        let components = self.model.components_with(panel, &self.params, None)?;
        let rows = estimation_rows(panel, &base, &components);
        if let Some(why) = row_mismatch(&self.estimation, &rows, [true; 7], true, true) {
            return not_training(&why);
        }
        let at_fit = base.log_likelihood(&self.params, None, None);
        if base.rows.len() != self.n_obs
            || (at_fit - self.log_likelihood).abs() > 1e-8 * (1.0 + self.log_likelihood.abs())
        {
            return not_training("its log-likelihood at the fitted parameters differs");
        }
        let crit = {
            let z = norm_quantile((1.0 + level) / 2.0);
            0.5 * z * z
        };
        let target = self.log_likelihood - crit;
        let mut evaluations = 0;
        // Profile log-likelihood at `v`, warm-started from `warm`: the best
        // refit's value, its full parameter vector, and whether it
        // converged.
        let mut profile = |v: f64, warm: &[f64]| -> Result<(f64, Vec<f64>, bool)> {
            let model = self.model.clone().fix(name, v);
            let obj = model.objective(panel)?;
            let mut best: Option<(f64, Vec<f64>, bool)> = None;
            for start in [warm, self.params.as_slice()] {
                let free_x: Vec<f64> = obj.free.iter().map(|&k| start[k]).collect();
                let m = minimize_box(&obj, &free_x, model.tolerance, model.max_iterations);
                evaluations += 1;
                let theta = obj.expand(&m.x);
                let ll = obj.log_likelihood(&theta, None, None);
                if ll.is_finite() && best.as_ref().is_none_or(|(b, _, _)| ll > *b) {
                    best = Some((ll, theta, m.converged));
                }
            }
            // A refit stopped by the model's iteration limit continues from
            // where it stopped with a larger budget, so that a small
            // `max_iterations` does not end the profile early.
            if let Some((ll, theta, false)) = &best {
                let free_x: Vec<f64> = obj.free.iter().map(|&k| theta[k]).collect();
                let budget = model
                    .max_iterations
                    .saturating_mul(10)
                    .max(PROFILE_RETRY_ITERATIONS);
                let m = minimize_box(&obj, &free_x, model.tolerance, budget);
                evaluations += 1;
                let retried = obj.expand(&m.x);
                let ll_retry = obj.log_likelihood(&retried, None, None);
                if ll_retry.is_finite() && ll_retry >= *ll {
                    best = Some((ll_retry, retried, m.converged));
                }
            }
            let Some((ll, theta, converged)) = best else {
                return Err(Error::Data(format!(
                    "profile interval: no finite refit at {name} = {v}"
                )));
            };
            Ok((ll, theta, converged))
        };
        // Whether a point lies outside the interval. A refit's value bounds
        // the profile from below, so one at or above the threshold is
        // inside; one below it is outside only if it converged, and
        // otherwise the crossing is not established.
        let outside = |ll: f64, converged: bool, v: f64| -> Result<bool> {
            if let Some(out) = profile_point_outside(ll, converged, target) {
                return Ok(out);
            }
            Err(Error::Data(format!(
                "profile interval: the refit with {name} = {v} did not converge even when continued \
                 (log-likelihood {ll}, threshold {target}); a refit stopped early only bounds the \
                 profile from below, so whether the profile crosses there is not established \
                 (raise max_iterations or loosen the tolerance)"
            )))
        };
        let estimate = self.params[j];
        let (lo_b, hi_b) = (self.lower[j], self.upper[j]);
        let model_se = self.model_standard_errors()[j];
        let step0 = if model_se.is_finite() && model_se > 0.0 {
            model_se
        } else {
            0.25
        };
        let reach = 1e6 * (1.0 + estimate.abs());
        let mut ends = [(estimate, true), (estimate, true)];
        for (side, dir) in [(0usize, -1.0f64), (1, 1.0)] {
            let bound = if dir < 0.0 { lo_b } else { hi_b };
            let finite = bound.is_finite();
            if finite && (estimate - bound).abs() <= 1e-9 * (1.0 + bound.abs()) {
                ends[side] = (bound, true);
                continue;
            }
            let (mut inside, mut warm) = (estimate, self.params.clone());
            let mut step = step0;
            let mut found = None;
            let mut at_bound = false;
            loop {
                let mut v = inside + dir * step;
                let hit_bound = finite && if dir < 0.0 { v <= bound } else { v >= bound };
                if hit_bound {
                    v = bound;
                }
                let (ll, theta, converged) = profile(v, &warm)?;
                if outside(ll, converged, v)? {
                    found = Some(v);
                    break;
                }
                inside = v;
                warm = theta;
                if hit_bound {
                    at_bound = true;
                    break;
                }
                // A finite bound is searched to the bound itself; only an
                // unbounded side stops at `reach`.
                if !finite && (inside - estimate).abs() >= reach {
                    break;
                }
                step *= 2.0;
            }
            ends[side] = match found {
                None if at_bound => (bound, true),
                None => (dir * f64::INFINITY, true),
                Some(out) => {
                    // Bisection between the last point inside and the first
                    // outside.
                    let (mut a, mut b) = (inside, out);
                    for _ in 0..200 {
                        if (b - a).abs() <= 1e-7 * (1.0 + a.abs()) {
                            break;
                        }
                        let m = 0.5 * (a + b);
                        let (ll, theta, converged) = profile(m, &warm)?;
                        if outside(ll, converged, m)? {
                            b = m;
                        } else {
                            a = m;
                            warm = theta;
                        }
                    }
                    (0.5 * (a + b), false)
                }
            };
        }
        let (w_min, w_max) = base
            .weights
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), w| {
                (a.min(*w), b.max(*w))
            });
        Ok(ProfileInterval {
            name: name.to_string(),
            estimate,
            level,
            lower: ends[0].0,
            upper: ends[1].0,
            lower_open: ends[0].1,
            upper_open: ends[1].1,
            weighted: w_max - w_min > 1e-12 * w_max,
            evaluations,
        })
    }
}

/// Whether a profile point at refit log-likelihood `ll` lies outside the
/// interval whose threshold is `target`: a refit's value bounds the profile
/// from below, so one at or above the threshold is inside whether or not it
/// converged, and one below it is outside only when it converged. `None`
/// when that is not established (a refit below the threshold that did not
/// converge): no local estimate, such as a Newton decrement, bounds how far
/// the profile could still rise there.
fn profile_point_outside(ll: f64, converged: bool, target: f64) -> Option<bool> {
    if ll >= target {
        Some(false)
    } else if converged {
        Some(true)
    } else {
        None
    }
}

fn check_level(level: f64) -> Result<()> {
    if !(level > 0.0 && level < 1.0) {
        return Err(Error::InvalidParameter {
            name: "level",
            value: level,
            reason: "must lie in (0, 1)",
        });
    }
    Ok(())
}

fn describe_family(family: LikelihoodFamily) -> String {
    match family {
        LikelihoodFamily::Tweedie { power } => format!("tweedie with power {power}"),
        other => other.name().to_string(),
    }
}

/// Field-by-field equality treating two `NaN`s as equal.
fn same_standardization(a: &PanelStandardization, b: &PanelStandardization) -> bool {
    fn same(x: f64, y: f64) -> bool {
        x == y || (x.is_nan() && y.is_nan())
    }
    let scales = |s: &PanelStandardization| {
        [
            s.log_exposure,
            s.log_lookback_exposure,
            s.lag_count,
            s.prior_periods,
            s.cv,
            s.period,
            s.log_account_mean_exposure,
        ]
    };
    scales(a)
        .iter()
        .zip(scales(b).iter())
        .all(|(x, y)| same(x.mean, y.mean) && same(x.sd, y.sd))
        && same(a.exposure_mean, b.exposure_mean)
        && a.exposure_band_breaks.len() == b.exposure_band_breaks.len()
        && a.exposure_band_breaks
            .iter()
            .zip(&b.exposure_band_breaks)
            .all(|(x, y)| same(*x, *y))
        && a.exposure_band_names == b.exposure_band_names
        && a.account_mean_exposures == b.account_mean_exposures
        && a.period_means.keys().collect::<BTreeSet<_>>()
            == b.period_means.keys().collect::<BTreeSet<_>>()
        && a.period_means
            .iter()
            .all(|(k, v)| same(*v, b.period_means[k]))
}

#[cfg(test)]
mod family_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::logistic_credibility::{ExperienceInput, ExperiencePanelOptions};

    #[test]
    fn convergence_breaks_only_objective_ties() {
        let minimum = |value, converged| Minimum {
            x: vec![],
            value,
            converged,
            iterations: 0,
            gradient_norm: 0.0,
        };
        let mut tied = [minimum(-140.0 - 2e-11, false), minimum(-140.0, true)];
        assert!(best_minimum(&tied).unwrap().converged);
        tied.reverse();
        assert!(best_minimum(&tied).unwrap().converged);

        let distinct = [minimum(-140.01, false), minimum(-140.0, true)];
        assert_eq!(best_minimum(&distinct).unwrap().value, -140.01);
        assert!(!best_minimum(&distinct).unwrap().converged);
        assert!(best_minimum(&[minimum(f64::NAN, false)]).is_none());
    }

    /// A small panel with a missing period, an explicit zero-loss year, a
    /// one-lag account and an account without history in training.
    fn panel() -> ExperiencePanel {
        let rows: &[(&str, i64, f64, f64, bool)] = &[
            ("A", 2000, 100.0, 0.8, false),
            ("A", 2001, 120.0, 0.0, false),
            ("A", 2003, 140.0, 0.7, true),
            ("A", 2004, 150.0, 0.75, true),
            ("B", 2000, 200.0, 0.6, false),
            ("B", 2001, 220.0, 0.7, true),
            ("B", 2002, 240.0, 0.65, true),
            ("B", 2003, 250.0, 0.9, true),
            ("C", 2003, 500.0, 0.65, true),
            ("C", 2004, 600.0, 0.78, true),
            ("D", 2000, 900.0, 0.7, false),
            ("D", 2001, 950.0, 0.75, true),
            ("D", 2002, 1000.0, 0.7, true),
            ("D", 2003, 1050.0, 0.8, true),
            ("D", 2004, 1100.0, 0.72, true),
            ("E", 2001, 2600.0, 0.65, true),
            ("E", 2002, 2700.0, 0.62, true),
            ("E", 2003, 2800.0, 0.7, true),
            ("E", 2004, 2900.0, 0.69, true),
            // Zero losses in every lookback year of 2002, then one positive.
            ("F", 2000, 300.0, 0.0, false),
            ("F", 2001, 320.0, 0.0, false),
            ("F", 2002, 340.0, 0.5, true),
            ("F", 2003, 360.0, 0.6, true),
        ];
        let accounts: Vec<String> = rows.iter().map(|r| r.0.to_string()).collect();
        let periods: Vec<i64> = rows.iter().map(|r| r.1).collect();
        let exposure: Vec<f64> = rows.iter().map(|r| r.2).collect();
        let values: Vec<f64> = rows.iter().map(|r| r.3).collect();
        let is_train: Vec<bool> = rows.iter().map(|r| r.4).collect();
        ExperiencePanel::new(
            &accounts,
            &periods,
            &exposure,
            &values,
            ExperienceInput::Ratio,
            &is_train,
            ExperiencePanelOptions::new().max_lags(3).exposure_bands(2),
        )
        .unwrap()
    }

    fn check_gradient(model: &LogisticCredibility, panel: &ExperiencePanel) {
        check_gradient_step(model, panel, 1e-6);
    }

    /// Central differences with step `h`; a larger step where a row at the
    /// geometric floor makes the log-likelihood large (`y / μ` near `1e5`), so
    /// that rounding does not swamp the difference.
    fn check_gradient_step(model: &LogisticCredibility, panel: &ExperiencePanel, h: f64) {
        let p = model.parameter_names(panel).len();
        let theta: Vec<f64> = (0..p)
            .map(|j| 0.1 + 0.13 * j as f64 - 0.05 * (j % 3) as f64)
            .collect();
        let g = model.log_likelihood_gradient(panel, &theta).unwrap();
        for j in 0..p {
            let mut tp = theta.clone();
            let mut tm = theta.clone();
            tp[j] += h;
            tm[j] -= h;
            let fd = (model.log_likelihood(panel, &tp).unwrap()
                - model.log_likelihood(panel, &tm).unwrap())
                / (2.0 * h);
            assert!(
                (fd - g[j]).abs() <= 1e-6 * (1.0 + fd.abs()),
                "{:?} parameter {j}: analytic {} against finite difference {fd}",
                model.parameter_names(panel)[j],
                g[j]
            );
        }
    }

    #[test]
    fn gradients_match_finite_differences_for_every_design() {
        let panel = panel();
        let designs = [
            Some(FeatureDesign::intercept_only()),
            Some(FeatureDesign::new(
                true,
                vec![CredibilityFeature::LogAccountMeanExposure],
            )),
            Some(FeatureDesign::exposure_bands(2)),
            None,
        ];
        let complements = [
            Complement::default(),
            Complement::LogLinear(FeatureDesign::intercept_only()),
            Complement::Fixed(vec![0.7; panel.n_rows()]),
        ];
        for blend in [Blend::Arithmetic, Blend::Geometric] {
            for decay in &designs {
                for complement in &complements {
                    for omega in [1.0, 0.5] {
                        let model = LogisticCredibility::new()
                            .blend(blend)
                            .complement(complement.clone())
                            .decay_features(decay.clone())
                            .z_features(FeatureDesign::new(
                                true,
                                vec![
                                    CredibilityFeature::LogLookbackExposure,
                                    CredibilityFeature::LagCount,
                                ],
                            ))
                            .weight_exponent(omega);
                        check_gradient(&model, &panel);
                    }
                }
            }
        }
    }

    #[test]
    fn zero_lookback_rows_take_the_complement() {
        let panel = panel();
        let model = LogisticCredibility::new();
        let p = model.parameter_names(&panel).len();
        let theta = vec![0.1; p];
        let c = model.components(&panel, &theta, None).unwrap();
        for i in 0..panel.n_rows() {
            if panel.lookback_exposure()[i] == 0.0 {
                assert_eq!(c.z[i], 0.0);
                assert_eq!(c.rate[i], c.complement[i]);
                assert!(c.experience[i].is_nan());
                assert!(c.implied_k[i].is_nan());
            }
        }
    }

    /// Four accounts with two lags each at equal exposure: lags 1 and 9,
    /// all-zero lags, mixed zero and positive lags, and no history.
    fn blend_panel() -> ExperiencePanel {
        let rows: &[(&str, i64, f64)] = &[
            ("A", 1, 1.0),
            ("A", 2, 9.0),
            ("A", 3, 2.0),
            ("B", 1, 0.0),
            ("B", 2, 0.0),
            ("B", 3, 3.0),
            ("C", 1, 0.0),
            ("C", 2, 4.0),
            ("C", 3, 1.0),
            ("D", 3, 5.0),
        ];
        let accounts: Vec<String> = rows.iter().map(|r| r.0.to_string()).collect();
        let periods: Vec<i64> = rows.iter().map(|r| r.1).collect();
        let values: Vec<f64> = rows.iter().map(|r| r.2).collect();
        let is_train: Vec<bool> = rows.iter().map(|r| r.1 == 3).collect();
        ExperiencePanel::new(
            &accounts,
            &periods,
            &vec![10.0; rows.len()],
            &values,
            ExperienceInput::Ratio,
            &is_train,
            ExperiencePanelOptions::new().max_lags(2).exposure_bands(2),
        )
        .unwrap()
    }

    #[test]
    fn geometric_blend_takes_the_log_of_the_decayed_rate() {
        let panel = blend_panel();
        let row = |account: &str| {
            (0..panel.n_rows())
                .find(|&i| panel.accounts()[i] == account && panel.periods()[i] == 3)
                .unwrap()
        };
        let complement = Complement::Fixed(vec![1.0; panel.n_rows()]);
        let model = |decay: Option<FeatureDesign>| {
            LogisticCredibility::new()
                .blend(Blend::Geometric)
                .complement(complement.clone())
                .z_features(FeatureDesign::intercept_only())
                .decay_features(decay)
        };
        // `Z = Λ(0) = 1/2`, complement 1.
        let flat = model(None).components(&panel, &[0.0, 1.0], None).unwrap();
        let (a, b, c, d) = (row("A"), row("B"), row("C"), row("D"));
        // Lags 1 and 9 at equal exposure: `R = 5`, rate `√5` (Morris 2026,
        // equation 7, the logarithm after averaging; the companion code's
        // mean of logs would give `√3`).
        assert_eq!(flat.z[a], 0.5);
        assert!((flat.experience[a] - 5.0).abs() <= 1e-15);
        assert!((flat.rate[a] - 5f64.sqrt()).abs() <= 1e-15);
        // All lookback years zero: `R = 0` is reported, the rate uses the
        // `1e-8` floor before the logarithm.
        assert_eq!(flat.experience[b], 0.0);
        assert!((flat.rate[b] - 1e-4).abs() <= 1e-18);
        // A zero year and a positive one: `R = 2`.
        assert!((flat.experience[c] - 2.0).abs() <= 1e-15);
        assert!((flat.rate[c] - 2f64.sqrt()).abs() <= 1e-15);
        // No history: the complement exactly.
        assert_eq!(flat.z[d], 0.0);
        assert!(flat.experience[d].is_nan());
        assert_eq!(flat.rate[d], 1.0);
        // `λ = 1/2`: the earlier lag at half weight.
        let decayed = model(Some(FeatureDesign::intercept_only()))
            .components(&panel, &[0.0, 1.0, 0.0], None)
            .unwrap();
        let r_a: f64 = (9.0 + 0.5 * 1.0) / 1.5;
        assert!((decayed.experience[a] - r_a).abs() <= 1e-14);
        assert!((decayed.rate[a] - r_a.sqrt()).abs() <= 1e-14);
        let r_c: f64 = 4.0 / 1.5;
        assert!((decayed.rate[c] - r_c.sqrt()).abs() <= 1e-14);
        assert!((decayed.rate[b] - 1e-4).abs() <= 1e-18);
        assert_eq!(decayed.rate[d], 1.0);
        // The arithmetic blend reads the same `R`.
        let arithmetic = LogisticCredibility::new()
            .complement(complement.clone())
            .z_features(FeatureDesign::intercept_only())
            .decay_features(None)
            .components(&panel, &[0.0, 1.0], None)
            .unwrap();
        assert_eq!(arithmetic.experience[a], flat.experience[a]);
        assert!((arithmetic.rate[a] - 3.0).abs() <= 1e-15);
        // Gradients at the zero, mixed and floored rows, both blends.
        for blend in [Blend::Geometric, Blend::Arithmetic] {
            for decay in [None, Some(FeatureDesign::intercept_only())] {
                // Exposures are equal, so only intercepts are defined here.
                for complement in [
                    complement.clone(),
                    Complement::LogLinear(FeatureDesign::intercept_only()),
                ] {
                    check_gradient_step(
                        &LogisticCredibility::new()
                            .blend(blend)
                            .complement(complement)
                            .z_features(FeatureDesign::intercept_only())
                            .decay_features(decay.clone()),
                        &panel,
                        1e-4,
                    );
                }
            }
        }
    }

    #[test]
    fn a_row_without_history_returns_the_supplied_complement_exactly() {
        let panel = blend_panel();
        let d = (0..panel.n_rows())
            .find(|&i| panel.accounts()[i] == "D")
            .unwrap();
        let mut values = vec![1.0; panel.n_rows()];
        values[d] = 1e-10;
        for blend in [Blend::Arithmetic, Blend::Geometric] {
            let model = LogisticCredibility::new()
                .blend(blend)
                .complement(Complement::Fixed(values.clone()))
                .z_features(FeatureDesign::intercept_only())
                .decay_features(None);
            let c = model.components(&panel, &[0.0, 1.0], None).unwrap();
            assert_eq!(c.rate[d], 1e-10, "{blend:?}");
            assert_eq!(c.complement[d], 1e-10);
            // The likelihood floors the mean at 1e-8 for that row only.
            let ll = model.log_likelihood(&panel, &[0.0, 1.0]).unwrap();
            assert!(ll.is_finite());
        }
    }

    #[test]
    fn a_predictor_varies_only_through_a_free_nonzero_entry() {
        // The intercept fixed, band Mid free, on a Small row: [1, 0].
        assert!(!predictor_varies(&[1.0, 0.0], &[false, true]));
        // The same design on a Mid row.
        assert!(predictor_varies(&[1.0, 1.0], &[false, true]));
        // A free continuous feature at exactly 0 (the training mean) cannot
        // move the row; one a step away can, and so can a free intercept.
        assert!(!predictor_varies(&[1.0, 0.0], &[false, true]));
        assert!(predictor_varies(&[1.0, -1e-300], &[false, true]));
        assert!(predictor_varies(&[1.0, 0.0], &[true, false]));
        assert!(!predictor_varies(&[1.0, -0.0], &[false, true]));
        // An undefined entry is not taken for 0; fixed entries are offsets
        // whatever their values; an empty design is a constant.
        assert!(predictor_varies(&[f64::NAN], &[true]));
        assert!(!predictor_varies(&[f64::NAN, 2.0], &[false, false]));
        assert!(!predictor_varies(&[], &[]));
    }

    #[test]
    fn memory_measures() {
        assert_eq!(effective_lookback(1.0), f64::INFINITY);
        assert_eq!(effective_lookback(0.0), 1.0);
        // Morris (2026): W*(0.84, 0.90) = 14.
        assert_eq!(effective_lookback(0.84), 14.0);
        assert_eq!(effective_lookback(0.5), 4.0);
    }

    #[test]
    fn invalid_specifications_fail() {
        let panel = panel();
        assert!(
            LogisticCredibility::new()
                .fix("nope", 1.0)
                .fit(&panel)
                .is_err()
        );
        assert!(
            LogisticCredibility::new()
                .decay_features(Some(FeatureDesign::new(false, vec![])))
                .fit(&panel)
                .is_err()
        );
        assert!(
            LogisticCredibility::new()
                .weight_exponent(f64::NAN)
                .fit(&panel)
                .is_err()
        );
        assert!(LogisticCredibilityPriors::preset("nope").is_err());
        assert!(Blend::parse("nope").is_err());
        assert!(CredibilityFeature::parse("band:Huge", &["Small".into()]).is_err());
        assert_eq!(
            CredibilityFeature::parse("band:Small", &["Small".into()]).unwrap(),
            CredibilityFeature::ExposureBand(0)
        );
    }

    #[test]
    fn non_positive_training_responses_fail_clearly() {
        let accounts: Vec<String> = ["A", "A", "A", "B", "B", "B"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let periods = [2000, 2001, 2002, 2000, 2001, 2002];
        let exposure = [10.0, 10.0, 10.0, 20.0, 20.0, 20.0];
        let values = [0.5, 0.0, 0.6, 0.4, 0.5, 0.45];
        let is_train = [false, true, true, false, true, true];
        let panel = ExperiencePanel::new(
            &accounts,
            &periods,
            &exposure,
            &values,
            ExperienceInput::Ratio,
            &is_train,
            ExperiencePanelOptions::new().max_lags(2).exposure_bands(2),
        )
        .unwrap();
        let err = LogisticCredibility::new()
            .fit(&panel)
            .unwrap_err()
            .to_string();
        assert!(err.contains("positive response"), "{err}");
    }
}

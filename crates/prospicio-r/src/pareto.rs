//! Probability lane: wrappers over the `prospicio_prob` Pareto family, the gamma
//! and Tweedie distributions, claim counts by dispersion and `Custom` (a
//! severity from an R cdf), for the R `pareto.R` API
//! (`docs/design/pareto.md`). Numeric arguments are vectors where R users
//! expect them; a truncation of `Inf` means none.

use extendr_api::prelude::*;
use extendr_api::{Error, Result};
use prospicio_core::StreamRng;
use prospicio_prob::{Counting, Distribution, LargeLosses, Severity, Truncation};

use crate::{row_major, to_r, whole};

/// The methods every Pareto-family severity shares, generated into the
/// type's single `#[extendr] impl` block after its own items.
macro_rules! severity_class {
    ($ty:ident { $($own:tt)* }) => {
        #[extendr]
        impl $ty {
            $($own)*

            fn mean(&self) -> f64 {
                self.inner.mean()
            }

            fn variance(&self) -> f64 {
                self.inner.variance()
            }

            fn cdf(&self, x: &[f64]) -> Vec<f64> {
                x.iter().map(|&x| self.inner.cdf(x)).collect()
            }

            fn survival(&self, x: &[f64]) -> Vec<f64> {
                x.iter().map(|&x| self.inner.survival(x)).collect()
            }

            fn quantile(&self, p: &[f64]) -> Result<Vec<f64>> {
                p.iter().map(|&p| self.inner.quantile(p).map_err(to_r)).collect()
            }

            fn lev(&self, limit: &[f64]) -> Vec<f64> {
                limit.iter().map(|&l| self.inner.lev(l)).collect()
            }

            fn stop_loss(&self, retention: &[f64]) -> Vec<f64> {
                retention.iter().map(|&d| self.inner.stop_loss(d)).collect()
            }

            fn layer(&self, limit: f64, attachment: f64) -> f64 {
                self.inner.layer(limit, attachment)
            }

            fn layer_variance(&self, limit: f64, attachment: f64) -> f64 {
                self.inner.layer_variance(limit, attachment)
            }

            fn layer_second_moment(&self, limit: f64, attachment: f64) -> f64 {
                self.inner.layer_second_moment(limit, attachment)
            }

            fn sample(&self, n: f64, seed: f64, stream: f64) -> Result<Vec<f64>> {
                let n = whole(n, "n")?;
                let mut rng = StreamRng::new(whole(seed, "seed")?, whole(stream, "stream")?);
                Ok(self.inner.sample(&mut rng, n as usize))
            }
        }
    };
}

/// `None` for an infinite truncation.
fn truncation(t: f64) -> Option<f64> {
    t.is_finite().then_some(t)
}

/// Large-loss data; empty vectors mean "not given", censoring arrives as
/// 0/1 doubles.
fn large_losses(
    losses: &[f64],
    reporting: &[f64],
    censored: &[f64],
    weights: &[f64],
) -> Result<LargeLosses> {
    let mut data = LargeLosses::new(losses.to_vec()).map_err(to_r)?;
    if !reporting.is_empty() {
        data = data
            .reporting_thresholds(reporting.to_vec())
            .map_err(to_r)?;
    }
    if !censored.is_empty() {
        data = data
            .censored(censored.iter().map(|&c| c != 0.0).collect())
            .map_err(to_r)?;
    }
    if !weights.is_empty() {
        data = data.weights(weights.to_vec()).map_err(to_r)?;
    }
    Ok(data)
}

/// `data` with per-loss bounds from above, if any are given.
fn bounded_above(data: LargeLosses, upper: &[f64]) -> Result<LargeLosses> {
    if upper.is_empty() {
        Ok(data)
    } else {
        data.truncated_above(upper.to_vec()).map_err(to_r)
    }
}

fn truncation_kind(kind: &str) -> Result<Truncation> {
    Truncation::from_name(kind)
        .ok_or_else(|| crate::unknown_name("truncation_type", kind, Truncation::NAMES))
}

/// Single-parameter Pareto, optionally truncated.
#[extendr]
pub(crate) struct Pareto {
    pub(crate) inner: prospicio_prob::Pareto,
}

severity_class!(Pareto {
    fn new(t: f64, alpha: f64, truncation_at: f64) -> Result<Self> {
        let p = prospicio_prob::Pareto::new(t, alpha).map_err(to_r)?;
        let inner = match truncation(truncation_at) {
            None => p,
            Some(tr) => p.truncated(tr).map_err(to_r)?,
        };
        Ok(Self { inner })
    }

    fn fit(
        losses: &[f64],
        t: f64,
        reporting: &[f64],
        censored: &[f64],
        weights: &[f64],
        truncation_at: f64,
    ) -> Result<Self> {
        let data = large_losses(losses, reporting, censored, weights)?;
        let inner = prospicio_prob::Pareto::fit(t, &data, truncation(truncation_at)).map_err(to_r)?;
        Ok(Self { inner })
    }

    fn t(&self) -> f64 {
        self.inner.t()
    }

    fn alpha(&self) -> f64 {
        self.inner.alpha()
    }

    fn truncation(&self) -> f64 {
        self.inner.truncation().unwrap_or(f64::INFINITY)
    }
});

/// Piecewise Pareto, optionally truncated.
#[extendr]
pub(crate) struct PiecewisePareto {
    pub(crate) inner: prospicio_prob::PiecewisePareto,
}

severity_class!(PiecewisePareto {
    fn new(t: &[f64], alpha: &[f64], truncation_at: f64, truncation_type: &str) -> Result<Self> {
        let kind = truncation_kind(truncation_type)?;
        let pp = prospicio_prob::PiecewisePareto::new(t.to_vec(), alpha.to_vec()).map_err(to_r)?;
        let inner = match truncation(truncation_at) {
            None => pp,
            Some(tr) => pp.truncated(tr, kind).map_err(to_r)?,
        };
        Ok(Self { inner })
    }

    #[allow(clippy::too_many_arguments)]
    fn fit(
        losses: &[f64],
        t: &[f64],
        reporting: &[f64],
        censored: &[f64],
        weights: &[f64],
        truncation_at: f64,
        truncation_type: &str,
    ) -> Result<Self> {
        let data = large_losses(losses, reporting, censored, weights)?;
        let kind = truncation_kind(truncation_type)?;
        let truncation = truncation(truncation_at).map(|tr| (tr, kind));
        let inner = prospicio_prob::PiecewisePareto::fit(t.to_vec(), &data, truncation).map_err(to_r)?;
        Ok(Self { inner })
    }

    fn t(&self) -> Vec<f64> {
        self.inner.thresholds().to_vec()
    }

    fn alpha(&self) -> Vec<f64> {
        self.inner.alphas().to_vec()
    }

    fn truncation(&self) -> f64 {
        self.inner.truncation().map_or(f64::INFINITY, |(tr, _)| tr)
    }

    fn truncation_type(&self) -> &'static str {
        self.inner
            .truncation()
            .map_or(Truncation::LastPiece, |(_, kind)| kind)
            .name()
    }
});

/// Log-affine local Pareto.
#[extendr]
pub(crate) struct LogAffinePareto {
    pub(crate) inner: prospicio_prob::LogAffinePareto,
}

severity_class!(LogAffinePareto {
    fn new(t: f64, alpha0: f64, gamma: f64) -> Result<Self> {
        let inner = prospicio_prob::LogAffinePareto::new(t, alpha0, gamma).map_err(to_r)?;
        Ok(Self { inner })
    }

    fn from_delta(t: f64, alpha0: f64, delta: f64) -> Result<Self> {
        let inner = prospicio_prob::LogAffinePareto::from_delta(t, alpha0, delta).map_err(to_r)?;
        Ok(Self { inner })
    }

    fn t(&self) -> f64 {
        self.inner.t()
    }

    fn alpha0(&self) -> f64 {
        self.inner.alpha0()
    }

    fn gamma(&self) -> f64 {
        self.inner.gamma()
    }

    fn delta(&self) -> f64 {
        self.inner.delta()
    }

    fn local_alpha(&self, x: &[f64]) -> Vec<f64> {
        x.iter().map(|&x| self.inner.local_alpha(x)).collect()
    }
});

/// Generalized Pareto severity with a location.
#[extendr]
pub(crate) struct GeneralizedPareto {
    pub(crate) inner: prospicio_prob::evt::Gpd,
}

severity_class!(GeneralizedPareto {
    fn new(xi: f64, beta: f64, location: f64) -> Result<Self> {
        let inner = prospicio_prob::evt::Gpd::new(xi, beta)
            .and_then(|g| g.shifted(location))
            .map_err(to_r)?;
        Ok(Self { inner })
    }

    fn riegel(t: f64, alpha_ini: f64, alpha_tail: f64) -> Result<Self> {
        let inner = prospicio_prob::evt::Gpd::riegel(t, alpha_ini, alpha_tail).map_err(to_r)?;
        Ok(Self { inner })
    }

    fn fit_riegel(
        losses: &[f64],
        t: f64,
        reporting: &[f64],
        censored: &[f64],
        weights: &[f64],
    ) -> Result<Self> {
        let data = large_losses(losses, reporting, censored, weights)?;
        let inner = prospicio_prob::evt::Gpd::fit_riegel(t, &data).map_err(to_r)?;
        Ok(Self { inner })
    }

    fn xi(&self) -> f64 {
        self.inner.xi()
    }

    fn beta(&self) -> f64 {
        self.inner.beta()
    }

    fn location(&self) -> f64 {
        self.inner.location()
    }
});

/// Binomial claim counts.
#[extendr]
pub(crate) struct Binomial {
    pub(crate) inner: prospicio_prob::Binomial,
}

#[extendr]
impl Binomial {
    fn new(n: f64, p: f64) -> Result<Self> {
        let inner = prospicio_prob::Binomial::new(whole(n, "n")?, p).map_err(to_r)?;
        Ok(Self { inner })
    }

    fn n(&self) -> f64 {
        self.inner.n() as f64
    }

    fn p(&self) -> f64 {
        self.inner.p()
    }

    fn pmf(&self, k: &[f64]) -> Result<Vec<f64>> {
        k.iter()
            .map(|&k| Ok(self.inner.pmf(whole(k, "k")?)))
            .collect()
    }

    fn cdf(&self, k: &[f64]) -> Result<Vec<f64>> {
        k.iter()
            .map(|&k| Ok(self.inner.cdf(whole(k, "k")?)))
            .collect()
    }

    fn mean(&self) -> f64 {
        self.inner.mean()
    }

    fn variance(&self) -> f64 {
        self.inner.variance()
    }

    fn quantile(&self, p: &[f64]) -> Result<Vec<f64>> {
        p.iter()
            .map(|&p| self.inner.quantile(p).map(|k| k as f64).map_err(to_r))
            .collect()
    }

    fn sample(&self, n: f64, seed: f64, stream: f64) -> Result<Vec<f64>> {
        let n = whole(n, "n")?;
        let mut rng = StreamRng::new(whole(seed, "seed")?, whole(stream, "stream")?);
        Ok(self
            .inner
            .sample(&mut rng, n as usize)
            .into_iter()
            .map(|k| k as f64)
            .collect())
    }
}

/// The claim count for a mean and dispersion, as
/// `list(kind, parameters...)` for the R layer to construct.
#[extendr]
fn claim_count_parameters(mean: f64, dispersion: f64) -> Result<List> {
    use prospicio_prob::PanjerClass;
    Ok(
        match PanjerClass::from_mean_dispersion(mean, dispersion).map_err(to_r)? {
            PanjerClass::Binomial(b) => list!(kind = "binomial", n = b.n() as f64, p = b.p()),
            PanjerClass::Poisson(p) => list!(kind = "poisson", lambda = p.lambda()),
            PanjerClass::NegativeBinomial(nb) => {
                list!(kind = "negative_binomial", r = nb.r(), beta = nb.beta())
            }
        },
    )
}

/// Converts a local Pareto with local alpha given by the R function
/// `alpha` to a piecewise Pareto: `list(severity, max_relative_error,
/// approximated_to)`.
#[extendr]
fn local_pareto_convert(
    t: f64,
    alpha: Function,
    rel_tolerance: f64,
    stop_survival: f64,
    stop_at: f64,
) -> Result<List> {
    // An R error inside `alpha` becomes NaN for the Rust side, which
    // rejects it; the original error is returned instead.
    let failure = std::cell::RefCell::new(None);
    let call = |x: f64| -> f64 {
        let value = alpha.call(pairlist!(x)).and_then(|v| {
            v.as_real()
                .ok_or(Error::Other("alpha must return a number".into()))
        });
        match value {
            Ok(v) => v,
            Err(e) => {
                failure.borrow_mut().get_or_insert(e);
                f64::NAN
            }
        }
    };
    let options = prospicio_prob::LocalParetoConversion {
        rel_tolerance,
        stop_survival,
        stop_at,
    };
    let result = prospicio_prob::local_pareto_to_piecewise(t, call, options);
    if let Some(e) = failure.into_inner() {
        return Err(e);
    }
    let approx = result.map_err(to_r)?;
    Ok(list!(
        severity = PiecewisePareto {
            inner: approx.severity
        },
        max_relative_error = approx.max_relative_error,
        approximated_to = approx.approximated_to
    ))
}

/// Gamma distribution.
#[extendr]
pub(crate) struct GammaDist {
    pub(crate) inner: prospicio_prob::Gamma,
}

severity_class!(GammaDist {
    fn new(shape: f64, scale: f64) -> Result<Self> {
        let inner = prospicio_prob::Gamma::new(shape, scale).map_err(to_r)?;
        Ok(Self { inner })
    }

    fn from_mean_cv(mean: f64, cv: f64) -> Result<Self> {
        let inner = prospicio_prob::Gamma::from_mean_cv(mean, cv).map_err(to_r)?;
        Ok(Self { inner })
    }

    fn from_mean_dispersion(mean: f64, dispersion: f64) -> Result<Self> {
        let inner = prospicio_prob::Gamma::from_mean_dispersion(mean, dispersion).map_err(to_r)?;
        Ok(Self { inner })
    }

    fn shape(&self) -> f64 {
        self.inner.shape()
    }

    fn scale(&self) -> f64 {
        self.inner.scale()
    }

    fn ln_pdf(&self, x: &[f64]) -> Vec<f64> {
        x.iter().map(|&x| self.inner.ln_pdf(x)).collect()
    }
});

/// Tweedie (compound Poisson-gamma) distribution.
#[extendr]
pub(crate) struct TweedieDist {
    pub(crate) inner: prospicio_prob::Tweedie,
}

severity_class!(TweedieDist {
    fn new(mean: f64, dispersion: f64, power: f64) -> Result<Self> {
        let inner = prospicio_prob::Tweedie::new(mean, dispersion, power).map_err(to_r)?;
        Ok(Self { inner })
    }

    fn from_poisson_gamma(lambda: f64, shape: f64, scale: f64) -> Result<Self> {
        let inner = prospicio_prob::Tweedie::from_poisson_gamma(lambda, shape, scale).map_err(to_r)?;
        Ok(Self { inner })
    }

    fn from_cv(power: f64, mean: f64, cv: f64) -> Result<Self> {
        let inner = prospicio_prob::Tweedie::from_cv(power, mean, cv).map_err(to_r)?;
        Ok(Self { inner })
    }

    fn from_cv_dispersion(mean: f64, cv: f64, dispersion: f64) -> Result<Self> {
        let inner =
            prospicio_prob::Tweedie::from_cv_dispersion(mean, cv, dispersion).map_err(to_r)?;
        Ok(Self { inner })
    }

    fn from_compound(frequency: f64, severity_mean: f64, severity_cv: f64) -> Result<Self> {
        let inner = prospicio_prob::Tweedie::from_compound(frequency, severity_mean, severity_cv)
            .map_err(to_r)?;
        Ok(Self { inner })
    }

    fn dispersion(&self) -> f64 {
        self.inner.dispersion()
    }

    fn power(&self) -> f64 {
        self.inner.power()
    }

    fn lambda(&self) -> f64 {
        self.inner.lambda()
    }

    fn cv(&self) -> f64 {
        self.inner.cv()
    }

    fn severity_mean(&self) -> f64 {
        self.inner.severity_mean()
    }

    fn severity_cv(&self) -> f64 {
        self.inner.severity_cv()
    }

    fn p0(&self) -> f64 {
        self.inner.p0()
    }

    fn severity(&self) -> GammaDist {
        GammaDist {
            inner: self.inner.severity(),
        }
    }

    fn ln_pdf(&self, x: &[f64]) -> Vec<f64> {
        x.iter().map(|&x| self.inner.ln_pdf(x)).collect()
    }
});

/// Exponential distribution.
#[extendr]
pub(crate) struct ExponentialDist {
    pub(crate) inner: prospicio_prob::Exponential,
}

severity_class!(ExponentialDist {
    fn new(mean: f64) -> Result<Self> {
        let inner = prospicio_prob::Exponential::new(mean).map_err(to_r)?;
        Ok(Self { inner })
    }

    fn scale(&self) -> f64 {
        self.inner.mean_param()
    }
});

/// Loglogistic distribution.
#[extendr]
pub(crate) struct LoglogisticDist {
    pub(crate) inner: prospicio_prob::Loglogistic,
}

severity_class!(LoglogisticDist {
    fn new(shape: f64, scale: f64) -> Result<Self> {
        let inner = prospicio_prob::Loglogistic::new(shape, scale).map_err(to_r)?;
        Ok(Self { inner })
    }

    fn shape(&self) -> f64 {
        self.inner.shape()
    }

    fn scale(&self) -> f64 {
        self.inner.scale()
    }
});

/// Weibull distribution.
#[extendr]
pub(crate) struct WeibullDist {
    pub(crate) inner: prospicio_prob::Weibull,
}

severity_class!(WeibullDist {
    fn new(shape: f64, scale: f64) -> Result<Self> {
        let inner = prospicio_prob::Weibull::new(shape, scale).map_err(to_r)?;
        Ok(Self { inner })
    }

    fn shape(&self) -> f64 {
        self.inner.shape()
    }

    fn scale(&self) -> f64 {
        self.inner.scale()
    }
});

/// Inverse gamma distribution.
#[extendr]
pub(crate) struct InverseGammaDist {
    pub(crate) inner: prospicio_prob::InverseGamma,
}

severity_class!(InverseGammaDist {
    fn new(shape: f64, scale: f64) -> Result<Self> {
        let inner = prospicio_prob::InverseGamma::new(shape, scale).map_err(to_r)?;
        Ok(Self { inner })
    }

    fn shape(&self) -> f64 {
        self.inner.shape()
    }

    fn scale(&self) -> f64 {
        self.inner.scale()
    }
});

/// Inverse Gaussian distribution.
#[extendr]
pub(crate) struct InverseGaussianDist {
    pub(crate) inner: prospicio_prob::InverseGaussian,
}

severity_class!(InverseGaussianDist {
    fn new(mean: f64, shape: f64) -> Result<Self> {
        let inner = prospicio_prob::InverseGaussian::new(mean, shape).map_err(to_r)?;
        Ok(Self { inner })
    }

    fn mean_param(&self) -> f64 {
        self.inner.mean_param()
    }

    fn shape(&self) -> f64 {
        self.inner.shape()
    }
});

/// Burr (type XII) distribution.
#[extendr]
pub(crate) struct BurrDist {
    pub(crate) inner: prospicio_prob::Burr,
}

severity_class!(BurrDist {
    fn new(alpha: f64, gamma: f64, scale: f64) -> Result<Self> {
        let inner = prospicio_prob::Burr::new(alpha, gamma, scale).map_err(to_r)?;
        Ok(Self { inner })
    }

    fn alpha(&self) -> f64 {
        self.inner.alpha()
    }

    fn gamma(&self) -> f64 {
        self.inner.gamma()
    }

    fn scale(&self) -> f64 {
        self.inner.scale()
    }
});

/// Beta distribution on `[0, scale]`.
#[extendr]
pub(crate) struct BetaDist {
    pub(crate) inner: prospicio_prob::Beta,
}

severity_class!(BetaDist {
    fn new(a: f64, b: f64, scale: f64) -> Result<Self> {
        let inner = prospicio_prob::Beta::new(a, b, scale).map_err(to_r)?;
        Ok(Self { inner })
    }

    fn a(&self) -> f64 {
        self.inner.a()
    }

    fn b(&self) -> f64 {
        self.inner.b()
    }

    fn scale(&self) -> f64 {
        self.inner.scale()
    }
});

/// Kumaraswamy distribution on `[0, scale]`.
#[extendr]
pub(crate) struct KumaraswamyDist {
    pub(crate) inner: prospicio_prob::Kumaraswamy,
}

severity_class!(KumaraswamyDist {
    fn new(a: f64, b: f64, scale: f64) -> Result<Self> {
        let inner = prospicio_prob::Kumaraswamy::new(a, b, scale).map_err(to_r)?;
        Ok(Self { inner })
    }

    fn a(&self) -> f64 {
        self.inner.a()
    }

    fn b(&self) -> f64 {
        self.inner.b()
    }

    fn scale(&self) -> f64 {
        self.inner.scale()
    }
});

/// Hosking's four-parameter kappa distribution.
#[extendr]
pub(crate) struct KappaDist {
    pub(crate) inner: prospicio_prob::Kappa,
}

severity_class!(KappaDist {
    fn new(xi: f64, alpha: f64, k: f64, h: f64) -> Result<Self> {
        let inner = prospicio_prob::Kappa::new(xi, alpha, k, h).map_err(to_r)?;
        Ok(Self { inner })
    }

    fn xi(&self) -> f64 {
        self.inner.xi()
    }

    fn alpha(&self) -> f64 {
        self.inner.alpha()
    }

    fn k(&self) -> f64 {
        self.inner.k()
    }

    fn h(&self) -> f64 {
        self.inner.h()
    }

    fn lower_bound(&self) -> f64 {
        self.inner.lower_bound()
    }

    fn upper_bound(&self) -> f64 {
        self.inner.upper_bound()
    }
});

/// A severity conditioned on a window `(lower, upper]`.
#[extendr]
pub(crate) struct TruncatedDist {
    pub(crate) inner: std::sync::Arc<prospicio_prob::Truncated>,
}

severity_class!(TruncatedDist {
    fn new(severity: Robj, lower: f64, upper: f64) -> Result<Self> {
        let inner = crate::distributions::severity_from_robj(&severity)?;
        let t = prospicio_prob::Truncated::new(inner, lower, upper).map_err(to_r)?;
        Ok(Self {
            inner: std::sync::Arc::new(t),
        })
    }

    fn lower(&self) -> f64 {
        self.inner.lower()
    }

    fn upper(&self) -> f64 {
        self.inner.upper()
    }

    fn probability(&self) -> f64 {
        self.inner.probability()
    }

    fn family(&self) -> String {
        self.inner.inner().dist().family().to_string()
    }
});

/// A severity scaled and shifted, `scale * X + shift`.
#[extendr]
pub(crate) struct AffineDist {
    pub(crate) inner: std::sync::Arc<prospicio_prob::Affine>,
}

severity_class!(AffineDist {
    fn new(severity: Robj, scale: f64, shift: f64) -> Result<Self> {
        let inner = crate::distributions::severity_from_robj(&severity)?;
        let t = prospicio_prob::Affine::new(inner, scale, shift).map_err(to_r)?;
        Ok(Self {
            inner: std::sync::Arc::new(t),
        })
    }

    fn scale(&self) -> f64 {
        self.inner.scale()
    }

    fn shift(&self) -> f64 {
        self.inner.shift()
    }

    fn family(&self) -> String {
        self.inner.inner().dist().family().to_string()
    }
});

/// A severity read from a size-of-loss table: each band's claims at the
/// band's average.
#[extendr]
pub(crate) struct SizeOfLossDist {
    pub(crate) inner: prospicio_prob::SizeOfLoss,
}

severity_class!(SizeOfLossDist {
    fn new(bounds: &[f64], counts: &[f64], losses: &[f64]) -> Result<Self> {
        let inner = prospicio_prob::SizeOfLoss::new(bounds, counts, losses).map_err(to_r)?;
        Ok(Self { inner })
    }

    fn bounds(&self) -> Vec<f64> {
        self.inner.bounds().to_vec()
    }

    fn counts(&self) -> Vec<f64> {
        self.inner.counts().to_vec()
    }

    fn losses(&self) -> Vec<f64> {
        self.inner.losses().to_vec()
    }

    fn claims(&self) -> f64 {
        self.inner.claims()
    }
});

/// A severity capped by a mix of policy limits.
#[extendr]
pub(crate) struct PolicyLimitsDist {
    pub(crate) inner: std::sync::Arc<prospicio_prob::PolicyLimits>,
}

severity_class!(PolicyLimitsDist {
    fn new(severity: Robj, limits: &[f64], weights: &[f64]) -> Result<Self> {
        let base = crate::distributions::severity_from_robj(&severity)?;
        let p = prospicio_prob::PolicyLimits::new(base, limits.to_vec(), weights.to_vec())
            .map_err(to_r)?;
        Ok(Self {
            inner: std::sync::Arc::new(p),
        })
    }

    fn limits(&self) -> Vec<f64> {
        self.inner.limits().to_vec()
    }

    fn weights(&self) -> Vec<f64> {
        self.inner.weights().to_vec()
    }

    fn family(&self) -> String {
        self.inner.base().dist().family().to_string()
    }
});

/// The standard error of a Pareto fit's alpha (observed information).
#[extendr]
fn pareto_fit_standard_error_rust(
    losses: &[f64],
    t: f64,
    reporting: &[f64],
    censored: &[f64],
    weights: &[f64],
    truncation_at: f64,
) -> Result<f64> {
    let data = large_losses(losses, reporting, censored, weights)?;
    prospicio_prob::Pareto::fit_with_standard_error(t, &data, truncation(truncation_at))
        .map(|(_, se)| se)
        .map_err(to_r)
}

/// The standard errors of a piecewise Pareto fit's alphas.
#[extendr]
fn piecewise_pareto_fit_standard_errors_rust(
    losses: &[f64],
    t: &[f64],
    reporting: &[f64],
    censored: &[f64],
    weights: &[f64],
    truncation_at: f64,
    truncation_type: &str,
) -> Result<Vec<f64>> {
    let data = large_losses(losses, reporting, censored, weights)?;
    let kind = truncation_kind(truncation_type)?;
    let truncation = truncation(truncation_at).map(|tr| (tr, kind));
    prospicio_prob::PiecewisePareto::fit_with_standard_errors(t.to_vec(), &data, truncation)
        .map(|(_, se)| se)
        .map_err(to_r)
}

/// A severity fitted to large losses: `list(family, ptr, parameters,
/// standard_errors, covariance, log_likelihood, aic, bic, converged)`, the
/// parameters named. `t` is the Pareto families' threshold, NaN for none.
#[extendr]
fn severity_fit_rust(
    family: &str,
    losses: &[f64],
    reporting: &[f64],
    censored: &[f64],
    weights: &[f64],
    upper: &[f64],
    t: f64,
) -> Result<List> {
    use prospicio_prob::severity_fit::{Family, fit_severity_with_threshold};
    let family = Family::from_name(family).map_err(to_r)?;
    let data = bounded_above(large_losses(losses, reporting, censored, weights)?, upper)?;
    let t = (!t.is_nan()).then_some(t);
    let fit = fit_severity_with_threshold(family, &data, t).map_err(to_r)?;
    let names = family.parameter_names();
    let named = |v: Vec<f64>| -> Result<Robj> {
        let mut r: Robj = v.into();
        r.set_names(names.iter().copied())?;
        Ok(r)
    };
    let ptr = crate::distributions::dist_to_robj(fit.dist().clone())?;
    Ok(list!(
        // The distribution's own family: the Lomax is a Burr, the
        // generalized Pareto a "generalized_pareto".
        family = fit.dist().family(),
        ptr = ptr,
        parameters = named(fit.parameters().to_vec())?,
        standard_errors = named(fit.standard_errors())?,
        covariance = row_major(fit.covariance(), fit.parameters().len()),
        log_likelihood = fit.log_likelihood(),
        aic = fit.aic(),
        bic = fit.bic(),
        converged = fit.converged()
    ))
}

/// A severity fitted to grouped losses by maximum likelihood or minimum
/// chi-square: `list(family, ptr, parameters, standard_errors, covariance,
/// chi_square, log_likelihood, expected, degrees_of_freedom, p_value,
/// converged)`.
#[extendr]
fn grouped_fit_rust(family: &str, bounds: &[f64], counts: &[f64], method: &str) -> Result<List> {
    use prospicio_prob::grouped_fit::{GroupedLosses, GroupedMethod, fit_grouped};
    use prospicio_prob::severity_fit::Family;
    let family = Family::from_name(family).map_err(to_r)?;
    let method = GroupedMethod::from_name(method).map_err(to_r)?;
    let data = GroupedLosses::new(bounds.to_vec(), counts.to_vec()).map_err(to_r)?;
    let fit = fit_grouped(family, &data, method).map_err(to_r)?;
    let names = family.parameter_names();
    let named = |v: Vec<f64>| -> Result<Robj> {
        let mut r: Robj = v.into();
        r.set_names(names.iter().copied())?;
        Ok(r)
    };
    Ok(list!(
        family = fit.dist().family(),
        ptr = crate::distributions::dist_to_robj(fit.dist().clone())?,
        parameters = named(fit.parameters().to_vec())?,
        standard_errors = named(fit.standard_errors())?,
        covariance = row_major(fit.covariance(), fit.parameters().len()),
        chi_square = fit.chi_square(),
        log_likelihood = fit.log_likelihood(),
        expected = fit.expected().to_vec(),
        degrees_of_freedom = fit.degrees_of_freedom() as f64,
        p_value = fit.p_value(),
        converged = fit.converged()
    ))
}

/// A severity against grouped losses: `list(probabilities, expected,
/// chi_square, log_likelihood)`.
#[extendr]
fn grouped_goodness_of_fit_rust(severity: Robj, bounds: &[f64], counts: &[f64]) -> Result<List> {
    use prospicio_prob::grouped_fit::GroupedLosses;
    let dist = crate::distributions::dist_from_robj(&severity)?;
    let data = GroupedLosses::new(bounds.to_vec(), counts.to_vec()).map_err(to_r)?;
    let p = data
        .probabilities(&dist)
        .ok_or_else(|| Error::Other("the severity gives the bands no probability".into()))?;
    let n = data.total();
    Ok(list!(
        expected = p.iter().map(|&p| n * p).collect::<Vec<_>>(),
        probabilities = p,
        chi_square = data.chi_square(&dist),
        log_likelihood = data.log_likelihood(&dist)
    ))
}

/// A severity fitted by the minimum limited-mean distance: `list(family,
/// ptr, parameters, distance, fitted, converged)`. Empty `weights` or
/// `start` mean none.
#[extendr]
fn lev_distance_fit_rust(
    family: &str,
    sizes: &[f64],
    empirical: &[f64],
    weights: &[f64],
    start: &[f64],
) -> Result<List> {
    use prospicio_prob::grouped_fit::fit_lev_distance;
    use prospicio_prob::severity_fit::Family;
    let family = Family::from_name(family).map_err(to_r)?;
    let some = |v: &'_ [f64]| (!v.is_empty()).then_some(v.to_vec());
    let (weights, start) = (some(weights), some(start));
    let fit = fit_lev_distance(
        family,
        sizes,
        empirical,
        weights.as_deref(),
        start.as_deref(),
    )
    .map_err(to_r)?;
    let mut parameters: Robj = fit.parameters().to_vec().into();
    parameters.set_names(family.parameter_names().iter().copied())?;
    Ok(list!(
        family = fit.dist().family(),
        ptr = crate::distributions::dist_to_robj(fit.dist().clone())?,
        parameters = parameters,
        distance = fit.distance(),
        fitted = fit.fitted().to_vec(),
        converged = fit.converged()
    ))
}

/// A severity fitted to target statistics (`fit_targets_wrapped`):
/// `list(family, dist_family, ptr, inner_family, inner_ptr, parameters,
/// objective, converged, statistic, probability, target, fitted,
/// relative_error, weight, statistics)`. The
/// targets come as four parallel vectors, in the order they go to the fit:
/// `statistic` is `"mean"`, `"std_dev"`, `"cv"`, `"skewness"`,
/// `"excess_kurtosis"` or `"quantile"`, the last with its `probability`
/// (unread for the others). The six vectors from `statistic` to `weight`
/// have one value per target, `probability` NaN unless a quantile;
/// `statistics` is the fitted distribution's mean, standard deviation,
/// coefficient of variation, skewness and excess kurtosis, NaN where
/// `TargetFit::statistic` is. Empty `start` means none. The wrappers come
/// as three parallel values, in the order they apply: `wrapper_kind` is
/// `"truncated"`, `"affine"` or `"policy_limits"`, and `wrapper_first` and
/// `wrapper_second` hold each wrapper's two terms as numeric vectors (the
/// lower and upper ends, the scale and the shift, the limits and their
/// weights). `ptr` is the wrapped distribution, `inner_ptr` the fitted
/// member of the family.
#[extendr]
#[allow(clippy::too_many_arguments)]
fn target_fit_rust(
    family: &str,
    statistic: Vec<String>,
    probability: &[f64],
    target: &[f64],
    weight: &[f64],
    start: &[f64],
    wrapper_kind: Vec<String>,
    wrapper_first: List,
    wrapper_second: List,
) -> Result<List> {
    use prospicio_prob::severity_fit::Family;
    use prospicio_prob::target_fit::{
        Statistic, Target, TargetFit, Wrapper, fit_targets, fit_targets_wrapped,
    };
    const MOMENTS: [Statistic; 5] = [
        Statistic::Mean,
        Statistic::StdDev,
        Statistic::Cv,
        Statistic::Skewness,
        Statistic::ExcessKurtosis,
    ];
    let family = Family::from_name(family).map_err(to_r)?;
    let n = statistic.len();
    if probability.len() != n || target.len() != n || weight.len() != n {
        return Err(Error::Other(
            "statistic, probability, target and weight must have one value per target".into(),
        ));
    }
    let targets = (0..n)
        .map(|i| {
            let name = statistic[i].as_str();
            let s = if name == "quantile" {
                Statistic::Quantile(probability[i])
            } else {
                *MOMENTS.iter().find(|s| s.name() == name).ok_or_else(|| {
                    Error::Other(format!(
                        "statistic must be \"mean\", \"std_dev\", \"cv\", \"skewness\", \
                         \"excess_kurtosis\" or \"quantile\", got {name:?}"
                    ))
                })?
            };
            Ok(Target::new(s, target[i]).weight(weight[i]))
        })
        .collect::<Result<Vec<_>>>()?;
    let start = (!start.is_empty()).then_some(start);
    if wrapper_first.len() != wrapper_kind.len() || wrapper_second.len() != wrapper_kind.len() {
        return Err(Error::Other(
            "each wrapper needs its kind and its two terms".into(),
        ));
    }
    let terms = |list: &List| {
        list.values()
            .map(|v| {
                v.as_real_vector()
                    .ok_or_else(|| Error::Other("a wrapper's terms must be numeric".into()))
            })
            .collect::<Result<Vec<Vec<f64>>>>()
    };
    let one = |v: &[f64], kind: &str| match v {
        [x] => Ok(*x),
        _ => Err(Error::Other(format!(
            "each term of a wrapper of kind {kind:?} must be one number"
        ))),
    };
    let wrappers = wrapper_kind
        .iter()
        .zip(
            terms(&wrapper_first)?
                .into_iter()
                .zip(terms(&wrapper_second)?),
        )
        .map(|(kind, (first, second))| {
            Ok(match kind.as_str() {
                "truncated" => Wrapper::Truncated {
                    lower: one(&first, kind)?,
                    upper: one(&second, kind)?,
                },
                "affine" => Wrapper::Affine {
                    scale: one(&first, kind)?,
                    shift: one(&second, kind)?,
                },
                "policy_limits" => Wrapper::PolicyLimits {
                    limits: first,
                    weights: second,
                },
                other => {
                    return Err(Error::Other(format!(
                        "a wrapper's kind must be \"truncated\", \"affine\" or \
                         \"policy_limits\", got {other:?}"
                    )));
                }
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let fit: TargetFit = if wrappers.is_empty() {
        fit_targets(family, &targets, start)
    } else {
        fit_targets_wrapped(family, &wrappers, &targets, start)
    }
    .map_err(to_r)?;
    let mut parameters: Robj = fit.parameters().to_vec().into();
    parameters.set_names(family.parameter_names().iter().copied())?;
    let mut statistics: Robj = MOMENTS
        .iter()
        .map(|&s| fit.statistic(s))
        .collect::<Vec<_>>()
        .into();
    statistics.set_names(MOMENTS.iter().map(|s| s.name()))?;
    let column = |f: &dyn Fn(&Target) -> f64| fit.targets().iter().map(f).collect::<Vec<_>>();
    Ok(list!(
        family = family.name(),
        dist_family = fit.dist().family(),
        ptr = crate::distributions::dist_to_robj(fit.dist().clone())?,
        inner_family = fit.inner().family(),
        inner_ptr = crate::distributions::dist_to_robj(fit.inner().clone())?,
        parameters = parameters,
        objective = fit.objective(),
        converged = fit.converged(),
        statistic = fit
            .targets()
            .iter()
            .map(|t| t.statistic().name())
            .collect::<Vec<_>>(),
        probability = column(&|t| match t.statistic() {
            Statistic::Quantile(p) => p,
            _ => f64::NAN,
        }),
        target = column(&|t| t.value()),
        fitted = fit.fitted().to_vec(),
        relative_error = fit.relative_errors(),
        weight = column(&|t| t.weight_of()),
        statistics = statistics
    ))
}

/// The product-limit estimator: `list(x, at_risk, events, survival)`.
#[extendr]
fn product_limit_rust(
    losses: &[f64],
    reporting: &[f64],
    censored: &[f64],
    weights: &[f64],
) -> Result<List> {
    let data = large_losses(losses, reporting, censored, weights)?;
    let s = prospicio_prob::severity_fit::product_limit(&data);
    Ok(list!(
        x = s.iter().map(|p| p.x).collect::<Vec<_>>(),
        at_risk = s.iter().map(|p| p.at_risk).collect::<Vec<_>>(),
        events = s.iter().map(|p| p.events).collect::<Vec<_>>(),
        survival = s.iter().map(|p| p.survival).collect::<Vec<_>>()
    ))
}

/// A severity against the product-limit estimate: `list(x, at_risk,
/// survival, model_survival, model_quantile, max_distance, ks_p_value,
/// tail_mean, tail_cv)`.
#[extendr]
fn goodness_of_fit_rust(
    severity: Robj,
    losses: &[f64],
    reporting: &[f64],
    censored: &[f64],
    weights: &[f64],
    upper: &[f64],
) -> Result<List> {
    let dist = crate::distributions::dist_from_robj(&severity)?;
    let data = bounded_above(large_losses(losses, reporting, censored, weights)?, upper)?;
    let g = prospicio_prob::severity_fit::goodness_of_fit(&dist, &data).map_err(to_r)?;
    // The tail moments' threshold: the lowest reporting threshold.
    let lowest = reporting.iter().copied().fold(f64::INFINITY, f64::min);
    let lowest = if lowest.is_finite() { lowest } else { 0.0 };
    let tail = prospicio_prob::severity_fit::tail_moments(&dist, lowest).map_err(to_r)?;
    Ok(list!(
        x = g.steps.iter().map(|p| p.x).collect::<Vec<_>>(),
        at_risk = g.steps.iter().map(|p| p.at_risk).collect::<Vec<_>>(),
        survival = g.steps.iter().map(|p| p.survival).collect::<Vec<_>>(),
        model_survival = g.model_survival,
        model_quantile = g.model_quantile,
        max_distance = g.max_distance,
        ks_p_value = g.ks_p_value,
        tail_mean = tail.mean,
        tail_cv = tail.cv
    ))
}

/// The parametric bootstrap of a fit's KS p-value: `list(max_distance,
/// p_value, distances, failed)`. `t` NaN for none, `limits` empty for none.
#[extendr]
#[allow(clippy::too_many_arguments)]
fn ks_bootstrap_rust(
    family: &str,
    losses: &[f64],
    reporting: &[f64],
    censored: &[f64],
    weights: &[f64],
    upper: &[f64],
    t: f64,
    limits: &[f64],
    replicates: f64,
    seed: f64,
) -> Result<List> {
    use prospicio_prob::severity_fit::{Family, fit_severity_with_threshold};
    let family = Family::from_name(family).map_err(to_r)?;
    let data = bounded_above(large_losses(losses, reporting, censored, weights)?, upper)?;
    let t = (!t.is_nan()).then_some(t);
    let replicates = crate::whole(replicates, "replicates")? as usize;
    let seed = crate::whole(seed, "seed")?;
    let fit = fit_severity_with_threshold(family, &data, t).map_err(to_r)?;
    let limits = (!limits.is_empty()).then_some(limits);
    let b = prospicio_prob::severity_fit::ks_bootstrap(&fit, &data, limits, replicates, seed)
        .map_err(to_r)?;
    Ok(list!(
        max_distance = b.max_distance,
        p_value = b.p_value,
        distances = b.distances,
        failed = b.failed as f64
    ))
}

/// Every fitted family's survival at the losses beside their plotting
/// positions: `list(loss, empirical, families, curves)`, `curves` a list
/// of one vector per family in AIC order. `families` empty means all nine.
#[extendr]
fn fit_curves_rust(
    losses: &[f64],
    threshold: f64,
    families: Vec<String>,
    points: f64,
) -> Result<List> {
    use prospicio_prob::severity_fit::Family;
    if !(points >= 0.0 && points.fract() == 0.0) {
        return Err(Error::Other(format!(
            "points must be a whole number, got {points}"
        )));
    }
    let families: Vec<Family> = if families.is_empty() {
        Family::ALL.to_vec()
    } else {
        families
            .iter()
            .map(|n| Family::from_name(n))
            .collect::<prospicio_core::Result<_>>()
            .map_err(to_r)?
    };
    let kept: Vec<f64> = losses.iter().copied().filter(|&y| y >= threshold).collect();
    let n = kept.len();
    let data = large_losses(&kept, &vec![threshold; n], &[], &[])?;
    let c = prospicio_prob::severity_fit::fit_curves(&data, threshold, &families, points as usize)
        .map_err(to_r)?;
    let names: Vec<&str> = c.curves.iter().map(|(f, _)| f.family().name()).collect();
    let curves = List::from_values(c.curves.iter().map(|(_, s)| Robj::from(s.clone())));
    Ok(list!(
        loss = c.losses,
        empirical = c.empirical,
        families = names,
        curves = curves
    ))
}

/// A finite mixture of severities.
#[extendr]
pub(crate) struct MixtureDist {
    pub(crate) inner: std::sync::Arc<prospicio_prob::Mixture>,
}

severity_class!(MixtureDist {
    /// `components` is a list of severity pointers, `weights` their
    /// probabilities.
    fn new(weights: &[f64], components: List) -> Result<Self> {
        if weights.len() != components.len() {
            return Err(Error::Other("give one weight per component".into()));
        }
        let parts = weights
            .iter()
            .zip(components.values())
            .map(|(&w, c)| Ok((w, crate::distributions::severity_from_robj(&c)?)))
            .collect::<Result<Vec<_>>>()?;
        let inner = prospicio_prob::Mixture::from_dists(parts).map_err(to_r)?;
        Ok(Self {
            inner: std::sync::Arc::new(inner),
        })
    }

    /// Component `i` conditioned on `(breaks[i], breaks[i + 1]]`.
    fn splice(weights: &[f64], components: List, breaks: &[f64]) -> Result<Self> {
        if weights.len() != components.len() {
            return Err(Error::Other("give one weight per component".into()));
        }
        let parts = weights
            .iter()
            .zip(components.values())
            .map(|(&w, c)| Ok((w, crate::distributions::severity_from_robj(&c)?)))
            .collect::<Result<Vec<_>>>()?;
        let inner = prospicio_prob::Truncated::splice(parts, breaks).map_err(to_r)?;
        Ok(Self {
            inner: std::sync::Arc::new(inner),
        })
    }

    fn weights(&self) -> Vec<f64> {
        self.inner.weights().to_vec()
    }
});

/// An R function held by a [`prospicio_prob::Custom`].
struct RFunction(Function);

// SAFETY: R must only be entered from its main thread. The `Custom` that
// holds these is built with `parallel_safe = false`, and every parallel
// path in prospicio-prob and prospicio-aggregate checks `is_parallel_safe()` and runs
// on the calling thread instead, which for an R binding is R's main
// thread.
unsafe impl Send for RFunction {}
unsafe impl Sync for RFunction {}

impl RFunction {
    fn call(&self, x: f64, what: &str) -> std::result::Result<f64, String> {
        let v = self.0.call(pairlist!(x)).map_err(|e| e.to_string())?;
        v.as_real()
            .ok_or_else(|| format!("{what} must return one number"))
    }
}

fn r_callback(f: Function, what: &'static str) -> prospicio_prob::custom::Callback {
    let f = RFunction(f);
    std::sync::Arc::new(move |x: f64| f.call(x, what))
}

/// A severity from an R `cdf` and optional `quantile` function.
#[extendr]
pub(crate) struct CustomDist {
    pub(crate) inner: prospicio_prob::Custom,
}

severity_class!(CustomDist {
    /// `quantile` is `NULL` or a function.
    fn new(cdf: Function, quantile: Robj, name: &str) -> Result<Self> {
        let quantile = if quantile.is_null() {
            None
        } else {
            let q = Function::try_from(quantile)
                .map_err(|_| Error::Other("quantile must be a function or NULL".into()))?;
            Some(r_callback(q, "quantile"))
        };
        let inner = prospicio_prob::Custom::new(name, r_callback(cdf, "cdf"), quantile, false)
            .map_err(to_r)?;
        Ok(Self { inner })
    }

    fn name(&self) -> String {
        self.inner.name().to_string()
    }

    fn has_quantile(&self) -> bool {
        self.inner.has_quantile()
    }

    fn upper(&self) -> f64 {
        self.inner.upper()
    }

    /// The first callback error since construction, or "".
    fn last_error(&self) -> String {
        self.inner.error().unwrap_or_default()
    }
});

extendr_module! {
    mod pareto;
    impl CustomDist;
    fn local_pareto_convert;
    impl Pareto;
    impl PiecewisePareto;
    impl LogAffinePareto;
    impl GeneralizedPareto;
    impl GammaDist;
    impl TweedieDist;
    impl WeibullDist;
    impl ExponentialDist;
    impl LoglogisticDist;
    impl InverseGammaDist;
    impl InverseGaussianDist;
    impl BurrDist;
    impl BetaDist;
    impl KumaraswamyDist;
    impl KappaDist;
    impl TruncatedDist;
    impl AffineDist;
    impl SizeOfLossDist;
    impl PolicyLimitsDist;
    fn pareto_fit_standard_error_rust;
    fn severity_fit_rust;
    fn product_limit_rust;
    fn goodness_of_fit_rust;
    fn fit_curves_rust;
    fn ks_bootstrap_rust;
    fn grouped_fit_rust;
    fn grouped_goodness_of_fit_rust;
    fn lev_distance_fit_rust;
    fn target_fit_rust;
    fn piecewise_pareto_fit_standard_errors_rust;
    impl MixtureDist;
    impl Binomial;
    fn claim_count_parameters;
}

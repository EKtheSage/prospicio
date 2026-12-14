//! Probability lane: wrappers over `prospicio_prob` for the R `distributions.R`
//! API. Numeric arguments are vectors, as R users expect.

use extendr_api::prelude::*;
use extendr_api::{Error, Result};
use prospicio_core::StreamRng;
use prospicio_prob::{
    ComponentKey, Counting, DiscretizationReport, Dist, Distribution, Empirical, Grid as GridInner,
    KeyValue, PredictiveDistribution as PdInner, Provenance, Sampled as SampledInner, Severity,
    SeverityDist,
};

use crate::{row_major, to_r, whole};

/// Lognormal distribution: `ln X ~ Normal(meanlog, sdlog^2)`.
#[extendr]
pub(crate) struct Lognormal {
    pub(crate) inner: prospicio_prob::Lognormal,
}

#[extendr]
impl Lognormal {
    fn new(meanlog: f64, sdlog: f64) -> Result<Self> {
        let inner = prospicio_prob::Lognormal::new(meanlog, sdlog).map_err(to_r)?;
        Ok(Self { inner })
    }

    fn from_mean_cv(mean: f64, cv: f64) -> Result<Self> {
        let inner = prospicio_prob::Lognormal::from_mean_cv(mean, cv).map_err(to_r)?;
        Ok(Self { inner })
    }

    fn meanlog(&self) -> f64 {
        self.inner.meanlog()
    }

    fn sdlog(&self) -> f64 {
        self.inner.sdlog()
    }

    fn mean(&self) -> f64 {
        self.inner.mean()
    }

    fn variance(&self) -> f64 {
        self.inner.variance()
    }

    fn cdf(&self, x: &[f64]) -> Vec<f64> {
        x.iter().map(|&x| self.inner.cdf(x)).collect()
    }

    fn quantile(&self, p: &[f64]) -> Result<Vec<f64>> {
        p.iter()
            .map(|&p| self.inner.quantile(p).map_err(to_r))
            .collect()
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

    fn survival(&self, x: &[f64]) -> Vec<f64> {
        x.iter().map(|&x| self.inner.survival(x)).collect()
    }

    fn layer_variance(&self, limit: f64, attachment: f64) -> f64 {
        self.inner.layer_variance(limit, attachment)
    }

    fn layer_second_moment(&self, limit: f64, attachment: f64) -> f64 {
        self.inner.layer_second_moment(limit, attachment)
    }

    /// `n` draws from stream `stream` of the generator keyed by `seed`. R has
    /// no 64-bit integers, so ids arrive as doubles holding whole numbers.
    fn sample(&self, n: f64, seed: f64, stream: f64) -> Result<Vec<f64>> {
        let n = whole(n, "n")?;
        let mut rng = StreamRng::new(whole(seed, "seed")?, whole(stream, "stream")?);
        Ok(self.inner.sample(&mut rng, n as usize))
    }
}

/// Any native distribution: a parametric family, a mixture, a grid or a
/// sampled distribution.
pub(crate) fn dist_from_robj(obj: &Robj) -> Result<Dist> {
    use crate::pareto::{
        AffineDist, BetaDist, BurrDist, CustomDist, ExponentialDist, GammaDist, GeneralizedPareto,
        InverseGammaDist, InverseGaussianDist, KappaDist, KumaraswamyDist, LogAffinePareto,
        LoglogisticDist, MixtureDist, Pareto, PiecewisePareto, PolicyLimitsDist, SizeOfLossDist,
        TruncatedDist, TweedieDist, WeibullDist,
    };
    if let Ok(d) = <&Lognormal>::try_from(obj) {
        return Ok(d.inner.into());
    }
    if let Ok(g) = <&Grid>::try_from(obj) {
        return Ok(g.inner.clone().into());
    }
    if let Ok(d) = <&Pareto>::try_from(obj) {
        return Ok(d.inner.into());
    }
    if let Ok(d) = <&PiecewisePareto>::try_from(obj) {
        return Ok(d.inner.clone().into());
    }
    if let Ok(d) = <&LogAffinePareto>::try_from(obj) {
        return Ok(d.inner.into());
    }
    if let Ok(d) = <&GeneralizedPareto>::try_from(obj) {
        return Ok(d.inner.into());
    }
    if let Ok(d) = <&GammaDist>::try_from(obj) {
        return Ok(d.inner.into());
    }
    if let Ok(d) = <&TweedieDist>::try_from(obj) {
        return Ok(d.inner.into());
    }
    if let Ok(d) = <&WeibullDist>::try_from(obj) {
        return Ok(d.inner.into());
    }
    if let Ok(d) = <&LoglogisticDist>::try_from(obj) {
        return Ok(d.inner.into());
    }
    if let Ok(d) = <&ExponentialDist>::try_from(obj) {
        return Ok(d.inner.into());
    }
    if let Ok(d) = <&InverseGammaDist>::try_from(obj) {
        return Ok(d.inner.into());
    }
    if let Ok(d) = <&InverseGaussianDist>::try_from(obj) {
        return Ok(d.inner.into());
    }
    if let Ok(d) = <&BurrDist>::try_from(obj) {
        return Ok(d.inner.into());
    }
    if let Ok(d) = <&BetaDist>::try_from(obj) {
        return Ok(d.inner.into());
    }
    if let Ok(d) = <&KumaraswamyDist>::try_from(obj) {
        return Ok(d.inner.into());
    }
    if let Ok(d) = <&KappaDist>::try_from(obj) {
        return Ok(d.inner.into());
    }
    if let Ok(d) = <&TruncatedDist>::try_from(obj) {
        return Ok(Dist::Truncated(d.inner.clone()));
    }
    if let Ok(d) = <&AffineDist>::try_from(obj) {
        return Ok(Dist::Affine(d.inner.clone()));
    }
    if let Ok(d) = <&PolicyLimitsDist>::try_from(obj) {
        return Ok(Dist::PolicyLimits(d.inner.clone()));
    }
    if let Ok(d) = <&SizeOfLossDist>::try_from(obj) {
        return Ok(Dist::SizeOfLoss(d.inner.clone()));
    }
    if let Ok(d) = <&MixtureDist>::try_from(obj) {
        return Ok(d.inner.clone().into());
    }
    if let Ok(s) = <&Sampled>::try_from(obj) {
        return Ok(s.inner.clone().into());
    }
    if let Ok(d) = <&CustomDist>::try_from(obj) {
        return Ok(d.inner.clone().into());
    }
    Err(Error::Other(format!(
        "expected a distribution ({SEVERITIES}, or a sampled distribution)"
    )))
}

/// A distribution as a JSON document (`Dist::to_json`).
#[extendr]
fn dist_to_json_rust(dist: Robj) -> Result<String> {
    dist_from_robj(&dist)?.to_json().map_err(to_r)
}

/// A distribution from a JSON document: `list(family, ptr)`, the pointer
/// of the family's Rust type for R to wrap in its class.
#[extendr]
fn dist_from_json_rust(text: &str) -> Result<List> {
    let d = Dist::from_json(text).map_err(to_r)?;
    let family = d.family();
    let ptr = dist_to_robj(d)?;
    Ok(list!(family = family, ptr = ptr))
}

/// A distribution as the pointer of its family's Rust type, for R to wrap
/// in its class by `Dist::family`.
pub(crate) fn dist_to_robj(d: Dist) -> Result<Robj> {
    use crate::pareto::{
        AffineDist, BetaDist, BurrDist, ExponentialDist, GammaDist, GeneralizedPareto,
        InverseGammaDist, InverseGaussianDist, KappaDist, KumaraswamyDist, LogAffinePareto,
        LoglogisticDist, MixtureDist, Pareto, PiecewisePareto, PolicyLimitsDist, SizeOfLossDist,
        TruncatedDist, TweedieDist, WeibullDist,
    };
    Ok(match d {
        Dist::Lognormal(inner) => Lognormal { inner }.into(),
        Dist::Pareto(inner) => Pareto { inner }.into(),
        Dist::PiecewisePareto(inner) => PiecewisePareto { inner }.into(),
        Dist::LogAffinePareto(inner) => LogAffinePareto { inner }.into(),
        Dist::GeneralizedPareto(inner) => GeneralizedPareto { inner }.into(),
        Dist::Gamma(inner) => GammaDist { inner }.into(),
        Dist::Tweedie(inner) => TweedieDist { inner }.into(),
        Dist::Weibull(inner) => WeibullDist { inner }.into(),
        Dist::Loglogistic(inner) => LoglogisticDist { inner }.into(),
        Dist::Exponential(inner) => ExponentialDist { inner }.into(),
        Dist::InverseGamma(inner) => InverseGammaDist { inner }.into(),
        Dist::InverseGaussian(inner) => InverseGaussianDist { inner }.into(),
        Dist::Burr(inner) => BurrDist { inner }.into(),
        Dist::Beta(inner) => BetaDist { inner }.into(),
        Dist::Kumaraswamy(inner) => KumaraswamyDist { inner }.into(),
        Dist::Kappa(inner) => KappaDist { inner }.into(),
        Dist::Truncated(inner) => TruncatedDist { inner }.into(),
        Dist::Affine(inner) => AffineDist { inner }.into(),
        Dist::PolicyLimits(inner) => PolicyLimitsDist { inner }.into(),
        Dist::Mixture(inner) => MixtureDist { inner }.into(),
        Dist::SizeOfLoss(inner) => SizeOfLossDist { inner }.into(),
        Dist::Grid(inner) => Grid::wrap(inner).into(),
        Dist::Sampled(inner) => Sampled { inner }.into(),
        Dist::Custom(_) => {
            return Err(Error::Other(
                "a custom distribution cannot be loaded".into(),
            ));
        }
    })
}

/// The distributions accepted as a severity, for error messages.
const SEVERITIES: &str = "lognormal, exponential, gamma, tweedie, weibull, loglogistic, inverse gamma, \
                          inverse Gaussian, Burr, beta, Kumaraswamy, kappa, truncated, policy \
                          limits, mixture, grid, \
                          custom, or \
                          a Pareto-family distribution";

/// The third moment of the loss to the layer `limit` xs `attachment` of any
/// severity, by quadrature.
#[extendr]
fn layer_third_moment_rust(severity: Robj, limit: &[f64], attachment: &[f64]) -> Result<Vec<f64>> {
    let sev = severity_from_robj(&severity)?;
    let n = limit.len().max(attachment.len());
    if n > 0 && (limit.is_empty() || attachment.is_empty()) {
        return Err(Error::Other(
            "limit and attachment must not be empty".into(),
        ));
    }
    Ok((0..n)
        .map(|i| sev.layer_third_moment(limit[i % limit.len()], attachment[i % attachment.len()]))
        .collect())
}

/// The skewness of any distribution, NaN where it does not exist or
/// cannot be given to 1e-6 (`Dist::skewness`).
#[extendr]
fn skewness_rust(dist: Robj) -> Result<f64> {
    Ok(dist_from_robj(&dist)?.skewness())
}

/// The excess kurtosis of any distribution, NaN where it does not exist or
/// cannot be given to 1e-6 (`Dist::excess_kurtosis`).
#[extendr]
fn excess_kurtosis_rust(dist: Robj) -> Result<f64> {
    Ok(dist_from_robj(&dist)?.excess_kurtosis())
}

/// A severity accepted wherever a parametric or discretized loss
/// distribution can be used: any distribution but a sampled one, which has
/// no exact layer moments, and a kappa distribution that is not a severity
/// (a support without a lower end, or a shape above 1).
pub(crate) fn severity_from_robj(obj: &Robj) -> Result<SeverityDist> {
    let dist = dist_from_robj(obj)
        .map_err(|_| Error::Other(format!("expected a severity: {SEVERITIES}")))?;
    SeverityDist::try_from(dist).map_err(|dist| {
        let reason = match dist {
            Dist::Kappa(_) => {
                "a kappa distribution is a severity only where its support has a lower end \
                 (h > 0, or k < 0), neither shape is above 1 and its parameters are in the \
                 range its tests cover"
            }
            _ => "a sampled distribution has no exact layer moments",
        };
        Error::Other(format!("expected a severity ({SEVERITIES}); {reason}"))
    })
}

/// Claim counts arrive from R as doubles holding whole numbers.
fn counts(k: &[f64]) -> Result<Vec<u64>> {
    k.iter().map(|&k| whole(k, "k")).collect()
}

/// Poisson claim counts.
#[extendr]
pub(crate) struct Poisson {
    pub(crate) inner: prospicio_prob::Poisson,
}

#[extendr]
impl Poisson {
    fn new(lambda: f64) -> Result<Self> {
        let inner = prospicio_prob::Poisson::new(lambda).map_err(to_r)?;
        Ok(Self { inner })
    }

    fn lambda(&self) -> f64 {
        self.inner.lambda()
    }

    fn pmf(&self, k: &[f64]) -> Result<Vec<f64>> {
        Ok(counts(k)?.into_iter().map(|k| self.inner.pmf(k)).collect())
    }

    fn cdf(&self, k: &[f64]) -> Result<Vec<f64>> {
        Ok(counts(k)?.into_iter().map(|k| self.inner.cdf(k)).collect())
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

/// Negative binomial claim counts: mean `r beta`, variance
/// `r beta (1 + beta)`.
#[extendr]
pub(crate) struct NegativeBinomial {
    pub(crate) inner: prospicio_prob::NegativeBinomial,
}

#[extendr]
impl NegativeBinomial {
    fn new(r: f64, beta: f64) -> Result<Self> {
        let inner = prospicio_prob::NegativeBinomial::new(r, beta).map_err(to_r)?;
        Ok(Self { inner })
    }

    fn from_mean_variance(mean: f64, variance: f64) -> Result<Self> {
        let inner =
            prospicio_prob::NegativeBinomial::from_mean_variance(mean, variance).map_err(to_r)?;
        Ok(Self { inner })
    }

    fn r(&self) -> f64 {
        self.inner.r()
    }

    fn beta(&self) -> f64 {
        self.inner.beta()
    }

    fn pmf(&self, k: &[f64]) -> Result<Vec<f64>> {
        Ok(counts(k)?.into_iter().map(|k| self.inner.pmf(k)).collect())
    }

    fn cdf(&self, k: &[f64]) -> Result<Vec<f64>> {
        Ok(counts(k)?.into_iter().map(|k| self.inner.cdf(k)).collect())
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

/// A distribution on an evenly spaced lattice, with the report of how it was
/// discretized when it came from `discretize()`.
#[extendr]
pub(crate) struct Grid {
    pub(crate) inner: GridInner,
    /// How the grid was made (a discretization or compound report), as the
    /// named list R sees, or `None` for a grid built from probabilities.
    report: Option<List>,
}

impl Grid {
    pub(crate) fn wrap(inner: GridInner) -> Self {
        Self {
            inner,
            report: None,
        }
    }

    pub(crate) fn with_report(inner: GridInner, report: List) -> Self {
        Self {
            inner,
            report: Some(report),
        }
    }
}

fn discretization_list(r: &DiscretizationReport) -> List {
    let method = match r.method {
        prospicio_prob::Discretization::LocalMoment => "local_moment",
        prospicio_prob::Discretization::Rounding => "rounding",
        prospicio_prob::Discretization::Lower => "lower",
    };
    list!(
        method = method,
        step = r.step,
        points = r.points as f64,
        tail_mass = r.tail_mass,
        lower_tail_mass = r.lower_tail_mass,
        source_mean = r.source_mean,
        grid_mean = r.grid_mean,
        mean_error = r.mean_error()
    )
}

#[extendr]
impl Grid {
    fn new(step: f64, probs: &[f64], zero_index: f64) -> Result<Self> {
        let zero_index = whole(zero_index, "zero_index")? as usize;
        let inner = GridInner::new(step, probs.to_vec())
            .and_then(|g| g.with_zero_index(zero_index))
            .map_err(to_r)?;
        Ok(Self::wrap(inner))
    }

    /// `method` is "local_moment", "rounding" or "lower".
    fn discretize(
        severity: Robj,
        step: f64,
        points: f64,
        method: &str,
        zero_index: f64,
    ) -> Result<Self> {
        let zero_index = whole(zero_index, "zero_index")? as usize;
        let sev = severity_from_robj(&severity)?;
        let points = whole(points, "points")? as usize;
        let (inner, report) = match method {
            "local_moment" => GridInner::local_moment_on(&sev, step, points, zero_index),
            "rounding" => GridInner::rounding_on(&sev, step, points, zero_index),
            "lower" => GridInner::lower_on(&sev, step, points, zero_index),
            other => {
                return Err(Error::Other(format!(
                    "method must be local_moment, rounding or lower, got {other}"
                )));
            }
        }
        .map_err(to_r)?;
        Ok(Self::with_report(inner, discretization_list(&report)))
    }

    fn origin(&self) -> f64 {
        self.inner.origin()
    }

    fn zero_index(&self) -> f64 {
        self.inner.zero_index() as f64
    }

    fn step(&self) -> f64 {
        self.inner.step()
    }

    fn probs(&self) -> Vec<f64> {
        self.inner.probs().to_vec()
    }

    /// The distribution of `f(X)` on the same step: `list(grid, on_points)`.
    fn map(&self, f: Function) -> Result<List> {
        // An R error inside `f` becomes NaN for the Rust side, which
        // rejects it; the original error is returned instead.
        let mut failure = None;
        let result = self.inner.map(|x| {
            let value = f.call(pairlist!(x)).and_then(|v| {
                v.as_real()
                    .ok_or(Error::Other("f must return a number".into()))
            });
            match value {
                Ok(v) => v,
                Err(e) => {
                    failure.get_or_insert(e);
                    f64::NAN
                }
            }
        });
        if let Some(e) = failure {
            return Err(e);
        }
        let (inner, on_points) = result.map_err(to_r)?;
        Ok(list!(grid = Self::wrap(inner), on_points = on_points))
    }

    /// The report of how the grid was made, as a named list, or NULL.
    fn report(&self) -> Robj {
        match &self.report {
            None => ().into(),
            Some(list) => list.clone().into(),
        }
    }

    fn mean(&self) -> f64 {
        self.inner.mean()
    }

    fn variance(&self) -> f64 {
        self.inner.variance()
    }

    fn cdf(&self, x: &[f64]) -> Vec<f64> {
        x.iter().map(|&x| self.inner.cdf(x)).collect()
    }

    fn quantile(&self, p: &[f64]) -> Result<Vec<f64>> {
        p.iter()
            .map(|&p| self.inner.quantile(p).map_err(to_r))
            .collect()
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
}

/// A distribution known only through equally weighted draws.
#[extendr]
pub(crate) struct Sampled {
    pub(crate) inner: SampledInner,
}

#[extendr]
impl Sampled {
    fn new(draws: &[f64]) -> Result<Self> {
        let inner = SampledInner::new(draws.to_vec()).map_err(to_r)?;
        Ok(Self { inner })
    }

    fn draws(&self) -> Vec<f64> {
        self.inner.draws().to_vec()
    }

    fn mean(&self) -> f64 {
        self.inner.mean()
    }

    fn variance(&self) -> f64 {
        self.inner.variance()
    }

    fn cdf(&self, x: &[f64]) -> Vec<f64> {
        x.iter().map(|&x| self.inner.cdf(x)).collect()
    }

    fn quantile(&self, p: &[f64]) -> Result<Vec<f64>> {
        p.iter()
            .map(|&p| self.inner.quantile(p).map_err(to_r))
            .collect()
    }

    /// `method` is "inverted_cdf" (R `type = 1`) or "linear" (`type = 7`).
    fn var(&self, p: &[f64], method: &str) -> Result<Vec<f64>> {
        let method = crate::risk::quantile_method(method)?;
        p.iter()
            .map(|&p| self.inner.var_with(p, method).map_err(to_r))
            .collect()
    }

    /// `method` is "exact" (mass `1/n` per draw) or "linear" (the mean of
    /// the linear quantile function over `[p, 1]`).
    fn tvar(&self, p: &[f64], method: &str) -> Result<Vec<f64>> {
        let method = crate::risk::tvar_method(method)?;
        p.iter()
            .map(|&p| self.inner.tvar_with(p, method).map_err(to_r))
            .collect()
    }

    /// The VaR less the mean, under `method` as `var`.
    fn var_excess(&self, p: &[f64], method: &str) -> Result<Vec<f64>> {
        let method = crate::risk::quantile_method(method)?;
        p.iter()
            .map(|&p| self.inner.var_excess_with(p, method).map_err(to_r))
            .collect()
    }

    /// The TVaR less the mean, under `method` as `tvar`.
    fn tvar_excess(&self, p: &[f64], method: &str) -> Result<Vec<f64>> {
        let method = crate::risk::tvar_method(method)?;
        p.iter()
            .map(|&p| self.inner.tvar_excess_with(p, method).map_err(to_r))
            .collect()
    }

    /// The window TVaR between `p_low` and `p_high`, under `method` as
    /// `tvar`.
    fn window_tvar(&self, p_low: f64, p_high: f64, method: &str) -> Result<f64> {
        let method = crate::risk::tvar_method(method)?;
        self.inner
            .window_tvar_with(p_low, p_high, method)
            .map_err(to_r)
    }
}

/// Component keys from R key columns (a list with one column per dimension
/// and one entry per component).
pub(crate) fn components_from_keys(
    dims: &[String],
    keys: List,
    n_components: usize,
) -> Result<Vec<ComponentKey>> {
    let columns: Vec<Vec<KeyValue>> = keys
        .values()
        .map(|c| key_column(&c))
        .collect::<Result<_>>()?;
    if columns.len() != dims.len() {
        return Err(Error::Other(format!(
            "{} key columns for {} dimensions",
            columns.len(),
            dims.len()
        )));
    }
    if columns.iter().any(|c| c.len() != n_components) {
        return Err(Error::Other(format!(
            "every key column needs one entry per component ({n_components})"
        )));
    }
    Ok((0..n_components)
        .map(|j| columns.iter().map(|c| c[j].clone()).collect())
        .collect())
}

/// Converts one R key column (character, integer or double) to key values.
/// A component key from an R list or vector, one entry per dimension.
pub(crate) fn key_from_list(key: List) -> Result<ComponentKey> {
    key.values()
        .map(|v| {
            let mut values = key_column(&v)?;
            if values.len() != 1 {
                return Err(Error::Other("each key needs one value".into()));
            }
            Ok(values.remove(0))
        })
        .collect()
}

pub(crate) fn key_column(col: &Robj) -> Result<Vec<KeyValue>> {
    if let Some(s) = col.as_str_vector() {
        return Ok(s.into_iter().map(KeyValue::from).collect());
    }
    if let Some(i) = col.as_integer_slice() {
        return Ok(i.iter().map(|&v| KeyValue::Int(i64::from(v))).collect());
    }
    if let Some(d) = col.as_real_slice() {
        return d
            .iter()
            .map(|&v| {
                if v.fract() == 0.0 && v.abs() < EXACT_INT_LIMIT as f64 {
                    Ok(KeyValue::Int(v as i64))
                } else {
                    Err(Error::Other(format!("key value {v} is not a whole number")))
                }
            })
            .collect();
    }
    Err(Error::Other(
        "key columns must be character or whole numbers".into(),
    ))
}

/// The joint result every model returns.
// Every integer strictly inside these bounds has a unique R double.
const EXACT_INT_LIMIT: i64 = 1 << 53;

fn decimal_keys(pd: &PdInner, d: usize) -> bool {
    pd.components()
        .iter()
        .all(|k| matches!(k[d], KeyValue::Int(_)))
        && pd.components().iter().any(|k| {
            matches!(k[d], KeyValue::Int(i)
            if i <= -EXACT_INT_LIMIT || i >= EXACT_INT_LIMIT)
        })
}

// Only convert decimal labels in columns which this reader itself
// exposes as decimal strings. Text keys, including "01", stay text.
fn restore_integer(key: &mut KeyValue) {
    if let KeyValue::Text(s) = key
        && let Ok(i) = s.parse::<i64>()
        && i.to_string() == *s
    {
        *key = KeyValue::Int(i);
    }
}

#[extendr]
pub(crate) struct PredictiveDistribution {
    pub(crate) inner: PdInner,
}

#[extendr]
impl PredictiveDistribution {
    fn to_json(&self) -> String {
        self.inner.to_json()
    }

    fn write_ipc(&self, path: &str) -> Result<()> {
        let file = std::fs::File::create(path).map_err(|e| Error::Other(e.to_string()))?;
        self.inner
            .write_ipc(std::io::BufWriter::new(file))
            .map_err(|e| Error::Other(e.to_string()))
    }

    /// `keys` is a list of columns, one per dimension, each with one entry per
    /// component; `draws` is an `n_sims × n_components` matrix in R's
    /// column-major order.
    fn new(dims: Vec<String>, keys: List, draws: &[f64], n_sims: f64) -> Result<Self> {
        let n_sims = whole(n_sims, "n_sims")? as usize;
        let n_components = draws.len().checked_div(n_sims).unwrap_or(0);
        if n_sims == 0 || draws.len() != n_sims * n_components {
            return Err(Error::Other(
                "draws must be an n_sims x n_components matrix".into(),
            ));
        }
        let components = components_from_keys(&dims, keys, n_components)?;
        // Column-major (R) to simulation-major.
        let mut rows = Vec::with_capacity(draws.len());
        for i in 0..n_sims {
            for j in 0..n_components {
                rows.push(draws[i + j * n_sims]);
            }
        }
        let inner =
            PdInner::from_draws(dims, components, rows, Provenance::new("r")).map_err(to_r)?;
        Ok(Self { inner })
    }

    fn dims(&self) -> Vec<String> {
        self.inner.dims().to_vec()
    }

    fn n_sims(&self) -> f64 {
        self.inner.n_sims() as f64
    }

    fn n_components(&self) -> f64 {
        self.inner.n_components() as f64
    }

    /// Key columns as a named list: integers as doubles, text and periods as
    /// character.
    fn keys(&self) -> Robj {
        let dims = self.inner.dims();
        let comps = self.inner.components();
        let columns: Vec<Robj> = (0..dims.len())
            .map(|d| {
                let all_int = comps.iter().all(|k| matches!(k[d], KeyValue::Int(_)));
                if all_int && !decimal_keys(&self.inner, d) {
                    comps
                        .iter()
                        .map(|k| match k[d] {
                            KeyValue::Int(i) => i as f64,
                            _ => unreachable!("checked above"),
                        })
                        .collect::<Vec<f64>>()
                        .into()
                } else {
                    comps
                        .iter()
                        .map(|k| k[d].to_string())
                        .collect::<Vec<String>>()
                        .into()
                }
            })
            .collect();
        List::from_names_and_values(dims, columns)
            .map(Robj::from)
            .unwrap_or_else(|_| ().into())
    }

    /// Draws in R's column-major order (`n_sims × n_components`).
    fn draw_matrix(&self) -> Vec<f64> {
        let (n, m) = (self.inner.n_sims(), self.inner.n_components());
        let d = self.inner.draw_matrix();
        let mut out = Vec::with_capacity(d.len());
        for j in 0..m {
            for i in 0..n {
                out.push(d[i * m + j]);
            }
        }
        out
    }

    /// The component with this key (a list or vector, one entry per
    /// dimension), or NULL. An origin period is named by its label
    /// (`"2021"`, `2021`, `"2021Q3"`).
    fn marginal(&self, key: List) -> Result<Robj> {
        let mut key = key_from_list(key)?;
        for (d, v) in key.iter_mut().take(self.inner.dims().len()).enumerate() {
            if matches!(v, KeyValue::Text(_)) && decimal_keys(&self.inner, d) {
                restore_integer(v);
            }
        }
        Ok(match self.inner.marginal(&key) {
            Some(inner) => Sampled { inner }.into(),
            None => ().into(),
        })
    }

    fn aggregate(&self, keep: Vec<String>) -> Result<Self> {
        let keep: Vec<&str> = keep.iter().map(String::as_str).collect();
        let inner = self.inner.aggregate(&keep).map_err(to_r)?;
        Ok(Self { inner })
    }

    fn select(&self, dim: &str, keys: Robj) -> Result<Self> {
        let mut keys = key_column(&keys)?;
        if let Some(d) = self.inner.dims().iter().position(|name| name == dim)
            && decimal_keys(&self.inner, d)
        {
            keys.iter_mut().for_each(restore_integer);
        }
        let inner = self.inner.select(dim, &keys).map_err(to_r)?;
        Ok(Self { inner })
    }

    fn scale_to_totals(&self, totals: &[f64]) -> Result<Self> {
        let inner = self.inner.scale_to_totals(totals).map_err(to_r)?;
        Ok(Self { inner })
    }

    fn total(&self) -> Sampled {
        Sampled {
            inner: self.inner.total().clone(),
        }
    }

    fn mean(&self) -> f64 {
        self.inner.mean()
    }

    fn variance(&self) -> f64 {
        self.inner.variance()
    }

    fn quantile(&self, p: &[f64]) -> Result<Vec<f64>> {
        p.iter()
            .map(|&p| self.inner.quantile(p).map_err(to_r))
            .collect()
    }

    fn var(&self, p: &[f64]) -> Result<Vec<f64>> {
        p.iter().map(|&p| self.inner.var(p).map_err(to_r)).collect()
    }

    fn tvar(&self, p: &[f64]) -> Result<Vec<f64>> {
        p.iter()
            .map(|&p| self.inner.tvar(p).map_err(to_r))
            .collect()
    }

    /// The total's VaR less its mean.
    fn var_excess(&self, p: &[f64]) -> Result<Vec<f64>> {
        p.iter()
            .map(|&p| self.inner.var_excess(p).map_err(to_r))
            .collect()
    }

    /// The total's TVaR less its mean.
    fn tvar_excess(&self, p: &[f64]) -> Result<Vec<f64>> {
        p.iter()
            .map(|&p| self.inner.tvar_excess(p).map_err(to_r))
            .collect()
    }

    /// Provenance as a list, pairs as `list(name, value)`: see
    /// `provenance_to_robj`.
    fn provenance(&self) -> Robj {
        provenance_to_robj(self.inner.provenance())
    }

    /// The provenance as a JSON document of its own
    /// (`Provenance::to_json`).
    fn provenance_to_json(&self) -> String {
        self.inner.provenance().to_json()
    }
}

/// A provenance record for R, which turns each pair list into a data frame:
/// `parameters`, `samplers` (`NULL` when not recorded) and `versions` as
/// `list(name, value)` of two character vectors, and the random number
/// seed as a decimal string (`NULL` when absent), exact for every `u64`,
/// and the build as a string (`NULL` when absent).
fn provenance_to_robj(p: &Provenance) -> Robj {
    let pairs = |v: &[(String, String)]| -> Robj {
        list!(
            name = v.iter().map(|(k, _)| k.clone()).collect::<Vec<_>>(),
            value = v.iter().map(|(_, x)| x.clone()).collect::<Vec<_>>()
        )
        .into()
    };
    list!(
        model = p.model.clone(),
        parameters = pairs(&p.model_parameters()),
        sources = List::from_values(p.source_records().iter().map(provenance_to_robj)),
        seed = p
            .seed
            .map_or_else(|| Robj::from(()), |s| Robj::from(s.to_string())),
        stream_scheme = p.stream_scheme.clone(),
        samplers = p.samplers.as_deref().map_or_else(|| ().into(), pairs),
        versions = pairs(&p.versions),
        input_hash = p.input_hash.clone(),
        build = p
            .build
            .as_deref()
            .map_or_else(|| Robj::from(()), Robj::from)
    )
    .into()
}

/// Registers the build this library was compiled from (`build.rs`, #1323),
/// so that every provenance record made in the session carries it. Called
/// from `.onLoad`; a release build, or one without git, has none.
#[extendr]
fn register_build_rust() -> Result<()> {
    let id = env!("PROSPICIO_BUILD");
    if !id.is_empty() {
        // The id is the same on every load of this library, so a second
        // registration is `Ok`.
        prospicio_prob::provenance::set_build(id).map_err(to_r)?;
    }
    Ok(())
}

/// Both formats carry their type in the schema. Wrap the original Rust
/// object so no keys, f64s or provenance pass through R's constructors.
#[extendr]
fn read_json_rust(text: &str) -> Result<Robj> {
    // Choose by the decoded top-level field, including escaped strings.
    // Drop the generic value before loading the complete typed object.
    let format = serde_json::from_str::<serde_json::Value>(text)
        .map_err(|e| Error::Other(format!("invalid JSON: {e}")))?
        .get("format")
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned);
    match format.as_deref() {
        Some("risk_rs.event_set") => {
            let inner = prospicio_aggregate::EventSet::from_json(text).map_err(to_r)?;
            Ok(crate::aggregate::EventSet { inner }.into())
        }
        Some("risk_rs.predictive_distribution") => {
            let inner = PdInner::from_json(text).map_err(to_r)?;
            Ok(PredictiveDistribution { inner }.into())
        }
        _ => Err(Error::Other("unknown saved run JSON format".into())),
    }
}

#[extendr]
fn read_ipc_rust(path: &str) -> Result<Robj> {
    use prospicio_prob::ipc::{FORMAT, ipc_file_format};
    let mut file = std::fs::File::open(path).map_err(|e| Error::Other(e.to_string()))?;
    let tag = ipc_file_format(&mut file).map_err(|e| Error::Other(e.to_string()))?;
    match tag.as_deref() {
        Some(FORMAT) => {
            let inner = PdInner::read_ipc(file).map_err(|e| Error::Other(e.to_string()))?;
            Ok(PredictiveDistribution { inner }.into())
        }
        Some("event_set") => {
            let inner = prospicio_aggregate::EventSet::read_ipc(file)
                .map_err(|e| Error::Other(e.to_string()))?;
            Ok(crate::aggregate::EventSet { inner }.into())
        }
        _ => Err(Error::Other("unknown Arrow IPC format".into())),
    }
}

/// A provenance record from a document written by
/// `Provenance::to_json`, in the form of `provenance_to_robj`.
#[extendr]
fn provenance_from_json_rust(text: &str) -> Result<Robj> {
    Ok(provenance_to_robj(
        &Provenance::from_json(text).map_err(to_r)?,
    ))
}

/// Blends predictive distributions with `weights`; see
/// `prospicio_prob::PredictiveDistribution::blend`.
#[extendr]
fn blend_rust(models: List, weights: &[f64], seed: f64) -> Result<PredictiveDistribution> {
    let refs: Vec<&PredictiveDistribution> = models
        .values()
        .map(|m| {
            <&PredictiveDistribution>::try_from(&m)
                .map_err(|_| Error::Other("every model must be a predictive_distribution".into()))
        })
        .collect::<Result<_>>()?;
    let inner: Vec<&PdInner> = refs.iter().map(|p| &p.inner).collect();
    let pd = PdInner::blend(&inner, weights, whole(seed, "seed")?).map_err(to_r)?;
    Ok(PredictiveDistribution { inner: pd })
}

/// Blends with one weight vector per component: `weights` is
/// `components × models` column-major.
#[extendr]
fn blend_by_component_rust(
    models: List,
    weights: &[f64],
    seed: f64,
) -> Result<PredictiveDistribution> {
    let refs: Vec<&PredictiveDistribution> = models
        .values()
        .map(|m| {
            <&PredictiveDistribution>::try_from(&m)
                .map_err(|_| Error::Other("every model must be a predictive_distribution".into()))
        })
        .collect::<Result<_>>()?;
    let k = refs.len();
    if k == 0 || !weights.len().is_multiple_of(k) {
        return Err(Error::Other("weights need one column per model".into()));
    }
    let c = weights.len() / k;
    let rows: Vec<Vec<f64>> = (0..c)
        .map(|j| (0..k).map(|m| weights[m * c + j]).collect())
        .collect();
    let inner: Vec<&PdInner> = refs.iter().map(|p| &p.inner).collect();
    let pd = PdInner::blend_by_component(&inner, &rows, whole(seed, "seed")?).map_err(to_r)?;
    Ok(PredictiveDistribution { inner: pd })
}

/// Joins predictive distributions: `labels` name the `parts`.
#[extendr]
fn join_rust(
    parts: List,
    labels: Vec<String>,
    dim: &str,
    same_simulations: bool,
) -> Result<PredictiveDistribution> {
    use prospicio_prob::portfolio::Pairing;
    let refs: Vec<&PredictiveDistribution> = parts
        .values()
        .map(|m| {
            <&PredictiveDistribution>::try_from(&m)
                .map_err(|_| Error::Other("every part must be a predictive_distribution".into()))
        })
        .collect::<Result<_>>()?;
    if refs.len() != labels.len() {
        return Err(Error::Other("one label per part".into()));
    }
    let pairs: Vec<(&str, &PdInner)> = labels
        .iter()
        .map(String::as_str)
        .zip(refs.iter().map(|p| &p.inner))
        .collect();
    let pairing = if same_simulations {
        Pairing::SameSimulations
    } else {
        Pairing::Independent
    };
    let inner = PdInner::join(&pairs, dim, pairing).map_err(to_r)?;
    Ok(PredictiveDistribution { inner })
}

/// A reorder's result and, by group in order of first appearance, the
/// 1-based input simulation of each result's simulation, concatenated.
fn reordered((inner, index): (PdInner, Vec<Vec<usize>>)) -> Result<List> {
    let index: Vec<f64> = index.iter().flatten().map(|&i| (i + 1) as f64).collect();
    List::from_names_and_values(
        ["result", "index"],
        [
            Robj::from(PredictiveDistribution { inner }),
            Robj::from(index),
        ],
    )
    .map_err(|e| Error::Other(e.to_string()))
}

/// Iman-Conover on the totals of the groups of `dim`, moving whole rows.
#[extendr]
fn reorder_groups_rust(
    pd: Robj,
    dim: &str,
    correlation: &[f64],
    seed: f64,
    kind: &str,
) -> Result<List> {
    use prospicio_prob::portfolio::CorrelationKind;
    let kind = CorrelationKind::from_name(kind)
        .ok_or_else(|| crate::unknown_name("kind", kind, CorrelationKind::NAMES))?;
    let pd = <&PredictiveDistribution>::try_from(&pd)
        .map_err(|_| Error::Other("expected a predictive_distribution".into()))?;
    reordered(
        pd.inner
            .reorder_groups_indexed(dim, correlation, kind, whole(seed, "seed")?)
            .map_err(to_r)?,
    )
}

/// The groups of `dim` reordered to the ranks of a copula's draws, moving
/// whole rows.
#[extendr]
fn reorder_groups_by_copula_rust(pd: Robj, dim: &str, copula: Robj, seed: f64) -> Result<List> {
    let pd = <&PredictiveDistribution>::try_from(&pd)
        .map_err(|_| Error::Other("expected a predictive_distribution".into()))?;
    let copula = <&crate::risk::RiskCopula>::try_from(&copula)
        .map_err(|_| Error::Other("copula must be a copula".into()))?;
    reordered(
        pd.inner
            .reorder_groups_by_copula_indexed(dim, copula.inner.as_copula(), whole(seed, "seed")?)
            .map_err(to_r)?,
    )
}

/// The groups' correlation matrix (row-major) from a long table of pairs.
#[extendr]
fn correlation_from_pairs_rust(
    pd: Robj,
    dim: &str,
    first: Robj,
    second: Robj,
    values: &[f64],
) -> Result<Vec<f64>> {
    let pd = <&PredictiveDistribution>::try_from(&pd)
        .map_err(|_| Error::Other("expected a predictive_distribution".into()))?;
    let (a, b) = (key_column(&first)?, key_column(&second)?);
    if a.len() != values.len() || b.len() != values.len() {
        return Err(Error::Other(
            "the pairs need two group columns and a value column of one length".into(),
        ));
    }
    let pairs: Vec<(KeyValue, KeyValue, f64)> = a
        .into_iter()
        .zip(b)
        .zip(values)
        .map(|((a, b), &v)| (a, b, v))
        .collect();
    pd.inner.correlation_from_pairs(dim, &pairs).map_err(to_r)
}

/// Spearman's rho between the groups' totals, a group a row.
#[extendr]
fn group_spearman_rust(pd: Robj, dim: &str) -> Result<RMatrix<f64>> {
    let pd = <&PredictiveDistribution>::try_from(&pd)
        .map_err(|_| Error::Other("expected a predictive_distribution".into()))?;
    let (groups, rho) = pd.inner.group_spearman(dim).map_err(to_r)?;
    Ok(row_major(&rho, groups.len()))
}

/// TVaR of a discrete distribution at each `p` (`risk::tvar_weighted`).
#[extendr]
fn tvar_weighted_rust(values: &[f64], probs: &[f64], p: &[f64]) -> Result<Vec<f64>> {
    p.iter()
        .map(|&p| prospicio_prob::risk::tvar_weighted(values, probs, p).map_err(to_r))
        .collect()
}

/// The window TVaR of a discrete distribution (`risk::window_tvar_weighted`).
#[extendr]
fn window_tvar_weighted_rust(
    values: &[f64],
    probs: &[f64],
    p_low: f64,
    p_high: f64,
) -> Result<f64> {
    prospicio_prob::risk::window_tvar_weighted(values, probs, p_low, p_high).map_err(to_r)
}

/// `TVaR(t) = VaR(p)` at each `p` (`risk::tvar_threshold`).
#[extendr]
fn tvar_threshold_rust(values: &[f64], probs: &[f64], p: &[f64]) -> Result<Vec<f64>> {
    p.iter()
        .map(|&p| prospicio_prob::risk::tvar_threshold(values, probs, p).map_err(to_r))
        .collect()
}

extendr_module! {
    mod distributions;
    fn tvar_weighted_rust;
    fn layer_third_moment_rust;
    fn skewness_rust;
    fn excess_kurtosis_rust;
    fn tvar_threshold_rust;
    fn window_tvar_weighted_rust;
    fn join_rust;
    fn reorder_groups_rust;
    fn reorder_groups_by_copula_rust;
    fn correlation_from_pairs_rust;
    fn group_spearman_rust;
    fn blend_rust;
    fn blend_by_component_rust;
    impl Lognormal;
    impl Poisson;
    impl NegativeBinomial;
    impl Grid;
    impl Sampled;
    impl PredictiveDistribution;
    fn dist_to_json_rust;
    fn dist_from_json_rust;
    fn provenance_from_json_rust;
    fn read_json_rust;
    fn read_ipc_rust;
    fn register_build_rust;
}

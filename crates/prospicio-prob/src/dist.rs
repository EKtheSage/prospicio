//! [`Dist`], the closed enum of every native distribution, for the places
//! where the family is chosen at run time: the Python and R bindings,
//! serialization and model outputs (`docs/design/distributions.md`,
//! "Static vs dynamic dispatch").
//!
//! Hot loops stay generic over `D: Distribution` and monomorphize; `Dist`
//! dispatches once per call with a `match`, not through a vtable.

use std::sync::Arc;

use prospicio_core::{Result, StreamRng};

use crate::distribution::Distribution;
use crate::evt::Gpd;
use crate::severity::Severity;
use crate::{
    Affine, Beta, Burr, Custom, Exponential, Gamma, Grid, InverseGamma, InverseGaussian, Kappa,
    Kumaraswamy, LogAffinePareto, Loglogistic, Lognormal, Mixture, Pareto, PiecewisePareto,
    PolicyLimits, Sampled, SizeOfLoss, Truncated, Tweedie, Weibull,
};

/// Any native univariate distribution.
///
/// Every variant is a [`Distribution`]; all but [`Dist::Sampled`], and a
/// [`Dist::Kappa`] that is not a severity ([`Kappa::is_severity`]), are
/// also a [`Severity`], which [`Dist::as_severity`] exposes. A `Mixture` is held
/// in an [`Arc`] (its components are trait objects), so cloning a `Dist`
/// never copies one.
///
/// ```
/// use prospicio_prob::{Dist, Distribution, Lognormal, Sampled};
///
/// let dists = vec![
///     Dist::from(Lognormal::from_mean_cv(1000.0, 0.5).unwrap()),
///     Dist::from(Sampled::new(vec![800.0, 1000.0, 1200.0]).unwrap()),
/// ];
/// for d in &dists {
///     assert!((d.mean() - 1000.0).abs() < 1e-9);
/// }
/// // Limited expected values exist for the parametric family only.
/// assert!(dists[0].as_severity().is_some());
/// assert!(dists[1].as_severity().is_none());
/// ```
#[derive(Debug, Clone)]
pub enum Dist {
    Lognormal(Lognormal),
    Pareto(Pareto),
    PiecewisePareto(PiecewisePareto),
    LogAffinePareto(LogAffinePareto),
    GeneralizedPareto(Gpd),
    Exponential(Exponential),
    Gamma(Gamma),
    Tweedie(Tweedie),
    Weibull(Weibull),
    Loglogistic(Loglogistic),
    InverseGamma(InverseGamma),
    InverseGaussian(InverseGaussian),
    Burr(Burr),
    Beta(Beta),
    Kumaraswamy(Kumaraswamy),
    /// Hosking's four-parameter kappa distribution: a severity where its
    /// lower end is finite and neither shape is above 1
    /// ([`Kappa::is_severity`]).
    Kappa(Kappa),
    /// A severity conditioned on a window; held in an [`Arc`], like a
    /// mixture, since it holds a distribution itself.
    Truncated(Arc<Truncated>),
    /// A severity scaled and shifted, in an [`Arc`].
    Affine(Arc<Affine>),
    /// A severity capped by a mix of policy limits, in an [`Arc`].
    PolicyLimits(Arc<PolicyLimits>),
    Mixture(Arc<Mixture>),
    Grid(Grid),
    /// Claim counts and loss totals by size band.
    SizeOfLoss(SizeOfLoss),
    Sampled(Sampled),
    /// A user-defined severity (a Python or R callback): the slow path.
    Custom(Custom),
}

/// Calls `$call` on the inner distribution, whichever it is.
macro_rules! each {
    ($self:ident, $d:ident => $call:expr) => {
        match $self {
            Dist::Lognormal($d) => $call,
            Dist::Pareto($d) => $call,
            Dist::PiecewisePareto($d) => $call,
            Dist::LogAffinePareto($d) => $call,
            Dist::GeneralizedPareto($d) => $call,
            Dist::Exponential($d) => $call,
            Dist::Gamma($d) => $call,
            Dist::Tweedie($d) => $call,
            Dist::Weibull($d) => $call,
            Dist::Loglogistic($d) => $call,
            Dist::InverseGamma($d) => $call,
            Dist::InverseGaussian($d) => $call,
            Dist::Burr($d) => $call,
            Dist::Beta($d) => $call,
            Dist::Kumaraswamy($d) => $call,
            Dist::Kappa($d) => $call,
            Dist::Truncated($d) => $call,
            Dist::Affine($d) => $call,
            Dist::PolicyLimits($d) => $call,
            Dist::Mixture($d) => $call,
            Dist::Grid($d) => $call,
            Dist::SizeOfLoss($d) => $call,
            Dist::Sampled($d) => $call,
            Dist::Custom($d) => $call,
        }
    };
}

impl Dist {
    /// Short name of the family: `"lognormal"`, `"pareto"`,
    /// `"piecewise_pareto"`, `"log_affine_pareto"`, `"generalized_pareto"`,
    /// `"exponential"`, `"gamma"`, `"tweedie"`, `"weibull"`, `"loglogistic"`,
    /// `"inverse_gamma"`, `"inverse_gaussian"`, `"burr"`, `"beta"`,
    /// `"kumaraswamy"`, `"kappa"`, `"truncated"`, `"affine"`, `"policy_limits"`,
    /// `"mixture"`, `"grid"`, `"size_of_loss"`, `"sampled"` or `"custom"`.
    pub fn family(&self) -> &'static str {
        match self {
            Self::Lognormal(_) => "lognormal",
            Self::Pareto(_) => "pareto",
            Self::PiecewisePareto(_) => "piecewise_pareto",
            Self::LogAffinePareto(_) => "log_affine_pareto",
            Self::GeneralizedPareto(_) => "generalized_pareto",
            Self::Exponential(_) => "exponential",
            Self::Gamma(_) => "gamma",
            Self::Tweedie(_) => "tweedie",
            Self::Weibull(_) => "weibull",
            Self::Loglogistic(_) => "loglogistic",
            Self::InverseGamma(_) => "inverse_gamma",
            Self::InverseGaussian(_) => "inverse_gaussian",
            Self::Burr(_) => "burr",
            Self::Beta(_) => "beta",
            Self::Kumaraswamy(_) => "kumaraswamy",
            Self::Kappa(_) => "kappa",
            Self::Truncated(_) => "truncated",
            Self::Affine(_) => "affine",
            Self::PolicyLimits(_) => "policy_limits",
            Self::Mixture(_) => "mixture",
            Self::Grid(_) => "grid",
            Self::SizeOfLoss(_) => "size_of_loss",
            Self::Sampled(_) => "sampled",
            Self::Custom(_) => "custom",
        }
    }

    /// The distribution as a [`Severity`] (limited expected values, layers),
    /// or `None` for [`Dist::Sampled`], whose draws have no exact layer
    /// moments, and for a [`Dist::Kappa`] that is not a severity
    /// ([`Kappa::is_severity`]: a support without a lower end, since a
    /// severity's losses start at a finite one, or a shape above 1;
    /// `docs/design/distributions.md`).
    pub fn as_severity(&self) -> Option<&(dyn Severity + Send + Sync)> {
        Some(match self {
            Self::Lognormal(d) => d,
            Self::Pareto(d) => d,
            Self::PiecewisePareto(d) => d,
            Self::LogAffinePareto(d) => d,
            Self::GeneralizedPareto(d) => d,
            Self::Exponential(d) => d,
            Self::Gamma(d) => d,
            Self::Tweedie(d) => d,
            Self::Weibull(d) => d,
            Self::Loglogistic(d) => d,
            Self::InverseGamma(d) => d,
            Self::InverseGaussian(d) => d,
            Self::Burr(d) => d,
            Self::Beta(d) => d,
            Self::Kumaraswamy(d) => d,
            Self::Kappa(d) if d.is_severity() => d,
            Self::Truncated(d) => d.as_ref(),
            Self::Affine(d) => d.as_ref(),
            Self::PolicyLimits(d) => d.as_ref(),
            Self::Mixture(d) => d.as_ref(),
            Self::Grid(d) => d,
            Self::SizeOfLoss(d) => d,
            Self::Custom(d) => d,
            Self::Sampled(_) | Self::Kappa(_) => return None,
        })
    }
}

impl Distribution for Dist {
    fn mean(&self) -> f64 {
        each!(self, d => d.mean())
    }

    fn variance(&self) -> f64 {
        each!(self, d => d.variance())
    }

    /// The square root of the variance, and the Kumaraswamy's and the
    /// kappa's own, which hold where the variance has left the floats'
    /// range.
    fn std_dev(&self) -> f64 {
        match self {
            Self::Kumaraswamy(d) => d.std_dev(),
            Self::Kappa(d) => d.std_dev(),
            _ => self.variance().sqrt(),
        }
    }

    fn cdf(&self, x: f64) -> f64 {
        each!(self, d => d.cdf(x))
    }

    fn survival(&self, x: f64) -> f64 {
        each!(self, d => d.survival(x))
    }

    fn quantile(&self, p: f64) -> Result<f64> {
        each!(self, d => d.quantile(p))
    }

    fn sample_one(&self, rng: &mut StreamRng) -> f64 {
        each!(self, d => d.sample_one(rng))
    }

    fn sample(&self, rng: &mut StreamRng, n: usize) -> Vec<f64> {
        each!(self, d => d.sample(rng, n))
    }

    fn is_parallel_safe(&self) -> bool {
        each!(self, d => d.is_parallel_safe())
    }

    fn lower_bound(&self) -> f64 {
        each!(self, d => d.lower_bound())
    }
}

macro_rules! from_family {
    ($($variant:ident($ty:ty)),* $(,)?) => {
        $(
            impl From<$ty> for Dist {
                fn from(d: $ty) -> Self {
                    Self::$variant(d)
                }
            }
        )*
    };
}

from_family!(
    Lognormal(Lognormal),
    Pareto(Pareto),
    PiecewisePareto(PiecewisePareto),
    LogAffinePareto(LogAffinePareto),
    GeneralizedPareto(Gpd),
    Exponential(Exponential),
    Gamma(Gamma),
    Tweedie(Tweedie),
    Weibull(Weibull),
    Loglogistic(Loglogistic),
    InverseGamma(InverseGamma),
    InverseGaussian(InverseGaussian),
    Burr(Burr),
    Beta(Beta),
    Kumaraswamy(Kumaraswamy),
    Kappa(Kappa),
    Grid(Grid),
    SizeOfLoss(SizeOfLoss),
    Sampled(Sampled),
    Custom(Custom),
);

/// A [`Dist`] known to be a [`Severity`]: every variant but
/// [`Dist::Sampled`] and a [`Dist::Kappa`] that is not a severity.
///
/// This is what the bindings accept wherever a loss severity is required
/// (collective models, layers, copula marginals, mixture components). It
/// dispatches by `match`, like [`Dist`], with no vtable.
///
/// ```
/// use prospicio_prob::{Dist, Lognormal, Sampled, Severity, SeverityDist};
///
/// let ln = Lognormal::from_mean_cv(1000.0, 0.5).unwrap();
/// let s = SeverityDist::try_from(Dist::from(ln)).unwrap();
/// assert_eq!(s.lev(800.0), ln.lev(800.0));
///
/// let draws = Dist::from(Sampled::new(vec![1.0, 2.0]).unwrap());
/// assert!(SeverityDist::try_from(draws).is_err());
/// ```
#[derive(Debug, Clone)]
pub struct SeverityDist(Dist);

impl SeverityDist {
    /// The distribution.
    pub fn dist(&self) -> &Dist {
        &self.0
    }

    /// The distribution, by value.
    pub fn into_dist(self) -> Dist {
        self.0
    }
}

impl TryFrom<Dist> for SeverityDist {
    /// The distribution back, when it is not a severity
    /// ([`Dist::as_severity`]): a [`Dist::Sampled`], or a [`Dist::Kappa`]
    /// that is not a severity.
    type Error = Dist;

    fn try_from(d: Dist) -> std::result::Result<Self, Dist> {
        if d.as_severity().is_some() {
            Ok(Self(d))
        } else {
            Err(d)
        }
    }
}

impl From<SeverityDist> for Dist {
    fn from(s: SeverityDist) -> Self {
        s.0
    }
}

/// Calls `$call` on the inner severity, whichever it is.
macro_rules! each_severity {
    ($self:ident, $d:ident => $call:expr) => {
        match &$self.0 {
            Dist::Lognormal($d) => $call,
            Dist::Pareto($d) => $call,
            Dist::PiecewisePareto($d) => $call,
            Dist::LogAffinePareto($d) => $call,
            Dist::GeneralizedPareto($d) => $call,
            Dist::Exponential($d) => $call,
            Dist::Gamma($d) => $call,
            Dist::Tweedie($d) => $call,
            Dist::Weibull($d) => $call,
            Dist::Loglogistic($d) => $call,
            Dist::InverseGamma($d) => $call,
            Dist::InverseGaussian($d) => $call,
            Dist::Burr($d) => $call,
            Dist::Beta($d) => $call,
            Dist::Kumaraswamy($d) => $call,
            Dist::Kappa($d) => $call,
            Dist::Truncated($d) => $call,
            Dist::Affine($d) => $call,
            Dist::PolicyLimits($d) => $call,
            Dist::Mixture($d) => $call,
            Dist::Grid($d) => $call,
            Dist::SizeOfLoss($d) => $call,
            Dist::Custom($d) => $call,
            Dist::Sampled(_) => unreachable!("SeverityDist never holds Sampled"),
        }
    };
}

impl Distribution for SeverityDist {
    fn mean(&self) -> f64 {
        self.0.mean()
    }

    fn variance(&self) -> f64 {
        self.0.variance()
    }

    fn std_dev(&self) -> f64 {
        self.0.std_dev()
    }

    fn cdf(&self, x: f64) -> f64 {
        self.0.cdf(x)
    }

    fn survival(&self, x: f64) -> f64 {
        self.0.survival(x)
    }

    fn quantile(&self, p: f64) -> Result<f64> {
        self.0.quantile(p)
    }

    fn sample_one(&self, rng: &mut StreamRng) -> f64 {
        self.0.sample_one(rng)
    }

    fn sample(&self, rng: &mut StreamRng, n: usize) -> Vec<f64> {
        self.0.sample(rng, n)
    }

    fn is_parallel_safe(&self) -> bool {
        self.0.is_parallel_safe()
    }

    fn lower_bound(&self) -> f64 {
        self.0.lower_bound()
    }
}

impl Severity for SeverityDist {
    fn lev(&self, limit: f64) -> f64 {
        if limit.is_nan() {
            return f64::NAN;
        }
        each_severity!(self, d => d.lev(limit))
    }

    fn stop_loss(&self, retention: f64) -> f64 {
        if retention.is_nan() {
            return f64::NAN;
        }
        each_severity!(self, d => d.stop_loss(retention))
    }

    fn layer(&self, limit: f64, attachment: f64) -> f64 {
        if limit.is_nan() || attachment.is_nan() {
            return f64::NAN;
        }
        each_severity!(self, d => d.layer(limit, attachment))
    }

    fn layer_second_moment(&self, limit: f64, attachment: f64) -> f64 {
        if limit.is_nan() || attachment.is_nan() {
            return f64::NAN;
        }
        each_severity!(self, d => d.layer_second_moment(limit, attachment))
    }

    fn layer_variance(&self, limit: f64, attachment: f64) -> f64 {
        if limit.is_nan() || attachment.is_nan() {
            return f64::NAN;
        }
        each_severity!(self, d => d.layer_variance(limit, attachment))
    }

    fn third_moment(&self) -> Option<f64> {
        each_severity!(self, d => d.third_moment())
    }

    fn fourth_moment(&self) -> Option<f64> {
        each_severity!(self, d => d.fourth_moment())
    }

    fn layer_third_moment(&self, limit: f64, attachment: f64) -> f64 {
        if limit.is_nan() || attachment.is_nan() {
            return f64::NAN;
        }
        each_severity!(self, d => d.layer_third_moment(limit, attachment))
    }

    fn breaks(&self) -> Vec<f64> {
        each_severity!(self, d => d.breaks())
    }

    fn survival_rounding(&self) -> f64 {
        each_severity!(self, d => d.survival_rounding())
    }

    /// Through the trait object: `Grid` and `Gpd` have `tvar` methods of
    /// their own, which a call by method syntax would take in place of
    /// the trait's.
    fn tvar(&self, p: f64) -> Result<f64> {
        self.0
            .as_severity()
            .expect("SeverityDist never holds Sampled")
            .tvar(p)
    }
}

impl From<Mixture> for Dist {
    fn from(d: Mixture) -> Self {
        Self::Mixture(Arc::new(d))
    }
}

impl From<Arc<Mixture>> for Dist {
    fn from(d: Arc<Mixture>) -> Self {
        Self::Mixture(d)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all() -> Vec<Dist> {
        let ln = Lognormal::from_mean_cv(1000.0, 0.8).unwrap();
        vec![
            ln.into(),
            Pareto::new(500.0, 2.5).unwrap().into(),
            Exponential::new(750.0).unwrap().into(),
            Gamma::new(2.0, 500.0).unwrap().into(),
            Weibull::new(1.5, 1000.0).unwrap().into(),
            Loglogistic::new(4.0, 900.0).unwrap().into(),
            InverseGamma::new(3.5, 2500.0).unwrap().into(),
            InverseGaussian::from_mean_cv(1000.0, 0.7).unwrap().into(),
            Burr::new(2.0, 1.5, 900.0).unwrap().into(),
            Beta::new(2.0, 3.0, 5000.0).unwrap().into(),
            Kumaraswamy::new(2.0, 3.0, 5000.0).unwrap().into(),
            Kappa::new(1000.0, 400.0, -0.1, 0.5).unwrap().into(),
            Truncated::new(
                SeverityDist::try_from(Dist::from(ln)).unwrap(),
                100.0,
                4000.0,
            )
            .unwrap()
            .into(),
            Affine::new(SeverityDist::try_from(Dist::from(ln)).unwrap(), 2.0, 50.0)
                .unwrap()
                .into(),
            SizeOfLoss::new(&[0.0, 500.0, 2000.0], &[3.0, 1.0], &[600.0, 1200.0])
                .unwrap()
                .into(),
            Tweedie::new(1000.0, 2.0, 1.5).unwrap().into(),
            Gpd::new(0.2, 300.0).unwrap().into(),
            Mixture::new(vec![
                (0.5, Box::new(ln) as Box<dyn Severity + Send + Sync>),
                (0.5, Box::new(Gamma::new(2.0, 500.0).unwrap())),
            ])
            .unwrap()
            .into(),
            Sampled::new(vec![1.0, 2.0, 3.0, 10.0]).unwrap().into(),
            Custom::new(
                "exponential",
                Arc::new(|x: f64| Ok((1.0 - (-x / 500.0).exp()).max(0.0))),
                None,
                false,
            )
            .unwrap()
            .into(),
        ]
    }

    #[test]
    fn dispatch_matches_the_family() {
        let ln = Lognormal::from_mean_cv(1000.0, 0.8).unwrap();
        let d = Dist::from(ln);
        assert_eq!(d.family(), "lognormal");
        assert_eq!(d.mean(), ln.mean());
        assert_eq!(d.variance(), ln.variance());
        assert_eq!(d.cdf(700.0), ln.cdf(700.0));
        assert_eq!(d.quantile(0.9).unwrap(), ln.quantile(0.9).unwrap());
        let s = d.as_severity().unwrap();
        assert_eq!(s.lev(1500.0), ln.lev(1500.0));
        assert_eq!(s.layer(500.0, 1000.0), ln.layer(500.0, 1000.0));
        let (mut a, mut b) = (StreamRng::new(1, 2), StreamRng::new(1, 2));
        assert_eq!(d.sample(&mut a, 5), ln.sample(&mut b, 5));
    }

    #[test]
    fn every_variant_is_a_distribution_and_severities_have_layers() {
        for d in all() {
            assert!(d.mean().is_finite(), "{}", d.family());
            assert_eq!(d.is_parallel_safe(), d.family() != "custom");
            let q = d.quantile(0.5).unwrap();
            assert!(d.cdf(q) >= 0.5 - 1e-9, "{}", d.family());
            match d.as_severity() {
                Some(s) => {
                    let m = s.lev(f64::INFINITY);
                    assert!((m / d.mean() - 1.0).abs() < 1e-6, "{}", d.family());
                }
                None => assert_eq!(d.family(), "sampled"),
            }
            // Clones share a mixture rather than copying it.
            let c = d.clone();
            assert_eq!(c.mean(), d.mean());
        }
    }

    #[test]
    fn severity_dist_matches_as_severity_and_rejects_sampled() {
        for d in all() {
            let family = d.family();
            match SeverityDist::try_from(d.clone()) {
                Ok(s) => {
                    let r = d.as_severity().unwrap();
                    assert_eq!(s.lev(700.0), r.lev(700.0), "{family}");
                    assert_eq!(s.stop_loss(700.0), r.stop_loss(700.0), "{family}");
                    assert_eq!(s.layer(500.0, 200.0), r.layer(500.0, 200.0), "{family}");
                    assert_eq!(
                        s.layer_second_moment(500.0, 200.0),
                        r.layer_second_moment(500.0, 200.0),
                        "{family}"
                    );
                    assert_eq!(s.mean(), d.mean(), "{family}");
                    assert_eq!(s.dist().family(), family);
                    // The moments and the tail value at risk are the
                    // family's own through the trait, bit for bit.
                    assert_eq!(s.third_moment(), r.third_moment(), "{family}");
                    assert_eq!(s.fourth_moment(), r.fourth_moment(), "{family}");
                    assert_eq!(
                        s.layer_third_moment(500.0, 200.0).to_bits(),
                        r.layer_third_moment(500.0, 200.0).to_bits(),
                        "{family}"
                    );
                    assert_eq!(s.tvar(0.9), r.tvar(0.9), "{family}");
                }
                Err(back) => {
                    assert_eq!(family, "sampled");
                    assert_eq!(back.family(), "sampled");
                }
            }
        }
    }

    #[test]
    fn a_kappa_is_a_severity_where_its_lower_end_is_finite() {
        // From 732, and the Gumbel distribution on the whole line.
        let bounded = Dist::from(Kappa::new(1000.0, 400.0, -0.1, 0.5).unwrap());
        let whole = Dist::from(Kappa::new(1000.0, 400.0, 0.0, 0.0).unwrap());
        assert_eq!((bounded.family(), whole.family()), ("kappa", "kappa"));
        assert!(bounded.as_severity().is_some() && whole.as_severity().is_none());
        assert!(SeverityDist::try_from(bounded).is_ok());
        let back = SeverityDist::try_from(whole.clone()).unwrap_err();
        assert_eq!(back.family(), "kappa");
        // Both are distributions.
        assert!(whole.mean().is_finite() && whole.lower_bound() == f64::NEG_INFINITY);
        assert_eq!(whole.cdf(1000.0), (-1.0f64).exp());
    }
}

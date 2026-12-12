//! Risk mathematics: the hub every domain reads and writes.
//!
//! Holds the [`Distribution`] and [`Severity`] traits, the parametric [`Lognormal`], the
//! sampled representation [`Sampled`], the shared [`risk`] measures,
//! [`Distortion`] risk measures and their allocation, [`copula`]s, extreme
//! value tails ([`evt`]) and [`PredictiveDistribution`], the joint result
//! every model returns. The
//! discretized representation follows `docs/design/distributions.md`.
//!
//! With the `arrow` feature, [`PredictiveDistribution`] reads and writes
//! Arrow IPC files; the format is described in `ipc`.

pub mod affine;
pub mod beta;
pub mod burr;
pub mod capital;
pub mod chf;
pub mod copula;
pub mod copula_serial;
pub mod correlation;
pub mod count_families;
pub mod count_serial;
pub mod counting;
pub mod custom;
pub mod discrete;
pub mod dist;
pub mod distortion;
pub mod distribution;
pub mod evt;
pub mod exponential;
pub mod gamma;
pub mod grid;
pub mod grouped_fit;
pub mod inverse_gamma;
pub mod inverse_gaussian;
#[cfg(feature = "arrow")]
pub mod ipc;
pub mod kappa;
pub mod kumaraswamy;
pub mod large_losses;
pub mod levy;
pub mod local_pareto;
pub mod loglogistic;
pub mod lognormal;
pub mod mixture;
pub mod multivariate;
pub mod normal;
pub mod ogive;
pub mod pareto;
pub mod piecewise_pareto;
pub mod policy_limits;
pub mod portfolio;
pub mod predictive;
pub mod predictive_json;
pub mod provenance;
mod provenance_json;
pub mod rearrangement;
pub mod risk;
pub mod rvine;
pub mod sampled;
pub mod serial;
pub mod severity;
pub mod severity_fit;
mod shape;
pub mod size_of_loss;
pub mod stable;
pub mod statistics;
pub mod target_fit;
pub mod truncated;
pub mod tweedie;
pub mod vine;
pub mod vine_fit;
pub mod weibull;
pub mod weighted;

/// Sobol points and the multivariate normal distribution function, from
/// `prospicio-math`.
pub use prospicio_math::{mvn, qmc};

pub use affine::Affine;
pub use beta::Beta;
pub use burr::Burr;
pub use copula::{
    Archimedean, ArchimedeanCopula, Copula, GaussianCopula, NestedArchimedeanCopula, NestedNode,
    StudentTCopula,
};
pub use counting::{Binomial, Counting, NegativeBinomial, PanjerClass, Poisson};
pub use custom::Custom;
pub use discrete::{Discrete, TailRow};
pub use dist::{Dist, SeverityDist};
pub use distortion::{Distortion, DistortionKind, Family};
pub use distribution::Distribution;
pub use exponential::Exponential;
pub use gamma::Gamma;
pub use grid::{Discretization, DiscretizationReport, Grid};
pub use inverse_gamma::InverseGamma;
pub use inverse_gaussian::InverseGaussian;
pub use kappa::Kappa;
pub use kumaraswamy::Kumaraswamy;
pub use large_losses::{FitStatistics, LargeLosses};
pub use local_pareto::{
    LocalParetoApproximation, LocalParetoConversion, LogAffinePareto, local_pareto_to_piecewise,
};
pub use loglogistic::Loglogistic;
pub use lognormal::Lognormal;
pub use mixture::Mixture;
pub use multivariate::{GaussianJoint, MultivariateLognormal, MultivariateNormal};
pub use normal::Normal;
pub use ogive::Ogive;
pub use pareto::Pareto;
pub use piecewise_pareto::{PiecewisePareto, Truncation};
pub use policy_limits::PolicyLimits;
pub use predictive::{ComponentKey, KeyValue, PredictiveDistribution};
pub use provenance::{InputHasher, Provenance};
pub use sampled::{Empirical, Sampled};
pub use severity::Severity;
pub use size_of_loss::SizeOfLoss;
pub use stable::{Stable, StableParameterization};
pub use truncated::Truncated;
pub use tweedie::Tweedie;
pub use weibull::Weibull;

/// Version of this crate as compiled into the running program.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

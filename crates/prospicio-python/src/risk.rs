//! `prospicio.risk`: distortion risk measures, allocation, copulas and
//! Iman-Conover, over `prospicio_prob`.

use numpy::PyArray2;
use prospicio_core::StreamRng;
use prospicio_prob::capital::{Allocation, AllocationMethod, LevelAllocation, LevelMeasure};
use prospicio_prob::copula::{self, Copula};
use prospicio_prob::correlation::nearest_correlation_with;
use prospicio_prob::evt::{Gpd, PotTail};
use prospicio_prob::mvn::{MvnEstimate, MvnSettings, mvn_probability};
use prospicio_prob::qmc::{Scramble, Sobol};
use prospicio_prob::rearrangement::Start;
use prospicio_prob::statistics::{QuantileMethod, StatisticsGrid, TvarMethod};
use prospicio_prob::{
    Archimedean, ArchimedeanCopula, Distortion, Empirical, Family, GaussianCopula, Provenance,
    Sampled, StudentTCopula,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::distributions::{
    KeyArg, PyGrid, PyPredictiveDistribution, PySampled, extract_severity, key_from_py, key_to_py,
};
use crate::to_py;

/// A distortion risk measure: ``rho(X) = integral of g(S(x)) dx`` for a
/// concave distortion ``g`` of the survival function.
///
/// Make one with ``Distortion.tvar``, ``Distortion.wang``,
/// ``Distortion.proportional_hazard``, ``Distortion.dual_power``,
/// ``Distortion.exponential``, ``Distortion.tsallis``, ``Distortion.ccoc`` (constant cost of
/// capital), ``Distortion.bitvar``, ``Distortion.weighted_tvar``,
/// ``Distortion.capped_linear``, ``Distortion.capped_log_linear``,
/// ``Distortion.lep``, ``Distortion.linear_yield``, ``Distortion.beta``,
/// ``Distortion.mixture``, ``Distortion.minimum`` or ``Distortion.convex``.
/// Every one is concave, so every measure is coherent. ``calibrate``
/// solves for the parameter that gives a target price.
///
/// Examples
/// --------
/// >>> from prospicio.distributions import Sampled
/// >>> from prospicio.risk import Distortion
/// >>> x = Sampled([1.0, 2.0, 3.0, 4.0])
/// >>> Distortion.tvar(0.5).measure(x)
/// 3.5
/// >>> Distortion.tvar(0.5).weights(4)
/// [0.0, 0.0, 0.5, 0.5]
#[pyclass(name = "Distortion", module = "prospicio.risk", frozen)]
pub(crate) struct PyDistortion {
    pub(crate) inner: Distortion,
}

#[pymethods]
impl PyDistortion {
    /// Tail value at risk at level ``p``: ``g(s) = min(s / (1 - p), 1)``.
    ///
    /// Parameters
    /// ----------
    /// p : float
    ///     In ``[0, 1]``.
    ///
    /// Returns
    /// -------
    /// Distortion
    #[staticmethod]
    fn tvar(p: f64) -> PyResult<Self> {
        Ok(Self {
            inner: Distortion::tvar(p).map_err(to_py)?,
        })
    }

    /// Wang transform: ``g(s) = Phi(Phi^-1(s) + lambda)``.
    ///
    /// Parameters
    /// ----------
    /// lam : float
    ///     Market price of risk, ``>= 0``.
    ///
    /// Returns
    /// -------
    /// Distortion
    #[staticmethod]
    fn wang(lam: f64) -> PyResult<Self> {
        Ok(Self {
            inner: Distortion::wang(lam).map_err(to_py)?,
        })
    }

    /// Proportional hazard transform: ``g(s) = s**rho``.
    ///
    /// Parameters
    /// ----------
    /// rho : float
    ///     In ``(0, 1]``.
    ///
    /// Returns
    /// -------
    /// Distortion
    #[staticmethod]
    fn proportional_hazard(rho: f64) -> PyResult<Self> {
        Ok(Self {
            inner: Distortion::proportional_hazard(rho).map_err(to_py)?,
        })
    }

    /// Dual power transform: ``g(s) = 1 - (1 - s)**beta``.
    ///
    /// Parameters
    /// ----------
    /// beta : float
    ///     ``>= 1``.
    ///
    /// Returns
    /// -------
    /// Distortion
    #[staticmethod]
    fn dual_power(beta: f64) -> PyResult<Self> {
        Ok(Self {
            inner: Distortion::dual_power(beta).map_err(to_py)?,
        })
    }

    /// Exponential spectral measure: ``g(s) = (1 - exp(-k s)) / (1 - exp(-k))``,
    /// risk aversion that grows exponentially towards the worst outcomes.
    ///
    /// Parameters
    /// ----------
    /// k : float
    ///     Risk aversion, positive; the mean as ``k -> 0``.
    ///
    /// Returns
    /// -------
    /// Distortion
    #[staticmethod]
    fn exponential(k: f64) -> PyResult<Self> {
        Ok(Self {
            inner: Distortion::exponential(k).map_err(to_py)?,
        })
    }

    /// Tsallis distortion of order ``alpha``, the Beta(alpha, 1) mixture of
    /// TVaRs: ``g(s) = (alpha s - s**alpha) / (alpha - 1)``, and
    /// ``s (1 - log s)`` at ``alpha = 1``. Its price is the mean plus the
    /// cumulative residual Tsallis entropy of order ``alpha``; ``alpha = 2``
    /// is ``dual_power(2)`` and the Gini index is ``1 / (alpha + 1)``.
    ///
    /// Parameters
    /// ----------
    /// alpha : float
    ///     Positive; the mean as ``alpha -> inf``, the maximum as ``alpha -> 0``.
    ///
    /// Returns
    /// -------
    /// Distortion
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.risk import Distortion
    /// >>> round(Distortion.tsallis(2.0).g(0.3), 12), Distortion.tsallis(3.0).gini
    /// (0.51, 0.25)
    #[staticmethod]
    fn tsallis(alpha: f64) -> PyResult<Self> {
        Ok(Self {
            inner: Distortion::tsallis(alpha).map_err(to_py)?,
        })
    }

    /// The member of a one-parameter family with Gini index ``gini``.
    ///
    /// Parameters
    /// ----------
    /// family : str
    ///     ``"ccoc"``, ``"ph"``, ``"wang"``, ``"tsallis"``, ``"dual"``,
    ///     ``"tvar"`` or ``"exp"``.
    /// gini : float
    ///     In ``(0, 1)``: 0 is the mean and 1 the maximum.
    ///
    /// Returns
    /// -------
    /// Distortion
    ///     The members of the families with one index price a uniform loss
    ///     alike, at ``(1 + gini) / 2``.
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.risk import Distortion
    /// >>> Distortion.from_gini("tsallis", 0.25)
    /// Distortion.tsallis(3.0)
    /// >>> round(Distortion.from_gini("ph", 0.25).parameter, 12)
    /// 0.6
    #[staticmethod]
    fn from_gini(family: &str, gini: f64) -> PyResult<Self> {
        Ok(Self {
            inner: Distortion::from_gini(family_from(family, 0.0)?, gini).map_err(to_py)?,
        })
    }

    /// Constant cost of capital ``r``: ``g(s) = min(1, d + (1 - d) s)`` for
    /// ``s > 0``, ``d = r / (1 + r)``. The price is ``(E[X] + r max X) / (1 + r)``.
    ///
    /// Parameters
    /// ----------
    /// r : float
    ///     Return on capital, ``>= 0``.
    ///
    /// Returns
    /// -------
    /// Distortion
    #[staticmethod]
    fn ccoc(r: f64) -> PyResult<Self> {
        Ok(Self {
            inner: Distortion::ccoc(r).map_err(to_py)?,
        })
    }

    /// Weight ``1 - w`` on ``TVaR(p0)`` and ``w`` on ``TVaR(p1)``.
    ///
    /// Parameters
    /// ----------
    /// p0, p1 : float
    ///     Levels with ``0 <= p0 <= p1 <= 1``.
    /// w : float
    ///     Weight on ``TVaR(p1)``, in ``[0, 1]``.
    ///
    /// Returns
    /// -------
    /// Distortion
    #[staticmethod]
    fn bitvar(p0: f64, p1: f64, w: f64) -> PyResult<Self> {
        Ok(Self {
            inner: Distortion::bitvar(p0, p1, w).map_err(to_py)?,
        })
    }

    /// A weighted average of TVaRs.
    ///
    /// Parameters
    /// ----------
    /// ps : list of float
    ///     Strictly ascending levels in ``[0, 1]``.
    /// wts : list of float
    ///     Non-negative weights summing to 1.
    ///
    /// Returns
    /// -------
    /// Distortion
    #[staticmethod]
    fn weighted_tvar(ps: Vec<f64>, wts: Vec<f64>) -> PyResult<Self> {
        Ok(Self {
            inner: Distortion::weighted_tvar(ps, wts).map_err(to_py)?,
        })
    }

    /// Capped linear: ``g(s) = min(1, r0 + slope s)`` for ``s > 0``.
    ///
    /// Parameters
    /// ----------
    /// r0 : float
    ///     Mass on the largest outcome, in ``[0, 1)``.
    /// slope : float
    ///     With ``r0 + slope >= 1``.
    ///
    /// Returns
    /// -------
    /// Distortion
    #[staticmethod]
    fn capped_linear(r0: f64, slope: f64) -> PyResult<Self> {
        Ok(Self {
            inner: Distortion::capped_linear(r0, slope).map_err(to_py)?,
        })
    }

    /// Capped log-linear: ``g(s) = min(1, exp(r0) s**b)``.
    ///
    /// Parameters
    /// ----------
    /// r0 : float
    ///     ``>= 0``.
    /// b : float
    ///     In ``(0, 1]``.
    ///
    /// Returns
    /// -------
    /// Distortion
    #[staticmethod]
    fn capped_log_linear(r0: f64, b: f64) -> PyResult<Self> {
        Ok(Self {
            inner: Distortion::capped_log_linear(r0, b).map_err(to_py)?,
        })
    }

    /// Leverage-equivalent pricing:
    /// ``g(s) = min(1, d + (1 - d) s + (delta - d) sqrt(s (1 - s)))`` with
    /// ``d = r0 / (1 + r0)`` and ``delta = r / (1 + r)``.
    ///
    /// Parameters
    /// ----------
    /// r0 : float
    ///     Minimum rate on line, ``>= 0``.
    /// r : float
    ///     Target return, ``>= r0``.
    ///
    /// Returns
    /// -------
    /// Distortion
    #[staticmethod]
    fn lep(r0: f64, r: f64) -> PyResult<Self> {
        Ok(Self {
            inner: Distortion::lep(r0, r).map_err(to_py)?,
        })
    }

    /// Linear yield: ``g(s) = (r0 + (1 + r) s) / (1 + r0 + r s)``.
    ///
    /// Parameters
    /// ----------
    /// r0, r : float
    ///     Both ``>= 0``.
    ///
    /// Returns
    /// -------
    /// Distortion
    #[staticmethod]
    fn linear_yield(r0: f64, r: f64) -> PyResult<Self> {
        Ok(Self {
            inner: Distortion::linear_yield(r0, r).map_err(to_py)?,
        })
    }

    /// The Beta(a, b) distribution function, concave for ``a <= 1 <= b``.
    ///
    /// Parameters
    /// ----------
    /// a : float
    ///     In ``(0, 1]``.
    /// b : float
    ///     ``>= 1``.
    ///
    /// Returns
    /// -------
    /// Distortion
    #[staticmethod]
    fn beta(a: f64, b: f64) -> PyResult<Self> {
        Ok(Self {
            inner: Distortion::beta(a, b).map_err(to_py)?,
        })
    }

    /// A weighted average of distortions.
    ///
    /// Parameters
    /// ----------
    /// distortions : list of Distortion
    /// weights : list of float
    ///     Non-negative, summing to 1.
    ///
    /// Returns
    /// -------
    /// Distortion
    #[staticmethod]
    fn mixture(distortions: Vec<PyRef<'_, PyDistortion>>, weights: Vec<f64>) -> PyResult<Self> {
        if distortions.len() != weights.len() {
            return Err(PyValueError::new_err("give one weight per distortion"));
        }
        let parts = weights
            .into_iter()
            .zip(distortions.iter().map(|d| d.inner.clone()))
            .collect();
        Ok(Self {
            inner: Distortion::mixture(parts).map_err(to_py)?,
        })
    }

    /// The pointwise minimum of distortions.
    ///
    /// Parameters
    /// ----------
    /// distortions : list of Distortion
    ///
    /// Returns
    /// -------
    /// Distortion
    #[staticmethod]
    fn minimum(distortions: Vec<PyRef<'_, PyDistortion>>) -> PyResult<Self> {
        let parts = distortions.iter().map(|d| d.inner.clone()).collect();
        Ok(Self {
            inner: Distortion::minimum(parts).map_err(to_py)?,
        })
    }

    /// The smallest concave distortion above the points ``(s, g)``, for
    /// example layers' exceedance probabilities and their prices per unit
    /// of limit (a cat bond's expected loss and spread).
    ///
    /// Parameters
    /// ----------
    /// points : list of (float, float)
    ///     In the unit square, with ``g >= s``.
    ///
    /// Returns
    /// -------
    /// Distortion
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.risk import Distortion
    /// >>> Distortion.convex([(0.1, 0.3), (0.5, 0.55)]).g(0.05)
    /// 0.15
    #[staticmethod]
    fn convex(points: Vec<(f64, f64)>) -> PyResult<Self> {
        Ok(Self {
            inner: Distortion::convex(&points).map_err(to_py)?,
        })
    }

    /// The smallest ``s`` with ``g(s) >= y``.
    ///
    /// Parameters
    /// ----------
    /// y : float
    ///
    /// Returns
    /// -------
    /// float
    fn g_inv(&self, y: f64) -> f64 {
        self.inner.g_inv(y)
    }

    /// The dual distortion ``1 - g(1 - s)``, which gives the bid.
    ///
    /// Parameters
    /// ----------
    /// s : float
    ///
    /// Returns
    /// -------
    /// float
    fn g_dual(&self, s: f64) -> f64 {
        self.inner.g_dual(s)
    }

    /// The Gini index ``2 * integral of g - 1``: 0 for the mean and 1 for the
    /// maximum, and the level of the TVaR that prices a uniform loss as this
    /// distortion does (``aggregate``'s ``gini``).
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.risk import Distortion
    /// >>> Distortion.tvar(0.9).gini, round(Distortion.proportional_hazard(0.5).gini, 12)
    /// (0.9, 0.333333333333)
    #[getter]
    fn gini(&self) -> f64 {
        self.inner.gini()
    }

    /// The probability mass on the largest outcome, ``g(0+)``.
    #[getter]
    fn mass(&self) -> f64 {
        self.inner.mass()
    }

    /// The distortion ``g(s)`` of a survival probability ``s``.
    ///
    /// Parameters
    /// ----------
    /// s : float
    ///
    /// Returns
    /// -------
    /// float
    fn g(&self, s: f64) -> f64 {
        self.inner.g(s)
    }

    /// Weights for ``n`` equally likely values sorted ascending.
    ///
    /// Parameters
    /// ----------
    /// n : int
    ///
    /// Returns
    /// -------
    /// list of float
    ///     Non-negative, summing to 1.
    fn weights(&self, n: usize) -> Vec<f64> {
        self.inner.weights(n)
    }

    /// The risk measure of a distribution.
    ///
    /// Parameters
    /// ----------
    /// dist : Sampled, Grid or PredictiveDistribution
    ///     A predictive distribution is measured on its total.
    ///
    /// Returns
    /// -------
    /// float
    fn measure(&self, dist: &Bound<'_, PyAny>) -> PyResult<f64> {
        if let Ok(s) = dist.extract::<PyRef<'_, PySampled>>() {
            return Ok(s.inner.distortion(&self.inner));
        }
        if let Ok(g) = dist.extract::<PyRef<'_, PyGrid>>() {
            return Ok(g.inner.distortion(&self.inner));
        }
        if let Ok(p) = dist.extract::<PyRef<'_, PyPredictiveDistribution>>() {
            return Ok(p.inner.distortion(&self.inner));
        }
        Err(PyTypeError::new_err(
            "expected a Sampled, Grid or PredictiveDistribution",
        ))
    }

    /// The family, as its constructor is named, for example
    /// ``"proportional_hazard"`` or ``"capped_linear"``.
    #[getter]
    fn family(&self) -> &'static str {
        self.inner.family()
    }

    /// The scalar parameters by name, as the constructor takes them, for
    /// example ``{"rho": 0.7}``; empty for weighted TVaR, mixtures, minimums
    /// and convex envelopes, whose inputs are lists.
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.risk import Distortion
    /// >>> d = Distortion.proportional_hazard(0.7)
    /// >>> d.family, d.parameters
    /// ('proportional_hazard', {'rho': 0.7})
    #[getter]
    fn parameters(&self) -> std::collections::BTreeMap<&'static str, f64> {
        self.inner.parameters().into_iter().collect()
    }

    /// The parameter of a family with one, such as the proportional
    /// hazard's ``rho``; None for a family with several or none.
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.risk import Distortion
    /// >>> Distortion.wang(0.3).parameter, Distortion.lep(0.05, 0.1).parameter
    /// (0.3, None)
    #[getter]
    fn parameter(&self) -> Option<f64> {
        self.inner.parameter()
    }

    fn __repr__(&self) -> String {
        repr(&self.inner)
    }
}

fn repr(d: &Distortion) -> String {
    match d {
        Distortion::Tvar(p) => format!("Distortion.tvar({p:?})"),
        Distortion::Wang(l) => format!("Distortion.wang({l:?})"),
        Distortion::ProportionalHazard(r) => format!("Distortion.proportional_hazard({r:?})"),
        Distortion::DualPower(b) => format!("Distortion.dual_power({b:?})"),
        Distortion::Exponential(k) => format!("Distortion.exponential({k:?})"),
        Distortion::Ccoc(r) => format!("Distortion.ccoc({r:?})"),
        Distortion::Tsallis(a) => format!("Distortion.tsallis({a:?})"),
        Distortion::BiTvar { p0, p1, w } => format!("Distortion.bitvar({p0:?}, {p1:?}, {w:?})"),
        Distortion::WeightedTvar { ps, wts } => {
            format!("Distortion.weighted_tvar({ps:?}, {wts:?})")
        }
        Distortion::CappedLinear { r0, slope } => {
            format!("Distortion.capped_linear({r0:?}, {slope:?})")
        }
        Distortion::CappedLogLinear { r0, b } => {
            format!("Distortion.capped_log_linear({r0:?}, {b:?})")
        }
        Distortion::Lep { r0, r } => format!("Distortion.lep({r0:?}, {r:?})"),
        Distortion::LinearYield { r0, r } => format!("Distortion.linear_yield({r0:?}, {r:?})"),
        Distortion::Beta { a, b } => format!("Distortion.beta({a:?}, {b:?})"),
        Distortion::Mixture(parts) => {
            let ds: Vec<String> = parts.iter().map(|(_, d)| repr(d)).collect();
            let ws: Vec<f64> = parts.iter().map(|(w, _)| *w).collect();
            format!("Distortion.mixture([{}], {ws:?})", ds.join(", "))
        }
        Distortion::Minimum(parts) => {
            let ds: Vec<String> = parts.iter().map(repr).collect();
            format!("Distortion.minimum([{}])", ds.join(", "))
        }
        Distortion::Convex(knots) => format!("Distortion.convex({knots:?})"),
    }
}

/// The values, ascending, and their probabilities, of a Sampled, Grid or
/// PredictiveDistribution (its total), capped at ``assets`` when given.
pub(crate) fn discrete_of(
    dist: &Bound<'_, PyAny>,
    assets: Option<f64>,
) -> PyResult<(Vec<f64>, Vec<f64>)> {
    let (mut x, p): (Vec<f64>, Vec<f64>) = if let Ok(s) = dist.extract::<PyRef<'_, PySampled>>() {
        let v = s.inner.sorted().to_vec();
        let n = v.len() as f64;
        let p = vec![1.0 / n; v.len()];
        (v, p)
    } else if let Ok(g) = dist.extract::<PyRef<'_, PyGrid>>() {
        let v = (0..g.inner.len()).map(|j| g.inner.x(j)).collect();
        (v, g.inner.probs().to_vec())
    } else if let Ok(pd) = dist.extract::<PyRef<'_, PyPredictiveDistribution>>() {
        let total = pd.inner.total();
        let v = total.sorted().to_vec();
        let n = v.len() as f64;
        let p = vec![1.0 / n; v.len()];
        (v, p)
    } else {
        return Err(PyTypeError::new_err(
            "expected a Sampled, Grid or PredictiveDistribution",
        ));
    };
    if let Some(a) = assets {
        x.iter_mut().for_each(|v| *v = v.min(a));
    }
    Ok((x, p))
}

/// The member of a distortion family whose price of ``dist`` is ``premium``.
///
/// Parameters
/// ----------
/// family : str
///     ``"ccoc"``, ``"ph"``, ``"wang"``, ``"tsallis"``, ``"dual"``, ``"tvar"``,
///     ``"exp"``, ``"clin"``, ``"cll"``, ``"lep"`` or ``"ly"``.
/// dist : Sampled, Grid or PredictiveDistribution
///     A predictive distribution is priced on its total.
/// premium : float
///     The target price, strictly between the (capped) mean and maximum.
/// assets : float, optional
///     Price the loss capped at the assets, ``min(X, assets)``.
/// r0 : float, default 0.0
///     The fixed ``r0`` of the ``clin``, ``cll``, ``lep`` and ``ly`` families.
///
/// Returns
/// -------
/// Distortion
///
/// Examples
/// --------
/// >>> from prospicio.distributions import Sampled
/// >>> from prospicio.risk import calibrate
/// >>> x = Sampled([22, 28, 36, 40, 40, 40, 40, 55, 65, 100])
/// >>> premium = (46.6 + 0.15 * 100) / 1.15
/// >>> d = calibrate("proportional_hazard", x, premium)
/// >>> round(d.measure(x), 9) == round(premium, 9)
/// True
#[pyfunction]
#[pyo3(signature = (family, dist, premium, assets=None, r0=0.0))]
pub(crate) fn calibrate(
    family: &str,
    dist: &Bound<'_, PyAny>,
    premium: f64,
    assets: Option<f64>,
    r0: f64,
) -> PyResult<PyDistortion> {
    let family = family_from(family, r0)?;
    let (x, p) = discrete_of(dist, assets)?;
    Ok(PyDistortion {
        inner: prospicio_prob::distortion::calibrate(family, &x, &p, premium).map_err(to_py)?,
    })
}

/// Each family's member whose price of ``dist`` is ``premium``, as
/// ``aggregate``'s ``calibrate_distortions``.
///
/// Parameters
/// ----------
/// dist : Sampled, Grid or PredictiveDistribution
///     A predictive distribution is priced on its total.
/// premium : float
///     The target price, strictly between the (capped) mean and maximum.
/// assets : float, optional
///     Price the loss capped at the assets, ``min(X, assets)``.
/// extended : bool, default False
///     The extended set, with ``"tsallis"`` between ``"wang"`` and
///     ``"dual"`` (``aggregate``'s ``extended=True``); the default is CCoC,
///     PH, Wang, dual and TVaR.
/// families : list of str, optional
///     Families by name instead (not with ``extended``).
///
/// Returns
/// -------
/// dict of str to Distortion
///     By family name, in order.
///
/// Examples
/// --------
/// >>> from prospicio.distributions import Sampled
/// >>> from prospicio.risk import calibrate_distortions
/// >>> x = Sampled([22, 28, 36, 40, 40, 40, 40, 55, 65, 100])
/// >>> premium = (46.6 + 0.15 * 100) / 1.15
/// >>> ds = calibrate_distortions(x, premium, extended=True)
/// >>> list(ds)
/// ['ccoc', 'ph', 'wang', 'tsallis', 'dual', 'tvar']
/// >>> round(ds["tsallis"].parameter, 6)
/// 3.069093
#[pyfunction]
#[pyo3(signature = (dist, premium, assets=None, extended=false, families=None))]
pub(crate) fn calibrate_distortions<'py>(
    py: Python<'py>,
    dist: &Bound<'py, PyAny>,
    premium: f64,
    assets: Option<f64>,
    extended: bool,
    families: Option<Vec<String>>,
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    let set: Vec<Family> = match (families, extended) {
        (Some(_), true) => {
            return Err(PyValueError::new_err(
                "give families or extended=True, not both: extended is ccoc, ph, wang, tsallis, \
                 dual and tvar",
            ));
        }
        (Some(names), false) => names
            .iter()
            .map(|n| family_from(n, 0.0))
            .collect::<PyResult<_>>()?,
        (None, true) => Family::EXTENDED.to_vec(),
        (None, false) => Family::STANDARD.to_vec(),
    };
    let (x, p) = discrete_of(dist, assets)?;
    let out = pyo3::types::PyDict::new(py);
    for (f, d) in set
        .iter()
        .zip(prospicio_prob::distortion::calibrate_all(&set, &x, &p, premium).map_err(to_py)?)
    {
        out.set_item(f.name(), PyDistortion { inner: d })?;
    }
    Ok(out)
}

pub(crate) fn family_from(name: &str, r0: f64) -> PyResult<Family> {
    Family::from_name(name, r0).map_err(to_py)
}

/// Allocates a distortion risk measure of the total to the components.
///
/// Euler allocation by co-measure: simulations are ranked by their total
/// and each component gets the distortion-weighted sum of its own draws.
/// The contributions sum to ``distortion.measure(pd)``; for
/// ``Distortion.tvar(p)`` they are the CoTVaRs. Components must add up to
/// the portfolio being allocated.
///
/// Parameters
/// ----------
/// pd : PredictiveDistribution
/// distortion : Distortion
///
/// Returns
/// -------
/// list of float
///     One contribution per component, in ``pd.components()`` order.
///
/// Examples
/// --------
/// >>> from prospicio.distributions import PredictiveDistribution
/// >>> from prospicio.risk import Distortion, allocate
/// >>> pd = PredictiveDistribution(["lob"], [("motor",), ("property",)],
/// ...                             [[1.0, 2.0], [4.0, 1.0], [2.0, 5.0], [3.0, 6.0]])
/// >>> allocate(pd, Distortion.tvar(0.5))
/// [2.5, 5.5]
#[pyfunction]
pub(crate) fn allocate(
    py: Python<'_>,
    pd: PyRef<'_, PyPredictiveDistribution>,
    distortion: PyRef<'_, PyDistortion>,
) -> Vec<f64> {
    let (pd, d) = (&pd.inner, distortion.inner.clone());
    py.detach(|| pd.allocate(&d))
}

/// A quantile method from its numpy name: ``"inverted_cdf"``, ``"linear"`` or ``"kth_largest"``.
pub(crate) fn quantile_method(name: &str) -> PyResult<QuantileMethod> {
    QuantileMethod::from_name(name)
        .ok_or_else(|| crate::unknown_name("quantile method", name, QuantileMethod::NAMES))
}

/// A TVaR method by name: ``"exact"``, ``"linear"`` or ``"whole_years"``.
pub(crate) fn tvar_method(name: &str) -> PyResult<TvarMethod> {
    TvarMethod::from_name(name)
        .ok_or_else(|| crate::unknown_name("TVaR method", name, TvarMethod::NAMES))
}

/// `grid` with the levels of its excesses over the mean, each left as it is
/// (none) when not given.
pub(crate) fn excess_levels(
    mut grid: StatisticsGrid,
    var_excess_levels: Option<Vec<f64>>,
    tvar_excess_levels: Option<Vec<f64>>,
) -> PyResult<StatisticsGrid> {
    if let Some(levels) = var_excess_levels {
        grid = grid.var_excess_levels(levels).map_err(to_py)?;
    }
    if let Some(levels) = tvar_excess_levels {
        grid = grid.tvar_excess_levels(levels).map_err(to_py)?;
    }
    Ok(grid)
}

/// A results table's statistics in one call, under stated conventions.
///
/// Every table has ``"Mean"``, ``"SD"`` (population, dividing by ``n``),
/// ``"CoV"`` (``sd / mean``; 0 when both are 0, NaN when only the mean is),
/// ``"Min"``, ``"Max"`` and ``"Variance"``, then ``"Percentile <q>"`` for
/// each percentile, ``"TVaR <q>"`` for each TVaR level and ``"Mean + <k>
/// SD"``, ``"Mean - <k> SD"`` for each multiple, with levels in percent as
/// given, so the names are stable keys to join on.
///
/// The excess of a percentile or of a TVaR over the mean (the 99.5th
/// percentile less the expected loss, say) is a cell too:
/// ``"Percentile <q> - Mean"`` for each of ``var_excess_levels``, after the
/// percentiles, and ``"TVaR <q> - Mean"`` for each of
/// ``tvar_excess_levels``, after the TVaRs, read under ``quantile`` and
/// ``tvar`` as ``Sampled.var_excess`` and ``Sampled.tvar_excess`` read
/// them.
///
/// Parameters
/// ----------
/// dist : Sampled, PredictiveDistribution or list of float
///     A predictive distribution gives one row per component.
/// percentiles : list of float
///     In percent, in ``[0, 100]``.
/// tvar_levels : list of float, optional
///     In percent; by default 99, 99.5, 99.6, 99.8, 99.9 and 99.99.
/// sd_multiples : list of float, optional
///     By default 1, 2 and 3.
/// var_excess_levels : list of float, optional
///     The levels, in percent, of the percentiles reported less the mean;
///     none by default. They need not be among ``percentiles``.
/// tvar_excess_levels : list of float, optional
///     The levels, in percent, of the TVaRs reported less the mean; none
///     by default. They need not be among ``tvar_levels``.
/// quantile : str
///     ``"inverted_cdf"`` (the default, ``Sampled.var``'s), ``"linear"``
///     (numpy's default, R ``type = 7``) or ``"kth_largest"`` (the ``k``-th
///     largest draw, ``k = max(1, floor((1 - p) n))``).
/// tvar : str
///     ``"exact"`` (the default, ``Sampled.tvar``'s, mass ``1/n`` per draw),
///     ``"linear"`` (the mean of the linear quantile function over
///     ``[p, 1]``) or ``"whole_years"`` (the mean of the ``k`` largest
///     draws).
///
/// Returns
/// -------
/// dict
///     For a ``Sampled`` or a list, ``{name: value}``. For a
///     ``PredictiveDistribution``, columns: one list per dimension holding
///     each component's key, then one list per statistic, ready for
///     ``pandas.DataFrame``.
///
/// Raises
/// ------
/// ValueError
///     If a level is outside ``[0, 100]`` or a method name is unknown.
///
/// Examples
/// --------
/// >>> from prospicio.risk import statistics
/// >>> st = statistics([1.0, 2.0, 3.0, 4.0], [50], tvar_levels=[50],
/// ...                 quantile="linear", tvar="linear")
/// >>> st["Percentile 50"], st["TVaR 50"]
/// (2.5, 3.25)
/// >>> st = statistics([1.0, 2.0, 3.0, 10.0], [75], tvar_levels=[50],
/// ...                 var_excess_levels=[75], tvar_excess_levels=[50])
/// >>> st["Mean"], st["Percentile 75 - Mean"], st["TVaR 50 - Mean"]
/// (4.0, -1.0, 2.5)
#[pyfunction]
#[pyo3(signature = (dist, percentiles, *, tvar_levels = None, sd_multiples = None, var_excess_levels = None, tvar_excess_levels = None, quantile = "inverted_cdf", tvar = "exact"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn statistics<'py>(
    py: Python<'py>,
    dist: &Bound<'py, PyAny>,
    percentiles: Vec<f64>,
    tvar_levels: Option<Vec<f64>>,
    sd_multiples: Option<Vec<f64>>,
    var_excess_levels: Option<Vec<f64>>,
    tvar_excess_levels: Option<Vec<f64>>,
    quantile: &str,
    tvar: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let mut grid = StatisticsGrid::new(percentiles)
        .map_err(to_py)?
        .quantile_method(quantile_method(quantile)?)
        .tvar_method(tvar_method(tvar)?);
    if let Some(levels) = tvar_levels {
        grid = grid.tvar_levels(levels).map_err(to_py)?;
    }
    if let Some(k) = sd_multiples {
        grid = grid.sd_multiples(k).map_err(to_py)?;
    }
    grid = excess_levels(grid, var_excess_levels, tvar_excess_levels)?;
    let out = PyDict::new(py);
    if let Ok(pd) = dist.extract::<PyRef<'_, PyPredictiveDistribution>>() {
        let inner = &pd.inner;
        let rows = py.detach(|| grid.components(inner));
        for (d, dim) in pd.inner.dims().iter().enumerate() {
            let keys: Vec<Bound<'py, PyAny>> = rows
                .iter()
                .map(|(key, _)| key_to_py(py, key).and_then(|t| t.get_item(d)))
                .collect::<PyResult<_>>()?;
            out.set_item(dim, keys)?;
        }
        for (j, name) in grid.names().iter().enumerate() {
            let column: Vec<f64> = rows.iter().map(|(_, st)| st.values[j]).collect();
            out.set_item(name, column)?;
        }
        return Ok(out);
    }
    let sampled = Sampled::new(draws_of(dist)?).map_err(to_py)?;
    let st = py.detach(|| grid.of(&sampled));
    for (name, value) in st.names.iter().zip(&st.values) {
        out.set_item(name, value)?;
    }
    Ok(out)
}

/// Each item read at a driver's mean, percentiles and TVaRs: the item's
/// value on the simulation the driver's statistic selects, as a results
/// table reports a commission or a margin "at" each percentile of the loss
/// ratio.
///
/// With ``o`` the driver's stable ascending order (ties keep simulation
/// order) and ``h = q (n - 1)`` for a level ``q`` in percent over 100,
/// ``"Mean"`` is the item on the first ``o[i]`` whose driver is at or above
/// the driver's mean, ``"Percentile <q>"`` the item on ``o[i]`` with ``i``
/// from ``h`` by ``rule``, and ``"TVaR <q>"`` the item's mean over
/// ``o[ceil(h):]`` whatever the rule. ``"Percentile <q> - Mean"`` and
/// ``"TVaR <q> - Mean"`` (``var_excess_levels`` and ``tvar_excess_levels``)
/// are those readings less this table's ``"Mean"``, the item at the
/// driver's mean and not the item's own mean.
///
/// Parameters
/// ----------
/// items : PredictiveDistribution or dict of str to list of float
///     A predictive distribution reads every component.
/// driver : list of float, tuple or None
///     The driver's draws; for a predictive distribution also a
///     component's key (a tuple), or ``None`` for its total.
/// percentiles : list of float
///     In percent, in ``[0, 100]``.
/// tvar_levels : list of float, optional
///     In percent; by default 99, 99.5, 99.6, 99.8, 99.9 and 99.99.
/// var_excess_levels, tvar_excess_levels : list of float, optional
///     The levels, in percent, of the percentiles and of the TVaRs
///     reported less the table's mean; none by default.
/// rule : str
///     ``"round_half_even"`` (the default: halves to the even index, as
///     Python's and numpy's ``round``), ``"floor"`` or ``"ceil"``.
///
/// Returns
/// -------
/// dict
///     For a dict of items, ``{item: {name: value}}``. For a
///     ``PredictiveDistribution``, columns: one list per dimension holding
///     each component's key, then one list per statistic.
///
/// Raises
/// ------
/// ValueError
///     If the lengths differ, a value is not finite, a level is outside
///     ``[0, 100]`` or the rule is unknown.
///
/// Examples
/// --------
/// >>> from prospicio.risk import co_statistics
/// >>> ulr = [0.6, 0.9, 0.5, 0.7, 0.8]
/// >>> co = co_statistics({"margin": [0.3, 0.0, 0.4, 0.2, 0.1]}, ulr, [62.5],
/// ...                    tvar_levels=[62.5])
/// >>> co["margin"]["Percentile 62.5"], round(co["margin"]["TVaR 62.5"], 12)
/// (0.2, 0.05)
/// >>> co = co_statistics({"margin": [0.3, 0.0, 0.4, 0.2, 0.1]}, ulr, [],
/// ...                    tvar_levels=[], var_excess_levels=[100])
/// >>> co["margin"]
/// {'Mean': 0.2, 'Percentile 100 - Mean': -0.2}
#[pyfunction]
#[pyo3(signature = (items, driver, percentiles, *, tvar_levels = None, var_excess_levels = None, tvar_excess_levels = None, rule = "round_half_even"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn co_statistics<'py>(
    py: Python<'py>,
    items: &Bound<'py, PyAny>,
    driver: &Bound<'py, PyAny>,
    percentiles: Vec<f64>,
    tvar_levels: Option<Vec<f64>>,
    var_excess_levels: Option<Vec<f64>>,
    tvar_excess_levels: Option<Vec<f64>>,
    rule: &str,
) -> PyResult<Bound<'py, PyDict>> {
    use prospicio_prob::statistics::IndexRule;
    let rule = match rule {
        "round_half_even" => IndexRule::RoundHalfEven,
        "floor" => IndexRule::Floor,
        "ceil" => IndexRule::Ceil,
        _ => {
            return Err(PyValueError::new_err(format!(
                "rule must be \"round_half_even\", \"floor\" or \"ceil\", not {rule:?}"
            )));
        }
    };
    let mut grid = StatisticsGrid::new(percentiles).map_err(to_py)?;
    if let Some(levels) = tvar_levels {
        grid = grid.tvar_levels(levels).map_err(to_py)?;
    }
    let grid = excess_levels(grid, var_excess_levels, tvar_excess_levels)?;
    let out = PyDict::new(py);
    if let Ok(pd) = items.extract::<PyRef<'_, PyPredictiveDistribution>>() {
        let inner = &pd.inner;
        let rows = if driver.is_none() {
            py.detach(|| grid.co_components(inner, None, rule))
        } else if driver.is_instance_of::<pyo3::types::PyTuple>() {
            let key = key_from_py(driver.extract::<Vec<KeyArg>>()?);
            py.detach(|| grid.co_components(inner, Some(&key), rule))
        } else {
            let draws: Vec<f64> = driver.extract()?;
            let columns: Vec<Vec<f64>> = inner
                .components()
                .iter()
                .map(|k| {
                    inner
                        .marginal(k)
                        .expect("listed component")
                        .draws()
                        .to_vec()
                })
                .collect();
            py.detach(|| {
                let refs: Vec<&[f64]> = columns.iter().map(Vec::as_slice).collect();
                grid.co_statistics(&draws, &refs, rule)
                    .map(|st| inner.components().iter().cloned().zip(st).collect())
            })
        }
        .map_err(to_py)?;
        for (d, dim) in pd.inner.dims().iter().enumerate() {
            let keys: Vec<Bound<'py, PyAny>> = rows
                .iter()
                .map(|(key, _)| key_to_py(py, key).and_then(|t| t.get_item(d)))
                .collect::<PyResult<_>>()?;
            out.set_item(dim, keys)?;
        }
        for (j, name) in grid.co_names().iter().enumerate() {
            let column: Vec<f64> = rows.iter().map(|(_, st)| st.values[j]).collect();
            out.set_item(name, column)?;
        }
        return Ok(out);
    }
    let items: Vec<(String, Vec<f64>)> = items
        .cast::<PyDict>()
        .map_err(|_| {
            PyTypeError::new_err("items must be a PredictiveDistribution or a dict of lists")
        })?
        .iter()
        .map(|(k, v)| Ok((k.extract::<String>()?, v.extract::<Vec<f64>>()?)))
        .collect::<PyResult<_>>()?;
    let draws: Vec<f64> = driver.extract()?;
    let stats = py
        .detach(|| {
            let refs: Vec<&[f64]> = items.iter().map(|(_, v)| v.as_slice()).collect();
            grid.co_statistics(&draws, &refs, rule)
        })
        .map_err(to_py)?;
    for ((name, _), st) in items.iter().zip(stats) {
        let cells = PyDict::new(py);
        for (n, v) in st.names.iter().zip(&st.values) {
            cells.set_item(n, v)?;
        }
        out.set_item(name, cells)?;
    }
    Ok(out)
}

/// Bootstrap standard errors of every statistic ``statistics`` reports.
///
/// Each replicate draws the simulations with replacement, one draw shared by
/// every column so their joint structure is kept, and reads the statistics
/// from the resample counts on each column's order, sorted once. A
/// statistic's standard error is the sample SD (dividing by ``B - 1``) of its
/// ``replicates`` values. Resampling a model's stored per-simulation results
/// this way takes seconds where re-running the model per replicate takes
/// minutes.
///
/// With ``hold_fixed``, each simulation keeps its fixed part (a tiled
/// catalogue's loss, say) and only the rest is resampled: replicate
/// simulation ``i`` is ``hold_fixed[i] + (x - hold_fixed)[s_i]``, so the
/// errors are conditional on the fixed part. Each replicate is then sorted.
///
/// Parameters
/// ----------
/// dist : Sampled, list of float, dict of str to list of float, or PredictiveDistribution
///     The per-simulation results. A dict's lists and a predictive
///     distribution's components share each replicate's draw.
/// percentiles : list of float
///     In percent, in ``[0, 100]``.
/// replicates : int, default 200
///     At least 2.
/// seed : int, default 0
///     Replicate ``b`` draws from stream ``b`` of ``seed``.
/// hold_fixed : same kind as ``dist``, optional
///     The fixed part of each column: a list for a list, a dict with the
///     same keys for a dict, a predictive distribution with the same
///     components for one.
/// tvar_levels, sd_multiples, var_excess_levels, tvar_excess_levels, quantile, tvar
///     As for ``statistics``.
///
/// Returns
/// -------
/// dict
///     As ``statistics`` returns, with standard errors for values; for a
///     dict, ``{item: {name: se}}``.
///
/// Raises
/// ------
/// ValueError
///     If the columns are empty or of different lengths, a value is not
///     finite, ``replicates < 2``, ``hold_fixed`` does not match ``dist``,
///     a level is outside ``[0, 100]`` or a method name is unknown.
///
/// Examples
/// --------
/// >>> from prospicio.risk import bootstrap_se
/// >>> x = [float((i * 37) % 1000) for i in range(1000)]
/// >>> se = bootstrap_se(x, [50], replicates=200, seed=7)
/// >>> 7 < se["Mean"] < 11
/// True
#[pyfunction]
#[pyo3(signature = (dist, percentiles, *, replicates = 200, seed = 0, hold_fixed = None, tvar_levels = None, sd_multiples = None, var_excess_levels = None, tvar_excess_levels = None, quantile = "inverted_cdf", tvar = "exact"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn bootstrap_se<'py>(
    py: Python<'py>,
    dist: &Bound<'py, PyAny>,
    percentiles: Vec<f64>,
    replicates: usize,
    seed: u64,
    hold_fixed: Option<&Bound<'py, PyAny>>,
    tvar_levels: Option<Vec<f64>>,
    sd_multiples: Option<Vec<f64>>,
    var_excess_levels: Option<Vec<f64>>,
    tvar_excess_levels: Option<Vec<f64>>,
    quantile: &str,
    tvar: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let mut grid = StatisticsGrid::new(percentiles)
        .map_err(to_py)?
        .quantile_method(quantile_method(quantile)?)
        .tvar_method(tvar_method(tvar)?);
    if let Some(levels) = tvar_levels {
        grid = grid.tvar_levels(levels).map_err(to_py)?;
    }
    if let Some(k) = sd_multiples {
        grid = grid.sd_multiples(k).map_err(to_py)?;
    }
    grid = excess_levels(grid, var_excess_levels, tvar_excess_levels)?;
    let out = PyDict::new(py);
    if let Ok(pd) = dist.extract::<PyRef<'_, PyPredictiveDistribution>>() {
        let fixed = hold_fixed
            .map(|f| {
                f.extract::<PyRef<'_, PyPredictiveDistribution>>()
                    .map_err(|_| {
                        PyTypeError::new_err("hold_fixed must be a PredictiveDistribution for one")
                    })
                    .map(|f| f.inner.clone())
            })
            .transpose()?;
        let inner = &pd.inner;
        let rows = py
            .detach(|| grid.bootstrap_se_components(inner, fixed.as_ref(), replicates, seed))
            .map_err(to_py)?;
        for (d, dim) in pd.inner.dims().iter().enumerate() {
            let keys: Vec<Bound<'py, PyAny>> = rows
                .iter()
                .map(|(key, _)| key_to_py(py, key).and_then(|t| t.get_item(d)))
                .collect::<PyResult<_>>()?;
            out.set_item(dim, keys)?;
        }
        for (j, name) in grid.names().iter().enumerate() {
            let column: Vec<f64> = rows.iter().map(|(_, st)| st.values[j]).collect();
            out.set_item(name, column)?;
        }
        return Ok(out);
    }
    let run = |columns: Vec<Vec<f64>>, fixed: Option<Vec<Vec<f64>>>| {
        py.detach(|| {
            let refs: Vec<&[f64]> = columns.iter().map(Vec::as_slice).collect();
            match &fixed {
                None => grid.bootstrap_se(&refs, replicates, seed),
                Some(f) => {
                    let held: Vec<&[f64]> = f.iter().map(Vec::as_slice).collect();
                    grid.bootstrap_se_holding(&refs, &held, replicates, seed)
                }
            }
        })
        .map_err(to_py)
    };
    if let Ok(items) = dist.cast::<PyDict>() {
        let items: Vec<(String, Vec<f64>)> = items
            .iter()
            .map(|(k, v)| Ok((k.extract::<String>()?, v.extract::<Vec<f64>>()?)))
            .collect::<PyResult<_>>()?;
        let fixed = hold_fixed
            .map(|f| {
                let f = f
                    .cast::<PyDict>()
                    .map_err(|_| PyTypeError::new_err("hold_fixed must be a dict for a dict"))?;
                items
                    .iter()
                    .map(|(name, _)| {
                        f.get_item(name)?
                            .ok_or_else(|| {
                                PyValueError::new_err(format!("hold_fixed has no {name:?}"))
                            })?
                            .extract::<Vec<f64>>()
                    })
                    .collect::<PyResult<Vec<_>>>()
            })
            .transpose()?;
        let names: Vec<String> = items.iter().map(|(n, _)| n.clone()).collect();
        let stats = run(items.into_iter().map(|(_, v)| v).collect(), fixed)?;
        for (name, st) in names.iter().zip(stats) {
            let cells = PyDict::new(py);
            for (n, v) in st.names.iter().zip(&st.values) {
                cells.set_item(n, v)?;
            }
            out.set_item(name, cells)?;
        }
        return Ok(out);
    }
    let fixed = hold_fixed
        .map(|f| draws_of(f).map(|d| vec![d]))
        .transpose()?;
    let st = run(vec![draws_of(dist)?], fixed)?;
    for (name, value) in st[0].names.iter().zip(&st[0].values) {
        out.set_item(name, value)?;
    }
    Ok(out)
}

/// Risk ratios of a per-simulation result such as a margin, where large is
/// good, about a threshold ``t`` and under named conventions.
///
/// ``"Sharpe"`` is ``(mean - t) / sd`` with the population SD;
/// ``"Sortino"`` is ``(mean - t)`` over the downside risk ``sortino``
/// names; ``"Omega"`` is the ratio ``omega`` names; ``"TVaR ratio <q>"`` is
/// ``(mean - t) / TVaR_q(-x)``, the TVaR of the result read as a loss
/// (STARR), negative when even the worst outcomes are above zero. A zero
/// denominator gives ``±inf``, or NaN when the numerator is 0 too.
///
/// Parameters
/// ----------
/// dist : Sampled, PredictiveDistribution or list of float
///     A predictive distribution gives one row per component.
/// threshold : float
/// sortino : str
///     ``"downside_deviation"`` (the default: ``sqrt(mean(min(x - t,
///     0)**2))`` over all simulations) or ``"below_threshold_sd"`` (the
///     population SD of the values below ``t`` only, as a reference
///     pricing model computes it; NaN when none is).
/// omega : str
///     ``"partial_moments"`` (the default: ``mean(max(x - t, 0)) /
///     mean(max(t - x, 0))``) or ``"count"`` (``#(x > t) / #(x < t)``;
///     values equal to ``t`` count in neither).
/// tvar_levels : list of float, optional
///     In percent; by default 99.
/// tvar : str
///     ``"exact"`` (the default), ``"linear"`` or ``"whole_years"``, as for
///     ``statistics``.
///
/// Returns
/// -------
/// dict
///     As ``statistics`` returns: ``{name: value}``, or columns for a
///     ``PredictiveDistribution``.
///
/// Raises
/// ------
/// ValueError
///     If the threshold is not finite, a level is outside ``[0, 100]`` or
///     a convention is unknown.
///
/// Examples
/// --------
/// >>> from prospicio.risk import risk_ratios
/// >>> r = risk_ratios([-2.0, -1.0, 1.0, 2.0, 5.0], sortino="below_threshold_sd",
/// ...                 omega="count")
/// >>> r["Sortino"], r["Omega"]
/// (2.0, 1.5)
#[pyfunction]
#[pyo3(signature = (dist, *, threshold = 0.0, sortino = "downside_deviation", omega = "partial_moments", tvar_levels = None, tvar = "exact"))]
pub(crate) fn risk_ratios<'py>(
    py: Python<'py>,
    dist: &Bound<'py, PyAny>,
    threshold: f64,
    sortino: &str,
    omega: &str,
    tvar_levels: Option<Vec<f64>>,
    tvar: &str,
) -> PyResult<Bound<'py, PyDict>> {
    use prospicio_prob::statistics::{Omega, RiskRatios, Sortino};
    let sortino = match sortino {
        "downside_deviation" => Sortino::DownsideDeviation,
        "below_threshold_sd" => Sortino::BelowThresholdSd,
        _ => {
            return Err(PyValueError::new_err(format!(
                "sortino must be \"downside_deviation\" or \"below_threshold_sd\", not {sortino:?}"
            )));
        }
    };
    let omega = match omega {
        "partial_moments" => Omega::PartialMoments,
        "count" => Omega::Count,
        _ => {
            return Err(PyValueError::new_err(format!(
                "omega must be \"partial_moments\" or \"count\", not {omega:?}"
            )));
        }
    };
    let mut ratios = RiskRatios::new()
        .threshold(threshold)
        .map_err(to_py)?
        .sortino(sortino)
        .omega(omega)
        .tvar_method(tvar_method(tvar)?);
    if let Some(levels) = tvar_levels {
        ratios = ratios.tvar_levels(levels).map_err(to_py)?;
    }
    let out = PyDict::new(py);
    if let Ok(pd) = dist.extract::<PyRef<'_, PyPredictiveDistribution>>() {
        let inner = &pd.inner;
        let rows = py.detach(|| ratios.components(inner));
        for (d, dim) in pd.inner.dims().iter().enumerate() {
            let keys: Vec<Bound<'py, PyAny>> = rows
                .iter()
                .map(|(key, _)| key_to_py(py, key).and_then(|t| t.get_item(d)))
                .collect::<PyResult<_>>()?;
            out.set_item(dim, keys)?;
        }
        for (j, name) in ratios.names().iter().enumerate() {
            let column: Vec<f64> = rows.iter().map(|(_, st)| st.values[j]).collect();
            out.set_item(name, column)?;
        }
        return Ok(out);
    }
    let sampled = Sampled::new(draws_of(dist)?).map_err(to_py)?;
    let st = py.detach(|| ratios.of(&sampled));
    for (name, value) in st.names.iter().zip(&st.values) {
        out.set_item(name, value)?;
    }
    Ok(out)
}

/// The draws of a ``Sampled``, the total of a ``PredictiveDistribution``,
/// or a list of floats.
fn draws_of(dist: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if let Ok(s) = dist.extract::<PyRef<'_, PySampled>>() {
        return Ok(s.inner.draws().to_vec());
    }
    if let Ok(p) = dist.extract::<PyRef<'_, PyPredictiveDistribution>>() {
        return Ok(p.inner.total().draws().to_vec());
    }
    dist.extract::<Vec<f64>>().map_err(|_| {
        PyTypeError::new_err("expected a Sampled, PredictiveDistribution or list of float")
    })
}

/// Entropic risk measure ``(1 / theta) log E[exp(theta X)]``: the certainty
/// equivalent of a loss under exponential utility.
///
/// It rises from the mean (``theta -> 0``) to the largest draw
/// (``theta -> inf``); for a normal loss it is ``mu + theta sigma**2 / 2``.
///
/// Parameters
/// ----------
/// dist : Sampled, PredictiveDistribution or list of float
///     A predictive distribution is measured on its total.
/// theta : float
///     Risk aversion, positive.
///
/// Returns
/// -------
/// float
///
/// Examples
/// --------
/// >>> import math
/// >>> from prospicio.risk import entropic
/// >>> round(entropic([0.0, 1.0], math.log(2.0)), 12) == round(math.log2(1.5), 12)
/// True
#[pyfunction]
pub(crate) fn entropic(dist: &Bound<'_, PyAny>, theta: f64) -> PyResult<f64> {
    prospicio_prob::risk::entropic(&draws_of(dist)?, theta).map_err(to_py)
}

/// Esscher premium ``E[X exp(h X)] / E[exp(h X)]``: the mean after tilting
/// probability towards large losses.
///
/// The mean at ``h = 0``; ``mu + h sigma**2`` for a normal loss.
///
/// Parameters
/// ----------
/// dist : Sampled, PredictiveDistribution or list of float
///     A predictive distribution is measured on its total.
/// h : float
///
/// Returns
/// -------
/// float
///
/// Examples
/// --------
/// >>> import math
/// >>> from prospicio.risk import esscher
/// >>> round(esscher([0.0, 1.0], math.log(3.0)), 12)
/// 0.75
#[pyfunction]
pub(crate) fn esscher(dist: &Bound<'_, PyAny>, h: f64) -> PyResult<f64> {
    prospicio_prob::risk::esscher(&draws_of(dist)?, h).map_err(to_py)
}

/// Marginal expected shortfall of each component at level ``p``: its mean
/// over the simulations where the total is in its worst ``1 - p``.
///
/// The same as ``allocate(pd, Distortion.tvar(p))``; it sums to the
/// total's TVaR.
///
/// Parameters
/// ----------
/// pd : PredictiveDistribution
/// p : float
///
/// Returns
/// -------
/// list of float
///     One per component, in ``pd.components()`` order.
///
/// Examples
/// --------
/// >>> from prospicio.distributions import PredictiveDistribution
/// >>> from prospicio.risk import marginal_expected_shortfall
/// >>> pd = PredictiveDistribution(["lob"], [("motor",), ("property",)],
/// ...                             [[1.0, 2.0], [4.0, 1.0], [2.0, 5.0], [3.0, 6.0]])
/// >>> marginal_expected_shortfall(pd, 0.5)
/// [2.5, 5.5]
#[pyfunction]
pub(crate) fn marginal_expected_shortfall(
    py: Python<'_>,
    pd: PyRef<'_, PyPredictiveDistribution>,
    p: f64,
) -> PyResult<Vec<f64>> {
    let pd = &pd.inner;
    py.detach(|| pd.marginal_expected_shortfall(p))
        .map_err(to_py)
}

/// CoVaR of a component: the total's VaR at level ``q`` over the
/// simulations where the component is at or above its own VaR at ``p``.
///
/// Compare it with the total's unconditional VaR at ``q`` to see how much
/// one segment's bad years drag the portfolio.
///
/// Parameters
/// ----------
/// pd : PredictiveDistribution
/// key : tuple
///     The component's key.
/// p : float
///     The component's distress level.
/// q : float
///     The level of the total's VaR.
///
/// Returns
/// -------
/// float
///
/// Raises
/// ------
/// ValueError
///     If there is no component ``key``.
///
/// Examples
/// --------
/// >>> from prospicio.distributions import PredictiveDistribution
/// >>> from prospicio.risk import covar
/// >>> pd = PredictiveDistribution(["lob"], [("a",), ("b",)],
/// ...                             [[1.0, 0.0], [2.0, 1.0], [3.0, 5.0], [4.0, 1.0]])
/// >>> covar(pd, ("a",), 0.75, 0.5)
/// 5.0
#[pyfunction]
pub(crate) fn covar(
    py: Python<'_>,
    pd: PyRef<'_, PyPredictiveDistribution>,
    key: Vec<KeyArg>,
    p: f64,
    q: f64,
) -> PyResult<f64> {
    let (pd, key) = (&pd.inner, key_from_py(key));
    py.detach(|| pd.covar(&key, p, q)).map_err(to_py)
}

/// Esscher allocation: each component's mean under the Esscher transform
/// of the total, ``E[X_j exp(h S)] / E[exp(h S)]``.
///
/// The contributions sum to ``esscher(pd, h)``; at ``h = 0`` they are the
/// means.
///
/// Parameters
/// ----------
/// pd : PredictiveDistribution
/// h : float
///
/// Returns
/// -------
/// list of float
///     One per component, in ``pd.components()`` order.
///
/// Examples
/// --------
/// >>> from prospicio.distributions import PredictiveDistribution
/// >>> from prospicio.risk import esscher_allocation
/// >>> pd = PredictiveDistribution(["lob"], [("motor",), ("property",)],
/// ...                             [[1.0, 2.0], [4.0, 1.0], [2.0, 5.0], [3.0, 6.0]])
/// >>> esscher_allocation(pd, 0.0)
/// [2.5, 3.5]
#[pyfunction]
pub(crate) fn esscher_allocation(
    py: Python<'_>,
    pd: PyRef<'_, PyPredictiveDistribution>,
    h: f64,
) -> PyResult<Vec<f64>> {
    let pd = &pd.inner;
    py.detach(|| pd.esscher_allocation(h)).map_err(to_py)
}

/// Capital allocation of a distortion risk measure, from ``capital``.
#[pyclass(name = "Allocation", module = "prospicio.risk", frozen)]
pub(crate) struct PyAllocation {
    inner: Allocation,
}

#[pymethods]
impl PyAllocation {
    /// The allocation method, as passed to ``capital``.
    #[getter]
    fn method(&self) -> &'static str {
        method_name(self.inner.method)
    }

    /// The portfolio's measure, ``rho(S)``.
    #[getter]
    fn total(&self) -> f64 {
        self.inner.total
    }

    /// Stand-alone measure ``rho(X_j)`` of each component.
    #[getter]
    fn standalone(&self) -> Vec<f64> {
        self.inner.standalone.clone()
    }

    /// Allocated capital of each component.
    #[getter]
    fn allocated(&self) -> Vec<f64> {
        self.inner.allocated.clone()
    }

    /// ``sum(standalone) - total``: the capital saved by holding the
    /// components together.
    ///
    /// Returns
    /// -------
    /// float
    fn diversification_benefit(&self) -> f64 {
        self.inner.diversification_benefit()
    }

    /// ``standalone - allocated`` per component: each one's share of the
    /// diversification benefit.
    ///
    /// Returns
    /// -------
    /// list of float
    fn diversification(&self) -> Vec<f64> {
        self.inner.diversification()
    }

    fn __repr__(&self) -> String {
        format!(
            "Allocation(method={:?}, total={}, allocated={:?})",
            self.method(),
            self.inner.total,
            self.inner.allocated
        )
    }
}

fn method_name(method: AllocationMethod) -> &'static str {
    method.name()
}

/// Allocates the distortion risk measure of a portfolio's total to its
/// components.
///
/// Methods:
///
/// - ``"euler"``: co-measure (for TVaR, the CoTVaRs); consistent with
///   marginal changes to the portfolio.
/// - ``"covariance"``: ``rho(S) Cov(X_j, S) / Var(S)``, which spreads the
///   expected loss by covariance too.
/// - ``"covariance_margin"``: ``E[X_j] + (rho(S) - E[S]) Cov(X_j, S) /
///   Var(S)``, each unit's mean plus a share of the margin by covariance
///   (Kalkbrener's allocation; *Pricing Insurance Risk*, Exercise 217).
/// - ``"proportional"``: stand-alone measures scaled to ``rho(S)``.
/// - ``"marginal"``: ``rho(S) - rho(S - X_j)`` (Merton-Perold); does not
///   add up to ``rho(S)``.
/// - ``"shapley"``: Shapley value of ``v(T) = rho(sum of T)``; at most 12
///   components.
///
/// Parameters
/// ----------
/// pd : PredictiveDistribution
///     Components that add up to the portfolio.
/// distortion : Distortion
/// method : str, default "euler"
///
/// Returns
/// -------
/// Allocation
///
/// Raises
/// ------
/// ValueError
///     For an unknown method, a constant total (``"covariance"``,
///     ``"covariance_margin"``),
///     stand-alone measures summing to 0 (``"proportional"``) or more than
///     12 components (``"shapley"``).
///
/// Examples
/// --------
/// >>> from prospicio.distributions import PredictiveDistribution
/// >>> from prospicio.risk import Distortion, capital
/// >>> pd = PredictiveDistribution(["lob"], [("motor",), ("property",)],
/// ...                             [[1.0, 2.0], [4.0, 1.0], [2.0, 5.0], [3.0, 6.0]])
/// >>> a = capital(pd, Distortion.tvar(0.5))
/// >>> a.total, a.standalone, a.allocated
/// (8.0, [3.5, 5.5], [2.5, 5.5])
/// >>> a.diversification_benefit()
/// 1.0
#[pyfunction]
#[pyo3(signature = (pd, distortion, method = "euler"))]
pub(crate) fn capital(
    py: Python<'_>,
    pd: PyRef<'_, PyPredictiveDistribution>,
    distortion: PyRef<'_, PyDistortion>,
    method: &str,
) -> PyResult<PyAllocation> {
    let method = AllocationMethod::from_name(method)
        .ok_or_else(|| crate::unknown_name("method", method, AllocationMethod::NAMES))?;
    let (pd, d) = (&pd.inner, distortion.inner.clone());
    let inner = py.detach(|| pd.capital(&d, method)).map_err(to_py)?;
    Ok(PyAllocation { inner })
}

/// The Shapley value of the game whose cost is ``cost`` of each
/// sub-portfolio, for any cost function, not only a distortion: a
/// standard deviation premium, a variance, an expected utility.
///
/// ``cost`` is called with a list of the sub-portfolio's total in each
/// simulation, in simulation order, once for each of the ``2**m - 1``
/// non-empty sub-portfolios (the empty one costs 0), and returns a float.
///
/// Parameters
/// ----------
/// pd : PredictiveDistribution
///     Components that add up to the portfolio; at most 12.
/// cost : callable
///     ``cost(draws: list[float]) -> float``.
///
/// Returns
/// -------
/// Allocation
///     ``total`` is ``cost`` of the whole portfolio, ``standalone`` that of
///     each component, ``allocated`` the Shapley values, summing to
///     ``total``; ``method`` is ``"shapley"``.
///
/// Raises
/// ------
/// ValueError
///     For more than 12 components or a cost that is not finite.
///
/// Examples
/// --------
/// >>> import statistics
/// >>> from prospicio.distributions import PredictiveDistribution
/// >>> from prospicio.risk import shapley
/// >>> pd = PredictiveDistribution(["lob"], [("motor",), ("property",)],
/// ...                             [[1.0, 2.0], [4.0, 1.0], [2.0, 5.0], [3.0, 6.0]])
/// >>> a = shapley(pd, lambda x: statistics.fmean(x) + statistics.pstdev(x))
/// >>> round(sum(a.allocated) - a.total, 12)
/// 0.0
#[pyfunction]
pub(crate) fn shapley(
    pd: PyRef<'_, PyPredictiveDistribution>,
    cost: &Bound<'_, PyAny>,
) -> PyResult<PyAllocation> {
    let mut error = None;
    let result = pd.inner.shapley_with(|x| {
        if error.is_some() {
            return 0.0;
        }
        match cost.call1((x.to_vec(),)).and_then(|v| v.extract::<f64>()) {
            Ok(v) => v,
            Err(e) => {
                error = Some(e);
                0.0
            }
        }
    });
    if let Some(e) = error {
        return Err(e);
    }
    Ok(PyAllocation {
        inner: result.map_err(to_py)?,
    })
}

/// An allocation of an exogenous total by stand-alone measures at one
/// level, from ``haircut`` or ``equal_risk``.
#[pyclass(name = "LevelAllocation", module = "prospicio.risk", frozen)]
pub(crate) struct PyLevelAllocation {
    inner: LevelAllocation,
}

#[pymethods]
impl PyLevelAllocation {
    /// The stand-alone measure: ``"var"``, ``"tvar"`` or ``"epd"``.
    #[getter]
    fn measure(&self) -> &'static str {
        level_measure_name(self.inner.measure)
    }

    /// The level of the stand-alone measures: a probability for VaR and
    /// TVaR, an EPD ratio for EPD.
    #[getter]
    fn level(&self) -> f64 {
        self.inner.level
    }

    /// The amount allocated.
    #[getter]
    fn total(&self) -> f64 {
        self.inner.total
    }

    /// Each component's stand-alone measure at ``level``.
    #[getter]
    fn standalone(&self) -> Vec<f64> {
        self.inner.standalone.clone()
    }

    /// The allocation per component, summing to ``total``.
    #[getter]
    fn allocated(&self) -> Vec<f64> {
        self.inner.allocated.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "LevelAllocation(measure={:?}, level={}, total={}, allocated={:?})",
            self.measure(),
            self.inner.level,
            self.inner.total,
            self.inner.allocated
        )
    }
}

const LEVEL_MEASURES: [(&str, LevelMeasure); 3] = [
    ("var", LevelMeasure::Var),
    ("tvar", LevelMeasure::Tvar),
    ("epd", LevelMeasure::Epd),
];

fn level_measure_name(measure: LevelMeasure) -> &'static str {
    LEVEL_MEASURES
        .iter()
        .find(|(_, m)| *m == measure)
        .map(|(name, _)| *name)
        .expect("every measure has a name")
}

fn level_measure(name: &str) -> PyResult<LevelMeasure> {
    LEVEL_MEASURES
        .iter()
        .find(|(n, _)| *n == name)
        .map(|(_, m)| *m)
        .ok_or_else(|| PyValueError::new_err("measure must be one of var, tvar, epd"))
}

/// The haircut allocation of an exogenous ``total`` (a premium, a capital
/// amount): each component's stand-alone ``measure`` at ``level``, scaled
/// to add up to ``total`` (*Pricing Insurance Risk*, section 12.2.3).
///
/// Parameters
/// ----------
/// pd : PredictiveDistribution
///     Components that add up to the portfolio.
/// total : float
/// measure : str
///     ``"var"``, ``"tvar"`` (``level`` a probability) or ``"epd"``
///     (``level`` the EPD ratio ``r``: the assets at which
///     ``E[(X - a)+] = r E[X]``).
/// level : float
///
/// Returns
/// -------
/// LevelAllocation
///
/// Raises
/// ------
/// ValueError
///     For a level out of range, a mean that is not positive (EPD) or
///     stand-alone measures summing to 0.
///
/// Examples
/// --------
/// >>> from prospicio.distributions import PredictiveDistribution
/// >>> from prospicio.risk import haircut
/// >>> pd = PredictiveDistribution(["lob"], [("motor",), ("property",)],
/// ...                             [[1.0, 2.0], [4.0, 1.0], [2.0, 5.0], [3.0, 6.0]])
/// >>> haircut(pd, 18.0, "tvar", 0.5).allocated
/// [7.0, 11.0]
#[pyfunction]
pub(crate) fn haircut(
    py: Python<'_>,
    pd: PyRef<'_, PyPredictiveDistribution>,
    total: f64,
    measure: &str,
    level: f64,
) -> PyResult<PyLevelAllocation> {
    let measure = level_measure(measure)?;
    let pd = &pd.inner;
    let inner = py
        .detach(|| pd.haircut(total, measure, level))
        .map_err(to_py)?;
    Ok(PyLevelAllocation { inner })
}

/// The equal risk allocation of an exogenous ``total``: the one level at
/// which the components' stand-alone ``measure``s add up to ``total``,
/// each getting its own (*Pricing Insurance Risk*, section 12.2.4). For VaR
/// and TVaR this prices the components as if comonotonic; for EPD each
/// has the same EPD ratio.
///
/// A VaR of draws moves in steps: where no level adds up exactly, the level
/// is the lowest that reaches ``total`` and its VaRs are scaled to it.
///
/// Parameters
/// ----------
/// pd : PredictiveDistribution
/// total : float
/// measure : str
///     ``"var"``, ``"tvar"`` or ``"epd"``.
///
/// Returns
/// -------
/// LevelAllocation
///     With the ``level`` found.
///
/// Raises
/// ------
/// ValueError
///     When no level makes the stand-alone measures add up to ``total``.
///
/// Examples
/// --------
/// >>> from prospicio.distributions import PredictiveDistribution
/// >>> from prospicio.risk import equal_risk
/// >>> pd = PredictiveDistribution(["lob"], [("motor",), ("property",)],
/// ...                             [[1.0, 2.0], [4.0, 1.0], [2.0, 5.0], [3.0, 6.0]])
/// >>> round(equal_risk(pd, 9.0, "tvar").level, 9)
/// 0.5
#[pyfunction]
pub(crate) fn equal_risk(
    py: Python<'_>,
    pd: PyRef<'_, PyPredictiveDistribution>,
    total: f64,
    measure: &str,
) -> PyResult<PyLevelAllocation> {
    let measure = level_measure(measure)?;
    let pd = &pd.inner;
    let inner = py.detach(|| pd.equal_risk(total, measure)).map_err(to_py)?;
    Ok(PyLevelAllocation { inner })
}

fn start_of(rotate: Option<usize>, seed: Option<u64>) -> PyResult<Start> {
    match (rotate, seed) {
        (Some(_), Some(_)) => Err(PyValueError::new_err("give rotate or seed, not both")),
        (Some(r), None) => Ok(Start::Rotated(r)),
        (None, Some(s)) => Ok(Start::Shuffled(s)),
        (None, None) => Ok(Start::AsGiven),
    }
}

fn rearrangement_dict<'py>(
    py: Python<'py>,
    r: prospicio_prob::rearrangement::Rearrangement,
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    let out = pyo3::types::PyDict::new(py);
    out.set_item("value", r.value)?;
    out.set_item("columns", r.columns)?;
    out.set_item("iterations", r.iterations)?;
    Ok(out)
}

/// The Rearrangement Algorithm (Puccetti and Rueschendorf): orders each
/// column opposite to the sum of the others until the smallest row sum
/// stops rising by ``tolerance``. Its answer depends on the start: as
/// given, column ``j`` rotated down by ``rotate * j`` places, or each column
/// shuffled from ``seed``.
///
/// Parameters
/// ----------
/// columns : list of list of float
///     Equal lengths.
/// rotate : int, optional
/// seed : int, optional
/// tolerance : float, default 1e-6
///
/// Returns
/// -------
/// dict
///     ``value`` (the smallest row sum), ``columns`` (the final
///     arrangement) and ``iterations``.
///
/// Examples
/// --------
/// >>> from prospicio.risk import rearrange
/// >>> rearrange([[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]])["value"]
/// 5.0
#[pyfunction]
#[pyo3(signature = (columns, rotate = None, seed = None, tolerance = 1e-6))]
pub(crate) fn rearrange<'py>(
    py: Python<'py>,
    columns: Vec<Vec<f64>>,
    rotate: Option<usize>,
    seed: Option<u64>,
    tolerance: f64,
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    let start = start_of(rotate, seed)?;
    let r = py
        .detach(|| prospicio_prob::rearrangement::rearrange(&columns, start, tolerance))
        .map_err(to_py)?;
    rearrangement_dict(py, r)
}

/// The worst VaR at ``p`` of a sum of severities with unknown dependence, by
/// the Rearrangement Algorithm on ``n`` quantiles of each from ``p`` up
/// (Embrechts, Puccetti and Rueschendorf's lower matrix; *Pricing Insurance
/// Risk*, Exercise 59). A heuristic: the start (``rotate`` or ``seed``)
/// makes it reproducible.
///
/// Parameters
/// ----------
/// marginals : list of severity
/// p : float
/// n : int, default 100
/// rotate : int, optional
/// seed : int, optional
/// tolerance : float, default 1e-6
///
/// Returns
/// -------
/// dict
///     As ``rearrange``; ``value`` is the worst VaR estimate.
///
/// Examples
/// --------
/// >>> from prospicio.distributions import Lognormal
/// >>> from prospicio.risk import worst_var
/// >>> m = [Lognormal.from_mean_cv(10.0, cv) for cv in (1.0, 2.0, 3.0)]
/// >>> round(worst_var(m, 0.99, n=40, rotate=19)["value"], 1)
/// 352.9
#[pyfunction]
#[pyo3(signature = (marginals, p, n = 100, rotate = None, seed = None, tolerance = 1e-6))]
pub(crate) fn worst_var<'py>(
    py: Python<'py>,
    marginals: Vec<Bound<'py, PyAny>>,
    p: f64,
    n: usize,
    rotate: Option<usize>,
    seed: Option<u64>,
    tolerance: f64,
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    let start = start_of(rotate, seed)?;
    let dists = marginals
        .iter()
        .map(extract_severity)
        .collect::<PyResult<Vec<_>>>()?;
    let r = py
        .detach(|| {
            let refs: Vec<&dyn prospicio_prob::Distribution> = dists
                .iter()
                .map(|d| d as &dyn prospicio_prob::Distribution)
                .collect();
            prospicio_prob::rearrangement::worst_var(&refs, p, n, start, tolerance)
        })
        .map_err(to_py)?;
    rearrangement_dict(py, r)
}

/// One of the copula classes, as a Rust copula.
pub(crate) enum AnyCopula {
    Gaussian(GaussianCopula),
    StudentT(StudentTCopula),
    Archimedean(ArchimedeanCopula),
    Nested(copula::NestedArchimedeanCopula),
    Vine(prospicio_prob::vine::VineCopula),
    RVine(prospicio_prob::rvine::RVineCopula),
}

impl AnyCopula {
    pub(crate) fn extract(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(c) = obj.extract::<PyRef<'_, PyGaussianCopula>>() {
            return Ok(Self::Gaussian(c.inner.clone()));
        }
        if let Ok(c) = obj.extract::<PyRef<'_, PyStudentTCopula>>() {
            return Ok(Self::StudentT(c.inner.clone()));
        }
        if let Ok(c) = obj.extract::<PyRef<'_, PyArchimedeanCopula>>() {
            return Ok(Self::Archimedean(c.inner.clone()));
        }
        if let Ok(c) = obj.extract::<PyRef<'_, PyNestedArchimedeanCopula>>() {
            return Ok(Self::Nested(c.inner.clone()));
        }
        if let Ok(c) = obj.extract::<PyRef<'_, PyVineCopula>>() {
            return Ok(Self::Vine(c.inner.clone()));
        }
        if let Ok(c) = obj.extract::<PyRef<'_, PyRVineCopula>>() {
            return Ok(Self::RVine(c.inner.clone()));
        }
        Err(PyTypeError::new_err(
            "expected a GaussianCopula, StudentTCopula, ArchimedeanCopula, \
             NestedArchimedeanCopula, VineCopula or RVineCopula",
        ))
    }

    pub(crate) fn as_copula(&self) -> &dyn Copula {
        match self {
            Self::Gaussian(c) => c,
            Self::StudentT(c) => c,
            Self::Archimedean(c) => c,
            Self::Nested(c) => c,
            Self::Vine(c) => c,
            Self::RVine(c) => c,
        }
    }
}

/// A copula from a document written by a copula's ``to_json``, as the class
/// a user would have built: a ``GaussianCopula``, ``StudentTCopula``,
/// ``ArchimedeanCopula``, ``NestedArchimedeanCopula``, ``VineCopula`` or
/// ``RVineCopula``. A document written by hand or by another program may
/// give a ``correlation`` matrix in place of the Cholesky ``factor``
/// (#1317). A C- or D-vine reloads as a ``VineCopula`` (#1318).
///
/// Parameters
/// ----------
/// text : str
///
/// Returns
/// -------
/// GaussianCopula, StudentTCopula, ArchimedeanCopula, NestedArchimedeanCopula, VineCopula or RVineCopula
///
/// Raises
/// ------
/// ValueError
///     If the document is malformed, of another format or a newer
///     version, or its parameters are out of range.
///
/// Examples
/// --------
/// >>> from prospicio.risk import ArchimedeanCopula, copula_from_json
/// >>> c = ArchimedeanCopula("clayton", 2.0, 3)
/// >>> back = copula_from_json(c.to_json())
/// >>> type(back).__name__, back.sample(2, seed=1) == c.sample(2, seed=1)
/// ('ArchimedeanCopula', True)
#[pyfunction]
pub(crate) fn copula_from_json(py: Python<'_>, text: &str) -> PyResult<Py<PyAny>> {
    use prospicio_prob::copula_serial::AnyCopula as Saved;
    Ok(match Saved::from_json(text).map_err(to_py)? {
        Saved::Gaussian(inner) => Py::new(py, PyGaussianCopula { inner })?.into_any(),
        Saved::StudentT(inner) => Py::new(py, PyStudentTCopula { inner })?.into_any(),
        Saved::Archimedean(inner) => Py::new(py, PyArchimedeanCopula { inner })?.into_any(),
        Saved::NestedArchimedean(inner) => {
            Py::new(py, PyNestedArchimedeanCopula { inner })?.into_any()
        }
        Saved::Vine(inner) => Py::new(py, PyVineCopula { inner })?.into_any(),
        Saved::RVine(inner) => Py::new(py, PyRVineCopula { inner })?.into_any(),
        _ => return Err(PyValueError::new_err("an unsupported copula family")),
    })
}

/// The nearest correlation matrix to ``matrix`` that a copula accepts, and
/// how far it is from the matrix given.
///
/// A correlation matrix set by judgement, entry by entry, or put together
/// from blocks is often not positive definite, and ``GaussianCopula`` and
/// ``StudentTCopula`` refuse it. This returns the nearest matrix in the
/// Frobenius norm that is symmetric, has a unit diagonal and has every
/// eigenvalue at or above ``min_eigenvalue``, by Higham's alternating
/// projections with Dykstra's correction (Higham 2002, "Computing the
/// nearest correlation matrix: a problem from finance", IMA Journal of
/// Numerical Analysis 22), without weights. Nothing repairs a matrix
/// silently: the copulas keep refusing an invalid one.
///
/// With ``min_eigenvalue=0`` the result is Higham's, which is singular
/// whenever the matrix given, made symmetric and with its diagonal set to
/// 1, is not positive semi-definite, so the copulas refuse it or accept it
/// only by rounding; the small positive default makes it positive definite.
/// The eigenvalues of the result are at or above ``min_eigenvalue`` to
/// rounding, also when ``max_iterations`` was reached. Its entries are
/// right to about ``tolerance``, or to about ``1e-15`` times the largest
/// absolute entry of the matrix given where that is more.
///
/// A matrix that passes already (symmetric, a diagonal of exactly 1,
/// entries in ``[-1, 1]``, the smallest eigenvalue at or above
/// ``min_eigenvalue``) comes back bit for bit, with ``changed`` false and
/// no iterations, and so does a result given back with the same
/// ``min_eigenvalue``. That test is against ``min_eigenvalue``, not against
/// the copulas' own: a positive definite matrix whose smallest eigenvalue
/// is ``1e-9`` is moved under the default.
///
/// Parameters
/// ----------
/// matrix : list of list of float
///     Square, as rows or a 2-d array. It need not be symmetric or have a
///     unit diagonal: the iteration starts from ``(A + A.T) / 2`` with its
///     diagonal set to 1, which has the same nearest matrix.
/// min_eigenvalue : float, default 1e-8
///     The floor on the eigenvalues of the result, in ``[0, 1)``.
/// tolerance : float, default 1e-10
///     In ``(0, 1)``. The iteration stops when the change of its
///     unit-diagonal iterate over a sweep and that iterate's distance from
///     the one with the eigenvalues raised are each at most this share of
///     the iterate's Frobenius norm.
/// max_iterations : int, default 1000
///     The most sweeps. Reaching it is not an error: ``converged`` is
///     false and the last iterate is returned, brought to the floor.
///
/// Returns
/// -------
/// dict
///     ``matrix`` (a 2-d array: symmetric, a diagonal of exactly 1),
///     ``distance`` (the Frobenius norm of the change from the matrix as
///     given), ``max_change`` (the largest absolute change of an entry),
///     ``min_eigenvalue_before`` (of ``(A + A.T) / 2``),
///     ``min_eigenvalue_after`` (of the result), ``iterations``,
///     ``converged`` and ``changed``.
///
/// Raises
/// ------
/// ValueError
///     If the matrix is not square, is empty or has an entry that is not
///     finite, ``min_eigenvalue`` is not in ``[0, 1)``, ``tolerance`` is not
///     in ``(0, 1)``, or ``max_iterations`` is zero.
///
/// Examples
/// --------
/// >>> from prospicio.risk import GaussianCopula, nearest_correlation
/// >>> a = [[1.0, 0.9, 0.9], [0.9, 1.0, -0.9], [0.9, -0.9, 1.0]]
/// >>> near = nearest_correlation(a)
/// >>> near["matrix"].round(6).tolist()
/// [[1.0, 0.5, 0.5], [0.5, 1.0, -0.5], [0.5, -0.5, 1.0]]
/// >>> round(near["distance"], 6), round(near["min_eigenvalue_before"], 6)
/// (0.979796, -0.8)
/// >>> near["converged"], near["changed"], GaussianCopula(near["matrix"]).dim
/// (True, True, 3)
#[pyfunction]
#[pyo3(signature = (matrix, *, min_eigenvalue = 1e-8, tolerance = 1e-10, max_iterations = 1000))]
pub(crate) fn nearest_correlation<'py>(
    py: Python<'py>,
    matrix: Vec<Vec<f64>>,
    min_eigenvalue: f64,
    tolerance: f64,
    max_iterations: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let d = matrix.len();
    if matrix.iter().any(|row| row.len() != d) {
        return Err(PyValueError::new_err("matrix must be square"));
    }
    let flat: Vec<f64> = matrix.into_iter().flatten().collect();
    let near = py
        .detach(|| nearest_correlation_with(&flat, d, min_eigenvalue, tolerance, max_iterations))
        .map_err(to_py)?;
    let rows: Vec<Vec<f64>> = near.matrix().chunks(d).map(<[f64]>::to_vec).collect();
    let out = PyDict::new(py);
    out.set_item(
        "matrix",
        PyArray2::from_vec2(py, &rows).map_err(|e| PyValueError::new_err(e.to_string()))?,
    )?;
    out.set_item("distance", near.distance())?;
    out.set_item("max_change", near.max_change())?;
    out.set_item("min_eigenvalue_before", near.min_eigenvalue_before())?;
    out.set_item("min_eigenvalue_after", near.min_eigenvalue_after())?;
    out.set_item("iterations", near.iterations())?;
    out.set_item("converged", near.converged())?;
    out.set_item("changed", near.changed())?;
    Ok(out)
}

/// The correlation matrix between the members of classes, from a matrix
/// between the classes and the correlation between two members of one
/// class.
///
/// Entry ``(i, j)`` of the result is 1 on the diagonal, ``within[c]`` for
/// two different members of the same class ``c``, and ``classes[c][d]`` for
/// members of the different classes ``c`` and ``d``. A class may have no
/// member; its row of ``classes`` and its value of ``within`` are then not
/// used, and neither is the value of ``within`` for a class with one
/// member.
///
/// Whether the result is positive definite is reported and is not an error,
/// so a matrix that is not can be passed to ``nearest_correlation`` on
/// purpose. Its eigenvalues are ``1 - within[c]``, ``n_c - 1`` times for
/// each class of ``n_c`` members, and those of the reduced matrix ``B``
/// over the classes that have members, with
/// ``B[c][c] = 1 + (n_c - 1) * within[c]`` and
/// ``B[c][d] = sqrt(n_c * n_d) * classes[c][d]``. So it is positive
/// definite exactly when ``within[c] < 1`` for every class with two or more
/// members and ``B`` is positive definite. The flag is decided from that
/// rule, so within rounding of the boundary a copula's own factorisation of
/// the matrix can decide the other way.
///
/// Parameters
/// ----------
/// classes : list of list of float
///     The correlation matrix between the classes, as rows or a 2-d array:
///     exactly symmetric, with a diagonal of exactly 1 and entries in
///     ``[-1, 1]``. It need not be positive definite.
/// class_of : list of int
///     The class of each member, in member order: an index into ``classes``
///     that counts from zero.
/// within : float or list of float
///     The correlation between two members of one class, in ``[-1, 1]``:
///     one value for every class, or one value per class.
///
/// Returns
/// -------
/// dict
///     ``matrix`` (a 2-d array with one row per member: exactly symmetric,
///     a diagonal of exactly 1), ``is_positive_definite`` and ``defect``:
///     ``None`` when the matrix is positive definite, else the first of
///     three reasons that applies, in words. A class with two or more
///     members has a within-class correlation of 1; a within-class
///     correlation is at or below ``-1 / (n - 1)`` for its class of ``n``
///     members; or the correlations between classes are too strong for
///     those within them, or for one another (the reduced matrix is not
///     positive definite).
///
/// Raises
/// ------
/// ValueError
///     If ``classes`` is not square, is empty, has an entry that is not
///     finite or not in ``[-1, 1]``, a diagonal that is not 1 or is not
///     symmetric; if ``within`` is a sequence that does not hold one value
///     per class, or a value of it is not finite or not in ``[-1, 1]``; if
///     ``class_of`` is empty or holds an index below zero or at or above
///     the number of classes.
/// TypeError
///     If ``within`` is neither a number nor a sequence of numbers.
///
/// Examples
/// --------
/// >>> from prospicio.risk import GaussianCopula, expand_correlation, nearest_correlation
/// >>> classes = [[1.0, 0.3], [0.3, 1.0]]
/// >>> expanded = expand_correlation(classes, [0, 0, 1], 0.5)
/// >>> expanded["matrix"].tolist()
/// [[1.0, 0.5, 0.3], [0.5, 1.0, 0.3], [0.3, 0.3, 1.0]]
/// >>> expanded["is_positive_definite"], expanded["defect"]
/// (True, None)
/// >>> GaussianCopula(expanded["matrix"]).dim
/// 3
///
/// Two classes of two members, with 0.1 within a class and 0.9 between the
/// classes, is not a correlation matrix. It is returned all the same, and
/// can be repaired:
///
/// >>> bad = expand_correlation([[1.0, 0.9], [0.9, 1.0]], [0, 0, 1, 1], [0.1, 0.1])
/// >>> bad["is_positive_definite"], "reduced matrix" in bad["defect"]
/// (False, True)
/// >>> GaussianCopula(nearest_correlation(bad["matrix"])["matrix"]).dim
/// 4
#[pyfunction]
#[pyo3(signature = (classes, class_of, within))]
pub(crate) fn expand_correlation<'py>(
    py: Python<'py>,
    classes: Vec<Vec<f64>>,
    class_of: Vec<i64>,
    within: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let k = classes.len();
    if classes.iter().any(|row| row.len() != k) {
        return Err(PyValueError::new_err("classes must be square"));
    }
    let flat: Vec<f64> = classes.into_iter().flatten().collect();
    // A sequence holds one value per class; a number is the value of every
    // class. The sequence is tried first: a numpy array of one value still
    // converts to a float.
    let within: Vec<f64> = match within.extract::<Vec<f64>>() {
        Ok(values) => values,
        // The error of the scalar conversion would blame a sequence for
        // not being a number when one of its values is not.
        Err(_) => {
            let value = within.extract::<f64>().map_err(|_| {
                PyTypeError::new_err(
                    "within must be a number or a sequence of numbers, one per class",
                )
            })?;
            vec![value; k]
        }
    };
    let class_of: Vec<usize> = class_of
        .into_iter()
        .map(|c| {
            usize::try_from(c).map_err(|_| {
                PyValueError::new_err(format!(
                    "class_of must hold class indices that count from zero, got {c}"
                ))
            })
        })
        .collect::<PyResult<_>>()?;
    let expanded = py
        .detach(|| prospicio_prob::correlation::expand_correlation(&flat, k, &class_of, &within))
        .map_err(to_py)?;
    let n = expanded.dim();
    let rows: Vec<Vec<f64>> = expanded.matrix().chunks(n).map(<[f64]>::to_vec).collect();
    let out = PyDict::new(py);
    out.set_item(
        "matrix",
        PyArray2::from_vec2(py, &rows).map_err(|e| PyValueError::new_err(e.to_string()))?,
    )?;
    out.set_item("is_positive_definite", expanded.is_positive_definite())?;
    out.set_item("defect", expanded.defect())?;
    Ok(out)
}

/// ``n`` draws of uniforms; draw ``i`` uses stream ``i`` of ``seed``.
fn sample_rows(c: &dyn Copula, n: usize, seed: u64) -> Vec<Vec<f64>> {
    (0..n)
        .map(|i| {
            let mut u = vec![0.0; c.dim()];
            c.sample(&mut StreamRng::new(seed, i as u64), &mut u);
            u
        })
        .collect()
}

/// A correlation matrix from nested lists, row-major.
fn flatten_square(m: Vec<Vec<f64>>) -> PyResult<(Vec<f64>, usize)> {
    let d = m.len();
    if m.iter().any(|row| row.len() != d) {
        return Err(PyValueError::new_err("correlation must be a square matrix"));
    }
    Ok((m.into_iter().flatten().collect(), d))
}

/// The Gaussian copula with correlation matrix ``correlation``.
///
/// Parameters
/// ----------
/// correlation : list of list of float
///     Symmetric, unit diagonal, positive definite.
///
/// Raises
/// ------
/// ValueError
///     If the matrix is not a valid correlation matrix.
///
/// Examples
/// --------
/// >>> from prospicio.risk import GaussianCopula
/// >>> c = GaussianCopula([[1.0, 0.5], [0.5, 1.0]])
/// >>> u = c.sample(3, seed=1)
/// >>> len(u), all(0.0 < x < 1.0 for row in u for x in row)
/// (3, True)
#[pyclass(name = "GaussianCopula", module = "prospicio.risk", frozen)]
pub(crate) struct PyGaussianCopula {
    inner: GaussianCopula,
}

#[pymethods]
impl PyGaussianCopula {
    /// Rebuilds the copula from its Cholesky factor, bit for bit: what
    /// ``pickle`` calls.
    #[staticmethod]
    fn _from_factor(factor: Vec<f64>, dim: usize) -> PyResult<Self> {
        Ok(Self {
            inner: GaussianCopula::from_factor(&factor, dim).map_err(to_py)?,
        })
    }

    fn __reduce__<'py>(
        slf: &Bound<'py, Self>,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, pyo3::types::PyTuple>)> {
        let inner = &slf.get().inner;
        let args = (inner.factor().to_vec(), inner.dim()).into_pyobject(slf.py())?;
        Ok((slf.get_type().getattr("_from_factor")?, args))
    }

    /// The copula as a JSON document: its family and parameters,
    /// versioned, numbers bit for bit (#1317). ``copula_from_json`` reads
    /// it back to a copula that draws the same numbers.
    ///
    /// Returns
    /// -------
    /// str
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.risk import GaussianCopula, copula_from_json
    /// >>> c = GaussianCopula([[1.0, 0.5], [0.5, 1.0]])
    /// >>> copula_from_json(c.to_json()).sample(2, seed=1) == c.sample(2, seed=1)
    /// True
    fn to_json(&self) -> String {
        self.inner.to_json()
    }

    #[new]
    fn new(correlation: Vec<Vec<f64>>) -> PyResult<Self> {
        let (r, d) = flatten_square(correlation)?;
        Ok(Self {
            inner: GaussianCopula::new(&r, d).map_err(to_py)?,
        })
    }

    /// Number of dimensions.
    #[getter]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    /// The copula's distribution function at the point ``u``, each
    /// coordinate in ``[0, 1]``.
    ///
    /// Parameters
    /// ----------
    /// u : list of float
    ///     One value per dimension.
    ///
    /// Returns
    /// -------
    /// float
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If ``u`` has the wrong length or a value outside ``[0, 1]``,
    ///     or the copula has no closed-form distribution function here.
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.risk import GaussianCopula
    /// >>> round(GaussianCopula([[1.0, 0.5], [0.5, 1.0]]).cdf([0.5, 0.5]), 12)
    /// 0.333333333333
    fn cdf(&self, u: Vec<f64>) -> PyResult<f64> {
        self.inner.cdf(&u).map_err(to_py)
    }

    /// ``n`` draws of uniforms; draw ``i`` uses stream ``i`` of ``seed``.
    ///
    /// Parameters
    /// ----------
    /// n : int
    /// seed : int
    ///
    /// Returns
    /// -------
    /// list of list of float
    fn sample(&self, py: Python<'_>, n: usize, seed: u64) -> Vec<Vec<f64>> {
        let c = &self.inner;
        py.detach(|| sample_rows(c, n, seed))
    }

    /// The distribution function at ``u`` with its error estimate: exact
    /// in two dimensions, by Genz's randomized quasi-Monte Carlo method in
    /// more (``mvn_cdf``). ``cdf`` is this at the defaults.
    ///
    /// Parameters
    /// ----------
    /// u : list of float
    ///     One value per dimension, each in ``[0, 1]``.
    /// abs_tol : float, default 1e-5
    ///     Absolute error to reach, three standard errors.
    /// max_points : int, default 4194304
    ///     Most integrand evaluations.
    /// seed : int, default 0
    ///     Seed of the scrambles, so a call is reproducible.
    ///
    /// Returns
    /// -------
    /// MvnEstimate
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.risk import GaussianCopula
    /// >>> r = [[1.0, 0.5, 0.5], [0.5, 1.0, 0.5], [0.5, 0.5, 1.0]]
    /// >>> p = GaussianCopula(r).cdf_estimate([0.5, 0.5, 0.5], abs_tol=1e-7)
    /// >>> abs(p.value - 0.25) < 1e-6, p.error < 1e-7, p.converged
    /// (True, True, True)
    #[pyo3(signature = (u, abs_tol = 1e-5, max_points = 1 << 22, seed = 0))]
    fn cdf_estimate(
        &self,
        py: Python<'_>,
        u: Vec<f64>,
        abs_tol: f64,
        max_points: usize,
        seed: u64,
    ) -> PyResult<PyMvnEstimate> {
        let settings = MvnSettings {
            abs_tol,
            max_points,
            seed,
            ..MvnSettings::default()
        };
        let c = &self.inner;
        let e = py.detach(|| c.cdf_with(&u, settings)).map_err(to_py)?;
        Ok(PyMvnEstimate { inner: e })
    }

    /// ``n`` draws on scrambled Sobol points (quasi-Monte Carlo): each
    /// point ``w`` becomes ``Φ(L Φ⁻¹(w))``. Over a power of two of points
    /// each margin is spread far more evenly than random draws, so a
    /// statistic converges faster; the rows are not independent, so a
    /// standard error needs several seeds. At most 1,111 dimensions.
    ///
    /// Parameters
    /// ----------
    /// n : int
    ///     A power of two keeps the points balanced.
    /// seed : int, default 0
    ///
    /// Returns
    /// -------
    /// list of list of float
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.risk import GaussianCopula
    /// >>> u = GaussianCopula([[1.0, 0.6], [0.6, 1.0]]).sample_qmc(1024, seed=7)
    /// >>> sorted(int(row[0] * 1024) for row in u) == list(range(1024))
    /// True
    #[pyo3(signature = (n, seed = 0))]
    fn sample_qmc(&self, py: Python<'_>, n: usize, seed: u64) -> PyResult<Vec<Vec<f64>>> {
        let c = &self.inner;
        let d = c.dim();
        let flat = py.detach(|| c.sample_qmc(n, seed)).map_err(to_py)?;
        Ok(flat.chunks(d).map(<[f64]>::to_vec).collect())
    }
}

/// An estimate of a multivariate normal probability (``mvn_cdf``).
#[pyclass(name = "MvnEstimate", module = "prospicio.risk", frozen)]
pub(crate) struct PyMvnEstimate {
    inner: MvnEstimate,
}

#[pymethods]
impl PyMvnEstimate {
    /// The probability, in ``[0, 1]``.
    #[getter]
    fn value(&self) -> f64 {
        self.inner.value
    }

    /// Three standard errors of ``value`` over the scrambles, 0 when exact.
    /// With ten scrambles the true error exceeds it in about 1.5% of calls.
    #[getter]
    fn error(&self) -> f64 {
        self.inner.error
    }

    /// Integrand evaluations used.
    #[getter]
    fn points(&self) -> usize {
        self.inner.points
    }

    /// Whether ``error`` reached ``abs_tol`` within ``max_points``.
    #[getter]
    fn converged(&self) -> bool {
        self.inner.converged
    }

    fn __repr__(&self) -> String {
        format!(
            "MvnEstimate(value={}, error={:e}, points={}, converged={})",
            self.inner.value,
            self.inner.error,
            self.inner.points,
            if self.inner.converged {
                "True"
            } else {
                "False"
            }
        )
    }
}

/// ``P(lower < X < upper)`` for ``X ~ N(0, R)`` by Genz's method.
///
/// Exact in one and two dimensions (Genz's BVND, about ``1e-15``). In
/// more, Genz's integral after a Cholesky separation of the variables,
/// reordered as Genz and Bretz do, estimated by ``scrambles`` independently
/// scrambled Sobol sequences, the points doubled until three standard
/// errors are at most ``abs_tol`` or the points reach ``max_points``. The
/// method of R's ``mvtnorm::pmvnorm`` and SciPy's
/// ``multivariate_normal.cdf``, with Sobol points in place of their lattice
/// rules, so results agree within the errors.
///
/// Parameters
/// ----------
/// upper : list of float
///     Upper limits; ``inf`` for none.
/// correlation : list of list of float
///     A positive definite correlation or covariance matrix.
/// lower : list of float, optional
///     Lower limits; ``-inf`` (the default) for none.
/// abs_tol : float, default 1e-5
/// max_points : int, default 4194304
/// scrambles : int, default 10
///     At least 2.
/// seed : int, default 0
///
/// Returns
/// -------
/// MvnEstimate
///
/// Raises
/// ------
/// ValueError
///     If the matrix is not symmetric positive definite, the limits have
///     the wrong length or a lower limit is above its upper one.
///
/// Examples
/// --------
/// >>> from prospicio.risk import mvn_cdf
/// >>> r = [[1.0, 0.5, 0.5], [0.5, 1.0, 0.5], [0.5, 0.5, 1.0]]
/// >>> p = mvn_cdf([0.0, 0.0, 0.0], r)
/// >>> abs(p.value - 0.25) <= max(p.error, 1e-12), p.error < 1e-5
/// (True, True)
#[pyfunction]
#[pyo3(signature = (upper, correlation, lower = None, abs_tol = 1e-5, max_points = 1 << 22, scrambles = 10, seed = 0))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn mvn_cdf(
    py: Python<'_>,
    upper: Vec<f64>,
    correlation: Vec<Vec<f64>>,
    lower: Option<Vec<f64>>,
    abs_tol: f64,
    max_points: usize,
    scrambles: usize,
    seed: u64,
) -> PyResult<PyMvnEstimate> {
    let (r, _) = flatten_square(correlation)?;
    let lower = lower.unwrap_or_else(|| vec![f64::NEG_INFINITY; upper.len()]);
    let settings = MvnSettings {
        abs_tol,
        max_points,
        scrambles,
        seed,
    };
    let e = py
        .detach(|| mvn_probability(&lower, &upper, &r, settings))
        .map_err(PyValueError::new_err)?;
    Ok(PyMvnEstimate { inner: e })
}

/// ``n`` points of the Sobol sequence in ``dim`` dimensions.
///
/// Joe and Kuo's direction numbers (up to 1,111 dimensions) at 32 bits, in
/// Gray-code order. Unscrambled, the points are SciPy's
/// ``stats.qmc.Sobol(dim, scramble=False, bits=32)`` exactly, the first at
/// the origin. Scrambled, a linear matrix scramble with a digital shift
/// drawn from ``seed`` (SciPy's kind of scramble, not its random stream)
/// makes each point uniform on ``[0, 1)^dim`` and keeps the balance: over
/// ``2^m`` points each ``1 / 2^m`` of a coordinate holds one point.
///
/// Parameters
/// ----------
/// n : int
/// dim : int
/// scramble : bool, default True
/// seed : int, default 0
///
/// Returns
/// -------
/// list of list of float
///
/// Examples
/// --------
/// >>> from prospicio.risk import sobol
/// >>> sobol(4, 2, scramble=False)
/// [[0.0, 0.0], [0.5, 0.5], [0.75, 0.25], [0.25, 0.75]]
#[pyfunction]
#[pyo3(signature = (n, dim, scramble = true, seed = 0))]
pub(crate) fn sobol(n: usize, dim: usize, scramble: bool, seed: u64) -> PyResult<Vec<Vec<f64>>> {
    let kind = if scramble {
        Scramble::Lms { seed }
    } else {
        Scramble::None
    };
    let mut s = Sobol::new(dim, kind).map_err(PyValueError::new_err)?;
    Ok(s.points(n).chunks(dim).map(<[f64]>::to_vec).collect())
}

/// The Student t copula with correlation matrix ``correlation`` and ``nu``
/// degrees of freedom: Gaussian-like correlation with joint extremes.
///
/// Parameters
/// ----------
/// correlation : list of list of float
///     Symmetric, unit diagonal, positive definite.
/// nu : float
///     Degrees of freedom, positive.
///
/// Raises
/// ------
/// ValueError
///     If the matrix or ``nu`` is invalid.
///
/// Examples
/// --------
/// >>> from prospicio.risk import StudentTCopula
/// >>> StudentTCopula([[1.0, 0.5], [0.5, 1.0]], 4.0).dim
/// 2
#[pyclass(name = "StudentTCopula", module = "prospicio.risk", frozen)]
pub(crate) struct PyStudentTCopula {
    inner: StudentTCopula,
}

#[pymethods]
impl PyStudentTCopula {
    /// Rebuilds the copula from its Cholesky factor, bit for bit: what
    /// ``pickle`` calls.
    #[staticmethod]
    fn _from_factor(factor: Vec<f64>, dim: usize, nu: f64) -> PyResult<Self> {
        Ok(Self {
            inner: StudentTCopula::from_factor(&factor, dim, nu).map_err(to_py)?,
        })
    }

    fn __reduce__<'py>(
        slf: &Bound<'py, Self>,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, pyo3::types::PyTuple>)> {
        let inner = &slf.get().inner;
        let args = (inner.factor().to_vec(), inner.dim(), inner.nu()).into_pyobject(slf.py())?;
        Ok((slf.get_type().getattr("_from_factor")?, args))
    }

    /// The copula as a JSON document: its family and parameters,
    /// versioned, numbers bit for bit (#1317). ``copula_from_json`` reads
    /// it back to a copula that draws the same numbers.
    ///
    /// Returns
    /// -------
    /// str
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.risk import StudentTCopula, copula_from_json
    /// >>> c = StudentTCopula([[1.0, 0.5], [0.5, 1.0]], 4.0)
    /// >>> copula_from_json(c.to_json()).sample(2, seed=1) == c.sample(2, seed=1)
    /// True
    fn to_json(&self) -> String {
        self.inner.to_json()
    }

    #[new]
    fn new(correlation: Vec<Vec<f64>>, nu: f64) -> PyResult<Self> {
        let (r, d) = flatten_square(correlation)?;
        Ok(Self {
            inner: StudentTCopula::new(&r, d, nu).map_err(to_py)?,
        })
    }

    /// Number of dimensions.
    #[getter]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    /// The copula's distribution function at the point ``u``, each
    /// coordinate in ``[0, 1]``.
    ///
    /// Parameters
    /// ----------
    /// u : list of float
    ///     One value per dimension.
    ///
    /// Returns
    /// -------
    /// float
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If ``u`` has the wrong length or a value outside ``[0, 1]``,
    ///     or the copula has no closed-form distribution function here.
    ///
    /// The t copula has none yet: this always raises ``ValueError``.
    fn cdf(&self, u: Vec<f64>) -> PyResult<f64> {
        self.inner.cdf(&u).map_err(to_py)
    }

    /// Degrees of freedom.
    #[getter]
    fn nu(&self) -> f64 {
        self.inner.nu()
    }

    /// ``n`` draws of uniforms; draw ``i`` uses stream ``i`` of ``seed``.
    ///
    /// Parameters
    /// ----------
    /// n : int
    /// seed : int
    ///
    /// Returns
    /// -------
    /// list of list of float
    fn sample(&self, py: Python<'_>, n: usize, seed: u64) -> Vec<Vec<f64>> {
        let c = &self.inner;
        py.detach(|| sample_rows(c, n, seed))
    }
}

/// An exchangeable Archimedean copula: Clayton, Gumbel, Frank or Joe.
///
/// Parameters
/// ----------
/// family : {"clayton", "gumbel", "frank", "joe"}
/// theta : float
///     Positive for Clayton and Frank; at least 1 for Gumbel and Joe.
/// dim : int
///
/// Raises
/// ------
/// ValueError
///     If the family is unknown or ``theta`` is out of range.
///
/// Examples
/// --------
/// >>> from prospicio.risk import ArchimedeanCopula
/// >>> c = ArchimedeanCopula("clayton", 2.0, 3)  # Kendall's tau 0.5
/// >>> c.dim, c.family
/// (3, 'clayton')
#[pyclass(name = "ArchimedeanCopula", module = "prospicio.risk", frozen)]
pub(crate) struct PyArchimedeanCopula {
    inner: ArchimedeanCopula,
}

#[pymethods]
impl PyArchimedeanCopula {
    fn __reduce__<'py>(
        slf: &Bound<'py, Self>,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, pyo3::types::PyTuple>)> {
        let py = slf.py();
        let this = slf.get();
        let args = (this.family(), this.theta(), this.dim()).into_pyobject(py)?;
        Ok((slf.get_type().into_any(), args))
    }

    /// The copula as a JSON document: its family and parameters,
    /// versioned, numbers bit for bit (#1317). ``copula_from_json`` reads
    /// it back to a copula that draws the same numbers.
    ///
    /// Returns
    /// -------
    /// str
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.risk import ArchimedeanCopula, copula_from_json
    /// >>> c = ArchimedeanCopula("clayton", 2.0, 3)
    /// >>> copula_from_json(c.to_json()).sample(2, seed=1) == c.sample(2, seed=1)
    /// True
    fn to_json(&self) -> String {
        self.inner.to_json()
    }

    #[new]
    fn new(family: &str, theta: f64, dim: usize) -> PyResult<Self> {
        let family = archimedean_family(family)?;
        Ok(Self {
            inner: ArchimedeanCopula::new(family, theta, dim).map_err(to_py)?,
        })
    }

    /// Number of dimensions.
    #[getter]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    /// The copula's distribution function at the point ``u``, each
    /// coordinate in ``[0, 1]``.
    ///
    /// Parameters
    /// ----------
    /// u : list of float
    ///     One value per dimension.
    ///
    /// Returns
    /// -------
    /// float
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If ``u`` has the wrong length or a value outside ``[0, 1]``,
    ///     or the copula has no closed-form distribution function here.
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.risk import ArchimedeanCopula
    /// >>> c = ArchimedeanCopula("clayton", 2.0, 2)
    /// >>> round(c.cdf([0.3, 0.6]), 12) == round((0.3**-2 + 0.6**-2 - 1) ** -0.5, 12)
    /// True
    fn cdf(&self, u: Vec<f64>) -> PyResult<f64> {
        self.inner.cdf(&u).map_err(to_py)
    }

    /// Family name.
    #[getter]
    fn family(&self) -> &'static str {
        self.inner.family().name()
    }

    /// Copula parameter.
    #[getter]
    fn theta(&self) -> f64 {
        self.inner.theta()
    }

    /// ``n`` draws of uniforms; draw ``i`` uses stream ``i`` of ``seed``.
    ///
    /// Parameters
    /// ----------
    /// n : int
    /// seed : int
    ///
    /// Returns
    /// -------
    /// list of list of float
    fn sample(&self, py: Python<'_>, n: usize, seed: u64) -> Vec<Vec<f64>> {
        let c = &self.inner;
        py.detach(|| sample_rows(c, n, seed))
    }
}

fn archimedean_family(family: &str) -> PyResult<Archimedean> {
    Archimedean::from_name(family)
        .ok_or_else(|| crate::unknown_name("family", family, Archimedean::NAMES))
}

/// A node ``(theta, members)``, each member a dimension (an int) or a node.
fn nested_node(obj: &Bound<'_, PyAny>) -> PyResult<copula::NestedNode> {
    let (theta, members): (f64, Vec<Bound<'_, PyAny>>) = obj.extract().map_err(|_| {
        PyTypeError::new_err("a node is a tuple (theta, members), each member an int or a node")
    })?;
    let (mut leaves, mut children) = (Vec::new(), Vec::new());
    for m in members {
        match m.extract::<usize>() {
            Ok(j) => leaves.push(j),
            Err(_) => children.push(nested_node(&m)?),
        }
    }
    Ok(copula::NestedNode::new(theta, leaves, children))
}

fn node_to_py<'py>(py: Python<'py>, node: &copula::NestedNode) -> PyResult<Bound<'py, PyAny>> {
    let mut members: Vec<Bound<'py, PyAny>> = Vec::new();
    for &j in &node.leaves {
        members.push(j.into_pyobject(py)?.into_any());
    }
    for c in &node.children {
        members.push(node_to_py(py, c)?);
    }
    Ok((node.theta, members).into_pyobject(py)?.into_any())
}

/// A nested (hierarchical) Archimedean copula: groups of dimensions joined
/// by their own Clayton or Gumbel copula, and the groups joined by an outer
/// one with weaker dependence, to any depth. Kendall's tau between two
/// dimensions is that of the node where they first meet.
///
/// Parameters
/// ----------
/// family : {"clayton", "gumbel"}
/// tree : tuple
///     The root node ``(theta, members)``: each member a dimension
///     (0-based) or a node. Every dimension appears once, every node has at
///     least two members, and no child's ``theta`` is below its parent's.
///
/// Examples
/// --------
/// >>> from prospicio.risk import NestedArchimedeanCopula
/// >>> c = NestedArchimedeanCopula("gumbel", (1.5, [0, (3.0, [1, 2]), (2.0, [3, 4])]))
/// >>> c.dim, c.family
/// (5, 'gumbel')
/// >>> c.cdf([1.0, 0.5, 1.0, 1.0, 1.0])
/// 0.5
#[pyclass(name = "NestedArchimedeanCopula", module = "prospicio.risk", frozen)]
pub(crate) struct PyNestedArchimedeanCopula {
    inner: copula::NestedArchimedeanCopula,
}

#[pymethods]
impl PyNestedArchimedeanCopula {
    fn __reduce__<'py>(
        slf: &Bound<'py, Self>,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, pyo3::types::PyTuple>)> {
        let py = slf.py();
        let this = slf.get();
        let args = (this.family(), this.tree(py)?).into_pyobject(py)?;
        Ok((slf.get_type().into_any(), args))
    }

    /// The copula as a JSON document: its family and parameters,
    /// versioned, numbers bit for bit (#1317). ``copula_from_json`` reads
    /// it back to a copula that draws the same numbers.
    ///
    /// Returns
    /// -------
    /// str
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If the tree is more than 63 levels deep, counting the nodes on
    ///     the path from the root to the deepest node: ``copula_from_json``
    ///     could not read such a document back.
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.risk import NestedArchimedeanCopula, copula_from_json
    /// >>> c = NestedArchimedeanCopula("gumbel", (1.5, [0, (3.0, [1, 2])]))
    /// >>> copula_from_json(c.to_json()).sample(2, seed=1) == c.sample(2, seed=1)
    /// True
    fn to_json(&self) -> PyResult<String> {
        self.inner.to_json().map_err(to_py)
    }

    #[new]
    fn new(family: &str, tree: &Bound<'_, PyAny>) -> PyResult<Self> {
        let family = archimedean_family(family)?;
        let root = nested_node(tree)?;
        Ok(Self {
            inner: copula::NestedArchimedeanCopula::new(family, root).map_err(to_py)?,
        })
    }

    /// Number of dimensions.
    #[getter]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    /// Family name.
    #[getter]
    fn family(&self) -> &'static str {
        self.inner.family().name()
    }

    /// The tree, as given: ``(theta, members)``, leaves first.
    #[getter]
    fn tree<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        node_to_py(py, self.inner.root())
    }

    /// The copula's distribution function at the point ``u``.
    ///
    /// Parameters
    /// ----------
    /// u : list of float
    ///
    /// Returns
    /// -------
    /// float
    fn cdf(&self, u: Vec<f64>) -> PyResult<f64> {
        self.inner.cdf(&u).map_err(to_py)
    }

    /// ``n`` draws of uniforms; draw ``i`` uses stream ``i`` of ``seed``.
    ///
    /// Parameters
    /// ----------
    /// n : int
    /// seed : int
    ///
    /// Returns
    /// -------
    /// list of list of float
    fn sample(&self, py: Python<'_>, n: usize, seed: u64) -> Vec<Vec<f64>> {
        let c = &self.inner;
        py.detach(|| sample_rows(c, n, seed))
    }
}

fn pair_family(name: &str) -> PyResult<prospicio_prob::vine::PairFamily> {
    use prospicio_prob::vine::PairFamily;
    PairFamily::from_name(name)
        .ok_or_else(|| crate::unknown_name("pair family", name, PairFamily::NAMES))
}

fn pair_family_name(f: prospicio_prob::vine::PairFamily) -> &'static str {
    f.name()
}

/// A bivariate copula for a vine: a family, its parameter and a rotation.
///
/// Parameters
/// ----------
/// family : {"independence", "gaussian", "student", "clayton", "gumbel", "frank", "joe"}
/// parameter : float, default 0.0
///     Gaussian and Student t correlation in (-1, 1); Clayton above 0;
///     Gumbel and Joe at least 1; Frank not 0 (negative for negative
///     dependence).
/// rotation : {0, 90, 180, 270}, default 0
///     For Clayton, Gumbel and Joe: 90 and 270 give negative dependence,
///     180 moves the tail dependence to the other corner (pyvinecopulib's
///     conventions).
/// nu : float, optional
///     The Student t's degrees of freedom, positive; required for it.
///
/// Examples
/// --------
/// >>> from prospicio.risk import PairCopula
/// >>> c = PairCopula("clayton", 2.0)
/// >>> round(c.h2(0.3, 0.6), 12) == round(0.6**-3 * (0.3**-2 + 0.6**-2 - 1) ** -1.5, 12)
/// True
#[pyclass(name = "PairCopula", module = "prospicio.risk", frozen)]
pub(crate) struct PyPairCopula {
    inner: prospicio_prob::vine::PairCopula,
}

#[pymethods]
impl PyPairCopula {
    fn __reduce__<'py>(
        slf: &Bound<'py, Self>,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, pyo3::types::PyTuple>)> {
        let py = slf.py();
        let this = slf.get();
        let args =
            (this.family(), this.parameter(), this.rotation(), this.nu()).into_pyobject(py)?;
        Ok((slf.get_type().into_any(), args))
    }

    #[new]
    #[pyo3(signature = (family, parameter = 0.0, rotation = 0, nu = None))]
    fn new(family: &str, parameter: f64, rotation: u16, nu: Option<f64>) -> PyResult<Self> {
        use prospicio_prob::vine::{PairCopula, PairFamily};
        let f = pair_family(family)?;
        let inner = match (f, nu) {
            (PairFamily::Student, Some(nu)) if rotation == 0 => PairCopula::student(parameter, nu),
            (PairFamily::Student, None) => {
                return Err(PyValueError::new_err("the Student t pair needs nu"));
            }
            (PairFamily::Student, Some(_)) => {
                return Err(PyValueError::new_err("the Student t pair has no rotation"));
            }
            (_, Some(_)) => return Err(PyValueError::new_err("nu is for the Student t pair")),
            (_, None) => PairCopula::new(f, parameter, rotation),
        }
        .map_err(to_py)?;
        Ok(Self { inner })
    }

    /// Family name.
    #[getter]
    fn family(&self) -> &'static str {
        pair_family_name(self.inner.family())
    }

    /// The Student t's degrees of freedom, or ``None``.
    #[getter]
    fn nu(&self) -> Option<f64> {
        self.inner.nu()
    }

    /// The parameter.
    #[getter]
    fn parameter(&self) -> f64 {
        self.inner.parameter()
    }

    /// The rotation in degrees.
    #[getter]
    fn rotation(&self) -> u16 {
        self.inner.rotation()
    }

    /// The distribution function ``C(u, v)``.
    fn cdf(&self, u: f64, v: f64) -> f64 {
        self.inner.cdf(u, v)
    }

    /// The density ``c(u, v)``.
    fn density(&self, u: f64, v: f64) -> f64 {
        self.inner.density(u, v)
    }

    /// ``h2(u | v) = dC(u, v)/dv``: the first argument given the second.
    fn h2(&self, u: f64, v: f64) -> f64 {
        self.inner.h2(u, v)
    }

    /// ``h1(v | u) = dC(u, v)/du``: the second argument given the first.
    fn h1(&self, v: f64, u: f64) -> f64 {
        self.inner.h1(v, u)
    }

    /// The ``u`` with ``h2(u | v) = p``.
    fn h2_inverse(&self, p: f64, v: f64) -> f64 {
        self.inner.h2_inverse(p, v)
    }

    /// The ``v`` with ``h1(v | u) = p``.
    fn h1_inverse(&self, p: f64, u: f64) -> f64 {
        self.inner.h1_inverse(p, u)
    }

    fn __repr__(&self) -> String {
        match self.inner.nu() {
            Some(nu) => format!(
                "PairCopula(\"student\", {}, nu={nu})",
                self.inner.parameter()
            ),
            None => format!(
                "PairCopula({:?}, {}, rotation={})",
                self.family(),
                self.inner.parameter(),
                self.inner.rotation()
            ),
        }
    }
}

/// A pair copula fitted by maximum likelihood (``fit_pair``,
/// ``select_pair``).
#[pyclass(name = "PairFit", module = "prospicio.risk", frozen)]
pub(crate) struct PyPairFit {
    inner: prospicio_prob::vine_fit::PairFit,
}

#[pymethods]
impl PyPairFit {
    /// The fitted pair copula.
    #[getter]
    fn pair(&self) -> PyPairCopula {
        PyPairCopula {
            inner: self.inner.pair,
        }
    }

    /// The maximised log-likelihood.
    #[getter]
    fn log_likelihood(&self) -> f64 {
        self.inner.log_likelihood
    }

    /// The number of parameters.
    #[getter]
    fn n_parameters(&self) -> usize {
        self.inner.n_parameters
    }

    /// ``2k - 2 log_likelihood``.
    #[getter]
    fn aic(&self) -> f64 {
        self.inner.aic()
    }

    /// ``k ln n - 2 log_likelihood``.
    #[getter]
    fn bic(&self) -> f64 {
        self.inner.bic()
    }

    fn __repr__(&self) -> String {
        format!(
            "PairFit({}, log_likelihood={})",
            PyPairCopula {
                inner: self.inner.pair
            }
            .__repr__(),
            self.inner.log_likelihood
        )
    }
}

/// The maximum likelihood fit of one pair copula family in one rotation to
/// observations ``(u, v)`` in ``(0, 1)`` (take ``pseudo_observations`` of
/// raw data first). Parameters are searched within pyvinecopulib's bounds;
/// the Student t by its profile likelihood over ``nu`` in ``[2, 50]``.
///
/// Parameters
/// ----------
/// u, v : list of float
/// family : str
/// rotation : int, default 0
///
/// Returns
/// -------
/// PairFit
///
/// Examples
/// --------
/// >>> from prospicio.risk import PairCopula, fit_pair
/// >>> c = PairCopula("clayton", 2.0)
/// >>> v = [(i + 0.5) / 2000 for i in range(2000)]
/// >>> u = [c.h2_inverse(((i * 7919) % 2000 + 0.25) / 2000, v[i]) for i in range(2000)]
/// >>> abs(fit_pair(u, v, "clayton").pair.parameter - 2.0) < 0.2
/// True
#[pyfunction]
#[pyo3(signature = (u, v, family, rotation = 0))]
pub(crate) fn fit_pair(
    py: Python<'_>,
    u: Vec<f64>,
    v: Vec<f64>,
    family: &str,
    rotation: u16,
) -> PyResult<PyPairFit> {
    let f = pair_family(family)?;
    let inner = py
        .detach(|| prospicio_prob::vine_fit::fit_pair(f, rotation, &u, &v))
        .map_err(to_py)?;
    Ok(PyPairFit { inner })
}

/// The best pair copula for observations ``(u, v)`` by AIC or BIC over
/// ``families`` (each of Clayton, Gumbel and Joe in the two rotations that
/// match the sign of Kendall's tau) and independence, as pyvinecopulib's
/// ``Bicop.select`` chooses with ``parametric_method="mle"``. With
/// ``independence_test`` a level, a pair whose Kendall test p-value is above
/// it is independence without a fit.
///
/// Parameters
/// ----------
/// u, v : list of float
/// families : list of str, optional
///     By default the Gaussian, Student, Clayton, Gumbel, Frank and Joe.
/// criterion : {"aic", "bic"}, default "aic"
/// independence_test : float, optional
///
/// Returns
/// -------
/// PairFit
#[pyfunction]
#[pyo3(signature = (u, v, families = None, criterion = "aic", independence_test = None))]
pub(crate) fn select_pair(
    py: Python<'_>,
    u: Vec<f64>,
    v: Vec<f64>,
    families: Option<Vec<String>>,
    criterion: &str,
    independence_test: Option<f64>,
) -> PyResult<PyPairFit> {
    let select = pair_select(families, criterion, independence_test)?;
    let inner = py
        .detach(|| prospicio_prob::vine_fit::select_pair(&u, &v, &select))
        .map_err(to_py)?;
    Ok(PyPairFit { inner })
}

fn pair_select(
    families: Option<Vec<String>>,
    criterion: &str,
    independence_test: Option<f64>,
) -> PyResult<prospicio_prob::vine_fit::PairSelect> {
    use prospicio_prob::vine_fit::{Criterion, PairSelect};
    let mut select = PairSelect::default();
    if let Some(fs) = families {
        select.families = fs.iter().map(|f| pair_family(f)).collect::<PyResult<_>>()?;
    }
    select.criterion = match criterion {
        "aic" => Criterion::Aic,
        "bic" => Criterion::Bic,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown criterion {other:?}; use \"aic\" or \"bic\""
            )));
        }
    };
    select.independence_test = independence_test;
    Ok(select)
}

/// Kendall's tau-b of two samples, ties counted as
/// ``scipy.stats.kendalltau`` counts them.
///
/// >>> from prospicio.risk import kendall_tau
/// >>> round(kendall_tau([1.0, 2.0, 3.0, 4.0], [1.0, 3.0, 2.0, 4.0]), 12)
/// 0.666666666667
#[pyfunction]
pub(crate) fn kendall_tau(x: Vec<f64>, y: Vec<f64>) -> PyResult<f64> {
    prospicio_prob::vine_fit::kendall_tau(&x, &y).map_err(to_py)
}

/// Pseudo-observations: each value's average rank over ``n + 1``, in
/// ``(0, 1)``, for fitting copulas to raw data.
///
/// >>> from prospicio.risk import pseudo_observations
/// >>> pseudo_observations([3.0, 1.0, 2.0, 2.0])
/// [0.8, 0.2, 0.5, 0.5]
#[pyfunction]
pub(crate) fn pseudo_observations(x: Vec<f64>) -> PyResult<Vec<f64>> {
    prospicio_prob::vine_fit::pseudo_observations(&x).map_err(to_py)
}

/// A C- or D-vine copula built from bivariate pair copulas (Aas et al.
/// 2009), with each edge's first argument its earlier variable in the
/// order.
///
/// Parameters
/// ----------
/// kind : {"c", "d"}
///     A C-vine: tree ``t`` joins the ``t``-th variable in the order to
///     every later one, given the first ``t``. A D-vine: tree ``t`` joins
///     variables ``t + 1`` places apart in the order, given those between.
/// order : list of int
///     The dimensions (0-based) in vine order.
/// pairs : list of list of PairCopula
///     Tree ``t``'s ``d - 1 - t`` pair copulas, edge by edge. Fewer trees
///     truncate the vine (the rest independence).
///
/// Examples
/// --------
/// >>> from prospicio.risk import PairCopula, VineCopula
/// >>> v = VineCopula("d", [0, 1, 2], [[PairCopula("gumbel", 2.0), PairCopula("clayton", 1.5, 90)],
/// ...                                 [PairCopula("frank", 3.0)]])
/// >>> v.dim
/// 3
#[pyclass(name = "VineCopula", module = "prospicio.risk", frozen)]
pub(crate) struct PyVineCopula {
    inner: prospicio_prob::vine::VineCopula,
}

#[pymethods]
impl PyVineCopula {
    fn __reduce__<'py>(
        slf: &Bound<'py, Self>,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, pyo3::types::PyTuple>)> {
        let py = slf.py();
        let this = slf.get();
        let args = (
            this.kind(),
            this.order(),
            this.inner
                .pairs()
                .iter()
                .map(|t| {
                    t.iter()
                        .map(|&inner| PyPairCopula { inner })
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>(),
        )
            .into_pyobject(py)?;
        Ok((slf.get_type().into_any(), args))
    }

    #[new]
    fn new(
        kind: &str,
        order: Vec<usize>,
        pairs: Vec<Vec<PyRef<'_, PyPairCopula>>>,
    ) -> PyResult<Self> {
        use prospicio_prob::vine::{VineCopula, VineKind};
        let kind = match kind {
            "c" => VineKind::Canonical,
            "d" => VineKind::Drawable,
            other => {
                return Err(PyValueError::new_err(format!(
                    "kind must be \"c\" or \"d\", not {other:?}"
                )));
            }
        };
        let pairs = pairs
            .iter()
            .map(|tree| tree.iter().map(|p| p.inner).collect())
            .collect();
        Ok(Self {
            inner: VineCopula::new(kind, order, pairs).map_err(to_py)?,
        })
    }

    /// Number of dimensions.
    #[getter]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    /// ``"c"`` or ``"d"``.
    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner.kind() {
            prospicio_prob::vine::VineKind::Canonical => "c",
            prospicio_prob::vine::VineKind::Drawable => "d",
        }
    }

    /// The order.
    #[getter]
    fn order(&self) -> Vec<usize> {
        self.inner.order().to_vec()
    }

    /// The log-density at the point ``u``.
    ///
    /// Parameters
    /// ----------
    /// u : list of float
    ///
    /// Returns
    /// -------
    /// float
    fn log_density(&self, u: Vec<f64>) -> PyResult<f64> {
        self.inner.log_density(&u).map_err(to_py)
    }

    /// The inverse Rosenblatt transform: the point whose conditional
    /// distributions, in vine order, are the uniforms ``w`` (in vine order).
    ///
    /// Parameters
    /// ----------
    /// w : list of float
    ///
    /// Returns
    /// -------
    /// list of float
    fn inverse_rosenblatt(&self, w: Vec<f64>) -> PyResult<Vec<f64>> {
        if w.len() != self.inner.dim() {
            return Err(PyValueError::new_err("give one uniform per dimension"));
        }
        Ok(self.inner.inverse_rosenblatt(&w))
    }

    /// ``n`` draws of uniforms; draw ``i`` uses stream ``i`` of ``seed``.
    ///
    /// Parameters
    /// ----------
    /// n : int
    /// seed : int
    ///
    /// Returns
    /// -------
    /// list of list of float
    fn sample(&self, py: Python<'_>, n: usize, seed: u64) -> Vec<Vec<f64>> {
        let c = &self.inner;
        py.detach(|| sample_rows(c, n, seed))
    }

    /// The copula as a JSON document (#1318): family ``vine``, its
    /// ``kind`` (``"canonical"`` or ``"drawable"``), ``order`` (0-based),
    /// ``trunc_level`` and pair copulas, numbers bit for bit.
    /// ``copula_from_json`` reads it back to a ``VineCopula`` that draws the
    /// same numbers.
    ///
    /// Returns
    /// -------
    /// str
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.risk import PairCopula, VineCopula, copula_from_json
    /// >>> v = VineCopula("c", [0, 1, 2], [[PairCopula("student", 0.5, nu=4.0),
    /// ...                                  PairCopula("clayton", 1.5, 180)]])
    /// >>> back = copula_from_json(v.to_json())
    /// >>> type(back).__name__, back.sample(2, seed=1) == v.sample(2, seed=1)
    /// ('VineCopula', True)
    fn to_json(&self) -> String {
        self.inner.to_json()
    }

    /// The same vine as an ``RVineCopula``, with its R-vine matrix.
    ///
    /// Returns
    /// -------
    /// RVineCopula
    fn to_rvine(&self) -> PyRVineCopula {
        PyRVineCopula {
            inner: prospicio_prob::rvine::RVineCopula::from(&self.inner),
        }
    }
}

/// A regular (R-) vine copula, given by its R-vine matrix in vinecopulib's
/// convention (``pyvinecopulib.Vinecop.matrix``, rvinecopulib's
/// ``rvine_matrix``): ``d x d``, 1-based, the order on the antidiagonal
/// ``M[d - 1 - j][j]``, and above it in column ``j`` row ``t`` the variable
/// that tree ``t``'s edge ``j`` joins to it, given the variables above in
/// the column; 0 below the antidiagonal and in the rows of trees not kept.
///
/// Parameters
/// ----------
/// matrix : list of list of int
/// pairs : list of list of PairCopula
///     Tree ``t``'s ``d - 1 - t`` pair copulas by column, each with first
///     argument the column's antidiagonal variable, as pyvinecopulib's
///     ``pair_copulas``. Fewer trees truncate the vine.
///
/// Examples
/// --------
/// >>> from prospicio.risk import PairCopula, RVineCopula
/// >>> g = PairCopula("gaussian", 0.5)
/// >>> v = RVineCopula([[2, 3, 3], [3, 2, 0], [1, 0, 0]], [[g, g], [g]])
/// >>> v.edge(1, 0)
/// (0, 2, [1])
#[pyclass(name = "RVineCopula", module = "prospicio.risk", frozen)]
pub(crate) struct PyRVineCopula {
    inner: prospicio_prob::rvine::RVineCopula,
}

#[pymethods]
impl PyRVineCopula {
    fn __reduce__<'py>(
        slf: &Bound<'py, Self>,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, pyo3::types::PyTuple>)> {
        let py = slf.py();
        let this = slf.get();
        let args = (this.matrix(), this.pairs()).into_pyobject(py)?;
        Ok((slf.get_type().into_any(), args))
    }

    #[new]
    fn new(matrix: Vec<Vec<usize>>, pairs: Vec<Vec<PyRef<'_, PyPairCopula>>>) -> PyResult<Self> {
        let pairs = pairs
            .iter()
            .map(|tree| tree.iter().map(|p| p.inner).collect())
            .collect();
        Ok(Self {
            inner: prospicio_prob::rvine::RVineCopula::new(matrix, pairs).map_err(to_py)?,
        })
    }

    /// Number of dimensions.
    #[getter]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    /// The copula as a JSON document (#1318): family ``r_vine``, its
    /// R-vine ``matrix`` as the ``matrix`` property gives it (1-based, 0 in
    /// the rows of the trees not kept), ``trunc_level`` and pair copulas,
    /// numbers bit for bit. ``copula_from_json`` reads it back to an
    /// ``RVineCopula`` that draws the same numbers.
    ///
    /// Returns
    /// -------
    /// str
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.risk import PairCopula, RVineCopula, copula_from_json
    /// >>> g = PairCopula("gaussian", 0.5)
    /// >>> v = RVineCopula([[2, 3, 3], [3, 2, 0], [1, 0, 0]], [[g, g]])
    /// >>> back = copula_from_json(v.to_json())
    /// >>> back.trunc_level, back.sample(2, seed=1) == v.sample(2, seed=1)
    /// (1, True)
    fn to_json(&self) -> String {
        self.inner.to_json()
    }

    /// The R-vine matrix (1-based).
    #[getter]
    fn matrix(&self) -> Vec<Vec<usize>> {
        self.inner.matrix()
    }

    /// The order, the antidiagonal (0-based).
    #[getter]
    fn order(&self) -> Vec<usize> {
        self.inner.order().to_vec()
    }

    /// The number of trees kept.
    #[getter]
    fn trunc_level(&self) -> usize {
        self.inner.trunc_level()
    }

    /// The number of parameters.
    #[getter]
    fn n_parameters(&self) -> usize {
        self.inner.n_parameters()
    }

    /// The pair copulas by tree and column.
    #[getter]
    fn pairs(&self) -> Vec<Vec<PyPairCopula>> {
        self.inner
            .pairs()
            .iter()
            .map(|t| t.iter().map(|&inner| PyPairCopula { inner }).collect())
            .collect()
    }

    /// Tree ``t``'s edge ``j``: its pair copula's first and second variables
    /// and the conditioning set, 0-based.
    ///
    /// Parameters
    /// ----------
    /// t, j : int
    ///
    /// Returns
    /// -------
    /// tuple of (int, int, list of int)
    fn edge(&self, t: usize, j: usize) -> PyResult<(usize, usize, Vec<usize>)> {
        if t >= self.inner.trunc_level() || j + t + 1 >= self.inner.dim() {
            return Err(PyValueError::new_err(format!(
                "no edge {j} in tree {t} of this vine"
            )));
        }
        Ok(self.inner.edge(t, j))
    }

    /// The log-density at the point ``u``.
    ///
    /// Parameters
    /// ----------
    /// u : list of float
    ///
    /// Returns
    /// -------
    /// float
    fn log_density(&self, u: Vec<f64>) -> PyResult<f64> {
        self.inner.log_density(&u).map_err(to_py)
    }

    /// The inverse Rosenblatt transform of uniforms ``w`` given by variable,
    /// as pyvinecopulib's ``inverse_rosenblatt``.
    ///
    /// Parameters
    /// ----------
    /// w : list of float
    ///
    /// Returns
    /// -------
    /// list of float
    fn inverse_rosenblatt(&self, w: Vec<f64>) -> PyResult<Vec<f64>> {
        self.inner.inverse_rosenblatt(&w).map_err(to_py)
    }

    /// ``n`` draws of uniforms; draw ``i`` uses stream ``i`` of ``seed``.
    ///
    /// Parameters
    /// ----------
    /// n : int
    /// seed : int
    ///
    /// Returns
    /// -------
    /// list of list of float
    fn sample(&self, py: Python<'_>, n: usize, seed: u64) -> Vec<Vec<f64>> {
        let c = &self.inner;
        py.detach(|| sample_rows(c, n, seed))
    }
}

/// A vine fitted by ``fit_vine`` or ``select_vine``.
#[pyclass(name = "VineFit", module = "prospicio.risk", frozen)]
pub(crate) struct PyVineFit {
    inner: prospicio_prob::vine_fit::VineFit,
}

#[pymethods]
impl PyVineFit {
    /// The fitted vine.
    #[getter]
    fn vine(&self) -> PyRVineCopula {
        PyRVineCopula {
            inner: self.inner.vine.clone(),
        }
    }

    /// The log-likelihood, the sum of the pair copulas'.
    #[getter]
    fn log_likelihood(&self) -> f64 {
        self.inner.log_likelihood
    }

    /// The number of parameters.
    #[getter]
    fn n_parameters(&self) -> usize {
        self.inner.n_parameters
    }

    /// ``2k - 2 log_likelihood``.
    #[getter]
    fn aic(&self) -> f64 {
        self.inner.aic()
    }

    /// ``k ln n - 2 log_likelihood``.
    #[getter]
    fn bic(&self) -> f64 {
        self.inner.bic()
    }

    fn __repr__(&self) -> String {
        format!(
            "VineFit(dim={}, trunc_level={}, log_likelihood={})",
            self.inner.vine.dim(),
            self.inner.vine.trunc_level(),
            self.inner.log_likelihood
        )
    }
}

fn columns(data: &[Vec<f64>]) -> PyResult<Vec<Vec<f64>>> {
    let d = data.first().map_or(0, Vec::len);
    if data.iter().any(|r| r.len() != d) {
        return Err(PyValueError::new_err(
            "every row of data needs the same number of values",
        ));
    }
    Ok((0..d)
        .map(|k| data.iter().map(|r| r[k]).collect())
        .collect())
}

/// A vine on a given R-vine matrix fitted to ``data`` tree by tree: each
/// edge's pair copula chosen as ``select_pair`` chooses, on the conditional
/// values the trees below give at their estimates, as pyvinecopulib's
/// ``Vinecop.from_data(data, controls, matrix=matrix)``.
///
/// Parameters
/// ----------
/// data : list of list of float
///     One row an observation, one column a variable, values in ``(0, 1)``
///     (take ``pseudo_observations`` of each column of raw data first).
/// matrix : list of list of int
///     The R-vine matrix, as for ``RVineCopula``.
/// families : list of str, optional
/// criterion : {"aic", "bic"}, default "aic"
/// independence_test : float, optional
/// trunc_level : int, optional
///     The number of trees to fit; all by default.
///
/// Returns
/// -------
/// VineFit
#[pyfunction]
#[pyo3(signature = (data, matrix, families = None, criterion = "aic", independence_test = None, trunc_level = None))]
pub(crate) fn fit_vine(
    py: Python<'_>,
    data: Vec<Vec<f64>>,
    matrix: Vec<Vec<usize>>,
    families: Option<Vec<String>>,
    criterion: &str,
    independence_test: Option<f64>,
    trunc_level: Option<usize>,
) -> PyResult<PyVineFit> {
    let select = prospicio_prob::vine_fit::VineSelect {
        pair: pair_select(families, criterion, independence_test)?,
        trunc_level,
    };
    let cols = columns(&data)?;
    let inner = py
        .detach(|| prospicio_prob::vine_fit::fit_vine(matrix, &cols, &select))
        .map_err(to_py)?;
    Ok(PyVineFit { inner })
}

/// A vine fitted to ``data`` with its structure chosen by Dissmann's
/// algorithm, as pyvinecopulib's ``Vinecop.from_data(data, controls)``:
/// each tree the spanning tree of largest total ``|tau|`` over the edges
/// the proximity condition allows, each edge's pair copula chosen as
/// ``select_pair`` chooses.
///
/// Parameters
/// ----------
/// data : list of list of float
///     One row an observation, values in ``(0, 1)``.
/// families : list of str, optional
/// criterion : {"aic", "bic"}, default "aic"
/// independence_test : float, optional
/// trunc_level : int, optional
///
/// Returns
/// -------
/// VineFit
///
/// Examples
/// --------
/// >>> from prospicio.risk import GaussianCopula, select_vine
/// >>> c = GaussianCopula([[1.0, 0.7, 0.5], [0.7, 1.0, 0.3], [0.5, 0.3, 1.0]])
/// >>> fit = select_vine(c.sample(2000, 1))
/// >>> a, b, given = fit.vine.edge(1, 0)
/// >>> (sorted([a, b]), given)
/// ([1, 2], [0])
#[pyfunction]
#[pyo3(signature = (data, families = None, criterion = "aic", independence_test = None, trunc_level = None))]
pub(crate) fn select_vine(
    py: Python<'_>,
    data: Vec<Vec<f64>>,
    families: Option<Vec<String>>,
    criterion: &str,
    independence_test: Option<f64>,
    trunc_level: Option<usize>,
) -> PyResult<PyVineFit> {
    let select = prospicio_prob::vine_fit::VineSelect {
        pair: pair_select(families, criterion, independence_test)?,
        trunc_level,
    };
    let cols = columns(&data)?;
    let inner = py
        .detach(|| prospicio_prob::vine_fit::select_vine(&cols, &select))
        .map_err(to_py)?;
    Ok(PyVineFit { inner })
}

/// Simulates marginals joined by a copula.
///
/// In simulation ``i``, draws uniforms from ``copula`` with stream ``i`` of
/// ``seed`` and applies each marginal's quantile function.
///
/// Parameters
/// ----------
/// copula : GaussianCopula, StudentTCopula or ArchimedeanCopula
/// marginals : list of Lognormal, Grid or Pareto-family severities
///     One per copula dimension.
/// n_sims : int
/// seed : int
/// keys : list of tuple, optional
///     One component key per marginal; defaults to ``(0,), (1,), ...``.
/// dims : list of str, default ["component"]
///
/// Returns
/// -------
/// PredictiveDistribution
///
/// Examples
/// --------
/// >>> from prospicio.distributions import Lognormal
/// >>> from prospicio.risk import GaussianCopula, simulate
/// >>> c = GaussianCopula([[1.0, 0.4], [0.4, 1.0]])
/// >>> pd = simulate(c, [Lognormal.from_mean_cv(100.0, 0.2), Lognormal.from_mean_cv(50.0, 1.0)],
/// ...               10_000, 42, keys=[("motor",), ("property",)], dims=["lob"])
/// >>> abs(pd.mean() - 150.0) < 3.0
/// True
#[pyfunction]
#[pyo3(signature = (copula, marginals, n_sims, seed, keys = None, dims = None))]
pub(crate) fn simulate(
    py: Python<'_>,
    copula: &Bound<'_, PyAny>,
    marginals: Vec<Bound<'_, PyAny>>,
    n_sims: usize,
    seed: u64,
    keys: Option<Vec<Vec<KeyArg>>>,
    dims: Option<Vec<String>>,
) -> PyResult<PyPredictiveDistribution> {
    let copula = AnyCopula::extract(copula)?;
    let marginals: Vec<prospicio_prob::SeverityDist> = marginals
        .iter()
        .map(extract_severity)
        .collect::<PyResult<_>>()?;
    let components = match keys {
        Some(keys) => keys.into_iter().map(key_from_py).collect(),
        None => (0..marginals.len())
            .map(|j| vec![prospicio_prob::KeyValue::Int(j as i64)])
            .collect(),
    };
    let dims = dims.unwrap_or_else(|| vec!["component".into()]);
    let inner = py
        .detach(|| {
            let refs: Vec<&(dyn prospicio_prob::Distribution + Sync)> = marginals
                .iter()
                .map(|m| m as &(dyn prospicio_prob::Distribution + Sync))
                .collect();
            copula::simulate(
                copula.as_copula(),
                &refs,
                dims,
                components,
                n_sims,
                seed,
                Provenance::new("copula"),
            )
        })
        .map_err(to_py)?;
    Ok(PyPredictiveDistribution { inner })
}

/// Reorders each component's draws to a target correlation (Iman-Conover).
///
/// Every component keeps exactly its own draws; only their pairing across
/// simulations changes. The correlation of the result's normal scores is
/// close to ``correlation``, and Spearman's rho close to
/// ``(6 / pi) asin(correlation / 2)``.
///
/// Parameters
/// ----------
/// pd : PredictiveDistribution
/// correlation : list of list of float
///     One row and column per component.
/// seed : int
/// dof : float, optional
///     Student t reference scores with these degrees of freedom, which give
///     more joint extremes than the default normal scores (Monograph 15,
///     section 8.2.3; ``aggregate``'s ``dof``).
/// scores : list of float, optional
///     Reference scores of your own, one per simulation, in any order.
///     Give ``dof`` or ``scores``, not both.
/// shuffle_rows : bool, default False
///     Shuffle the result's rows. Without it the first component comes
///     back sorted ascending, which matters to anything that reads the
///     rows in order or a slice of them; whole-sample statistics do not
///     notice.
///
/// Returns
/// -------
/// PredictiveDistribution
///
/// Examples
/// --------
/// >>> from prospicio.distributions import PredictiveDistribution
/// >>> from prospicio.risk import iman_conover
/// >>> rows = [[float(i), float((i * 7919) % 1000)] for i in range(1000)]
/// >>> pd = PredictiveDistribution(["lob"], [(0,), (1,)], rows)
/// >>> joined = iman_conover(pd, [[1.0, 0.7], [0.7, 1.0]], seed=3)
/// >>> sorted(joined.marginal((1,)).draws) == sorted(pd.marginal((1,)).draws)
/// True
#[pyfunction]
#[pyo3(signature = (pd, correlation, seed, *, dof = None, scores = None, shuffle_rows = false))]
pub(crate) fn iman_conover(
    py: Python<'_>,
    pd: PyRef<'_, PyPredictiveDistribution>,
    correlation: Vec<Vec<f64>>,
    seed: u64,
    dof: Option<f64>,
    scores: Option<Vec<f64>>,
    shuffle_rows: bool,
) -> PyResult<PyPredictiveDistribution> {
    let (r, _) = flatten_square(correlation)?;
    let scores = match (dof, scores) {
        (None, None) => copula::Scores::Normal,
        (Some(nu), None) => copula::Scores::StudentT(nu),
        (None, Some(s)) => copula::Scores::Given(s),
        (Some(_), Some(_)) => {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "give dof or scores, not both",
            ));
        }
    };
    let options = copula::ImanConover {
        scores,
        shuffle_rows,
    };
    let pd = &pd.inner;
    let inner = py
        .detach(|| copula::iman_conover_with(pd, &r, seed, &options))
        .map_err(to_py)?;
    Ok(PyPredictiveDistribution { inner })
}

/// The generalized Pareto distribution, as SciPy's
/// ``genpareto(c=xi, scale=beta)``.
///
/// ``P(X > x) = (1 + xi x / beta)**(-1 / xi)`` for ``x >= 0``.
///
/// Parameters
/// ----------
/// xi : float
///     Shape; moments of order ``1 / xi`` and above are infinite.
/// beta : float
///     Scale, positive.
///
/// Examples
/// --------
/// >>> from prospicio.risk import Gpd
/// >>> g = Gpd(0.5, 2.0)
/// >>> g.mean()
/// 4.0
/// >>> fit = Gpd.fit([g.quantile((i - 0.5) / 1000) for i in range(1, 1001)])
/// >>> round(fit.xi, 2), round(fit.beta, 2)
/// (0.5, 2.0)
#[pyclass(name = "Gpd", module = "prospicio.risk", frozen)]
pub(crate) struct PyGpd {
    inner: Gpd,
}

#[pymethods]
impl PyGpd {
    #[new]
    fn new(xi: f64, beta: f64) -> PyResult<Self> {
        Ok(Self {
            inner: Gpd::new(xi, beta).map_err(to_py)?,
        })
    }

    /// Maximum likelihood fit to exceedances (values over a threshold,
    /// minus the threshold).
    ///
    /// Parameters
    /// ----------
    /// exceedances : list of float
    ///     At least 3, non-negative, not all equal.
    ///
    /// Returns
    /// -------
    /// Gpd
    #[staticmethod]
    fn fit(py: Python<'_>, exceedances: Vec<f64>) -> PyResult<Self> {
        let inner = py.detach(|| Gpd::fit(&exceedances)).map_err(to_py)?;
        Ok(Self { inner })
    }

    /// Shape.
    #[getter]
    fn xi(&self) -> f64 {
        self.inner.xi()
    }

    /// Scale.
    #[getter]
    fn beta(&self) -> f64 {
        self.inner.beta()
    }

    /// Mean, ``beta / (1 - xi)``; infinite for ``xi >= 1``.
    fn mean(&self) -> f64 {
        prospicio_prob::Distribution::mean(&self.inner)
    }

    /// Distribution function.
    ///
    /// Parameters
    /// ----------
    /// x : float
    ///
    /// Returns
    /// -------
    /// float
    fn cdf(&self, x: f64) -> f64 {
        prospicio_prob::Distribution::cdf(&self.inner, x)
    }

    /// Quantile function.
    ///
    /// Parameters
    /// ----------
    /// p : float
    ///
    /// Returns
    /// -------
    /// float
    fn quantile(&self, p: f64) -> PyResult<f64> {
        prospicio_prob::Distribution::quantile(&self.inner, p).map_err(to_py)
    }

    fn __repr__(&self) -> String {
        format!("Gpd({:?}, {:?})", self.inner.xi(), self.inner.beta())
    }
}

/// A peaks-over-threshold tail: draws above a threshold modelled by a
/// fitted generalized Pareto distribution, for VaR and TVaR beyond the
/// draws.
///
/// Make one with ``PotTail.fit(draws, level)``, which takes the threshold
/// at the empirical ``level`` quantile.
///
/// Examples
/// --------
/// >>> from prospicio.distributions import Lognormal, Sampled
/// >>> from prospicio.risk import PotTail
/// >>> d = Lognormal(0.0, 1.0)
/// >>> s = Sampled([d.quantile((i - 0.5) / 100_000) for i in range(1, 100_001)])
/// >>> tail = PotTail.fit(s, 0.95)
/// >>> abs(tail.var(0.999) / d.quantile(0.999) - 1) < 0.02
/// True
#[pyclass(name = "PotTail", module = "prospicio.risk", frozen)]
pub(crate) struct PyPotTail {
    inner: PotTail,
}

#[pymethods]
impl PyPotTail {
    /// Fits a tail to the draws above their empirical ``level`` quantile.
    ///
    /// Parameters
    /// ----------
    /// draws : Sampled
    /// level : float
    ///     For example 0.95 for the top 5%.
    ///
    /// Returns
    /// -------
    /// PotTail
    #[staticmethod]
    fn fit(py: Python<'_>, draws: PyRef<'_, PySampled>, level: f64) -> PyResult<Self> {
        let s = &draws.inner;
        let inner = py.detach(|| PotTail::fit(s, level)).map_err(to_py)?;
        Ok(Self { inner })
    }

    /// Threshold ``u``.
    #[getter]
    fn threshold(&self) -> f64 {
        self.inner.threshold()
    }

    /// Share of draws above the threshold.
    #[getter]
    fn p_exceed(&self) -> f64 {
        self.inner.p_exceed()
    }

    /// The fitted GPD for the exceedances.
    #[getter]
    fn gpd(&self) -> PyGpd {
        PyGpd {
            inner: *self.inner.gpd(),
        }
    }

    /// VaR at ``p >= 1 - p_exceed``.
    ///
    /// Parameters
    /// ----------
    /// p : float
    ///
    /// Returns
    /// -------
    /// float
    fn var(&self, p: f64) -> PyResult<f64> {
        self.inner.var(p).map_err(to_py)
    }

    /// TVaR at ``p >= 1 - p_exceed``; infinite when ``xi >= 1``.
    ///
    /// Parameters
    /// ----------
    /// p : float
    ///
    /// Returns
    /// -------
    /// float
    fn tvar(&self, p: f64) -> PyResult<f64> {
        self.inner.tvar(p).map_err(to_py)
    }

    fn __repr__(&self) -> String {
        format!(
            "PotTail(threshold={:?}, p_exceed={:?}, gpd={})",
            self.inner.threshold(),
            self.inner.p_exceed(),
            self.gpd().__repr__()
        )
    }
}

/// The empirical mean-excess function ``e(u) = E[X - u | X > u]`` at each
/// threshold, linear above a threshold where a GPD fits.
///
/// Parameters
/// ----------
/// draws : list of float
/// thresholds : list of float
///
/// Returns
/// -------
/// list of (float, float, int)
///     ``(u, e(u), number of draws above u)``; ``e(u)`` is NaN when none are.
///
/// Examples
/// --------
/// >>> from prospicio.risk import mean_excess
/// >>> mean_excess([1.0, 2.0, 3.0, 4.0], [2.0])
/// [(2.0, 1.5, 2)]
#[pyfunction]
pub(crate) fn mean_excess(draws: Vec<f64>, thresholds: Vec<f64>) -> Vec<(f64, f64, usize)> {
    prospicio_prob::evt::mean_excess(&draws, &thresholds)
}

/// Threshold diagnostics for peaks over threshold: at each threshold the
/// mean excess and the generalized Pareto fitted to the exceedances, with
/// standard errors (the numbers behind ``ismev``'s ``mrl.plot`` and
/// ``gpd.fitrange``).
///
/// Above a threshold where a GPD fits, the mean excess is linear in the
/// threshold and the shape ``xi`` and modified scale ``beta - xi * u`` are
/// constant up to their sampling error: pick the lowest threshold above
/// which they are stable, then fit a :class:`PotTail` there. Standard
/// errors come from the observed information and hold for ``xi > -0.5``.
/// A threshold with too few values above it gives NaN where it cannot
/// estimate (2 for the mean excess's standard error, 3 for the GPD).
///
/// Parameters
/// ----------
/// draws : list of float
/// thresholds : list of float
///
/// Returns
/// -------
/// dict of str to list
///     Columns ``threshold``, ``n_above``, ``mean_excess``,
///     ``mean_excess_se``, ``xi``, ``xi_se``, ``beta``,
///     ``modified_scale`` and ``modified_scale_se``, one entry per
///     threshold (``pandas.DataFrame`` takes it as is).
///
/// Examples
/// --------
/// >>> from prospicio.risk import threshold_diagnostics
/// >>> d = threshold_diagnostics([1.0, 2.0, 3.0, 4.0, 5.0], [2.5])
/// >>> d["n_above"], d["mean_excess"]
/// ([3], [1.5])
#[pyfunction]
pub(crate) fn threshold_diagnostics<'py>(
    py: Python<'py>,
    draws: Vec<f64>,
    thresholds: Vec<f64>,
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    let rows = py.detach(|| prospicio_prob::evt::threshold_diagnostics(&draws, &thresholds));
    let d = pyo3::types::PyDict::new(py);
    d.set_item(
        "threshold",
        rows.iter().map(|r| r.threshold).collect::<Vec<_>>(),
    )?;
    d.set_item(
        "n_above",
        rows.iter().map(|r| r.n_above).collect::<Vec<_>>(),
    )?;
    d.set_item(
        "mean_excess",
        rows.iter().map(|r| r.mean_excess).collect::<Vec<_>>(),
    )?;
    d.set_item(
        "mean_excess_se",
        rows.iter().map(|r| r.mean_excess_se).collect::<Vec<_>>(),
    )?;
    d.set_item("xi", rows.iter().map(|r| r.xi).collect::<Vec<_>>())?;
    d.set_item("xi_se", rows.iter().map(|r| r.xi_se).collect::<Vec<_>>())?;
    d.set_item("beta", rows.iter().map(|r| r.beta).collect::<Vec<_>>())?;
    d.set_item(
        "modified_scale",
        rows.iter().map(|r| r.modified_scale).collect::<Vec<_>>(),
    )?;
    d.set_item(
        "modified_scale_se",
        rows.iter().map(|r| r.modified_scale_se).collect::<Vec<_>>(),
    )?;
    Ok(d)
}

/// Hill estimates of the tail index ``xi`` (``1 / alpha``) from the ``k``
/// largest draws, for each ``k``.
///
/// Parameters
/// ----------
/// draws : list of float
/// ks : list of int
///
/// Returns
/// -------
/// list of float
///
/// Raises
/// ------
/// ValueError
///     If a ``k`` is 0 or not below the number of draws, or the ``k + 1``
///     largest draws are not all positive.
#[pyfunction]
pub(crate) fn hill(draws: Vec<f64>, ks: Vec<usize>) -> PyResult<Vec<f64>> {
    prospicio_prob::evt::hill(&draws, &ks).map_err(to_py)
}

/// Draws with importance weights, for the estimators of an importance
/// sample (``prospicio.aggregate.simulate_events_weighted``).
///
/// The mean is ``Σ w x / Σ w``; the VaR and TVaR are those of the
/// distribution putting mass ``w_i / Σ w`` on draw ``i``. Standard errors
/// are by batch means: the draws split, in the order given, into
/// ``batches`` runs, each estimated alone. Equal weights give the plain
/// estimators.
///
/// Parameters
/// ----------
/// values : list of float
/// weights : list of float
///     One a value, non-negative, with a positive sum.
///
/// Examples
/// --------
/// >>> from prospicio.risk import WeightedSample
/// >>> s = WeightedSample([1.0, 2.0, 3.0], [1.0, 1.0, 2.0])
/// >>> s.mean, s.var(0.5), s.tvar(0.5)
/// (2.25, 2.0, 3.0)
#[pyclass(name = "WeightedSample", module = "prospicio.risk", frozen)]
pub(crate) struct PyWeightedSample {
    inner: prospicio_prob::weighted::WeightedSample,
}

#[pymethods]
impl PyWeightedSample {
    #[new]
    fn new(values: Vec<f64>, weights: Vec<f64>) -> PyResult<Self> {
        Ok(Self {
            inner: prospicio_prob::weighted::WeightedSample::new(values, weights).map_err(to_py)?,
        })
    }

    /// The self-normalised mean.
    #[getter]
    fn mean(&self) -> f64 {
        self.inner.mean()
    }

    /// The mean weight; about 1 for likelihood ratios.
    #[getter]
    fn mean_weight(&self) -> f64 {
        self.inner.mean_weight()
    }

    /// ``(Σ w)² / Σ w²``.
    #[getter]
    fn effective_sample_size(&self) -> f64 {
        self.inner.effective_sample_size()
    }

    /// The VaR at ``p``.
    fn var(&self, p: f64) -> PyResult<f64> {
        self.inner.var(p).map_err(to_py)
    }

    /// The TVaR at ``p``.
    fn tvar(&self, p: f64) -> PyResult<f64> {
        self.inner.tvar(p).map_err(to_py)
    }

    /// The standard error of ``var(p)`` by batch means.
    #[pyo3(signature = (p, batches = 20))]
    fn standard_error_var(&self, p: f64, batches: usize) -> PyResult<f64> {
        self.inner.standard_error_var(p, batches).map_err(to_py)
    }

    /// The standard error of ``tvar(p)`` by batch means.
    #[pyo3(signature = (p, batches = 20))]
    fn standard_error_tvar(&self, p: f64, batches: usize) -> PyResult<f64> {
        self.inner.standard_error_tvar(p, batches).map_err(to_py)
    }

    /// The standard error of the mean by batch means.
    #[pyo3(signature = (batches = 20))]
    fn standard_error_mean(&self, batches: usize) -> PyResult<f64> {
        self.inner.standard_error_mean(batches).map_err(to_py)
    }
}

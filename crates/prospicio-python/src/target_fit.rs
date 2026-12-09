//! `prospicio.distributions.fit_targets` and `TargetFit` (Probability
//! lane), over `prospicio_prob::target_fit`.

use std::collections::BTreeMap;

use prospicio_prob::severity_fit::Family;
use prospicio_prob::target_fit::{Statistic, Target, TargetFit, fit_targets as fit_targets_rs};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::to_py;

const NAMES: [(&str, Statistic); 5] = [
    ("mean", Statistic::Mean),
    ("std_dev", Statistic::StdDev),
    ("cv", Statistic::Cv),
    ("skewness", Statistic::Skewness),
    ("excess_kurtosis", Statistic::ExcessKurtosis),
];

fn statistic_by_name(name: &str, probability: Option<f64>) -> PyResult<Statistic> {
    if name == "quantile" {
        let p =
            probability.ok_or_else(|| PyValueError::new_err("a quantile needs its probability"))?;
        return Ok(Statistic::Quantile(p));
    }
    NAMES
        .iter()
        .find(|(n, _)| *n == name)
        .map(|(_, s)| *s)
        .ok_or_else(|| {
            PyValueError::new_err(format!(
                "statistic must be \"mean\", \"std_dev\", \"cv\", \"skewness\", \
                 \"excess_kurtosis\" or \"quantile\", got {name:?}"
            ))
        })
}

/// A severity fitted to target statistics, from ``fit_targets``: the
/// distribution, its parameters and, for each target, the fitted value
/// and its relative error.
#[pyclass(name = "TargetFit", module = "prospicio.distributions", frozen)]
pub(crate) struct PyTargetFit {
    inner: TargetFit,
}

#[pymethods]
impl PyTargetFit {
    /// The family's name.
    #[getter]
    fn family(&self) -> &'static str {
        self.inner.family().name()
    }

    /// The fitted distribution.
    #[getter]
    fn distribution(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::distributions::dist_to_py(py, self.inner.dist().clone())
    }

    /// The parameters by name.
    #[getter]
    fn parameters(&self) -> BTreeMap<&'static str, f64> {
        self.inner
            .family()
            .parameter_names()
            .iter()
            .copied()
            .zip(self.inner.parameters().iter().copied())
            .collect()
    }

    /// The minimized weighted sum of squared relative errors.
    #[getter]
    fn objective(&self) -> f64 {
        self.inner.objective()
    }

    /// Whether the simplex met its tolerance: the search stopped, which
    /// does not say that the targets are met. Read ``objective`` or the
    /// ``relative_error`` of ``rows`` for that. Targets that no member of
    /// the family meets (a Lomax has a coefficient of variation above 1) end
    /// with a large objective, converged or not.
    #[getter]
    fn converged(&self) -> bool {
        self.inner.converged()
    }

    /// One dict per target, in the order the targets went to the fit:
    /// ``statistic``, ``probability`` (None unless a quantile), ``target``,
    /// ``fitted``, ``relative_error`` and ``weight``. ``fitted`` and
    /// ``relative_error`` are NaN where ``statistic`` is, which only a
    /// target with a weight of zero can be.
    #[getter]
    fn rows<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let errors = self.inner.relative_errors();
        let rows = PyList::empty(py);
        for ((t, fitted), error) in self
            .inner
            .targets()
            .iter()
            .zip(self.inner.fitted())
            .zip(errors)
        {
            let row = PyDict::new(py);
            row.set_item("statistic", t.statistic().name())?;
            let probability = match t.statistic() {
                Statistic::Quantile(p) => Some(p),
                _ => None,
            };
            row.set_item("probability", probability)?;
            row.set_item("target", t.value())?;
            row.set_item("fitted", *fitted)?;
            row.set_item("relative_error", error)?;
            row.set_item("weight", t.weight_of())?;
            rows.append(row)?;
        }
        Ok(rows)
    }

    /// Any statistic of the fitted distribution, targeted or not; NaN where
    /// it does not exist (a moment the family lacks at these parameters) or
    /// where rounding may leave an error above 1e-6 in it: for a Weibull,
    /// Burr, Lomax or loglogistic, an excess kurtosis below a coefficient
    /// of variation of about 0.8%, a skewness below about 0.1%, and any
    /// moment of a Burr or Lomax whose ``alpha`` is above about 1e8.
    ///
    /// Parameters
    /// ----------
    /// name : {"mean", "std_dev", "cv", "skewness", "excess_kurtosis", "quantile"}
    /// probability : float, optional
    ///     The probability of a quantile.
    ///
    /// Returns
    /// -------
    /// float
    #[pyo3(signature = (name, probability = None))]
    fn statistic(&self, name: &str, probability: Option<f64>) -> PyResult<f64> {
        Ok(self.inner.statistic(statistic_by_name(name, probability)?))
    }

    fn __repr__(&self) -> String {
        format!(
            "TargetFit({}, {:?}, objective={:.6e})",
            self.inner.family().name(),
            self.inner.parameters(),
            self.inner.objective()
        )
    }
}

/// Fit of a lognormal, gamma, Weibull, Burr, Lomax, loglogistic or
/// exponential severity to target statistics, by minimizing
/// ``sum(w * ((fitted - target) / target) ** 2)``, for when there are
/// summary figures and no data. The error is relative, so a target of zero
/// is refused. At least as many targets with a positive weight as the
/// family has parameters are needed, and one of them a mean, a standard
/// deviation or a quantile, which fix the scale.
///
/// The skewness and the excess kurtosis exist in closed form for these
/// families; a candidate at which a targeted moment does not exist (a
/// Burr whose ``alpha * gamma`` is at most 3 has no skewness) is not a fit,
/// and neither is one at which rounding may leave an error above 1e-6 in a
/// targeted statistic (``TargetFit.statistic``). The fit that is returned
/// need not meet the targets: read ``TargetFit.objective`` and
/// ``TargetFit.rows``.
///
/// Parameters
/// ----------
/// family : {"lognormal", "gamma", "weibull", "burr", "lomax", "loglogistic", "exponential"}
/// mean, std_dev, cv : float, optional
///     Positive targets: the mean, the standard deviation and the
///     coefficient of variation.
/// skewness, excess_kurtosis : float, optional
///     Targets, not zero.
/// quantiles : dict of float to float, optional
///     Positive targets by probability, strictly between 0 and 1.
/// weights : dict, optional
///     A weight (not negative, 1 by default) by statistic name (``"mean"``,
///     ``"std_dev"``, ``"cv"``, ``"skewness"``, ``"excess_kurtosis"``) or,
///     for a quantile, by its probability. A key that names no target is an
///     error.
/// start : list of float, optional
///     Starting parameters in the family's order, tried before the starts
///     built from the targets.
///
/// Returns
/// -------
/// TargetFit
///
/// Examples
/// --------
/// A lognormal with mean 100 and coefficient of variation 1 has skewness 4:
///
/// >>> from prospicio.distributions import fit_targets
/// >>> fit = fit_targets("lognormal", mean=100.0, cv=1.0)
/// >>> round(fit.statistic("skewness"), 6)
/// 4.0
#[pyfunction]
#[pyo3(signature = (family, *, mean = None, std_dev = None, cv = None, skewness = None,
    excess_kurtosis = None, quantiles = None, weights = None, start = None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn fit_targets(
    py: Python<'_>,
    family: &str,
    mean: Option<f64>,
    std_dev: Option<f64>,
    cv: Option<f64>,
    skewness: Option<f64>,
    excess_kurtosis: Option<f64>,
    quantiles: Option<&Bound<'_, PyDict>>,
    weights: Option<&Bound<'_, PyDict>>,
    start: Option<Vec<f64>>,
) -> PyResult<PyTargetFit> {
    let family = Family::from_name(family).map_err(to_py)?;
    let mut targets: Vec<Target> = [
        (Statistic::Mean, mean),
        (Statistic::StdDev, std_dev),
        (Statistic::Cv, cv),
        (Statistic::Skewness, skewness),
        (Statistic::ExcessKurtosis, excess_kurtosis),
    ]
    .into_iter()
    .filter_map(|(s, v)| v.map(|v| Target::new(s, v)))
    .collect();
    if let Some(q) = quantiles {
        let mut pairs: Vec<(f64, f64)> = q
            .iter()
            .map(|(k, v)| Ok((k.extract::<f64>()?, v.extract::<f64>()?)))
            .collect::<PyResult<_>>()?;
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        targets.extend(
            pairs
                .into_iter()
                .map(|(p, v)| Target::new(Statistic::Quantile(p), v)),
        );
    }
    if let Some(w) = weights {
        for (key, value) in w.iter() {
            let weight: f64 = value.extract()?;
            let statistic = if let Ok(name) = key.extract::<String>() {
                statistic_by_name(&name, None).map_err(|_| {
                    PyValueError::new_err(format!(
                        "weights keys must be \"mean\", \"std_dev\", \"cv\", \"skewness\", \
                         \"excess_kurtosis\" or the probability of a quantile, got {name:?}"
                    ))
                })?
            } else {
                Statistic::Quantile(key.extract::<f64>()?)
            };
            let target = targets
                .iter_mut()
                .find(|t| t.statistic() == statistic)
                .ok_or_else(|| {
                    PyValueError::new_err(format!("weights names {key}, which is no target"))
                })?;
            *target = target.weight(weight);
        }
    }
    let inner = py
        .detach(|| fit_targets_rs(family, &targets, start.as_deref()))
        .map_err(to_py)?;
    Ok(PyTargetFit { inner })
}

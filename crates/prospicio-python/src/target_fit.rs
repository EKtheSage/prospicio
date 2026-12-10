//! `prospicio.distributions.fit_targets` and `TargetFit` (Probability
//! lane), over `prospicio_prob::target_fit`.

use std::collections::BTreeMap;

use prospicio_prob::severity_fit::Family;
use prospicio_prob::target_fit::{
    Statistic, Target, TargetFit, Wrapper, fit_targets as fit_targets_rs, fit_targets_wrapped,
};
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

/// One term of a wrapper, or an error that names the wrapper's kind.
fn term<'py>(wrapper: &Bound<'py, PyDict>, kind: &str, name: &str) -> PyResult<Bound<'py, PyAny>> {
    wrapper
        .get_item(name)?
        .ok_or_else(|| PyValueError::new_err(format!("a wrapper of kind {kind:?} needs {name:?}")))
}

/// The wrappers of ``fit_targets``: a list of dicts, each with ``"kind"``
/// and that kind's terms.
fn wrappers_from_py(wrappers: Option<&Bound<'_, PyList>>) -> PyResult<Vec<Wrapper>> {
    let Some(wrappers) = wrappers else {
        return Ok(vec![]);
    };
    wrappers
        .iter()
        .map(|item| {
            let wrapper = item.cast::<PyDict>().map_err(|_| {
                PyValueError::new_err("wrappers must be a list of dicts, each with \"kind\"")
            })?;
            let kind: String = wrapper
                .get_item("kind")?
                .ok_or_else(|| PyValueError::new_err("a wrapper needs \"kind\""))?
                .extract()?;
            let (built, terms): (Wrapper, [&str; 2]) = match kind.as_str() {
                "truncated" => (
                    Wrapper::Truncated {
                        lower: term(wrapper, &kind, "lower")?.extract()?,
                        upper: term(wrapper, &kind, "upper")?.extract()?,
                    },
                    ["lower", "upper"],
                ),
                "affine" => (
                    Wrapper::Affine {
                        scale: term(wrapper, &kind, "scale")?.extract()?,
                        shift: term(wrapper, &kind, "shift")?.extract()?,
                    },
                    ["scale", "shift"],
                ),
                "policy_limits" => (
                    Wrapper::PolicyLimits {
                        limits: term(wrapper, &kind, "limits")?.extract()?,
                        weights: term(wrapper, &kind, "weights")?.extract()?,
                    },
                    ["limits", "weights"],
                ),
                other => {
                    return Err(PyValueError::new_err(format!(
                        "a wrapper's kind must be \"truncated\", \"affine\" or \
                         \"policy_limits\", got {other:?}"
                    )));
                }
            };
            for key in wrapper.keys() {
                let key: String = key.extract()?;
                if key != "kind" && !terms.contains(&key.as_str()) {
                    return Err(PyValueError::new_err(format!(
                        "a wrapper of kind {kind:?} takes {:?} and {:?}, not {key:?}",
                        terms[0], terms[1]
                    )));
                }
            }
            Ok(built)
        })
        .collect()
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

    /// The fitted distribution, whose statistics the targets are: the
    /// fitted member of the family under the wrappers, or that member
    /// itself when there are none.
    #[getter]
    fn distribution(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::distributions::dist_to_py(py, self.inner.dist().clone())
    }

    /// The fitted member of the family, before the wrappers: the same as
    /// ``distribution`` when there are none.
    #[getter]
    fn inner(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::distributions::dist_to_py(py, self.inner.inner().clone())
    }

    /// The wrappers as they went to the fit, in their order: a list of
    /// dicts with ``kind`` and that kind's terms. Empty when there are
    /// none.
    #[getter]
    fn wrappers<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let wrappers = PyList::empty(py);
        for wrapper in self.inner.wrappers() {
            let item = PyDict::new(py);
            item.set_item("kind", wrapper.kind())?;
            match wrapper {
                Wrapper::Truncated { lower, upper } => {
                    item.set_item("lower", lower)?;
                    item.set_item("upper", upper)?;
                }
                Wrapper::Affine { scale, shift } => {
                    item.set_item("scale", scale)?;
                    item.set_item("shift", shift)?;
                }
                Wrapper::PolicyLimits { limits, weights } => {
                    item.set_item("limits", limits.clone())?;
                    item.set_item("weights", weights.clone())?;
                }
                _ => {}
            }
            wrappers.append(item)?;
        }
        Ok(wrappers)
    }

    /// The parameters of the fitted member of the family, by name.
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
    /// moment of a Burr or Lomax whose ``alpha`` is above about 1e8. Under
    /// wrappers it is the statistic of the wrapped loss, the skewness and
    /// the excess kurtosis as the distribution's ``skewness()`` and
    /// ``excess_kurtosis()`` give them.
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
/// With ``wrappers`` the family stands under a truncation to a window, a
/// scale and a shift or policy limits, whose terms are given and stay as
/// they are: the targets are then statistics of the wrapped loss (the mean
/// and a percentile of losses above a deductible and capped at a limit,
/// say) and the fit estimates the family's parameters inside the wrappers.
/// Under a truncation or policy limits the skewness and the excess
/// kurtosis integrate the survival function at every candidate. A candidate
/// under which a truncation's window holds less than about 1e-8 of the
/// probability on its side of the candidate's median keeps too few digits
/// and is not a fit; the fit fails if every start is one, and the narrower
/// the window, the longer the fit.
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
/// wrappers : list of dict, optional
///     Fixed wrappers, applied to the family in the order given. Each is a
///     dict with ``"kind"`` and that kind's terms:
///     ``{"kind": "truncated", "lower": ..., "upper": ...}`` (the loss
///     given ``lower < X <= upper``, as ``Truncated``; ``upper`` may be
///     ``inf``), ``{"kind": "affine", "scale": ..., "shift": ...}``
///     (``scale * X + shift``, as ``Affine``; the shift may be negative,
///     and the mean and quantile targets stay positive under it) and
///     ``{"kind": "policy_limits", "limits": [...], "weights": [...]}``
///     (``min(X, L)`` with the limit drawn by weight, as ``PolicyLimits``).
///
/// Returns
/// -------
/// TargetFit
///
/// Raises
/// ------
/// ValueError
///     For an invalid target or wrapper (a window that has no probability,
///     weights that do not match the limits), before any fitting, and when
///     no start has a finite objective.
///
/// Examples
/// --------
/// A lognormal with mean 100 and coefficient of variation 1 has skewness 4:
///
/// >>> from prospicio.distributions import fit_targets
/// >>> fit = fit_targets("lognormal", mean=100.0, cv=1.0)
/// >>> round(fit.statistic("skewness"), 6)
/// 4.0
///
/// Losses capped at 250 with a mean of 100 after the cap: the exponential
/// before the cap has a larger mean, and the fitted distribution is the
/// capped one.
///
/// >>> cap = {"kind": "policy_limits", "limits": [250.0], "weights": [1.0]}
/// >>> fit = fit_targets("exponential", mean=100.0, wrappers=[cap])
/// >>> round(fit.distribution.mean(), 6)
/// 100.0
/// >>> fit.inner.mean() > 100.0
/// True
#[pyfunction]
#[pyo3(signature = (family, *, mean = None, std_dev = None, cv = None, skewness = None,
    excess_kurtosis = None, quantiles = None, weights = None, start = None, wrappers = None))]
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
    wrappers: Option<&Bound<'_, PyList>>,
) -> PyResult<PyTargetFit> {
    let wrappers = wrappers_from_py(wrappers)?;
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
        .detach(|| {
            if wrappers.is_empty() {
                fit_targets_rs(family, &targets, start.as_deref())
            } else {
                fit_targets_wrapped(family, &wrappers, &targets, start.as_deref())
            }
        })
        .map_err(to_py)?;
    Ok(PyTargetFit { inner })
}

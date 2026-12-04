//! Models lane: the Bayesian logistic credibility fit
//! (`prospicio_bayes::credibility::BayesLogisticCredibility`, issue #1236),
//! exported under `prospicio.credibility`.

use prospicio_bayes::credibility::{
    AccountPosterior, BayesLogisticCredibility, BayesLogisticCredibilityFit, ConservativeRate,
    LooComparison, ParameterInterval, RowIntervals, Sampler, SamplerDiagnostics,
};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString};

use crate::arrays::Vector;
use crate::distributions::PyPredictiveDistribution;
use crate::logistic_credibility::{
    PyExperiencePanel, PyLogisticCredibility, PyLogisticCredibilityFit, components_dict,
    coverage_dict, predictive_dict,
};
use crate::models::{PyElpd, summary_dicts};
use crate::to_py;

fn row_intervals_dict<'py>(py: Python<'py>, r: &RowIntervals) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("mean", &r.mean)?;
    d.set_item("sd", &r.sd)?;
    d.set_item("lower", &r.lower)?;
    d.set_item("upper", &r.upper)?;
    Ok(d)
}

fn account_posterior_dict<'py>(
    py: Python<'py>,
    a: &AccountPosterior,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("level", a.level)?;
    d.set_item("rows", &a.rows)?;
    d.set_item("accounts", &a.accounts)?;
    d.set_item("periods", &a.periods)?;
    d.set_item("z", row_intervals_dict(py, &a.z)?)?;
    d.set_item("decay", row_intervals_dict(py, &a.decay)?)?;
    d.set_item("rate", row_intervals_dict(py, &a.rate)?)?;
    d.set_item("absolute_rate", row_intervals_dict(py, &a.absolute_rate)?)?;
    d.set_item("plug_in_absolute_rate", &a.plug_in_absolute_rate)?;
    Ok(d)
}

fn conservative_dict<'py>(py: Python<'py>, c: &ConservativeRate) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("q", c.q)?;
    d.set_item("rows", &c.rows)?;
    d.set_item("rate", &c.rate)?;
    d.set_item("absolute_rate", &c.absolute_rate)?;
    Ok(d)
}

fn interval_dict<'py>(py: Python<'py>, p: &ParameterInterval) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("name", &p.name)?;
    d.set_item("mean", p.mean)?;
    d.set_item("median", p.median)?;
    d.set_item("lower", p.lower)?;
    d.set_item("upper", p.upper)?;
    d.set_item("level", p.level)?;
    Ok(d)
}

fn diagnostics_dict<'py>(py: Python<'py>, s: &SamplerDiagnostics) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("divergences", &s.divergences)?;
    d.set_item("max_rhat", s.max_rhat)?;
    d.set_item("min_ess_bulk", s.min_ess_bulk)?;
    d.set_item("min_ess_tail", s.min_ess_tail)?;
    d.set_item("n_draws", s.n_draws)?;
    Ok(d)
}

fn comparison_dict<'py>(py: Python<'py>, c: &LooComparison) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("elpd_diff", c.elpd_diff)?;
    d.set_item("se", c.se)?;
    d.set_item("ratio", c.ratio)?;
    d.set_item("n", c.n)?;
    Ok(d)
}

/// Logistic credibility (Morris 2026) sampled with NUTS: the joint model of
/// :class:`LogisticCredibility` (same likelihood, case weights and analytic
/// gradient) with its normal priors, started from the MAP fit of the model
/// without box bounds (the brms fit has none), so the start is the
/// posterior mode.
///
/// Priors are required on every free complement, ``Z`` and decay
/// coefficient; only the dispersion may stay flat on its log scale. With
/// ``weight_exponent != 0`` the weighted likelihood is a pseudo-likelihood
/// and the posterior a pseudo-posterior, as in the paper.
///
/// Parameters
/// ----------
/// model : LogisticCredibility
///     The joint model, with priors (``priors="listing_2"`` is the
///     paper's). Every sampled coefficient needs a prior; the gamma's and
///     Tweedie's ``log_shape`` may be left flat, the negative binomial's
///     size may not (a proper prior, normal or ``log_shape_gamma``, or a
///     fixed value). The MAP fit the chains start from must converge. Its
///     bounds are not used.
/// chains, tune, draws : int
///     Chains, warm-up and kept draws per chain (default the paper's 4,
///     1000 and 1000).
/// seed : int
///     Chain ``c`` takes stream ``c`` of the seed (default 48).
/// target_accept : float
///     Step-size adaptation target (default 0.97, the paper's
///     ``adapt_delta``).
/// max_depth : int
///     Largest tree depth (default 10).
///
/// Examples
/// --------
/// >>> from prospicio.credibility import (BayesLogisticCredibility,
/// ...     ExperiencePanel, LogisticCredibility)
/// >>> acc = [f"A{a}" for a in range(12) for t in range(6)]
/// >>> per = [2000 + t for a in range(12) for t in range(6)]
/// >>> expo = [10.0 * (1 + a) for a in range(12) for t in range(6)]
/// >>> ratio = [0.6 + 0.02 * a + 0.05 * (((a * 7 + t * 3) % 5) - 2)
/// ...          for a in range(12) for t in range(6)]
/// >>> train = [t < 5 for a in range(12) for t in range(6)]
/// >>> panel = ExperiencePanel(acc, per, expo, ratio, train, max_lags=3)
/// >>> spec = BayesLogisticCredibility(
/// ...     LogisticCredibility(priors="listing_2"), chains=2, tune=200, draws=200, seed=1)
/// >>> fit = spec.fit(panel)
/// >>> held = [t == 2005 for t in per]
/// >>> post = fit.account_posterior(panel, rows=held, level=0.95)
/// >>> len(post["rows"])
/// 12
#[pyclass(
    name = "BayesLogisticCredibility",
    module = "prospicio.credibility",
    frozen
)]
pub(crate) struct PyBayesLogisticCredibility {
    model: PyLogisticCredibility,
    sampler: Sampler,
}

#[pymethods]
impl PyBayesLogisticCredibility {
    #[new]
    #[pyo3(signature = (
        model,
        chains = 4,
        tune = 1000,
        draws = 1000,
        seed = 48,
        target_accept = 0.97,
        max_depth = 10,
    ))]
    fn new(
        model: &PyLogisticCredibility,
        chains: usize,
        tune: usize,
        draws: usize,
        seed: u64,
        target_accept: f64,
        max_depth: u64,
    ) -> PyResult<Self> {
        let sampler = Sampler {
            chains,
            tune,
            draws,
            seed,
            target_accept,
            max_depth,
        };
        sampler.validate().map_err(to_py)?;
        Ok(Self {
            model: model.clone(),
            sampler,
        })
    }

    /// Morris (2026), Listing 2: the gamma likelihood with constant shape,
    /// a decay rate per exposure tercile, ``weight_exponent=1``, the
    /// ``"listing_2"`` priors (with brms's default ``Gamma(0.01, 0.01)`` on
    /// the shape ``exp(log_shape)``), and the paper's sampler unless the
    /// arguments say otherwise. The panel needs three exposure bands.
    #[staticmethod]
    #[pyo3(signature = (
        chains = 4,
        tune = 1000,
        draws = 1000,
        seed = 48,
        target_accept = 0.97,
        max_depth = 10,
    ))]
    fn paper(
        py: Python<'_>,
        chains: usize,
        tune: usize,
        draws: usize,
        seed: u64,
        target_accept: f64,
        max_depth: u64,
    ) -> PyResult<Self> {
        let priors = PyString::new(py, "listing_2");
        let model = PyLogisticCredibility::paper_model(priors.as_any())?;
        Self::new(&model, chains, tune, draws, seed, target_accept, max_depth)
    }

    /// The joint model.
    #[getter]
    fn model(&self) -> PyLogisticCredibility {
        self.model.clone()
    }

    /// The NUTS settings as a dict.
    #[getter]
    fn sampler<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("chains", self.sampler.chains)?;
        d.set_item("tune", self.sampler.tune)?;
        d.set_item("draws", self.sampler.draws)?;
        d.set_item("seed", self.sampler.seed)?;
        d.set_item("target_accept", self.sampler.target_accept)?;
        d.set_item("max_depth", self.sampler.max_depth)?;
        Ok(d)
    }

    /// Fit on the panel's training rows with positive exposure: the MAP fit
    /// of the unbounded model, then NUTS from it.
    ///
    /// Parameters
    /// ----------
    /// panel : ExperiencePanel
    /// fixed_complement : array-like of float, optional
    ///     Complement per panel row, required for ``complement="fixed"``.
    ///
    /// Returns
    /// -------
    /// BayesLogisticCredibilityFit
    #[pyo3(signature = (panel, fixed_complement = None))]
    fn fit(
        &self,
        py: Python<'_>,
        panel: &PyExperiencePanel,
        fixed_complement: Option<Vector<'_>>,
    ) -> PyResult<PyBayesLogisticCredibilityFit> {
        let model = self
            .model
            .build(&panel.inner, fixed_complement.map(Vector::into_vec))?;
        let spec = BayesLogisticCredibility::new(model).sampler(self.sampler);
        let inner = py.detach(|| spec.fit(&panel.inner)).map_err(to_py)?;
        Ok(PyBayesLogisticCredibilityFit { inner })
    }

    fn __repr__(&self) -> String {
        format!(
            "BayesLogisticCredibility({}, chains={}, tune={}, draws={}, seed={})",
            self.model.repr(),
            self.sampler.chains,
            self.sampler.tune,
            self.sampler.draws,
            self.sampler.seed
        )
    }
}

/// A fitted :class:`BayesLogisticCredibility`: posterior draws and
/// diagnostics, each row's posterior of ``Z``, the decay rate and the rate,
/// the conservative rate ``R*(q)``, the posterior predictive, PSIS-LOO and
/// the comparison of two fits.
#[pyclass(
    name = "BayesLogisticCredibilityFit",
    module = "prospicio.credibility",
    frozen
)]
pub(crate) struct PyBayesLogisticCredibilityFit {
    inner: BayesLogisticCredibilityFit,
}

#[pymethods]
impl PyBayesLogisticCredibilityFit {
    /// The MAP fit the chains started from (the posterior mode).
    #[getter]
    fn map(&self) -> PyLogisticCredibilityFit {
        PyLogisticCredibilityFit {
            inner: self.inner.map().clone(),
        }
    }

    /// The log posterior at the MAP fit.
    #[getter]
    fn map_log_density(&self) -> f64 {
        self.inner.map_log_density()
    }

    /// Every parameter's name, fixed ones included.
    #[getter]
    fn names(&self) -> Vec<String> {
        self.inner.names().to_vec()
    }

    /// Names of the sampled parameters (the columns of :attr:`draws`).
    #[getter]
    fn free_names(&self) -> Vec<String> {
        self.inner.free_names().to_vec()
    }

    /// Posterior draws of the sampled parameters on the model's scales, one
    /// list per draw (chain-major).
    #[getter]
    fn draws(&self) -> Vec<Vec<f64>> {
        let d = self.inner.draws();
        (0..d.n_draws()).map(|k| d.draw(k).to_vec()).collect()
    }

    /// Chains.
    #[getter]
    fn chains(&self) -> usize {
        self.inner.draws().chains()
    }

    /// Posterior mean of every parameter (fixed ones at their values).
    #[getter]
    fn posterior_mean(&self) -> Vec<f64> {
        self.inner.posterior_mean()
    }

    /// Divergent transitions over all chains.
    #[getter]
    fn divergences(&self) -> usize {
        self.inner.divergences()
    }

    /// Posterior summaries of the sampled parameters: dicts with ``name``,
    /// ``mean``, ``sd``, ``q05``, ``q50``, ``q95``, ``rhat``, ``ess_bulk``
    /// and ``ess_tail``.
    fn summary<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        summary_dicts(py, self.inner.summary().map_err(to_py)?)
    }

    /// Divergences per chain, the largest R̂ and the smallest bulk and tail
    /// ESS, as a dict.
    fn diagnostics<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        diagnostics_dict(py, &self.inner.diagnostics().map_err(to_py)?)
    }

    /// Equal-tailed intervals of each sampled parameter, then of the decay
    /// rates on their natural scale (``lambda``, ``lambda.band:<label>``)
    /// when the decay design has only an intercept and band columns.
    #[pyo3(signature = (level = 0.95))]
    fn intervals<'py>(&self, py: Python<'py>, level: f64) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.inner
            .intervals(level)
            .map_err(to_py)?
            .iter()
            .map(|p| interval_dict(py, p))
            .collect()
    }

    /// Components of every row of ``panel`` at the posterior mean
    /// parameters (the companion code's plug-in prediction), as
    /// :meth:`LogisticCredibility.components` gives them.
    #[pyo3(signature = (panel, fixed_complement = None))]
    fn plug_in<'py>(
        &self,
        py: Python<'py>,
        panel: &PyExperiencePanel,
        fixed_complement: Option<Vector<'_>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let fc = fixed_complement.map(Vector::into_vec);
        let c = py
            .detach(|| self.inner.plug_in(&panel.inner, fc.as_deref()))
            .map_err(to_py)?;
        components_dict(py, &c)
    }

    /// Each chosen row's posterior of ``z``, ``decay``, ``rate`` and
    /// ``absolute_rate`` (dicts of ``mean``, ``sd``, ``lower``, ``upper``)
    /// at nominal coverage ``level``, with ``rows``, ``accounts``,
    /// ``periods`` and the plug-in absolute rate.
    ///
    /// Parameters
    /// ----------
    /// panel : ExperiencePanel
    ///     The training panel or one scored with its standardisation.
    /// rows : list of bool, optional
    ///     The rows to summarise (default all).
    /// level : float
    /// fixed_complement : array-like of float, optional
    #[pyo3(signature = (panel, rows = None, level = 0.95, fixed_complement = None))]
    fn account_posterior<'py>(
        &self,
        py: Python<'py>,
        panel: &PyExperiencePanel,
        rows: Option<Vec<bool>>,
        level: f64,
        fixed_complement: Option<Vector<'_>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let fc = fixed_complement.map(Vector::into_vec);
        let a = py
            .detach(|| {
                self.inner
                    .account_posterior(&panel.inner, rows.as_deref(), level, fc.as_deref())
            })
            .map_err(to_py)?;
        account_posterior_dict(py, &a)
    }

    /// The conservative rate ``R*(q)`` of each chosen row: the ``q``
    /// quantile of its rate's posterior (Morris 2026, equation 9), as a dict
    /// with ``q``, ``rows``, ``rate`` (modelling scale) and
    /// ``absolute_rate``.
    #[pyo3(signature = (panel, q = 0.95, rows = None, fixed_complement = None))]
    fn conservative_rate<'py>(
        &self,
        py: Python<'py>,
        panel: &PyExperiencePanel,
        q: f64,
        rows: Option<Vec<bool>>,
        fixed_complement: Option<Vector<'_>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let fc = fixed_complement.map(Vector::into_vec);
        let c = py
            .detach(|| {
                self.inner
                    .conservative_rate(&panel.inner, q, rows.as_deref(), fc.as_deref())
            })
            .map_err(to_py)?;
        conservative_dict(py, &c)
    }

    /// The posterior predictive distribution of each chosen row's outcome
    /// (the response for the gamma and Tweedie, the count for the count
    /// families), keyed by account and period, with parameter and process
    /// uncertainty.
    #[pyo3(signature = (panel, rows = None, n_sims = 10_000, seed = 0, fixed_complement = None))]
    fn predictive(
        &self,
        py: Python<'_>,
        panel: &PyExperiencePanel,
        rows: Option<Vec<bool>>,
        n_sims: usize,
        seed: u64,
        fixed_complement: Option<Vector<'_>>,
    ) -> PyResult<PyPredictiveDistribution> {
        let fc = fixed_complement.map(Vector::into_vec);
        let inner = py
            .detach(|| {
                self.inner
                    .predictive(&panel.inner, rows.as_deref(), n_sims, seed, fc.as_deref())
            })
            .map_err(to_py)?;
        Ok(PyPredictiveDistribution { inner })
    }

    /// Each row's posterior predictive interval (one outcome per posterior
    /// draw), as :meth:`LogisticCredibilityFit.predictive` returns its
    /// plug-in intervals.
    #[pyo3(signature = (panel, level = 0.95, seed = 0, fixed_complement = None))]
    fn predictive_intervals<'py>(
        &self,
        py: Python<'py>,
        panel: &PyExperiencePanel,
        level: f64,
        seed: u64,
        fixed_complement: Option<Vector<'_>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let fc = fixed_complement.map(Vector::into_vec);
        let p = py
            .detach(|| {
                self.inner
                    .predictive_intervals(&panel.inner, level, seed, fc.as_deref())
            })
            .map_err(to_py)?;
        predictive_dict(py, &p)
    }

    /// Coverage of the posterior predictive intervals on the rows where
    /// ``rows`` is true, overall and by exposure band.
    #[pyo3(signature = (panel, rows, level = 0.95, seed = 0, fixed_complement = None))]
    fn coverage<'py>(
        &self,
        py: Python<'py>,
        panel: &PyExperiencePanel,
        rows: Vec<bool>,
        level: f64,
        seed: u64,
        fixed_complement: Option<Vector<'_>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let fc = fixed_complement.map(Vector::into_vec);
        let c = py
            .detach(|| {
                self.inner
                    .coverage(&panel.inner, &rows, level, seed, fc.as_deref())
            })
            .map_err(to_py)?;
        coverage_dict(py, &c)
    }

    /// The weighted pointwise log-likelihood of the estimation rows, one
    /// list per draw.
    #[getter]
    fn log_likelihood(&self) -> Vec<Vec<f64>> {
        let (ll, n) = self.inner.log_likelihood();
        ll.chunks(n).map(<[f64]>::to_vec).collect()
    }

    /// The estimation rows as ``(account, period)`` pairs, in the order of
    /// :attr:`log_likelihood`.
    #[getter]
    fn estimation_rows(&self) -> Vec<(String, i64)> {
        self.inner.estimation_rows().to_vec()
    }

    /// PSIS-LOO on the weighted pointwise log-likelihood (observation-level,
    /// so optimistic for panel data).
    fn loo(&self, py: Python<'_>) -> PyResult<PyElpd> {
        let l = py.detach(|| self.inner.loo()).map_err(to_py)?;
        Ok(PyElpd::from_loo(l))
    }

    /// The PSIS-LOO comparison with ``other`` on the same estimation rows,
    /// outcomes (the scored counts or ratios, matched after aligning the
    /// account and period keys) and case weights: ``elpd_diff`` (this minus
    /// other), ``se``, ``ratio`` and ``n``.
    fn compare<'py>(
        &self,
        py: Python<'py>,
        other: &PyBayesLogisticCredibilityFit,
    ) -> PyResult<Bound<'py, PyDict>> {
        let c = py
            .detach(|| self.inner.compare(&other.inner))
            .map_err(to_py)?;
        comparison_dict(py, &c)
    }

    fn __repr__(&self) -> String {
        format!(
            "BayesLogisticCredibilityFit({} parameters, {} draws, {} divergences)",
            self.inner.free_names().len(),
            self.inner.draws().n_draws(),
            self.inner.divergences()
        )
    }
}

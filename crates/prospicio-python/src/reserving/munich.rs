//! The Munich chain ladder, `MunichChainLadder`.

use super::*;
use prospicio_prob::Distribution as _;

/// The Munich chain ladder (Quarg and Mack 2004): paid and incurred
/// developed together, each factor corrected by how far the origin's
/// paid-to-incurred ratio sits from its average at that age, as R
/// ChainLadder's ``MunichChainLadder`` and chainladder-python's
/// ``MunichAdjustment`` (``docs/design/reserving-v02.md``, decision 33).
///
/// Each column has Mack's volume-weighted model; the slopes ``lambda_paid``
/// and ``lambda_incurred`` of its link-ratio residuals on the ratio
/// residuals set the correction. With both 0 the projections are the two
/// separate chain ladders.
///
/// Parameters
/// ----------
/// sigma_interpolation_paid : str, default "log-linear"
///     How the paid column's unestimable sigma is filled in (R's
///     ``est.sigmaP``): ``"log-linear"`` or ``"mack"``. R's default call
///     falls back to ``"mack"`` with a warning when its log-linear model
///     is poor (as on its ``MCLpaid``); prospicio does not, so give
///     ``"mack"`` to match it there.
/// sigma_interpolation_incurred : str, default "log-linear"
///     The same for incurred (R's ``est.sigmaI``).
/// tail_paid : float or tail estimator, optional
///     The paid tail (R's ``tailP``), as ``Mack``'s ``tail``; none by
///     default.
/// tail_incurred : float or tail estimator, optional
///     The incurred tail (R's ``tailI``).
/// terminal_sigmas : tuple of float, optional
///     Fixed paid and incurred sigmas, in that order, for the final
///     development link. Requires one observed ratio there and no tails.
///     For example, ``(0.1, 0.1)`` reproduces the rounded Lloyd's
///     Munich point estimates of Liu and Verrall (2010), Table 8.
///
/// Examples
/// --------
/// >>> from prospicio.reserving import MunichChainLadder, Triangle
/// >>> tri = Triangle.from_long(
/// ...     [2020] * 4 + [2021] * 3 + [2022] * 2 + [2023],
/// ...     [12, 24, 36, 48, 12, 24, 36, 12, 24, 12],
/// ...     {
/// ...         "paid": [100.0, 150.0, 165.0, 170.0, 110.0, 170.0, 180.0, 120.0, 175.0, 130.0],
/// ...         "incurred": [160.0, 175.0, 172.0, 171.0, 150.0, 190.0, 185.0, 200.0, 185.0, 210.0],
/// ...     },
/// ... )
/// >>> fit = MunichChainLadder().fit(tri, "paid", "incurred")
/// >>> fit.ultimate_paid[0]
/// 170.0
#[pyclass(name = "MunichChainLadder", module = "prospicio.reserving", frozen)]
pub(crate) struct PyMunichChainLadder {
    inner: MunichChainLadder,
    terminal_sigmas: Option<(f64, f64)>,
}

fn terminal_repr(pair: Option<(f64, f64)>) -> String {
    pair.map(|s| format!(", terminal_sigmas={s:?}"))
        .unwrap_or_default()
}

#[pymethods]
impl PyMunichChainLadder {
    /// Fixed final paid and incurred sigmas, or None for interpolation.
    #[getter]
    fn terminal_sigmas(&self) -> Option<(f64, f64)> {
        self.terminal_sigmas
    }

    #[new]
    #[pyo3(signature = (
        sigma_interpolation_paid = "log-linear",
        sigma_interpolation_incurred = "log-linear",
        tail_paid = None,
        tail_incurred = None,
        *, terminal_sigmas = None,
    ))]
    fn new(
        sigma_interpolation_paid: &str,
        sigma_interpolation_incurred: &str,
        tail_paid: Option<&Bound<'_, PyAny>>,
        tail_incurred: Option<&Bound<'_, PyAny>>,
        terminal_sigmas: Option<(f64, f64)>,
    ) -> PyResult<Self> {
        let dev = |name: &str| -> PyResult<Development> {
            Ok(Development {
                sigma_interpolation: sigma_interpolation(name)?,
                ..Default::default()
            })
        };
        Ok(Self {
            terminal_sigmas,
            inner: MunichChainLadder {
                paid: dev(sigma_interpolation_paid)?,
                incurred: dev(sigma_interpolation_incurred)?,
                tail_paid: tail_arg(tail_paid)?,
                tail_incurred: tail_arg(tail_incurred)?,
            },
        })
    }

    /// How the paid column's unestimable sigma is filled in.
    #[getter]
    fn sigma_interpolation_paid(&self) -> &'static str {
        sigma_interpolation_name(self.inner.paid.sigma_interpolation)
    }

    /// How the incurred column's unestimable sigma is filled in.
    #[getter]
    fn sigma_interpolation_incurred(&self) -> &'static str {
        sigma_interpolation_name(self.inner.incurred.sigma_interpolation)
    }

    /// The paid tail: a constant factor as a number, otherwise its
    /// estimator.
    #[getter]
    fn tail_paid<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        tail_object(py, &self.inner.tail_paid)
    }

    /// The incurred tail.
    #[getter]
    fn tail_incurred<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        tail_object(py, &self.inner.tail_incurred)
    }

    /// Fits the paid and incurred columns of a triangle, in every segment
    /// on its own.
    ///
    /// Parameters
    /// ----------
    /// triangle : Triangle
    ///     Holds both columns, observed at the same cells.
    /// paid : str
    ///     The paid column.
    /// incurred : str
    ///     The incurred column.
    ///
    /// Returns
    /// -------
    /// MunichFit
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If the two columns are not observed at the same cells (a missing
    ///     incurred cell, say), a cell is not positive, or either column
    ///     fails as in ``Mack.fit``.
    fn fit(
        &self,
        py: Python<'_>,
        triangle: PyRef<'_, PyTriangle>,
        paid: &str,
        incurred: &str,
    ) -> PyResult<PyMunichFit> {
        let tri = &triangle.inner;
        let inner = py
            .detach(|| {
                self.inner.fit_segments_with_terminal_sigmas(
                    tri,
                    paid,
                    incurred,
                    self.terminal_sigmas.map(<[f64; 2]>::from),
                )
            })
            .map_err(err)?;
        Ok(PyMunichFit { inner })
    }

    fn __repr__(&self) -> String {
        format!(
            "MunichChainLadder(sigma_interpolation_paid={:?}, sigma_interpolation_incurred={:?}, \
             tail_paid={}, tail_incurred={}{})",
            self.sigma_interpolation_paid(),
            self.sigma_interpolation_incurred(),
            tail_arg_repr(&self.inner.tail_paid),
            tail_arg_repr(&self.inner.tail_incurred),
            terminal_repr(self.terminal_sigmas),
        )
    }
}

/// A fitted Munich chain ladder of every segment.
///
/// Per-origin lists run over the origins of each segment in turn, like the
/// rows of ``to_frame()``. Per-age lists and the lambdas need a
/// single-segment fit; for several segments use ``development_frame()``,
/// ``totals_frame()`` or ``segment(...)``.
#[pyclass(name = "MunichFit", module = "prospicio.reserving", frozen)]
pub(crate) struct PyMunichFit {
    inner: SegmentFits<MunichFit>,
}

impl PyMunichFit {
    fn one(&self, field: &str, instead: &str) -> PyResult<&MunichFit> {
        single(&self.inner, field, instead)
    }

    fn per_origin(&self, f: impl Fn(&MunichFit) -> Vec<f64>) -> Vec<f64> {
        by_origin(&self.inner, f)
    }
}

#[pymethods]
impl PyMunichFit {
    /// Names of the triangle's key columns; empty without keys.
    #[getter]
    fn keys(&self) -> Vec<String> {
        self.inner.key_names.clone()
    }

    /// Label of each segment, as ``Triangle.index``.
    #[getter]
    fn index<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyAny>>> {
        segment_labels(py, &self.inner)
    }

    /// Origin period of each per-origin value.
    #[getter]
    fn origins(&self) -> Vec<String> {
        self.inner
            .fits
            .iter()
            .flat_map(|f| f.origins.iter().map(ToString::to_string))
            .collect()
    }

    /// Development ages in months.
    #[getter]
    fn development(&self) -> PyResult<Vec<Lag>> {
        Ok(self
            .one("development", "development_frame()")?
            .development
            .clone())
    }

    /// The Munich paid ultimate per origin.
    #[getter]
    fn ultimate_paid(&self) -> Vec<f64> {
        self.per_origin(|f| f.ultimate_paid.clone())
    }

    /// The Munich incurred ultimate per origin.
    #[getter]
    fn ultimate_incurred(&self) -> Vec<f64> {
        self.per_origin(|f| f.ultimate_incurred.clone())
    }

    /// Latest paid per origin.
    #[getter]
    fn latest_paid(&self) -> Vec<f64> {
        self.per_origin(|f| f.latest_paid.clone())
    }

    /// Latest incurred per origin.
    #[getter]
    fn latest_incurred(&self) -> Vec<f64> {
        self.per_origin(|f| f.latest_incurred.clone())
    }

    /// Paid ultimate minus latest paid per origin.
    #[getter]
    fn reserve_paid(&self) -> Vec<f64> {
        self.per_origin(MunichFit::reserve_paid)
    }

    /// Incurred ultimate minus latest incurred per origin.
    #[getter]
    fn ibnr_incurred(&self) -> Vec<f64> {
        self.per_origin(MunichFit::ibnr_incurred)
    }

    /// Latest paid over latest incurred per origin.
    #[getter]
    fn latest_ratio(&self) -> Vec<f64> {
        self.per_origin(MunichFit::latest_ratio)
    }

    /// Paid ultimate over incurred ultimate per origin.
    #[getter]
    fn ultimate_ratio(&self) -> Vec<f64> {
        self.per_origin(MunichFit::ultimate_ratio)
    }

    /// The separate chain ladder's paid ultimate per origin.
    #[getter]
    fn chain_ladder_paid(&self) -> Vec<f64> {
        self.per_origin(|f| f.paid.chain_ladder.ultimate.clone())
    }

    /// The separate chain ladder's incurred ultimate per origin.
    #[getter]
    fn chain_ladder_incurred(&self) -> Vec<f64> {
        self.per_origin(|f| f.incurred.chain_ladder.ultimate.clone())
    }

    /// Total Munich paid ultimate over every segment.
    #[getter]
    fn total_ultimate_paid(&self) -> f64 {
        self.inner
            .fits
            .iter()
            .map(MunichFit::total_ultimate_paid)
            .sum()
    }

    /// Total Munich incurred ultimate over every segment.
    #[getter]
    fn total_ultimate_incurred(&self) -> f64 {
        self.inner
            .fits
            .iter()
            .map(MunichFit::total_ultimate_incurred)
            .sum()
    }

    /// The slope of the paid link-ratio residuals on the incurred-to-paid
    /// residuals (R's ``lambdaP``); 0 when the ratios carry no information.
    #[getter]
    fn lambda_paid(&self) -> PyResult<f64> {
        Ok(self.one("lambda_paid", "totals_frame()")?.lambda_paid)
    }

    /// The slope of the incurred link-ratio residuals on the
    /// paid-to-incurred residuals (R's ``lambdaI``).
    #[getter]
    fn lambda_incurred(&self) -> PyResult<f64> {
        Ok(self
            .one("lambda_incurred", "totals_frame()")?
            .lambda_incurred)
    }

    /// The number of residual pairs behind ``lambda_paid``.
    #[getter]
    fn n_residuals_paid(&self) -> PyResult<usize> {
        Ok(self
            .one("n_residuals_paid", "totals_frame()")?
            .n_residuals_paid)
    }

    /// The number of residual pairs behind ``lambda_incurred``: fewer than
    /// paid's where incurred's sigma is 0 at a link (residuals 0/0, left
    /// out of incurred's regression only, as in R).
    #[getter]
    fn n_residuals_incurred(&self) -> PyResult<usize> {
        Ok(self
            .one("n_residuals_incurred", "totals_frame()")?
            .n_residuals_incurred)
    }

    /// The paid-to-incurred ratio at each age, ``sum P / sum I`` (R's
    /// ``q.f``).
    #[getter]
    fn q(&self) -> PyResult<Vec<f64>> {
        Ok(self.one("q", "development_frame()")?.q.clone())
    }

    /// The incurred-to-paid ratio at each age, fitted on its own,
    /// ``sum I / sum P`` (R's ``qinverse.f``).
    #[getter]
    fn q_inverse(&self) -> PyResult<Vec<f64>> {
        Ok(self
            .one("q_inverse", "development_frame()")?
            .q_inverse
            .clone())
    }

    /// The deviation of ``I/P`` around ``q_inverse`` (R's ``rhoP.sigma``).
    #[getter]
    fn rho_paid(&self) -> PyResult<Vec<f64>> {
        Ok(self
            .one("rho_paid", "development_frame()")?
            .rho_paid
            .clone())
    }

    /// The deviation of ``P/I`` around ``q`` (R's ``rhoI.sigma``).
    #[getter]
    fn rho_incurred(&self) -> PyResult<Vec<f64>> {
        Ok(self
            .one("rho_incurred", "development_frame()")?
            .rho_incurred
            .clone())
    }

    /// Mack's model of the paid column alone.
    #[getter]
    fn mack_paid(&self) -> PyMackFit {
        PyMackFit {
            inner: self.inner.map(|f| f.paid.clone()),
        }
    }

    /// Mack's model of the incurred column alone.
    #[getter]
    fn mack_incurred(&self) -> PyMackFit {
        PyMackFit {
            inner: self.inner.map(|f| f.incurred.clone()),
        }
    }

    /// One row per segment and origin: the key columns, ``origin``,
    /// ``latest_paid``, ``latest_incurred``, ``latest_ratio``,
    /// ``ultimate_paid``, ``ultimate_incurred``, ``ultimate_ratio``,
    /// ``reserve_paid``, ``ibnr_incurred``, ``chain_ladder_paid`` and
    /// ``chain_ladder_incurred``. Needs pandas.
    ///
    /// Returns
    /// -------
    /// pandas.DataFrame
    fn to_frame<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        table_frame(py, self.inner.munich_long())
    }

    /// One row per segment and age: ``q``, ``q_inverse``, ``rho_paid``,
    /// ``rho_incurred``, and each column's ``ldf_paid``, ``sigma_paid``,
    /// ``ldf_incurred`` and ``sigma_incurred`` (NaN at the oldest age).
    /// Needs pandas.
    ///
    /// Returns
    /// -------
    /// pandas.DataFrame
    fn development_frame<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        table_frame(py, self.inner.munich_development_table())
    }

    /// One row per segment: the totals of ``to_frame()``'s columns (the
    /// ratios of the totals), ``lambda_paid``, ``lambda_incurred``,
    /// ``n_residuals_paid`` and ``n_residuals_incurred``.
    /// Needs pandas.
    ///
    /// Returns
    /// -------
    /// pandas.DataFrame
    fn totals_frame<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        table_frame(py, self.inner.munich_totals())
    }

    /// The fit of one segment, chosen by key values as
    /// ``ChainLadderFit.segment``.
    ///
    /// Returns
    /// -------
    /// MunichFit
    #[pyo3(signature = (**keys))]
    fn segment(&self, keys: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        Ok(Self {
            inner: pick(&self.inner, keys)?,
        })
    }

    /// The completed triangle (``CompletedTriangle``) of paid or incurred:
    /// the observed cumulative cells of ``column`` of ``triangle``, which
    /// the fit was made on, and after each origin's latest age the Munich
    /// projection, paid and incurred developed together step by step with
    /// each factor corrected by the ratio's residual, each row ending at
    /// ``ultimate_paid`` or ``ultimate_incurred``. With a tail on either
    /// column the grid has one more age, one development period past the
    /// oldest. No standard error per cell: the method gives none. Over
    /// segments, name the segment by key; ``completed_frame`` gives every
    /// segment's.
    ///
    /// Parameters
    /// ----------
    /// triangle : Triangle
    ///     The triangle the fit was made on.
    /// column : str, optional
    ///     The column of ``response``; ``"paid"`` or ``"incurred"`` (the
    ///     response's name) by default.
    /// response : str
    ///     ``"paid"`` (the default) or ``"incurred"``.
    /// **keys
    ///     Over segments, the segment's key values (``lob="a"``), as in
    ///     ``segment``; the whole triangle or that segment's then serves.
    ///
    /// Returns
    /// -------
    /// CompletedTriangle
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If ``response`` is neither, the fit has several segments and no
    ///     key names one, or the triangle's column is not the one the fit
    ///     was made on.
    #[pyo3(signature = (triangle, column=None, *, response="paid", **keys))]
    fn completed(
        &self,
        py: Python<'_>,
        triangle: PyRef<'_, PyTriangle>,
        column: Option<&str>,
        response: &str,
        keys: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PyCompletedTriangle> {
        let tri = &triangle.inner;
        let column = column.unwrap_or(response);
        let paid = munich_response(response)?;
        if no_keys(keys) {
            return if paid {
                completed_point(py, &self.inner, |f| f.completed_paid(tri, column))
            } else {
                completed_point(py, &self.inner, |f| f.completed_incurred(tri, column))
            };
        }
        completed_keyed(py, keys, |k| {
            let one = self.inner.segment(k)?;
            if paid {
                one.completed_paid_segments(tri, column)
            } else {
                one.completed_incurred_segments(tri, column)
            }
        })
    }

    /// Every segment's completed triangle of ``response`` in one long
    /// table (``pandas.DataFrame``): the key columns, then the columns of
    /// ``CompletedTriangle.to_frame()``, segment after segment.
    ///
    /// Parameters
    /// ----------
    /// triangle : Triangle
    ///     The triangle the fit was made on, every segment of it.
    /// column : str, optional
    ///     The column of ``response``, by default its name.
    /// response : str
    ///     ``"paid"`` (the default) or ``"incurred"``.
    ///
    /// Returns
    /// -------
    /// pandas.DataFrame
    #[pyo3(signature = (triangle, column=None, *, response="paid"))]
    fn completed_frame<'py>(
        &self,
        py: Python<'py>,
        triangle: PyRef<'_, PyTriangle>,
        column: Option<&str>,
        response: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        let tri = &triangle.inner;
        let column = column.unwrap_or(response);
        let paid = munich_response(response)?;
        completed_frame(py, || {
            if paid {
                self.inner.completed_paid_segments(tri, column)
            } else {
                self.inner.completed_incurred_segments(tri, column)
            }
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "MunichFit({}origins={}, total_ultimate_paid={:?}, total_ultimate_incurred={:?})",
            segments_prefix(&self.inner),
            self.origins().len(),
            self.total_ultimate_paid(),
            self.total_ultimate_incurred(),
        )
    }
}

/// Whether a Munich response named `response` is paid (or incurred).
fn munich_response(response: &str) -> PyResult<bool> {
    match response {
        "paid" => Ok(true),
        "incurred" => Ok(false),
        other => Err(PyValueError::new_err(format!(
            "response must be \"paid\" or \"incurred\", not {other:?}"
        ))),
    }
}

/// The Munich chain ladder bootstrapped after Liu and Verrall (2010): the
/// predictive distribution of the paid and incurred projections' reserves
/// and of every future cell (``docs/design/reserving-v02.md``, decision 39).
///
/// Each simulation resamples the four Pearson residuals of a link (paid and
/// incurred link ratios, and the incurred-to-paid and paid-to-incurred
/// ratios at its start) together, as one quadruple, so that the paid-incurred
/// dependence the Munich correction rests on is kept; re-estimates the
/// factors, sigmas, ratios, their deviations and the slopes ``lambda`` from
/// the pseudo data; and projects paid and incurred together from the latest
/// diagonal with the Munich correction and process error, paid and incurred
/// drawn independently given the past. The point estimate stays the
/// ``MunichChainLadder`` fit's (``munich``); its ``mack_paid`` and
/// ``mack_incurred`` standard errors are the separate chain ladders', not
/// this distribution's. Single segment; no tail.
///
/// Parameters
/// ----------
/// n_sims : int, default 10000
///     Number of simulations.
/// seed : int, default 0
///     Seed; simulation ``i`` uses stream ``i``.
/// process : str, default "normal"
///     Process error on each next cumulative value, mean the Munich
///     projection and variance ``sigma*^2 C``: ``"normal"`` (Liu and
///     Verrall's), ``"gamma"``, ``"lognormal"``, ``"residuals"`` (the
///     column's link-ratio residuals standardised to mean 0 and variance 1;
///     a column with variance 0 at every step needs none, and a positive
///     variance with fewer than two different residuals is an error) or
///     ``"none"``.
/// sigma_interpolation_paid : str, default "log-linear"
///     As ``MunichChainLadder``; it also fills each simulation's
///     unestimable paid sigmas.
/// sigma_interpolation_incurred : str, default "log-linear"
///     The same for incurred.
/// cell_levels : list of float, optional
///     The percentile levels, each in ``[0, 1]``, at which each projected
///     cell is summarised for ``completed``; 0.05, 0.5 and 0.95 by default,
///     none with an empty list.
/// terminal_sigmas : tuple of float, optional
///     Final paid and incurred sigmas as in ``MunichChainLadder``.
///     The supplied values apply to the fit and every resample.
///
/// Raises
/// ------
/// ValueError
///     If ``n_sims`` is zero, ``process`` or a sigma interpolation is
///     unknown, or a level is outside ``[0, 1]``.
///
/// Examples
/// --------
/// >>> from prospicio.reserving import MunichBootstrap, Triangle
/// >>> tri = Triangle.from_long(
/// ...     [2020] * 4 + [2021] * 3 + [2022] * 2 + [2023],
/// ...     [12, 24, 36, 48, 12, 24, 36, 12, 24, 12],
/// ...     {
/// ...         "paid": [100.0, 150.0, 165.0, 170.0, 110.0, 170.0, 180.0, 120.0, 175.0, 130.0],
/// ...         "incurred": [160.0, 175.0, 172.0, 171.0, 150.0, 190.0, 185.0, 200.0, 185.0, 210.0],
/// ...     },
/// ... )
/// >>> fit = MunichBootstrap(n_sims=2000, seed=1).fit(tri, "paid", "incurred")
/// >>> fit.reserves_paid.dims
/// ['origin']
/// >>> fit.completed(tri).std_dev[3][3] > 0
/// True
#[pyclass(name = "MunichBootstrap", module = "prospicio.reserving", frozen)]
pub(crate) struct PyMunichBootstrap {
    inner: MunichBootstrap,
    terminal_sigmas: Option<(f64, f64)>,
}

#[pymethods]
impl PyMunichBootstrap {
    /// Fixed final paid and incurred sigmas, or None for interpolation.
    #[getter]
    fn terminal_sigmas(&self) -> Option<(f64, f64)> {
        self.terminal_sigmas
    }

    #[new]
    #[pyo3(signature = (
        n_sims = 10_000,
        seed = 0,
        process = "normal",
        sigma_interpolation_paid = "log-linear",
        sigma_interpolation_incurred = "log-linear",
        cell_levels = None,
        *, terminal_sigmas = None,
    ))]
    fn new(
        n_sims: usize,
        seed: u64,
        process: &str,
        sigma_interpolation_paid: &str,
        sigma_interpolation_incurred: &str,
        cell_levels: Option<Vec<f64>>,
        terminal_sigmas: Option<(f64, f64)>,
    ) -> PyResult<Self> {
        if n_sims == 0 {
            return Err(PyValueError::new_err("n_sims must be positive"));
        }
        let dev = |name: &str| -> PyResult<Development> {
            Ok(Development {
                sigma_interpolation: sigma_interpolation(name)?,
                ..Default::default()
            })
        };
        Ok(Self {
            terminal_sigmas,
            inner: MunichBootstrap {
                munich: MunichChainLadder {
                    paid: dev(sigma_interpolation_paid)?,
                    incurred: dev(sigma_interpolation_incurred)?,
                    ..Default::default()
                },
                n_sims,
                seed,
                process: mack_process(process)?,
                cell_levels: cell_levels_arg(cell_levels)?,
            },
        })
    }

    /// Number of simulations.
    #[getter]
    fn n_sims(&self) -> usize {
        self.inner.n_sims
    }

    /// Seed of the simulation streams.
    #[getter]
    fn seed(&self) -> u64 {
        self.inner.seed
    }

    /// Process error on each next cumulative value.
    #[getter]
    fn process(&self) -> &'static str {
        self.inner.process.name()
    }

    /// The percentile levels at which each projected cell is summarised.
    #[getter]
    fn cell_levels(&self) -> Vec<f64> {
        self.inner.cell_levels.clone()
    }

    /// Bootstraps the Munich chain ladder of the paid and incurred columns
    /// of a single-segment triangle.
    ///
    /// Parameters
    /// ----------
    /// triangle : Triangle
    ///     Holds both columns, observed at the same cells, one segment.
    /// paid : str
    ///     The paid column.
    /// incurred : str
    ///     The incurred column.
    ///
    /// Returns
    /// -------
    /// MunichBootstrapFit
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     As ``MunichChainLadder.fit``; if the triangle has several
    ///     segments or no factor with two link ratios; or if a simulation
    ///     is not finite (a value drawn at zero under the normal process).
    fn fit(
        &self,
        py: Python<'_>,
        triangle: PyRef<'_, PyTriangle>,
        paid: &str,
        incurred: &str,
    ) -> PyResult<PyMunichBootstrapFit> {
        let tri = &triangle.inner;
        let inner = py.detach(|| {
            crate::progress::check(
                |obs| {
                    self.inner.fit_with_terminal_sigmas_observed(
                        tri,
                        paid,
                        incurred,
                        self.terminal_sigmas.map(<[f64; 2]>::from),
                        Some(obs),
                    )
                },
                err,
            )
        })?;
        Ok(PyMunichBootstrapFit { inner })
    }

    fn __repr__(&self) -> String {
        format!(
            "MunichBootstrap(n_sims={}, seed={}, process={:?}, sigma_interpolation_paid={:?}, \
             sigma_interpolation_incurred={:?}, cell_levels={:?}{})",
            self.inner.n_sims,
            self.inner.seed,
            self.process(),
            sigma_interpolation_name(self.inner.munich.paid.sigma_interpolation),
            sigma_interpolation_name(self.inner.munich.incurred.sigma_interpolation),
            self.inner.cell_levels,
            terminal_repr(self.terminal_sigmas),
        )
    }
}

/// A fitted bootstrap of the Munich chain ladder (``MunichBootstrap.fit``).
///
/// ``reserves_paid`` and ``reserves_incurred`` are joint distributions by
/// origin whose row ``i`` is the same simulation: the paid reserve and the
/// incurred projection's reserve, incurred ultimate less latest **paid**
/// (Liu and Verrall's Table 3), whose IBNR is it less the case reserve.
#[pyclass(name = "MunichBootstrapFit", module = "prospicio.reserving", frozen)]
pub(crate) struct PyMunichBootstrapFit {
    inner: MunichBootstrapFit,
}

impl PyMunichBootstrapFit {
    /// A residual grid as nested lists, ``[origin][development]``.
    fn grid(&self, values: &[f64]) -> Vec<Vec<f64>> {
        let nd = self.inner.munich.development.len();
        values.chunks(nd).map(<[f64]>::to_vec).collect()
    }
}

#[pymethods]
impl PyMunichBootstrapFit {
    /// The Munich chain ladder fitted to the triangle: the point estimate,
    /// whose ``mack_paid`` and ``mack_incurred`` standard errors are the
    /// separate chain ladders'.
    #[getter]
    fn munich(&self) -> PyMunichFit {
        PyMunichFit {
            inner: SegmentFits {
                key_names: Vec::new(),
                labels: vec![Label::new(Vec::<String>::new())],
                fits: vec![self.inner.munich.clone()],
            },
        }
    }

    /// Origin period of each reserve component.
    #[getter]
    fn origins(&self) -> Vec<String> {
        self.inner
            .munich
            .origins
            .iter()
            .map(ToString::to_string)
            .collect()
    }

    /// Development ages in months.
    #[getter]
    fn development(&self) -> Vec<Lag> {
        self.inner.munich.development.clone()
    }

    /// Joint distribution of the paid reserve by origin (dimension
    /// ``origin``).
    ///
    /// Returns
    /// -------
    /// PredictiveDistribution
    #[getter]
    fn reserves_paid(&self) -> PyPredictiveDistribution {
        PyPredictiveDistribution {
            inner: self.inner.reserves_paid.clone(),
        }
    }

    /// Joint distribution of the incurred projection's reserve by origin,
    /// incurred ultimate less latest paid, row ``i`` the same simulation as
    /// in ``reserves_paid``.
    ///
    /// Returns
    /// -------
    /// PredictiveDistribution
    #[getter]
    fn reserves_incurred(&self) -> PyPredictiveDistribution {
        PyPredictiveDistribution {
            inner: self.inner.reserves_incurred.clone(),
        }
    }

    /// The bias-adjusted paid link-ratio residuals, ``[origin][age]``, the
    /// link from that age to the next; NaN where the link gives no
    /// quadruple.
    #[getter]
    fn residuals_paid(&self) -> Vec<Vec<f64>> {
        self.grid(&self.inner.residuals_paid)
    }

    /// The incurred-to-paid ratio residuals at each link's start, laid out
    /// as ``residuals_paid``.
    #[getter]
    fn residuals_q_inverse(&self) -> Vec<Vec<f64>> {
        self.grid(&self.inner.residuals_q_inverse)
    }

    /// The incurred link-ratio residuals, laid out as ``residuals_paid``.
    #[getter]
    fn residuals_incurred(&self) -> Vec<Vec<f64>> {
        self.grid(&self.inner.residuals_incurred)
    }

    /// The paid-to-incurred ratio residuals at each link's start, laid out
    /// as ``residuals_paid``.
    #[getter]
    fn residuals_q(&self) -> Vec<Vec<f64>> {
        self.grid(&self.inner.residuals_q)
    }

    /// The correlation of the paid and incurred projections' simulated
    /// total reserves.
    #[getter]
    fn correlation(&self) -> f64 {
        self.inner.correlation()
    }

    /// The completed triangle (``CompletedTriangle``) of paid or incurred:
    /// each projected cell the mean of its simulated cumulative value, with
    /// its standard deviation and percentiles. Each row ends at the latest
    /// value plus the mean simulated development, not at the point fit's
    /// ultimate. No tail age.
    ///
    /// Parameters
    /// ----------
    /// triangle : Triangle
    ///     The triangle the fit was made on.
    /// column : str, optional
    ///     The column of ``response``, by default its name.
    /// levels : list of float, optional
    ///     Percentile levels among the bootstrap's ``cell_levels``; all of
    ///     them by default.
    /// response : str
    ///     ``"paid"`` (the default) or ``"incurred"``.
    ///
    /// Returns
    /// -------
    /// CompletedTriangle
    ///
    /// Raises
    /// ------
    /// NotSupportedError
    ///     If the bootstrap kept no summary (empty ``cell_levels``).
    /// ValueError
    ///     If ``response`` is neither, a level was not kept, or the
    ///     triangle's column is not the one the fit was made on.
    #[pyo3(signature = (triangle, column=None, levels=None, *, response="paid"))]
    fn completed(
        &self,
        py: Python<'_>,
        triangle: PyRef<'_, PyTriangle>,
        column: Option<&str>,
        levels: Option<Vec<f64>>,
        response: &str,
    ) -> PyResult<PyCompletedTriangle> {
        let tri = &triangle.inner;
        let column = column.unwrap_or(response);
        let paid = munich_response(response)?;
        let levels = levels_or_default(levels);
        let inner = py
            .detach(|| {
                if paid {
                    self.inner.completed_paid(tri, column, &levels)
                } else {
                    self.inner.completed_incurred(tri, column, &levels)
                }
            })
            .map_err(err)?;
        Ok(PyCompletedTriangle { inner })
    }

    /// The parameters one simulation estimates when link position ``s``
    /// draws quadruple ``picks[s]`` (link by link, within a link by
    /// origin), and its projection without process error.
    ///
    /// Parameters
    /// ----------
    /// picks : list of int
    ///     One index into the pool of quadruples per quadruple (per link at
    ///     a factor with two or more link ratios in both columns). A
    ///     quadruple that is NaN in a residual some link needs (one from a
    ///     link whose sigma or rho is 0) cannot be picked.
    ///
    /// Returns
    /// -------
    /// dict
    ///     ``ldf_paid``, ``sigma_paid``, ``ldf_incurred``,
    ///     ``sigma_incurred`` (per link), ``q``, ``q_inverse``,
    ///     ``rho_paid``, ``rho_incurred`` (per age), ``lambda_paid``,
    ///     ``lambda_incurred``, ``ultimate_paid`` and ``ultimate_incurred``
    ///     (per origin).
    fn resampled<'py>(&self, py: Python<'py>, picks: Vec<usize>) -> PyResult<Bound<'py, PyDict>> {
        let MunichResample {
            ldf_paid,
            sigma_paid,
            ldf_incurred,
            sigma_incurred,
            q,
            q_inverse,
            rho_paid,
            rho_incurred,
            lambda_paid,
            lambda_incurred,
            ultimate_paid,
            ultimate_incurred,
        } = self.inner.resampled(&picks).map_err(err)?;
        let out = PyDict::new(py);
        for (name, v) in [
            ("ldf_paid", ldf_paid),
            ("sigma_paid", sigma_paid),
            ("ldf_incurred", ldf_incurred),
            ("sigma_incurred", sigma_incurred),
            ("q", q),
            ("q_inverse", q_inverse),
            ("rho_paid", rho_paid),
            ("rho_incurred", rho_incurred),
            ("ultimate_paid", ultimate_paid),
            ("ultimate_incurred", ultimate_incurred),
        ] {
            out.set_item(name, v)?;
        }
        out.set_item("lambda_paid", lambda_paid)?;
        out.set_item("lambda_incurred", lambda_incurred)?;
        Ok(out)
    }

    /// One row per origin: the point fit's ``latest_paid``,
    /// ``latest_incurred``, ``ultimate_paid``, ``ultimate_incurred``,
    /// ``reserve_paid`` and ``reserve_incurred`` (incurred ultimate less
    /// latest paid), and the bootstrap's ``mean_paid``, ``std_dev_paid``,
    /// ``mean_incurred`` and ``std_dev_incurred``. Needs pandas.
    ///
    /// Returns
    /// -------
    /// pandas.DataFrame
    fn to_frame<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        table_frame(py, self.inner.to_long())
    }

    /// One row: the totals of ``to_frame()``'s point columns, the mean and
    /// standard deviation of the total reserves, and their
    /// ``correlation``. Needs pandas.
    ///
    /// Returns
    /// -------
    /// pandas.DataFrame
    fn totals_frame<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        table_frame(py, self.inner.totals())
    }

    fn __repr__(&self) -> String {
        format!(
            "MunichBootstrapFit(origins={}, n_sims={}, mean_paid={:?}, mean_incurred={:?})",
            self.inner.munich.origins.len(),
            self.inner.reserves_paid.n_sims(),
            self.inner.reserves_paid.total().mean(),
            self.inner.reserves_incurred.total().mean(),
        )
    }
}

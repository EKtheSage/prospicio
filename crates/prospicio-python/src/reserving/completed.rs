//! The completed triangle of a fit, `CompletedTriangle`
//! (`reserving-v02.md` decision 38, #1245, #1253).

use super::*;
use prospicio_reserving::completed::DEFAULT_LEVELS;
use prospicio_reserving::{CellStatus, CompletedTriangle};

/// A fit's completed triangle of one segment and measure: the observed
/// cumulative cells up to each origin's latest age and, after it, the
/// cells the fit projects, each row ending at the fit's ultimate
/// (``docs/design/reserving-v02.md``, decision 38).
///
/// The chain ladder and Mack fill a projected cell with
/// ``latest * cdf(latest age) / cdf(age)``; the expected-loss methods
/// (expected loss, Bornhuetter-Ferguson, Benktander, Cape Cod) let their
/// reserve emerge by the same pattern, so a Bornhuetter-Ferguson cell is
/// ``latest + expected loss * (1/cdf(age) - 1/cdf(latest age))``. With a
/// tail the grid has one more age, one development period past the
/// oldest, where every row is at its ultimate. A cell the triangle does
/// not observe at or before an origin's latest age stays missing.
///
/// From the ODP or Mack bootstrap, a projected cell is the mean of its
/// simulated cumulative value, with its standard deviation (``std_dev``)
/// and percentiles at ``levels`` (``percentiles``).
///
/// Grids (``values``, ``status``, ``incremental``, ``std_dev``) are
/// nested lists indexed ``[origin][development]``; ``numpy.asarray``
/// gives the 2-D array. A fit's ``completed(triangle, column)`` makes one.
///
/// Examples
/// --------
/// >>> from prospicio.reserving import ChainLadder, Triangle
/// >>> tri = Triangle.from_long([2020, 2020, 2021], [12, 24, 12], {"paid": [100.0, 150.0, 200.0]})
/// >>> full = ChainLadder().fit(tri, "paid").completed(tri, "paid")
/// >>> full.values
/// [[100.0, 150.0], [200.0, 300.0]]
/// >>> full.status
/// [['observed', 'observed'], ['observed', 'projected']]
#[pyclass(name = "CompletedTriangle", module = "prospicio.reserving", frozen)]
pub(crate) struct PyCompletedTriangle {
    pub(crate) inner: CompletedTriangle,
}

impl PyCompletedTriangle {
    fn grid(&self, f: impl Fn(usize, usize) -> Option<f64>) -> Vec<Vec<f64>> {
        (0..self.inner.origins.len())
            .map(|o| {
                (0..self.inner.development.len())
                    .map(|d| f(o, d).unwrap_or(f64::NAN))
                    .collect()
            })
            .collect()
    }
}

fn status_name(status: CellStatus) -> &'static str {
    match status {
        CellStatus::Observed => "observed",
        CellStatus::Projected => "projected",
        CellStatus::Missing => "missing",
    }
}

#[pymethods]
impl PyCompletedTriangle {
    /// The measure column.
    #[getter]
    fn column(&self) -> String {
        self.inner.column.clone()
    }

    /// Origin periods, oldest first.
    #[getter]
    fn origins(&self) -> Vec<String> {
        self.inner.origins.iter().map(ToString::to_string).collect()
    }

    /// Development ages in months, youngest first: the fit's ages and,
    /// with ``has_tail_age``, one more for the tail.
    #[getter]
    fn development(&self) -> Vec<Lag> {
        self.inner.development.clone()
    }

    /// Whether the last age is the tail's, one development period past the
    /// triangle's oldest age, where every projected row is at its ultimate.
    #[getter]
    fn has_tail_age(&self) -> bool {
        self.inner.has_tail_age
    }

    /// Development position (from 0) of each origin's latest observed value.
    #[getter]
    fn latest_position(&self) -> Vec<usize> {
        self.inner.latest_position.clone()
    }

    /// Cumulative values ``[origin][development]``, ``nan`` where missing.
    #[getter]
    fn values(&self) -> Vec<Vec<f64>> {
        self.grid(|o, d| self.inner.get(o, d))
    }

    /// What each cell holds, ``[origin][development]``: ``"observed"``,
    /// ``"projected"`` or ``"missing"``.
    #[getter]
    fn status(&self) -> Vec<Vec<&'static str>> {
        (0..self.inner.origins.len())
            .map(|o| {
                (0..self.inner.development.len())
                    .map(|d| status_name(self.inner.status(o, d)))
                    .collect()
            })
            .collect()
    }

    /// Incremental values ``[origin][development]``: each cumulative value
    /// less the one at the age before; ``nan`` where either is missing.
    #[getter]
    fn incremental(&self) -> Vec<Vec<f64>> {
        self.grid(|o, d| self.inner.incremental(o, d))
    }

    /// The ultimate each row ends at: the fit's, or from a bootstrap the
    /// mean of the simulated ultimates.
    #[getter]
    fn ultimate(&self) -> Vec<f64> {
        self.inner.ultimate.clone()
    }

    /// Each origin's reserve as the completed triangle has it: its last
    /// value less its latest observed one.
    #[getter]
    fn reserves(&self) -> Vec<f64> {
        self.inner.reserves()
    }

    /// The percentile levels of the projected cells, each in ``[0, 1]``;
    /// ``None`` from a point estimate.
    #[getter]
    fn levels(&self) -> Option<Vec<f64>> {
        self.inner.spread.as_ref().map(|s| s.levels.clone())
    }

    /// The number of simulations behind each projected cell; ``None`` from
    /// a point estimate.
    #[getter]
    fn n_sims(&self) -> Option<usize> {
        self.inner.spread.as_ref().map(|s| s.n_sims)
    }

    /// Standard deviation of each projected cell ``[origin][development]``,
    /// ``nan`` for any other cell; ``None`` from a point estimate.
    #[getter]
    fn std_dev(&self) -> Option<Vec<Vec<f64>>> {
        self.inner
            .spread
            .as_ref()
            .map(|_| self.grid(|o, d| self.inner.std_dev(o, d)))
    }

    /// Analytic root mean squared error of prediction of each projected
    /// cell ``[origin][development]``, ``nan`` for any other cell; ``None``
    /// from a model without one (only the ODP and APC GLMs have one).
    #[getter]
    fn prediction_error(&self) -> Option<Vec<Vec<f64>>> {
        self.inner
            .prediction_error
            .as_ref()
            .map(|_| self.grid(|o, d| self.inner.rmsep(o, d)))
    }

    /// Percentiles of each projected cell ``[origin][development][level]``,
    /// in the order of ``levels``, ``nan`` for any other cell; ``None``
    /// from a point estimate. A percentile is the smallest simulated value
    /// with at least that share of the simulations at or below it.
    #[getter]
    fn percentiles(&self) -> Option<Vec<Vec<Vec<f64>>>> {
        let spread = self.inner.spread.as_ref()?;
        Some(
            (0..self.inner.origins.len())
                .map(|o| {
                    (0..self.inner.development.len())
                        .map(|d| {
                            (0..spread.levels.len())
                                .map(|q| self.inner.percentile(o, d, q).unwrap_or(f64::NAN))
                                .collect()
                        })
                        .collect()
                })
                .collect(),
        )
    }

    /// One row per cell with a value: ``origin``, ``development``,
    /// ``value`` (cumulative), ``incremental``, ``projected`` (1.0 for a
    /// projected cell, 0.0 for an observed one) and, from a bootstrap,
    /// ``std_dev`` and one column per level (``q05``, ``q50``, ``q95``,
    /// ``q99.5``), ``nan`` on observed rows. Needs pandas.
    ///
    /// Returns
    /// -------
    /// pandas.DataFrame
    fn to_frame<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        table_frame(py, self.inner.to_long())
    }

    /// The outcome of the diagonals observed between this completed
    /// triangle (the opening fit's) and ``closing``, the completed triangle
    /// of a fit of the same measure on the triangle valued later
    /// (``docs/design/reserving-v02.md``, decision 41): per origin the
    /// expected and actual increments, actual less expected, the opening
    /// and closing ultimates and the claims development result.
    ///
    /// Parameters
    /// ----------
    /// closing : CompletedTriangle
    ///     The closing fit's completed triangle. Origins are matched by
    ///     period and cells by age.
    ///
    /// Returns
    /// -------
    /// DiagonalOutcome
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     The two columns differ, an opening origin is missing from the
    ///     closing triangle or observed there at an earlier age or at none,
    ///     the closing triangle is not valued after the opening one, or a closing age
    ///     falls between two ages of the opening triangle.
    fn diagonal_outcome(&self, closing: &PyCompletedTriangle) -> PyResult<PyDiagonalOutcome> {
        let inner = self.inner.diagonal_outcome(&closing.inner).map_err(err)?;
        Ok(PyDiagonalOutcome { inner })
    }

    /// The grid as text: the origins down and the ages across, blank where
    /// a cell is missing, the values right of each origin's latest age the
    /// projected ones.
    ///
    /// Parameters
    /// ----------
    /// max_rows : int, default 20
    ///     Origins shown before the middle ones are left out; 0 for no
    ///     limit.
    /// max_cols : int, default 12
    ///     Development ages shown before the middle ones are left out; 0
    ///     for no limit.
    ///
    /// Returns
    /// -------
    /// str
    #[pyo3(signature = (max_rows = view::MAX_ROWS, max_cols = view::MAX_COLS))]
    fn to_string(&self, max_rows: usize, max_cols: usize) -> String {
        self.inner.to_text(max_rows, max_cols)
    }

    fn __repr__(&self) -> String {
        self.inner.to_string()
    }

    fn _repr_html_(&self) -> String {
        self.inner.to_html(view::MAX_ROWS, view::MAX_COLS)
    }
}

/// The completed triangle of a point estimate's single-segment fit.
pub(crate) fn completed_point<T>(
    py: Python<'_>,
    fits: &SegmentFits<T>,
    f: impl Fn(&T) -> prospicio_reserving::Result<CompletedTriangle> + Send + Sync,
) -> PyResult<PyCompletedTriangle>
where
    T: Sync,
{
    let one = single(fits, "completed", "")?;
    let inner = py.detach(|| f(one)).map_err(err)?;
    Ok(PyCompletedTriangle { inner })
}

/// Whether `keys` names no segment.
pub(crate) fn no_keys(keys: Option<&Bound<'_, PyDict>>) -> bool {
    keys.is_none_or(|k| k.is_empty())
}

/// The completed triangle of the one segment `keys` names (`reserving-v02.md`
/// decision 38 item 20): `f` gets the keys and gives the completed
/// triangles of that segment's fit.
pub(crate) fn completed_keyed(
    py: Python<'_>,
    keys: Option<&Bound<'_, PyDict>>,
    f: impl for<'k> FnOnce(
        &'k [(&'k str, &'k str)],
    ) -> prospicio_reserving::Result<SegmentFits<CompletedTriangle>>
    + Send,
) -> PyResult<PyCompletedTriangle> {
    let keys = segment_keys(keys)?;
    let keys: Vec<(&str, &str)> = keys.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    let mut all = py.detach(|| f(&keys)).map_err(err)?;
    let inner = all
        .fits
        .pop()
        .ok_or_else(|| PyValueError::new_err("the choice names no segment"))?;
    Ok(PyCompletedTriangle { inner })
}

/// Every segment's completed triangle in one long table, the key columns
/// first, as a pandas DataFrame.
pub(crate) fn completed_frame<'py>(
    py: Python<'py>,
    f: impl FnOnce() -> prospicio_reserving::Result<SegmentFits<CompletedTriangle>> + Send,
) -> PyResult<Bound<'py, PyAny>> {
    let all = py.detach(f).map_err(err)?;
    table_frame(py, all.to_long())
}

/// The levels asked for, or none for the fit's own (its bootstrap's
/// `cell_levels`, or [`DEFAULT_LEVELS`] from its cells).
pub(crate) fn levels_or_default(levels: Option<Vec<f64>>) -> Vec<f64> {
    levels.unwrap_or_default()
}

/// A bootstrap's `cell_levels`: the default levels when not given, each
/// level checked to be in `[0, 1]`.
pub(crate) fn cell_levels_arg(levels: Option<Vec<f64>>) -> PyResult<Vec<f64>> {
    let levels = levels.unwrap_or_else(|| DEFAULT_LEVELS.to_vec());
    if let Some(bad) = levels.iter().find(|p| !(0.0..=1.0).contains(*p)) {
        return Err(PyValueError::new_err(format!(
            "cell_levels must each be in [0, 1], got {bad}"
        )));
    }
    Ok(levels)
}

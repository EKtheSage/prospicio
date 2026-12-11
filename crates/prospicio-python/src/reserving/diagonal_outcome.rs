//! The outcome of the diagonals observed since a fit, `DiagonalOutcome`
//! (`reserving-v02.md` decision 40, #1388).

use super::*;
use prospicio_reserving::DiagonalOutcome;

/// What a reserving roll-forward reports per origin when new diagonals
/// come in, from the opening fit's completed triangle and the closing
/// (refitted) one: the increment the opening fit expected, the increment
/// that came, actual less expected, the opening and closing ultimates and
/// the claims development result (``docs/design/reserving-v02.md``,
/// decision 40). Made by ``CompletedTriangle.diagonal_outcome(closing)``.
///
/// Signs: ``actual_less_expected = actual - expected``, positive when more
/// came than expected (adverse); ``cdr = opening_ultimate -
/// closing_ultimate``, negative when the ultimate rose (adverse). The rows
/// are the opening triangle's origins; an origin the closing triangle adds
/// is left out. Past the opening triangle's oldest age the opening
/// ultimate is expected (0 without a tail, the whole tail with one). An
/// origin the closing triangle observes at no later age has no actual:
/// ``actual`` and ``actual_less_expected`` are ``nan`` there and the totals
/// of actual and expected leave it out.
///
/// Examples
/// --------
/// >>> from prospicio.reserving import ChainLadder, Triangle
/// >>> before = Triangle.from_long([2020, 2020, 2021], [12, 24, 12], {"paid": [100.0, 150.0, 200.0]})
/// >>> after = Triangle.from_long(
/// ...     [2020, 2020, 2021, 2021, 2022], [12, 24, 12, 24, 12],
/// ...     {"paid": [100.0, 150.0, 200.0, 280.0, 300.0]})
/// >>> opening = ChainLadder().fit(before, "paid").completed(before, "paid")
/// >>> closing = ChainLadder().fit(after, "paid").completed(after, "paid")
/// >>> out = opening.diagonal_outcome(closing)
/// >>> out.expected[1], out.actual[1], out.actual_less_expected[1], out.cdr[1]
/// (100.0, 80.0, -20.0, 20.0)
#[pyclass(name = "DiagonalOutcome", module = "prospicio.reserving", frozen)]
pub(crate) struct PyDiagonalOutcome {
    pub(crate) inner: DiagonalOutcome,
}

#[pymethods]
impl PyDiagonalOutcome {
    /// The measure column.
    #[getter]
    fn column(&self) -> String {
        self.inner.column.clone()
    }

    /// The opening triangle's origin periods, oldest first.
    #[getter]
    fn origins(&self) -> Vec<String> {
        self.inner.origins.iter().map(ToString::to_string).collect()
    }

    /// Each origin's latest age in months at the opening valuation, 0 for
    /// an origin with no observed cell.
    #[getter]
    fn opening_age(&self) -> Vec<Lag> {
        self.inner.opening_age.clone()
    }

    /// The age in months the increment runs to: the origin's latest age in
    /// the closing triangle, or with no actual the age it reaches at the
    /// closing valuation.
    #[getter]
    fn closing_age(&self) -> Vec<Lag> {
        self.inner.closing_age.clone()
    }

    /// Each origin's latest value at the opening valuation.
    #[getter]
    fn opening_latest(&self) -> Vec<f64> {
        self.inner.opening_latest.clone()
    }

    /// The increment the opening fit expected from ``opening_age`` to
    /// ``closing_age``.
    #[getter]
    fn expected(&self) -> Vec<f64> {
        self.inner.expected.clone()
    }

    /// The closing latest value less the opening one; ``nan`` with no
    /// actual.
    #[getter]
    fn actual(&self) -> Vec<f64> {
        self.inner.actual.clone()
    }

    /// ``actual - expected``; ``nan`` with no actual.
    #[getter]
    fn actual_less_expected(&self) -> Vec<f64> {
        self.inner.actual_less_expected.clone()
    }

    /// The opening fit's ultimate per origin.
    #[getter]
    fn opening_ultimate(&self) -> Vec<f64> {
        self.inner.opening_ultimate.clone()
    }

    /// The closing fit's ultimate per origin.
    #[getter]
    fn closing_ultimate(&self) -> Vec<f64> {
        self.inner.closing_ultimate.clone()
    }

    /// The claims development result per origin, ``opening_ultimate -
    /// closing_ultimate``.
    #[getter]
    fn cdr(&self) -> Vec<f64> {
        self.inner.cdr.clone()
    }

    /// The sum of ``expected`` over the origins with an actual.
    #[getter]
    fn total_expected(&self) -> f64 {
        self.inner.total_expected
    }

    /// The sum of ``actual`` over the origins with an actual.
    #[getter]
    fn total_actual(&self) -> f64 {
        self.inner.total_actual
    }

    /// ``total_actual - total_expected``.
    #[getter]
    fn total_actual_less_expected(&self) -> f64 {
        self.inner.total_actual_less_expected
    }

    /// The sum of the opening ultimates.
    #[getter]
    fn total_opening_ultimate(&self) -> f64 {
        self.inner.total_opening_ultimate
    }

    /// The sum of the closing ultimates.
    #[getter]
    fn total_closing_ultimate(&self) -> f64 {
        self.inner.total_closing_ultimate
    }

    /// The sum of the claims development results.
    #[getter]
    fn total_cdr(&self) -> f64 {
        self.inner.total_cdr
    }

    /// One row per origin: ``origin``, ``opening_age``, ``closing_age``,
    /// ``opening_latest``, ``expected``, ``actual``,
    /// ``actual_less_expected``, ``opening_ultimate``, ``closing_ultimate``
    /// and ``cdr``. Needs pandas.
    ///
    /// Returns
    /// -------
    /// pandas.DataFrame
    fn to_frame<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        table_frame(py, self.inner.to_long())
    }

    fn __repr__(&self) -> String {
        format!(
            "DiagonalOutcome({}, {} origins, actual less expected {:.6}, cdr {:.6})",
            self.inner.column,
            self.inner.origins.len(),
            self.inner.total_actual_less_expected,
            self.inner.total_cdr
        )
    }
}

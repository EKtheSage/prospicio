//! Python bindings for `prospicio_pricing::earned`: written, earned,
//! unearned and in-force amounts from policy dates, with short-rate
//! cancellations and audit adjustments.

use prospicio_pricing::earned::{
    Date, EarningMethod, Policy, ShortRate, ShortRateTable, Windows,
    earned_exposure as core_earned_exposure, in_force as core_in_force, policies_from_columns,
};
use prospicio_pricing::ratemaking::PeriodKind;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::{to_py, unknown_name};

/// A date from a `datetime.date`, a `datetime.datetime` (its date) or a
/// `YYYY-MM-DD` string.
fn to_date(obj: &Bound<'_, PyAny>) -> PyResult<Date> {
    let text: String = match obj.extract::<String>() {
        Ok(text) => text,
        Err(_) => obj
            .call_method0("isoformat")
            .and_then(|iso| iso.extract::<String>())
            .map_err(|_| {
                PyValueError::new_err("a date must be a datetime.date or a YYYY-MM-DD string")
            })?,
    };
    // A datetime's isoformat carries the time after the date.
    let day = text.get(..10).unwrap_or(&text);
    Date::parse(day).map_err(to_py)
}

fn to_dates(objs: &[Bound<'_, PyAny>]) -> PyResult<Vec<Date>> {
    objs.iter().map(to_date).collect()
}

type Change<'py> = (usize, Bound<'py, PyAny>, f64);

/// A short rate from a ``ShortRate``, a ``ShortRateTable`` or a penalty
/// (a number).
fn to_short_rate(obj: &Bound<'_, PyAny>) -> PyResult<ShortRate> {
    if let Ok(rate) = obj.extract::<PyRef<'_, PyShortRate>>() {
        return Ok(rate.inner.clone());
    }
    if let Ok(table) = obj.extract::<PyRef<'_, PyShortRateTable>>() {
        return Ok(ShortRate::Table(table.inner.clone()));
    }
    if let Ok(penalty) = obj.extract::<f64>() {
        let rate = ShortRate::Penalty(penalty);
        rate.retained_share(0.0).map_err(to_py)?;
        return Ok(rate);
    }
    Err(PyValueError::new_err(
        "a short rate must be a ShortRate, a ShortRateTable or a penalty (a number)",
    ))
}

#[allow(clippy::too_many_arguments)]
fn policies(
    effective: &[Bound<'_, PyAny>],
    expiration: &[Bound<'_, PyAny>],
    amount: &[f64],
    label: Option<Vec<String>>,
    changes: Option<Vec<Change<'_>>>,
    cancellation: Option<Vec<Option<Bound<'_, PyAny>>>>,
    short_rate: Option<Vec<Option<Bound<'_, PyAny>>>>,
    audits: Option<Vec<Change<'_>>>,
) -> PyResult<Vec<Policy>> {
    let changes = changes
        .unwrap_or_default()
        .iter()
        .map(|(k, date, amount)| Ok((*k, to_date(date)?, *amount)))
        .collect::<PyResult<Vec<_>>>()?;
    let cancellation = cancellation
        .unwrap_or_default()
        .iter()
        .map(|c| c.as_ref().map(to_date).transpose())
        .collect::<PyResult<Vec<_>>>()?;
    let rates = short_rate
        .unwrap_or_default()
        .iter()
        .map(|r| r.as_ref().map(to_short_rate).transpose())
        .collect::<PyResult<Vec<_>>>()?;
    let audits = audits
        .unwrap_or_default()
        .iter()
        .map(|(k, date, amount)| Ok((*k, to_date(date)?, *amount)))
        .collect::<PyResult<Vec<_>>>()?;
    if !rates.is_empty() && rates.len() != effective.len() {
        return Err(PyValueError::new_err(format!(
            "short_rate has {} entries for {} policies",
            rates.len(),
            effective.len()
        )));
    }
    if let Some(bad) = audits.iter().find(|a| a.0 >= effective.len()) {
        return Err(PyValueError::new_err(format!(
            "an audit names policy {} (counting from 0), and there are {}",
            bad.0,
            effective.len()
        )));
    }
    // A short-rate cancellation is made below, after the policies are
    // built without it.
    let mut pro_rata = cancellation.clone();
    let mut short_rated = Vec::new();
    for (k, rate) in rates.iter().enumerate() {
        let Some(rate) = rate else { continue };
        match cancellation.get(k).copied().flatten() {
            Some(date) => {
                short_rated.push((k, date, rate));
                pro_rata[k] = None;
            }
            None => {
                return Err(PyValueError::new_err(format!(
                    "policy {}: a short rate needs a cancellation date",
                    k + 1
                )));
            }
        }
    }
    let mut built = policies_from_columns(
        &to_dates(effective)?,
        &to_dates(expiration)?,
        amount,
        &label.unwrap_or_default(),
        &changes,
        &pro_rata,
    )
    .map_err(to_py)?;
    for (k, date, rate) in short_rated {
        let policy = built[k].clone();
        built[k] = policy
            .cancelled_short_rate(date, rate)
            .map_err(|e| PyValueError::new_err(format!("policy {}: {e}", k + 1)))?;
    }
    for (k, date, adjustment) in audits {
        let policy = built[k].clone();
        built[k] = policy
            .audited(date, adjustment)
            .map_err(|e| PyValueError::new_err(format!("policy {}: {e}", k + 1)))?;
    }
    Ok(built)
}

/// Written, earned, unearned and in-force amounts of a table of policies,
/// by window and label.
///
/// Each policy earns its amount (an exposure count, or a premium) evenly
/// over its term, from its effective date up to, and not including, its
/// expiration date. With ``kind="calendar"`` a window holds what was
/// written and earned in it, and the unearned and in-force amounts at its
/// end. With ``kind="policy"`` a window holds the policies written in it,
/// with all they earn; give ``valuation`` to see them as of a date.
///
/// "At a window's end" and "as of a valuation date" mean the close of the
/// day before: a policy that expires on that date is still in force, and
/// one effective on it is not yet written.
///
/// Parameters
/// ----------
/// effective, expiration : list of datetime.date or str
///     One entry a policy; strings are ``YYYY-MM-DD``. The expiration is
///     the first day the policy is not in force.
/// amount : list of float
///     The full-term amount of each policy.
/// windows : list of datetime.date or str
///     The dates the windows lie between, increasing; see
///     ``calendar_windows``.
/// kind : {"calendar", "policy"}, default "calendar"
/// method : {"daily", "half_month", "twenty_fourths"}, default "daily"
///     Exact days; the half-month grid of the ratemaking exhibits; or the
///     "15th of the month" rule, every policy date at mid-month.
/// valuation : datetime.date or str, optional
///     See the table as of this date.
/// label : list of str, optional
///     A label a policy; the table has a set of rows for each.
/// changes : list of (int, date, float), optional
///     Mid-term changes: the position of the policy (from 0), the date,
///     and the full-term amount from that date.
/// cancellation : list of (date or None), optional
///     A cancellation date a policy, the first day not in force.
/// short_rate : list of (ShortRate, ShortRateTable, float or None), optional
///     A short-rate cancellation a policy: the policy's ``cancellation``
///     date is then a short-rate one, the insurer keeping a share of the
///     pro-rata unearned premium. A number is a ``ShortRate.penalty``, a
///     ``ShortRateTable`` is read as ``ShortRate.table``. ``None`` is a
///     pro-rata cancellation, or none. A policy with a short rate needs a
///     cancellation date.
/// audits : list of (int, date, float), optional
///     Audit adjustments: the position of the policy (from 0), the date
///     and the signed amount, written and earned on that date (so never
///     unearned or in force). A policy can have several.
///
/// Returns
/// -------
/// dict
///     Columns ``label``, ``from``, ``to`` (ISO dates), ``written``,
///     ``earned``, ``unearned`` and ``in_force``, one row a label and
///     window.
///
/// Raises
/// ------
/// ValueError
///     For columns of different lengths, a date that does not exist, an
///     unknown ``kind`` or ``method``, or a policy, change, cancellation,
///     short rate or audit that is not valid.
///
/// Examples
/// --------
/// >>> from prospicio.pricing import calendar_windows, earned_exposure
/// >>> t = earned_exposure(["2010-10-01"], ["2011-10-01"], [1.0],
/// ...                     calendar_windows(2010, 2011), method="half_month")
/// >>> t["written"], t["earned"]
/// ([1.0, 0.0], [0.25, 0.75])
#[pyfunction]
#[pyo3(signature = (effective, expiration, amount, windows, kind = "calendar", method = "daily", valuation = None, label = None, changes = None, cancellation = None, short_rate = None, audits = None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn earned_exposure<'py>(
    py: Python<'py>,
    effective: Vec<Bound<'py, PyAny>>,
    expiration: Vec<Bound<'py, PyAny>>,
    amount: Vec<f64>,
    windows: Vec<Bound<'py, PyAny>>,
    kind: &str,
    method: &str,
    valuation: Option<Bound<'py, PyAny>>,
    label: Option<Vec<String>>,
    changes: Option<Vec<Change<'py>>>,
    cancellation: Option<Vec<Option<Bound<'py, PyAny>>>>,
    short_rate: Option<Vec<Option<Bound<'py, PyAny>>>>,
    audits: Option<Vec<Change<'py>>>,
) -> PyResult<Bound<'py, PyDict>> {
    let kind =
        PeriodKind::from_name(kind).ok_or_else(|| unknown_name("kind", kind, PeriodKind::NAMES))?;
    let method = EarningMethod::from_name(method)
        .ok_or_else(|| unknown_name("method", method, EarningMethod::NAMES))?;
    let policies = policies(
        &effective,
        &expiration,
        &amount,
        label,
        changes,
        cancellation,
        short_rate,
        audits,
    )?;
    let windows = Windows::new(to_dates(&windows)?).map_err(to_py)?;
    let valuation = valuation.as_ref().map(to_date).transpose()?;
    let table =
        core_earned_exposure(&policies, &windows, kind, method, valuation).map_err(to_py)?;
    let rows = table.rows();
    let column = |f: fn(&prospicio_pricing::earned::EarnedRow) -> f64| -> Vec<f64> {
        rows.iter().map(f).collect()
    };
    let d = PyDict::new(py);
    d.set_item(
        "label",
        rows.iter().map(|r| r.label.clone()).collect::<Vec<_>>(),
    )?;
    d.set_item(
        "from",
        rows.iter().map(|r| r.from.to_string()).collect::<Vec<_>>(),
    )?;
    d.set_item(
        "to",
        rows.iter().map(|r| r.to.to_string()).collect::<Vec<_>>(),
    )?;
    d.set_item("written", column(|r| r.written))?;
    d.set_item("earned", column(|r| r.earned))?;
    d.set_item("unearned", column(|r| r.unearned))?;
    d.set_item("in_force", column(|r| r.in_force))?;
    Ok(d)
}

/// The dates between calendar windows: years, quarters or months from 1
/// January of ``first_year`` through 31 December of ``last_year``.
///
/// Parameters
/// ----------
/// first_year, last_year : int
/// by : {"year", "quarter", "month"}, default "year"
///
/// Returns
/// -------
/// list of str
///     ISO dates, one more than there are windows.
///
/// Examples
/// --------
/// >>> from prospicio.pricing import calendar_windows
/// >>> calendar_windows(2024, 2024, by="quarter")
/// ['2024-01-01', '2024-04-01', '2024-07-01', '2024-10-01', '2025-01-01']
#[pyfunction]
#[pyo3(signature = (first_year, last_year, by = "year"))]
pub(crate) fn calendar_windows(first_year: i32, last_year: i32, by: &str) -> PyResult<Vec<String>> {
    let windows = Windows::calendar(by, first_year, last_year).map_err(to_py)?;
    Ok(windows.bounds().iter().map(Date::to_string).collect())
}

/// The amount in force on a date: the sum of the full-term amounts, as
/// they stand that day, of the policies effective on or before it and not
/// yet expired or cancelled. A snapshot, with no regard to how long each
/// policy runs.
///
/// Parameters
/// ----------
/// effective, expiration : list of datetime.date or str
/// amount : list of float
/// date : datetime.date or str
/// changes : list of (int, date, float), optional
/// cancellation : list of (date or None), optional
///     As in ``earned_exposure``.
///
/// Returns
/// -------
/// float
///
/// Examples
/// --------
/// >>> from prospicio.pricing import in_force
/// >>> in_force(["2011-07-01"], ["2012-07-01"], [400.0], "2012-01-01",
/// ...          changes=[(0, "2012-01-01", 800.0)])
/// 800.0
#[pyfunction]
#[pyo3(signature = (effective, expiration, amount, date, changes = None, cancellation = None))]
pub(crate) fn in_force<'py>(
    effective: Vec<Bound<'py, PyAny>>,
    expiration: Vec<Bound<'py, PyAny>>,
    amount: Vec<f64>,
    date: Bound<'py, PyAny>,
    changes: Option<Vec<Change<'py>>>,
    cancellation: Option<Vec<Option<Bound<'py, PyAny>>>>,
) -> PyResult<f64> {
    let policies = policies(
        &effective,
        &expiration,
        &amount,
        None,
        changes,
        cancellation,
        None,
        None,
    )?;
    Ok(core_in_force(&policies, to_date(&date)?))
}

/// A short-rate table: the earned share of the term by the share of the
/// term elapsed, for a cancellation that keeps more than the pro-rata
/// premium, as a bureau or a company files it.
///
/// The knots ``(elapsed, earned)`` are shares of the term, read by linear
/// interpolation. The first knot is at ``elapsed = 0`` and the last at
/// ``(1, 1)``; the elapsed shares increase, the earned shares do not
/// decrease, and every earned share is at least its elapsed share. No
/// bureau's table is shipped: the caller supplies one.
///
/// Parameters
/// ----------
/// knots : list of (float, float)
///
/// Raises
/// ------
/// ValueError
///     For fewer than two knots, a share outside ``[0, 1]``, a first knot
///     not at elapsed 0 or a last not at ``(1, 1)``, elapsed shares that do
///     not increase, earned shares that decrease, or a share earned below
///     pro rata.
///
/// Examples
/// --------
/// >>> from prospicio.pricing import ShortRateTable
/// >>> table = ShortRateTable([(0.0, 0.1), (0.5, 0.6), (1.0, 1.0)])
/// >>> round(table.earned_share(0.25), 12)
/// 0.35
#[pyclass(name = "ShortRateTable", module = "prospicio.pricing", frozen)]
pub(crate) struct PyShortRateTable {
    inner: ShortRateTable,
}

#[pymethods]
impl PyShortRateTable {
    #[new]
    fn new(knots: Vec<(f64, f64)>) -> PyResult<Self> {
        Ok(Self {
            inner: ShortRateTable::new(knots).map_err(to_py)?,
        })
    }

    /// The knots, each ``(elapsed share, earned share)``, as given.
    #[getter]
    fn knots(&self) -> Vec<(f64, f64)> {
        self.inner.knots().to_vec()
    }

    /// The short-rate earned share of the term when ``elapsed`` of it has
    /// run, interpolated linearly; ``elapsed`` is clamped to ``[0, 1]``.
    ///
    /// Parameters
    /// ----------
    /// elapsed : float
    ///
    /// Returns
    /// -------
    /// float
    fn earned_share(&self, elapsed: f64) -> f64 {
        self.inner.earned_share(elapsed)
    }

    fn __repr__(&self) -> String {
        format!("ShortRateTable(knots={:?})", self.inner.knots())
    }
}

/// How much premium the insurer keeps when a policy is cancelled short
/// rate: a fixed penalty or a ``ShortRateTable``.
///
/// Build one with ``ShortRate.penalty`` or ``ShortRate.table``, and give it
/// to ``earned_exposure`` through ``short_rate``.
///
/// Examples
/// --------
/// >>> from prospicio.pricing import ShortRate, ShortRateTable
/// >>> ShortRate.penalty(0.1).retained_share(0.3)
/// 0.1
/// >>> table = ShortRateTable([(0.0, 0.1), (0.25, 0.4), (1.0, 1.0)])
/// >>> round(ShortRate.table(table).retained_share(0.25), 12)
/// 0.2
#[pyclass(name = "ShortRate", module = "prospicio.pricing", frozen)]
pub(crate) struct PyShortRate {
    inner: ShortRate,
}

#[pymethods]
impl PyShortRate {
    /// The share of the pro-rata unearned premium kept as a penalty, in
    /// ``[0, 1]``, whenever the policy is cancelled: 0.1 returns 90% of
    /// pro rata, 0 is a pro-rata cancellation and 1 returns nothing.
    ///
    /// Parameters
    /// ----------
    /// share : float
    ///
    /// Returns
    /// -------
    /// ShortRate
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If ``share`` is not finite or outside ``[0, 1]``.
    #[staticmethod]
    fn penalty(share: f64) -> PyResult<Self> {
        let rate = ShortRate::Penalty(share);
        rate.retained_share(0.0).map_err(to_py)?;
        Ok(Self { inner: rate })
    }

    /// A short rate read from a table of the earned share by the share of
    /// the term elapsed.
    ///
    /// Parameters
    /// ----------
    /// table : ShortRateTable
    ///
    /// Returns
    /// -------
    /// ShortRate
    #[staticmethod]
    fn table(table: PyRef<'_, PyShortRateTable>) -> Self {
        Self {
            inner: ShortRate::Table(table.inner.clone()),
        }
    }

    /// The share of the pro-rata unearned premium the insurer keeps when
    /// ``elapsed`` of the term has run, in ``[0, 1]``. For a table earning
    /// ``s`` at ``elapsed = t`` it is ``(s - t) / (1 - t)``; at the end of
    /// the term nothing is unearned and it is 0.
    ///
    /// Parameters
    /// ----------
    /// elapsed : float
    ///
    /// Returns
    /// -------
    /// float
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If ``elapsed`` is not finite.
    fn retained_share(&self, elapsed: f64) -> PyResult<f64> {
        self.inner.retained_share(elapsed).map_err(to_py)
    }

    /// ``"penalty"`` or ``"table"``.
    #[getter]
    fn kind(&self) -> &'static str {
        match &self.inner {
            ShortRate::Penalty(_) => "penalty",
            ShortRate::Table(_) => "table",
            _ => "other",
        }
    }

    /// The penalty share (a float) or the ``ShortRateTable``.
    #[getter]
    fn value(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match &self.inner {
            ShortRate::Penalty(p) => Ok(p.into_pyobject(py)?.into_any().unbind()),
            ShortRate::Table(t) => {
                Ok(Py::new(py, PyShortRateTable { inner: t.clone() })?.into_any())
            }
            other => Err(PyValueError::new_err(format!(
                "no value for the short rate {other:?}"
            ))),
        }
    }

    fn __repr__(&self) -> String {
        match &self.inner {
            ShortRate::Penalty(p) => format!("ShortRate.penalty({p})"),
            ShortRate::Table(t) => {
                format!("ShortRate.table(ShortRateTable(knots={:?}))", t.knots())
            }
            other => {
                format!("ShortRate({other:?})")
            }
        }
    }
}

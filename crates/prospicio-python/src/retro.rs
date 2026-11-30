//! Python bindings for `prospicio_pricing::retro`: the insurance charge
//! and savings (Table M, Table L), a retrospective rating plan, a large
//! deductible plan and a participating dividend plan.

use prospicio_pricing::retro::{
    DeductiblePlan, DeductibleQuote, DividendPlan, DividendResult, InsuranceCharge, RetroPlan,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::distributions::PyGrid;
use crate::reinsurance::PyLossSensitivePremium;
use crate::to_py;

/// The insurance charge and savings of an aggregate loss distribution, at
/// any entry ratio: a Table M without the rows.
///
/// For aggregate losses ``A`` with mean ``E`` and an entry ratio ``r``,
/// the charge is ``phi(r) = E[max(A / E - r, 0)]`` and the savings
/// ``psi(r) = E[max(r - A / E, 0)]``, with ``phi(r) - psi(r) = 1 - r``.
///
/// Build one with ``InsuranceCharge.from_grid`` (an aggregate on a grid,
/// from ``fft`` or ``panjer``) or ``InsuranceCharge.from_sample``
/// (simulated or observed totals). With a per-occurrence limit, build it
/// from the limited aggregate (the limited Table M) and call ``table_l``
/// for a Table L.
///
/// Examples
/// --------
/// >>> from prospicio.pricing import InsuranceCharge
/// >>> table = InsuranceCharge.from_sample([0.0, 50.0, 100.0, 250.0])
/// >>> table.expected
/// 100.0
/// >>> table.charge(1.0), table.savings(1.0)
/// (0.375, 0.375)
#[pyclass(name = "InsuranceCharge", module = "prospicio.pricing", frozen)]
pub(crate) struct PyInsuranceCharge {
    inner: InsuranceCharge,
}

#[pymethods]
impl PyInsuranceCharge {
    /// The table of an aggregate loss distribution on a grid.
    ///
    /// Parameters
    /// ----------
    /// aggregate : Grid
    ///     The aggregate losses, as ``fft`` or ``panjer`` return them.
    ///
    /// Returns
    /// -------
    /// InsuranceCharge
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If the grid's mean is not positive.
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.distributions import Grid
    /// >>> from prospicio.pricing import InsuranceCharge
    /// >>> agg = Grid(50.0, [0.25, 0.25, 0.25, 0.0, 0.0, 0.25])
    /// >>> InsuranceCharge.from_grid(agg).charge(0.5)
    /// 0.625
    #[staticmethod]
    fn from_grid(aggregate: PyRef<'_, PyGrid>) -> PyResult<Self> {
        Ok(Self {
            inner: InsuranceCharge::from_severity(aggregate.inner.clone()).map_err(to_py)?,
        })
    }

    /// The table of a sample of aggregate losses, each equally likely:
    /// simulated years, or the experience of a group of similar risks.
    ///
    /// Parameters
    /// ----------
    /// losses : list of float
    ///     The totals, in any order.
    ///
    /// Returns
    /// -------
    /// InsuranceCharge
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If the sample is empty, holds a negative or non-finite loss, or
    ///     has mean zero.
    #[staticmethod]
    fn from_sample(losses: Vec<f64>) -> PyResult<Self> {
        Ok(Self {
            inner: InsuranceCharge::from_sample(&losses).map_err(to_py)?,
        })
    }

    /// This table of a limited aggregate as a Table L: entry ratios become
    /// multiples of the unlimited expected loss, and the charge takes on
    /// the share of losses the per-occurrence limit removes.
    ///
    /// Parameters
    /// ----------
    /// unlimited_expected : float
    ///     The expected aggregate loss without the limit.
    ///
    /// Returns
    /// -------
    /// InsuranceCharge
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If ``unlimited_expected`` is below the limited mean or not
    ///     finite, or the table is already a Table L.
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.pricing import InsuranceCharge
    /// >>> limited = InsuranceCharge.from_sample([110.0, 100.0, 0.0, 200.0])
    /// >>> table = limited.table_l(132.5)
    /// >>> round(table.loss_elimination, 6)
    /// 0.226415
    /// >>> table.charge(0.0)
    /// 1.0
    fn table_l(&self, unlimited_expected: f64) -> PyResult<Self> {
        Ok(Self {
            inner: self
                .inner
                .clone()
                .table_l(unlimited_expected)
                .map_err(to_py)?,
        })
    }

    /// What the entry ratios multiply: the expected aggregate loss, and
    /// for a Table L the expected loss without the limit.
    #[getter]
    fn expected(&self) -> f64 {
        self.inner.expected()
    }

    /// A Table L's share of expected losses removed by the limit; 0 for
    /// any other table.
    #[getter]
    fn loss_elimination(&self) -> f64 {
        self.inner.loss_elimination()
    }

    /// The insurance charge ``phi(r)``.
    ///
    /// Parameters
    /// ----------
    /// entry_ratio : float
    ///
    /// Returns
    /// -------
    /// float
    fn charge(&self, entry_ratio: f64) -> f64 {
        self.inner.charge(entry_ratio)
    }

    /// The insurance savings ``psi(r) = phi(r) + r - 1``.
    ///
    /// Parameters
    /// ----------
    /// entry_ratio : float
    ///
    /// Returns
    /// -------
    /// float
    fn savings(&self, entry_ratio: f64) -> f64 {
        self.inner.savings(entry_ratio)
    }

    /// The table at the given entry ratios.
    ///
    /// Parameters
    /// ----------
    /// entry_ratios : list of float
    ///
    /// Returns
    /// -------
    /// dict
    ///     Columns ``entry_ratio``, ``charge`` and ``savings``, one value
    ///     per entry ratio, in their order.
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.pricing import InsuranceCharge
    /// >>> t = InsuranceCharge.from_sample([0.0, 50.0, 100.0, 250.0]).table([0.0, 0.5, 1.0])
    /// >>> t["charge"], t["savings"]
    /// ([1.0, 0.625, 0.375], [0.0, 0.125, 0.375])
    fn table<'py>(&self, py: Python<'py>, entry_ratios: Vec<f64>) -> PyResult<Bound<'py, PyDict>> {
        let rows = self.inner.table(&entry_ratios);
        let d = PyDict::new(py);
        d.set_item("entry_ratio", entry_ratios)?;
        d.set_item("charge", rows.iter().map(|r| r.charge).collect::<Vec<_>>())?;
        d.set_item(
            "savings",
            rows.iter().map(|r| r.savings).collect::<Vec<_>>(),
        )?;
        Ok(d)
    }

    fn __repr__(&self) -> String {
        format!(
            "InsuranceCharge(expected={}, loss_elimination={})",
            self.inner.expected(),
            self.inner.loss_elimination()
        )
    }
}

/// A retrospective rating plan: the premium ``T (b + c L)`` for losses
/// ``L``, no less than a minimum and no more than a maximum.
///
/// Amounts are in money. A plan with a loss limit takes ``L`` as the
/// losses with each occurrence limited, and is balanced against a Table L.
///
/// Parameters
/// ----------
/// expected_loss : float
///     The expected losses ``E``, without any loss limit.
/// expense : float
///     Expenses and profit ``e``, excluding the premium tax.
/// loss_conversion : float, default 1.0
///     The loss conversion factor ``c``.
/// tax_multiplier : float, default 1.0
///     The tax multiplier ``T``.
/// minimum : float, default 0.0
///     The minimum premium ``H``.
/// maximum : float, default inf
///     The maximum premium ``G``.
///
/// Raises
/// ------
/// ValueError
///     Unless ``E``, ``c`` and ``T`` are positive and finite, ``e`` is
///     non-negative and ``0 <= H < G``.
///
/// Examples
/// --------
/// >>> from prospicio.pricing import InsuranceCharge, RetroPlan
/// >>> losses = [0.0, 10.0, 30.0, 50.0, 70.0, 90.0, 120.0, 150.0, 200.0, 280.0]
/// >>> plan = RetroPlan(100.0, 30.0, loss_conversion=1.1, tax_multiplier=1.03,
/// ...                  minimum=80.0, maximum=220.0)
/// >>> balanced = plan.balance(InsuranceCharge.from_sample(losses))
/// >>> terms = plan.loss_sensitive_premium(balanced["basic"])
/// >>> mean = sum(terms.premium(losses)) / 10
/// >>> round(mean, 9) == round(plan.guaranteed_cost(), 9)
/// True
#[pyclass(name = "RetroPlan", module = "prospicio.pricing", frozen)]
pub(crate) struct PyRetroPlan {
    inner: RetroPlan,
}

#[pymethods]
impl PyRetroPlan {
    #[new]
    #[pyo3(signature = (expected_loss, expense, loss_conversion = 1.0, tax_multiplier = 1.0, minimum = 0.0, maximum = f64::INFINITY))]
    fn new(
        expected_loss: f64,
        expense: f64,
        loss_conversion: f64,
        tax_multiplier: f64,
        minimum: f64,
        maximum: f64,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: RetroPlan::new(
                expected_loss,
                expense,
                loss_conversion,
                tax_multiplier,
                minimum,
                maximum,
            )
            .map_err(to_py)?,
        })
    }

    /// The guaranteed-cost premium ``T (e + E)``.
    ///
    /// Returns
    /// -------
    /// float
    fn guaranteed_cost(&self) -> f64 {
        self.inner.guaranteed_cost()
    }

    /// The plan's premium terms under a basic premium, as a
    /// ``prospicio.reinsurance.LossSensitivePremium``: ``T (b + c L)`` for
    /// a year's losses ``L``, between the minimum and the maximum, with
    /// the tax multiplier folded into its basic premium and its loss
    /// conversion factor.
    ///
    /// Parameters
    /// ----------
    /// basic : float
    ///     The basic premium ``b``, before the tax multiplier.
    ///
    /// Returns
    /// -------
    /// prospicio.reinsurance.LossSensitivePremium
    ///     Its ``premium(losses)`` is the retrospective premium of each of
    ///     a list of losses.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If ``basic`` is negative or not finite.
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.pricing import RetroPlan
    /// >>> plan = RetroPlan(100.0, 30.0, 1.1, 1.03, minimum=80.0, maximum=220.0)
    /// >>> terms = plan.loss_sensitive_premium(25.0)
    /// >>> terms.premium([0.0, 400.0])
    /// [80.0, 220.0]
    fn loss_sensitive_premium(&self, basic: f64) -> PyResult<PyLossSensitivePremium> {
        Ok(PyLossSensitivePremium {
            inner: self.inner.loss_sensitive_premium(basic).map_err(to_py)?,
        })
    }

    /// The basic premium at which the plan collects the guaranteed-cost
    /// premium on average.
    ///
    /// Parameters
    /// ----------
    /// charge : InsuranceCharge
    ///     The table of the plan's aggregate losses, on the plan's expected
    ///     losses: a Table M, or with a loss limit a Table L.
    ///
    /// Returns
    /// -------
    /// dict
    ///     ``basic``, ``entry_ratio_minimum`` and ``entry_ratio_maximum``
    ///     (where the minimum and the maximum bind; the first is negative
    ///     when the minimum never binds), ``net_insurance_charge`` and
    ///     ``expected_premium``.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If the table's expected loss is not the plan's, or the minimum
    ///     is at least the guaranteed-cost premium, or the maximum at most
    ///     it, or the minimum is high enough that only a negative basic
    ///     premium would balance the plan.
    fn balance<'py>(
        &self,
        py: Python<'py>,
        charge: PyRef<'_, PyInsuranceCharge>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let b = self.inner.balance(&charge.inner).map_err(to_py)?;
        let d = PyDict::new(py);
        d.set_item("basic", b.basic)?;
        d.set_item("entry_ratio_minimum", b.entry_ratio_minimum)?;
        d.set_item("entry_ratio_maximum", b.entry_ratio_maximum)?;
        d.set_item("net_insurance_charge", b.net_insurance_charge)?;
        d.set_item("expected_premium", b.expected_premium)?;
        Ok(d)
    }
}

/// A large deductible policy: the insured reimburses the insurer for each
/// occurrence's losses up to a per-occurrence deductible, and for no more
/// than an aggregate limit ``M`` in the year; the insurer keeps the rest.
///
/// The premium is balanced as a retrospective plan is: a guaranteed-cost
/// policy would charge ``T (e + E)``; under the deductible the insured
/// instead pays the premium ``P`` and is billed ``c R`` for its expected
/// reimbursements ``R``, and the premium makes up the rest,
/// ``P = T (e + E - (1 - u) c R)`` with ``u`` the share of the bill the
/// insurer expects not to collect. ``quote`` reads the plan's amounts from
/// an ``InsuranceCharge``: a Table L of the losses held to the
/// per-occurrence deductible (``InsuranceCharge.table_l``) on ``E``, or the
/// Table M of the whole aggregate when there is no per-occurrence
/// deductible.
///
/// Parameters
/// ----------
/// expected_loss : float
///     The unlimited expected losses ``E``.
/// aggregate_limit : float
///     The aggregate limit ``M`` on the reimbursements; ``inf`` for none.
/// expense : float
///     Expenses and profit ``e``.
/// loss_conversion : float, default 1.0
///     The loss conversion factor ``c`` on the reimbursements.
/// tax_multiplier : float, default 1.0
///     The tax multiplier ``T``, applied to the premium only.
/// uncollectible : float, default 0.0
///     The share ``u`` of the billed reimbursements the insurer expects
///     not to collect, loaded into the premium.
///
/// Raises
/// ------
/// ValueError
///     Unless ``E``, ``c`` and ``T`` are positive and finite, ``e`` is
///     non-negative and finite, ``M`` is non-negative (infinity allowed)
///     and ``0 <= u <= 1``.
///
/// Examples
/// --------
/// >>> from prospicio.pricing import DeductiblePlan, InsuranceCharge
/// >>> years = [0.0, 10.0, 30.0, 50.0, 70.0, 90.0, 120.0, 150.0, 200.0, 280.0]
/// >>> table = InsuranceCharge.from_sample(years)
/// >>> plan = DeductiblePlan(100.0, 0.0, 30.0)
/// >>> plan.quote(table).premium == plan.guaranteed_cost()
/// True
#[pyclass(name = "DeductiblePlan", module = "prospicio.pricing", frozen)]
pub(crate) struct PyDeductiblePlan {
    inner: DeductiblePlan,
}

#[pymethods]
impl PyDeductiblePlan {
    #[new]
    #[pyo3(signature = (expected_loss, aggregate_limit, expense, loss_conversion = 1.0, tax_multiplier = 1.0, uncollectible = 0.0))]
    fn new(
        expected_loss: f64,
        aggregate_limit: f64,
        expense: f64,
        loss_conversion: f64,
        tax_multiplier: f64,
        uncollectible: f64,
    ) -> PyResult<Self> {
        let inner = DeductiblePlan::new(
            expected_loss,
            aggregate_limit,
            expense,
            loss_conversion,
            tax_multiplier,
        )
        .and_then(|plan| plan.with_uncollectible(uncollectible))
        .map_err(to_py)?;
        Ok(Self { inner })
    }

    /// The guaranteed-cost premium ``T (e + E)``: the premium with no
    /// deductible, which an aggregate limit of 0 gives too.
    ///
    /// Returns
    /// -------
    /// float
    fn guaranteed_cost(&self) -> f64 {
        self.inner.guaranteed_cost()
    }

    /// The plan's expected amounts under the aggregate distribution
    /// behind ``charge``.
    ///
    /// Parameters
    /// ----------
    /// charge : InsuranceCharge
    ///     A Table L of the losses held to the per-occurrence deductible
    ///     on the plan's expected loss, or the Table M of the whole
    ///     aggregate when there is no per-occurrence deductible.
    ///
    /// Returns
    /// -------
    /// DeductibleQuote
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If the table's expected loss is not the plan's (a limited Table
    ///     M not turned into a Table L), if the reimbursements billed
    ///     exceed the expenses and expected losses so that the premium
    ///     would be negative, or if an amount is not finite.
    fn quote(&self, charge: PyRef<'_, PyInsuranceCharge>) -> PyResult<PyDeductibleQuote> {
        Ok(PyDeductibleQuote {
            inner: self.inner.quote(&charge.inner).map_err(to_py)?,
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "DeductiblePlan(guaranteed_cost={})",
            self.inner.guaranteed_cost()
        )
    }
}

/// The expected amounts of a ``DeductiblePlan``, from ``quote``.
///
/// Attributes
/// ----------
/// entry_ratio : float
///     The entry ratio of the aggregate limit, ``M / E``; infinite with no
///     aggregate limit.
/// per_occurrence_excess : float
///     The insurer's expected losses above the per-occurrence deductible.
/// aggregate_excess : float
///     The insurer's expected losses above the aggregate limit.
/// insurer_loss : float
///     The insurer's whole expected loss: the two above.
/// reimbursement : float
///     The insured's expected reimbursement ``R``.
/// billed : float
///     What the insured is expected to be billed for it, ``c R``.
/// uncollectible : float
///     The part of the bill the insurer expects not to collect.
/// premium : float
///     The premium ``P = T (e + E - (1 - u) c R)``.
/// insured_cost : float
///     The insured's expected cost, ``P + c R``.
#[pyclass(name = "DeductibleQuote", module = "prospicio.pricing", frozen)]
pub(crate) struct PyDeductibleQuote {
    inner: DeductibleQuote,
}

#[pymethods]
impl PyDeductibleQuote {
    /// The entry ratio of the aggregate limit, ``M / E``; infinite with no
    /// aggregate limit.
    #[getter]
    fn entry_ratio(&self) -> f64 {
        self.inner.entry_ratio
    }

    /// The insurer's expected losses above the per-occurrence deductible.
    #[getter]
    fn per_occurrence_excess(&self) -> f64 {
        self.inner.per_occurrence_excess
    }

    /// The insurer's expected losses above the aggregate limit.
    #[getter]
    fn aggregate_excess(&self) -> f64 {
        self.inner.aggregate_excess
    }

    /// The insurer's whole expected loss: the per-occurrence and the
    /// aggregate excess.
    #[getter]
    fn insurer_loss(&self) -> f64 {
        self.inner.insurer_loss
    }

    /// The insured's expected reimbursement ``R``.
    #[getter]
    fn reimbursement(&self) -> f64 {
        self.inner.reimbursement
    }

    /// What the insured is expected to be billed for it, ``c R``.
    #[getter]
    fn billed(&self) -> f64 {
        self.inner.billed
    }

    /// The part of the bill the insurer expects not to collect.
    #[getter]
    fn uncollectible(&self) -> f64 {
        self.inner.uncollectible
    }

    /// The premium ``P = T (e + E - (1 - u) c R)``.
    #[getter]
    fn premium(&self) -> f64 {
        self.inner.premium
    }

    /// The insured's expected cost, ``P + c R``.
    #[getter]
    fn insured_cost(&self) -> f64 {
        self.inner.insured_cost
    }

    fn __repr__(&self) -> String {
        format!(
            "DeductibleQuote(insurer_loss={}, reimbursement={}, premium={}, insured_cost={})",
            self.inner.insurer_loss,
            self.inner.reimbursement,
            self.inner.premium,
            self.inner.insured_cost
        )
    }
}

/// A participating policy: the premium ``P`` is paid up front, and at
/// expiration the insurer returns a dividend
/// ``D(L) = f P + min(D_max, s max(L_0 - L, 0))`` that grows as the year's
/// losses ``L`` fall below a threshold ``L_0``.
///
/// The expected sliding dividend is read from the savings of the losses'
/// table (an ``InsuranceCharge``). The flat part is paid whatever the
/// losses.
///
/// Parameters
/// ----------
/// premium : float
///     The premium ``P``.
/// share : float
///     The share ``s`` of the shortfall below the threshold returned, in
///     ``(0, 1]``.
/// flat : float, default 0.0
///     The flat dividend ``f``, a share of the premium, in ``[0, 1)``.
/// maximum : float, default inf
///     The cap ``D_max`` on the sliding dividend; ``inf`` for none.
///
/// Raises
/// ------
/// ValueError
///     Unless ``P`` is positive and finite, ``0 < s <= 1``,
///     ``0 <= f < 1`` and ``D_max`` is non-negative (infinity allowed).
///
/// Examples
/// --------
/// >>> from prospicio.pricing import DividendPlan, InsuranceCharge
/// >>> table = InsuranceCharge.from_sample([60.0])
/// >>> plan = DividendPlan(100.0, 0.5)
/// >>> plan.evaluate(table, 70.0).expected_dividend
/// 5.0
/// >>> round(plan.balance(table, 95.0).threshold, 9)
/// 70.0
#[pyclass(name = "DividendPlan", module = "prospicio.pricing", frozen)]
pub(crate) struct PyDividendPlan {
    inner: DividendPlan,
}

#[pymethods]
impl PyDividendPlan {
    #[new]
    #[pyo3(signature = (premium, share, flat = 0.0, maximum = f64::INFINITY))]
    fn new(premium: f64, share: f64, flat: f64, maximum: f64) -> PyResult<Self> {
        Ok(Self {
            inner: DividendPlan::new(premium, share, flat, maximum).map_err(to_py)?,
        })
    }

    /// The premium ``P``.
    #[getter]
    fn premium(&self) -> f64 {
        self.inner.premium()
    }

    /// The dividend ``D(L)`` for the losses ``L`` at the threshold
    /// ``L_0``.
    ///
    /// Parameters
    /// ----------
    /// threshold : float
    /// loss : float
    ///
    /// Returns
    /// -------
    /// float
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If the threshold or the losses are not finite.
    fn dividend(&self, threshold: f64, loss: f64) -> PyResult<f64> {
        for (name, value) in [("threshold", threshold), ("loss", loss)] {
            if !value.is_finite() {
                return Err(PyValueError::new_err(format!(
                    "{name} must be finite, got {value}"
                )));
            }
        }
        Ok(self.inner.dividend(threshold, loss))
    }

    /// The expected dividend at the threshold ``L_0`` under the losses'
    /// distribution behind ``charge``.
    ///
    /// Parameters
    /// ----------
    /// charge : InsuranceCharge
    ///     A Table M of the losses the dividend reads, or a Table L when
    ///     they are held to a per-occurrence limit.
    /// threshold : float
    ///
    /// Returns
    /// -------
    /// DividendResult
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     Unless the threshold is non-negative and finite.
    fn evaluate(
        &self,
        charge: PyRef<'_, PyInsuranceCharge>,
        threshold: f64,
    ) -> PyResult<PyDividendResult> {
        Ok(PyDividendResult {
            inner: self
                .inner
                .evaluate(&charge.inner, threshold)
                .map_err(to_py)?,
        })
    }

    /// The threshold ``L_0`` at which the expected net premium
    /// ``P - E[D]`` is ``net_premium``: for example the guaranteed-cost
    /// premium the plan must still collect.
    ///
    /// Parameters
    /// ----------
    /// charge : InsuranceCharge
    /// net_premium : float
    ///
    /// Returns
    /// -------
    /// DividendResult
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If the target is not finite, above the premium less the flat
    ///     dividend, or below the premium less the flat dividend and the
    ///     cap (or approached only at no finite threshold).
    fn balance(
        &self,
        charge: PyRef<'_, PyInsuranceCharge>,
        net_premium: f64,
    ) -> PyResult<PyDividendResult> {
        Ok(PyDividendResult {
            inner: self
                .inner
                .balance(&charge.inner, net_premium)
                .map_err(to_py)?,
        })
    }

    fn __repr__(&self) -> String {
        format!("DividendPlan(premium={})", self.inner.premium())
    }
}

/// The expected dividend of a ``DividendPlan`` at a threshold, from
/// ``evaluate`` and ``balance``.
///
/// Attributes
/// ----------
/// threshold : float
///     The threshold loss ``L_0`` below which the sliding dividend is paid.
/// entry_ratio : float
///     Its entry ratio ``L_0 / E``.
/// entry_ratio_cap : float
///     The entry ratio at and below which the cap on the sliding dividend
///     binds; 0 when it never binds.
/// expected_dividend : float
///     The expected dividend ``E[D]``, flat part included.
/// net_premium : float
///     The expected net premium ``P - E[D]``.
/// dividend_ratio : float
///     The expected dividend ratio ``E[D] / P``.
#[pyclass(name = "DividendResult", module = "prospicio.pricing", frozen)]
pub(crate) struct PyDividendResult {
    inner: DividendResult,
}

#[pymethods]
impl PyDividendResult {
    /// The threshold loss ``L_0`` below which the sliding dividend is paid.
    #[getter]
    fn threshold(&self) -> f64 {
        self.inner.threshold
    }

    /// The entry ratio of the threshold, ``L_0 / E``.
    #[getter]
    fn entry_ratio(&self) -> f64 {
        self.inner.entry_ratio
    }

    /// The entry ratio at and below which the cap on the sliding dividend
    /// binds; 0 when it never binds.
    #[getter]
    fn entry_ratio_cap(&self) -> f64 {
        self.inner.entry_ratio_cap
    }

    /// The expected dividend ``E[D]``, flat part included.
    #[getter]
    fn expected_dividend(&self) -> f64 {
        self.inner.expected_dividend
    }

    /// The expected net premium ``P - E[D]``.
    #[getter]
    fn net_premium(&self) -> f64 {
        self.inner.net_premium
    }

    /// The expected dividend ratio ``E[D] / P``.
    #[getter]
    fn dividend_ratio(&self) -> f64 {
        self.inner.dividend_ratio
    }

    fn __repr__(&self) -> String {
        format!(
            "DividendResult(threshold={}, expected_dividend={}, net_premium={})",
            self.inner.threshold, self.inner.expected_dividend, self.inner.net_premium
        )
    }
}

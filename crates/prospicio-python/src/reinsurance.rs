//! `prospicio.reinsurance`: wrappers over `prospicio_aggregate::reinsurance`
//! (layers and towers, applied to simulated losses or on the grid).

use numpy::{PyArrayDescrMethods, PyReadonlyArray1, PyUntypedArray, PyUntypedArrayMethods};
use prospicio_aggregate::{
    AnnualGrids, Commission, DealScale, Deduction, DefaultFactor, EventSet, Layer, LayerStatistics,
    LimitAllocation, LossSensitivePremium, Panel, Payout, Reinsurer, Setoff, StructuralPanel,
    StructuralReinsurer, Tower, TowerGrids, TowerPrice, ViewPrice,
};
use prospicio_prob::PredictiveDistribution;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{
    PyBool, PyByteArray, PyBytes, PyDict, PyFloat, PyInt, PyMemoryView, PyString, PyTuple,
};
use std::collections::HashMap;

use crate::aggregate::{
    AnyCount, PyBivariateReport, PyCompoundMoments, PyCompoundReport, PyEventSet, PyExposure,
    PyJointGrid, PyTimeline,
};
use crate::distributions::{PyGrid, PyPredictiveDistribution};
use crate::risk::PyDistortion;
use crate::to_py;

/// A per-occurrence excess-of-loss layer: ``limit`` xs ``attachment`` on each
/// loss, then annual terms.
///
/// For one year, ``ceded = share * min(max(sum of per-loss recoveries -
/// aggregate_deductible, 0), aggregate_limit)``, less any loss corridor
/// (``with_loss_corridor``) before the annual limit.
///
/// Parameters
/// ----------
/// name : str
/// limit : float
///     Per-occurrence limit; may be ``inf``.
/// attachment : float
/// share : float, default 1.0
///     Placed share, in ``(0, 1]``.
/// aggregate_deductible : float, default 0.0
/// aggregate_limit : float, default inf
/// reinstatements : int, optional
///     Free reinstatements: sets ``aggregate_limit`` to
///     ``limit * (reinstatements + 1)``; cannot be combined with
///     ``aggregate_limit``.
/// premium : float, default 0.0
///     Upfront premium for the placed share: the base of paid
///     reinstatements, ceding and profit commissions and a sliding scale's
///     loss ratio. ``with_rate_on_line``, ``with_premium_rate`` and
///     ``with_deposit_premium`` set it from a quote.
/// reinstatement_rates : list of float, optional
///     Paid reinstatements, one rate per reinstatement as a fraction of
///     ``premium`` (1.0 is 100%), pro rata as to amount. Sets
///     ``aggregate_limit`` to ``limit * (len(reinstatement_rates) + 1)``;
///     cannot be combined with ``aggregate_limit`` or ``reinstatements``.
/// pro_rata_time : bool, default False
///     Paid reinstatements also pro rata as to time: the limit a loss at
///     time ``t`` (the fraction of the year elapsed) uses up is charged at
///     ``1 - t``. Needs ``reinstatement_rates``, and events with times
///     (``EventSet.with_uniform_times``, or ``times=`` in
///     ``EventSet.from_years``).
/// allocation : {"event_order", "pro_rata"}, default "event_order"
///     How the annual terms (aggregate deductible and limit, reinstatements)
///     split the year's recovery among its events. ``"event_order"`` uses
///     the aggregate limit up in the order the events occur, so a later
///     event gets what is left. ``"pro_rata"`` scales every event's
///     recovery by the same factor, the annual recovery after the terms
///     over the one before them. The annual total is the same; the split by
///     event, and so what an inuring stage sees, differs. Cannot be
///     combined with ``pro_rata_time``.
///
/// Raises
/// ------
/// ValueError
///     If a term is out of range, or more than one of ``aggregate_limit``,
///     ``reinstatements`` and ``reinstatement_rates`` is given.
///
/// Examples
/// --------
/// >>> from prospicio.reinsurance import Layer
/// >>> layer = Layer("5x5", 5e6, 5e6, reinstatements=1)
/// >>> layer.ceded([7e6])
/// 2000000.0
/// >>> layer.ceded([12e6, 20e6, 30e6])
/// 10000000.0
/// >>> paid = Layer("10x10", 10.0, 10.0, premium=2.0, reinstatement_rates=[1.0, 0.5])
/// >>> paid.reinstatement_premium([22.0, 12.0])
/// 2.2
/// >>> timed = Layer("10x10", 10.0, 10.0, premium=2.0, reinstatement_rates=[1.0, 0.5],
/// ...               pro_rata_time=True)
/// >>> round(timed.reinstatement_premium([22.0, 12.0], times=[0.25, 0.5]), 12)
/// 1.6
/// >>> Layer("10x5", 10.0, 5.0, reinstatements=1).ceded_by_event([15.0, 20.0, 10.0])
/// [10.0, 10.0, 0.0]
/// >>> Layer("10x5", 10.0, 5.0, reinstatements=1, allocation="pro_rata").ceded_by_event([15.0, 20.0, 10.0])
/// [8.0, 8.0, 4.0]
#[pyclass(name = "Layer", module = "prospicio.reinsurance", frozen)]
pub(crate) struct PyLayer {
    pub(crate) inner: Layer,
}

#[pymethods]
impl PyLayer {
    #[new]
    #[pyo3(signature = (name, limit, attachment, share = 1.0, aggregate_deductible = 0.0, aggregate_limit = None, reinstatements = None, premium = 0.0, reinstatement_rates = None, pro_rata_time = false, allocation = "event_order"))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        name: String,
        limit: f64,
        attachment: f64,
        share: f64,
        aggregate_deductible: f64,
        aggregate_limit: Option<f64>,
        reinstatements: Option<u32>,
        premium: f64,
        reinstatement_rates: Option<Vec<f64>>,
        pro_rata_time: bool,
        allocation: &str,
    ) -> PyResult<Self> {
        let mut layer = Layer::xol(name, limit, attachment)
            .and_then(|l| l.share(share))
            .and_then(|l| l.aggregate_deductible(aggregate_deductible))
            .map_err(to_py)?;
        layer = match (aggregate_limit, reinstatements, reinstatement_rates) {
            (None, None, Some(rates)) => {
                layer.paid_reinstatements(premium, rates).map_err(to_py)?
            }
            (aal, n, None) if aal.is_none() || n.is_none() => {
                let layer = match (aal, n) {
                    (Some(aal), _) => layer.aggregate_limit(aal).map_err(to_py)?,
                    (_, Some(n)) => layer.reinstatements(n).map_err(to_py)?,
                    _ => layer,
                };
                with_premium(layer, premium)?
            }
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "give at most one of aggregate_limit, reinstatements and reinstatement_rates",
                ));
            }
        };
        if pro_rata_time {
            layer = layer.pro_rata_as_to_time().map_err(to_py)?;
        }
        let allocation = match allocation {
            "event_order" => LimitAllocation::EventOrder,
            "pro_rata" => LimitAllocation::ProRata,
            other => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "allocation must be \"event_order\" or \"pro_rata\", not {other:?}"
                )));
            }
        };
        if allocation != LimitAllocation::EventOrder {
            layer = layer.allocation(allocation).map_err(to_py)?;
        }
        Ok(Self { inner: layer })
    }

    /// A quota share ceding ``cession`` of every loss.
    ///
    /// Unlimited cover from the first unit with ``share = cession``.
    ///
    /// Parameters
    /// ----------
    /// name : str
    /// cession : float
    ///     In ``(0, 1]``.
    ///
    /// Returns
    /// -------
    /// Layer
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.reinsurance import Layer
    /// >>> Layer.quota_share("QS", 0.4).ceded([10.0, 5.0])
    /// 6.0
    #[staticmethod]
    fn quota_share(name: String, cession: f64) -> PyResult<Self> {
        let inner = Layer::quota_share(name, cession).map_err(to_py)?;
        Ok(Self { inner })
    }

    /// A surplus treaty: each risk cedes the part of its sum insured above
    /// the retention line ``retention``, up to ``lines`` lines, and the
    /// same share of every loss on it.
    ///
    /// With a retention of 1m and 9 lines (a capacity of 9m), a 5m risk
    /// cedes 80% and a 20m risk 45%. The events must carry sums insured
    /// (``EventSet.from_years(..., sums_insured=...)``); it can inure to a
    /// per-risk excess of loss in a later stage of a ``Tower``.
    ///
    /// Parameters
    /// ----------
    /// name : str
    /// retention : float
    ///     The retention line; positive.
    /// lines : float
    ///     Number of lines of capacity; positive.
    ///
    /// Returns
    /// -------
    /// Layer
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.reinsurance import Layer
    /// >>> s = Layer.surplus("surplus", 1e6, 9.0)
    /// >>> round(s.ceded_with_sums_insured([2e6, 2e6], [5e6, 20e6]))
    /// 2500000
    #[staticmethod]
    fn surplus(name: String, retention: f64, lines: f64) -> PyResult<Self> {
        let inner = Layer::surplus(name, retention, lines).map_err(to_py)?;
        Ok(Self { inner })
    }

    /// Ceded loss for one year's losses on risks with the given sums
    /// insured, one per loss.
    ///
    /// Parameters
    /// ----------
    /// losses : list of float
    /// sums_insured : list of float
    ///
    /// Returns
    /// -------
    /// float
    fn ceded_with_sums_insured(&self, losses: Vec<f64>, sums_insured: Vec<f64>) -> PyResult<f64> {
        if losses.len() != sums_insured.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "give one sum insured per loss",
            ));
        }
        Ok(self.inner.ceded_with_sums_insured(&losses, &sums_insured))
    }

    /// Whether the layer is a surplus treaty, which needs sums insured.
    #[getter]
    fn needs_sums_insured(&self) -> bool {
        self.inner.needs_sums_insured()
    }

    /// Whether the layer cedes from an ``EventSet``'s aggregate part: it is
    /// on the loss with attachment 0 and no limit, as a quota share or a
    /// stop loss is. A layer with a per-occurrence attachment or limit sees
    /// the events alone.
    #[getter]
    fn sees_aggregate_part(&self) -> bool {
        self.inner.sees_aggregate_part()
    }

    /// An aggregate stop-loss: ``limit`` xs ``retention`` on the year's total.
    ///
    /// Covers the total of the losses it sees: gross, or net of earlier
    /// stages in an inuring ``Tower``.
    ///
    /// Parameters
    /// ----------
    /// name : str
    /// limit : float
    ///     Annual limit; may be ``inf``.
    /// retention : float
    ///
    /// Returns
    /// -------
    /// Layer
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.reinsurance import Layer
    /// >>> Layer.stop_loss("SL", 50.0, 100.0).ceded([60.0, 70.0])
    /// 30.0
    #[staticmethod]
    fn stop_loss(name: String, limit: f64, retention: f64) -> PyResult<Self> {
        let inner = Layer::stop_loss(name, limit, retention).map_err(to_py)?;
        Ok(Self { inner })
    }

    /// Layer name.
    #[getter]
    fn name(&self) -> &str {
        &self.inner.name
    }

    /// Per-occurrence limit.
    #[getter]
    fn limit(&self) -> f64 {
        self.inner.limit
    }

    /// Per-occurrence attachment.
    #[getter]
    fn attachment(&self) -> f64 {
        self.inner.attachment
    }

    /// Placed share.
    #[getter]
    fn share(&self) -> f64 {
        self.inner.share
    }

    /// Annual aggregate deductible.
    #[getter]
    fn aggregate_deductible(&self) -> f64 {
        self.inner.aggregate_deductible
    }

    /// Annual aggregate limit.
    #[getter]
    fn aggregate_limit(&self) -> f64 {
        self.inner.aggregate_limit
    }

    /// Upfront premium for the placed share.
    #[getter]
    fn premium(&self) -> f64 {
        self.inner.premium
    }

    /// Rate of each paid reinstatement; empty when reinstatements are free.
    #[getter]
    fn reinstatement_rates(&self) -> Vec<f64> {
        self.inner.reinstatement_rates.clone()
    }

    /// Whether paid reinstatements are pro rata as to time.
    #[getter]
    fn pro_rata_time(&self) -> bool {
        self.inner.pro_rata_time
    }

    /// How the annual terms split the year's recovery among its events:
    /// ``"event_order"`` or ``"pro_rata"``.
    #[getter]
    fn allocation(&self) -> &'static str {
        match self.inner.allocation {
            LimitAllocation::EventOrder => "event_order",
            LimitAllocation::ProRata => "pro_rata",
        }
    }

    /// The losses the layer covers, ``(label, values)``, or None for
    /// every loss.
    #[getter]
    fn scope(&self) -> Option<(String, Vec<String>)> {
        self.inner
            .scope
            .as_ref()
            .map(|s| (s.label.clone(), s.values.clone()))
    }

    /// Whether the layer has a franchise deductible (``with_franchise``).
    #[getter]
    fn franchise(&self) -> bool {
        self.inner.franchise
    }

    /// The end of a disappearing deductible (``with_disappearing``), or
    /// ``None``.
    #[getter]
    fn disappearing(&self) -> Option<f64> {
        self.inner.disappearing
    }

    /// An nth-event cover as ``(n, threshold)``, or ``None``.
    #[getter]
    fn nth_event(&self) -> Option<(u32, f64)> {
        self.inner.nth_event.map(|e| (e.n, e.threshold))
    }

    /// A top-and-drop cover as ``(underlying, attachment)``, or ``None``.
    #[getter]
    fn drop_down(&self) -> Option<(String, f64)> {
        self.inner
            .drop_down
            .as_ref()
            .map(|d| (d.underlying.clone(), d.attachment))
    }

    /// The same layer with a franchise deductible: an occurrence at or
    /// above the attachment is paid from the ground up, ``min(x, limit)``,
    /// and one below it pays nothing. On the loss basis only.
    ///
    /// Returns
    /// -------
    /// Layer
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.reinsurance import Layer
    /// >>> Layer("F", 20.0, 5.0).with_franchise().ceded_by_event([4.0, 5.0, 12.0, 30.0])
    /// [0.0, 5.0, 12.0, 20.0]
    fn with_franchise(&self) -> PyResult<Self> {
        self.map(|l| l.franchise())
    }

    /// The same layer with a disappearing deductible, ``aggregate``'s
    /// ``y xs d1 to d2 disappearing``: the retention falls linearly from the
    /// attachment ``d1`` to 0 as the loss rises from ``d1`` to ``end``, so a
    /// loss pays nothing up to ``d1``, ``k (x - d1)`` with
    /// ``k = end / (end - d1)`` up to ``end`` and the whole loss above, each
    /// capped at the limit. On the loss basis only; not with a franchise or
    /// a top-and-drop cover.
    ///
    /// Parameters
    /// ----------
    /// end : float
    ///     Above the attachment.
    ///
    /// Returns
    /// -------
    /// Layer
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.reinsurance import Layer
    /// >>> Layer("D", 300.0, 50.0).with_disappearing(100.0).ceded_by_event([40.0, 75.0, 250.0, 400.0])
    /// [0.0, 50.0, 250.0, 300.0]
    fn with_disappearing(&self, end: f64) -> PyResult<Self> {
        self.map(|l| l.disappearing(end))
    }

    /// The first three raw moments of one occurrence's recovery at 100%,
    /// before annual terms, for a ground-up loss with distribution
    /// ``severity``, exact for an ordinary, franchise or disappearing
    /// deductible on the loss basis. Divide by ``1 - severity.cdf(attachment)``
    /// for the moments of a loss that reaches the layer, as ``aggregate``
    /// reports a layered severity.
    ///
    /// Parameters
    /// ----------
    /// severity : a severity distribution
    ///
    /// Returns
    /// -------
    /// list of float
    ///     ``[E[g], E[g**2], E[g**3]]``.
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.distributions import Lognormal
    /// >>> from prospicio.reinsurance import Layer
    /// >>> x = Lognormal.from_mean_cv(100.0, 1.0)
    /// >>> m = Layer("D", 300.0, 50.0).with_disappearing(100.0).occurrence_moments(x)
    /// >>> round(m[0] / (1 - x.cdf(50.0)), 6)
    /// 112.607961
    fn occurrence_moments(&self, severity: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
        let sev = crate::distributions::extract_severity(severity)?;
        Ok(self.inner.occurrence_moments(&sev).map_err(to_py)?.to_vec())
    }

    /// The same layer as an nth-event cover: only the ``n``-th and later
    /// events of a year whose loss to the layer exceeds ``threshold`` are
    /// covered; earlier ones, and events at or below the threshold, cede
    /// nothing. Events count in the order given, chronological when the
    /// event set has times. ``with_nth_event(1, attachment)`` is the plain
    /// layer. The grids and annual losses have no events in order and
    /// refuse it.
    ///
    /// Parameters
    /// ----------
    /// n : int
    ///     The first event covered, at least 1.
    /// threshold : float
    ///     The loss an event must exceed to count.
    ///
    /// Returns
    /// -------
    /// Layer
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.reinsurance import Layer
    /// >>> Layer("2nd", 10.0, 5.0).with_nth_event(2, 5.0).ceded_by_event([12.0, 3.0, 9.0, 20.0])
    /// [0.0, 0.0, 4.0, 10.0]
    fn with_nth_event(&self, n: u32, threshold: f64) -> PyResult<Self> {
        self.map(|l| l.nth_event(n, threshold))
    }

    /// The same layer as a top-and-drop cover: it sits at its own
    /// attachment until the annual limit of the layer named
    /// ``underlying`` (earlier in the same stage, with an annual limit) is
    /// used up, and from the next event attaches at ``attachment``, with
    /// the same occurrence and annual limits. On the loss basis only. A
    /// drop-down whose underlying layer never exhausts is the plain layer.
    ///
    /// Parameters
    /// ----------
    /// underlying : str
    /// attachment : float
    ///     Below the layer's own.
    ///
    /// Returns
    /// -------
    /// Layer
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.aggregate import EventSet
    /// >>> from prospicio.reinsurance import Layer, Tower
    /// >>> lower = Layer("lower", 10.0, 10.0, aggregate_limit=20.0)
    /// >>> top = Layer("top", 10.0, 30.0).with_top_and_drop("lower", 10.0)
    /// >>> ce = Tower([lower, top]).ceded_events(EventSet.from_years([[25.0, 25.0, 25.0, 40.0]]), "top")
    /// >>> ce.events(0)
    /// [10.0, 10.0]
    fn with_top_and_drop(&self, underlying: &str, attachment: f64) -> PyResult<Self> {
        self.map(|l| l.top_and_drop(underlying, attachment))
    }

    /// The same layer covering only the losses whose label ``label``
    /// takes one of ``values``: a windstorm treaty on a multi-peril event
    /// set is scoped to ``("peril", ["windstorm"])``.
    ///
    /// The layer's occurrence and annual terms see only those losses, so
    /// another peril's events neither use its annual limit nor count
    /// toward its deductible; the losses it does not cover pass to the
    /// next inuring stage whole. That differs from reading one label's
    /// share of an unscoped layer, whose annual terms every peril uses
    /// up. A tower with a scoped layer needs labelled events
    /// (``Tower.apply``, ``apply_term``, ``apply_timeline``) and refuses
    /// the grids and annual losses.
    ///
    /// Parameters
    /// ----------
    /// label : str
    ///     A label dimension of the events.
    /// values : list of str
    ///     At least one; at least one must occur.
    ///
    /// Returns
    /// -------
    /// Layer
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.aggregate import EventSet
    /// >>> from prospicio.reinsurance import Layer, Tower
    /// >>> e = EventSet.from_years([[20.0, 15.0]]).with_labels({"peril": ["quake", "wind"]})
    /// >>> xl = Layer("10x5", 10.0, 5.0, aggregate_limit=15.0)
    /// >>> wind = Tower([xl.with_scope("peril", ["wind"])]).apply(e)
    /// >>> wind.marginal(("ceded", "10x5", "wind")).mean()
    /// 10.0
    /// >>> Tower([xl]).apply(e).marginal(("ceded", "10x5", "wind")).mean()
    /// 5.0
    fn with_scope(&self, label: &str, values: Vec<String>) -> PyResult<Self> {
        let values: Vec<&str> = values.iter().map(String::as_str).collect();
        self.map(|l| l.scope(label, &values))
    }

    /// The same layer with a loss corridor.
    ///
    /// Of the annual layer loss at 100% after the annual deductible, the
    /// cedant keeps ``retained`` of the part between ``lower`` and
    /// ``upper``; the annual limit then caps what is left, so the reinsurer
    /// still pays up to the full annual limit. Reinstatement premiums
    /// follow the loss after the corridor. A corridor quoted as loss
    /// ratios ``lr`` on the reinsurer's premium ``P`` for a placed share
    /// ``s`` is ``lr * P / s`` (for a quota share, ``P / s`` is the
    /// subject premium).
    ///
    /// Parameters
    /// ----------
    /// lower : float
    ///     Non-negative.
    /// upper : float
    ///     Finite, above ``lower``.
    /// retained : float, default 1.0
    ///     Share of the band the cedant keeps, in ``(0, 1]``.
    ///
    /// Returns
    /// -------
    /// Layer
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.reinsurance import Layer
    /// >>> qs = Layer.quota_share("QS", 0.3).with_loss_corridor(70.0, 90.0)
    /// >>> round(qs.ceded([50.0, 30.0]), 12), round(qs.ceded([120.0]), 12)
    /// (21.0, 30.0)
    #[pyo3(signature = (lower, upper, retained = 1.0))]
    fn with_loss_corridor(&self, lower: f64, upper: f64, retained: f64) -> PyResult<Self> {
        let inner = self
            .inner
            .clone()
            .loss_corridor(lower, upper, retained)
            .map_err(to_py)?;
        Ok(Self { inner })
    }

    /// The loss corridor as ``(lower, upper, retained)``, or ``None``.
    #[getter]
    fn loss_corridor(&self) -> Option<(f64, f64, f64)> {
        self.inner.corridor.map(|c| (c.lower, c.upper, c.retained))
    }

    /// The same layer with its premium set from a deposit quoted for 100%
    /// of the layer: ``premium = share * amount``.
    ///
    /// Parameters
    /// ----------
    /// amount : float
    ///
    /// Returns
    /// -------
    /// Layer
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.reinsurance import Layer
    /// >>> Layer("5x5", 5e6, 5e6, share=0.4).with_deposit_premium(1e6).premium
    /// 400000.0
    fn with_deposit_premium(&self, amount: f64) -> PyResult<Self> {
        self.map(|l| l.deposit_premium(amount))
    }

    /// The same layer with its premium set from a rate on line:
    /// ``premium = share * rol * limit``. Needs a finite limit.
    ///
    /// Parameters
    /// ----------
    /// rol : float
    ///
    /// Returns
    /// -------
    /// Layer
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.reinsurance import Layer
    /// >>> Layer("10x10", 10e6, 10e6).with_rate_on_line(0.125).premium
    /// 1250000.0
    fn with_rate_on_line(&self, rol: f64) -> PyResult<Self> {
        self.map(|l| l.rate_on_line(rol))
    }

    /// The same layer with its premium set as a rate on the subject
    /// premium: ``premium = share * rate * subject_premium``. A quota
    /// share's ceded premium is ``with_premium_rate(1.0, subject_premium)``.
    ///
    /// Parameters
    /// ----------
    /// rate : float
    /// subject_premium : float
    ///
    /// Returns
    /// -------
    /// Layer
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.reinsurance import Layer
    /// >>> Layer.quota_share("QS", 0.3).with_premium_rate(1.0, 1000.0).premium
    /// 300.0
    fn with_premium_rate(&self, rate: f64, subject_premium: f64) -> PyResult<Self> {
        self.map(|l| l.premium_rate(rate, subject_premium))
    }

    /// The same layer with a flat ceding commission: ``rate`` of the
    /// year's premium (the swing-rated premium, if any) is paid back to
    /// the cedant. Reinstatement premiums carry none.
    ///
    /// Parameters
    /// ----------
    /// rate : float
    ///     In ``[0, 1]``.
    ///
    /// Returns
    /// -------
    /// Layer
    fn with_ceding_commission(&self, rate: f64) -> PyResult<Self> {
        self.map(|l| l.ceding_commission(rate))
    }

    /// The same layer with a sliding-scale ceding commission.
    ///
    /// The commission rate at the year's ceded loss ratio (ceded loss over
    /// premium) is interpolated linearly between ``(commission,
    /// loss_ratio)`` anchors and flat beyond the first and last, as
    /// ``aggregate``'s ``slide``. Set the premium first; it cannot be
    /// combined with swing rating or paid reinstatements, and replaces a
    /// flat commission.
    ///
    /// Parameters
    /// ----------
    /// anchors : list of (float, float)
    ///     ``(commission, loss_ratio)`` pairs; the commission must not rise
    ///     with the loss ratio.
    ///
    /// Returns
    /// -------
    /// Layer
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.reinsurance import Layer
    /// >>> qs = (Layer.quota_share("QS", 0.5).with_premium_rate(1.0, 200.0)
    /// ...       .with_sliding_scale([(0.45, 0.60), (0.25, 0.70), (0.19, 0.80)]))
    /// >>> round(qs.ceding_commission_for(65.0), 12)
    /// 35.0
    fn with_sliding_scale(&self, anchors: Vec<(f64, f64)>) -> PyResult<Self> {
        self.map(|l| l.sliding_scale(anchors))
    }

    /// The same layer with a profit commission: ``share`` of ``max(premium
    /// * (1 - allowance) - ceded, 0)``, as ``aggregate``'s ``pc <share>
    /// after <allowance>``.
    ///
    /// The allowance is the reinsurer's expenses and margin as a fraction
    /// of premium, including any ceding commission the contract deducts
    /// before profit. Set the premium first; it cannot be combined with
    /// swing rating or paid reinstatements.
    ///
    /// Parameters
    /// ----------
    /// share : float
    ///     In ``[0, 1]``.
    /// allowance : float, default 0.0
    ///
    /// Returns
    /// -------
    /// Layer
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.reinsurance import Layer
    /// >>> qs = (Layer.quota_share("QS", 0.5).with_premium_rate(1.0, 200.0)
    /// ...       .with_profit_commission(0.25, 0.1))
    /// >>> round(qs.profit_commission_for(60.0), 12)
    /// 7.5
    #[pyo3(signature = (share, allowance = 0.0))]
    fn with_profit_commission(&self, share: f64, allowance: f64) -> PyResult<Self> {
        self.map(|l| l.profit_commission(share, allowance))
    }

    /// The same layer with a no-claims bonus: ``share`` of the year's
    /// premium returned when the layer's ceded loss over the last ``years``
    /// contract years is at most ``threshold``.
    ///
    /// The bonus is figured on its own, beside any sliding scale or profit
    /// commission, on the year's premium as the layer prices it (the
    /// deposit or a swing-rated premium), without reinstatement premium.
    /// ``years > 1`` looks back over the earlier years of a term and needs
    /// ``Tower.apply_term``; a single year, a grid or a ledger refuses it.
    /// Set the premium first.
    ///
    /// Parameters
    /// ----------
    /// share : float
    ///     In ``(0, 1]``.
    /// years : int, default 1
    ///     The years looked at, this one included.
    /// threshold : float, default 0.0
    ///     The most ceded loss over those years that still earns the bonus;
    ///     0 is a claims-free year.
    ///
    /// Returns
    /// -------
    /// Layer
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.reinsurance import Layer
    /// >>> cat = (Layer("20x10", 20.0, 10.0).with_premium_rate(0.1, 20.0)
    /// ...        .with_no_claims_bonus(0.15))
    /// >>> round(cat.no_claims_bonus_for(0.0), 12), cat.no_claims_bonus_for(5.0)
    /// (0.3, 0.0)
    #[pyo3(signature = (share, years = 1, threshold = 0.0))]
    fn with_no_claims_bonus(&self, share: f64, years: u32, threshold: f64) -> PyResult<Self> {
        self.map(|l| l.no_claims_bonus(share, years, threshold))
    }

    /// The same layer, carrying the profit commission's deficits forward
    /// between the years of a term (``Tower.apply_term``).
    ///
    /// A year whose ceded loss exceeds ``premium * (1 - allowance)`` pays no
    /// commission and carries the excess, which later years' profits cover
    /// before any commission is paid. Deficits are used up oldest first.
    /// Set the profit commission first. A single year (``Tower.apply``)
    /// starts with nothing carried.
    ///
    /// Parameters
    /// ----------
    /// years : int, optional
    ///     How many later years a deficit may be carried into; ``None``
    ///     (the default) carries it until it is used up.
    ///
    /// Returns
    /// -------
    /// Layer
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.reinsurance import Layer
    /// >>> qs = (Layer.quota_share("QS", 0.5).with_premium_rate(1.0, 200.0)
    /// ...       .with_profit_commission(0.25, 0.1)
    /// ...       .with_profit_commission_carry_forward())
    /// >>> qs.profit_commissions_over([120.0, 40.0])
    /// [0.0, 5.0]
    #[pyo3(signature = (years = None))]
    fn with_profit_commission_carry_forward(&self, years: Option<u32>) -> PyResult<Self> {
        self.map(|l| l.profit_commission_carry_forward(years))
    }

    /// The same layer, carrying the sliding scale's deficits (ceded loss
    /// above the last anchor's loss ratio), credits (below the first
    /// anchor's) or both forward between the years of a term
    /// (``Tower.apply_term``).
    ///
    /// Each year adds what was carried to its own ceded loss before the
    /// commission is read off the scale, and carries what is then still
    /// beyond the scale's ends. Amounts are used up oldest first. Set the
    /// sliding scale first.
    ///
    /// Parameters
    /// ----------
    /// deficit : bool, default True
    /// credit : bool, default False
    /// years : int, optional
    ///     How many later years an amount may be carried into; ``None``
    ///     (the default) without limit.
    ///
    /// Returns
    /// -------
    /// Layer
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.reinsurance import Layer
    /// >>> qs = (Layer.quota_share("QS", 0.5).with_premium_rate(1.0, 200.0)
    /// ...       .with_sliding_scale([(0.45, 0.60), (0.25, 0.70)])
    /// ...       .with_sliding_scale_carry_forward())
    /// >>> [round(c, 12) for c in qs.ceding_commissions_over([80.0, 55.0])]
    /// [25.0, 35.0]
    #[pyo3(signature = (deficit = true, credit = false, years = None))]
    fn with_sliding_scale_carry_forward(
        &self,
        deficit: bool,
        credit: bool,
        years: Option<u32>,
    ) -> PyResult<Self> {
        self.map(|l| l.sliding_scale_carry_forward(deficit, credit, years))
    }

    /// The profit commission's carry-forward as ``{"years": n}`` (``n`` is
    /// ``None`` without limit), or ``None``.
    #[getter]
    fn profit_commission_carry<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.inner
            .profit_commission_carry
            .map(|cf| {
                let d = PyDict::new(py);
                d.set_item("years", cf.years)?;
                Ok(d)
            })
            .transpose()
    }

    /// The sliding scale's carry-forward as ``{"deficit", "credit",
    /// "years"}``, or ``None``.
    #[getter]
    fn sliding_scale_carry<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.inner
            .sliding_scale_carry
            .map(|cf| {
                let d = PyDict::new(py);
                d.set_item("deficit", cf.deficit)?;
                d.set_item("credit", cf.credit)?;
                d.set_item("years", cf.years)?;
                Ok(d)
            })
            .transpose()
    }

    /// The profit commissions over consecutive years of a term with these
    /// ceded losses, carrying deficits forward if the layer does.
    ///
    /// Parameters
    /// ----------
    /// ceded : list of float
    ///     The layer's ceded loss in each year, at the placed share.
    ///
    /// Returns
    /// -------
    /// list of float
    fn profit_commissions_over(&self, ceded: Vec<f64>) -> Vec<f64> {
        self.inner.profit_commissions_over(&ceded)
    }

    /// The ceding commissions over consecutive years of a term with these
    /// ceded losses, carrying the sliding scale's deficits and credits
    /// forward if the layer does.
    ///
    /// Parameters
    /// ----------
    /// ceded : list of float
    ///
    /// Returns
    /// -------
    /// list of float
    fn ceding_commissions_over(&self, ceded: Vec<f64>) -> Vec<f64> {
        self.inner.ceding_commissions_over(&ceded)
    }

    /// The same layer, swing rated: the year's premium is ``clip(share *
    /// basic + lcm * ceded, share * minimum, share * maximum)``.
    ///
    /// The terms are quoted for 100% of the layer, as in ``aggregate``; the
    /// ceded loss is already at the placed share. The swing premium
    /// replaces the fixed premium in the tower's results. It cannot be
    /// combined with paid reinstatements, a sliding scale or a profit
    /// commission.
    ///
    /// Parameters
    /// ----------
    /// basic : float
    /// lcm : float
    ///     Loss conversion factor, such as ``100 / 80``.
    /// minimum : float, optional
    ///     Defaults to ``basic``.
    /// maximum : float, optional
    ///     Defaults to no cap.
    ///
    /// Returns
    /// -------
    /// Layer
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.reinsurance import Layer
    /// >>> layer = Layer("L", 1000.0, 0.0).with_swing_rating(0.0, 1.25, 100.0, 300.0)
    /// >>> [layer.premium_for(x) for x in (40.0, 200.0, 400.0)]
    /// [100.0, 250.0, 300.0]
    #[pyo3(signature = (basic, lcm, minimum = None, maximum = None))]
    fn with_swing_rating(
        &self,
        basic: f64,
        lcm: f64,
        minimum: Option<f64>,
        maximum: Option<f64>,
    ) -> PyResult<Self> {
        let terms = LossSensitivePremium::new(basic, lcm, minimum, maximum).map_err(to_py)?;
        self.map(|l| l.swing_rated(terms))
    }

    /// The flat ceding commission rate, or ``None`` (also when the
    /// commission slides).
    #[getter]
    fn ceding_commission(&self) -> Option<f64> {
        match self.inner.commission {
            Some(Commission::Flat(c)) => Some(c),
            _ => None,
        }
    }

    /// The sliding scale's ``(commission, loss_ratio)`` anchors in
    /// increasing loss ratio, or ``None``.
    #[getter]
    fn sliding_scale(&self) -> Option<Vec<(f64, f64)>> {
        match &self.inner.commission {
            Some(Commission::SlidingScale(a)) => Some(a.clone()),
            _ => None,
        }
    }

    /// The profit commission as ``(share, allowance)``, or ``None``.
    #[getter]
    fn profit_commission(&self) -> Option<(f64, f64)> {
        self.inner
            .profit_commission
            .map(|pc| (pc.share, pc.allowance))
    }

    /// The no-claims bonus as ``(share, years, threshold)``, or ``None``.
    #[getter]
    fn no_claims_bonus(&self) -> Option<(f64, u32, f64)> {
        self.inner
            .no_claims_bonus
            .map(|b| (b.share, b.years, b.threshold))
    }

    /// The swing rating at 100% as ``(basic, lcm, minimum, maximum)``, or
    /// ``None``.
    #[getter]
    fn swing_rating(&self) -> Option<(f64, f64, f64, f64)> {
        self.inner
            .swing
            .map(|s| (s.basic, s.lcm, s.minimum, s.maximum))
    }

    /// The year's premium given its ceded loss: the swing-rated premium,
    /// or else the fixed ``premium``.
    ///
    /// Parameters
    /// ----------
    /// ceded : float
    ///     The layer's ceded loss for the year, at the placed share.
    ///
    /// Returns
    /// -------
    /// float
    fn premium_for(&self, ceded: f64) -> f64 {
        self.inner.premium_for(ceded)
    }

    /// The year's ceding commission (flat or sliding) given its ceded loss.
    ///
    /// Parameters
    /// ----------
    /// ceded : float
    ///
    /// Returns
    /// -------
    /// float
    fn ceding_commission_for(&self, ceded: f64) -> f64 {
        self.inner.ceding_commission_for(ceded)
    }

    /// The year's profit commission given its ceded loss.
    ///
    /// Parameters
    /// ----------
    /// ceded : float
    ///
    /// Returns
    /// -------
    /// float
    fn profit_commission_for(&self, ceded: f64) -> f64 {
        self.inner.profit_commission_for(ceded)
    }

    /// The year's no-claims bonus given its ceded loss, on that year alone.
    ///
    /// Parameters
    /// ----------
    /// ceded : float
    ///
    /// Returns
    /// -------
    /// float
    fn no_claims_bonus_for(&self, ceded: f64) -> f64 {
        self.inner.no_claims_bonus_for(ceded)
    }

    /// Ceded loss for one year's losses.
    ///
    /// Parameters
    /// ----------
    /// losses : list of float
    ///
    /// Returns
    /// -------
    /// float
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If a loss is negative or not finite, usually losses stored with
    ///     the sign of money paid out (``read_ylt(..., losses_negative=True)``
    ///     reads such a file).
    fn ceded(&self, losses: Vec<f64>) -> PyResult<f64> {
        self.inner.try_ceded(&losses).map_err(to_py)
    }

    /// Ceded loss per event for one year, taking losses as chronological.
    ///
    /// The annual deductible absorbs the first recoveries and the annual
    /// limit stops the last ones; the entries sum to ``ceded(losses)``.
    ///
    /// Parameters
    /// ----------
    /// losses : list of float
    ///
    /// Returns
    /// -------
    /// list of float
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.reinsurance import Layer
    /// >>> layer = Layer("L", 10.0, 5.0, aggregate_deductible=4.0, aggregate_limit=15.0)
    /// >>> layer.ceded_by_event([8.0, 20.0, 12.0])
    /// [0.0, 9.0, 6.0]
    fn ceded_by_event(&self, losses: Vec<f64>) -> PyResult<Vec<f64>> {
        self.inner.try_ceded_by_event(&losses).map_err(to_py)
    }

    /// How often the layer is attached and used up in simulated years.
    ///
    /// Counted on ``events``' years as the first stage of a tower sees them
    /// (the gross events, and the aggregate part for a layer without
    /// occurrence terms). ``p_attach`` is the share of years with an
    /// occurrence above the attachment, ``p_exhaust_occurrence`` with one at
    /// or above attachment plus limit, and ``p_exhaust_annual`` in which the
    /// annual limit (the aggregate limit, or the limit times one plus the
    /// reinstatements) is used up; each has its binomial standard error
    /// (``*_se``), to set beside an event loss table's per-occurrence
    /// ``occurrence_layer_statistics``. ``occurrences_mean`` (with
    /// ``occurrences_se``) is the mean number of occurrences a year that reach
    /// the layer, ``ceded_mean`` the mean ceded loss and
    /// ``ceded_given_attach`` its mean over the attached years (NaN when
    /// none is).
    ///
    /// Parameters
    /// ----------
    /// events : EventSet
    ///
    /// Returns
    /// -------
    /// dict of str to float
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.aggregate import EventSet
    /// >>> from prospicio.reinsurance import Layer
    /// >>> layer = Layer("10x10", 10.0, 10.0, reinstatements=1)
    /// >>> years = EventSet.from_years([[5.0], [12.0], [25.0], [25.0, 30.0]])
    /// >>> s = layer.trial_statistics(years)
    /// >>> s["p_attach"], s["p_exhaust_occurrence"], s["p_exhaust_annual"]
    /// (0.75, 0.5, 0.25)
    fn trial_statistics(
        &self,
        events: PyRef<'_, PyEventSet>,
    ) -> PyResult<HashMap<&'static str, f64>> {
        let s = self.inner.trial_statistics(&events.inner).map_err(to_py)?;
        Ok(HashMap::from([
            ("n_years", s.n_years as f64),
            ("p_attach", s.p_attach),
            ("p_attach_se", s.p_attach_se),
            ("p_exhaust_occurrence", s.p_exhaust_occurrence),
            ("p_exhaust_occurrence_se", s.p_exhaust_occurrence_se),
            ("p_exhaust_annual", s.p_exhaust_annual),
            ("p_exhaust_annual_se", s.p_exhaust_annual_se),
            ("occurrences_mean", s.occurrences_mean),
            ("occurrences_se", s.occurrences_se),
            ("ceded_mean", s.ceded_mean),
            ("ceded_given_attach", s.ceded_given_attach),
        ]))
    }

    /// Reinstatement premium for one year's losses.
    ///
    /// With layer loss ``L`` at 100% after annual terms, ``premium *
    /// sum(rate_k * min(max(L - k * limit, 0), limit) / limit)``; zero when
    /// reinstatements are free. Pro rata as to time, the limit each loss
    /// uses up is charged at ``1 - t``, its time's share of the year left.
    ///
    /// Parameters
    /// ----------
    /// losses : list of float
    ///     In time order.
    /// times : list of float, optional
    ///     Each loss's time, as the fraction of the year elapsed; needed
    ///     (and only used) when the layer is pro rata as to time.
    ///
    /// Returns
    /// -------
    /// float
    ///     NaN for a layer pro rata as to time without ``times``.
    #[pyo3(signature = (losses, times = None))]
    fn reinstatement_premium(&self, losses: Vec<f64>, times: Option<Vec<f64>>) -> PyResult<f64> {
        match times {
            None => Ok(self.inner.reinstatement_premium(&losses)),
            Some(t) if t.len() == losses.len() => {
                Ok(self.inner.reinstatement_premium_dated(&losses, &t))
            }
            Some(_) => Err(pyo3::exceptions::PyValueError::new_err(
                "give one time per loss",
            )),
        }
    }

    /// The same layer with a flat brokerage: ``rate`` of the year's
    /// premium. It replaces any brokerage set before.
    ///
    /// Parameters
    /// ----------
    /// rate : float
    ///     In ``[0, 1]``.
    ///
    /// Returns
    /// -------
    /// Layer
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.reinsurance import Layer
    /// >>> qs = Layer.quota_share("QS", 0.5).with_premium_rate(1.0, 200.0).with_brokerage(0.025)
    /// >>> round(qs.brokerage_for(70.0), 12)
    /// 2.5
    fn with_brokerage(&self, rate: f64) -> PyResult<Self> {
        self.map(|l| l.brokerage(rate))
    }

    /// The same layer with brokerage on a scale of the loss ratio.
    ///
    /// The rate is read from ``(rate, loss_ratio)`` anchors as a sliding
    /// scale is, linear between anchors and flat beyond the first and
    /// last, and may rise or fall with the loss ratio. It reads the ceded
    /// loss ratio, or the one before annual terms with
    /// ``with_scales_before_annual_terms``, held inside a sliding-scale
    /// commission's range with ``with_brokerage_within_commission_range``.
    /// Set the premium first; it cannot be combined with swing rating or
    /// paid reinstatements.
    ///
    /// Parameters
    /// ----------
    /// anchors : list of (float, float)
    ///     ``(rate, loss_ratio)`` pairs.
    ///
    /// Returns
    /// -------
    /// Layer
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.reinsurance import Layer
    /// >>> qs = (Layer.quota_share("QS", 0.5).with_premium_rate(1.0, 200.0)
    /// ...       .with_brokerage_scale([(0.03, 0.5), (0.01, 0.8)]))
    /// >>> round(qs.brokerage_for(65.0), 12)
    /// 2.0
    fn with_brokerage_scale(&self, anchors: Vec<(f64, f64)>) -> PyResult<Self> {
        self.map(|l| l.brokerage_scale(anchors))
    }

    /// The same layer with another deduction from its premium: a TPA fee,
    /// tax, reinsurance cost, a fronting fee or a manager's fee.
    ///
    /// Each deduction is its own ``(label, layer)`` component in a tower's
    /// results and its own ratio in ``Tower.deal_ratios``.
    ///
    /// Parameters
    /// ----------
    /// label : str
    ///     Its name, distinct from the layer's other deductions and from
    ///     the kinds a tower's result and the deal ratios use.
    /// value : float
    ///     The rate, or the amount for ``basis="fixed"``; non-negative.
    /// basis : {"premium", "loss", "fixed"}
    ///     A rate of the year's premium, of its ceded loss, or an amount.
    /// inside_nmbf : bool
    ///     Whether the nominal margin before fees counts it; ``False`` for
    ///     a fee kept outside it, such as a manager's fee.
    ///
    /// Returns
    /// -------
    /// Layer
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.reinsurance import Layer
    /// >>> qs = (Layer.quota_share("QS", 0.5).with_premium_rate(1.0, 200.0)
    /// ...       .with_deduction("tax", 0.03)
    /// ...       .with_deduction("tpa", 0.02, basis="loss"))
    /// >>> [round(qs.deduction_for(k, 70.0), 12) for k in ["tax", "tpa"]]
    /// [3.0, 1.4]
    #[pyo3(signature = (label, value, basis = "premium", inside_nmbf = true))]
    fn with_deduction(
        &self,
        label: String,
        value: f64,
        basis: &str,
        inside_nmbf: bool,
    ) -> PyResult<Self> {
        let basis = crate::pnl::basis_of(basis)?;
        let mut d = Deduction::new(label, basis, value).map_err(to_py)?;
        if !inside_nmbf {
            d = d.outside_nmbf();
        }
        self.map(|l| l.deduction(d))
    }

    /// The same layer with its sliding scales (commission and brokerage)
    /// read on the loss ratio before the annual terms.
    ///
    /// That is the placed share of the year's recoveries before the
    /// annual deductible, the corridor and the annual limit, over the
    /// premium: a loss-ratio cap stated as ``aggregate_limit`` then caps
    /// the ceded loss but not what the scales read. A tower's result
    /// then has each year's ``("loss_before_terms", <layer>)``. The grid
    /// methods and the P&L ledger refuse such a layer with annual terms
    /// and a sliding scale.
    ///
    /// Returns
    /// -------
    /// Layer
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.reinsurance import Layer, Tower
    /// >>> cover = (Layer("cover", 1000.0, 0.0, aggregate_limit=120.0)
    /// ...          .with_premium_rate(1.0, 100.0)
    /// ...          .with_sliding_scale([(0.3, 0.5), (0.1, 1.5)])
    /// ...          .with_scales_before_annual_terms())
    /// >>> res = Tower([cover]).apply_annual([140.0])
    /// >>> [res.marginal([k, "cover"]).draws[0] for k in ["ceded", "loss_before_terms"]]
    /// [120.0, 140.0]
    /// >>> round(res.marginal(["ceding_commission", "cover"]).draws[0], 12)
    /// 12.0
    fn with_scales_before_annual_terms(&self) -> Self {
        Self {
            inner: self.inner.clone().scales_before_annual_terms(),
        }
    }

    /// The same layer with its brokerage scale reading the loss ratio held
    /// inside the sliding-scale commission's range, from its first anchor
    /// to its last.
    ///
    /// Returns
    /// -------
    /// Layer
    fn with_brokerage_within_commission_range(&self) -> Self {
        Self {
            inner: self.inner.clone().brokerage_within_commission_range(),
        }
    }

    /// The flat brokerage rate, or ``None`` (also when it is on a scale).
    #[getter]
    fn brokerage(&self) -> Option<f64> {
        match self.inner.brokerage {
            Some(Commission::Flat(b)) => Some(b),
            _ => None,
        }
    }

    /// The brokerage scale's ``(rate, loss_ratio)`` anchors in increasing
    /// loss ratio, or ``None``.
    #[getter]
    fn brokerage_scale(&self) -> Option<Vec<(f64, f64)>> {
        match &self.inner.brokerage {
            Some(Commission::SlidingScale(a)) => Some(a.clone()),
            _ => None,
        }
    }

    /// The deductions as ``(label, basis, value, inside_nmbf)``.
    #[getter]
    fn deductions(&self) -> Vec<(String, &'static str, f64, bool)> {
        self.inner
            .deductions
            .iter()
            .map(|d| (d.label.clone(), d.basis.name(), d.value, d.inside_nmbf))
            .collect()
    }

    /// Whether the sliding scales read the loss ratio before annual terms.
    #[getter]
    fn scales_before_annual_terms(&self) -> bool {
        self.inner.scales_before_annual_terms
    }

    /// Whether the brokerage scale is held inside the commission's range.
    #[getter]
    fn brokerage_within_commission_range(&self) -> bool {
        self.inner.brokerage_within_commission_range
    }

    /// The year's brokerage given its ceded loss.
    ///
    /// Parameters
    /// ----------
    /// ceded : float
    ///
    /// Returns
    /// -------
    /// float
    fn brokerage_for(&self, ceded: f64) -> f64 {
        self.inner.brokerage_for(ceded)
    }

    /// The year's amount of the deduction labelled ``label`` given its
    /// ceded loss.
    ///
    /// Parameters
    /// ----------
    /// label : str
    /// ceded : float
    ///
    /// Returns
    /// -------
    /// float
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If the layer has no deduction labelled ``label``.
    fn deduction_for(&self, label: &str, ceded: f64) -> PyResult<f64> {
        let d = self
            .inner
            .deductions
            .iter()
            .find(|d| d.label == label)
            .ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err(format!(
                    "layer {:?} has no deduction labelled {label:?}",
                    self.inner.name
                ))
            })?;
        Ok(self.inner.deduction_for(d, ceded))
    }

    fn __repr__(&self) -> String {
        format!(
            "Layer({:?}, limit={:?}, attachment={:?}, share={:?})",
            self.inner.name, self.inner.limit, self.inner.attachment, self.inner.share
        )
    }
}

impl PyLayer {
    /// A copy of the layer with one builder applied.
    fn map(&self, f: impl FnOnce(Layer) -> prospicio_core::Result<Layer>) -> PyResult<Self> {
        let inner = f(self.inner.clone()).map_err(to_py)?;
        Ok(Self { inner })
    }
}

/// Sets the premium of a layer without paid reinstatements, which set it
/// themselves.
fn with_premium(mut layer: Layer, premium: f64) -> PyResult<Layer> {
    if !(premium.is_finite() && premium >= 0.0) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "premium must be finite and non-negative",
        ));
    }
    layer.premium = premium;
    Ok(layer)
}

/// A premium that depends on the year's loss ``x``: ``clip(basic + lcm *
/// x, minimum, maximum)``.
///
/// The premium of a retrospectively rated policy, with ``x`` the account's
/// loss (net of any reinsurance that inures to it), and of a swing-rated
/// layer (``Layer.with_swing_rating``). For a retro plan, ``basic`` and
/// ``lcm`` include the tax multiplier.
///
/// Parameters
/// ----------
/// basic : float
/// lcm : float
///     Loss conversion factor.
/// minimum : float, optional
///     Defaults to ``basic``.
/// maximum : float, optional
///     Defaults to no cap.
///
/// Examples
/// --------
/// >>> from prospicio.reinsurance import LossSensitivePremium
/// >>> retro = LossSensitivePremium(1000.0, 1.1, maximum=2500.0)
/// >>> [round(p, 9) for p in retro.premium([0.0, 500.0, 1500.0])]
/// [1000.0, 1550.0, 2500.0]
#[pyclass(
    name = "LossSensitivePremium",
    module = "prospicio.reinsurance",
    frozen
)]
pub(crate) struct PyLossSensitivePremium {
    pub(crate) inner: LossSensitivePremium,
}

#[pymethods]
impl PyLossSensitivePremium {
    #[new]
    #[pyo3(signature = (basic, lcm, minimum = None, maximum = None))]
    fn new(basic: f64, lcm: f64, minimum: Option<f64>, maximum: Option<f64>) -> PyResult<Self> {
        let inner = LossSensitivePremium::new(basic, lcm, minimum, maximum).map_err(to_py)?;
        Ok(Self { inner })
    }

    /// The premium for each loss.
    ///
    /// Parameters
    /// ----------
    /// losses : list of float
    ///
    /// Returns
    /// -------
    /// list of float
    fn premium(&self, losses: Vec<f64>) -> Vec<f64> {
        losses.iter().map(|&x| self.inner.premium(x)).collect()
    }

    /// The basic premium.
    #[getter]
    fn basic(&self) -> f64 {
        self.inner.basic
    }

    /// The loss conversion factor.
    #[getter]
    fn lcm(&self) -> f64 {
        self.inner.lcm
    }

    /// The minimum premium.
    #[getter]
    fn minimum(&self) -> f64 {
        self.inner.minimum
    }

    /// The maximum premium; ``inf`` when uncapped.
    #[getter]
    fn maximum(&self) -> f64 {
        self.inner.maximum
    }

    fn __repr__(&self) -> String {
        format!(
            "LossSensitivePremium(basic={:?}, lcm={:?}, minimum={:?}, maximum={:?})",
            self.inner.basic, self.inner.lcm, self.inner.minimum, self.inner.maximum
        )
    }
}

/// A reinsurance programme: layers in inuring stages.
///
/// ``Tower(layers)`` is one stage: every layer sees the gross losses.
/// ``Tower.inuring(stages)`` applies stages in order, each seeing the losses
/// net of all earlier stages, event by event.
///
/// Parameters
/// ----------
/// layers : list of Layer
///     At least one; names must be unique.
///
/// Raises
/// ------
/// ValueError
///     If there are no layers or two share a name.
///
/// Examples
/// --------
/// >>> from prospicio.aggregate import simulate_events
/// >>> from prospicio.reinsurance import Layer, Tower
/// >>> from prospicio.distributions import Lognormal, Poisson
/// >>> events = simulate_events(Poisson(2.0), Lognormal.from_mean_cv(3e6, 1.5), 1_000, 7)
/// >>> tower = Tower([Layer("5x5", 5e6, 5e6), Layer("15x10", 15e6, 10e6)])
/// >>> result = tower.apply(events)
/// >>> [k[0] for k in result.aggregate(["kind"]).components()]
/// ['gross', 'ceded', 'net']
#[pyclass(name = "Tower", module = "prospicio.reinsurance", frozen)]
pub(crate) struct PyTower {
    pub(crate) inner: Tower,
}

impl PyTower {
    /// The deals' names, in the order they were added.
    fn deal_names(&self) -> Vec<String> {
        self.inner.deals.iter().map(|d| d.name.clone()).collect()
    }
}

#[pymethods]
impl PyTower {
    #[new]
    fn new(layers: Vec<PyRef<'_, PyLayer>>) -> PyResult<Self> {
        let inner = Tower::new(layers.iter().map(|l| l.inner.clone()).collect()).map_err(to_py)?;
        Ok(Self { inner })
    }

    /// Reads a document written by ``Tower.to_json`` or
    /// ``Tower.to_json_with_panel`` (whose panel it skips; read it with
    /// ``Tower.from_json_with_panel``).
    ///
    /// Parameters
    /// ----------
    /// text : str
    ///
    /// Returns
    /// -------
    /// Tower
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     On malformed JSON, another format, a newer format version, or a
    ///     term a layer refuses.
    #[staticmethod]
    fn from_json(text: &str) -> PyResult<Self> {
        let inner = Tower::from_json(text).map_err(to_py)?;
        Ok(Self { inner })
    }

    /// The programme as a versioned JSON document: every stage and layer
    /// with all its terms, numbers bit for bit. ``Tower.from_json`` reads it
    /// back to an equal tower, rebuilding each layer through the same
    /// checks; towers also pickle this way.
    ///
    /// Returns
    /// -------
    /// str
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.reinsurance import Layer, Tower
    /// >>> tower = Tower.inuring([[Layer.surplus("S", 1e6, 4.0)], [Layer("xl", 2e6, 1e6)]])
    /// >>> back = Tower.from_json(tower.to_json())
    /// >>> back.to_json() == tower.to_json()
    /// True
    fn to_json(&self) -> String {
        self.inner.to_json()
    }

    /// The programme and its reinsurer panel as one JSON document: the
    /// tower's document (``Tower.to_json``) with the panel under
    /// ``"panel"``, at format version 11. ``Tower.from_json_with_panel``
    /// reads both back; ``Tower.from_json`` reads the tower alone. The
    /// panel is written as it is: whether its lines name this tower's
    /// layers and sum to 1 is checked when it is applied (``Panel.apply``).
    ///
    /// Parameters
    /// ----------
    /// panel : Panel
    ///
    /// Returns
    /// -------
    /// str
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.reinsurance import Layer, Panel, Reinsurer, Tower
    /// >>> tower = Tower([Layer("5x5", 5.0, 5.0)])
    /// >>> panel = (Panel([Reinsurer("Re A", 0.02, 0.4), Reinsurer("Re B", 0.01, 0.4, collateral=2.0)])
    /// ...          .with_line("Re A", "5x5", 0.6)
    /// ...          .with_line("Re B", "5x5", 0.4))
    /// >>> text = tower.to_json_with_panel(panel)
    /// >>> back, read = Tower.from_json_with_panel(text)
    /// >>> back.to_json() == tower.to_json(), read.to_json() == panel.to_json()
    /// (True, True)
    fn to_json_with_panel(&self, panel: PyRef<'_, PyPanel>) -> String {
        self.inner.to_json_with_panel(&panel.inner)
    }

    /// Reads a document written by ``Tower.to_json_with_panel`` or
    /// ``Tower.to_json``: the tower, and its panel if the document has
    /// one.
    ///
    /// Parameters
    /// ----------
    /// text : str
    ///
    /// Returns
    /// -------
    /// tuple of (Tower, Panel or None)
    ///     The panel is ``None`` when the document has no ``"panel"`` or
    ///     its ``"panel"`` is ``null``.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     Where ``Tower.from_json`` fails, on a ``"panel"`` that is
    ///     neither a JSON object nor ``null``, and on a panel that
    ///     ``Panel``, ``Panel.with_line``
    ///     or ``Panel.with_driver`` refuses.
    #[staticmethod]
    fn from_json_with_panel(text: &str) -> PyResult<(Self, Option<PyPanel>)> {
        let (inner, panel) = Tower::from_json_with_panel(text).map_err(to_py)?;
        Ok((Self { inner }, panel.map(|inner| PyPanel { inner })))
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<(Bound<'py, PyAny>, (String,))> {
        let from_json = slf.get_type().getattr("from_json")?;
        Ok((from_json, (slf.borrow().inner.to_json(),)))
    }

    /// A tower whose stages inure in order.
    ///
    /// Each stage's layers see the losses net of all earlier stages, event
    /// by event, with annual terms used up in event order.
    ///
    /// Parameters
    /// ----------
    /// stages : list of list of Layer
    ///     No stage may be empty; names must be unique across stages.
    ///
    /// Returns
    /// -------
    /// Tower
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.reinsurance import Layer, Tower
    /// >>> tower = Tower.inuring([[Layer.quota_share("QS", 0.5)], [Layer("5x5", 5.0, 5.0)]])
    /// >>> tower.ceded([30.0])
    /// [15.0, 5.0]
    #[staticmethod]
    fn inuring(stages: Vec<Vec<PyRef<'_, PyLayer>>>) -> PyResult<Self> {
        let stages = stages
            .iter()
            .map(|stage| stage.iter().map(|l| l.inner.clone()).collect())
            .collect();
        let inner = Tower::inuring(stages).map_err(to_py)?;
        Ok(Self { inner })
    }

    /// Build a tower from pairs of layer names.
    ///
    /// Each pair (X, A) makes X inure to A. A sees losses net of each
    /// direct and indirect predecessor once. Layers are ordered by depth
    /// and retain their input order within a depth. Cycles are errors.
    ///
    /// Parameters
    /// ----------
    /// layers : list of Layer
    ///     Layers with unique names.
    /// inures_to : list of tuple of str
    ///     Each pair names the predecessor first and the beneficiary second.
    ///
    /// Returns
    /// -------
    /// Tower
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.reinsurance import Layer, Tower
    /// >>> q = Layer.quota_share
    /// >>> t = Tower.inuring_graph([q("X", 0.5), q("A", 0.25)], [("X", "A")])
    /// >>> t.ceded([100.0])
    /// [50.0, 12.5]
    #[staticmethod]
    fn inuring_graph(
        layers: Vec<PyRef<'_, PyLayer>>,
        inures_to: Vec<(String, String)>,
    ) -> PyResult<Self> {
        let layers = layers.iter().map(|l| l.inner.clone()).collect();
        let inner = Tower::inuring_graph(layers, inures_to).map_err(to_py)?;
        Ok(Self { inner })
    }

    /// Direct inuring pairs in tower order, or None for a staged tower.
    #[getter]
    fn inures_to(&self) -> Option<Vec<(String, String)>> {
        self.inner.inures_to().map(|pairs| {
            pairs
                .into_iter()
                .map(|(x, a)| (x.to_owned(), a.to_owned()))
                .collect()
        })
    }

    /// Stage (graph depth) of each layer, in order, starting at 0.
    #[getter]
    fn stages(&self) -> Vec<usize> {
        self.inner.stages.clone()
    }

    /// The same tower with a deal's scales read on the loss ratio of
    /// several layers together.
    ///
    /// The deal's commission and brokerage read the sum of its sections'
    /// keys (each section's ceded loss, or its loss before annual terms
    /// with ``with_scales_before_annual_terms``) over the sum of their
    /// premiums, are paid on that summed premium, and add to whatever each
    /// section pays on its own. Results gain ``("ceding_commission",
    /// name)``, ``("brokerage", name)`` and, when a section reads its
    /// scales before annual terms, ``("loss_before_terms", name)``;
    /// ``deal_ratios`` takes the deal's name. ``on_annual_grid`` gives each
    /// deal's expected commission and brokerage, ``on_grid`` too when no
    /// section has annual terms, and the cedant's P&L ledger books the
    /// deal's commission.
    ///
    /// Parameters
    /// ----------
    /// name : str
    ///     Not a layer's or another deal's name.
    /// sections : list of str
    ///     At least two layers, each with a positive fixed premium (no
    ///     swing rating or paid reinstatements) and in no other deal.
    /// sliding_scale : list of (float, float), optional
    ///     ``(commission, loss_ratio)`` anchors; the commission must not
    ///     rise with the loss ratio.
    /// brokerage : float, optional
    ///     A flat brokerage rate on the deal's premium.
    /// brokerage_scale : list of (float, float), optional
    ///     ``(rate, loss_ratio)`` anchors instead of a flat rate.
    /// carry_deficit, carry_credit : bool, default False
    ///     Carry the deal commission's deficits or credits between the
    ///     years of a term, on the deal's key.
    /// carry_years : int, optional
    ///     How many later years a carried amount lasts; ``None`` without
    ///     limit.
    /// brokerage_within_commission_range : bool, default False
    ///     Hold the brokerage key inside the deal commission's range.
    ///
    /// Returns
    /// -------
    /// Tower
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     For a deal with no scale, a taken name, an unknown, repeated or
    ///     unpriced section, or a section of another deal.
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.reinsurance import Layer, Tower
    /// >>> a = Layer.stop_loss("A", 50.0, 0.0).with_premium_rate(1.0, 100.0)
    /// >>> b = Layer.stop_loss("B", float("inf"), 50.0).with_premium_rate(1.0, 100.0)
    /// >>> tower = Tower([a, b]).with_deal_scale(
    /// ...     "deal", ["A", "B"], sliding_scale=[(0.35, 0.5), (0.15, 0.9)])
    /// >>> result = tower.apply_annual([160.0])
    /// >>> round(result.marginal(["ceding_commission", "deal"]).draws[0], 12)
    /// 40.0
    #[pyo3(signature = (
        name,
        sections,
        sliding_scale = None,
        brokerage = None,
        brokerage_scale = None,
        carry_deficit = false,
        carry_credit = false,
        carry_years = None,
        brokerage_within_commission_range = false,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn with_deal_scale(
        &self,
        name: &str,
        sections: Vec<String>,
        sliding_scale: Option<Vec<(f64, f64)>>,
        brokerage: Option<f64>,
        brokerage_scale: Option<Vec<(f64, f64)>>,
        carry_deficit: bool,
        carry_credit: bool,
        carry_years: Option<u32>,
        brokerage_within_commission_range: bool,
    ) -> PyResult<Self> {
        if brokerage.is_some() && brokerage_scale.is_some() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "give brokerage or brokerage_scale, not both",
            ));
        }
        let mut deal = DealScale::new(name, sections).map_err(to_py)?;
        if let Some(anchors) = sliding_scale {
            deal = deal.sliding_scale(anchors).map_err(to_py)?;
        }
        if carry_deficit || carry_credit || carry_years.is_some() {
            deal = deal
                .carry_forward(carry_deficit, carry_credit, carry_years)
                .map_err(to_py)?;
        }
        if let Some(rate) = brokerage {
            deal = deal.brokerage(rate).map_err(to_py)?;
        }
        if let Some(anchors) = brokerage_scale {
            deal = deal.brokerage_scale(anchors).map_err(to_py)?;
        }
        if brokerage_within_commission_range {
            deal = deal.brokerage_within_commission_range();
        }
        let inner = self.inner.clone().deal_scale(deal).map_err(to_py)?;
        Ok(Self { inner })
    }

    /// The tower with its cover basis, which ``apply_timeline`` needs:
    /// ``"losses_occurring"`` (contract years by accident period) or
    /// ``"risks_attaching"`` (by underwriting period). A tower is one
    /// programme, so the basis is one for all its layers.
    ///
    /// Parameters
    /// ----------
    /// basis : {"losses_occurring", "risks_attaching"}
    ///
    /// Returns
    /// -------
    /// Tower
    fn with_cover_basis(&self, basis: &str) -> PyResult<Self> {
        let basis = crate::aggregate::cover_basis(basis)?;
        Ok(Self {
            inner: self.inner.clone().cover_basis(basis),
        })
    }

    /// The cover basis's name, or ``None`` until one is set.
    #[getter(cover_basis)]
    fn get_cover_basis(&self) -> Option<&'static str> {
        self.inner
            .cover_basis
            .map(crate::aggregate::cover_basis_name)
    }

    /// The tower with its contracts interlocking or not; off by default.
    ///
    /// Under risks attaching an event that several underwriting years
    /// write falls to each by its share. With interlocking each contract's
    /// limit is cut, for that event, by the year's share of the event's
    /// loss across the programme's underwriting years in the term; the
    /// retention is not cut, and each year's annual terms apply to its
    /// recoveries. Under losses occurring it changes nothing.
    ///
    /// Parameters
    /// ----------
    /// on : bool, default True
    ///
    /// Returns
    /// -------
    /// Tower
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.aggregate import EventSet, Exposure, Timeline
    /// >>> from prospicio.reinsurance import Layer, Tower
    /// >>> events = EventSet.from_years([[100.0]], times=[[13.5 / 24]])
    /// >>> shares = [[0.0] * 24, [0.0] * 24]
    /// >>> shares[0][13], shares[1][13] = 0.25, 0.75
    /// >>> tower = (Tower([Layer("XL", 50.0, 20.0)]).with_cover_basis("risks_attaching")
    /// ...          .with_interlocking())
    /// >>> rad = tower.apply_timeline(Timeline(events, 24), Exposure(shares))
    /// >>> [rad.select("year", [y]).select("kind", ["ceded"]).mean() for y in (1, 2)]
    /// [5.0, 37.5]
    #[pyo3(signature = (on = true))]
    fn with_interlocking(&self, on: bool) -> Self {
        Self {
            inner: self.inner.clone().interlocking(on),
        }
    }

    /// Whether the tower's contracts interlock.
    #[getter(interlocking)]
    fn get_interlocking(&self) -> bool {
        self.inner.interlocking
    }

    /// Each deal's name and sections, in the order they were added.
    #[getter]
    fn deals(&self) -> Vec<(String, Vec<String>)> {
        self.inner
            .deals
            .iter()
            .map(|d| (d.name.clone(), d.sections.clone()))
            .collect()
    }

    /// Ceded loss of each layer, in order, for one year's losses.
    ///
    /// Parameters
    /// ----------
    /// losses : list of float
    ///
    /// Returns
    /// -------
    /// list of float
    fn ceded(&self, losses: Vec<f64>) -> PyResult<Vec<f64>> {
        self.inner.try_ceded(&losses).map_err(to_py)
    }

    /// Layer names, in order.
    #[getter]
    fn layer_names(&self) -> Vec<String> {
        self.inner.layers.iter().map(|l| l.name.clone()).collect()
    }

    /// Applies the tower to every simulated year.
    ///
    /// The result has dimensions ``["kind", "layer"]``: ``("gross",
    /// "ground_up")``, ``("ceded", name)`` per layer, ``("net",
    /// "retained")``, then ``("reinstatement_premium", name)`` per layer with
    /// paid reinstatements, ``("swing_premium", name)`` per swing-rated
    /// layer, ``("ceding_commission", name)`` per layer with a flat or
    /// sliding commission and ``("profit_commission", name)`` per layer with
    /// a profit commission. ``aggregate(["kind"])`` gives gross, total ceded
    /// and net; net is a loss, before premiums and commissions. Take one kind
    /// with ``select("kind", ["ceded"])`` before joining it to a book:
    /// summing over ``kind`` adds gross, ceded and net together.
    ///
    /// With labels on the events (``EventSet.with_labels``) the label
    /// dimensions follow ``kind`` and ``layer``: gross, each layer's ceded
    /// loss and net come once per combination in
    /// ``events.label_combinations``, each the sum over that combination's
    /// events (a layer's split by event under its ``allocation``), and the
    /// other components get ``""`` labels. ``aggregate(["kind", "layer"])``
    /// gives back the unlabelled result.
    ///
    /// Parameters
    /// ----------
    /// events : EventSet
    ///
    /// Returns
    /// -------
    /// PredictiveDistribution
    fn apply(
        &self,
        py: Python<'_>,
        events: PyRef<'_, PyEventSet>,
    ) -> PyResult<PyPredictiveDistribution> {
        let (tower, events) = (&self.inner, &events.inner);
        let inner = py.detach(|| {
            crate::progress::check(|obs| tower.apply_observed(events, Some(obs)), to_py)
        })?;
        Ok(PyPredictiveDistribution { inner })
    }

    /// Each event's ceded loss to the named layers, summed over them, as an
    /// event set: the input to an occurrence retro on a reinsurer's own
    /// cessions.
    ///
    /// Each layer's split by event is the one ``apply``'s labels use
    /// (``Layer.ceded_by_event``: after the layer's annual terms, at its
    /// share, behind any earlier inuring stage), so in every year the
    /// set's losses add to the layers' ceded total. The events keep their
    /// times and labels; events that cede nothing are left out, sums
    /// insured are dropped, and a named layer that sees the aggregate part
    /// passes its ceded part on as the set's aggregate part. Join several
    /// deals' sets with ``EventSet.merge``, and group one event's cessions
    /// into one occurrence with ``EventSet.grouped``.
    ///
    /// Parameters
    /// ----------
    /// events : EventSet
    /// layers : str or list of str
    ///     Layer names of this tower.
    ///
    /// Returns
    /// -------
    /// EventSet
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.aggregate import EventSet
    /// >>> from prospicio.reinsurance import Layer, Tower
    /// >>> e = EventSet.from_years([[20.0, 8.0, 15.0], [4.0]])
    /// >>> t = Tower([Layer("10x5", 10.0, 5.0, aggregate_limit=15.0)])
    /// >>> c = t.ceded_events(e, "10x5")
    /// >>> c.events(0), c.events(1)
    /// ([10.0, 3.0, 2.0], [])
    fn ceded_events(
        &self,
        py: Python<'_>,
        events: PyRef<'_, PyEventSet>,
        layers: &Bound<'_, PyAny>,
    ) -> PyResult<PyEventSet> {
        let layers: Vec<String> = match layers.extract::<String>() {
            Ok(l) => vec![l],
            Err(_) => layers.extract()?,
        };
        let names: Vec<&str> = layers.iter().map(String::as_str).collect();
        let (tower, events) = (&self.inner, &events.inner);
        let inner = py
            .detach(|| tower.ceded_events(events, &names))
            .map_err(to_py)?;
        Ok(PyEventSet { inner })
    }

    /// Applies the tower to any predictive distribution, each simulation's
    /// total taken as one aggregate loss: an adverse development cover on a
    /// reserve bootstrap, a stop-loss or quota share on modelled premium
    /// risk. An occurrence layer sees the total as one occurrence, so it
    /// acts as an aggregate excess of loss. Components as ``apply``.
    ///
    /// Parameters
    /// ----------
    /// losses : PredictiveDistribution
    ///
    /// Returns
    /// -------
    /// PredictiveDistribution
    fn apply_aggregate(
        &self,
        py: Python<'_>,
        losses: PyRef<'_, PyPredictiveDistribution>,
    ) -> PyResult<PyPredictiveDistribution> {
        let (tower, pd) = (&self.inner, &losses.inner);
        let inner = py.detach(|| tower.apply_aggregate(pd)).map_err(to_py)?;
        Ok(PyPredictiveDistribution { inner })
    }

    /// Applies the tower to plain annual losses, one per simulation, each
    /// taken as one aggregate loss as in ``apply_aggregate``, with no
    /// ``EventSet`` or ``PredictiveDistribution`` to build. A contract
    /// stated on the loss ratio is a layer on money amounts: a loss-ratio
    /// cap ``c`` on subject premium ``P`` is ``Layer.stop_loss(name, c * P,
    /// 0.0).with_premium_rate(1.0, P)``, so the ceded loss ratio is the
    /// capped one, and a sliding scale keyed on it is
    /// ``with_sliding_scale``. To key the scales on the loss ratio before
    /// the cap, state the cap as ``aggregate_limit`` and use
    /// ``with_scales_before_annual_terms``. A deal of several sections is
    /// one layer per section, each scale reading its own section's loss
    /// ratio, and the amounts add; ``Layer.ceding_commission_for``
    /// evaluates a scale at any ceded loss. Components as ``apply``.
    ///
    /// Parameters
    /// ----------
    /// losses : Sequence[float]
    ///     Each simulation's annual loss, finite and non-negative.
    ///
    /// Returns
    /// -------
    /// PredictiveDistribution
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     For no losses, a negative or non-finite loss, a surplus treaty or
    ///     reinstatements pro rata as to time.
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.reinsurance import Layer, Tower
    /// >>> cover = (Layer.stop_loss("cover", 120.0, 0.0)
    /// ...          .with_premium_rate(1.0, 100.0)
    /// ...          .with_sliding_scale([(0.3, 0.5), (0.1, 0.9)]))
    /// >>> res = Tower([cover]).apply_annual([40.0, 70.0, 150.0])
    /// >>> list(res.marginal(["ceded", "cover"]).draws)
    /// [40.0, 70.0, 120.0]
    /// >>> [round(x, 12) for x in res.marginal(["ceding_commission", "cover"]).draws]
    /// [30.0, 20.0, 10.0]
    fn apply_annual(&self, py: Python<'_>, losses: Vec<f64>) -> PyResult<PyPredictiveDistribution> {
        let tower = &self.inner;
        let inner = py.detach(|| tower.apply_annual(&losses)).map_err(to_py)?;
        Ok(PyPredictiveDistribution { inner })
    }

    /// The deal ratios of one layer or one deal (``with_deal_scale``) in
    /// each simulation of a result of this tower (``apply``,
    /// ``apply_aggregate``, ``apply_annual`` or ``apply_term``).
    ///
    /// Every amount is over the year's premium for the placed share (the
    /// fixed or the swing-rated premium; reinstatement premiums are not in
    /// it). With ``d`` the deductions: ``total_deductions = CC + PC + BK +
    /// sum(d)``, ``combined_ratio = loss_ratio + total_deductions``,
    /// ``margin = 1 - combined_ratio`` and ``nmbf = margin`` plus the
    /// deductions kept outside it. For a deal, every amount is summed over
    /// its sections with the deal's own commission and brokerage added,
    /// over the sections' premium together; a section's own ratios leave
    /// the deal's scales out.
    ///
    /// Parameters
    /// ----------
    /// result : PredictiveDistribution
    ///     A result of this tower.
    /// layer : str
    ///     The layer's or the deal's name.
    ///
    /// Returns
    /// -------
    /// PredictiveDistribution
    ///     Dimension ``["ratio"]`` (``["ratio", "year"]`` for a term):
    ///     ``loss_ratio``, ``loss_ratio_before_terms`` for a layer whose
    ///     scales read it, ``ceding_commission``, ``profit_commission`` and
    ///     ``brokerage`` where the layer has them, each deduction by its
    ///     label, ``total_deductions``, ``combined_ratio``, ``nmbf`` and
    ///     ``margin``.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     For an unknown layer or deal, a result that is not this tower's,
    ///     or a premium that is not positive.
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.reinsurance import Layer, Tower
    /// >>> cover = (Layer.stop_loss("cover", 120.0, 0.0)
    /// ...          .with_premium_rate(1.0, 100.0)
    /// ...          .with_sliding_scale([(0.3, 0.5), (0.1, 0.9)])
    /// ...          .with_brokerage(0.025)
    /// ...          .with_deduction("tax", 0.03)
    /// ...          .with_deduction("manager_fee", 0.05, inside_nmbf=False))
    /// >>> tower = Tower([cover])
    /// >>> r = tower.deal_ratios(tower.apply_annual([40.0, 70.0, 150.0]), "cover")
    /// >>> [round(r.marginal([k]).draws[1], 12) for k in ["combined_ratio", "margin", "nmbf"]]
    /// [1.005, -0.005, 0.045]
    fn deal_ratios(
        &self,
        py: Python<'_>,
        result: PyRef<'_, PyPredictiveDistribution>,
        layer: &str,
    ) -> PyResult<PyPredictiveDistribution> {
        let (tower, pd) = (&self.inner, &result.inner);
        let inner = py.detach(|| tower.deal_ratios(pd, layer)).map_err(to_py)?;
        Ok(PyPredictiveDistribution { inner })
    }

    /// The reinsurer's P&L ledger of one layer or one deal
    /// (:meth:`with_deal_scale`) over the annual gross losses ``source``:
    /// one group that sells the cover, named ``layer``, with the premium
    /// received against the ceded loss, the commissions paid, the brokerage
    /// and each deduction, every leg at each atom of the source.
    ///
    /// The tower is applied to each atom as one annual loss
    /// (:meth:`apply_annual`), so the amounts are those :meth:`deal_ratios`
    /// divides by the premium. A deal books its sections' amounts with its
    /// own. :meth:`prospicio.aggregate.Book.ledger` books the same tower as
    /// covers bought and leaves brokerage and deductions out.
    ///
    /// The rows are ``Premium``, ``Loss``, ``Ceding commission``, ``Profit
    /// commission``, ``Brokerage`` and each deduction by its label, as the
    /// layer has them. NMBF is not a row: :meth:`deal_ratios` gives it.
    ///
    /// Parameters
    /// ----------
    /// source : Grid or tuple of (list of float, list of float)
    ///     The annual gross loss.
    /// layer : str
    ///     A layer or a deal.
    ///
    /// Returns
    /// -------
    /// prospicio.aggregate.Ledger
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     A joint source, a layer that cannot apply to an annual loss, a
    ///     booked layer with paid reinstatements, or an unknown layer or
    ///     deal.
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.reinsurance import Layer, Tower
    /// >>> cover = (Layer.stop_loss("cover", 120.0, 0.0)
    /// ...          .with_premium_rate(1.0, 100.0)
    /// ...          .with_ceding_commission(0.2)
    /// ...          .with_brokerage(0.025)
    /// ...          .with_deduction("tax", 0.03))
    /// >>> ledger = Tower([cover]).deal_ledger(([40.0, 150.0], [0.5, 0.5]), "cover")
    /// >>> ledger.result.values
    /// [-45.5, 34.5]
    fn deal_ledger(
        &self,
        py: Python<'_>,
        source: &Bound<'_, PyAny>,
        layer: &str,
    ) -> PyResult<crate::pnl::PyLedger> {
        let source = crate::pnl::source_of(source)?;
        let tower = &self.inner;
        Ok(crate::pnl::PyLedger {
            inner: py
                .detach(|| tower.deal_ledger(&source, layer))
                .map_err(to_py)?,
        })
    }

    /// Applies the tower over a contract term: ``years[t]`` holds year
    /// ``t + 1``'s simulated losses, and simulation ``j`` of every year
    /// belongs to the same path.
    ///
    /// The result has dimensions ``["kind", "layer", "year"]``: each of
    /// ``apply``'s components once per year, keyed by the year ``1..T``.
    /// Each year's ceded and net loss and premiums are what ``apply`` gives
    /// for that year alone; a profit commission or sliding scale that
    /// carries deficits or credits forward reads what the path's earlier
    /// years left. ``EventSet.term_years`` splits one simulation into the
    /// years of a term.
    ///
    /// Parameters
    /// ----------
    /// years : list of EventSet
    ///     One per year, each with the same number of simulations.
    ///
    /// Returns
    /// -------
    /// PredictiveDistribution
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.aggregate import EventSet
    /// >>> from prospicio.reinsurance import Layer, Tower
    /// >>> qs = (Layer.quota_share("QS", 1.0).with_premium_rate(1.0, 100.0)
    /// ...       .with_profit_commission(0.25, 0.1)
    /// ...       .with_profit_commission_carry_forward())
    /// >>> years = [EventSet.from_years([[120.0], [40.0]]), EventSet.from_years([[40.0], [40.0]])]
    /// >>> term = Tower([qs]).apply_term(years)
    /// >>> term.select("year", [2]).select("kind", ["profit_commission"]).mean()
    /// 8.75
    fn apply_term(
        &self,
        py: Python<'_>,
        years: Vec<PyRef<'_, PyEventSet>>,
    ) -> PyResult<PyPredictiveDistribution> {
        let years: Vec<EventSet> = years.iter().map(|e| e.inner.clone()).collect();
        let tower = &self.inner;
        let inner = py.detach(|| tower.apply_term(&years)).map_err(to_py)?;
        Ok(PyPredictiveDistribution { inner })
    }

    /// ``apply_term`` on the contract years a timeline splits into under
    /// the tower's cover basis (``with_cover_basis``; an error without one).
    ///
    /// Parameters
    /// ----------
    /// timeline : Timeline
    /// exposure : Exposure
    ///     Each underwriting year's share of each accident month; under
    ///     losses occurring only its number of years is used.
    ///
    /// Returns
    /// -------
    /// PredictiveDistribution
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.aggregate import EventSet, Exposure, Timeline
    /// >>> from prospicio.reinsurance import Layer, Tower
    /// >>> events = EventSet.from_years([[100.0]], times=[[13.5 / 24]])
    /// >>> timeline = Timeline(events, 24)
    /// >>> shares = [[0.0] * 24, [0.0] * 24]
    /// >>> shares[0][13], shares[1][13] = 0.25, 0.75
    /// >>> tower = Tower([Layer("XL", 50.0, 20.0)]).with_cover_basis("risks_attaching")
    /// >>> rad = tower.apply_timeline(timeline, Exposure(shares))
    /// >>> [rad.select("year", [y]).select("kind", ["ceded"]).mean() for y in (1, 2)]
    /// [5.0, 50.0]
    fn apply_timeline(
        &self,
        py: Python<'_>,
        timeline: PyRef<'_, PyTimeline>,
        exposure: PyRef<'_, PyExposure>,
    ) -> PyResult<PyPredictiveDistribution> {
        let (tower, timeline, exposure) = (&self.inner, &timeline.inner, &exposure.inner);
        let inner = py
            .detach(|| tower.apply_timeline(timeline, exposure))
            .map_err(to_py)?;
        Ok(PyPredictiveDistribution { inner })
    }

    /// ``apply_term`` on aggregate losses: year ``t`` of path ``j`` is
    /// simulation ``j``'s total of ``years[t]``, as in ``apply_aggregate``.
    ///
    /// Parameters
    /// ----------
    /// years : list of PredictiveDistribution
    ///
    /// Returns
    /// -------
    /// PredictiveDistribution
    fn apply_aggregate_term(
        &self,
        py: Python<'_>,
        years: Vec<PyRef<'_, PyPredictiveDistribution>>,
    ) -> PyResult<PyPredictiveDistribution> {
        let years: Vec<PredictiveDistribution> = years.iter().map(|e| e.inner.clone()).collect();
        let tower = &self.inner;
        let inner = py
            .detach(|| tower.apply_aggregate_term(&years))
            .map_err(to_py)?;
        Ok(PyPredictiveDistribution { inner })
    }

    /// Gross, ceded and net annual distributions on the grid, by FFT.
    ///
    /// Each layer's per-occurrence recoveries form a severity grid, which
    /// is compounded with the same claim count; annual terms and the share
    /// then apply to the total. With boundaries on multiples of the step
    /// the grids are exact for the discretized problem, with no sampling
    /// error. Grids are marginal (use ``apply`` on simulated events for
    /// joint results). ``net`` is given when no layer has annual terms, or
    /// when the last stage is a single aggregate cover such as a
    /// stop-loss; otherwise it is ``None``.
    ///
    /// Parameters
    /// ----------
    /// frequency : Poisson, NegativeBinomial or Binomial
    /// severity : Grid
    /// points : int
    ///     Points in every aggregate grid.
    ///
    /// Returns
    /// -------
    /// TowerGrids
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If a layer with annual terms inures to a later stage, or
    ///     ``points`` is 0.
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.reinsurance import Layer, Tower
    /// >>> from prospicio.distributions import Grid, Poisson
    /// >>> sev = Grid(1.0, [0.0, 0.4, 0.3, 0.2, 0.1])
    /// >>> r = Tower([Layer("2x2", 2.0, 2.0)]).on_grid(Poisson(3.0), sev, 200)
    /// >>> round(r.ceded[0].mean(), 12), r.on_points
    /// (1.2, True)
    fn on_grid(
        &self,
        py: Python<'_>,
        frequency: &Bound<'_, PyAny>,
        severity: PyRef<'_, PyGrid>,
        points: usize,
    ) -> PyResult<PyTowerGrids> {
        let n = AnyCount::extract(frequency)?;
        let (tower, sev) = (&self.inner, severity.inner.clone());
        let inner = py
            .detach(|| tower.on_grid(n.as_counting(), &sev, points))
            .map_err(to_py)?;
        Ok(PyTowerGrids {
            inner,
            deal_names: self.deal_names(),
        })
    }

    /// Joint annual gross, ceded and net amounts, from one bivariate FFT.
    /// Each pair has the first named amount in rows. Annual terms are
    /// supported on one layer. Memory grows with the square of ``points``.
    ///
    /// Parameters
    /// ----------
    /// frequency : Poisson, NegativeBinomial or Binomial
    /// severity : Grid
    /// points : int
    ///     Size of each axis, at most 2048.
    ///
    /// Returns
    /// -------
    /// JointLosses
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.reinsurance import Layer, Tower
    /// >>> from prospicio.distributions import Grid, Poisson
    /// >>> t = Tower([Layer("occ", 1.0, 1.0)])
    /// >>> j = t.joint_on_grid(Poisson(2), Grid(1, [0, 0.5, 0.5]), 64)
    /// >>> round(j.gross_net.mean(1), 8)
    /// 2.0
    fn joint_on_grid(
        &self,
        py: Python<'_>,
        frequency: &Bound<'_, PyAny>,
        severity: PyRef<'_, PyGrid>,
        points: usize,
    ) -> PyResult<PyJointLosses> {
        let n = AnyCount::extract(frequency)?;
        let (tower, sev) = (&self.inner, severity.inner.clone());
        let inner = py
            .detach(|| tower.joint_on_grid(n.as_counting(), &sev, points))
            .map_err(to_py)?;
        Ok(PyJointLosses { inner })
    }

    /// The tower applied to an annual loss on a grid, each year's total
    /// treated as one loss (as ``apply_aggregate`` does for draws): a quota
    /// share or stop-loss on a loss-ratio or annual-loss distribution, with
    /// its expected sliding-scale and profit commission. Inuring stages and
    /// annual terms are all allowed, and the net always exists.
    ///
    /// Parameters
    /// ----------
    /// annual : Grid
    ///     The annual loss.
    ///
    /// Returns
    /// -------
    /// AnnualGrids
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     For a surplus treaty or reinstatements pro rata as to time, which
    ///     need risks or event times.
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.reinsurance import Layer, Tower
    /// >>> from prospicio.distributions import Grid
    /// >>> probs = [0.0] * 81
    /// >>> for k in (50, 60, 70, 80):
    /// ...     probs[k] = 0.25
    /// >>> qs = Layer.quota_share("QS", 0.4).with_deposit_premium(100.0).with_ceding_commission(0.3)
    /// >>> r = Tower([qs]).on_annual_grid(Grid(1.0, probs))
    /// >>> round(r.ceded[0].mean(), 12), round(r.expected_ceding_commission[0], 12)
    /// (26.0, 12.0)
    fn on_annual_grid(&self, annual: PyRef<'_, PyGrid>) -> PyResult<PyAnnualGrids> {
        Ok(PyAnnualGrids {
            inner: self.inner.on_annual_grid(&annual.inner).map_err(to_py)?,
            deal_names: self.deal_names(),
        })
    }

    fn __repr__(&self) -> String {
        format!("Tower(layers={:?})", self.layer_names())
    }
}

/// A tower's annual distributions on the grid, from ``Tower.on_grid``.
///
/// Every grid is a marginal distribution. Ceded grids are at the placed
/// share and after annual terms; a layer with share ``c`` has step
/// ``c * h``.
#[pyclass(name = "TowerGrids", module = "prospicio.reinsurance", frozen)]
pub(crate) struct PyTowerGrids {
    pub(crate) inner: TowerGrids,
    deal_names: Vec<String>,
}

#[pymethods]
impl PyTowerGrids {
    /// Compound reports for stage cessions, ``None`` after nonlinear annual terms.
    #[getter]
    fn stage_ceded_reports(&self) -> Vec<Option<PyCompoundReport>> {
        self.inner
            .stage_ceded_reports
            .iter()
            .map(|r| r.clone().map(|inner| PyCompoundReport { inner }))
            .collect()
    }

    /// Net loss report when the net is compounded directly.
    #[getter]
    fn net_report(&self) -> Option<PyCompoundReport> {
        self.inner
            .net_report
            .clone()
            .map(|inner| PyCompoundReport { inner })
    }

    /// Total cession report when compounded directly.
    #[getter]
    fn total_ceded_report(&self) -> Option<PyCompoundReport> {
        self.inner
            .total_ceded_report
            .clone()
            .map(|inner| PyCompoundReport { inner })
    }

    /// Annual gross loss.
    #[getter]
    fn gross(&self) -> PyGrid {
        PyGrid {
            inner: self.inner.gross.clone(),
        }
    }

    /// The compound calculation behind ``gross``.
    #[getter]
    fn gross_report(&self) -> PyCompoundReport {
        PyCompoundReport {
            inner: self.inner.gross_report.clone(),
        }
    }

    /// Annual ceded loss of each layer, in tower order.
    #[getter]
    fn ceded(&self) -> Vec<PyGrid> {
        self.inner
            .ceded
            .iter()
            .map(|g| PyGrid { inner: g.clone() })
            .collect()
    }

    /// The compound calculation behind each layer: its annual recovery at
    /// 100%, before annual terms.
    #[getter]
    fn ceded_reports(&self) -> Vec<PyCompoundReport> {
        self.inner
            .ceded_reports
            .iter()
            .map(|r| PyCompoundReport { inner: r.clone() })
            .collect()
    }

    /// Annual ceded loss of each stage, its layers together: the total
    /// cession ``aggregate`` reports as ``Ceded``. ``None`` for a stage of
    /// several layers one of which has annual terms.
    #[getter]
    fn stage_ceded(&self) -> Vec<Option<PyGrid>> {
        self.inner
            .stage_ceded
            .iter()
            .map(|g| g.clone().map(|inner| PyGrid { inner }))
            .collect()
    }

    /// Annual net loss, or ``None`` when it is not a single compound total.
    #[getter]
    fn net(&self) -> Option<PyGrid> {
        self.inner.net.clone().map(|inner| PyGrid { inner })
    }

    /// Annual ceded loss of the whole tower, every layer together, or
    /// ``None`` when it is not a single compound total: several layers
    /// with annual terms (reinstatements, aggregate limits or deductibles),
    /// or an aggregate cover after per-occurrence stages.
    #[getter]
    fn total_ceded(&self) -> Option<PyGrid> {
        self.inner.total_ceded.clone().map(|inner| PyGrid { inner })
    }

    /// Expected reinstatement premium of each layer; 0 without paid
    /// reinstatements.
    #[getter]
    fn expected_reinstatement_premium(&self) -> Vec<f64> {
        self.inner.expected_reinstatement_premium.clone()
    }

    /// Expected premium of each layer: the swing-rated premium's mean, or
    /// else the fixed premium (0 when none is set).
    #[getter]
    fn expected_premium(&self) -> Vec<f64> {
        self.inner.expected_premium.clone()
    }

    /// Expected ceding commission (flat or sliding) of each layer.
    #[getter]
    fn expected_ceding_commission(&self) -> Vec<f64> {
        self.inner.expected_ceding_commission.clone()
    }

    /// Expected profit commission of each layer.
    #[getter]
    fn expected_profit_commission(&self) -> Vec<f64> {
        self.inner.expected_profit_commission.clone()
    }

    /// Expected no-claims bonus of each layer, 0 for a layer without one.
    #[getter]
    fn expected_no_claims_bonus(&self) -> Vec<f64> {
        self.inner.expected_no_claims_bonus.clone()
    }

    /// Expected ceding commission of each deal (``Tower.deal_scale``), by
    /// its name, read on its sections' loss ratio together; 0 for a deal
    /// without one.
    #[getter]
    fn expected_deal_ceding_commission(&self) -> HashMap<String, f64> {
        self.deal_names
            .iter()
            .cloned()
            .zip(self.inner.expected_deal_ceding_commission.iter().copied())
            .collect()
    }

    /// Expected brokerage of each deal, by its name; 0 without one.
    #[getter]
    fn expected_deal_brokerage(&self) -> HashMap<String, f64> {
        self.deal_names
            .iter()
            .cloned()
            .zip(self.inner.expected_deal_brokerage.iter().copied())
            .collect()
    }

    /// Each view priced on its own by a distortion: the stand-alone price
    /// of the gross, of every layer's cession and of the net, as
    /// ``aggregate``'s ``reins_price_df``.
    ///
    /// Parameters
    /// ----------
    /// distortion : Distortion
    ///
    /// Returns
    /// -------
    /// TowerPrice
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.reinsurance import Layer, Tower
    /// >>> from prospicio.distributions import Grid, Poisson
    /// >>> from prospicio.risk import Distortion
    /// >>> sev = Grid(1.0, [0.0, 0.4, 0.3, 0.2, 0.1])
    /// >>> r = Tower([Layer("2x2", 2.0, 2.0)]).on_grid(Poisson(3.0), sev, 200)
    /// >>> p = r.price(Distortion.proportional_hazard(0.7))
    /// >>> round(p.ceded[0].loss, 12), p.ceded[0].premium > p.ceded[0].loss
    /// (1.2, True)
    fn price(&self, distortion: PyRef<'_, PyDistortion>) -> PyTowerPrice {
        PyTowerPrice {
            inner: self.inner.price(&distortion.inner),
        }
    }

    /// Whether every boundary and net loss fell on a grid point. When
    /// ``False``, means are still exact but shapes are smeared by up to a
    /// step.
    #[getter]
    fn on_points(&self) -> bool {
        self.inner.on_points
    }

    fn __repr__(&self) -> String {
        format!(
            "TowerGrids(layers={}, net={}, on_points={})",
            self.inner.ceded.len(),
            self.inner.net.is_some(),
            self.inner.on_points
        )
    }
}

/// One view's price under a distortion, from ``TowerGrids.price``: the
/// expected loss ``loss``, the premium, the margin ``premium - loss`` and
/// the loss ratio ``loss / premium``.
#[pyclass(name = "ViewPrice", module = "prospicio.reinsurance", frozen)]
pub(crate) struct PyViewPrice {
    inner: ViewPrice,
}

#[pymethods]
impl PyViewPrice {
    /// The expected loss.
    #[getter]
    fn loss(&self) -> f64 {
        self.inner.loss
    }

    /// The distorted expectation.
    #[getter]
    fn premium(&self) -> f64 {
        self.inner.premium
    }

    /// ``premium - loss``.
    #[getter]
    fn margin(&self) -> f64 {
        self.inner.margin
    }

    /// ``loss / premium``.
    #[getter]
    fn loss_ratio(&self) -> f64 {
        self.inner.loss_ratio
    }

    fn __repr__(&self) -> String {
        format!(
            "ViewPrice(loss={}, premium={})",
            self.inner.loss, self.inner.premium
        )
    }
}

/// A tower's views priced by a distortion, from ``TowerGrids.price``.
#[pyclass(name = "TowerPrice", module = "prospicio.reinsurance", frozen)]
pub(crate) struct PyTowerPrice {
    inner: TowerPrice,
}

#[pymethods]
impl PyTowerPrice {
    /// The gross.
    #[getter]
    fn gross(&self) -> PyViewPrice {
        PyViewPrice {
            inner: self.inner.gross,
        }
    }

    /// Each layer's cession, in tower order.
    #[getter]
    fn ceded(&self) -> Vec<PyViewPrice> {
        self.inner
            .ceded
            .iter()
            .map(|&inner| PyViewPrice { inner })
            .collect()
    }

    /// Each stage's total cession, ``None`` where ``stage_ceded`` is.
    #[getter]
    fn stages(&self) -> Vec<Option<PyViewPrice>> {
        self.inner
            .stages
            .iter()
            .map(|v| v.map(|inner| PyViewPrice { inner }))
            .collect()
    }

    /// The net, or ``None`` when the tower has no net grid.
    #[getter]
    fn net(&self) -> Option<PyViewPrice> {
        self.inner.net.map(|inner| PyViewPrice { inner })
    }

    fn __repr__(&self) -> String {
        format!(
            "TowerPrice(gross={}, layers={}, net={})",
            self.inner.gross.premium,
            self.inner.ceded.len(),
            self.inner.net.is_some()
        )
    }
}

/// A per-occurrence layer's statistics, from
/// ``occurrence_layer_statistics``.
#[pyclass(name = "LayerStatistics", module = "prospicio.reinsurance", frozen)]
pub(crate) struct PyLayerStatistics {
    inner: LayerStatistics,
}

#[pymethods]
impl PyLayerStatistics {
    /// The placed share.
    #[getter]
    fn share(&self) -> f64 {
        self.inner.share
    }

    /// The per-occurrence limit.
    #[getter]
    fn limit(&self) -> f64 {
        self.inner.limit
    }

    /// The attachment.
    #[getter]
    fn attachment(&self) -> f64 {
        self.inner.attachment
    }

    /// ``P(X > attachment)``, per claim.
    #[getter]
    fn pr_attach(&self) -> f64 {
        self.inner.pr_attach
    }

    /// ``P(X >= attachment + limit)``, per claim.
    #[getter]
    fn pr_detach(&self) -> f64 {
        self.inner.pr_detach
    }

    /// The chance of a loss to the layer in the year.
    #[getter]
    fn pr_loss(&self) -> f64 {
        self.inner.pr_loss
    }

    /// The annual ceded mean over ``share * limit``.
    #[getter]
    fn loss_on_line(&self) -> f64 {
        self.inner.loss_on_line
    }

    /// The number of claims that reach the layer.
    #[getter]
    fn count(&self) -> PyCompoundMoments {
        PyCompoundMoments {
            inner: self.inner.count,
        }
    }

    /// The ceded loss of a claim that reaches the layer, at the share.
    #[getter]
    fn severity(&self) -> PyCompoundMoments {
        PyCompoundMoments {
            inner: self.inner.severity,
        }
    }

    /// The annual ceded loss, at the share.
    #[getter]
    fn aggregate(&self) -> PyCompoundMoments {
        PyCompoundMoments {
            inner: self.inner.aggregate,
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "LayerStatistics({} x {} xs {}, pr_loss={}, loss_on_line={})",
            self.inner.share,
            self.inner.limit,
            self.inner.attachment,
            self.inner.pr_loss,
            self.inner.loss_on_line
        )
    }
}

/// The statistics of ``share`` of ``limit`` xs ``attachment`` per
/// occurrence on a severity grid, as ``aggregate``'s ``reins_stats_df``.
///
/// The chances that a claim reaches the layer (``P(X > a)``, exclusive)
/// and exhausts it (``P(X >= a + l)``, inclusive), and that the year has a
/// loss to it; the excess count (the count thinned to the claims that
/// reach the layer), the layer severity given a loss to it and the annual
/// ceded loss, each by its first three cumulants; and the loss on line.
/// The share scales the moments exactly.
///
/// Parameters
/// ----------
/// frequency : Poisson, NegativeBinomial or Binomial
/// severity : Grid
/// share : float
///     In ``(0, 1]``.
/// limit : float
///     May be ``inf``; the loss on line is then 0.
/// attachment : float
///
/// Returns
/// -------
/// LayerStatistics
///
/// Raises
/// ------
/// ValueError
///     For a share outside ``(0, 1]``, a non-positive limit or a negative
///     attachment.
///
/// Examples
/// --------
/// >>> from prospicio.reinsurance import occurrence_layer_statistics
/// >>> from prospicio.distributions import Grid, Poisson
/// >>> sev = Grid(1.0, [0.0, 0.4, 0.3, 0.2, 0.1])
/// >>> s = occurrence_layer_statistics(Poisson(3.0), sev, 1.0, 2.0, 2.0)
/// >>> round(s.pr_attach, 12), round(s.count.mean, 12), round(s.aggregate.mean, 12)
/// (0.3, 0.9, 1.2)
#[pyfunction]
pub(crate) fn occurrence_layer_statistics(
    frequency: &Bound<'_, PyAny>,
    severity: PyRef<'_, PyGrid>,
    share: f64,
    limit: f64,
    attachment: f64,
) -> PyResult<PyLayerStatistics> {
    let n = AnyCount::extract(frequency)?;
    let inner = prospicio_aggregate::occurrence_layer_statistics(
        n.as_counting(),
        &severity.inner,
        share,
        limit,
        attachment,
    )
    .map_err(to_py)?;
    Ok(PyLayerStatistics { inner })
}

/// The total cession of several per-occurrence layers, from
/// ``occurrence_cession_statistics``.
#[pyclass(name = "CessionStatistics", module = "prospicio.reinsurance", frozen)]
pub(crate) struct PyCessionStatistics {
    inner: prospicio_aggregate::CessionStatistics,
}

#[pymethods]
impl PyCessionStatistics {
    /// ``P(X > a)`` at the lowest attachment, per claim.
    #[getter]
    fn pr_attach(&self) -> f64 {
        self.inner.pr_attach
    }

    /// The chance of a loss to the cession in the year.
    #[getter]
    fn pr_loss(&self) -> f64 {
        self.inner.pr_loss
    }

    /// The annual ceded mean over the placed limits; 0 when one is
    /// unlimited.
    #[getter]
    fn loss_on_line(&self) -> f64 {
        self.inner.loss_on_line
    }

    /// The ceded loss of a claim, every claim counted.
    #[getter]
    fn severity(&self) -> PyCompoundMoments {
        PyCompoundMoments {
            inner: self.inner.severity,
        }
    }

    /// The annual ceded loss.
    #[getter]
    fn aggregate(&self) -> PyCompoundMoments {
        PyCompoundMoments {
            inner: self.inner.aggregate,
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "CessionStatistics(pr_loss={}, loss_on_line={})",
            self.inner.pr_loss, self.inner.loss_on_line
        )
    }
}

/// The statistics of the total cession of several per-occurrence layers
/// side by side, as ``aggregate``'s ``Ceded`` column of
/// ``reins_stats_df``: a claim cedes the sum of ``share * min(max(x - a,
/// 0), limit)`` over the layers. Moments are exact for the grid.
///
/// Parameters
/// ----------
/// frequency : Poisson, NegativeBinomial or Binomial
/// severity : Grid
/// layers : list of (share, limit, attachment)
///
/// Returns
/// -------
/// CessionStatistics
///
/// Examples
/// --------
/// >>> from prospicio.reinsurance import occurrence_cession_statistics
/// >>> from prospicio.distributions import Grid, Poisson
/// >>> sev = Grid(1.0, [0.0, 0.4, 0.3, 0.2, 0.1])
/// >>> c = occurrence_cession_statistics(Poisson(3.0), sev, [(1.0, 1.0, 1.0), (1.0, 2.0, 2.0)])
/// >>> round(c.aggregate.mean, 12)
/// 3.0
#[pyfunction]
pub(crate) fn occurrence_cession_statistics(
    frequency: &Bound<'_, PyAny>,
    severity: PyRef<'_, PyGrid>,
    layers: Vec<(f64, f64, f64)>,
) -> PyResult<PyCessionStatistics> {
    let n = AnyCount::extract(frequency)?;
    let inner = prospicio_aggregate::occurrence_cession_statistics(
        n.as_counting(),
        &severity.inner,
        &layers,
    )
    .map_err(to_py)?;
    Ok(PyCessionStatistics { inner })
}

/// An aggregate cover's statistics, from ``aggregate_layer_statistics``.
#[pyclass(
    name = "AggregateLayerStatistics",
    module = "prospicio.reinsurance",
    frozen
)]
pub(crate) struct PyAggregateLayerStatistics {
    inner: prospicio_aggregate::AggregateLayerStatistics,
}

#[pymethods]
impl PyAggregateLayerStatistics {
    /// The placed share.
    #[getter]
    fn share(&self) -> f64 {
        self.inner.share
    }

    /// The aggregate limit.
    #[getter]
    fn limit(&self) -> f64 {
        self.inner.limit
    }

    /// The aggregate retention.
    #[getter]
    fn attachment(&self) -> f64 {
        self.inner.attachment
    }

    /// ``P(S > attachment)``: the chance of a loss to the cover.
    #[getter]
    fn pr_attach(&self) -> f64 {
        self.inner.pr_attach
    }

    /// ``P(S >= attachment + limit)``; 0 for an unlimited cover.
    #[getter]
    fn pr_detach(&self) -> f64 {
        self.inner.pr_detach
    }

    /// The ceded mean over ``share * limit``; 0 for an unlimited cover.
    #[getter]
    fn loss_on_line(&self) -> f64 {
        self.inner.loss_on_line
    }

    /// The annual ceded loss, at the share.
    #[getter]
    fn aggregate(&self) -> PyCompoundMoments {
        PyCompoundMoments {
            inner: self.inner.aggregate,
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "AggregateLayerStatistics({} x {} xs {}, pr_attach={}, loss_on_line={})",
            self.inner.share,
            self.inner.limit,
            self.inner.attachment,
            self.inner.pr_attach,
            self.inner.loss_on_line
        )
    }
}

/// The statistics of ``share`` of ``limit`` xs ``attachment`` on an annual
/// total, an aggregate cover such as a stop loss, as ``aggregate``'s
/// ``reins_stats_df`` for its ``agg`` layers: the chances of reaching and
/// exhausting the cover, the loss on line and the ceded loss's first three
/// cumulants, exact for the grid.
///
/// Parameters
/// ----------
/// annual : Grid
///     The annual total the cover sees: a compound grid, or a tower's net.
/// share : float
/// limit : float
///     May be ``inf``.
/// attachment : float
///
/// Returns
/// -------
/// AggregateLayerStatistics
///
/// Examples
/// --------
/// >>> from prospicio.reinsurance import aggregate_layer_statistics
/// >>> from prospicio.distributions import Grid
/// >>> s = aggregate_layer_statistics(Grid(1.0, [0.2, 0.3, 0.3, 0.2]), 1.0, 1.0, 1.0)
/// >>> round(s.pr_attach, 12), round(s.aggregate.mean, 12)
/// (0.5, 0.5)
#[pyfunction]
pub(crate) fn aggregate_layer_statistics(
    annual: PyRef<'_, PyGrid>,
    share: f64,
    limit: f64,
    attachment: f64,
) -> PyResult<PyAggregateLayerStatistics> {
    let inner =
        prospicio_aggregate::aggregate_layer_statistics(&annual.inner, share, limit, attachment)
            .map_err(to_py)?;
    Ok(PyAggregateLayerStatistics { inner })
}

/// A tower applied to an annual loss distribution, from
/// ``Tower.on_annual_grid``. Ceded grids are at the placed share and after
/// annual terms; a layer with share ``c`` has step ``c * h``.
#[pyclass(name = "AnnualGrids", module = "prospicio.reinsurance", frozen)]
pub(crate) struct PyAnnualGrids {
    inner: AnnualGrids,
    deal_names: Vec<String>,
}

#[pymethods]
impl PyAnnualGrids {
    /// The annual loss given.
    #[getter]
    fn gross(&self) -> PyGrid {
        PyGrid {
            inner: self.inner.gross.clone(),
        }
    }

    /// Annual ceded loss of each layer, in tower order.
    #[getter]
    fn ceded(&self) -> Vec<PyGrid> {
        self.inner
            .ceded
            .iter()
            .map(|g| PyGrid { inner: g.clone() })
            .collect()
    }

    /// Annual net loss.
    #[getter]
    fn net(&self) -> PyGrid {
        PyGrid {
            inner: self.inner.net.clone(),
        }
    }

    /// Expected reinstatement premium of each layer.
    #[getter]
    fn expected_reinstatement_premium(&self) -> Vec<f64> {
        self.inner.expected_reinstatement_premium.clone()
    }

    /// Expected premium of each layer: the swing-rated premium's mean, or
    /// else the fixed premium.
    #[getter]
    fn expected_premium(&self) -> Vec<f64> {
        self.inner.expected_premium.clone()
    }

    /// Expected ceding commission (flat or sliding) of each layer.
    #[getter]
    fn expected_ceding_commission(&self) -> Vec<f64> {
        self.inner.expected_ceding_commission.clone()
    }

    /// Expected profit commission of each layer.
    #[getter]
    fn expected_profit_commission(&self) -> Vec<f64> {
        self.inner.expected_profit_commission.clone()
    }

    /// Expected no-claims bonus of each layer, 0 for a layer without one.
    #[getter]
    fn expected_no_claims_bonus(&self) -> Vec<f64> {
        self.inner.expected_no_claims_bonus.clone()
    }

    /// Expected ceding commission of each deal (``Tower.deal_scale``), by
    /// its name, read on its sections' loss ratio together; 0 for a deal
    /// without one.
    #[getter]
    fn expected_deal_ceding_commission(&self) -> HashMap<String, f64> {
        self.deal_names
            .iter()
            .cloned()
            .zip(self.inner.expected_deal_ceding_commission.iter().copied())
            .collect()
    }

    /// Expected brokerage of each deal, by its name; 0 without one.
    #[getter]
    fn expected_deal_brokerage(&self) -> HashMap<String, f64> {
        self.deal_names
            .iter()
            .cloned()
            .zip(self.inner.expected_deal_brokerage.iter().copied())
            .collect()
    }

    /// Whether every ceded and net loss fell on a grid point. The
    /// expectations are exact either way.
    #[getter]
    fn on_points(&self) -> bool {
        self.inner.on_points
    }

    fn __repr__(&self) -> String {
        format!(
            "AnnualGrids(layers={}, on_points={})",
            self.inner.ceded.len(),
            self.inner.on_points
        )
    }
}

/// A per-risk excess of loss with an event limit, inuring to a cat cover.
///
/// ``years[i][e]`` are the losses of the risks event ``e`` of year ``i``
/// hits. Each risk's recovery is ``layer``'s occurrence terms on its loss;
/// an event's recoveries are summed and capped at ``event_limit``; the
/// layer's annual terms then use up the events' capped recoveries in
/// order, at its share. The net events, each event's gross less its
/// cession, are an ``EventSet`` for a tower of cat layers to take as its
/// gross. The layer must be a plain per-risk layer on the loss basis.
///
/// Parameters
/// ----------
/// layer : Layer
/// years : list of list of list of float
/// event_limit : float, optional
///     The most the layer recovers from one event, at 100%.
/// times : list of list of float, optional
///     Each event's time in the year, passed to the net events.
/// seed : int, default 0
///     Recorded on the net event set.
///
/// Returns
/// -------
/// dict
///     ``ceded`` (each year's cession), ``ceded_by_event`` and ``net``
///     (an ``EventSet``).
///
/// Examples
/// --------
/// >>> from prospicio.reinsurance import Layer, Tower, per_risk_inuring
/// >>> r = per_risk_inuring(Layer("PR", 5.0, 5.0), [[[12.0, 8.0, 15.0]]], event_limit=10.0)
/// >>> r["ceded"], r["net"].events(0)
/// ([10.0], [25.0])
/// >>> Tower([Layer("Cat", 20.0, 10.0)]).ceded(r["net"].events(0))
/// [15.0]
#[pyfunction]
#[pyo3(signature = (layer, years, event_limit = None, times = None, seed = 0))]
pub(crate) fn per_risk_inuring<'py>(
    py: Python<'py>,
    layer: PyRef<'_, PyLayer>,
    years: Vec<Vec<Vec<f64>>>,
    event_limit: Option<f64>,
    times: Option<Vec<Vec<f64>>>,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let l = layer.inner.clone();
    let r = py
        .detach(|| {
            prospicio_aggregate::per_risk_inuring(&l, event_limit, &years, times.as_deref(), seed)
        })
        .map_err(to_py)?;
    let d = PyDict::new(py);
    d.set_item("ceded", r.ceded)?;
    d.set_item("ceded_by_event", r.ceded_by_event)?;
    d.set_item("net", crate::aggregate::PyEventSet { inner: r.net })?;
    Ok(d)
}

/// ``per_risk_inuring`` on an event set whose losses are risks' losses and
/// whose occurrence ids (``EventSet.with_occurrence_ids``) group the risks
/// hit by one event (#1383); a risk without an id is an event of its own.
///
/// Each risk's recovery is ``layer``'s occurrence terms on its loss; an
/// event's recoveries are summed and capped at ``event_limit``; the
/// layer's annual terms then use up the events' capped recoveries in order,
/// at its share. Each event's cession is split back to its risks pro rata
/// to their recoveries. The net keeps each risk's labels and id, so a cat
/// tower on it reads each event net across classes and splits its result
/// by class.
///
/// Parameters
/// ----------
/// layer : Layer
/// events : EventSet
///     Without an aggregate part.
/// event_limit : float, optional
///     The most the layer recovers from one event, at 100%.
///
/// Returns
/// -------
/// dict
///     ``ceded`` (each year's cession), ``ceded_events`` (each risk's
///     cession, risks ceding nothing left out) and ``net`` (each risk's
///     net loss), the last two ``EventSet``.
///
/// Examples
/// --------
/// >>> from prospicio.aggregate import EventSet
/// >>> from prospicio.reinsurance import Layer, per_risk_inuring_events
/// >>> e = EventSet.from_years([[12.0, 8.0, 15.0]]).with_occurrence_ids([1, 1, 1])
/// >>> r = per_risk_inuring_events(Layer("PR", 5.0, 5.0), e, event_limit=10.0)
/// >>> r["ceded"], r["net"].occurrence_losses(0)
/// ([10.0], [25.0])
#[pyfunction]
#[pyo3(signature = (layer, events, event_limit = None))]
pub(crate) fn per_risk_inuring_events<'py>(
    py: Python<'py>,
    layer: PyRef<'_, PyLayer>,
    events: PyRef<'_, crate::aggregate::PyEventSet>,
    event_limit: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let l = layer.inner.clone();
    let e = &events.inner;
    let r = py
        .detach(|| prospicio_aggregate::per_risk_inuring_events(&l, event_limit, e))
        .map_err(to_py)?;
    let d = PyDict::new(py);
    d.set_item("ceded", r.ceded)?;
    d.set_item(
        "ceded_events",
        crate::aggregate::PyEventSet {
            inner: r.ceded_events,
        },
    )?;
    d.set_item("net", crate::aggregate::PyEventSet { inner: r.net })?;
    Ok(d)
}

/// The Solvency II capital requirement for type 1 exposures and its parts,
/// from ``solvency2_type1``.
#[pyclass(name = "Solvency2Type1", module = "prospicio.reinsurance", frozen)]
pub(crate) struct PySolvency2Type1 {
    inner: prospicio_aggregate::solvency2::Type1,
}

#[pymethods]
impl PySolvency2Type1 {
    /// ``V_inter`` (Art 201(2)), over every ordered pair of groups of equal
    /// probability of default.
    #[getter]
    fn v_inter(&self) -> f64 {
        self.inner.v_inter
    }

    /// ``V_intra`` (Art 201(3)), within each group.
    #[getter]
    fn v_intra(&self) -> f64 {
        self.inner.v_intra
    }

    /// The standard deviation of the loss distribution,
    /// ``sqrt(v_inter + v_intra)``.
    #[getter]
    fn sigma(&self) -> f64 {
        self.inner.sigma
    }

    /// The sum of the losses given default.
    #[getter]
    fn total_lgd(&self) -> f64 {
        self.inner.total_lgd
    }

    /// ``SCR_def,1`` (Art 200).
    #[getter]
    fn scr(&self) -> f64 {
        self.inner.scr
    }

    fn __repr__(&self) -> String {
        format!(
            "Solvency2Type1(scr={}, sigma={}, total_lgd={})",
            self.inner.scr, self.inner.sigma, self.inner.total_lgd
        )
    }
}

/// The Solvency II probability of default of a counterparty with an
/// external credit assessment, by its credit quality step (Delegated
/// Regulation (EU) 2015/35, Art 199(2)): steps 0 to 6 give 0.002 %,
/// 0.01 %, 0.05 %, 0.24 %, 1.2 %, 4.2 % and 4.2 %.
///
/// Parameters
/// ----------
/// step : int
///     The credit quality step, 0 to 6.
///
/// Returns
/// -------
/// float
///
/// Raises
/// ------
/// ValueError
///     For a step above 6.
/// OverflowError
///     For a negative step.
///
/// Examples
/// --------
/// >>> from prospicio.reinsurance import solvency2_probability_by_step
/// >>> solvency2_probability_by_step(3)
/// 0.0024
#[pyfunction]
pub(crate) fn solvency2_probability_by_step(step: u8) -> PyResult<f64> {
    prospicio_aggregate::solvency2::probability_by_step(step).map_err(to_py)
}

/// The Solvency II probability of default of an unrated insurance or
/// reinsurance undertaking that meets its MCR, by its solvency ratio
/// (Art 199(3)).
///
/// Linear in the ratio between the table's points, 196 % (0.01 %), 175 %
/// (0.05 %), 150 % (0.1 %), 125 % (0.2 %), 122 % (0.24 %), 100 % (0.5 %),
/// 95 % (1.2 %) and 75 % (4.2 %); 0.01 % at or above 196 % and 4.2 % at or
/// below 75 %. An undertaking that does not meet its MCR has 4.2 %.
///
/// Parameters
/// ----------
/// scr_ratio : float
///     The solvency ratio as a fraction: 1.5 for 150 % (150 would give
///     0.01 %).
///
/// Returns
/// -------
/// float
///
/// Raises
/// ------
/// ValueError
///     For a ratio that is NaN or negative.
///
/// Examples
/// --------
/// >>> from prospicio.reinsurance import solvency2_probability_by_ratio
/// >>> solvency2_probability_by_ratio(1.25)
/// 0.002
/// >>> solvency2_probability_by_ratio(0.5)
/// 0.042
#[pyfunction]
pub(crate) fn solvency2_probability_by_ratio(scr_ratio: f64) -> PyResult<f64> {
    prospicio_aggregate::solvency2::probability_by_ratio(scr_ratio).map_err(to_py)
}

/// The Solvency II loss given default of a reinsurance arrangement
/// (Art 192(2)): ``max(lgd_share * (recoverables + 0.5 * risk_mitigation)
/// - factor * collateral, 0)``.
///
/// Parameters
/// ----------
/// recoverables : float
///     The best estimate of the amounts recoverable and the corresponding
///     debtors.
/// risk_mitigation : float
///     ``RM_re``, the arrangement's risk-mitigating effect on underwriting
///     risk (Art 196).
/// collateral : float
///     The risk-adjusted value of the collateral (Art 197), non-negative.
/// lgd_share : float, default 0.5
///     0.5, or 0.9 for a counterparty with 60 % or more of its assets
///     under collateral arrangements; any value in ``[0, 1]`` is accepted.
/// factor : float, default 1.0
///     The factor of Art 197(7) on the collateral: F (1.0 or 0.5) with the
///     50 % share; with the 90 % share F' (1.0 or 0.18) until 2027-01-29
///     and F''' (1.0 or 0.9) from 2027-01-30 (Delegated Regulation (EU)
///     2026/269); in ``[0, 1]``.
///
/// Returns
/// -------
/// float
///
/// Raises
/// ------
/// ValueError
///     For inputs that are not finite, negative collateral, or a share or
///     factor outside ``[0, 1]``.
///
/// Examples
/// --------
/// >>> from prospicio.reinsurance import solvency2_reinsurance_lgd
/// >>> solvency2_reinsurance_lgd(100.0, 40.0, 30.0)
/// 30.0
/// >>> solvency2_reinsurance_lgd(100.0, 40.0, 30.0, lgd_share=0.9, factor=0.18)
/// 102.6
#[pyfunction]
#[pyo3(signature = (recoverables, risk_mitigation, collateral, lgd_share = 0.5, factor = 1.0))]
pub(crate) fn solvency2_reinsurance_lgd(
    recoverables: f64,
    risk_mitigation: f64,
    collateral: f64,
    lgd_share: f64,
    factor: f64,
) -> PyResult<f64> {
    prospicio_aggregate::solvency2::reinsurance_lgd(
        recoverables,
        risk_mitigation,
        collateral,
        lgd_share,
        factor,
    )
    .map_err(to_py)
}

/// The Solvency II capital requirement for counterparty default risk on
/// type 1 exposures (Arts 200 and 201).
///
/// The exposures are grouped by probability of default; ``v_inter`` sums
/// over every ordered pair of groups, the diagonal included, ``PD_j (1 -
/// PD_j) PD_k (1 - PD_k) / (1.25 (PD_j + PD_k) - PD_j PD_k)`` times the
/// groups' total losses given default (a term whose two probabilities are
/// both 0 is 0, EIOPA Q&A 2530 and Art 201(2)(a) as amended by 2026/269),
/// and ``v_intra`` sums ``1.5 PD_j (1 - PD_j)
/// / (2.5 - PD_j)`` times each group's squared losses given default. The
/// charge is ``3 sigma`` if ``sigma`` is at most 7 % of the total loss given
/// default, ``5 sigma`` if at most 20 %, and the total otherwise.
///
/// Parameters
/// ----------
/// exposures : list of (float, float)
///     Each exposure's probability of default, in ``[0, 1]``, and loss given
///     default, non-negative. An empty list gives a charge of 0. Each entry
///     is one single name exposure (Art 199(1)); Art 201(3) squares each
///     one's loss given default, so one reinsurer split over several entries
///     with the same probability understates ``v_intra``.
///
/// Returns
/// -------
/// Solvency2Type1
///
/// Raises
/// ------
/// ValueError
///     For a probability outside ``[0, 1]`` or a negative or infinite loss
///     given default.
///
/// Examples
/// --------
/// >>> from prospicio.reinsurance import solvency2_type1
/// >>> t = solvency2_type1([(0.002, 100.0)])
/// >>> round(t.sigma ** 2, 12), round(t.scr / t.sigma, 12)
/// (19.96, 3.0)
#[pyfunction]
pub(crate) fn solvency2_type1(exposures: Vec<(f64, f64)>) -> PyResult<PySolvency2Type1> {
    let inner: prospicio_aggregate::solvency2::Type1 =
        prospicio_aggregate::solvency2::type1(&exposures).map_err(to_py)?;
    Ok(PySolvency2Type1 { inner })
}

/// A reinsurer on a :class:`Panel`: its one-year probability of default,
/// the recovery rate on what it owes when it defaults, the collateral held
/// against it and its loading on the systematic factor
/// (``docs/design/reinsurer-default.md``).
///
/// Parameters
/// ----------
/// name : str
///     Unique on a panel.
/// probability : float
///     One-year probability of default, in ``[0, 1]``.
/// recovery : float
///     Share of the uncollateralised exposure recovered on default, in
///     ``[0, 1]``.
/// collateral : float, default 0.0
///     Collateral held against this reinsurer (a trust fund or letter of
///     credit), netted once across all its layers: finite and non-negative.
/// correlation : float, default 0.0
///     The loading ``rho`` on the systematic factor, in ``[0, 1)``: 0 is
///     independent default, and a larger ``rho`` moves the defaults into
///     the years with the largest driver without changing how often the
///     reinsurer defaults.
///
/// Raises
/// ------
/// ValueError
///     If a field is out of range.
///
/// Examples
/// --------
/// >>> from prospicio.reinsurance import Reinsurer
/// >>> r = Reinsurer("Re A", 0.002, 0.4, collateral=1e6, correlation=0.3)
/// >>> r.probability, r.collateral
/// (0.002, 1000000.0)
#[pyclass(name = "Reinsurer", module = "prospicio.reinsurance", frozen)]
pub(crate) struct PyReinsurer {
    pub(crate) inner: Reinsurer,
}

#[pymethods]
impl PyReinsurer {
    #[new]
    #[pyo3(signature = (name, probability, recovery, collateral = 0.0, correlation = 0.0))]
    fn new(
        name: &str,
        probability: f64,
        recovery: f64,
        collateral: f64,
        correlation: f64,
    ) -> PyResult<Self> {
        let inner = Reinsurer::new(name, probability, recovery)
            .and_then(|r| r.collateral(collateral))
            .and_then(|r| r.correlation(correlation))
            .map_err(to_py)?;
        Ok(Self { inner })
    }

    /// The reinsurer's name.
    #[getter]
    fn name(&self) -> String {
        self.inner.name.clone()
    }

    /// One-year probability of default.
    #[getter]
    fn probability(&self) -> f64 {
        self.inner.probability
    }

    /// Share of the uncollateralised exposure recovered on default.
    #[getter]
    fn recovery(&self) -> f64 {
        self.inner.recovery
    }

    /// Collateral held against this reinsurer, across all its layers.
    #[getter]
    fn collateral(&self) -> f64 {
        self.inner.collateral
    }

    /// Loading on the systematic factor; 0 is independent default.
    #[getter]
    fn correlation(&self) -> f64 {
        self.inner.correlation
    }

    fn __repr__(&self) -> String {
        let r = &self.inner;
        format!(
            "Reinsurer({:?}, probability={}, recovery={}, collateral={}, correlation={})",
            r.name, r.probability, r.recovery, r.collateral, r.correlation
        )
    }
}

/// A payout's patterns: every layer's, then the layers' own.
type Patterns = (Vec<f64>, Vec<(String, Vec<f64>)>);

/// How each layer's ceded loss from a year is paid out over settlement
/// periods, for :meth:`Panel.apply_payout` and
/// :meth:`Panel.by_reinsurer_payout` (``docs/design/reinsurer-default.md``,
/// decision (e)).
///
/// Period 1 is the year of the losses, and a pattern's ``k``-th share is
/// paid in period ``k``. A pattern is one or more finite, non-negative
/// shares that sum to 1 (to 1e-9). ``Payout(shares)`` gives every layer
/// the same pattern, and :meth:`with_layer` gives one layer its own; a
/// layer with no pattern of its own pays as ``shares`` does. Patterns of
/// different lengths are padded with zeros to the longest, whose length is
/// the number of periods. ``Payout([1.0])`` pays everything in period 1,
/// which is :meth:`Panel.apply`'s model.
///
/// Parameters
/// ----------
/// shares : sequence of float
///     Every layer's pattern, one share per settlement period.
///
/// Raises
/// ------
/// ValueError
///     For an empty pattern, a share that is negative or not finite, or
///     shares that do not sum to 1.
/// TypeError
///     For shares that are not a sequence of numbers.
///
/// Examples
/// --------
/// >>> from prospicio.reinsurance import Payout
/// >>> # Property pays in the year; the casualty layer over four years.
/// >>> payout = Payout([1.0]).with_layer("casualty", [0.1, 0.3, 0.4, 0.2])
/// >>> payout.periods
/// 4
/// >>> payout
/// Payout([1.0]).with_layer("casualty", [0.1, 0.3, 0.4, 0.2])
#[pyclass(name = "Payout", module = "prospicio.reinsurance", frozen)]
pub(crate) struct PyPayout {
    inner: Payout,
    /// The patterns as given, kept for the getters, `__repr__` and
    /// pickling, since `Payout` does not expose them.
    shares: Vec<f64>,
    layers: Vec<(String, Vec<f64>)>,
}

impl PyPayout {
    fn build(shares: Vec<f64>, layers: Vec<(String, Vec<f64>)>) -> PyResult<Self> {
        let mut inner = Payout::new(shares.clone()).map_err(to_py)?;
        for (layer, pattern) in &layers {
            inner = inner.layer(layer, pattern.clone()).map_err(to_py)?;
        }
        Ok(Self {
            inner,
            shares,
            layers,
        })
    }
}

#[pymethods]
impl PyPayout {
    #[new]
    fn new(shares: Vec<f64>) -> PyResult<Self> {
        Self::build(shares, Vec::new())
    }

    /// The payout with layer ``layer`` paid out by its own pattern.
    ///
    /// Whether ``layer`` is in the tower is checked when the payout is
    /// applied, since a payout is built before it meets a tower.
    ///
    /// Parameters
    /// ----------
    /// layer : str
    ///     A layer's name, not given a pattern before.
    /// shares : sequence of float
    ///     The layer's pattern, checked as the constructor's.
    ///
    /// Returns
    /// -------
    /// Payout
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     For an empty layer name, a layer given twice, or a pattern the
    ///     constructor refuses.
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.reinsurance import Payout
    /// >>> Payout([1.0]).with_layer("casualty", [0.5, 0.5]).layers
    /// {'casualty': [0.5, 0.5]}
    fn with_layer(&self, layer: &str, shares: Vec<f64>) -> PyResult<Self> {
        let inner = self
            .inner
            .clone()
            .layer(layer, shares.clone())
            .map_err(to_py)?;
        let mut layers = self.layers.clone();
        layers.push((layer.to_string(), shares));
        Ok(Self {
            inner,
            shares: self.shares.clone(),
            layers,
        })
    }

    /// Every layer's pattern, for a layer with no pattern of its own.
    #[getter]
    fn shares(&self) -> Vec<f64> {
        self.shares.clone()
    }

    /// The layers' own patterns, by layer name, in the order given.
    #[getter]
    fn layers<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        for (layer, pattern) in &self.layers {
            out.set_item(layer, pattern.clone())?;
        }
        Ok(out)
    }

    /// The number of settlement periods: the longest pattern's length.
    #[getter]
    fn periods(&self) -> usize {
        self.inner.periods()
    }

    /// The payout rebuilt from its patterns, for pickling.
    #[staticmethod]
    fn _from_patterns(shares: Vec<f64>, layers: Vec<(String, Vec<f64>)>) -> PyResult<Self> {
        Self::build(shares, layers)
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<(Bound<'py, PyAny>, Patterns)> {
        let rebuild = slf.get_type().getattr("_from_patterns")?;
        let me = slf.borrow();
        Ok((rebuild, (me.shares.clone(), me.layers.clone())))
    }

    fn __repr__(&self) -> String {
        let mut out = format!("Payout({:?})", self.shares);
        for (layer, pattern) in &self.layers {
            out.push_str(&format!(".with_layer({layer:?}, {pattern:?})"));
        }
        out
    }
}

/// A set-off's parts, for pickling: whether it is a counterparty set-off,
/// the kinds it counts, the unpaid premiums and the swing premiums paid.
type SetoffParts = (bool, Vec<String>, Vec<(String, f64)>, Vec<(String, f64)>);

/// `setoff` counting `kind`, one of the six kinds a set-off reads.
fn setoff_count(setoff: Setoff, kind: &str) -> PyResult<Setoff> {
    Ok(match kind {
        "reinstatement_premium" => setoff.reinstatement_premiums(),
        "swing_premium" => setoff.swing_premiums(),
        "ceding_commission" => setoff.ceding_commissions(),
        "brokerage" => setoff.brokerage(),
        "profit_commission" => setoff.profit_commissions(),
        "no_claims_bonus" => setoff.no_claims_bonuses(),
        other => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "a set-off counts reinstatement_premium, swing_premium, ceding_commission, \
                 brokerage, profit_commission or no_claims_bonus, not {other:?}"
            )));
        }
    })
}

/// What the cedant owes a reinsurer that defaults, set off against what
/// the reinsurer owes it, for :meth:`Panel.with_setoff`
/// (``docs/design/reinsurer-default.md``, decision (c)).
///
/// On layer ``l`` in a year the cedant owes the layer's reinsurers ``P_l =
/// (U_l + RP_l + (W_l - D_l)^+ - K_l)^+`` for the placed share, of which
/// reinsurer ``r`` is owed ``s_rl P_l``: ``U_l`` is the premium still
/// unpaid (:meth:`with_unpaid_premium`), ``RP_l`` the year's
/// ``("reinstatement_premium", l)`` (:meth:`with_reinstatement_premium`),
/// ``W_l`` the year's ``("swing_premium", l)``
/// (:meth:`with_swing_premium`) less ``D_l`` already paid
/// (:meth:`with_swing_paid`), and ``K_l`` the year's counted
/// ``("ceding_commission", l)``, ``("brokerage", l)``,
/// ``("profit_commission", l)`` and ``("no_claims_bonus", l)``. Each kind
/// is counted only when asked for; a component the result does not have
/// counts as 0. A set-off never raises a credit loss.
///
/// :meth:`per_layer` sets each layer's debt off against that layer's
/// recovery alone; :meth:`counterparty` sets all of a reinsurer's debts off
/// against all its recoveries. Build one with either, then add what it
/// counts; each method returns a new set-off.
///
/// Examples
/// --------
/// >>> from prospicio.reinsurance import Layer, Panel, Reinsurer, Setoff, Tower
/// >>> # A reinstatement at 100% of a premium of 4: a loss of 5 owes 2.
/// >>> layer = Layer("10x10", 10.0, 10.0, premium=4.0, reinstatement_rates=[1.0])
/// >>> years = Tower([layer]).apply_annual([15.0])
/// >>> panel = (Panel([Reinsurer("Re A", 1.0, 0.0)]).with_line("Re A", "10x10", 1.0)
/// ...          .with_setoff(Setoff.per_layer().with_reinstatement_premium()))
/// >>> list(panel.apply(years, seed=7).marginal(["credit_loss", "10x10"]).draws)
/// [3.0]
#[pyclass(name = "Setoff", module = "prospicio.reinsurance", frozen)]
pub(crate) struct PySetoff {
    pub(crate) inner: Setoff,
}

impl PySetoff {
    fn with(&self, f: impl FnOnce(Setoff) -> Setoff) -> Self {
        Self {
            inner: f(self.inner.clone()),
        }
    }
}

#[pymethods]
impl PySetoff {
    /// Each layer's debts set off against that layer's recoveries alone,
    /// counting nothing yet.
    ///
    /// Returns
    /// -------
    /// Setoff
    #[staticmethod]
    fn per_layer() -> Self {
        Self {
            inner: Setoff::per_layer(),
        }
    }

    /// A reinsurer's debts on all its layers set off against all its
    /// recoveries, counting nothing yet.
    ///
    /// Returns
    /// -------
    /// Setoff
    #[staticmethod]
    fn counterparty() -> Self {
        Self {
            inner: Setoff::counterparty(),
        }
    }

    /// The set-off counting each layer's ``("reinstatement_premium", l)``.
    ///
    /// Returns
    /// -------
    /// Setoff
    fn with_reinstatement_premium(&self) -> Self {
        self.with(Setoff::reinstatement_premiums)
    }

    /// The set-off counting each layer's ``("swing_premium", l)``, less
    /// what :meth:`with_swing_paid` says is paid.
    ///
    /// Returns
    /// -------
    /// Setoff
    fn with_swing_premium(&self) -> Self {
        self.with(Setoff::swing_premiums)
    }

    /// The set-off deducting each layer's ``("ceding_commission", l)``.
    ///
    /// Returns
    /// -------
    /// Setoff
    fn with_ceding_commissions(&self) -> Self {
        self.with(Setoff::ceding_commissions)
    }

    /// The set-off deducting each layer's ``("brokerage", l)``.
    ///
    /// Returns
    /// -------
    /// Setoff
    fn with_brokerage(&self) -> Self {
        self.with(Setoff::brokerage)
    }

    /// The set-off deducting each layer's ``("profit_commission", l)``.
    ///
    /// Returns
    /// -------
    /// Setoff
    fn with_profit_commissions(&self) -> Self {
        self.with(Setoff::profit_commissions)
    }

    /// The set-off deducting each layer's ``("no_claims_bonus", l)``.
    ///
    /// Returns
    /// -------
    /// Setoff
    fn with_no_claims_bonuses(&self) -> Self {
        self.with(Setoff::no_claims_bonuses)
    }

    /// The set-off with layer ``layer``'s premium, for its placed share,
    /// that the cedant has not paid when a reinsurer defaults. Over a term
    /// it is owed in every year.
    ///
    /// Parameters
    /// ----------
    /// layer : str
    ///     A layer's name; whether it is in the tower is checked when the
    ///     panel is applied.
    /// amount : float
    ///     Finite and non-negative.
    ///
    /// Returns
    /// -------
    /// Setoff
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     For an empty layer name, an amount that is negative or not
    ///     finite, or a layer given twice.
    #[pyo3(signature = (layer, amount: "float"))]
    fn with_unpaid_premium(
        &self,
        layer: &str,
        #[pyo3(from_py_with = real)] amount: f64,
    ) -> PyResult<Self> {
        let inner = self
            .inner
            .clone()
            .unpaid_premium(layer, amount)
            .map_err(to_py)?;
        Ok(Self { inner })
    }

    /// The set-off with swing-rated layer ``layer``'s premium already paid
    /// (a deposit), set against its ``("swing_premium", l)`` when
    /// :meth:`with_swing_premium` counts it.
    ///
    /// Parameters
    /// ----------
    /// layer : str
    /// amount : float
    ///     Finite and non-negative.
    ///
    /// Returns
    /// -------
    /// Setoff
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     As :meth:`with_unpaid_premium` does.
    #[pyo3(signature = (layer, amount: "float"))]
    fn with_swing_paid(
        &self,
        layer: &str,
        #[pyo3(from_py_with = real)] amount: f64,
    ) -> PyResult<Self> {
        let inner = self
            .inner
            .clone()
            .swing_paid(layer, amount)
            .map_err(to_py)?;
        Ok(Self { inner })
    }

    /// ``"per_layer"`` or ``"counterparty"``.
    #[getter]
    fn scope(&self) -> &'static str {
        if self.inner.is_counterparty() {
            "counterparty"
        } else {
            "per_layer"
        }
    }

    /// The kinds counted, in the fixed order ``reinstatement_premium``,
    /// ``swing_premium``, ``ceding_commission``, ``brokerage``,
    /// ``profit_commission``, ``no_claims_bonus``.
    #[getter]
    fn counts(&self) -> Vec<&'static str> {
        self.inner.counted_kinds()
    }

    /// The unpaid premiums, by layer, in the order given.
    #[getter]
    fn unpaid_premiums<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        for (layer, amount) in self.inner.unpaid_premiums() {
            out.set_item(layer, amount)?;
        }
        Ok(out)
    }

    /// The swing premiums already paid, by layer, in the order given.
    #[getter]
    fn swing_paid<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        for (layer, amount) in self.inner.paid_swing_premiums() {
            out.set_item(layer, amount)?;
        }
        Ok(out)
    }

    /// The set-off rebuilt from its parts, for pickling.
    #[staticmethod]
    fn _from_parts(
        counterparty: bool,
        counts: Vec<String>,
        unpaid: Vec<(String, f64)>,
        swing_paid: Vec<(String, f64)>,
    ) -> PyResult<Self> {
        let mut inner = if counterparty {
            Setoff::counterparty()
        } else {
            Setoff::per_layer()
        };
        for kind in &counts {
            inner = setoff_count(inner, kind)?;
        }
        for (layer, amount) in &unpaid {
            inner = inner.unpaid_premium(layer, *amount).map_err(to_py)?;
        }
        for (layer, amount) in &swing_paid {
            inner = inner.swing_paid(layer, *amount).map_err(to_py)?;
        }
        Ok(Self { inner })
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<(Bound<'py, PyAny>, SetoffParts)> {
        let rebuild = slf.get_type().getattr("_from_parts")?;
        let s = &slf.get().inner;
        Ok((
            rebuild,
            (
                s.is_counterparty(),
                s.counted_kinds().iter().map(|k| k.to_string()).collect(),
                s.unpaid_premiums().to_vec(),
                s.paid_swing_premiums().to_vec(),
            ),
        ))
    }

    /// Whether ``other`` is a set-off with the same scope, counts and
    /// amounts.
    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .extract::<PyRef<'_, PySetoff>>()
            .is_ok_and(|o| o.inner == self.inner)
    }

    fn __repr__(&self) -> String {
        let s = &self.inner;
        let mut out = format!("Setoff.{}()", self.scope());
        for kind in s.counted_kinds() {
            out.push_str(match kind {
                "reinstatement_premium" => ".with_reinstatement_premium()",
                "swing_premium" => ".with_swing_premium()",
                "ceding_commission" => ".with_ceding_commissions()",
                "brokerage" => ".with_brokerage()",
                "profit_commission" => ".with_profit_commissions()",
                _ => ".with_no_claims_bonuses()",
            });
        }
        for (layer, amount) in s.unpaid_premiums() {
            out.push_str(&format!(".with_unpaid_premium({layer:?}, {amount:?})"));
        }
        for (layer, amount) in s.paid_swing_premiums() {
            out.push_str(&format!(".with_swing_paid({layer:?}, {amount:?})"));
        }
        out
    }
}

/// The systematic factor behind a panel's defaults, for
/// :meth:`Panel.with_factor` (``docs/design/reinsurer-default.md``,
/// decisions (g) and (n)).
///
/// - :meth:`gaussian`: Vasicek's one-factor Gaussian model, without tail
///   dependence, the default.
/// - :meth:`student_t`: the same model with the factor and the
///   reinsurers' own terms divided by one chi-square mixing variable a
///   year, a Student t copula with ``df`` degrees of freedom between the
///   year's rank and each reinsurer with a correlation above 0. A small
///   ``df`` (3 to 10) gives strong tail dependence.
/// - :meth:`clayton`: a Clayton copula with parameter ``theta`` between the
///   year's rank and every reinsurer, so that defaults cluster in the worst
///   years (upper tail dependence ``2**(-1/theta)``); the reinsurers'
///   correlations are not used.
///
/// Examples
/// --------
/// >>> from prospicio.reinsurance import DefaultFactor
/// >>> t = DefaultFactor.student_t(4.0)
/// >>> t.kind, t.df, t.theta
/// ('student_t', 4.0, None)
/// >>> DefaultFactor.gaussian() == DefaultFactor.gaussian()
/// True
#[pyclass(name = "DefaultFactor", module = "prospicio.reinsurance", frozen)]
pub(crate) struct PyDefaultFactor {
    pub(crate) inner: DefaultFactor,
}

#[pymethods]
impl PyDefaultFactor {
    /// Vasicek's one-factor Gaussian model, which a panel uses unless given
    /// another factor.
    ///
    /// Returns
    /// -------
    /// DefaultFactor
    #[staticmethod]
    fn gaussian() -> Self {
        Self {
            inner: DefaultFactor::Gaussian,
        }
    }

    /// A Student t factor with ``df`` degrees of freedom.
    ///
    /// Parameters
    /// ----------
    /// df : float
    ///     Finite and at least 0.25.
    ///
    /// Returns
    /// -------
    /// DefaultFactor
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     For ``df`` below 0.25 or not finite.
    #[staticmethod]
    #[pyo3(signature = (df: "float"))]
    fn student_t(#[pyo3(from_py_with = real)] df: f64) -> PyResult<Self> {
        let inner = DefaultFactor::student_t(df).map_err(to_py)?;
        Ok(Self { inner })
    }

    /// A Clayton factor with parameter ``theta`` across the whole panel.
    ///
    /// Parameters
    /// ----------
    /// theta : float
    ///     Finite and at least the smallest positive normal float
    ///     (about 2.2e-308).
    ///
    /// Returns
    /// -------
    /// DefaultFactor
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     For ``theta`` out of range.
    #[staticmethod]
    #[pyo3(signature = (theta: "float"))]
    fn clayton(#[pyo3(from_py_with = real)] theta: f64) -> PyResult<Self> {
        let inner = DefaultFactor::clayton(theta).map_err(to_py)?;
        Ok(Self { inner })
    }

    /// ``"gaussian"``, ``"student_t"`` or ``"clayton"``.
    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            DefaultFactor::StudentT { .. } => "student_t",
            DefaultFactor::Clayton { .. } => "clayton",
            _ => "gaussian",
        }
    }

    /// The Student t factor's degrees of freedom, or ``None``.
    #[getter]
    fn df(&self) -> Option<f64> {
        match self.inner {
            DefaultFactor::StudentT { df, .. } => Some(df),
            _ => None,
        }
    }

    /// The Clayton factor's parameter, or ``None``.
    #[getter]
    fn theta(&self) -> Option<f64> {
        match self.inner {
            DefaultFactor::Clayton { theta, .. } => Some(theta),
            _ => None,
        }
    }

    fn __reduce__<'py>(
        slf: &Bound<'py, Self>,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyTuple>)> {
        let me = slf.get();
        let (name, args) = match (me.df(), me.theta()) {
            (Some(df), _) => ("student_t", vec![df]),
            (_, Some(theta)) => ("clayton", vec![theta]),
            _ => ("gaussian", vec![]),
        };
        Ok((slf.get_type().getattr(name)?, PyTuple::new(slf.py(), args)?))
    }

    /// Whether ``other`` is the same factor with the same parameter.
    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .extract::<PyRef<'_, PyDefaultFactor>>()
            .is_ok_and(|o| o.inner == self.inner)
    }

    fn __repr__(&self) -> String {
        match (self.df(), self.theta()) {
            (Some(df), _) => format!("DefaultFactor.student_t({df:?})"),
            (_, Some(theta)) => format!("DefaultFactor.clayton({theta:?})"),
            _ => "DefaultFactor.gaussian()".to_string(),
        }
    }
}

/// The reinsurers on a tower and their signed lines, applied to a tower's
/// simulated years to draw which reinsurers default
/// (``docs/design/reinsurer-default.md``).
///
/// A line is a share of a layer's ceded loss (after the layer's
/// ``share``), and the lines of a layer the panel names must sum to 1 (to
/// 1e-9), checked when the panel is applied; a layer the panel does not
/// name carries no credit risk.
///
/// Reinsurer ``r``'s exposure in a year is ``E = sum over l of s_rl X_l``,
/// with ``X_l`` layer ``l``'s ceded loss and ``s_rl`` its line; if it
/// defaults, the cedant loses ``(1 - R_r) (E - C_r)^+``, with ``R_r`` its
/// recovery rate and ``C_r`` its collateral. Defaults follow Vasicek's
/// one-factor model: given the year's factor ``z``, reinsurer ``r``
/// defaults with probability ``Phi((Phi^-1(p_r) - sqrt(rho_r) z) / sqrt(1 -
/// rho_r))``, and ``z = -Phi^-1(U)``, where ``U`` is the year's rank by its
/// driver (the gross loss, or :meth:`with_driver`), ties broken at random,
/// so the worst years have the highest probability of default. Each year
/// draws from its own random stream, so the result has the same bits on
/// any number of threads.
///
/// Parameters
/// ----------
/// reinsurers : list of Reinsurer
///     At least one, with unique names.
///
/// Raises
/// ------
/// ValueError
///     For no reinsurers or two with the same name.
///
/// Examples
/// --------
/// >>> from prospicio.reinsurance import Layer, Panel, Reinsurer, Tower
/// >>> years = Tower([Layer("10x10", 10.0, 10.0)]).apply_annual([5.0, 15.0, 30.0])
/// >>> # Re A certainly defaults and pays back 40% of what it owes.
/// >>> panel = (Panel([Reinsurer("Re A", 1.0, 0.4), Reinsurer("Re B", 0.0, 0.4)])
/// ...          .with_line("Re A", "10x10", 0.5)
/// ...          .with_line("Re B", "10x10", 0.5))
/// >>> after = panel.apply(years, seed=7)
/// >>> list(after.marginal(["credit_loss", "10x10"]).draws)
/// [0.0, 1.5, 3.0]
/// >>> list(after.marginal(["net_after_default", "retained"]).draws)
/// [5.0, 11.5, 23.0]
#[pyclass(name = "Panel", module = "prospicio.reinsurance", frozen)]
pub(crate) struct PyPanel {
    pub(crate) inner: Panel,
}

#[pymethods]
impl PyPanel {
    #[new]
    fn new(reinsurers: Vec<PyRef<'_, PyReinsurer>>) -> PyResult<Self> {
        let inner =
            Panel::new(reinsurers.iter().map(|r| r.inner.clone()).collect()).map_err(to_py)?;
        Ok(Self { inner })
    }

    /// The panel with reinsurer ``reinsurer`` writing ``line`` of layer
    /// ``layer``'s ceded loss.
    ///
    /// Whether ``layer`` is in the tower, and whether its lines sum to 1,
    /// is checked when the panel is applied, since a panel is built before
    /// it meets a tower.
    ///
    /// Parameters
    /// ----------
    /// reinsurer : str
    ///     A reinsurer on the panel.
    /// layer : str
    ///     A layer's name.
    /// line : float
    ///     In ``(0, 1]``.
    ///
    /// Returns
    /// -------
    /// Panel
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     For a reinsurer not on the panel, an empty layer name, a line out
    ///     of range or a line given twice.
    fn with_line(&self, reinsurer: &str, layer: &str, line: f64) -> PyResult<Self> {
        let inner = self
            .inner
            .clone()
            .line(reinsurer, layer, line)
            .map_err(to_py)?;
        Ok(Self { inner })
    }

    /// The panel ranking the years by ``by_year`` instead of the gross
    /// loss (an industry loss, say).
    ///
    /// Parameters
    /// ----------
    /// by_year : list of float
    ///     One finite value per simulated year, in the order of the tower's
    ///     result (over a term, one per path-year, path-major); its length is
    ///     checked when the panel is applied.
    ///
    /// Returns
    /// -------
    /// Panel
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     For no values or a value that is not finite.
    fn with_driver(&self, by_year: Vec<f64>) -> PyResult<Self> {
        let inner = self.inner.clone().driver(by_year).map_err(to_py)?;
        Ok(Self { inner })
    }

    /// The panel with what the cedant owes a reinsurer that defaults set
    /// off against what the reinsurer owes it
    /// (``docs/design/reinsurer-default.md``, decision (c)).
    ///
    /// Every method that applies the panel sets off; without a set-off the
    /// exposure is the ceded loss alone. Whether the set-off's layers are in
    /// the tower is checked when the panel is applied. ``to_json`` saves it
    /// (format version 2, or 3 with a factor).
    ///
    /// Parameters
    /// ----------
    /// setoff : Setoff
    ///
    /// Returns
    /// -------
    /// Panel
    fn with_setoff(&self, setoff: PyRef<'_, PySetoff>) -> Self {
        Self {
            inner: self.inner.clone().setoff(setoff.inner.clone()),
        }
    }

    /// The panel's set-off, or ``None``.
    #[getter]
    fn setoff(&self) -> Option<PySetoff> {
        self.inner
            .setoff_model()
            .map(|s| PySetoff { inner: s.clone() })
    }

    /// The panel with ``factor`` as the systematic factor behind its
    /// defaults (``docs/design/reinsurer-default.md``, decisions (g) and
    /// (n)): ``DefaultFactor.gaussian()`` draws exactly as a panel without a
    /// factor. Every method that applies the panel uses it. ``to_json``
    /// saves a Student t or Clayton factor (format version 3).
    ///
    /// Parameters
    /// ----------
    /// factor : DefaultFactor
    ///
    /// Returns
    /// -------
    /// Panel
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     For a factor whose parameter is out of range.
    fn with_factor(&self, factor: PyRef<'_, PyDefaultFactor>) -> PyResult<Self> {
        let inner = self.inner.clone().factor(factor.inner).map_err(to_py)?;
        Ok(Self { inner })
    }

    /// The panel's systematic factor: ``DefaultFactor.gaussian()`` unless
    /// :meth:`with_factor` set another.
    #[getter]
    fn factor_model(&self) -> PyDefaultFactor {
        PyDefaultFactor {
            inner: self.inner.factor_model(),
        }
    }

    /// The panel as a versioned JSON document: its reinsurers in panel
    /// order, its lines in the order given and its driver if it has one,
    /// numbers bit for bit. ``Panel.from_json`` reads it back to an equal
    /// panel, through the same checks as ``Panel``, ``Panel.with_line`` and
    /// ``Panel.with_driver``; panels also pickle this way. To keep a panel
    /// with its tower, use ``Tower.to_json_with_panel``.
    ///
    /// Returns
    /// -------
    /// str
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.reinsurance import Panel, Reinsurer
    /// >>> panel = Panel([Reinsurer("Re A", 0.02, 0.4, correlation=0.2)]).with_line("Re A", "5x5", 1.0)
    /// >>> Panel.from_json(panel.to_json()).to_json() == panel.to_json()
    /// True
    fn to_json(&self) -> String {
        self.inner.to_json()
    }

    /// Reads a document written by ``Panel.to_json``.
    ///
    /// Parameters
    /// ----------
    /// text : str
    ///
    /// Returns
    /// -------
    /// Panel
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     On malformed JSON, another format, a newer format version, or a
    ///     panel that ``Panel``, ``Panel.with_line`` or ``Panel.with_driver``
    ///     refuses.
    #[staticmethod]
    fn from_json(text: &str) -> PyResult<Self> {
        let inner = Panel::from_json(text).map_err(to_py)?;
        Ok(Self { inner })
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<(Bound<'py, PyAny>, (String,))> {
        let from_json = slf.get_type().getattr("from_json")?;
        Ok((from_json, (slf.borrow().inner.to_json(),)))
    }

    /// The panel's reinsurers, in panel order (the order they draw in).
    #[getter]
    fn reinsurers(&self) -> Vec<PyReinsurer> {
        self.inner
            .reinsurers()
            .iter()
            .map(|r| PyReinsurer { inner: r.clone() })
            .collect()
    }

    /// A tower's one-year result after reinsurer default.
    ///
    /// The result has the input's components, copied bit for bit, then
    /// ``("credit_loss", l)`` for every layer ``l`` of the input, in the
    /// input's order (zero on a layer the panel does not name), then
    /// ``("recovered", l)``, the layer's ceded loss less its credit loss,
    /// and ``("net_after_default", "retained")``, the net loss plus the
    /// year's credit loss. A reinsurer's credit loss is split over its
    /// layers in proportion to its exposure on each. On a labelled result
    /// the exposures sum each layer's ceded loss over the label
    /// combinations, and the new components get ``""`` in every label
    /// dimension.
    ///
    /// Parameters
    /// ----------
    /// result : PredictiveDistribution
    ///     A tower's one-year result (``Tower.apply``, ``apply_aggregate``
    ///     or ``apply_annual``).
    /// seed : int, default 0
    ///     The default draws' seed; their streams are apart from the
    ///     events' even with the events' seed.
    ///
    /// Returns
    /// -------
    /// PredictiveDistribution
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     For a result that is no tower's one-year result or one a panel
    ///     was already applied to, a line on a layer the result does not
    ///     have, a named layer whose lines do not sum to 1, or a driver of
    ///     the wrong length.
    /// OverflowError
    ///     For a negative seed or a seed of ``2**64`` or more.
    #[pyo3(signature = (result, seed = 0))]
    fn apply(
        &self,
        py: Python<'_>,
        result: PyRef<'_, PyPredictiveDistribution>,
        seed: u64,
    ) -> PyResult<PyPredictiveDistribution> {
        let (panel, pd) = (&self.inner, &result.inner);
        let inner = py.detach(|| panel.apply(pd, seed)).map_err(to_py)?;
        Ok(PyPredictiveDistribution { inner })
    }

    /// Each reinsurer's credit loss, exposure and default in each year,
    /// from the same draws as :meth:`apply` with the same ``seed``.
    ///
    /// Parameters
    /// ----------
    /// result : PredictiveDistribution
    ///     A tower's one-year result.
    /// seed : int, default 0
    ///
    /// Returns
    /// -------
    /// PredictiveDistribution
    ///     Dimensions ``["kind", "reinsurer"]``: ``("credit_loss", r)`` for
    ///     every reinsurer ``r`` in panel order, then ``("exposure", r)``,
    ///     its exposure after collateral ``(E - C)^+``, then ``("default",
    ///     r)``, 1 in a year it defaults and 0 otherwise.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     As :meth:`apply` does.
    /// OverflowError
    ///     For a negative seed or a seed of ``2**64`` or more.
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.reinsurance import Layer, Panel, Reinsurer, Tower
    /// >>> years = Tower([Layer("10x10", 10.0, 10.0)]).apply_annual([5.0, 15.0, 30.0])
    /// >>> panel = Panel([Reinsurer("Re A", 1.0, 0.4, collateral=2.0)]).with_line("Re A", "10x10", 1.0)
    /// >>> by = panel.by_reinsurer(years)
    /// >>> list(by.marginal(["exposure", "Re A"]).draws)
    /// [0.0, 3.0, 8.0]
    /// >>> [round(x, 12) for x in by.marginal(["credit_loss", "Re A"]).draws]
    /// [0.0, 1.8, 4.8]
    #[pyo3(signature = (result, seed = 0))]
    fn by_reinsurer(
        &self,
        py: Python<'_>,
        result: PyRef<'_, PyPredictiveDistribution>,
        seed: u64,
    ) -> PyResult<PyPredictiveDistribution> {
        let (panel, pd) = (&self.inner, &result.inner);
        let inner = py.detach(|| panel.by_reinsurer(pd, seed)).map_err(to_py)?;
        Ok(PyPredictiveDistribution { inner })
    }

    /// A term's paths after reinsurer default.
    ///
    /// Each row is a path of ``n_years`` years, and a default is final: a
    /// reinsurer that defaults in year ``t`` of a path is in default in
    /// every later year of it. The collateral is held once per reinsurer
    /// and path and is used up: in each year in default the collateral
    /// still held is set against that year's exposure, and what it covered
    /// is gone for the later years. Each path-year's factor comes from its
    /// driver ranked among all path-years (the gross loss, or a driver given
    /// path-major: year ``t`` of path ``j`` at ``j * n_years + t``, from 0).
    /// Path ``j`` draws from its own stream, its years in order, so a term
    /// of one year draws as :meth:`apply` does on that year. With a
    /// constant probability ``p`` and independent default (correlation 0),
    /// a reinsurer is in default by year ``t`` with probability
    /// ``1 - (1 - p)**t``. With a correlation above 0 this holds only when
    /// the years' drivers are independent and identically distributed: the
    /// ranks are taken over all path-years together, so a driver that
    /// trends from year to year moves defaults between years.
    ///
    /// The result has the input's components, copied bit for bit, then for
    /// each year in turn the components :meth:`apply` adds, with the year
    /// (from 1) as the last key.
    ///
    /// Parameters
    /// ----------
    /// result : PredictiveDistribution
    ///     A term's paths (``Tower.apply_term``, ``apply_aggregate_term`` or
    ///     ``apply_timeline``).
    /// n_years : int
    ///     The term's years; the result's years must be exactly ``1`` to
    ///     ``n_years``.
    /// seed : int, default 0
    ///     The default draws' seed.
    ///
    /// Returns
    /// -------
    /// PredictiveDistribution
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     As :meth:`apply` does, and for a result that is no term's paths
    ///     of ``n_years`` years, or a driver without one value per
    ///     path-year.
    /// OverflowError
    ///     For a negative ``n_years`` or seed, or a seed of ``2**64`` or
    ///     more.
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.aggregate import EventSet
    /// >>> from prospicio.reinsurance import Layer, Panel, Reinsurer, Tower
    /// >>> # One path of two years, ceding 5 and then 10.
    /// >>> years = [EventSet.from_years([[15.0]]), EventSet.from_years([[25.0]])]
    /// >>> term = Tower([Layer("10x10", 10.0, 10.0)]).apply_term(years)
    /// >>> # Re A certainly defaults, recovers nothing and has collateral of 8:
    /// >>> # year 1 uses 5 of it, year 2 the 3 left.
    /// >>> panel = Panel([Reinsurer("Re A", 1.0, 0.0, collateral=8.0)]).with_line("Re A", "10x10", 1.0)
    /// >>> after = panel.apply_term(term, 2)
    /// >>> [list(after.marginal(["credit_loss", "10x10", t]).draws) for t in (1, 2)]
    /// [[0.0], [7.0]]
    #[pyo3(signature = (result, n_years, seed = 0))]
    fn apply_term(
        &self,
        py: Python<'_>,
        result: PyRef<'_, PyPredictiveDistribution>,
        n_years: usize,
        seed: u64,
    ) -> PyResult<PyPredictiveDistribution> {
        let (panel, pd) = (&self.inner, &result.inner);
        let inner = py
            .detach(|| panel.apply_term(pd, n_years, seed))
            .map_err(to_py)?;
        Ok(PyPredictiveDistribution { inner })
    }

    /// Each reinsurer's credit loss, exposure and default in each year of
    /// a term's paths, from the same draws as :meth:`apply_term` with the
    /// same ``seed``.
    ///
    /// Parameters
    /// ----------
    /// result : PredictiveDistribution
    ///     A term's paths.
    /// n_years : int
    /// seed : int, default 0
    ///
    /// Returns
    /// -------
    /// PredictiveDistribution
    ///     Dimensions ``["kind", "reinsurer", "year"]``: the components of
    ///     :meth:`by_reinsurer` for each year in turn, with the year (from
    ///     1) as the last key. ``("exposure", r, t)`` is the exposure after
    ///     the collateral still held at the start of year ``t``, and
    ///     ``("default", r, t)`` is 1 in every year from the one the
    ///     reinsurer defaults in.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     As :meth:`apply_term` does.
    /// OverflowError
    ///     For a negative ``n_years`` or seed, or a seed of ``2**64`` or
    ///     more.
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.aggregate import EventSet
    /// >>> from prospicio.reinsurance import Layer, Panel, Reinsurer, Tower
    /// >>> years = [EventSet.from_years([[15.0]]), EventSet.from_years([[25.0]])]
    /// >>> term = Tower([Layer("10x10", 10.0, 10.0)]).apply_term(years)
    /// >>> panel = Panel([Reinsurer("Re A", 1.0, 0.0, collateral=8.0)]).with_line("Re A", "10x10", 1.0)
    /// >>> by = panel.by_reinsurer_term(term, 2)
    /// >>> [list(by.marginal(["exposure", "Re A", t]).draws) for t in (1, 2)]
    /// [[0.0], [7.0]]
    #[pyo3(signature = (result, n_years, seed = 0))]
    fn by_reinsurer_term(
        &self,
        py: Python<'_>,
        result: PyRef<'_, PyPredictiveDistribution>,
        n_years: usize,
        seed: u64,
    ) -> PyResult<PyPredictiveDistribution> {
        let (panel, pd) = (&self.inner, &result.inner);
        let inner = py
            .detach(|| panel.by_reinsurer_term(pd, n_years, seed))
            .map_err(to_py)?;
        Ok(PyPredictiveDistribution { inner })
    }

    /// A tower's one-year result after reinsurer default part way through
    /// a long payout (``docs/design/reinsurer-default.md``, decision (e)).
    ///
    /// Each layer's ceded loss from the year is paid over the settlement
    /// periods of ``payout``, and a reinsurer can default in any of them,
    /// failing on what it has not yet paid. Period 1 is the year of the
    /// losses and draws exactly as :meth:`apply` does, from the year's
    /// rank. Each later period draws its own systematic factor, an
    /// unconditional draw from the year's stream that is independent of the
    /// year's loss (standard normal under the default Gaussian factor), then
    /// one uniform per reinsurer. So each reinsurer keeps its one-year
    /// probability of default in each period it survives to, and defaults
    /// by period ``K`` with probability ``1 - (1 - p)**K``; the wrong-way
    /// risk is in period 1 alone.
    ///
    /// A reinsurer pays its shares in full in each period before it
    /// defaults. Defaulting in period ``k``, it owes what is unpaid on all
    /// its layers, ``E_k = sum over l of s_rl X_l T_lk``, with ``T_lk`` the
    /// share of layer ``l``'s pattern from period ``k`` on (``T_l1 = 1``).
    /// Its collateral, untouched until then, covers part of it, and the
    /// credit loss is ``(1 - R) (E_k - C)^+``, split over its layers in
    /// proportion to ``s_rl X_l T_lk`` and capped at each layer's ceded
    /// loss. A reinsurer defaults at most once.
    ///
    /// Parameters
    /// ----------
    /// result : PredictiveDistribution
    ///     A tower's one-year result (``Tower.apply``, ``apply_aggregate``
    ///     or ``apply_annual``); a term's paths are refused.
    /// payout : Payout
    ///     The layers' settlement patterns.
    /// seed : int, default 0
    ///     The default draws' seed, as :meth:`apply`'s.
    ///
    /// Returns
    /// -------
    /// PredictiveDistribution
    ///     :meth:`apply`'s components, with the credit loss over all
    ///     periods (``"recovered"`` is the ceded loss less it). With one
    ///     period (every pattern ``[1.0]``) it is :meth:`apply`'s result
    ///     with the same ``seed``, bit for bit.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     As :meth:`apply` does (a term's paths included), and for a
    ///     pattern on a layer the result does not have.
    /// OverflowError
    ///     For a negative seed or a seed of ``2**64`` or more.
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.reinsurance import Layer, Panel, Payout, Reinsurer, Tower
    /// >>> years = Tower([Layer("10x10", 10.0, 10.0)]).apply_annual([15.0, 30.0])
    /// >>> # Re A certainly defaults, in period 1, before paying anything.
    /// >>> panel = Panel([Reinsurer("Re A", 1.0, 0.0)]).with_line("Re A", "10x10", 1.0)
    /// >>> after = panel.apply_payout(years, Payout([0.25, 0.75]), seed=7)
    /// >>> list(after.marginal(["credit_loss", "10x10"]).draws)
    /// [5.0, 10.0]
    #[pyo3(signature = (result, payout, seed = 0))]
    fn apply_payout(
        &self,
        py: Python<'_>,
        result: PyRef<'_, PyPredictiveDistribution>,
        payout: PyRef<'_, PyPayout>,
        seed: u64,
    ) -> PyResult<PyPredictiveDistribution> {
        let (panel, pd, payout) = (&self.inner, &result.inner, &payout.inner);
        let inner = py
            .detach(|| panel.apply_payout(pd, payout, seed))
            .map_err(to_py)?;
        Ok(PyPredictiveDistribution { inner })
    }

    /// Each reinsurer's credit loss, exposure and default over a long
    /// payout, from the same draws as :meth:`apply_payout` with the same
    /// ``seed``.
    ///
    /// Period 1 draws as :meth:`by_reinsurer` does, so this result's
    /// ``default`` less :meth:`by_reinsurer`'s with the same ``seed`` is
    /// the defaults in the later periods.
    ///
    /// Parameters
    /// ----------
    /// result : PredictiveDistribution
    ///     A tower's one-year result.
    /// payout : Payout
    ///     The layers' settlement patterns.
    /// seed : int, default 0
    ///
    /// Returns
    /// -------
    /// PredictiveDistribution
    ///     Dimensions ``["kind", "reinsurer"]``: ``("credit_loss", r)``,
    ///     the reinsurer's credit loss over all periods, ``("exposure",
    ///     r)``, what it owes after collateral, ``(E_k - C)^+`` in the
    ///     period ``k`` it defaults and ``(E_1 - C)^+`` if it never does,
    ///     and ``("default", r)``, 1 when it defaults in any period and 0
    ///     otherwise. With one period it is :meth:`by_reinsurer`'s result,
    ///     bit for bit.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     As :meth:`apply_payout` does.
    /// OverflowError
    ///     For a negative seed or a seed of ``2**64`` or more.
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.reinsurance import Layer, Panel, Payout, Reinsurer, Tower
    /// >>> years = Tower([Layer("10x10", 10.0, 10.0)]).apply_annual([15.0, 30.0])
    /// >>> panel = Panel([Reinsurer("Re A", 1.0, 0.0)]).with_line("Re A", "10x10", 1.0)
    /// >>> by = panel.by_reinsurer_payout(years, Payout([0.25, 0.75]))
    /// >>> list(by.marginal(["default", "Re A"]).draws)
    /// [1.0, 1.0]
    #[pyo3(signature = (result, payout, seed = 0))]
    fn by_reinsurer_payout(
        &self,
        py: Python<'_>,
        result: PyRef<'_, PyPredictiveDistribution>,
        payout: PyRef<'_, PyPayout>,
        seed: u64,
    ) -> PyResult<PyPredictiveDistribution> {
        let (panel, pd, payout) = (&self.inner, &result.inner, &payout.inner);
        let inner = py
            .detach(|| panel.by_reinsurer_payout(pd, payout, seed))
            .map_err(to_py)?;
        Ok(PyPredictiveDistribution { inner })
    }

    fn __repr__(&self) -> String {
        let names: Vec<&str> = self
            .inner
            .reinsurers()
            .iter()
            .map(|r| r.name.as_str())
            .collect();
        format!("Panel({names:?})")
    }
}

/// The Python and NumPy types that the structural panel's conversions
/// check against, looked up once per argument.
struct NumberTypes<'py> {
    generic: Bound<'py, PyAny>,
    masked: Bound<'py, PyAny>,
    sequence: Bound<'py, PyAny>,
    /// `collections.abc`'s `Mapping`, `Set` and `Iterator`, which an
    /// ordered sequence must not also be.
    unordered: [Bound<'py, PyAny>; 3],
    array: Bound<'py, PyAny>,
}

impl<'py> NumberTypes<'py> {
    fn get(py: Python<'py>) -> PyResult<Self> {
        let np = py.import("numpy")?;
        let abc = py.import("collections.abc")?;
        Ok(Self {
            generic: np.getattr("generic")?,
            masked: np.getattr("ma")?.getattr("MaskedArray")?,
            sequence: abc.getattr("Sequence")?,
            unordered: [
                abc.getattr("Mapping")?,
                abc.getattr("Set")?,
                abc.getattr("Iterator")?,
            ],
            array: py.import("array")?.getattr("array")?,
        })
    }

    /// Whether `obj` is a NumPy scalar whose dtype kind is one of `kinds`.
    fn numpy_kind(&self, obj: &Bound<'py, PyAny>, kinds: &str) -> PyResult<bool> {
        if !obj.is_instance(&self.generic)? {
            return Ok(false);
        }
        let kind: String = obj.getattr("dtype")?.getattr("kind")?.extract()?;
        Ok(kinds.contains(kind.as_str()))
    }

    /// Whether `obj` is a real number as the structural panel takes one: an
    /// `int` that is not a `bool`, a `float`, or a NumPy scalar of integer
    /// or floating dtype (kind `i`, `u` or `f`). A NumPy `bool_`, a
    /// `timedelta64` (which NumPy counts as an integer), a complex number,
    /// a 0-d or masked array (`np.ma.masked` included), text and bytes are
    /// not, though `float()` would read most of them.
    fn is_real(&self, obj: &Bound<'py, PyAny>) -> PyResult<bool> {
        if obj.is_instance_of::<PyBool>() {
            return Ok(false);
        }
        if obj.is_instance_of::<PyInt>() || obj.is_instance_of::<PyFloat>() {
            return Ok(true);
        }
        self.numpy_kind(obj, "iuf")
    }

    /// Whether `obj` is a whole number: an `int` that is not a `bool`, or a
    /// NumPy scalar of integer dtype (kind `i` or `u`).
    fn is_whole(&self, obj: &Bound<'py, PyAny>) -> PyResult<bool> {
        if obj.is_instance_of::<PyBool>() {
            return Ok(false);
        }
        if obj.is_instance_of::<PyInt>() {
            return Ok(true);
        }
        self.numpy_kind(obj, "iu")
    }

    /// Whether `obj` is an ordered sequence that can be read more than
    /// once: a `collections.abc.Sequence` (a list, a tuple, a `range`, a
    /// `collections.deque`, a `collections.UserList`) or an `array.array`,
    /// which Python 3.9 does not register as a `Sequence`; but not text or
    /// a byte buffer, which are sequences of characters or bytes, and not a
    /// mapping, a set or an iterator, whatever else it claims to be: the
    /// forbidden protocols take precedence, so a class that is both a
    /// `dict` and a `Sequence` is not read by its keys, and one that is its
    /// own iterator is not used up.
    /// Whether `obj` is a mapping, a set or an iterator: read in iteration
    /// order it would give a mapping's keys, a set's arbitrary order or
    /// what is left of an iterator, so the structural panel refuses it
    /// whatever else it is, a `Sequence` or a NumPy array included.
    fn is_unordered(&self, obj: &Bound<'py, PyAny>) -> PyResult<bool> {
        for unordered in &self.unordered {
            if obj.is_instance(unordered)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn is_sequence(&self, obj: &Bound<'py, PyAny>) -> PyResult<bool> {
        if obj.is_instance_of::<PyString>()
            || obj.is_instance_of::<PyBytes>()
            || obj.is_instance_of::<PyByteArray>()
            || obj.is_instance_of::<PyMemoryView>()
        {
            return Ok(false);
        }
        if self.is_unordered(obj)? {
            return Ok(false);
        }
        Ok(obj.is_instance(&self.sequence)? || obj.is_instance(&self.array)?)
    }
}

fn type_name(obj: &Bound<'_, PyAny>) -> String {
    obj.get_type()
        .name()
        .map(|n| n.to_string())
        .unwrap_or_default()
}

/// A real number ([`NumberTypes::is_real`]), checked before it is
/// converted, so that an `int` too large for a float still raises
/// `OverflowError`.
fn real(obj: &Bound<'_, PyAny>) -> PyResult<f64> {
    if !NumberTypes::get(obj.py())?.is_real(obj)? {
        return Err(PyTypeError::new_err(format!(
            "expected an int or a float, not {}",
            type_name(obj)
        )));
    }
    obj.extract::<f64>()
}

/// Real numbers in order: neither a mapping, a set nor an iterator
/// ([`NumberTypes::is_unordered`], checked first), and then an ordered
/// sequence ([`NumberTypes::is_sequence`])
/// of real numbers ([`NumberTypes::is_real`]), or a 1-D NumPy array of
/// integer or floating dtype that is not a masked array. Anything else (a
/// mapping, a set, an iterator or generator, text, bytes, a masked array,
/// a boolean, complex or `timedelta64` array, a 2-D array) raises
/// `TypeError` before any element is read, so a one-shot iterator is not
/// used up and a masked array's hidden values are never read. A masked
/// array is refused even with no value masked: `np.asarray(x)` or
/// `x.filled(v)` says what to do with the mask.
fn reals(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    let types = NumberTypes::get(obj.py())?;
    if obj.is_instance(&types.masked)? {
        return Err(PyTypeError::new_err(
            "expected numbers, not a masked array: pass np.asarray(x) or x.filled(value)",
        ));
    }
    // One precedence rule for arrays and sequences alike: a mapping, a set
    // or an iterator is refused before anything is read, even when it is
    // also an ndarray or claims to be a `Sequence`.
    if types.is_unordered(obj)? {
        return Err(PyTypeError::new_err(format!(
            "expected an ordered sequence (a list, a tuple, a range) or a 1-D NumPy array of numbers, not {}, which is a mapping, a set or an iterator",
            type_name(obj)
        )));
    }
    if let Ok(array) = obj.cast::<PyUntypedArray>() {
        let dtype = array.dtype();
        if !matches!(dtype.kind(), b'i' | b'u' | b'f') || array.ndim() != 1 {
            return Err(PyTypeError::new_err(format!(
                "expected a 1-D array of integers or floats, not a {}-D array of {}",
                array.ndim(),
                dtype.str()?
            )));
        }
        let floats = obj.call_method1("astype", ("float64",))?;
        let floats: PyReadonlyArray1<'_, f64> = floats.extract()?;
        return Ok(floats.as_array().iter().copied().collect());
    }
    if !types.is_sequence(obj)? {
        return Err(PyTypeError::new_err(format!(
            "expected an ordered sequence (a list, a tuple, a range) or a 1-D NumPy array of numbers, not {}",
            type_name(obj)
        )));
    }
    let mut values = Vec::with_capacity(obj.len()?);
    for (i, item) in obj.try_iter()?.enumerate() {
        let item = item?;
        if !types.is_real(&item)? {
            return Err(PyTypeError::new_err(format!(
                "element {i}: expected an int or a float, not {}",
                type_name(&item)
            )));
        }
        values.push(item.extract::<f64>()?);
    }
    Ok(values)
}

/// A count of years ([`NumberTypes::is_whole`]): an `int` or a NumPy
/// integer, not a `bool`, a NumPy `bool_` or a `timedelta64`, checked
/// before it is converted, so that a negative count or one too large still
/// raises `OverflowError`.
fn count(obj: &Bound<'_, PyAny>) -> PyResult<usize> {
    if !NumberTypes::get(obj.py())?.is_whole(obj)? {
        return Err(PyTypeError::new_err(format!(
            "expected an int, not {}",
            type_name(obj)
        )));
    }
    obj.extract::<usize>()
}

/// A reinsurer that fails when its share of the industry's loss exceeds
/// its capital, for a :class:`StructuralPanel`
/// (``docs/design/reinsurer-default-structural.md``).
///
/// Reinsurer ``r`` owes ``I = market_share * L`` on the year's industry
/// loss ``L`` and defaults in that year exactly when ``I > capital``: no
/// random number is drawn. On default the cedant recovers ``recovery`` of
/// its uncollateralised exposure, or with ``pro_rata_estate=True`` the
/// estate's pro-rata share ``min(recovery * capital / I, 1)``, where
/// ``recovery`` is then one minus the bankruptcy haircut.
///
/// Parameters
/// ----------
/// name : str
///     Unique on a panel.
/// market_share : float
///     Its share of the industry's loss, in ``[0, 1]``.
/// capital : float
///     The capital that absorbs its industry loss: finite and
///     non-negative.
/// recovery : float
///     In ``[0, 1]``: the share recovered on default, or with
///     ``pro_rata_estate`` one minus the bankruptcy haircut.
/// collateral : float, default 0.0
///     Collateral held against this reinsurer, netted once across all its
///     layers (and over a term used up across its years in default):
///     finite and non-negative.
///
/// Each number is an ``int``, a ``float`` or a NumPy integer or float
/// scalar; a ``bool`` (or NumPy ``bool_``), a complex number, a NumPy
/// ``timedelta64``, a 0-d array, text and bytes raise ``TypeError`` rather
/// than being read as numbers.
/// pro_rata_estate : bool, default False
///     Whether the recovery is the estate's pro-rata share.
///
/// Raises
/// ------
/// ValueError
///     For an empty name, a share or recovery outside ``[0, 1]``, or
///     capital or collateral that is negative or not finite.
///
/// Examples
/// --------
/// >>> from prospicio.reinsurance import StructuralReinsurer
/// >>> r = StructuralReinsurer("Re A", 0.1, 50.0, 0.8, pro_rata_estate=True)
/// >>> r.market_share, r.capital, r.pro_rata_estate
/// (0.1, 50.0, True)
#[pyclass(name = "StructuralReinsurer", module = "prospicio.reinsurance", frozen)]
pub(crate) struct PyStructuralReinsurer {
    pub(crate) inner: StructuralReinsurer,
}

#[pymethods]
impl PyStructuralReinsurer {
    #[new]
    #[pyo3(signature = (name, market_share: "float", capital: "float", recovery: "float", collateral: "float" = 0.0, pro_rata_estate = false))]
    fn new(
        name: &str,
        #[pyo3(from_py_with = real)] market_share: f64,
        #[pyo3(from_py_with = real)] capital: f64,
        #[pyo3(from_py_with = real)] recovery: f64,
        #[pyo3(from_py_with = real)] collateral: f64,
        pro_rata_estate: bool,
    ) -> PyResult<Self> {
        let inner = StructuralReinsurer::new(name, market_share, capital, recovery)
            .and_then(|r| r.collateral(collateral))
            .map(|r| r.pro_rata_estate(pro_rata_estate))
            .map_err(to_py)?;
        Ok(Self { inner })
    }

    /// The reinsurer's name.
    #[getter]
    fn name(&self) -> String {
        self.inner.name.clone()
    }

    /// Its share of the industry's loss.
    #[getter]
    fn market_share(&self) -> f64 {
        self.inner.market_share
    }

    /// The capital that absorbs its industry loss.
    #[getter]
    fn capital(&self) -> f64 {
        self.inner.capital
    }

    /// The recovery on default, or one minus the haircut with a pro-rata
    /// estate.
    #[getter]
    fn recovery(&self) -> f64 {
        self.inner.recovery
    }

    /// Collateral held against this reinsurer, across all its layers.
    #[getter]
    fn collateral(&self) -> f64 {
        self.inner.collateral
    }

    /// Whether the recovery is the estate's pro-rata share.
    #[getter]
    fn pro_rata_estate(&self) -> bool {
        self.inner.pro_rata_estate
    }

    fn __repr__(&self) -> String {
        let r = &self.inner;
        format!(
            "StructuralReinsurer({:?}, market_share={}, capital={}, recovery={}, collateral={}, pro_rata_estate={})",
            r.name,
            r.market_share,
            r.capital,
            r.recovery,
            r.collateral,
            if r.pro_rata_estate { "True" } else { "False" }
        )
    }
}

/// Reinsurers that fail when their share of an industry loss exceeds
/// their capital, with their signed lines on a tower, applied to the
/// tower's simulated years with the industry's loss in each
/// (``docs/design/reinsurer-default-structural.md``).
///
/// The lines, collateral, exposure and credit loss by layer are those of a
/// :class:`Panel`: the lines of a layer the panel names must sum to 1 (to
/// 1e-9), checked when the panel is applied, the exposure is ``E = sum
/// over l of s_rl X_l``, and on default the cedant loses ``(1 - R) (E -
/// C)^+``. Only who defaults, and with what recovery, differs: reinsurer
/// ``r`` defaults in a year exactly when ``market_share * L > capital``.
/// Default needs no random numbers, so the methods take no seed.
///
/// Parameters
/// ----------
/// reinsurers : list of StructuralReinsurer
///     At least one, with unique names.
///
/// Raises
/// ------
/// ValueError
///     For no reinsurers or two with the same name.
///
/// Examples
/// --------
/// >>> from prospicio.reinsurance import Layer, StructuralPanel, StructuralReinsurer, Tower
/// >>> years = Tower([Layer("10 xs 10", 10.0, 10.0)]).apply_annual([5.0, 25.0, 25.0])
/// >>> panel = StructuralPanel([StructuralReinsurer("Re A", 0.1, 50.0, 0.25)]).with_line(
/// ...     "Re A", "10 xs 10", 1.0)
/// >>> # Re A fails in the third year only, where it owes 0.1 * 800 > 50.
/// >>> after = panel.apply(years, [100.0, 100.0, 800.0])
/// >>> list(after.marginal(["credit_loss", "10 xs 10"]).draws)
/// [0.0, 0.0, 7.5]
#[pyclass(name = "StructuralPanel", module = "prospicio.reinsurance", frozen)]
pub(crate) struct PyStructuralPanel {
    pub(crate) inner: StructuralPanel,
}

#[pymethods]
impl PyStructuralPanel {
    #[new]
    fn new(reinsurers: Vec<PyRef<'_, PyStructuralReinsurer>>) -> PyResult<Self> {
        let inner = StructuralPanel::new(reinsurers.iter().map(|r| r.inner.clone()).collect())
            .map_err(to_py)?;
        Ok(Self { inner })
    }

    /// The panel with reinsurer ``reinsurer`` writing ``line`` of layer
    /// ``layer``'s ceded loss.
    ///
    /// Whether ``layer`` is in the tower, and whether its lines sum to 1,
    /// is checked when the panel is applied.
    ///
    /// Parameters
    /// ----------
    /// reinsurer : str
    ///     A reinsurer on the panel.
    /// layer : str
    ///     A layer's name.
    /// line : float
    ///     In ``(0, 1]``: an ``int``, a ``float`` or a NumPy integer or
    ///     float scalar (a ``bool``, a complex number, a ``timedelta64``, a
    ///     0-d array and text raise ``TypeError``).
    ///
    /// Returns
    /// -------
    /// StructuralPanel
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     For a reinsurer not on the panel, an empty layer name, a line out
    ///     of range or a line given twice.
    #[pyo3(signature = (reinsurer, layer, line: "float"))]
    fn with_line(
        &self,
        reinsurer: &str,
        layer: &str,
        #[pyo3(from_py_with = real)] line: f64,
    ) -> PyResult<Self> {
        let inner = self
            .inner
            .clone()
            .line(reinsurer, layer, line)
            .map_err(to_py)?;
        Ok(Self { inner })
    }

    /// The panel's reinsurers, in the order given.
    #[getter]
    fn reinsurers(&self) -> Vec<PyStructuralReinsurer> {
        self.inner
            .reinsurers()
            .iter()
            .map(|r| PyStructuralReinsurer { inner: r.clone() })
            .collect()
    }

    /// A tower's one-year result after its reinsurers' defaults, given the
    /// industry's loss in each simulated year.
    ///
    /// The result has the input's components, copied bit for bit, then
    /// ``("credit_loss", l)`` and ``("recovered", l)`` for every layer
    /// ``l`` of the input and ``("net_after_default", "retained")``, as
    /// :meth:`Panel.apply` gives, with ``""`` in any label dimension. A
    /// reinsurer's credit loss is split over its layers in proportion to
    /// its exposure on each.
    ///
    /// Parameters
    /// ----------
    /// result : PredictiveDistribution
    ///     A tower's one-year result (``Tower.apply``, ``apply_aggregate``
    ///     or ``apply_annual``, labelled or not).
    /// industry_loss : sequence of float
    ///     The industry's loss in each simulated year, finite and
    ///     non-negative, one per year in the result's order: a list, a
    ///     tuple, a ``range``, a ``collections.deque``, a
    ///     ``collections.UserList`` or another ordered sequence, or an
    ///     ``array.array``, of ``int`` and ``float`` values (NumPy integer
    ///     and float scalars too), or a 1-D NumPy array of integers or
    ///     floats. Anything else (a dict, a set, an iterator or generator,
    ///     even one that also claims to be a ``Sequence``,
    ///     text, ``bytes``, a masked array even with nothing masked, a
    ///     boolean, complex or ``timedelta64`` array) and an element that is
    ///     not such a number (a ``bool``, a complex number, a
    ///     ``timedelta64``, a 0-d array, ``np.ma.masked``) raise
    ///     ``TypeError`` before anything is read, rather than being read as
    ///     numbers; pass a masked array as ``np.asarray(x)`` or
    ///     ``x.filled(value)``.
    ///
    /// Returns
    /// -------
    /// PredictiveDistribution
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     For a result that is no tower's one-year result (a term's paths
    ///     go to :meth:`apply_term`), an industry loss of the wrong length
    ///     or with a negative or non-finite value, a line on a layer the
    ///     result does not have, or a named layer whose lines do not sum
    ///     to 1.
    #[pyo3(signature = (result, industry_loss: "Sequence[float]"))]
    fn apply(
        &self,
        py: Python<'_>,
        result: PyRef<'_, PyPredictiveDistribution>,
        #[pyo3(from_py_with = reals)] industry_loss: Vec<f64>,
    ) -> PyResult<PyPredictiveDistribution> {
        let (panel, pd) = (&self.inner, &result.inner);
        let inner = py
            .detach(|| panel.apply(pd, &industry_loss))
            .map_err(to_py)?;
        Ok(PyPredictiveDistribution { inner })
    }

    /// Each reinsurer's credit loss, exposure and default in each year.
    ///
    /// Parameters
    /// ----------
    /// result : PredictiveDistribution
    ///     A tower's one-year result.
    /// industry_loss : sequence of float
    ///     As for :meth:`apply`.
    ///
    /// Returns
    /// -------
    /// PredictiveDistribution
    ///     Dimensions ``["kind", "reinsurer"]``: ``("credit_loss", r)`` for
    ///     every reinsurer ``r`` in panel order, then ``("exposure", r)``,
    ///     its exposure after collateral ``(E - C)^+``, then ``("default",
    ///     r)``, 1 in a year it defaults and 0 otherwise.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     As :meth:`apply` does.
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.reinsurance import Layer, StructuralPanel, StructuralReinsurer, Tower
    /// >>> years = Tower([Layer("10x10", 10.0, 10.0)]).apply_annual([15.0, 30.0])
    /// >>> panel = StructuralPanel([StructuralReinsurer("Re A", 0.1, 50.0, 0.4)]).with_line(
    /// ...     "Re A", "10x10", 1.0)
    /// >>> by = panel.by_reinsurer(years, [400.0, 600.0])
    /// >>> list(by.marginal(["default", "Re A"]).draws)
    /// [0.0, 1.0]
    #[pyo3(signature = (result, industry_loss: "Sequence[float]"))]
    fn by_reinsurer(
        &self,
        py: Python<'_>,
        result: PyRef<'_, PyPredictiveDistribution>,
        #[pyo3(from_py_with = reals)] industry_loss: Vec<f64>,
    ) -> PyResult<PyPredictiveDistribution> {
        let (panel, pd) = (&self.inner, &result.inner);
        let inner = py
            .detach(|| panel.by_reinsurer(pd, &industry_loss))
            .map_err(to_py)?;
        Ok(PyPredictiveDistribution { inner })
    }

    /// A term's paths (``Tower.apply_term``) after the reinsurers'
    /// defaults, given the industry's loss in each path-year.
    ///
    /// A reinsurer that fails in a year stays in default for the rest of
    /// the path, with the recovery of the year it failed in, and its
    /// collateral is used up across its years in default, as over
    /// :meth:`Panel.apply_term`. Each year's new components carry the
    /// year. A term of one year gives :meth:`apply`'s values.
    ///
    /// Parameters
    /// ----------
    /// result : PredictiveDistribution
    ///     A term's paths, with dims ``["kind", "layer", "year"]`` and
    ///     years 1 to ``n_years``.
    /// n_years : int
    ///     The term's years, at least 1: an ``int`` or a NumPy integer (a
    ///     ``bool`` and a ``timedelta64`` raise ``TypeError``).
    /// industry_loss : sequence of float
    ///     One value per path-year, path-major: year ``t`` (from 0) of path
    ///     ``j`` at ``j * n_years + t``, of the types :meth:`apply` takes.
    ///
    /// Returns
    /// -------
    /// PredictiveDistribution
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     For a one-year result, ``n_years`` of 0, years outside 1 to
    ///     ``n_years``, or an industry loss or lines :meth:`apply` refuses.
    /// OverflowError
    ///     For a negative ``n_years``.
    ///
    /// Examples
    /// --------
    /// >>> from prospicio.aggregate import EventSet
    /// >>> from prospicio.reinsurance import Layer, StructuralPanel, StructuralReinsurer, Tower
    /// >>> # One path of two years, ceding 5 and then 10.
    /// >>> years = [EventSet.from_years([[15.0]]), EventSet.from_years([[25.0]])]
    /// >>> term = Tower([Layer("10x10", 10.0, 10.0)]).apply_term(years)
    /// >>> # Re A fails in year 1 and stays in default, recovering nothing.
    /// >>> panel = StructuralPanel([StructuralReinsurer("Re A", 0.1, 50.0, 0.0)]).with_line(
    /// ...     "Re A", "10x10", 1.0)
    /// >>> after = panel.apply_term(term, 2, [600.0, 0.0])
    /// >>> [list(after.marginal(["credit_loss", "10x10", t]).draws) for t in (1, 2)]
    /// [[5.0], [10.0]]
    #[pyo3(signature = (result, n_years: "int", industry_loss: "Sequence[float]"))]
    fn apply_term(
        &self,
        py: Python<'_>,
        result: PyRef<'_, PyPredictiveDistribution>,
        #[pyo3(from_py_with = count)] n_years: usize,
        #[pyo3(from_py_with = reals)] industry_loss: Vec<f64>,
    ) -> PyResult<PyPredictiveDistribution> {
        let (panel, pd) = (&self.inner, &result.inner);
        let inner = py
            .detach(|| panel.apply_term(pd, n_years, &industry_loss))
            .map_err(to_py)?;
        Ok(PyPredictiveDistribution { inner })
    }

    /// Each reinsurer's credit loss, exposure and default in each year of
    /// a term's paths.
    ///
    /// Parameters
    /// ----------
    /// result : PredictiveDistribution
    ///     A term's paths.
    /// n_years : int
    /// industry_loss : sequence of float
    ///     As for :meth:`apply_term`.
    ///
    /// Returns
    /// -------
    /// PredictiveDistribution
    ///     Dimensions ``["kind", "reinsurer", "year"]``: the components of
    ///     :meth:`by_reinsurer` for each year in turn, with the year (from
    ///     1) as the last key; ``("default", r, t)`` is 1 in every year from
    ///     the one the reinsurer defaults in.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     As :meth:`apply_term` does.
    /// OverflowError
    ///     For a negative ``n_years``.
    #[pyo3(signature = (result, n_years: "int", industry_loss: "Sequence[float]"))]
    fn by_reinsurer_term(
        &self,
        py: Python<'_>,
        result: PyRef<'_, PyPredictiveDistribution>,
        #[pyo3(from_py_with = count)] n_years: usize,
        #[pyo3(from_py_with = reals)] industry_loss: Vec<f64>,
    ) -> PyResult<PyPredictiveDistribution> {
        let (panel, pd) = (&self.inner, &result.inner);
        let inner = py
            .detach(|| panel.by_reinsurer_term(pd, n_years, &industry_loss))
            .map_err(to_py)?;
        Ok(PyPredictiveDistribution { inner })
    }

    fn __repr__(&self) -> String {
        let names: Vec<&str> = self
            .inner
            .reinsurers()
            .iter()
            .map(|r| r.name.as_str())
            .collect();
        format!("StructuralPanel({names:?})")
    }
}

/// Three pairs of annual loss amounts from a single compound calculation.
/// Each ``JointGrid`` gives its marginals, correlation and conditional means.
#[pyclass(name = "JointLosses", module = "prospicio.reinsurance", frozen)]
pub(crate) struct PyJointLosses {
    inner: prospicio_aggregate::JointLosses,
}

#[pymethods]
impl PyJointLosses {
    /// Gross and ceded loss.
    #[getter]
    fn gross_ceded(&self) -> PyJointGrid {
        PyJointGrid {
            inner: self.inner.gross_ceded.clone(),
        }
    }

    /// Gross and retained loss. For example,
    /// ``gross_net.conditional_mean_above(0, 100)`` gives mean net loss
    /// over years with gross loss strictly above 100.
    #[getter]
    fn gross_net(&self) -> PyJointGrid {
        PyJointGrid {
            inner: self.inner.gross_net.clone(),
        }
    }

    /// Ceded and retained loss.
    #[getter]
    fn ceded_net(&self) -> PyJointGrid {
        PyJointGrid {
            inner: self.inner.ceded_net.clone(),
        }
    }

    /// FFT diagnostics on gross and recovery before annual terms.
    #[getter]
    fn report(&self) -> PyBivariateReport {
        PyBivariateReport {
            inner: self.inner.report.clone(),
        }
    }
}
